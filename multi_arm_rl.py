"""Train and replay the SO-101 and xArm 7 interference experiments in parallel."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import suppress
import json
from multiprocessing import get_context
from os import getpid
from pathlib import Path
import subprocess
import sys
from threading import BrokenBarrierError
from time import sleep

import mujoco
import numpy as np

from so101_rl import Reach, add_fixture, load_reach, train


ARMS = ("so101", "xarm7")
DEFAULT_XARM = Path.home() / "Documents/robot-arm/mujoco_menagerie/ufactory_xarm7/scene.xml"
_start_gate = None


class XArm7Reach(Reach):
    name = "UFACTORY xArm 7"
    target = "left_finger_pad_1"
    decisions = (1, 16, 31)
    return_tick = 43
    reach_ticks = 45
    side_y = .046
    x_bounds = (.438, .454)
    y_centers = (-.009, .106)
    z_bounds = (.337, .353)
    control_center = (.446, .106, .345)
    clean_action = 1
    overlap_action = 2
    require_grasp = False
    camera = {"lookat": (.25, .00, .38), "distance": 1.20, "azimuth": 157, "elevation": -23}

    def __init__(self, scene):
        spec = mujoco.MjSpec.from_file(str(scene.resolve(strict=True)))
        model = add_fixture(spec, self.target, radius=.024)
        substeps = round(.020 / model.opt.timestep)
        if not np.isclose(substeps * model.opt.timestep, .020):
            raise ValueError("The xArm scene timestep must divide the 20 ms controller period.")
        super().__init__(model, mujoco.MjData(model), substeps, target_geom=self.target)
        self.key = model.key("home").id
        self.actuators = [model.actuator(f"act{i}").id for i in range(1, 8)]
        self.home = model.key_ctrl[self.key, self.actuators].copy()
        self.pan_range = model.actuator_ctrlrange[self.actuators[0]].copy()
        # Shoulder, elbow, and wrist move together from the stock home pose.
        self.goal = self.home + np.array([0., .25, 0., .10, 0., -.15, 0.])

    def reset(self):
        mujoco.mj_resetDataKeyframe(self.model, self.data, self.key)

    def perform(self, adjust, control_tick):
        end = self.reach_ticks + 16
        for tick in range(-11, end + 1):
            fraction = np.clip(tick / self.reach_ticks, 0., 1.)
            weight = fraction * fraction * (3 - 2 * fraction)
            angles = self.home + weight * (self.goal - self.home)
            if 0 < tick <= self.reach_ticks:
                angles = adjust(tick, angles)
            self.data.ctrl[self.actuators] = angles
            for _ in range(self.substeps):
                mujoco.mj_step(self.model, self.data)
                self.probe.physics_step(self.data)
            control_tick(self.data)


def initialize_worker(gate):
    # Spawn transfers the synchronization primitive at process creation.
    global _start_gate
    _start_gate = gate


def run_worker(arm, args):
    def wait_for_start():
        # If one model fails setup, let the other worker finish its own report.
        with suppress(BrokenBarrierError):
            _start_gate.wait(timeout=60)

    try:
        reach = load_reach(args.arm_project) if arm == "so101" else XArm7Reach(args.xarm_scene)
        job = argparse.Namespace(**{**vars(args), "output": args.output / arm})
        summary, (started, finished) = train(job, reach, synchronize=wait_for_start)
    except Exception:
        _start_gate.abort()
        raise
    return {
        "arm": summary["arm"], "pid": getpid(), "training_started": started, "training_finished": finished,
        "summary": f"{arm}/summary.json", "case": f"{arm}/case.json",
        "learned": summary["learned"], "random": summary["random"],
    }


def train_parallel(args):
    if mujoco.__version__ != "3.3.7":
        raise ValueError("Use the MuJoCo 3.3.7 viewer environment.")
    if min(args.train_attempts, args.test_attempts) < 2 or args.seed < 0:
        raise ValueError("Use at least two attempts per split and a nonnegative seed.")

    args.output.mkdir(parents=True, exist_ok=False)
    workers = {}
    failed = []
    context = get_context("spawn")
    gate = context.Barrier(len(ARMS))
    with ProcessPoolExecutor(
        max_workers=len(ARMS), mp_context=context, initializer=initialize_worker, initargs=(gate,),
    ) as executor:
        jobs = {executor.submit(run_worker, arm, args): arm for arm in ARMS}
        for job in as_completed(jobs):
            arm = jobs[job]
            try:
                workers[arm] = job.result()
            except Exception as error:
                failed.append(f"{arm}: {error}")
    if failed:
        raise RuntimeError("Parallel run failed. " + " | ".join(failed))

    overlap = min(worker["training_finished"] for worker in workers.values()) - max(
        worker["training_started"] for worker in workers.values()
    )
    report = {"training_overlap_s": max(0., overlap), "arms": workers}
    (args.output / "parallel.json").write_text(json.dumps(report, indent=2) + "\n")
    if overlap > 0:
        print(f"The two training loops ran concurrently for {overlap:.2f} s.")
    else:
        print("The two training loops ran in separate processes, with no overlap in training time.")


def replay_parallel(args):
    script = Path(__file__).with_name("so101_rl.py")
    cases = [args.output / arm / "case.json" for arm in ARMS]
    for path in cases:
        if not path.is_file():
            raise FileNotFoundError(path)
    executable = sys.executable if args.headless else str(Path(sys.prefix) / "bin" / "mjpython")
    children = []
    try:
        for path in cases:
            flag = "--headless" if args.headless else "--loop"
            children.append(subprocess.Popen([executable, str(script), "replay", str(path), flag]))
        while True:
            codes = [process.poll() for process in children]
            if any(code not in (None, 0) for code in codes):
                raise RuntimeError(f"A replay exited with an error. SO-101/xArm 7 statuses {codes}.")
            if all(code == 0 for code in codes):
                return
            sleep(.1)
    finally:
        for process in children:
            if process.poll() is None:
                with suppress(ProcessLookupError):
                    process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="train both arms on separate CPU processes")
    training.add_argument("output", type=Path, help="fresh output directory")
    training.add_argument("--arm-project", type=Path, default=Path.home() / "so101-leap-simulation")
    training.add_argument("--xarm-scene", type=Path, default=DEFAULT_XARM)
    training.add_argument("--seed", type=int, default=101)
    training.add_argument("--train-attempts", type=int, default=240, help="training attempts per arm")
    training.add_argument("--test-attempts", type=int, default=80, help="test placements per arm and policy")
    playback = commands.add_parser("replay", help="run both saved reaches")
    playback.add_argument("output", type=Path, help="directory from a two-arm train run")
    playback.add_argument("--headless", action="store_true", help="verify both replays without opening windows")
    args = parser.parse_args()
    try:
        if args.command == "train":
            train_parallel(args)
        else:
            replay_parallel(args)
    except KeyboardInterrupt:
        return
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
