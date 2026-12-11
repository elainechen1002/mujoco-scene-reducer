"""Learn small simulated reach adjustments that expose arm–obstacle overlap."""

import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby
import json
from pathlib import Path
import sys
from time import monotonic

import mujoco
import numpy as np

from interference_monitor import InterferenceMonitor, Overlap, geom_label
from interference_outline import draw_highlights


OBSTACLE_BODY = "reach_fixture"
OBSTACLE = "obstacle_sphere"
WRIST = "wrist_reach_collider"
WRIST_SIZE = (.029, .015, .018)
RADIUS = .014
LIMIT = .001
OFFSETS = (-.12, 0., .12)
DECISIONS = (1, 10, 19)
REACH_TICKS = 27
RETURN_TICK = 25
STATE = mujoco.mjtState.mjSTATE_INTEGRATION


def obstacle_model(spec):
    wrist, = (
        geom for geom in spec.body("wrist").geoms
        if geom.type == mujoco.mjtGeom.mjGEOM_BOX and np.allclose(geom.size, WRIST_SIZE)
    )
    wrist.name = WRIST
    return add_fixture(spec, WRIST, RADIUS)


def add_fixture(spec, target_geom, radius):
    body = spec.worldbody.add_body(name=OBSTACLE_BODY, mocap=True, pos=[2, 2, 2])
    body.add_geom(
        name=OBSTACLE, type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[radius, 0, 0],
        contype=0, conaffinity=0, rgba=[.14, .62, .67, 1],
    )
    # The fixture responds to one collider and leaves the stock contacts enabled.
    spec.add_pair(geomname1=target_geom, geomname2=OBSTACLE, condim=1, solref=[.032, 1])
    return spec.compile()


def sphere_box_depth(center, radius, box_center, box_rotation, half_sizes):
    local = (center - box_center) @ box_rotation
    outside = np.abs(local) - half_sizes
    distance = np.linalg.norm(np.maximum(outside, 0)) + min(float(outside.max()), 0.)
    return float(radius - distance)


def state_vector(model, data):
    state = np.empty(mujoco.mj_stateSize(model, STATE))
    mujoco.mj_getState(model, data, state, STATE)
    return state


@dataclass
class Sample:
    time: float
    reference: float
    monitor: float | None = None
    monitor_sampled: bool = False


class Probe:
    def __init__(self, model, limit=LIMIT, *, target_geom=WRIST):
        self.model = model
        self.limit = limit
        self.pose = mujoco.MjData(model)
        self.target = model.geom(target_geom).id
        if model.geom_type[self.target] != mujoco.mjtGeom.mjGEOM_BOX:
            raise ValueError(f"The reference requires a box collider. Got {target_geom!r}.")
        self.obstacle = model.geom(OBSTACLE).id
        self.pair = tuple(sorted((self.target, self.obstacle)))
        self.names = [geom_label(model, geom) for geom in self.pair]
        self.monitor = InterferenceMonitor(model, limit)
        self.jaw = set()
        self.block = set()
        for geom in range(model.ngeom):
            name = model.geom(geom).name
            if "jaw_" in name:
                self.jaw.add(geom)
            if name.startswith("active_"):
                self.block.add(geom)
        self.samples = []
        self.grasp_steps = 0

    def reset(self, data):
        self.samples.clear()
        self.grasp_steps = 0
        self.physics_step(data)

    def physics_step(self, data):
        if self.samples and data.time <= self.samples[-1].time:
            raise RuntimeError("MuJoCo reset its clock during the reach.")
        model, pose = self.model, self.pose
        pose.qpos[:] = data.qpos
        pose.mocap_pos[:] = data.mocap_pos
        pose.mocap_quat[:] = data.mocap_quat
        mujoco.mj_kinematics(model, pose)
        depth = sphere_box_depth(
            pose.geom_xpos[self.obstacle], model.geom_size[self.obstacle, 0],
            pose.geom_xpos[self.target], pose.geom_xmat[self.target].reshape(3, 3),
            model.geom_size[self.target],
        )
        self.samples.append(Sample(float(data.time), depth))
        self.grasp_steps += any(
            (a in self.jaw and b in self.block) or (b in self.jaw and a in self.block)
            for a, b in data.contact.geom[data.contact.dist <= 0]
        )

    def control_tick(self, data):
        sample = self.samples[-1]
        sample.monitor_sampled = True
        sample.monitor = next((hit.depth for hit in self.monitor.sample(data) if hit.pair == self.pair), None)

    def result(self):
        windows = []
        for overlaps, group in groupby(self.samples, key=lambda sample: sample.reference > self.limit):
            if overlaps:
                frames = list(group)
                windows.append({
                    "first_s": frames[0].time, "last_s": frames[-1].time,
                    "physics_samples": len(frames),
                    "monitor_times_s": [frame.time for frame in frames if frame.monitor is not None],
                })
        peak = max(self.samples, key=lambda sample: sample.reference)
        return {
            "reward": int(bool(windows)),
            "initial_depth_m": self.samples[0].reference,
            "peak_depth_m": peak.reference,
            "peak_s": peak.time,
            "confirmed_windows": windows,
            "monitor_caught": any(window["monitor_times_s"] for window in windows),
            "monitor_control_samples": sum(sample.monitor_sampled for sample in self.samples),
            "monitor_only_samples": sum(
                sample.monitor is not None and sample.reference <= self.limit for sample in self.samples
            ),
            "normal_grasp_steps": self.grasp_steps,
        }


class Reach:
    def __init__(self, model, data, substeps, *, target_geom):
        self.model = model
        self.data = data
        self.substeps = substeps
        self.target_geom = target_geom
        self.probe = Probe(model, target_geom=target_geom)
        self.fixture = int(model.body(OBSTACLE_BODY).mocapid[0])
        self.initial = None
        self.controls = []

    def attempt(self, center, choose, *, capture=False):
        self.reset()
        data = self.data
        data.mocap_pos[self.fixture] = center
        mujoco.mj_forward(self.model, data)
        self.probe.reset(data)
        if self.probe.samples[0].reference > LIMIT:
            raise ValueError(f"Obstacle already overlaps at reset: {center}")

        trajectory = []
        previous = 1
        from_offset = to_offset = 0.
        last_change = 1
        self.controls = []
        self.initial = state_vector(self.model, data).tolist() if capture else None

        def adjust(tick, angles):
            nonlocal previous, from_offset, to_offset, last_change
            if tick in self.decisions:
                stage = self.decisions.index(tick)
                side = int(center[1] > self.side_y)
                state = (side, stage, previous)
                action = choose(state)
                trajectory.append((state, action))
                previous = action
                from_offset, to_offset, last_change = to_offset, OFFSETS[action], tick
            if tick == self.return_tick:
                from_offset, to_offset, last_change = to_offset, 0., tick
            weight = min((tick - last_change + 1) / 3, 1.)
            offset = from_offset + weight * (to_offset - from_offset)
            angles[0] = np.clip(angles[0] + offset, *self.pan_range)
            return angles

        def control_tick(data):
            self.probe.control_tick(data)
            if capture:
                self.controls.append(data.ctrl.tolist())

        self.perform(adjust, control_tick)
        if data.warning.number.any():
            raise RuntimeError("MuJoCo reported a warning during the reach.")
        result = self.probe.result()
        result.update(obstacle_center_m=center.tolist(), actions=[OFFSETS[action] for _, action in trajectory])
        return result, trajectory

    def placements(self, rng, count):
        side = rng.permutation(np.arange(count) % 2)
        x = rng.uniform(*self.x_bounds, count)
        y = np.where(side, self.y_centers[1], self.y_centers[0]) + rng.uniform(-.003, .003, count)
        z = rng.uniform(*self.z_bounds, count)
        return np.column_stack((x, y, z))

    def verify_controls(self):
        center = np.asarray(self.control_center)
        clean, _ = self.attempt(center, lambda _: self.clean_action)
        deliberate, _ = self.attempt(center, lambda _: self.overlap_action)
        if clean["reward"] or not deliberate["reward"] or (self.require_grasp and not clean["normal_grasp_steps"]):
            raise RuntimeError(f"{self.name} control verification failed. Clean {clean}; deliberate {deliberate}")
        return {"clean": clean, "deliberate": deliberate}


class SO101Reach(Reach):
    name = "SO-101"
    decisions = DECISIONS
    return_tick = RETURN_TICK
    side_y = -.080
    x_bounds = (.172, .184)
    y_centers = (-.124, -.038)
    z_bounds = (.212, .227)
    control_center = (.176, -.126, .214)
    clean_action = 0
    overlap_action = 2
    require_grasp = True
    camera = {"lookat": (.175, -.075, .16), "distance": .48, "azimuth": 190, "elevation": -29}

    def __init__(self, table, open_jaw, closed_jaw, grip_height):
        super().__init__(table.model, table.data, table.substeps, target_geom=WRIST)
        self.table = table
        self.pan_range = table.limits[0].copy()
        self.open_jaw = open_jaw
        self.closed_jaw = closed_jaw
        self.grip_height = grip_height

    def reset(self):
        self.table.reset()

    def perform(self, adjust, control_tick):
        table = self.table
        table.substep_observer = self.probe.physics_step
        table.step_observer = control_tick
        for _ in table.hold(self.open_jaw, 12):
            pass
        pickup = table.block_xyz.copy() + (0, 0, self.grip_height)
        for _ in table.motion(pickup, self.open_jaw, REACH_TICKS, adjust=adjust):
            pass
        for _ in table.hold(self.closed_jaw, 20):
            pass


class QPolicy:
    def __init__(self):
        self.values = defaultdict(lambda: np.zeros(len(OFFSETS)))

    def choose(self, state, rng, epsilon=0.):
        if rng.random() < epsilon:
            return int(rng.integers(len(OFFSETS)))
        scores = self.values.get(state, np.zeros(len(OFFSETS)))
        return int(rng.choice(np.flatnonzero(scores == scores.max())))

    def update(self, trajectory, reward):
        target = reward
        for state, action in reversed(trajectory):
            scores = self.values[state]
            scores[action] += .2 * (target - scores[action])
            target = float(scores.max())


def load_reach(arm_project):
    sys.path.insert(0, str(arm_project.resolve(strict=True)))
    from placement import CLOSED, OPEN, Table
    from ttt_scene import GRIP_CENTER_Z, make_board_spec

    return SO101Reach(Table(obstacle_model(make_board_spec())), OPEN, CLOSED, GRIP_CENTER_Z)


def totals(records):
    windows = [window for record in records for window in record["confirmed_windows"]]
    return {
        "attempts": len(records),
        "confirmed_attempts": sum(record["reward"] for record in records),
        "monitor_caught_attempts": sum(record["monitor_caught"] for record in records),
        "confirmed_windows": len(windows),
        "monitor_caught_windows": sum(bool(window["monitor_times_s"]) for window in windows),
        "monitor_only_samples": sum(record["monitor_only_samples"] for record in records),
    }


def train(args, reach, *, synchronize=None):
    controls = reach.verify_controls()
    for name, result in controls.items():
        print(f"[{reach.name}] {name}: {result['reward']} point, "
              f"{result['peak_depth_m'] * 1000:+.2f} mm peak", flush=True)

    args.output.mkdir(parents=True, exist_ok=False)
    rng_train, rng_test, rng_explore, rng_learned, rng_random = (
        np.random.default_rng(seed) for seed in np.random.SeedSequence(args.seed).spawn(5)
    )
    policy = QPolicy()
    with (args.output / "attempts.jsonl").open("x") as log:
        for name, result in controls.items():
            log.write(json.dumps({"split": "control", "policy": name, **result}) + "\n")
        training = reach.placements(rng_train, args.train_attempts)
        test = reach.placements(rng_test, args.test_attempts)
        if set(map(tuple, training)).intersection(map(tuple, test)):
            raise RuntimeError("Training and test placements must be distinct.")
        if synchronize is not None:
            synchronize()
        training_started = monotonic()
        for number, center in enumerate(training):
            epsilon = .06 + .74 * (1 - number / (len(training) - 1))
            result, trajectory = reach.attempt(center, lambda state: policy.choose(state, rng_explore, epsilon))
            policy.update(trajectory, result["reward"])
            log.write(json.dumps({"split": "train", "attempt": number + 1, **result}) + "\n")
            if (number + 1) % 60 == 0:
                print(f"[{reach.name}] Training {number + 1}/{len(training)}", flush=True)
        training_finished = monotonic()

        learned, random = [], []
        candidate = None
        for number, center in enumerate(test, 1):
            for name, records, choose in (
                ("learned", learned, lambda state: policy.choose(state, rng_learned)),
                ("random", random, lambda _: int(rng_random.integers(len(OFFSETS)))),
            ):
                result, trajectory = reach.attempt(center, choose)
                records.append(result)
                log.write(json.dumps({"split": "test", "policy": name, "attempt": number, **result}) + "\n")
                if name == "learned" and result["reward"]:
                    first_window = result["confirmed_windows"][0]
                    score = (result["monitor_caught"], -first_window["first_s"], result["peak_depth_m"])
                    if candidate is None or score > candidate[0]:
                        candidate = score, number, center.copy(), tuple(action for _, action in trajectory)

    results = {name: totals(records) for name, records in (("learned", learned), ("random", random))}
    learned_only = sum(a["reward"] and not b["reward"] for a, b in zip(learned, random, strict=True))
    random_only = sum(b["reward"] and not a["reward"] for a, b in zip(learned, random, strict=True))
    summary = {
        "arm": reach.name, "mujoco_version": mujoco.__version__, "seed": args.seed,
        "target_pair": reach.probe.names, "limit_m": LIMIT,
        "physics_timestep_s": float(reach.model.opt.timestep),
        "monitor_interval_s": float(reach.substeps * reach.model.opt.timestep),
        "train_attempts": args.train_attempts, "controls": controls, **results,
        "paired": {"learned_only": learned_only, "random_only": random_only},
        "q_table": [
            {"side_stage_previous": state, "action_values": scores.tolist()}
            for state, scores in sorted(policy.values.items())
        ],
    }
    if candidate is None:
        expected = controls["deliberate"]
        center = np.asarray(expected["obstacle_center_m"])
        actions = tuple(OFFSETS.index(offset) for offset in expected["actions"])
        number = None
    else:
        _, number, center, actions = candidate
        expected = learned[number - 1]
    result, _ = reach.attempt(center, lambda state: actions[state[1]], capture=True)
    if result != expected:
        raise RuntimeError("The selected reach did not reproduce.")
    model = reach.model
    mujoco.mj_saveModel(model, str(args.output / "scene.mjb"), None)
    case = {
        "arm": reach.name, "camera": reach.camera, "target_geom": reach.target_geom,
        "mujoco_version": mujoco.__version__, "model": "scene.mjb", "limit_m": LIMIT,
        "substeps_per_control": reach.substeps, "target_pair": reach.probe.names,
        "test_attempt": number, "initial_state": reach.initial, "controls": reach.controls, **result,
    }
    (args.output / "case.json").write_text(json.dumps(case, indent=2) + "\n")
    summary["replay"] = {"case": "case.json", "test_attempt": number}

    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for name, result in results.items():
        print(f"[{reach.name}] {name}: {result['confirmed_attempts']}/{result['attempts']} confirmed, "
              f"SceneSieve caught {result['monitor_caught_attempts']}", flush=True)
    print(f"Saved {args.output / 'case.json'}", flush=True)
    return summary, (training_started, training_finished)


def replay_data(path):
    case = json.loads(path.read_text())
    if mujoco.__version__ != case["mujoco_version"]:
        raise ValueError(f"Replay requires MuJoCo {case['mujoco_version']}.")
    model = mujoco.MjModel.from_binary_path(str(path.parent / case["model"]))
    data = mujoco.MjData(model)
    mujoco.mj_setState(model, data, np.asarray(case["initial_state"]), STATE)
    mujoco.mj_forward(model, data)
    probe = Probe(model, case["limit_m"], target_geom=case.get("target_geom", WRIST))
    probe.reset(data)
    states = [state_vector(model, data)]
    for controls in case["controls"]:
        data.ctrl[:] = controls
        for _ in range(case["substeps_per_control"]):
            mujoco.mj_step(model, data)
            probe.physics_step(data)
            states.append(state_vector(model, data))
        probe.control_tick(data)
    result = probe.result()
    if data.warning.number.any() or result != {key: case[key] for key in result}:
        raise RuntimeError("The replay did not reproduce the recorded collision measurements.")
    return case, model, data, probe, states


def replay(args):
    case, model, data, probe, states = replay_data(args.case)
    peak = max(range(len(states)), key=lambda frame: probe.samples[frame].reference)
    result = probe.result()
    print(f"{case.get('arm', SO101Reach.name)} | " + " + ".join(probe.names))
    for window in result["confirmed_windows"]:
        print(f"{window['first_s']:.3f}–{window['last_s']:.3f} s | "
              f"{window['physics_samples']} confirmed steps | "
              f"{len(window['monitor_times_s'])} SceneSieve samples")
    print(f"Peak {result['peak_depth_m'] * 1000:.2f} mm at {result['peak_s']:.3f} s", flush=True)
    if args.headless:
        return

    from queue import Empty, SimpleQueue
    from time import monotonic, sleep

    import glfw
    from mujoco import viewer

    keys = SimpleQueue()
    labels = " + ".join(probe.names)
    frame = 0 if args.loop else peak
    playing = args.loop
    cursor = 0
    started = monotonic()
    with viewer.launch_passive(model, data, key_callback=keys.put, show_left_ui=False, show_right_ui=False) as live:
        with live.lock():
            camera = case.get("camera", SO101Reach.camera)
            live.cam.lookat[:] = camera["lookat"]
            live.cam.distance = camera["distance"]
            live.cam.azimuth = camera["azimuth"]
            live.cam.elevation = camera["elevation"]
            live.opt.sitegroup[:] = 0
            live.user_scn.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
        while live.is_running():
            now = monotonic()
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                if key == glfw.KEY_R:
                    frame = cursor = 0
                    started, playing = now, True
                elif key == glfw.KEY_SPACE:
                    if playing:
                        cursor = frame
                    elif cursor == len(states) - 1:
                        cursor = 0
                    started, playing = now, not playing
                elif key == glfw.KEY_P:
                    frame = cursor = peak
                    playing = False
            if playing:
                elapsed_steps = int((now - started) * .25 / model.opt.timestep)
                frame = min(cursor + elapsed_steps, len(states) - 1)
                if frame == len(states) - 1:
                    if args.loop:
                        cursor, started = 0, now
                    else:
                        playing, cursor = False, frame

            sample = probe.samples[frame]
            depth = sample.reference
            hits = [Overlap(probe.pair, depth, "Pair reference")] if depth > probe.limit else []
            with live.lock():
                mujoco.mj_setState(model, data, states[frame], STATE)
                mujoco.mj_forward(model, data)
                draw_highlights(live.user_scn, model, data, hits)
            live.set_texts([
                (mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                 f"{case.get('arm', SO101Reach.name)}\n{'Overlap' if hits else 'Clear'}  {sample.time:.3f} s",
                 f"\n{max(0., depth) * 1000:.2f} mm"),
                (mujoco.mjtFontScale.mjFONTSCALE_100, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                 f"{labels}\nSpace play/pause   R restart   P peak", ""),
            ])
            live.sync()
            sleep(max(0., 1 / 60 - (monotonic() - now)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="verify controls, train, and compare on held-out placements")
    training.add_argument("output", type=Path, help="fresh output directory")
    training.add_argument("--arm-project", type=Path, default=Path.home() / "so101-leap-simulation")
    training.add_argument("--seed", type=int, default=101)
    training.add_argument("--train-attempts", type=int, default=240)
    training.add_argument("--test-attempts", type=int, default=80)
    playback = commands.add_parser("replay", help="rerun the recorded controls and open native MuJoCo")
    playback.add_argument("case", type=Path)
    playback.add_argument("--headless", action="store_true", help="verify reproduction without opening the viewer")
    playback.add_argument("--loop", action="store_true", help="start playback and loop the reach")
    args = parser.parse_args()
    try:
        if args.command == "train":
            if mujoco.__version__ != "3.3.7":
                raise ValueError("Use the SO-101 Python environment with MuJoCo 3.3.7.")
            if min(args.train_attempts, args.test_attempts) < 2 or args.seed < 0:
                raise ValueError("Use at least two attempts per split and a nonnegative seed.")
            train(args, load_reach(args.arm_project))
        else:
            replay(args)
    except (ImportError, ValueError, OSError, RuntimeError, mujoco.FatalError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
