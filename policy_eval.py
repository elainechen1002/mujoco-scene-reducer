"""Compare robot policies in MuJoCo and save failures as replayable cases."""

import argparse
from collections.abc import Callable
from dataclasses import asdict, dataclass
from hashlib import sha256
from importlib import import_module
import json
import math
from pathlib import Path
import re
import sys

import mujoco
import numpy as np

from interference_monitor import geom_label
from mujoco_episode import EpisodeRecorder, replay_episode


@dataclass
class Task:
    """A simulation, seeded reset, and completion test shared across policies."""

    name: str
    model: mujoco.MjModel
    reset: Callable
    succeeded: Callable
    ticks: int
    substeps: int = 1
    instruction: str = ""
    expected_pairs: tuple = ()
    observe: Callable | None = None


def plugin(reference):
    module, separator, name = reference.partition(":")
    if not separator or not module or not name:
        raise ValueError(f"Use module:factory for a Python adapter. Got {reference!r}.")
    return getattr(import_module(module), name)


def policy_specs(specifications):
    policies = {}
    for spec in specifications:
        label, separator, source = spec.partition("=")
        if not separator or not re.fullmatch(r"[A-Za-z0-9_-]+", label) or not source or label in policies:
            raise ValueError(f"Use a unique LABEL=SOURCE for each policy. Got {spec!r}.")
        policies[label] = source
    return policies


def run_episode(task, policy, seed, limit_mm):
    model = task.model
    data = mujoco.MjData(model)
    task.reset(data, seed)
    mujoco.mj_forward(model, data)
    if hasattr(policy, "reset"):
        policy.reset(seed)
    recorder = EpisodeRecorder(model, data, limit_mm=limit_mm, expected_pairs=task.expected_pairs)
    limited = model.actuator_ctrllimited.astype(bool)
    ranges = model.actuator_ctrlrange[limited]
    for tick in range(task.ticks):
        mujoco.mj_kinematics(model, data)
        observation = {
            "qpos": data.qpos.copy(), "qvel": data.qvel.copy(), "time_s": float(data.time),
            "instruction": task.instruction, "tick": tick,
        }
        if task.observe is not None:
            observation.update(task.observe(data))
        control = np.asarray(policy(observation), dtype=float)
        if control.shape != (model.nu,) or not np.all(np.isfinite(control)):
            raise ValueError(f"Policy must return {model.nu} finite actuator commands.")
        if np.any(control[limited] < ranges[:, 0]) or np.any(control[limited] > ranges[:, 1]):
            raise ValueError(f"Policy command at tick {tick} exceeds actuator control limits.")
        data.ctrl[:] = control
        for _ in range(task.substeps):
            recorder.step()
    mujoco.mj_forward(model, data)
    return recorder, bool(task.succeeded(data)), {}


def compare(args, name, model, trials, policies, rollout, *, camera=None, instruction="", share_scene=False):
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    model_path = output / "scene.mjb" if share_scene else None
    if model_path is not None:
        mujoco.mj_saveModel(model, str(model_path), None)
    all_results = []
    by_policy = {}
    for label, (policy, source) in policies.items():
        records = []
        for index, trial in enumerate(trials):
            info = {
                "task": name, "trial": index, "initial_conditions": trial, "policy": label,
                "source": source, "camera": camera, "instruction": instruction,
            }
            try:
                recorder, success, metrics = rollout(policy, trial)
            except Exception as error:
                records.append({
                    **info, "error": f"{type(error).__name__}: {error}", "task_success": False, "passed": False,
                    "unexpected_contact_frames": 0, "peak_unexpected_mm": 0.,
                })
                continue
            row = {**info, **recorder.result(success), "task_metrics": metrics}
            if args.save_all or not row["passed"]:
                case = recorder.save(
                    output / "episodes" / label / f"{index:03d}", task_success=success,
                    metadata={**info, "task_metrics": metrics}, model_path=model_path,
                )
                row["replay"] = str(case.relative_to(output))
            records.append(row)
        all_results.extend(records)
        summary = {
            "episodes": len(records), "task_successes": sum(row["task_success"] for row in records),
            "successes_within_contact_limit": sum(row["passed"] for row in records),
            "episodes_with_unexpected_contact": sum(row["unexpected_contact_frames"] > 0 for row in records),
            "peak_unexpected_mm": max(row["peak_unexpected_mm"] for row in records),
            "errors": sum("error" in row for row in records),
        }
        by_policy[label] = summary
        total = summary["episodes"]
        print(f"{label:15} | task {summary['task_successes']}/{total} "
              f"| clean success {summary['successes_within_contact_limit']}/{total} "
              f"| unexpected contact {summary['episodes_with_unexpected_contact']}/{total} "
              f"| errors {summary['errors']}", flush=True)
    report = {
        "task": name, "instruction": instruction, "mujoco": mujoco.__version__,
        "limit_mm": args.limit_mm, "seed": args.seed,
        "policies": by_policy, "episodes": all_results,
    }
    (output / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    save_markdown(output, report)
    print(f"Report: {output / 'report.md'}", flush=True)
    return int(any(policy["errors"] for policy in by_policy.values()))


def save_markdown(output, report):
    lines = [
        f"# {report['task']}", "",
        f"MuJoCo {report['mujoco']} · Seed {report['seed']} · Interference threshold {report['limit_mm']:g} mm", "",
        "| Policy | Task success | Success within contact limit | Episodes with unexpected contact | Peak unexpected depth | Errors |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, row in report["policies"].items():
        count = row["episodes"]
        lines.append(
            f"| {label} | {row['task_successes']}/{count} | {row['successes_within_contact_limit']}/{count} "
            f"| {row['episodes_with_unexpected_contact']}/{count} | {row['peak_unexpected_mm']:.2f} mm | {row['errors']} |"
        )
    lines.extend((
        "", "Success within the contact limit requires finishing the task with every unexpected overlap "
        "at or below the threshold. Expected contacts are tracked separately.",
        "", "## Recorded episodes", "",
    ))
    for row in report["episodes"]:
        if "replay" in row:
            outcome = "task completed" if row["task_success"] else "task incomplete"
            if row["unexpected_contact_frames"]:
                outcome += (
                    f", first unexpected contact at {row['first_unexpected_s']:.3f} s"
                    f", peak overlap {row['peak_unexpected_mm']:.2f} mm"
                )
            lines.append(f"- [{row['policy']} · trial {row['trial']}]({row['replay']}) · {outcome}")
    (output / "report.md").write_text("\n".join(lines) + "\n")


def so101_eval(args):
    sys.path.insert(0, str(args.arm_project.resolve(strict=True)))
    from placement import DEMONSTRATION, POLICY_FILE, Table, run_trial
    from train_placement import Trial, make_trials, read_policy
    from so101_rl import SO101Reach

    table = Table()
    model = table.model
    active = [i for i in range(model.ngeom) if model.geom(i).name.startswith("active_") and model.geom_contype[i]]
    jaws = [i for i in range(model.ngeom) if "jaw_" in model.geom(i).name]
    support = [model.geom(name).id for name in ("board", "supply_pad")]
    neighbors = [i for i in range(model.ngeom) if model.body(int(model.geom_bodyid[i])).name.startswith(("x_", "o_"))]
    expected = [(i, j) for i in active for j in jaws]
    expected.extend((i, j) for i in support for j in active + neighbors)
    sources = policy_specs(args.policy) if args.policy else {
        "scripted": "demonstration", "trained": str(POLICY_FILE),
    }
    policies = {}
    for label, source in sources.items():
        if source == "demonstration":
            policies[label] = (DEMONSTRATION, {"kind": "scripted"})
        else:
            path = Path(source).resolve(strict=True)
            policies[label] = (
                read_policy(path), {"kind": "learned placement parameters", "file": path.name,
                                    "sha256": sha256(path.read_bytes()).hexdigest()},
            )
    trials = [asdict(trial) for trial in make_trials(np.random.default_rng(args.seed), args.rounds)]

    def rollout(policy, conditions):
        trial = Trial(**conditions)
        table.reset(pickup_offset=trial.offset, yaw=trial.yaw)
        for index in trial.neighbors:
            table.show_piece(index, "x" if index % 2 else "o")
        recorder = EpisodeRecorder(model, table.data, limit_mm=args.limit_mm, expected_pairs=expected)
        table.substep_observer = lambda _: recorder.observe_step()
        result = run_trial(table.place(trial.cell, policy))
        return recorder, bool(result.placed), {
            "lifted": result.lifted, "placement_error_mm": result.distance * 1000, "reward": result.reward,
        }

    return compare(
        args, "SO-101 pick and place", model, trials, policies, rollout,
        camera=SO101Reach.camera, share_scene=True,
        instruction="Pick up the supplied block and place it in the target board square.",
    )


def custom_eval(args):
    task = plugin(args.task)()
    if task.ticks < 1 or task.substeps < 1:
        raise ValueError("Task ticks and substeps must be positive.")
    policies = {label: (plugin(source)(task.model), {"adapter": source})
                for label, source in policy_specs(args.policy).items()}
    trials = [{"seed": args.seed + trial} for trial in range(args.episodes)]

    def rollout(policy, trial):
        return run_episode(task, policy, trial["seed"], args.limit_mm)

    return compare(args, task.name, task.model, trials, policies, rollout, instruction=task.instruction)


def replay(args):
    case, model, data, recorder, states = replay_episode(args.case, for_viewer=not args.headless)
    result = case["result"]
    if args.grader is not None:
        if result["task_success"] is None:
            raise ValueError("This recording has no saved task verdict to verify.")
        success = bool(plugin(args.grader)(model, data, case["metadata"]))
        if success != result["task_success"]:
            raise RuntimeError(f"The grader returned {success}. Recorded task success was {result['task_success']}.")
    verdict = "verified" if args.grader is not None else "recorded"
    print(f"Verified {result['physics_steps']} physics steps | {verdict} task success {result['task_success']} "
          f"| peak unexpected overlap {result['peak_unexpected_mm']:.2f} mm", flush=True)
    for pair in result["pairs"]:
        if not pair["expected"]:
            print(f"{' + '.join(pair['geoms'])} | {pair['first_s']:.3f}–{pair['last_s']:.3f} s "
                  f"| peak {pair['peak_mm']:.2f} mm", flush=True)
    if args.headless:
        return

    from replay_viewer import play_recording

    focus = result["first_unexpected_step"]
    if focus is None:
        focus = len(states) - 1

    def describe(frame):
        hits = recorder.unexpected_at(frame)
        status = "Unexpected contact" if hits else "Task incomplete" if result["task_success"] is False else "Clear"
        title = f"{case['metadata'].get('task', 'MuJoCo episode')}\n{status}  {recorder.times[frame]:.3f} s"
        if hits:
            pair = " + ".join(geom_label(model, geom) for geom in hits[0].pair)
            return hits, title, f"\n{hits[0].depth * 1000:.2f} mm", pair
        return hits, title, "", case["metadata"].get("policy", "")

    play_recording(model, data, states, describe, focus=focus, camera=case["metadata"].get("camera"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("output", type=Path, help="fresh report directory")
    shared.add_argument("--seed", type=int, default=20261211)
    shared.add_argument("--limit-mm", type=float, default=2.)
    shared.add_argument("--save-all", action="store_true", help="save successful episodes too")
    local = commands.add_parser("so101", parents=[shared], help="compare SO-101 placement policies")
    local.add_argument("--arm-project", type=Path, default=Path.home() / "so101-leap-simulation")
    local.add_argument("--policy", action="append", help="LABEL=demonstration or LABEL=path/to/policy.json")
    local.add_argument("--rounds", type=int, default=3, help="randomized repetitions of each board square")
    custom = commands.add_parser("run", parents=[shared], help="evaluate Python policy adapters on a MuJoCo task")
    custom.add_argument("--task", required=True, help="module:factory returning a Task")
    custom.add_argument("--policy", action="append", required=True, help="LABEL=module:factory returning a policy")
    custom.add_argument("--episodes", type=int, default=10)
    playback = commands.add_parser("replay", help="rerun a saved episode and open native MuJoCo")
    playback.add_argument("case", type=Path)
    playback.add_argument("--headless", action="store_true", help="verify physics without opening the viewer")
    playback.add_argument("--grader", help="module:function taking (model, final_data, metadata) and returning success")
    args = parser.parse_args()
    try:
        if args.command == "replay":
            replay(args)
            return 0
        if args.seed < 0 or not math.isfinite(args.limit_mm) or args.limit_mm < 0:
            raise ValueError("Use a nonnegative seed and a finite, nonnegative depth threshold.")
        if args.command == "so101":
            if args.rounds < 1:
                raise ValueError("Use at least one evaluation round.")
            return so101_eval(args)
        if args.episodes < 1:
            raise ValueError("Use at least one evaluation episode.")
        return custom_eval(args)
    except (OSError, RuntimeError, ValueError, ImportError, AttributeError, mujoco.FatalError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
