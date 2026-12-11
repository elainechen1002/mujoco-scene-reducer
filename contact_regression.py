"""Replay learned arm stress tests against candidate MuJoCo contact settings."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import mujoco
import numpy as np

from multi_arm_rl import ARMS
from so101_rl import OBSTACLE_BODY, Probe, STATE, WRIST


TIP_SITES = {"so101": "ttt_tip", "xarm7": "link_tcp"}
METRICS = ("motion_rmse_m", "contact_duration_s", "peak_normal_force_n")


@dataclass(frozen=True)
class Setting:
    name: str
    substep_multiplier: int
    time_constant_s: float | None


def read_references(path):
    if path is None:
        return "", {}, {}

    document = json.loads(path.read_text())
    source = document["source"]
    tolerances = document["tolerances"]
    cases = document["cases"]
    if not isinstance(source, str) or not source.strip() or not isinstance(cases, dict) or not cases:
        raise ValueError("Provide a measurement source and at least one measured case.")
    if not isinstance(tolerances, dict):
        raise ValueError("Provide reference tolerances as a JSON object.")
    for name, tolerance in tolerances.items():
        if name not in METRICS or not np.isfinite(tolerance) or tolerance <= 0:
            raise ValueError(f"Invalid reference tolerance for {name!r}.")

    for label, record in cases.items():
        if not isinstance(record, dict):
            raise ValueError(f"Expected a measurement object for {label!r}.")
        fields = set(record) - {"split"}
        if not fields or fields - {"tip_xyz_m", "contact_duration_s", "peak_normal_force_n"}:
            raise ValueError(f"Invalid reference measurements for {label!r}.")
        if record.get("split", "fit") not in ("fit", "validation"):
            raise ValueError(f"Choose fit or validation for {label!r}.")
        for field in fields:
            tolerance = "motion_rmse_m" if field == "tip_xyz_m" else field
            if tolerance not in tolerances:
                raise ValueError(f"{label!r} needs a tolerance for {tolerance!r}.")
            if field == "tip_xyz_m":
                trace = np.asarray(record[field], dtype=float)
                if (
                    trace.ndim != 2 or trace.shape[1] != 4 or len(trace) < 2
                    or not np.all(np.isfinite(trace)) or np.any(np.diff(trace[:, 0]) <= 0)
                ):
                    raise ValueError(f"{label!r} motion needs increasing [seconds, x, y, z] rows in meters.")
            elif not np.isfinite(record[field]) or record[field] < 0:
                raise ValueError(f"Invalid {field!r} for {label!r}.")
    return source, tolerances, cases


class ArmCases:
    def __init__(self, folder, arm, count, references):
        self.arm = arm
        self.saved = json.loads((folder / "case.json").read_text())
        if self.saved["mujoco_version"] != mujoco.__version__:
            raise ValueError(f"{arm} replay requires MuJoCo {self.saved['mujoco_version']}.")
        self.model = mujoco.MjModel.from_binary_path(str(folder / self.saved["model"]))
        self.timestep = self.model.opt.timestep
        self.probe = Probe(
            self.model, self.saved["limit_m"], target_geom=self.saved.get("target_geom", WRIST),
        )
        self.fixture = int(self.model.body(OBSTACLE_BODY).mocapid[0])
        self.tip = self.model.site(TIP_SITES[arm]).id
        self.pair_index, = (
            i for i, pair in enumerate(zip(self.model.pair_geom1, self.model.pair_geom2, strict=True))
            if tuple(sorted(pair)) == self.probe.pair
        )
        self.original_solref = self.model.pair_solref[self.pair_index].copy()
        if self.original_solref[0] <= 0:
            raise ValueError(f"{arm} contact pair needs a positive solref time constant.")
        self.initial_state = np.asarray(self.saved["initial_state"])
        self.commands = np.asarray(self.saved["controls"])

        with (folder / "attempts.jsonl").open() as attempts:
            records = {
                row["attempt"]: row
                for row in map(json.loads, attempts)
                if row["split"] == "test" and row["policy"] == "learned"
                and row["reward"] and row["actions"] == self.saved["actions"]
            }
        hardest = sorted(records, key=lambda i: records[i]["peak_depth_m"], reverse=True)
        selected = list(dict.fromkeys([self.saved["test_attempt"], *hardest]))[:count]
        for label in references:
            case_arm, separator, number = label.partition("/")
            if case_arm == arm:
                if not separator or not number.isdecimal() or int(number) not in records:
                    raise ValueError(f"Reference {label!r} needs a confirmed test reach with the saved action sequence.")
                if int(number) not in selected:
                    selected.append(int(number))
        if not selected or any(number not in records for number in selected):
            raise ValueError(f"{arm} needs a confirmed test reach sharing the saved commands.")
        self.cases = {f"{arm}/{number}": records[number] for number in selected}

    def simulate(self, record, setting, force_threshold):
        model, probe = self.model, self.probe
        model.opt.timestep = dt = self.timestep / setting.substep_multiplier
        model.pair_solref[self.pair_index] = self.original_solref
        if setting.time_constant_s is not None:
            if setting.time_constant_s < 2 * dt:
                raise ValueError(f"{setting.name} contact time constant is below two physics steps.")
            model.pair_solref[self.pair_index, 0] = setting.time_constant_s
        data = mujoco.MjData(model)
        mujoco.mj_setState(model, data, self.initial_state, STATE)
        data.mocap_pos[self.fixture] = record["obstacle_center_m"]
        mujoco.mj_forward(model, data)
        probe.reset(data)
        motion = [[float(data.time), *probe.pose.site_xpos[self.tip]]]
        contact_steps = 0
        peak_force = 0.
        impulse = 0.
        force = np.empty(6)
        steps = self.saved["substeps_per_control"] * setting.substep_multiplier
        for controls in self.commands:
            data.ctrl[:] = controls
            for _ in range(steps):
                mujoco.mj_step(model, data)
                probe.physics_step(data)
                motion.append([float(data.time), *probe.pose.site_xpos[self.tip]])
                normal_force = 0.
                for index, pair in enumerate(data.contact.geom):
                    if tuple(sorted(pair)) == probe.pair and data.contact.efc_address[index] >= 0:
                        mujoco.mj_contactForce(model, data, index, force)
                        normal_force += float(force[0])
                peak_force = max(peak_force, normal_force)
                contact_steps += normal_force >= force_threshold
                impulse += normal_force * dt
            probe.control_tick(data)
        if data.warning.number.any():
            raise RuntimeError(f"{self.arm} reported a MuJoCo warning with {setting.name}.")
        result = probe.result()
        if setting.name == "baseline" and (
            not np.isclose(result["peak_depth_m"], record["peak_depth_m"], atol=1e-7, rtol=0)
            or result["reward"] != record["reward"]
        ):
            raise RuntimeError(f"The original {self.arm} overlap did not reproduce.")
        summary = {
            "peak_overlap_m": max(0., result["peak_depth_m"]),
            "contact_duration_s": contact_steps * dt,
            "peak_normal_force_n": peak_force,
            "normal_impulse_ns": impulse,
            "overlap_windows": len(result["confirmed_windows"]),
            "monitor_caught_windows": sum(bool(window["monitor_times_s"]) for window in result["confirmed_windows"]),
        }
        return summary, np.asarray(motion)


def motion_rmse(trace, reference):
    times = reference[:, 0]
    if times[0] < trace[0, 0] - 1e-9 or times[-1] > trace[-1, 0] + 1e-9:
        raise ValueError("Motion reference timestamps exceed the recorded reach.")
    interpolated = np.column_stack([np.interp(times, trace[:, 0], axis) for axis in trace[:, 1:].T])
    return float(np.sqrt(np.mean(np.sum((interpolated - reference[:, 1:]) ** 2, axis=1))))


def score_reference(result, trace, reference, tolerances):
    errors = {
        name: abs(result[name] - reference[name])
        for name in ("contact_duration_s", "peak_normal_force_n") if name in reference
    }
    if "tip_xyz_m" in reference:
        errors["motion_rmse_m"] = motion_rmse(trace, np.asarray(reference["tip_xyz_m"], dtype=float))
    score = sum(error / tolerances[name] for name, error in errors.items()) / len(errors)
    return {"split": reference.get("split", "fit"), "errors": errors, "normalized_error": score}


def grasp_guard(arm_project, multiplier):
    sys.path.insert(0, str(arm_project.resolve(strict=True)))
    from placement import POLICY_FILE, Table
    from train_placement import Trial, evaluate, read_policy
    from ttt_scene import make_board_scene

    model = make_board_scene()
    model.opt.timestep /= multiplier
    trials = [Trial(cell, (0., 0.), 0., ()) for cell in range(9)]
    results = evaluate(Table(model), read_policy(POLICY_FILE), trials)
    return [i + 1 for i, result in enumerate(results) if result.placed]


def check_settings(args):
    source, tolerances, references = read_references(args.reference)
    arms = [ArmCases(args.run / arm, arm, args.cases_per_arm, references) for arm in ARMS]
    labels = {label for arm in arms for label in arm.cases}
    if unknown := references.keys() - labels:
        raise ValueError(f"Unknown reference cases {', '.join(sorted(unknown))}.")

    settings = [Setting("baseline", 1, None), Setting("half-step", 2, None)]
    settings.extend(Setting(f"contact-{ms:g}ms", 1, ms / 1000) for ms in dict.fromkeys(args.contact_ms))
    grasp_passes = {multiplier: grasp_guard(args.arm_project, multiplier) for multiplier in (1, 2)}
    baseline_grasps = grasp_passes[1]
    baseline_motion = {}
    comparisons = {}
    for setting in settings:
        results = {}
        for arm in arms:
            for label, record in arm.cases.items():
                try:
                    measurement, trace = arm.simulate(record, setting, args.force_threshold_n)
                    if setting.name == "baseline":
                        baseline_motion[label] = trace
                    measurement["tip_rmse_from_baseline_m"] = motion_rmse(baseline_motion[label], trace)
                    if label in references:
                        measurement["reference"] = score_reference(measurement, trace, references[label], tolerances)
                except RuntimeError as error:
                    if setting.name == "baseline":
                        raise
                    measurement = {"error": str(error)}
                results[label] = measurement

        grasp_cells = grasp_passes[setting.substep_multiplier]
        losses = sorted(set(baseline_grasps) - set(grasp_cells))
        passes_guard = bool(baseline_grasps) and not losses and not any("error" in r for r in results.values())
        comparison = {
            "substep_multiplier": setting.substep_multiplier, "time_constant_s": setting.time_constant_s,
            "placed_cells": grasp_cells, "lost_placements": losses, "passes_guard": passes_guard,
            "cases": results,
        }
        for split in ("fit", "validation"):
            scores = [
                results[label]["reference"]["normalized_error"]
                for label, reference in references.items()
                if reference.get("split", "fit") == split and "reference" in results[label]
            ]
            if scores:
                comparison[f"{split}_error"] = sum(scores) / len(scores)
        comparisons[setting.name] = comparison

    ranked = sorted(
        (name for name, result in comparisons.items() if result["passes_guard"] and "fit_error" in result),
        key=lambda name: comparisons[name]["fit_error"],
    )
    report = {
        "measurement_source": source or None,
        "force_threshold_n": args.force_threshold_n,
        "baseline_placed_cells": baseline_grasps,
        "cases": {label: arm.cases[label]["obstacle_center_m"] for arm in arms for label in arm.cases},
        "settings": comparisons, "ranked_by_fit_error": ranked,
    }
    with args.output.open("x") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    for name, result in comparisons.items():
        grasp = f"{len(result['placed_cells'])}/9 placements"
        print(f"{name} | {grasp} | guard {'pass' if result['passes_guard'] else 'reject'}")
        for arm in arms:
            rows = [result["cases"][label] for label in arm.cases if "error" not in result["cases"][label]]
            if rows:
                overlap = max(row["peak_overlap_m"] for row in rows)
                force = max(row["peak_normal_force_n"] for row in rows)
                print(f"  {arm.arm}: max {overlap * 1000:.2f} mm, {force:.1f} N across {len(rows)} reaches")
    if ranked:
        print(f"Best fit among passing settings: {ranked[0]}")
    print(f"Report: {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="output directory from multi_arm_rl.py train")
    parser.add_argument("output", type=Path, help="fresh JSON report path")
    parser.add_argument("--arm-project", type=Path, default=Path.home() / "so101-leap-simulation")
    parser.add_argument("--cases-per-arm", type=int, default=4, help="maximum learned test reaches per arm")
    parser.add_argument("--contact-ms", nargs="+", type=float, default=[24., 16.])
    parser.add_argument("--contact-force-n", dest="force_threshold_n", type=float, default=1.)
    parser.add_argument("--reference", type=Path, help="measured motion, contact duration, and/or normal force JSON")
    args = parser.parse_args()
    try:
        if args.cases_per_arm < 1 or not np.isfinite(args.force_threshold_n) or args.force_threshold_n <= 0:
            raise ValueError("Use at least one case per arm and a positive force threshold.")
        if any(not np.isfinite(ms) or ms <= 0 for ms in args.contact_ms):
            raise ValueError("Contact time constants must be finite and positive.")
        check_settings(args)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError, mujoco.FatalError) as error:
        parser.exit(2, f"Error: {error}\n")


if __name__ == "__main__":
    main()
