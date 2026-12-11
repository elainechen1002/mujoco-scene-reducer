#!/usr/bin/env python3
"""Reduce self-contained MuJoCo scenes using a height or box-penetration check."""

import argparse
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

import numpy as np

try:
    import mujoco
except ModuleNotFoundError as error:
    raise SystemExit("Install MuJoCo with python -m pip install -r requirements.txt") from error


class SceneError(Exception):
    pass


@dataclass(frozen=True)
class HeightCheck:
    body: str
    below: float
    steps: int
    repeat: int

    @property
    def anchors(self) -> tuple[tuple[str, str], ...]:
        return (("body", self.body),)


@dataclass(frozen=True)
class BoxGapCheck:
    box: str
    other: str
    max_penetration: float
    steps: int
    repeat: int
    axis: str = "+z"

    @property
    def below(self) -> float:
        return -self.max_penetration

    @property
    def anchors(self) -> tuple[tuple[str, str], ...]:
        return (("geom", self.box), ("geom", self.other))


Check = HeightCheck | BoxGapCheck


@dataclass(frozen=True)
class Measurement:
    start: float
    minimum: float
    min_step: int
    final: float
    first_below: int | None
    first_overlap: int | None


@dataclass(frozen=True)
class Result:
    bodies: int
    geoms: int
    timestep: float
    runs: list[Measurement]

    @property
    def outcome(self) -> str:
        outcomes = {run.first_below is not None for run in self.runs}
        if len(outcomes) != 1:
            return "mixed"
        return "fail" if True in outcomes else "pass"


def read_scene(path: Path) -> ET.Element:
    root = ET.parse(path).getroot()
    if root.tag != "mujoco":
        raise SceneError("Expected an MJCF <mujoco> root element.")
    unsupported = {"include", "attach", "replicate", "plugin", "composite", "flexcomp"}
    for node in root.iter():
        if node.tag in unsupported or any(attribute.startswith("file") for attribute in node.attrib):
            raise SceneError(f"<{node.tag}> is unsupported in a self-contained primitive scene.")
    return root


def box_gap_reader(model: mujoco.MjModel, check: BoxGapCheck) -> Callable[[mujoco.MjData], float]:
    ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in (check.box, check.other)]
    if min(ids) < 0 or ids[0] == ids[1]:
        raise SceneError("Choose two distinct named geoms for the box gap check.")
    if any(model.geom_type[index] != mujoco.mjtGeom.mjGEOM_BOX for index in ids):
        raise SceneError("The box gap check requires two box geoms.")
    box, other = ids
    axis = "xyz".index(check.axis[1])
    direction = 1 if check.axis[0] == "+" else -1
    half_sizes = model.geom_size[ids, :, None]
    initial = mujoco.MjData(model)
    mujoco.mj_kinematics(model, initial)
    start_offset = initial.geom_xpos[box, axis] - initial.geom_xpos[other, axis]
    if direction * start_offset < -1e-12:
        raise SceneError("The box starts on the opposite side from the specified gap axis.")

    def read_gap(data: mujoco.MjData) -> float:
        rotations = np.abs(data.geom_xmat[ids].reshape(2, 3, 3))
        alignment = np.rint(rotations)
        if np.any(np.abs(rotations - alignment) > 1e-9):
            raise SceneError("The box gap check requires world-aligned faces.")
        half_extents = (alignment @ half_sizes).reshape(2, 3)
        positions = data.geom_xpos[ids]
        lows, highs = positions - half_extents, positions + half_extents
        gaps = lows.max(axis=0) - highs.min(axis=0)
        if gaps.max() >= -1e-12:
            return float(np.linalg.norm(np.maximum(gaps, 0)))
        return float(gaps[axis])

    return read_gap


def measure(model: mujoco.MjModel, read_value: Callable[[mujoco.MjData], float], check: Check) -> Measurement:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    start = read_value(data)
    gap_check = isinstance(check, BoxGapCheck)
    if not math.isfinite(start) or start < (0 if gap_check else check.below):
        raise SceneError(
            "The box pair must start with a finite, nonnegative gap." if gap_check else
            "The body's starting height must be finite and at or above the threshold."
        )

    value = minimum = start
    min_step = 0
    first_below = first_overlap = None
    for step in range(1, check.steps + 1):
        mujoco.mj_step(model, data)
        # mj_step integrates qpos after computing the Cartesian transforms.
        mujoco.mj_kinematics(model, data)
        value = read_value(data)
        if not math.isfinite(value):
            raise SceneError(f"Non-finite measurement at step {step}.")
        if value < minimum:
            minimum, min_step = value, step
        if gap_check and value < 0 and first_overlap is None:
            first_overlap = step
        if value < check.below and first_below is None:
            first_below = step

    if data.warning.number.any() or not math.isclose(data.time, check.steps * model.opt.timestep):
        raise SceneError("MuJoCo reported a simulation warning or reset the simulation clock.")
    return Measurement(start, minimum, min_step, value, first_below, first_overlap)


def evaluate(xml: str, check: Check) -> Result:
    try:
        model = mujoco.MjModel.from_xml_string(xml)
        if isinstance(check, BoxGapCheck):
            read_value = box_gap_reader(model, check)
        else:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, check.body)
            if body_id <= 0:
                raise SceneError(f"No body named {check.body!r} in the compiled model.")

            def read_value(data: mujoco.MjData) -> float:
                return float(data.xpos[body_id, 2])

        runs = [measure(model, read_value, check) for _ in range(check.repeat)]
    except (mujoco.FatalError, ValueError) as error:
        raise SceneError(str(error)) from error
    return Result(model.nbody - 1, model.ngeom, model.opt.timestep, runs)


def print_result(label: str, result: Result, check: Check) -> None:
    print(
        f"{label} | MuJoCo {mujoco.__version__} | bodies={result.bodies}, geoms={result.geoms} "
        f"| {check.steps} steps ({check.steps * result.timestep:g} s)"
    )
    if isinstance(check, BoxGapCheck):
        print(f"  Fails when {check.box} penetrates {check.other} by more than {check.max_penetration * 1000:g} mm")
    else:
        print(f"  Fails when {check.body} world Z < {check.below} m")
    for index, run in enumerate(result.runs, 1):
        outcome = "FAIL" if run.first_below is not None else "PASS"
        crossing = f", first below at step {run.first_below}" if run.first_below is not None else ""
        if isinstance(check, BoxGapCheck):
            overlap = f"first overlap at step {run.first_overlap}" if run.first_overlap is not None else "clear throughout"
            limit = f", limit exceeded at step {run.first_below}" if run.first_below is not None else ""
            print(
                f"  Run {index} | {outcome}, start gap {run.start * 1000:.3f} mm, "
                f"peak penetration {max(0, -run.minimum) * 1000:.3f} mm at step {run.min_step}, {overlap}{limit}, "
                f"end gap {run.final * 1000:.3f} mm"
            )
        else:
            print(
                f"  Run {index} | {outcome}, start {run.start:.9f} m, "
                f"min {run.minimum:.9f} m at step {run.min_step}, final {run.final:.9f} m{crossing}"
            )


def removal_candidates(root: ET.Element, check: Check, keep: list[str]) -> list[tuple[ET.Element, ET.Element]]:
    nodes = [node for world in root.findall("worldbody") for node in world.iter()]
    parents = {child: node for node in nodes for child in node}
    named = []
    for tag, name in check.anchors:
        targets = [node for node in nodes if node.tag == tag and node.get("name") == name]
        if len(targets) != 1:
            raise SceneError(f"Expected one explicit <{tag}> named {name!r} in worldbody.")
        named.extend(targets)
    for name in keep:
        matches = [node for node in nodes if node.get("name") == name]
        if not matches:
            raise SceneError(f"No object named {name!r} in worldbody.")
        named.extend(matches)

    protected = set()
    for node in named:
        protected.update(node.iter())
        while node in parents:
            node = parents[node]
            protected.add(node)
    return [
        (parent, child)
        for child, parent in parents.items()
        if child.tag in {"body", "geom", "frame"} and child not in protected
    ]


def reduce_scene(root: ET.Element, check: Check, keep: list[str], verbose: bool) -> ET.Element:
    granularity = 1
    trials = accepted = invalid = 0
    while candidates := removal_candidates(root, check, keep):
        batch_size = (len(candidates) + granularity - 1) // granularity
        for offset in range(0, len(candidates), batch_size):
            batch = candidates[offset : offset + batch_size]
            trial = deepcopy(root)
            copies = dict(zip(root.iter(), trial.iter(), strict=True))
            for parent, child in batch:
                copies[parent].remove(copies[child])

            trials += 1
            try:
                result = evaluate(ET.tostring(trial, encoding="unicode"), check)
                outcome = result.outcome
            except SceneError as error:
                invalid += 1
                outcome = f"invalid ({str(error).splitlines()[0]})"

            if verbose:
                names = ", ".join(child.get("name", f"<{child.tag}>") for _, child in batch)
                decision = "removed" if outcome == "fail" else "kept"
                print(f"  Trial {trials}: {decision} [{names}] — {outcome}")
            if outcome == "fail":
                accepted += 1
                root = trial
                granularity = max(1, granularity // 2)
                break
        else:
            if batch_size == 1:
                break
            granularity = min(len(candidates), granularity * 2)

    print(f"Deletion attempts: {trials}. Accepted: {accepted}. Invalid: {invalid}.")
    return root


def save_reduction(root: ET.Element, baseline: Result, output: Path, check: Check, keep: list[str], verbose: bool) -> None:
    if root.find("keyframe") is not None:
        raise SceneError("Reduction does not support keyframes with model-dependent state vectors.")
    if baseline.outcome != "fail":
        raise SceneError("The input must fail consistently before it can be reduced.")

    reduced = reduce_scene(root, check, keep, verbose)
    ET.indent(reduced, space="  ")
    xml = ET.tostring(reduced, encoding="unicode") + "\n"
    result = evaluate(xml, check)
    if result.outcome != "fail":
        raise SceneError("The final XML no longer reproduces the failure.")
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "reduced.xml"
        staged.write_text(xml, encoding="utf-8")
        staged.replace(output)
    print_result(str(output), result, check)


def run_rail_demo(output_dir: Path, video: bool, ffmpeg: str, verbose: bool) -> None:
    if mujoco.__version__ != "3.1.6":
        raise SceneError("The rail demo is pinned to MuJoCo 3.1.6.")
    if video:
        try:
            from render_rail_stop import render
        except ImportError as error:
            raise SceneError("Video requires Pillow. Install it with python -m pip install Pillow.") from error

    scenes = Path(__file__).resolve().parent / "scenes"
    original = scenes / "rail-original.xml"
    control = scenes / "rail-control.xml"
    check = BoxGapCheck("carriage_face", "stop", 0.025, 1000, 3, "-x")
    root = read_scene(original)
    baseline = evaluate(ET.tostring(root, encoding="unicode"), check)
    print_result(str(original), baseline, check)
    control_run = evaluate(ET.tostring(read_scene(control), encoding="unicode"), check)
    if control_run.outcome != "pass":
        raise SceneError("The rail control must pass consistently.")

    output_dir.mkdir(parents=True)
    reduced = output_dir / "rail-reduced.xml"
    save_reduction(root, baseline, reduced, check, [], verbose)
    print_result(str(control), control_run, check)
    if video:
        render(original, reduced, control, check, output_dir / "rail-stop.mp4", ffmpeg)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("scene", type=Path, help="self-contained MJCF scene")
    common.add_argument("--body", help="body whose world Z is measured")
    common.add_argument("--below", type=float, help="body-height threshold in meters")
    common.add_argument("--box-geom", help="world-aligned box geom for the gap check")
    common.add_argument("--other-geom", "--shelf-geom", help="reference box geom for the gap check")
    common.add_argument("--gap-axis", choices=("+x", "-x", "+y", "-y", "+z", "-z"),
                        help="direction from the reference toward the box at the start (default: +z)")
    common.add_argument("--max-penetration", type=float, help="allowed penetration in meters")
    common.add_argument("--steps", required=True, type=int, help="number of simulation steps")
    common.add_argument("--repeat", type=int, default=3, help="fresh simulations per candidate (default: 3)")

    commands = parser.add_subparsers(dest="command", required=True)
    check_parser = commands.add_parser("check", parents=[common], help="measure a scene")
    check_parser.add_argument("--expect", choices=("pass", "fail"), help="exit 0 if the outcome matches")
    reduce_parser = commands.add_parser("reduce", parents=[common], help="save a smaller failing scene")
    reduce_parser.add_argument("output", type=Path, help="path for the reduced MJCF")
    reduce_parser.add_argument(
        "--keep", action="append", default=[], metavar="NAME",
        help="protect a worldbody object by name (repeatable)",
    )
    reduce_parser.add_argument("--verbose", action="store_true", help="show each attempted deletion")
    demo_parser = commands.add_parser("demo", help="reduce and verify the rail-stop fixture")
    demo_parser.add_argument("output_dir", type=Path, help="a fresh directory for the reduced XML and replay")
    demo_parser.add_argument("--video", action="store_true", help="render an MP4 of the original, reduced, and control runs")
    demo_parser.add_argument("--ffmpeg", default="ffmpeg", help="path to FFmpeg for video")
    demo_parser.add_argument("--verbose", action="store_true", help="show each attempted deletion")

    args = parser.parse_args()
    if args.command == "demo":
        try:
            run_rail_demo(args.output_dir, args.video, args.ffmpeg, args.verbose)
        except (SceneError, ET.ParseError, OSError, RuntimeError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 2
        return 0

    if args.steps < 1 or args.repeat < 1:
        parser.error("--steps and --repeat must be positive")
    if any(value is not None for value in (args.box_geom, args.other_geom, args.gap_axis, args.max_penetration)):
        if args.body is not None or args.below is not None:
            parser.error("choose either the box gap check or the body-height check")
        if (not args.box_geom or not args.other_geom or args.max_penetration is None
                or not math.isfinite(args.max_penetration) or args.max_penetration < 0):
            parser.error("give --box-geom, --other-geom, and a finite nonnegative --max-penetration")
        check = BoxGapCheck(
            args.box_geom, args.other_geom, args.max_penetration, args.steps, args.repeat, args.gap_axis or "+z"
        )
    else:
        if not args.body or args.below is None or not math.isfinite(args.below):
            parser.error("give --body and a finite --below, or choose the box gap check")
        check = HeightCheck(args.body, args.below, args.steps, args.repeat)

    try:
        root = read_scene(args.scene)
        baseline = evaluate(ET.tostring(root, encoding="unicode"), check)
        print_result(str(args.scene), baseline, check)
        if baseline.outcome == "mixed":
            raise SceneError("The check gave inconsistent outcomes across repetitions.")
        if args.command == "check":
            expected = args.expect or "pass"
            return 0 if baseline.outcome == expected else 1

        if args.scene.resolve() == args.output.resolve():
            raise SceneError("Choose a different output path to preserve the input scene.")
        save_reduction(root, baseline, args.output, check, args.keep, args.verbose)
        return 0
    except (SceneError, ET.ParseError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
