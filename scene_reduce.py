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

from interference_monitor import InterferenceMonitor, box_bounds, geom_label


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
    ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) for name in (check.box, check.other)])
    if min(ids) < 0 or ids[0] == ids[1]:
        raise SceneError("Choose two distinct named geoms for the box gap check.")
    if any(model.geom_type[index] != mujoco.mjtGeom.mjGEOM_BOX for index in ids):
        raise SceneError("The box gap check requires two box geoms.")
    box, other = ids
    axis = "xyz".index(check.axis[1])
    direction = 1 if check.axis[0] == "+" else -1
    half_sizes = model.geom_size[ids]
    initial = mujoco.MjData(model)
    mujoco.mj_kinematics(model, initial)
    start_offset = initial.geom_xpos[box, axis] - initial.geom_xpos[other, axis]
    if direction * start_offset < -1e-12:
        raise SceneError("The box starts on the opposite side from the specified gap axis.")

    def read_gap(data: mujoco.MjData) -> float:
        lows, highs, aligned = box_bounds(data, ids, half_sizes)
        if not aligned.all():
            raise SceneError("The box gap check requires world-aligned faces.")
        gaps = lows.max(axis=0) - highs.min(axis=0)
        if gaps.max() >= -1e-12:
            return float(np.linalg.norm(np.maximum(gaps, 0)))
        return float(gaps[axis])

    return read_gap


def measurement_reader(model: mujoco.MjModel, check: Check) -> Callable[[mujoco.MjData], float]:
    if isinstance(check, BoxGapCheck):
        return box_gap_reader(model, check)

    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, check.body)
    if body_id <= 0:
        raise SceneError(f"No body named {check.body!r} in the compiled model.")

    def read_height(data: mujoco.MjData) -> float:
        return float(data.xpos[body_id, 2])

    return read_height


def starting_value(data: mujoco.MjData, read_value: Callable[[mujoco.MjData], float], check: Check) -> float:
    start = read_value(data)
    gap_check = isinstance(check, BoxGapCheck)
    if not math.isfinite(start) or start < (0 if gap_check else check.below):
        raise SceneError(
            "The box pair must start with a finite, nonnegative gap." if gap_check else
            "The body's starting height must be finite and at or above the threshold."
        )
    return start


def sample_step(
    model: mujoco.MjModel, data: mujoco.MjData, read_value: Callable[[mujoco.MjData], float], step: int,
) -> float:
    mujoco.mj_step(model, data)
    # mj_step integrates qpos after computing the Cartesian transforms.
    mujoco.mj_kinematics(model, data)
    value = read_value(data)
    if not math.isfinite(value):
        raise SceneError(f"Non-finite measurement at step {step}.")
    return value


def measure(model: mujoco.MjModel, read_value: Callable[[mujoco.MjData], float], check: Check) -> Measurement:
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    start = starting_value(data, read_value, check)
    gap_check = isinstance(check, BoxGapCheck)
    value = minimum = start
    min_step = 0
    first_below = first_overlap = None
    for step in range(1, check.steps + 1):
        value = sample_step(model, data, read_value, step)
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
        read_value = measurement_reader(model, check)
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


def load_simulation(scene: Path, keyframe: str | None):
    path = str(scene.resolve(strict=True))
    if scene.suffix.lower() == ".mjb":
        model = mujoco.MjModel.from_binary_path(path)
    else:
        model = mujoco.MjModel.from_xml_path(path)
    data = mujoco.MjData(model)
    key = None
    if keyframe is not None:
        key = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_KEY, keyframe)
        if key < 0:
            raise SceneError(f"Unknown keyframe {keyframe!r}.")
        mujoco.mj_resetDataKeyframe(model, data, key)
    mujoco.mj_forward(model, data)
    return model, data, key


def scan_scene(scene, limit, pairs, body_pairs, keyframe, steps) -> int:
    model, data, _ = load_simulation(scene, keyframe)
    monitor = InterferenceMonitor(model, limit, pairs, body_pairs=body_pairs)
    peaks = {}
    for step in range(steps + 1):
        for hit in monitor.sample(data):
            previous = peaks.get(hit.pair)
            if previous is None or hit.depth > previous[0].depth:
                peaks[hit.pair] = (hit, data.time)
        if step < steps:
            mujoco.mj_step(model, data)
    if data.warning.number.any():
        raise SceneError("MuJoCo reported a simulation warning during the scan.")
    print(f"{model.ngeom} geoms | {steps} steps | {len(peaks)} overlapping pairs above {limit * 1000:g} mm")
    for hit, time in sorted(peaks.values(), key=lambda record: record[0].depth, reverse=True):
        print(format_overlap(model, hit, time))
    return 1 if peaks else 0


def format_overlap(model, hit, time):
    first, second = (geom_label(model, geom_id) for geom_id in hit.pair)
    return f"{time:8.3f} s | {hit.depth * 1000:8.2f} mm | {first} + {second} | {hit.source}"


def run_island(scene, limit, pairs, body_pairs, keyframe, *, web=False) -> None:
    if not web:
        run_native_highlights(scene, limit, pairs, body_pairs, keyframe)
        return

    try:
        from mujoco.studio import app, launch_web, viewer_protocol
    except ImportError as error:
        raise SceneError("Install MuJoCo Studio in a separate environment with requirements-studio.txt.") from error

    from interference_island import InterferenceDetector, InterferenceIsland

    config = viewer_protocol.ViewerConfig(gfx="web", private=True, open_browser=True)
    detector = InterferenceDetector(limit, pairs, body_pairs=body_pairs)
    plugins = [app.App(), *app.SIM_PLUGINS, detector, InterferenceIsland()]
    if keyframe is None:
        launch_web.run(config, model_path=str(scene.resolve(strict=True)), plugins=plugins)
    else:
        model, data, _ = load_simulation(scene, keyframe)
        launch_web.run(config, model=model, data=data, plugins=plugins)


def run_native_highlights(scene, limit, pairs, body_pairs, keyframe) -> None:
    from queue import Empty, SimpleQueue
    from time import monotonic, sleep

    try:
        import glfw
        from mujoco import viewer
    except ImportError as error:
        raise SceneError("Install the desktop viewer dependencies with requirements.txt.") from error

    from interference_outline import draw_highlights

    model, data, initial_key = load_simulation(scene, keyframe)
    monitor = InterferenceMonitor(model, limit, pairs, body_pairs=body_pairs)
    timestep = model.opt.timestep
    keys = SimpleQueue()
    paused = True
    step_budget = 0.0
    previous_hits = set()

    with viewer.launch_passive(
        model, data, key_callback=keys.put, show_left_ui=False, show_right_ui=model.nu > 0,
    ) as live:
        print("MuJoCo highlights | Space plays or pauses | R resets", flush=True)
        overlay = live.user_scn
        previous_frame = monotonic()
        while live.is_running():
            frame_start = monotonic()
            with live.lock():
                while True:
                    try:
                        key = keys.get_nowait()
                    except Empty:
                        break
                    if key == glfw.KEY_SPACE:
                        paused = not paused
                        previous_frame = frame_start
                    elif key == glfw.KEY_R:
                        if keyframe is None:
                            mujoco.mj_resetData(model, data)
                        else:
                            mujoco.mj_resetDataKeyframe(model, data, initial_key)
                        mujoco.mj_forward(model, data)
                        step_budget = 0.0
                        previous_frame = frame_start
                        previous_hits.clear()

                if not paused:
                    step_budget += min(0.05, frame_start - previous_frame)
                    while step_budget >= timestep:
                        mujoco.mj_step(model, data)
                        step_budget -= timestep

                hits = monitor.sample(data)
                draw_highlights(overlay, model, monitor.pose, hits, geomgroup=live.opt.geomgroup)
                for hit in hits:
                    if hit.pair not in previous_hits:
                        print(format_overlap(model, hit, data.time), flush=True)
                previous_hits = {hit.pair for hit in hits}

            live.sync()
            previous_frame = frame_start
            sleep(max(0, 1 / 60 - (monotonic() - frame_start)))


def translate_geometry(
    model: mujoco.MjModel, data: mujoco.MjData, geom_id: int, world_delta: np.ndarray,
) -> None:
    body_rotation = data.xmat[model.geom_bodyid[geom_id]].reshape(3, 3)
    # Moving a geom off its body origin invalidates the compiled same-frame shortcut.
    model.geom_sameframe[geom_id] = 0
    model.geom_pos[geom_id] += body_rotation.T @ world_delta
    mujoco.mj_kinematics(model, data)


def watch(xml: str, check: Check, speed: float, manual: bool) -> None:
    from queue import Empty, SimpleQueue
    from time import monotonic, sleep

    import glfw
    from mujoco import viewer

    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    read_value = measurement_reader(model, check)
    mujoco.mj_forward(model, data)
    step = 0
    latest = minimum = starting_value(data, read_value, check)
    paused = failed = touched = False
    timestep = model.opt.timestep
    is_gap = isinstance(check, BoxGapCheck)
    keys = SimpleQueue()

    if manual:
        geom_names = [name for _, name in check.anchors]
        geom_ids = [model.geom(name).id for name in geom_names]
        original_positions = model.geom_pos[geom_ids].copy()
        selected = 0
        directions = {
            glfw.KEY_LEFT: (-1, 0, 0), glfw.KEY_RIGHT: (1, 0, 0),
            glfw.KEY_DOWN: (0, -1, 0), glfw.KEY_UP: (0, 1, 0),
            glfw.KEY_PAGE_DOWN: (0, 0, -1), glfw.KEY_PAGE_UP: (0, 0, 1),
        }

    def readout() -> tuple[str, str]:
        if is_gap:
            magnitude = f"{abs(latest) * 1000:.1f} mm"
            current = f"Overlap {magnitude}" if latest < 0 else f"Clearance {magnitude}"
            detail = f"Peak {max(0, -minimum) * 1000:.1f} mm | Limit {-check.below * 1000:g} mm"
        else:
            current = f"Height {latest:.3f} m"
            detail = f"Lowest {minimum:.3f} m | Limit {check.below:g} m"
        return current, detail

    with viewer.launch_passive(model, data, key_callback=keys.put, show_left_ui=False, show_right_ui=False) as live:
        scene = live.user_scn
        with live.lock():
            live.cam.azimuth = 135
            live.cam.elevation = -29
            scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            scene.ngeom = 3
            size = np.zeros(3)
            orientation = np.eye(3).ravel()
            color = np.ones(4, dtype=np.float32)
            for index in range(scene.ngeom):
                position = model.stat.center.copy()
                position[2] += (0.31 - index * 0.055) * model.stat.extent
                mujoco.mjv_initGeom(
                    scene.geoms[index], mujoco.mjtGeom.mjGEOM_LABEL, size, position, orientation, color,
                )

        if manual:
            print("Manual MuJoCo | 1/2 select | Arrows move in XY | Page Up/Down moves Z | R resets", flush=True)
        else:
            print("Live MuJoCo | Space pauses or resumes | R restarts | Close the window to exit", flush=True)
        started = monotonic()
        while live.is_running():
            frame_start = monotonic()
            with live.lock():
                while True:
                    try:
                        key = keys.get_nowait()
                    except Empty:
                        break
                    if key == glfw.KEY_R:
                        if manual:
                            model.geom_pos[geom_ids] = original_positions
                        mujoco.mj_resetData(model, data)
                        mujoco.mj_forward(model, data)
                        step = 0
                        latest = minimum = starting_value(data, read_value, check)
                        paused = failed = touched = False
                        started = frame_start
                    elif manual:
                        if key in (glfw.KEY_1, glfw.KEY_2):
                            selected = key - glfw.KEY_1
                        elif key in directions:
                            translate_geometry(model, data, geom_ids[selected], 0.025 * np.array(directions[key]))
                            latest = read_value(data)
                            minimum = min(minimum, latest)
                            current, _ = readout()
                            print(f"{geom_names[selected]} | {current}", flush=True)
                    elif key == glfw.KEY_SPACE and step < check.steps:
                        paused = not paused
                        started = frame_start - step * timestep / speed

                if not manual and not paused:
                    target = min(check.steps, int((frame_start - started) * speed / timestep))
                    while step < target:
                        step += 1
                        latest = sample_step(model, data, read_value, step)
                        minimum = min(minimum, latest)
                        if is_gap and latest < 0 and not touched:
                            touched = True
                            print(f"{data.time:.3f} s | First overlap", flush=True)
                        if latest < check.below and not failed:
                            failed = True
                            print(f"{data.time:.3f} s | Limit crossed", flush=True)
                        if step == check.steps:
                            if data.warning.number.any() or not math.isclose(data.time, step * timestep):
                                raise SceneError("MuJoCo reported a simulation warning or reset the simulation clock.")
                            _, detail = readout()
                            print(f"{'FAIL' if failed else 'PASS'} | {detail}", flush=True)

                current, detail = readout()
                if manual:
                    scene.geoms[0].label = f"Selected {geom_names[selected]}"
                    scene.geoms[2].label = f"{'OVER LIMIT' if latest < check.below else 'WITHIN LIMIT'} | {-check.below * 1000:g} mm"
                else:
                    outcome = "FAIL" if failed else "PASS" if step == check.steps else "PAUSED" if paused else "RUNNING"
                    scene.geoms[0].label = f"{outcome} | {step * timestep:.3f} s"
                    scene.geoms[2].label = detail
                scene.geoms[1].label = current
            live.sync()
            sleep(max(0, 1 / 60 - (monotonic() - frame_start)))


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
    common.add_argument("--steps", type=int, help="number of simulation steps")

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
    for command in (check_parser, reduce_parser):
        command.add_argument("--repeat", type=int, default=3, help="fresh simulations per candidate (default: 3)")
    watch_parser = commands.add_parser("watch", parents=[common], help="run the check in the live MuJoCo viewer")
    watch_parser.add_argument("--speed", type=float, default=1.0, help="simulation speed (default: 1, real time)")
    watch_parser.add_argument("--manual", action="store_true", help="move the two box geoms by hand with live measurements")
    watch_parser.set_defaults(repeat=1)
    demo_parser = commands.add_parser("demo", help="reduce and verify the rail-stop fixture")
    demo_parser.add_argument("output_dir", type=Path, help="a fresh directory for the reduced XML and replay")
    demo_parser.add_argument("--video", action="store_true", help="render an MP4 of the original, reduced, and control runs")
    demo_parser.add_argument("--ffmpeg", default="ffmpeg", help="path to FFmpeg for video")
    demo_parser.add_argument("--verbose", action="store_true", help="show each attempted deletion")
    overlap_options = argparse.ArgumentParser(add_help=False)
    overlap_options.add_argument("scene", type=Path, help="MJCF, URDF, or compiled MuJoCo model")
    overlap_options.add_argument("--limit-mm", type=float, default=10.0, help="alert depth in mm (default: 10)")
    overlap_options.add_argument("--keyframe", help="start from a named MJCF keyframe")
    overlap_options.add_argument(
        "--pair", action="append", nargs=2, default=[], metavar=("GEOM", "GEOM"),
        help="also measure these two named geoms even if collision response is disabled",
    )
    overlap_options.add_argument(
        "--body-pair", action="append", nargs=2, default=[], metavar=("BODY", "BODY"),
        help="also measure collision geoms on these two named bodies",
    )
    island_parser = commands.add_parser(
        "island", parents=[overlap_options], help="open MuJoCo with in-scene interference highlights",
    )
    island_parser.add_argument("--web", action="store_true", help="use the Studio browser viewer on localhost")
    scan_parser = commands.add_parser("scan", parents=[overlap_options], help="measure interfering pairs headlessly")
    scan_parser.add_argument("--steps", type=int, default=0, help="physics steps after checking the starting pose")

    args = parser.parse_args()
    if args.command in ("island", "scan"):
        if not math.isfinite(args.limit_mm) or args.limit_mm < 0:
            parser.error("--limit-mm must be finite and nonnegative")
        if args.command == "scan" and args.steps < 0:
            parser.error("--steps must be nonnegative")
        options = (args.scene, args.limit_mm / 1000, args.pair, args.body_pair, args.keyframe)
        try:
            if args.command == "scan":
                return scan_scene(*options, steps=args.steps)
            run_island(*options, web=args.web)
        except KeyboardInterrupt:
            pass
        except (SceneError, OSError, mujoco.FatalError, RuntimeError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 2
        return 0
    if args.command == "demo":
        try:
            run_rail_demo(args.output_dir, args.video, args.ffmpeg, args.verbose)
        except (SceneError, ET.ParseError, OSError, RuntimeError, ValueError) as error:
            print(f"Error: {error}", file=sys.stderr)
            return 2
        return 0

    manual = args.command == "watch" and args.manual
    if args.steps is None and manual:
        args.steps = 1
    if args.steps is None or args.steps < 1 or args.repeat < 1:
        parser.error("--steps and --repeat must be positive")
    if args.command == "watch" and (not math.isfinite(args.speed) or args.speed <= 0):
        parser.error("--speed must be finite and positive")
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
        if manual:
            parser.error("--manual requires the box gap check")

    try:
        root = read_scene(args.scene)
        xml = ET.tostring(root, encoding="unicode")
        if args.command == "watch":
            try:
                watch(xml, check, args.speed, manual)
            except KeyboardInterrupt:
                pass
            return 0
        baseline = evaluate(xml, check)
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
    except (SceneError, ET.ParseError, OSError, mujoco.FatalError, RuntimeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
