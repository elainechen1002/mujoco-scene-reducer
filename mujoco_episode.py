"""Capture and verify an episode from a running MuJoCo environment."""

import json
import os
from pathlib import Path

import mujoco
import numpy as np

from interference_monitor import InterferenceMonitor, geom_label


INITIAL = mujoco.mjtState.mjSTATE_INTEGRATION
INPUTS = mujoco.mjtState.mjSTATE_USER
PHYSICS = mujoco.mjtState.mjSTATE_FULLPHYSICS
FORMAT_VERSION = 1


def state_vector(model, data, signature):
    values = np.empty(mujoco.mj_stateSize(model, signature))
    mujoco.mj_getState(model, data, values, signature)
    return values


class EpisodeRecorder:
    """Capture one uninterrupted rollout at the physics timestep."""

    def __init__(self, model, data, *, limit_mm=2., expected_pairs=()):
        self.model = model
        self.data = data
        self.warnings = data.warning.number.copy()
        self.limit_mm = float(limit_mm)
        self.monitor = InterferenceMonitor(model, self.limit_mm / 1000)
        self.expected = set()
        for first, second in expected_pairs:
            pair = tuple(sorted(model.geom(item).id if isinstance(item, str) else int(item)
                                for item in (first, second)))
            if not (0 <= pair[0] < pair[1] < model.ngeom):
                raise ValueError(f"Expected pair must name two distinct geoms. Got {first!r}, {second!r}.")
            self.expected.add(pair)
        self.timestep = float(model.opt.timestep)
        self.initial = state_vector(model, data, INITIAL)
        self.inputs = []
        self.physics = [state_vector(model, data, PHYSICS)]
        self.times = [float(data.time)]
        self.hits = [self.monitor.sample(data)]

    def capture_inputs(self):
        return state_vector(self.model, self.data, INPUTS)

    def step(self):
        inputs = self.capture_inputs()
        mujoco.mj_step(self.model, self.data)
        self.observe_step(inputs=inputs)

    def observe_step(self, *, inputs=None):
        """Call after one mj_step. Pass pre-step inputs if they change during the step."""
        model, data = self.model, self.data
        if model.opt.timestep != self.timestep or not np.isclose(
            data.time - self.times[-1], self.timestep, rtol=0, atol=1e-9,
        ):
            raise RuntimeError("Record after each physics step with a fixed timestep and no resets.")
        if np.any(data.warning.number != self.warnings):
            raise RuntimeError("MuJoCo reported a warning during the episode.")
        self.inputs.append(self.capture_inputs() if inputs is None else np.asarray(inputs).copy())
        self.physics.append(state_vector(model, data, PHYSICS))
        self.times.append(float(data.time))
        self.hits.append(self.monitor.sample(data))

    def unexpected_at(self, frame):
        return tuple(hit for hit in self.hits[frame] if hit.pair not in self.expected)

    def result(self, task_success=None):
        pairs = {}
        first_unexpected = None
        peak_unexpected = 0.
        expected_frames = unexpected_frames = 0
        for step, hits in enumerate(self.hits):
            for hit in hits:
                entry = pairs.get(hit.pair)
                if entry is None:
                    entry = {
                        "geoms": [geom_label(self.model, geom) for geom in hit.pair],
                        "expected": hit.pair in self.expected,
                        "first_s": self.times[step], "peak_mm": 0., "samples": 0,
                    }
                    pairs[hit.pair] = entry
                entry["last_s"] = self.times[step]
                entry["peak_mm"] = max(entry["peak_mm"], hit.depth * 1000)
                entry["samples"] += 1
                if not entry["expected"]:
                    if first_unexpected is None:
                        first_unexpected = step
                    peak_unexpected = max(peak_unexpected, hit.depth * 1000)
            expected_frames += any(hit.pair in self.expected for hit in hits)
            unexpected_frames += any(hit.pair not in self.expected for hit in hits)
        return {
            "task_success": None if task_success is None else bool(task_success),
            "passed": None if task_success is None else bool(task_success) and not unexpected_frames,
            "physics_steps": len(self.inputs),
            "expected_contact_frames": expected_frames, "unexpected_contact_frames": unexpected_frames,
            "first_unexpected_step": first_unexpected,
            "first_unexpected_s": None if first_unexpected is None else self.times[first_unexpected],
            "peak_unexpected_mm": peak_unexpected,
            "pairs": [pairs[pair] for pair in sorted(pairs)],
        }

    def save(self, folder, *, task_success=None, metadata=None, model_path=None):
        """Write a replay bundle, optionally sharing an already saved compiled scene."""
        if not self.inputs:
            raise ValueError("Record at least one physics step before saving an episode.")
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=False)
        if model_path is None:
            model_path = folder / "scene.mjb"
            mujoco.mj_saveModel(self.model, str(model_path), None)
        else:
            model_path = Path(model_path).resolve(strict=True)
        np.savez_compressed(
            folder / "trajectory.npz", initial=self.initial,
            inputs=np.stack(self.inputs), physics=np.stack(self.physics),
        )
        case = {
            "format": FORMAT_VERSION, "mujoco": mujoco.__version__,
            "scene": os.path.relpath(model_path, folder), "timestep_s": self.timestep,
            "trajectory": "trajectory.npz", "limit_mm": self.limit_mm,
            "expected_pairs": sorted(self.expected),
            "metadata": metadata or {}, "result": self.result(task_success),
        }
        manifest = folder / "case.json"
        manifest.write_text(json.dumps(case, indent=2, allow_nan=False) + "\n")
        return manifest


def replay_episode(manifest, *, for_viewer=False):
    """Run recorded inputs through a fresh MjData and check the trajectory and detections."""
    manifest = Path(manifest)
    case = json.loads(manifest.read_text())
    if case.get("format") != FORMAT_VERSION or case.get("mujoco") != mujoco.__version__:
        raise ValueError(f"Replay requires episode format {FORMAT_VERSION} and MuJoCo {case.get('mujoco')}.")
    model = mujoco.MjModel.from_binary_path(str(manifest.parent / case["scene"]))
    data = mujoco.MjData(model)
    with np.load(manifest.parent / case["trajectory"], allow_pickle=False) as trajectory:
        initial, inputs, expected = (trajectory[name] for name in ("initial", "inputs", "physics"))
    if (
        initial.shape != (mujoco.mj_stateSize(model, INITIAL),)
        or inputs.shape != (case["result"]["physics_steps"], mujoco.mj_stateSize(model, INPUTS))
        or expected.shape != (len(inputs) + 1, mujoco.mj_stateSize(model, PHYSICS))
        or model.opt.timestep != case["timestep_s"]
    ):
        raise ValueError("The trajectory dimensions or timestep do not match the compiled model.")
    mujoco.mj_setState(model, data, initial, INITIAL)
    recorder = EpisodeRecorder(model, data, limit_mm=case["limit_mm"], expected_pairs=case["expected_pairs"])
    if not np.array_equal(recorder.physics[0], expected[0]):
        raise RuntimeError("The trace does not match its recorded initial physics state.")
    states = [initial] if for_viewer else []
    for step, commands in enumerate(inputs, 1):
        mujoco.mj_setState(model, data, commands, INPUTS)
        mujoco.mj_step(model, data)
        recorder.observe_step(inputs=commands)
        if not np.allclose(recorder.physics[-1], expected[step], atol=1e-9, rtol=1e-8):
            raise RuntimeError(f"The physics trace diverged at step {step}, {data.time:.4f} s.")
        if for_viewer:
            states.append(state_vector(model, data, INITIAL))
    measured = recorder.result(case["result"]["task_success"])
    saved = case["result"]
    for key in ("first_unexpected_step", "expected_contact_frames", "unexpected_contact_frames", "passed"):
        if measured[key] != saved[key]:
            raise RuntimeError(f"Replay changed {key} from {saved[key]} to {measured[key]}.")
    if not np.isclose(measured["peak_unexpected_mm"], saved["peak_unexpected_mm"], atol=1e-6, rtol=0):
        raise RuntimeError("Replay changed the peak unexpected penetration.")
    if len(measured["pairs"]) != len(saved["pairs"]):
        raise RuntimeError("Replay changed the number of contact pairs over the threshold.")
    for actual, original in zip(measured["pairs"], saved["pairs"], strict=True):
        if any(actual[key] != original[key] for key in ("geoms", "expected", "samples")) or not np.allclose(
            [actual[key] for key in ("first_s", "last_s", "peak_mm")],
            [original[key] for key in ("first_s", "last_s", "peak_mm")], atol=1e-6, rtol=0,
        ):
            raise RuntimeError(f"Replay changed contact measurements for {original['geoms']}.")
    mujoco.mj_forward(model, data)
    return case, model, data, recorder, states
