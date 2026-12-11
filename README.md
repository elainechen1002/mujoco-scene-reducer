# SceneSieve

Evaluate MuJoCo policies on repeatable scenes and replay their failures. SceneSieve measures unexpected contacts, highlights them in the native viewer, and reduces supported failures to smaller scenes. Physics runs on CPU.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scene_reduce.py demo rail-demo --verbose
# rail-demo/rail-reduced.xml, 44 geoms down to 2
.venv/bin/mjpython scene_reduce.py island scenes/rail-original.xml
```

## What runs

| Area | Behavior |
| --- | --- |
| Reduction | Remove batches of MJCF bodies, geoms, and frames, then try single deletions. A candidate must compile and reproduce the check from a fresh state on every repeat. |
| Checks | Measure body height or the gap along one axis between two world-aligned boxes. Keep named dependencies with `--keep`. |
| Interference | Measure overlap intervals for aligned boxes and MuJoCo contact depth for other rigid shapes. `--pair` explicitly watches named geoms even if contact response is disabled. `--body-pair` selects collision geoms on two bodies. |
| Viewers | Draw coral outlines in the native MuJoCo viewport or the Studio WebViewer. `scan` reports peak depth by pair without opening a window. |
| Arm search | Train one tabular policy per robot in separate CPU processes. Replay the two saved trajectories in separate native windows. |
| Contact regression | Reuse learned test reaches to compare contact settings. Reject changes that lose ordinary placements and score against measurements when supplied. |
| Policy evaluation | Score task completion and unexpected contacts on shared seeded MuJoCo scenes. Save failures with the scene and controls for verified replay. |

## Policy evaluation

Compare two checkpoints on the same task, or supply a Python adapter for your own policy. SceneSieve reports task completion, success within the contact limit, and unexpected contact pairs. The evaluation interface follows the task and policy split used by [RoboCurve's Inspect Robots](https://github.com/robocurve/inspect-robots#python-api).

Use MuJoCo 3.3.7 from `requirements-viewer.txt`. The built-in SO-101 task uses the local placement project and its saved checkpoints. It holds the target, pickup perturbation, and occupied squares fixed across policies.

```sh
arm_project="$HOME/so101-leap-simulation"
run_dir=$(mktemp -d)
.venv-viewer/bin/python policy_eval.py so101 "$run_dir/so101" \
  --policy scripted=demonstration \
  --policy "trained=$arm_project/placement-policy.json" \
  --policy "user-trained=$arm_project/placement-user-policy.json"
```

The task allows gripper–block and normal support contacts. With seed 20261211, the scripted baseline completed 11/27 placements, the trained checkpoint completed 25/27, and the user-trained checkpoint completed 27/27. SceneSieve observed no unexpected contact above 2 mm on those scenes.

### Bring a model and a task

```sh
.venv-viewer/bin/python policy_eval.py run "$run_dir/custom" --task examples.slide_eval:task \
  --policy direct=examples.slide_eval:direct --policy detour=examples.slide_eval:detour --episodes 5
.venv-viewer/bin/mjpython policy_eval.py replay "$run_dir/custom/episodes/direct/000/case.json"
```

A task factory builds a `Task` with its `MjModel`, seeded reset, horizon, success check, and expected collision pairs. A policy factory receives the model and returns a callable. Each tick passes the instruction, joint state, and time to the policy. The adapter returns one actuator command per actuator. Supply additional observations such as camera images with `Task.observe` and handle checkpoint loading and preprocessing in the policy adapter.

Each run writes `report.md` and `report.json`. Failed episodes include the compiled scene, initial integration state, actions, and contact timestamps. Replay steps a fresh `MjData` and checks the recorded physics and contacts. Add `--headless` for a terminal check or `--grader examples.slide_eval:grader` to recompute task success from the replayed final state. Keep the run directory together when sharing its episodes.

For a simulator loop you already own, instantiate `EpisodeRecorder(model, data)` from `mujoco_episode` after reset. Call `recorder.step()` to step and capture, or `recorder.observe_step()` after each existing `mj_step`. Save with `recorder.save(output, task_success=success)`. For a controller that changes user inputs during a step, capture them beforehand and pass them to `observe_step(inputs=...)`.

## Parallel arm search

Use MuJoCo 3.3.7 for both arms. The SO-101 uses the [placement scene and controller](https://github.com/elainechen1002/so101-leap-simulation) at commit `60c6024` or later. The xArm 7 uses its stock home keyframe and actuators in [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/ufactory_xarm7).

```sh
python3.12 -m venv .venv-viewer
.venv-viewer/bin/python -m pip install -r requirements-viewer.txt
git clone https://github.com/elainechen1002/so101-leap-simulation.git
git clone https://github.com/google-deepmind/mujoco_menagerie.git

run_dir=$(mktemp -d)
.venv-viewer/bin/python multi_arm_rl.py train "$run_dir/run" \
  --arm-project ./so101-leap-simulation \
  --xarm-scene ./mujoco_menagerie/ufactory_xarm7/scene.xml
.venv-viewer/bin/python multi_arm_rl.py replay "$run_dir/run"
```

On the development Mac, the defaults use `~/so101-leap-simulation` and the Menagerie checkout in `~/Documents/robot-arm`. The runner opens both replays at quarter speed. **Space** pauses, **R** restarts, and **P** jumps to peak overlap. Add `--headless` to rerun both saved cases without windows.

### Results (M5, MuJoCo 3.3.7, seed 101)

| Arm | Target collider | Learned | Random | SceneSieve caught |
| --- | --- | ---: | ---: | ---: |
| SO-101 | Wrist box | 76/80 | 65/80 | 91/95 learned overlap intervals |
| UFACTORY xArm 7 | Left finger pad | 80/80 | 43/80 | 80/80 learned overlap intervals |

Each worker checks a clean reach and a deliberate overlap before the shared training start. Each arm trained on 240 reaches and used the same 80 unseen placements for its learned and random trials. The training intervals overlapped by 3.69 s on this run. Both saved cases reproduced in fresh processes.

The action table chooses −0.12, 0, or +0.12 rad of base rotation at three points during the reach. The inputs are reach stage, previous action, and obstacle side. The reward is one point per reach if a sphere–box reference finds more than 1 mm of penetration. The reference runs at the physics step (4 ms for SO-101, 2 ms for xArm 7). SceneSieve samples contacts every 20 ms. The sphere stays fixed within a reach and responds to the selected collider. Stock gripper–block contacts are tracked separately. [MuJoCo contact pairs](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html#contact-pair)

`parallel.json` records process IDs and wall-clock overlap. Per-arm `summary.json` holds controls and scores. `attempts.jsonl` lists actions, confirmed intervals, and SceneSieve timestamps. Keep `case.json` and `scene.mjb` together for replay.

The original single-arm command remains available as `python so101_rl.py train OUTPUT` with MuJoCo 3.3.7.

## Contact regression

```sh
.venv-viewer/bin/python contact_regression.py "$run_dir/run" "$run_dir/contacts.json" \
  --arm-project ./so101-leap-simulation
```

For each arm, the tool runs the saved control stream at up to four obstacle placements that the learned policy reached during testing with that same action sequence. It verifies the logged baseline peaks before comparing settings. The report gives overlap, normal force and impulse, time above a force threshold, and tool-tip motion error against the baseline. It also reruns the trained SO-101 placement policy across all nine board squares. Losing any successful baseline placement rejects the setting.

| Setting | Worst SO-101 overlap | Worst xArm 7 overlap | Peak xArm 7 force | SO-101 placements |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 2.52 mm | 3.66 mm | 59.2 N | 9/9 |
| Half timestep | 2.26 mm | 3.45 mm | 58.9 N | 8/9, rejected |
| 24 ms obstacle time constant | 1.86 mm | 2.71 mm | 65.8 N | 9/9 |
| 16 ms obstacle time constant | 1.24 mm | 1.82 mm | 81.8 N | 9/9 |

These are simulator measurements, with a 1 N contact threshold. For hardware calibration, add `--reference measurements.json` and use the same reach, obstacle placement, tool frame, and force threshold as the physical recording. The file can supply tool positions, contact duration, peak normal force, or any combination. Tolerances scale the errors before ranking. Fit cases rank the settings that preserve the placement task. Validation cases report separate errors.

An example reference file with illustrative measurements in SI units:

```json
{
  "source": "instrumented fixture run 1",
  "tolerances": {
    "motion_rmse_m": 0.002,
    "contact_duration_s": 0.01,
    "peak_normal_force_n": 5
  },
  "cases": {
    "so101/43": {
      "split": "fit",
      "tip_xyz_m": [[0.00, 0.208, -0.110, 0.148], [0.02, 0.208, -0.110, 0.148]],
      "contact_duration_s": 0.14
    },
    "xarm7/77": {"split": "validation", "peak_normal_force_n": 55.0}
  }
}
```

Use `--contact-ms 24 20 16` to test a different grid. The command writes a report and leaves the simulated model files available as the baseline.

## Inspect another scene

```sh
.venv/bin/python scene_reduce.py scan scenes/rail-original.xml --limit-mm 10 --steps 1000
.venv-viewer/bin/mjpython scene_reduce.py island mujoco_menagerie/ufactory_xarm7/scene.xml \
  --keyframe home --limit-mm 2
.venv-viewer/bin/python scene_reduce.py scan mujoco_menagerie/ufactory_xarm7/scene.xml \
  --keyframe home --limit-mm 2 --steps 500
```

`scan` checks the initial pose by default. With `--steps` it also measures the rollout. Exit status 0 means clear, 1 means a pair exceeded the limit, and 2 means a command error. In the viewer, **Space** plays or pauses and **R** resets. When a collider is hidden, the live viewer can outline its visible link.

For a running Python environment, sample its existing `MjData` after stepping. The monitor uses scratch state and returns geom IDs with depth in meters.

```python
from interference_monitor import InterferenceMonitor

monitor = InterferenceMonitor(model, limit=0.002)
overlaps = monitor.sample(data)  # after mj_step
```

Call `interference_outline.draw_highlights(viewer.user_scn, model, monitor.pose, overlaps)` under a passive viewer lock and sync after releasing it.

### Studio WebViewer

```sh
python3.12 -m venv .venv-studio
.venv-studio/bin/python -m pip install -r requirements-studio.txt
.venv-studio/bin/python scene_reduce.py island scenes/rail-original.xml --web
```

Studio connects over localhost to MuJoCo in the Python process. Load the same add-on into an existing Studio launch with `--plugins=/path/to/interference_island.py`. [MuJoCo Studio web viewers](https://mujoco.readthedocs.io/en/4.1.0/studio/web_viewers.html)

## Contact fixtures (MuJoCo 3.1.6)

[![Rail stop replay showing the original scene, reduction, and control](rail-stop.jpg)](rail-stop.mp4)

| Fixture | Geoms | Peak before / after reduction | Control |
| --- | ---: | ---: | ---: |
| Rail stop | 44 → 2 | 108.725 / 108.725 mm | 5.474 mm |
| Shelf drop | 23 → 2 | 71.746 / 71.746 mm | 3.402 mm |
| Sliding gauge | 5 → 2 | 80 / 80 mm | 50 mm minimum clearance |

```sh
.venv/bin/python scene_reduce.py check scenes/rail-reduced.xml \
  --box-geom carriage_face --other-geom stop --gap-axis=-x \
  --max-penetration 0.025 --steps 1000 --expect fail
.venv/bin/python -m unittest discover -s tests
```

The gauge can run live with `watch` or be moved by hand with `watch --manual`. Manual mode selects the box with **1** or **2**, moves it in XY with the arrow keys, and moves it in Z with **Page Up** or **Page Down**. The full [contact fixture notes](docs/contact-fixtures.md) preserve the reduction commands, passing controls, replay settings, and the original MuJoCo 3.0.0 versus 3.1.6 height check.
