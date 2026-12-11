# MuJoCo scene reducer

This CPU-only Python CLI shrinks a self-contained MJCF scene while preserving a measured failure. It is ready to run on the Apple M5 in the project’s `.venv`.

## Live interference highlights

Interfering collision shapes get coral outlines directly in the MuJoCo viewport. The outlines move with the shapes and disappear when their overlap is back within the threshold.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/mjpython scene_reduce.py island scenes/rail-original.xml
```

The last command opens MuJoCo’s native desktop viewer on macOS. Press **Space** to start or pause the simulation and **R** to reset. The carriage face and stop light up when their overlap exceeds 10 mm. You can supply your own MJCF, URDF, or compiled MuJoCo model. The terminal reports the two colliders, the depth, and simulation time when a pair begins overlapping.

```sh
.venv/bin/mjpython scene_reduce.py island scenes/gauge-hit.xml --pair coupon gauge --limit-mm 20
```

The automatic scan measures overlap between collision-enabled world-aligned boxes and reads MuJoCo contact depths for other rigid shapes. Use `--pair GEOM GEOM` to check a specific pair, including pairs with collision response disabled. Use `--body-pair BODY BODY` when robot collision geoms are unnamed. It checks the collision shapes attached directly to the two bodies. Both options are repeatable. When the contact shape is hidden, the viewer outlines the main visible shape on that robot link.

### SO-101, xArm 7, and other robot scenes

Use the newer viewer environment for MJCF features such as the SO-101’s `maxhullvert` attribute. The 3.1.6 reducer environment remains available for reproducing the original fixture.

```sh
python3.12 -m venv .venv-viewer
.venv-viewer/bin/python -m pip install -r requirements-viewer.txt
git clone https://github.com/google-deepmind/mujoco_menagerie.git
.venv-viewer/bin/mjpython scene_reduce.py island mujoco_menagerie/robotstudio_so101/scene_box.xml --limit-mm 2
.venv-viewer/bin/mjpython scene_reduce.py island mujoco_menagerie/ufactory_xarm7/scene.xml --keyframe home --limit-mm 2
```

Use `scan` with the same model and options to check without opening a window. The default checks the starting pose. Add `--steps` to simulate forward and report the maximum penetration for each pair. The command exits with status 1 when a pair exceeds the threshold and 0 when the scan is clear.

```sh
.venv-viewer/bin/python scene_reduce.py scan mujoco_menagerie/ufactory_xarm7/scene.xml --keyframe home --limit-mm 2 --steps 500
```

### Monitor a training loop

Import this project in the Python process that owns the environment. Construct one monitor per environment and sample its existing `MjData` after stepping, at the frequency your training task needs. The monitor recomputes collision geometry in its own scratch state. It reports depth in meters and the two MuJoCo geom IDs. Normal soft contacts can exceed a tolerance, including grasps and placements.

```python
from interference_monitor import InterferenceMonitor

monitor = InterferenceMonitor(env_model, limit=0.002)
# In your observer after each environment step:
overlaps = monitor.sample(env_data)
```

For an existing native passive viewer, call `draw_highlights(viewer.user_scn, env_model, monitor.pose, overlaps, geomgroup=viewer.opt.geomgroup)` from `interference_outline` while holding the viewer lock. Call `viewer.sync()` after releasing it.

### MuJoCo Studio in a browser

```sh
python3.12 -m venv .venv-studio
.venv-studio/bin/python -m pip install -r requirements-studio.txt
.venv-studio/bin/python scene_reduce.py island scenes/rail-original.xml --web
```

Press **Play** in Studio. Its browser viewer connects over localhost to the simulation and Python add-on running on your Mac. The public MuJoCo Live page runs its own WebAssembly simulator in the tab and accepts scene files. This add-on uses Studio’s Python plugin hooks. [MuJoCo web viewer documentation](https://mujoco.readthedocs.io/en/4.1.0/studio/web_viewers.html)

To use the highlights in your own Studio WebViewer launch, add `--plugins=/path/to/interference_island.py` to the Studio command. In a Python Studio launch, include `InterferenceDetector()` and `InterferenceIsland()` in your `plugins` list. [MuJoCo Studio plugin API](https://mujoco.readthedocs.io/en/4.1.0/studio/python_plugins.html)

## SO-101 reach and overlap search

The simulation demo uses the SO-101 placement scene, arm controller, and reach motion from the local `so101-leap-simulation` project. The training command uses its `make_board_spec` and reach observer hooks. The saved replay contains a compiled model and recorded control commands and can run with any MuJoCo 3.3.7 Python environment.

```sh
run_dir=$(mktemp -d)
~/so101-leap-simulation/.venv/bin/python so101_rl.py train "$run_dir/run"
~/so101-leap-simulation/.venv/bin/mjpython so101_rl.py replay "$run_dir/run/case.json"
```

The viewer opens at peak overlap. Press **Space** to play at quarter speed, **R** to restart, or **P** to return to the peak. Use `python` and add `--headless` to verify the recorded controls without opening a window.

Three times during the reach, the Q-table chooses a shoulder-pan adjustment of −0.12, 0, or +0.12 rad. It sees the reach stage, previous adjustment, and the side of the path occupied by the obstacle. The sphere stays fixed during each attempt and has one physical contact pair with the wrist’s collision box. An independent sphere–box distance calculation checks the pair every 4 ms and awards one point per attempt if penetration exceeds 1 mm. SceneSieve samples the same pair at the controller’s 20 ms cadence. Gripper–block contact is logged separately. [MuJoCo model reference](https://mujoco.readthedocs.io/en/3.3.7/XMLreference.html#contact-pair)

With seed 101, the two controls gave 0 and 1 point. The clean reach retained normal gripper–block contact. After 240 training attempts, the frozen policy found overlaps on 76 of 80 unseen placements versus 65 of 80 for uniform random actions on those same placements. SceneSieve caught at least one overlap in every confirmed learned reach and caught 91 of its 95 separate overlap intervals.

`summary.json` stores the comparison, controls, and Q-table. `attempts.jsonl` records each placement, adjustments, and confirmed intervals with the timestamps SceneSieve caught. Keep `case.json` and `scene.mjb` together for replay.

## See the check live

Run this from the project directory on macOS. The live window updates the gap or overlap at each simulation step and retains the verdict at the end of the run.

```sh
.venv/bin/mjpython scene_reduce.py watch scenes/gauge-hit.xml --box-geom coupon --other-geom gauge --gap-axis=+y --max-penetration 0.02 --steps 1500 --speed 0.25
```

Omit `--speed` for real time. Press **Space** to pause or resume and **R** to restart. Drag to orbit and scroll to zoom. The native viewer runs under `mjpython` on macOS. [MuJoCo Python viewer](https://mujoco.readthedocs.io/en/3.1.6/python.html#passive-viewer)

Use manual mode to position the world-aligned boxes and see the geometric check update at the current pose.

```sh
.venv/bin/mjpython scene_reduce.py watch scenes/gauge-hit.xml --box-geom coupon --other-geom gauge --gap-axis=+y --max-penetration 0.02 --manual
```

Press **1** to select the orange coupon or **2** to select the purple gauge. The arrow keys move the selection in X and Y in 25 mm increments. **Page Up** and **Page Down** move it along Z. **R** resets both positions. In the gauge scene, pressing **Down** moves the orange coupon toward the gauge.

## Rail stop

[![Rail stop replay with original, reduced, and control runs](rail-stop.jpg)](rail-stop.mp4)

A spring drives a carriage along a test rail toward a compliant stop. The check measures the gap between the carriage’s front face and the stop along X. The carriage starts at rest, 1.490 m clear of the stop. The fixture fails when overlap exceeds 25 mm.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python scene_reduce.py demo rail-demo --verbose
```

The `demo` command runs the reducer, writes `rail-demo/rail-reduced.xml`, and verifies the passing control. To render the three runs as an MP4, install Pillow and make FFmpeg available on PATH. The video option uses MuJoCo’s offscreen graphics context.

```sh
.venv/bin/python -m pip install 'Pillow>=10.1'
.venv/bin/python scene_reduce.py demo rail-film --video
```

To check the reduced XML in a separate process, run:

```sh
.venv/bin/python scene_reduce.py check scenes/rail-reduced.xml --box-geom carriage_face --other-geom stop --gap-axis=-x --max-penetration 0.025 --steps 1000 --expect fail
```

MuJoCo 3.1.6 ran all three scenes for 1,000 steps at 1 ms from the same carriage state. The control changes only the contact time constant, from 0.090 s to 0.006 s. [MuJoCo solver parameters](https://mujoco.readthedocs.io/en/3.1.6/modeling.html#solver-parameters)

| Run | Shapes | First overlap | First exceeds 25 mm | Peak overlap |
| --- | ---: | ---: | ---: | ---: |
| Original | 44 | 0.570 s | 0.579 s | 108.725 mm |
| Reduced | 2 | 0.570 s | 0.579 s | 108.725 mm |
| Control | 2 | 0.570 s | — | 5.474 mm |

The replay uses a moving workcell camera, continuous slow motion around impact, and synchronized close-ups of the reduced scene and control. Its miniature staging and multi-view composition were inspired by [Skild’s Steel teaser](https://www.skild.ai/blogs/steel).

The original and reduced scenes both had active MuJoCo contacts at all 431 overlapping samples, starting at 0.570 s. At peak overlap, the box faces were 108.725 mm past one another along X and MuJoCo 3.1.6 reported a 54.363 mm contact depth for this pair. The reducer and replay use the measured separation between the box faces. [MuJoCo 3.1.6 box collider](https://github.com/google-deepmind/mujoco/blob/3.1.6/src/engine/engine_collision_box.c#L879-L907)

Run the contact and geometry regression check from the project directory with `.venv/bin/python -m unittest discover -s tests`.

## Try a different scene

The gauge scenes slide a small box along Y. The hit travels through the gauge and comes out clear on the far side. The miss starts 200 mm to the side and maintains at least 50 mm of clearance. These fixtures disable contact response so the trajectories have known geometric outcomes.

```sh
.venv/bin/python scene_reduce.py check scenes/gauge-hit.xml --box-geom coupon --other-geom gauge --gap-axis=+y --max-penetration 0.02 --steps 1500 --expect fail
.venv/bin/python scene_reduce.py check scenes/gauge-miss.xml --box-geom coupon --other-geom gauge --gap-axis=+y --max-penetration 0.02 --steps 1500 --expect pass
```

The hit first overlaps at 0.849 s, exceeds 20 mm at 0.872 s, and peaks at 80 mm. It ends with 585.75 mm of clearance. The total separation stays positive for the miss. To change the outcome yourself, set the X coordinate of `coupon_carrier` in the miss scene from 0.20 to 0.10 m and rerun that check with `--expect fail`.

The box check works on any two named boxes whose faces stay aligned with the world axes. When their extents intersect on all three axes, it measures the overlap along the selected axis. While they are separated, it reports the distance between the boxes. The sign in `--gap-axis=+y` indicates which side the box starts on.

```sh
.venv/bin/python scene_reduce.py reduce scenes/gauge-hit.xml gauge-reduced.xml --box-geom coupon --other-geom gauge --gap-axis=+y --max-penetration 0.02 --steps 1500 --verbose
```

That reduction keeps the 80 mm overlap and drops the scene from five shapes to two.

## Shelf drop with a surface-gap check

The shelf demo starts a 1 kg box at rest with 140 mm of clearance. The centered box and shelf have world-aligned faces, so the check measures their vertical overlap directly. It records first overlap when the gap becomes negative and fails when the overlap exceeds 15 mm at a sampled step.

```sh
.venv/bin/python scene_reduce.py reduce scenes/drop-original.xml scenes/drop-reduced.xml --box-geom probe_geom --shelf-geom shelf --max-penetration 0.015 --steps 500 --verbose
.venv/bin/python scene_reduce.py check scenes/drop-reduced.xml --box-geom probe_geom --shelf-geom shelf --max-penetration 0.015 --steps 500 --expect fail
.venv/bin/python scene_reduce.py check scenes/drop-control.xml --box-geom probe_geom --shelf-geom shelf --max-penetration 0.015 --steps 500 --expect pass
```

This is a contact-compliance test fixture. All runs use MuJoCo 3.1.6, 500 steps at 1 ms, and the same box and shelf starting positions. In the control, the contact pair’s `solref` time constant changes from 0.110 s to 0.006 s. [MuJoCo solver parameters](https://mujoco.readthedocs.io/en/3.1.6/modeling.html#solver-parameters)

| Scene | Shapes | First overlap | First exceeds 15 mm | Peak penetration |
| --- | ---: | ---: | ---: | ---: |
| Drop original | 23 | 0.169 s | 0.179 s | 71.746 mm |
| Drop reduced | 2 | 0.169 s | 0.179 s | 71.746 mm |
| Drop control | 2 | 0.169 s | — | 3.402 mm |

The [shelf-drop replay](shelf-drop-comparison.mp4) shows the two failing runs from the same camera and pauses at both measured events. Its close-up uses the same geometry check as the CLI.

To render it again on the M5, use the existing Pillow and FFmpeg installation alongside the pinned MuJoCo environment. Choose a fresh MP4 path.

```sh
PYTHONPATH="$PWD/.venv/lib/python3.12/site-packages" \
  "$HOME/.venvs/lerobot/bin/python" render_shelf_drop.py \
  scenes/drop-original.xml scenes/drop-reduced.xml shelf-drop-replay.mp4 \
  --ffmpeg "$HOME/.venvs/lerobot/bin/ffmpeg"
```

## Historical deep-overlap demo

From this directory, run one command to save the reduced scene.

```sh
.venv/bin/python scene_reduce.py reduce scenes/original.xml scenes/reduced.xml --body probe_box --below 0.8 --steps 500 --verbose
```

On a fresh checkout or copy, create the environment with Python 3.12.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Check the saved scene in a fresh process. The `--expect` flag lets the shell treat reproducing an expected failure as success.

```sh
.venv/bin/python scene_reduce.py check scenes/reduced.xml --body probe_box --below 0.8 --steps 500 --expect fail
```

For the passing control, the M5 already has `.venv-control`. To recreate it, use `python3.12 -m venv .venv-control` and `.venv-control/bin/python -m pip install mujoco==3.0.0 numpy==1.26.4`.

```sh
.venv-control/bin/python scene_reduce.py check scenes/reduced.xml --body probe_box --below 0.8 --steps 500 --expect pass
```

Run either check against `scenes/original.xml` to measure the original. Each check runs three fresh simulations by default. Exit status is 0 for the expected result, 1 for a mismatch, and 2 for invalid inputs or inconsistent trials. The default expected outcome is `pass`.

## Reproduce with only the XML

Share `scenes/reduced.xml` as `reduced.xml`. With Python 3.12 on the recipient’s PATH, this single shell command installs the pinned wheels in a local virtual environment and measures the failure without the reducer.

```sh
python3.12 -m venv .venv-shelf-repro && \
  .venv-shelf-repro/bin/python -m pip install mujoco==3.1.6 numpy==1.26.4 && \
  .venv-shelf-repro/bin/python - reduced.xml <<'PY'
import sys
import mujoco

model = mujoco.MjModel.from_xml_path(sys.argv[1])
data = mujoco.MjData(model)
box = model.body("probe_box").id
mujoco.mj_forward(model, data)
minimum = float(data.xpos[box, 2])
for _ in range(500):
    mujoco.mj_step(model, data)
    mujoco.mj_kinematics(model, data)
    minimum = min(minimum, float(data.xpos[box, 2]))
failed = minimum < 0.8
print(f"{'FAIL' if failed else 'PASS'} | minimum probe_box Z = {minimum:.9f} m")
sys.exit(0 if failed else 1)
PY
```

## Verification report

The demo rotates the deeply overlapping box pair from MuJoCo issue #1800 so the fixed box acts as a horizontal shelf. The 1 kg probe starts partly inside the shelf at world position `(-0.685, -0.11389316, 0.89835446)` m, with zero velocity and a vertical slide joint. The shelf top is at 0.7 m. Newton, Euler integration, gravity `(0, 0, -9.81)` m/s², and the 1 ms timestep are set in the XML. The check fails if the probe body's world Z drops strictly below 0.800 m at any sample from step 0 through step 500 (0.5 s). [MuJoCo issue #1800](https://github.com/google-deepmind/mujoco/issues/1800)

Measured on Apple M5, macOS 26.7.3, with native arm64 Python 3.12.16. Each row repeated three times. Reduced-scene checks ran in separate processes.

| Scene | Bodies¹ | Geoms | MuJoCo | Initial probe–shelf contacts | Minimum probe Z | First below 0.800 m | Check |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| Original | 8 | 23 | 3.1.6 | 0 | 0.734672430 m | 0.142 s | Fail |
| Reduced | 1 | 2 | 3.1.6 | 0 | 0.734672430 m | 0.142 s | Fail |
| Original | 8 | 23 | 3.0.0 | 2 | 0.898354460 m | — | Pass |
| Reduced | 1 | 2 | 3.0.0 | 2 | 0.898354460 m | — | Pass |

¹ Body counts exclude MuJoCo’s implicit world body.

The reducer accepted four of 13 deletion attempts, including an individual removal. The reduced XML is 707 bytes, down from 3,206. Across all 501 samples, the original and reduced heights differed by at most 4.17 × 10⁻¹⁴ m in 3.1.6 and matched exactly in 3.0.0.

## How reduction works

The reducer tests batches of worldbody bodies, geoms and frames, then tries single deletions until an entire pass yields no further removals. MuJoCo attempts to compile each candidate and starts every successful simulation from a fresh default state. A deletion survives only if all repetitions still cross the threshold. The measured body keeps its subtree and ancestor chain. Use repeatable `--keep NAME` for other required objects. In this demo, the explicit contact pair protects the shelf because MuJoCo rejects a candidate that drops the referenced geom.

A targeted search found MuJoCo’s model-editing API and general delta debugging, with no dedicated MJCF reducer that reruns a physics check. The CLI uses delta debugging’s progressively smaller deletions and edits XML directly so the same scenes work with both historical versions. MuJoCo introduced its model-editing API in 3.2. [MuJoCo model-editing documentation](https://mujoco.readthedocs.io/en/3.6.0/modeling.html#editing-models) · [Zeller and Hildebrandt’s delta debugging paper](https://www.st.cs.uni-saarland.de/publications/details/zeller-tse-2002/)
