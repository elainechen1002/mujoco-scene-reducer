from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco

from mujoco_episode import EpisodeRecorder, replay_episode


SCENE = """
<mujoco>
  <option timestep=".002" gravity="0 0 0"/>
  <worldbody>
    <body name="fixture" mocap="true" pos=".2 0 0">
      <geom name="target" type="box" size=".04 .04 .04"/>
    </body>
    <body name="slider">
      <joint type="slide" axis="1 0 0"/>
      <geom name="puck" type="box" size=".04 .04 .04" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""


class EpisodeRecorderTest(unittest.TestCase):
    def test_mocap_change_replays_and_keeps_the_expected_pair(self):
        model = mujoco.MjModel.from_xml_string(SCENE)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        recorder = EpisodeRecorder(model, data, expected_pairs=[("puck", "target")])
        recorder.step()
        data.mocap_pos[0, 0] = .06
        recorder.step()
        result = recorder.result(task_success=True)
        self.assertTrue(result["passed"])
        self.assertEqual(result["expected_contact_frames"], 1)
        self.assertEqual(result["unexpected_contact_frames"], 0)

        with TemporaryDirectory() as folder:
            case = recorder.save(Path(folder) / "capture", task_success=True)
            manifest, _, replayed, tape, states = replay_episode(case, for_viewer=True)
            self.assertEqual(len(states), 3)
            self.assertEqual(replayed.mocap_pos[0, 0], .06)
            self.assertEqual(tape.result(task_success=True), manifest["result"])

    def test_recorder_rejects_missing_physics_steps(self):
        model = mujoco.MjModel.from_xml_string(SCENE)
        data = mujoco.MjData(model)
        recorder = EpisodeRecorder(model, data)
        mujoco.mj_step(model, data, nstep=2)
        with self.assertRaisesRegex(RuntimeError, "each physics step"):
            recorder.observe_step()
