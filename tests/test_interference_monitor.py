from pathlib import Path
import unittest

import mujoco
import numpy as np

from interference_monitor import InterferenceMonitor
from interference_outline import world_outline


SCENES = Path(__file__).resolve().parents[1] / "scenes"


class InterferenceMonitorTest(unittest.TestCase):
    def test_collision_disabled_pair_can_be_monitored_explicitly(self):
        model = mujoco.MjModel.from_xml_path(str(SCENES / "gauge-hit.xml"))
        data = mujoco.MjData(model)
        automatic = InterferenceMonitor(model)
        named = InterferenceMonitor(model, pairs=[("coupon", "gauge")])
        data.qpos[0] = -0.40
        mujoco.mj_forward(model, data)
        self.assertEqual(data.ncon, 0)
        self.assertEqual(automatic.scan(data), ())
        hit, = named.scan(data)
        self.assertEqual(hit.source, "Box geometry")
        self.assertAlmostEqual(hit.depth, 0.04)
        for geom_id, other_id in (hit.pair, hit.pair[::-1]):
            lines = world_outline(model, data, geom_id, other_id)
            self.assertEqual(lines.shape, (12, 2, 3))
            np.testing.assert_allclose(lines.min(axis=(0, 1)), data.geom_xpos[geom_id] - model.geom_size[geom_id])
            np.testing.assert_allclose(lines.max(axis=(0, 1)), data.geom_xpos[geom_id] + model.geom_size[geom_id])

        data.qpos[0] = -0.75
        mujoco.mj_forward(model, data)
        self.assertEqual(named.scan(data), ())

    def test_default_scan_excludes_unrelated_visual_shapes(self):
        model = mujoco.MjModel.from_xml_path(str(SCENES / "rail-original.xml"))
        data = mujoco.MjData(model)
        monitor = InterferenceMonitor(model)
        data.qpos[0] = 1.54
        mujoco.mj_forward(model, data)
        hit, = monitor.scan(data)
        self.assertEqual({model.geom(i).name for i in hit.pair}, {"carriage_face", "stop"})
        self.assertAlmostEqual(hit.depth, 0.05)

    def test_solver_contact_reports_non_box_overlap(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody>
              <geom name="floor" type="plane" size="1 1 .1"/>
              <body pos="0 0 .05">
                <freejoint/>
                <geom name="sphere" type="sphere" size=".07"/>
              </body>
            </worldbody></mujoco>
        """)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        hit, = InterferenceMonitor(model).scan(data)
        self.assertEqual({model.geom(i).name for i in hit.pair}, {"floor", "sphere"})
        self.assertEqual(hit.source, "Solver contact")
        self.assertAlmostEqual(hit.depth, 0.02)

    def test_body_pair_checks_non_box_collision_geoms_at_current_pose(self):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><default><geom contype="1" conaffinity="0"/></default>
              <worldbody>
                <body name="fixture">
                  <geom name="bumper" type="sphere" size=".10"/>
                </body>
                <body name="link" pos=".30 0 0">
                  <joint type="slide" axis="1 0 0"/>
                  <geom type="capsule" size=".10 .05"/>
                  <geom type="sphere" size=".40" contype="0" conaffinity="0" />
                </body>
              </worldbody>
            </mujoco>
        """)
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        monitor = InterferenceMonitor(model, body_pairs=[("fixture", "link")])
        self.assertEqual(monitor.sample(data), ())

        original_positions = data.geom_xpos.copy()
        data.qpos[0] = -.15
        self.assertEqual(InterferenceMonitor(model).sample(data), ())
        hit, = monitor.sample(data)
        self.assertEqual(hit.pair, (0, 1))
        self.assertEqual(hit.source, "Geom distance")
        self.assertAlmostEqual(hit.depth, .05)
        np.testing.assert_equal(data.geom_xpos, original_positions)
        self.assertEqual(data.ncon, 0)
