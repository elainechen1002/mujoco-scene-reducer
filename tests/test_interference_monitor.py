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
