from pathlib import Path
import unittest

import mujoco
import numpy as np

from interference_monitor import InterferenceMonitor
from interference_preview import project_pair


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
        ids = list(hit.pair)
        capture = data.geom_xpos[ids].copy(), data.geom_xmat[ids].copy()

        data.qpos[0] = -0.75
        mujoco.mj_forward(model, data)
        self.assertEqual(named.scan(data), ())
        outlines = project_pair(model, hit.pair, *capture, 300, 160)
        self.assertEqual([lines.shape for lines in outlines], [(12, 2, 2), (12, 2, 2)])
        self.assertTrue(all(np.isfinite(lines).all() for lines in outlines))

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
