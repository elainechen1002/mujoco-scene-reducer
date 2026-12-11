from pathlib import Path
import unittest

import mujoco
import numpy as np

from scene_reduce import BoxGapCheck, box_gap_reader


class RailContactTest(unittest.TestCase):
    def test_face_overlap_tracks_contact_and_preserves_failure(self):
        check = BoxGapCheck("carriage_face", "stop", 0.025, 1000, 1, "-x")
        scenes = Path(__file__).resolve().parents[1] / "scenes"
        gaps = {}
        for run, first_failure in (("original", 579), ("reduced", 579), ("control", None)):
            with self.subTest(run=run):
                model = mujoco.MjModel.from_xml_path(str(scenes / f"rail-{run}.xml"))
                state, probe = mujoco.MjData(model), mujoco.MjData(model)
                box, stop = model.geom(check.box).id, model.geom(check.other).id
                read_gap = box_gap_reader(model, check)
                geometry, measured, active = [], [], []
                for step in range(check.steps + 1):
                    # Query contacts at the post-integration position without stepping the probe.
                    probe.qpos[:], probe.qvel[:] = state.qpos, state.qvel
                    mujoco.mj_forward(model, probe)
                    front = probe.geom_xpos[box, 0] + model.geom_size[box, 0]
                    stop_face = probe.geom_xpos[stop, 0] - model.geom_size[stop, 0]
                    geometry.append(stop_face - front)
                    measured.append(read_gap(probe))
                    active.append(any(
                        set(contact.geom) == {box, stop} and contact.efc_address >= 0
                        for contact in probe.contact
                    ))
                    if step < check.steps:
                        mujoco.mj_step(model, state)

                gap = np.asarray(measured)
                np.testing.assert_allclose(gap, geometry, atol=1e-12, rtol=0)
                np.testing.assert_array_equal(gap < 0, active)
                self.assertEqual(np.flatnonzero(active)[0], 570)
                self.assertEqual(next(iter(np.flatnonzero(gap < check.below)), None), first_failure)
                self.assertFalse(state.warning.number.any())
                gaps[run] = gap

        np.testing.assert_allclose(gaps["original"], gaps["reduced"], atol=1e-12, rtol=0)
