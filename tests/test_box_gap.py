from pathlib import Path
import unittest

from scene_reduce import BoxGapCheck, evaluate


class BoxGapTest(unittest.TestCase):
    def setUp(self):
        self.scenes = Path(__file__).resolve().parents[1] / "scenes"
        self.check = BoxGapCheck("coupon", "gauge", 0.020, 1500, 1, "+y")

    def test_through_pass_measures_overlap_and_then_separation(self):
        xml = (self.scenes / "gauge-hit.xml").read_text()
        result = evaluate(xml, self.check)
        run = result.runs[0]
        # At full containment, overlap equals the coupon's 80 mm width along Y.
        self.assertEqual(result.outcome, "fail")
        self.assertEqual(run.first_overlap, 849)
        self.assertEqual(run.first_below, 872)
        self.assertAlmostEqual(run.minimum, -0.080)
        self.assertAlmostEqual(run.final, 0.58575)

    def test_sideways_offset_keeps_clear_when_y_intervals_overlap(self):
        xml = (self.scenes / "gauge-miss.xml").read_text()
        result = evaluate(xml, self.check)
        run = result.runs[0]
        # Across X, 200 mm center-to-center leaves 50 mm between the faces.
        self.assertEqual(result.outcome, "pass")
        self.assertIsNone(run.first_overlap)
        self.assertIsNone(run.first_below)
        self.assertAlmostEqual(run.minimum, 0.050)
