"""Verify point changes and early wrong-point feedback without a serial port."""
import unittest

import numpy as np

from arm_lab.contact_survey import NEAR_GRID
from scripts.record_grid_contacts import assessment, derive, next_contact, touch_disagreement


def touch(point, pitch=0., roll=0.):
    x, y = np.radians([pitch, roll])
    rx = np.array([[1, 0, 0], [0, np.cos(x), -np.sin(x)], [0, np.sin(x), np.cos(x)]])
    ry = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    rotation = rx @ ry
    return {"origin_base_mm": np.asarray(point) - rotation @ [4., 7., 12.],
            "rotation_base_from_tool": rotation}


class CaptureFlowTests(unittest.TestCase):
    def test_single_point_is_required_before_stage_advances(self):
        xyz = {label: np.array([50.*i, 50.*j, 4.]) for label, (i,j) in NEAR_GRID.items()}
        marks = []
        for x,y in [(0,0),(25,27),(-35,20)]:
            self.assertEqual(next_contact(marks)[0], "A")
            pose = touch(xyz["A"], x, y)
            self.assertFalse(touch_disagreement(marks, pose))
            marks.append({"point":"A", "pose":pose})
        for label in ("B","P","E","TOP"):
            self.assertEqual(next_contact(marks)[0], label)
            pos = xyz[label] if label != "TOP" else xyz["E"] + [12., 0., 25.]
            marks.append({"point":label, "pose":touch(pos)})
        self.assertEqual(next_contact(marks)[0], "done")
        result = derive(marks, paper_sha256="paper", block_sha256="block")
        self.assertAlmostEqual(result["cube_height_mm"], 25.)
        self.assertEqual(result["survey"]["fit"][1]["grid_ij"], NEAR_GRID["B"])
        marks[-2]["pose"] = touch(xyz["E"] + [12.,0.,0.])
        review = assessment(marks, paper_sha256="paper", block_sha256="block")
        self.assertEqual(review["status"], "model_review_required")
        self.assertFalse(review["motion_authorized"])

    def test_switching_to_distant_crossing_early_is_detected(self):
        first = {"point":"A", "pose":touch([0., 0., 0.])}
        self.assertTrue(touch_disagreement([first], touch([30.,0.,0.], 35.,0.)))


if __name__ == "__main__":
    unittest.main()
