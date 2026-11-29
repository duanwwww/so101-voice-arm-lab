import json
from pathlib import Path
import tempfile
import time
import unittest

import cv2
import numpy as np

from scripts.contact_view import ContactView, Frame, POINTS, locate, visible_grid
from scripts.evaluate_grid_plane import project


class ViewTests(unittest.TestCase):
    def setUp(self):
        self.image = np.full((480, 640, 3), 207, np.uint8)
        self.matrix = [[1/40, 0, -8], [0, 1/40, -5], [0,0,1]]
        records = [[], []]
        for i in range(-4, 5):
            u = 320 + 40*i
            cv2.line(self.image, (u, 0), (u, 479), (67,67,67), 2)
        for j in range(-4, 5):
            v = 200 + 40*j
            cv2.line(self.image, (0, v), (639, v), (67,67,67), 2)
            for i in range(-2, 3):
                records[(i+j)%2].append({"grid":[i,j], "pixel":[320+40*i,v]})
        cv2.rectangle(self.image,(447,110),(492,163),(9,9,9),3)
        cv2.line(self.image,(447,110),(492,163),(10,10,10),3)
        self.gray = cv2.cvtColor(self.image,cv2.COLOR_BGR2GRAY)
        self.plane = dict(pixel_to_grid=self.matrix, fit_crossings_frame0=records[0],
                          frames=[{"checks":records[1]}])

    def test_measured_grid_overlay_and_missing_cube(self):
        valid, _, photo = locate(self.gray, self.plane, self.image,"B",POINTS)
        self.assertTrue(valid)
        self.assertEqual(photo.shape[:2], (264,616))
        valid, message, _ = locate(self.gray, self.plane, self.image,"TOP",POINTS)
        self.assertFalse(valid)
        self.assertIn("蓝块",message)

    def test_periodic_grid_alone_does_not_identify_same_paper_position(self):
        other=self.image.copy()
        other[100:172,438:510]=other[100:172,278:350]
        with self.assertRaisesRegex(ValueError, "方框"):
            locate(self.gray,self.plane,other,"A",POINTS)

    def test_partially_covered_grid_recovers_known_displacement(self):
        image = cv2.warpAffine(self.image, np.float32([[1,0,-2],[0,1,3]]), (640,480))
        image[0:210, 150:303] = 51  # Covers A as a hand might, leaving the datum visible.
        transform, validation = visible_grid(self.gray, self.plane, image)
        xy = project([POINTS["A"]], np.linalg.inv(transform))[0]
        np.testing.assert_allclose(xy, [278, 163], atol=.8)
        self.assertGreaterEqual(validation["checks"], 4)

    def test_blank_image_never_generates_live_grid(self):
        with self.assertRaises(ValueError):
            locate(self.gray,self.plane,np.zeros_like(self.image),"A",POINTS)

    def test_old_or_wrong_target_frame_cleared(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"paper-result.json"
            p.write_text(json.dumps(self.plane))
            cv2.imwrite(str(p.parent/"fixed-00.jpg"),self.image)
            v=ContactView(p)
            v.frame=Frame("A",True,"ok",b"x",5,time.monotonic()-2)
            self.assertIsNone(v.snapshot().png)
            self.assertFalse(v.snapshot().valid)
            v.last_reference = Frame("A",False,"参考图",b"last verified",captured=v.frame.captured,reference_only=True)
            self.assertFalse(v.snapshot().valid)
            self.assertTrue(v.snapshot().reference_only)
            self.assertIsNone(v.snapshot().target_uv)
            self.assertEqual(v.snapshot().png,b"last verified")
            v.set_target("B")
            self.assertEqual(v.snapshot().target,"B")
            self.assertIsNone(v.snapshot().png)


if __name__ == "__main__":
    unittest.main()
