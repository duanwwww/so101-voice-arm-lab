import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
import time

import cv2
import numpy as np

from scripts.notebook_calibration import BOARD, capture, detect_cover, fit_intrinsics


class NotebookCalibrationTests(unittest.TestCase):
    def test_detection_failure_preserves_raw_frames(self):
        class FakeSource:
            source_id = 'test:fake'
            def __init__(self, **kwargs):
                pass
            def read(self):
                return SimpleNamespace(bgr=np.zeros((480,640,3),np.uint8), received_at=time.time())
            def close(self):
                pass
        with TemporaryDirectory() as tmp, patch('arm_lab.real_vision.CameraSource', FakeSource):
            result = capture('http://127.0.0.1:1/stream.mjpg', Path(tmp), seconds=1, target_views=4)
            self.assertEqual(result['status'], 'capture_complete_pending_review')
            self.assertGreaterEqual(len(result['raw_frames']), 2)
            self.assertEqual(result['views'], [])
            for row in result['raw_frames']:
                self.assertTrue((Path(tmp)/row['image']).is_file())

    def test_saved_cover_top_corners(self):
        path = Path(__file__).resolve().parents[1]/"outputs/hardware/20261129/auto-pick-place-01/notebook-reference/tabletop.jpg"
        if not path.exists():
            self.skipTest("Local saved notebook evidence not present")
        result = detect_cover(cv2.imread(str(path)))
        expected = np.array([[322.1, 196.3], [519.1, 204.5], [543.5, 340.7], [316.1, 327.4]])
        error = np.linalg.norm(np.array(result["corners_px"])-expected, axis=1)
        self.assertLess(float(error.max()), 3.0)
        self.assertFalse(result["occlusion_verified"])

    def test_synthetic_multi_view_recovers_focal(self):
        k = np.array([[800., 0, 320], [0, 800., 240], [0, 0, 1]])
        views = []
        for i, (rx, ry) in enumerate([(-.4, -.2), (-.2, .3), (.2, -.4), (.4, .2), (.1, .5), (-.5, .1), (.3, -.1), (-.1, -.3), (.35, .35), (-.3, -.4)]):
            r = np.array([rx, ry, (i-5)*.02])
            t = np.array([-120.+i*2, -90.+i, 700.+i*12])
            uv = cv2.projectPoints(BOARD, r, t, k, np.zeros(5))[0].reshape(-1, 2)
            views.append(uv)
        result = fit_intrinsics(views, [640, 480])
        self.assertAlmostEqual(result["fit"]["focal_px"], 800., delta=.5)
        self.assertEqual(len(result["leave_one_view_out"]), 10)
        self.assertLess(result["loo_focal_relative_peak_to_peak"], .005)
        self.assertTrue(result["conditional_intrinsics_checks_passed"])
        self.assertFalse(result["usable_for_motion"])
        self.assertFalse(result["physical_accuracy_verified"])


if __name__ == "__main__":
    unittest.main()
