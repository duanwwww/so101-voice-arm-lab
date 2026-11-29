"""Saved-frame regressions, not independent real-world accuracy validation."""
from pathlib import Path
import unittest

import cv2
import numpy as np

from arm_lab.wrist_features import compare_wrist_images, measure_wrist_cube


ROOT = Path(__file__).resolve().parents[1]
HARDWARE = ROOT/'outputs/hardware/20261129'


class WristFeatureTests(unittest.TestCase):
    def frame(self, relative):
        path = HARDWARE/relative
        if not path.exists():
            self.skipTest('Local recorded hardware image not present')
        image = cv2.imread(str(path))
        self.assertIsNotNone(image)
        return image

    def test_actual_hover_and_grasp_top_features_against_manual_reference(self):
        expectations = {'hover': [264.8908, 161.4672], 'grasp': [265.337, 210.41]}
        for name, expected in expectations.items():
            with self.subTest(name=name):
                result = measure_wrist_cube(self.frame(f'blue-teach-04/attempt-01/{name}-wrist.jpg'))
                self.assertEqual(result['status'], 'features_detected')
                center = np.array(result['feature']['top_face_center_px'])
                self.assertLess(np.linalg.norm(center-expected), 4.)
                self.assertGreater(np.linalg.norm(center-result['candidate']['whole_blue_centroid_px']), 20.)
                self.assertGreater(result['feature']['boundary']['support_fraction'], .65)
                self.assertFalse(result['usable_for_motion'])
                self.assertFalse(result['finger_pose_verified'])
                self.assertFalse(result['table_clearance_verified'])

    def test_actual_current_empty_wrist_frame_has_no_target(self):
        image = self.frame('grid-pick-195412054947/wrist.png')
        result = measure_wrist_cube(image)
        self.assertEqual(result['status'], 'absent')
        self.assertIsNone(result['feature'])
        comparison = compare_wrist_images(image, self.frame('blue-teach-04/attempt-01/hover-wrist.jpg'))
        self.assertFalse(comparison['comparison']['available'])
        self.assertNotIn('center_delta_px', comparison['comparison'])

    def test_real_frame_translation_changes_features_without_reference_coordinate_hardcoding(self):
        reference = self.frame('blue-teach-04/attempt-01/hover-wrist.jpg')
        current = cv2.warpAffine(reference, np.array([[1., 0., 8.], [0., 1., 5.]]), (640, 480),
                                 borderMode=cv2.BORDER_CONSTANT, borderValue=(220, 220, 220))
        result = compare_wrist_images(current, reference)
        self.assertTrue(result['comparison']['available'])
        np.testing.assert_allclose(result['comparison']['center_delta_px'], [8, 5], atol=.5)
        self.assertAlmostEqual(result['comparison']['area_ratio'], 1., delta=.03)
        self.assertFalse(result['usable_for_motion'])
        self.assertNotIn('aligned', result['comparison'])

    def test_uniform_blue_patch_does_not_invent_a_top_face(self):
        image = np.full((480, 640, 3), 220, np.uint8)
        image[150:230, 220:290] = (180, 90, 20)
        result = measure_wrist_cube(image)
        self.assertEqual(result['status'], 'top_face_unresolved')
        self.assertIsNone(result['feature'])

    def test_multiple_or_clipped_components_never_choose_arbitrarily(self):
        image = np.full((480, 640, 3), 220, np.uint8)
        image[150:230, 220:290] = (180, 90, 20)
        image[150:230, 340:410] = (180, 90, 20)
        self.assertEqual(measure_wrist_cube(image)['status'], 'ambiguous')
        clipped = np.full_like(image, 220)
        clipped[150:230, :70] = (180, 90, 20)
        result = measure_wrist_cube(clipped)
        self.assertEqual(result['status'], 'absent')
        self.assertEqual(result['rejected_components'][0]['reason'], 'clipped_component')


if __name__ == '__main__':
    unittest.main()
