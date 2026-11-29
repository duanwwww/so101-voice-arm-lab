"""Synthetic pixel tests for color selection and workspace filtering; no devices."""
import unittest

import cv2
import numpy as np

from arm_lab.vision import detect


class ColorDetectionTests(unittest.TestCase):
    def test_default_red_schema_thresholds_and_station_assignment_are_unchanged(self):
        hsv = np.zeros((80, 120, 3), dtype=np.uint8)
        hsv[10:20, 10:20] = (0, 255, 255)
        hsv[35:45, 70:80] = (175, 255, 255)
        hsv[50:60, 10:20] = (120, 255, 255)  # Blue stays excluded by default.
        hsv[50:60, 30:40] = (30, 255, 255)
        hsv[65:70, 50:56] = (0, 255, 255)  # Legacy minimum area remains 35.
        rgb = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
        self.assertEqual(detect(rgb, {"A": (5, 5, 25, 25)}), {"objects": [
            {"slot": "A", "pixel": [14, 14], "box": [10, 10, 10, 10]},
            {"slot": None, "pixel": [74, 40], "box": [70, 35, 10, 10]},
        ]})

    def test_three_explicit_colors_have_separate_candidates_and_color_labels(self):
        rgb = np.zeros((60, 90, 3), dtype=np.uint8)
        rgb[20:30, 10:20] = (255, 0, 0)
        rgb[20:30, 20:30] = (0, 0, 255)  # Touching colors must not merge.
        rgb[20:30, 30:40] = (255, 255, 0)
        objects = detect(rgb, {}, colors=["red", "blue", "yellow"])["objects"]
        self.assertEqual([(obj["color"], obj["box"]) for obj in objects], [
            ("red", [10, 20, 10, 10]), ("blue", [20, 20, 10, 10]), ("yellow", [30, 20, 10, 10])])
        for color in ("red", "blue", "yellow"):
            with self.subTest(color=color):
                selected = detect(rgb, {}, colors=[color])["objects"]
                self.assertEqual(len(selected), 1)
                self.assertEqual(selected[0]["color"], color)

    def test_workspace_excludes_same_color_fixture_and_partial_candidate(self):
        rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        rgb[5:25, 5:25] = (255, 0, 0)  # Same-color fixture outside workspace.
        rgb[40:50, 40:50] = (255, 0, 0)
        rgb[40:50, 65:75] = (255, 0, 0)  # Would remain detectable if cropped.
        objects = detect(rgb, {}, colors=["red"], workspace_roi=[30, 30, 69, 69])["objects"]
        self.assertEqual(objects, [{"slot": None, "pixel": [44, 44],
                                    "box": [40, 40, 10, 10], "color": "red"}])

    def test_connected_component_crossing_roi_is_rejected_without_crop_fragments(self):
        rgb = np.zeros((100, 100, 3), dtype=np.uint8)
        rgb[40:50, 40:50] = (0, 0, 255)
        rgb[44, 5:41] = (0, 0, 255)  # A connected same-color part extends outside.
        self.assertEqual(detect(rgb, {}, colors=["blue"], workspace_roi=[30, 30, 70, 70]), {"objects": []})

    def test_workspace_inclusive_edges_and_original_pixel_coordinates(self):
        rgb = np.zeros((80, 80, 3), dtype=np.uint8)
        rgb[40:50, 40:50] = (255, 255, 0)
        full = detect(rgb, {}, colors="yellow", workspace_roi=(40, 40, 49, 49))["objects"]
        self.assertEqual(full[0]["pixel"], [44, 44])
        self.assertEqual(full[0]["box"], [40, 40, 10, 10])
        self.assertEqual(detect(rgb, {}, colors="yellow", workspace_roi=(40, 40, 48, 49)), {"objects": []})

    def test_unknown_empty_and_duplicate_color_selections_are_rejected(self):
        rgb = np.zeros((20, 20, 3), dtype=np.uint8)
        for colors in ("green", "", [], ["red", "green"], ["red", "red"], True, {"red"}):
            with self.subTest(colors=colors), self.assertRaises(ValueError):
                detect(rgb, {}, colors=colors)

    def test_invalid_or_outdated_workspace_is_not_silently_clipped(self):
        rgb = np.zeros((20, 30, 3), dtype=np.uint8)
        for roi in ((-1, 0, 10, 10), (0, 0, 30, 19), (0, 0, 29, 20),
                    (10, 0, 9, 19), (0, 10, 29, 9), (0, 0, 10.0, 10),
                    (False, 0, 10, 10), (0, 0, 10)):
            with self.subTest(roi=roi), self.assertRaises(ValueError):
                detect(rgb, {}, workspace_roi=roi)


if __name__ == "__main__":
    unittest.main()
