"""Focused tabletop-mapping tests; no camera, serial, model, or motor access."""
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from arm_lab.real_transfer_once import BlueObservation
from arm_lab.tabletop_mapping import TabletopMapper, TabletopMappingError


class FakeFeatures:
    def __init__(self, points, *, boxes=None, transforms=None):
        self.points = iter(points)
        self.boxes = iter(boxes or [(20, 20, 20, 20)] * 20)
        self.transforms = iter(transforms or [np.eye(3)] * 20)

    def observe(self, _frame):
        box = next(self.boxes)
        x, y, width, height = box
        return BlueObservation((x + width / 2, y + height / 2), box,
                               width * height, x <= 0 or y <= 0)

    def top(self, _frame, _box):
        return next(self.points), np.zeros((4, 1, 2), np.int32)

    def register(self, _reference, _frame, _plane, _box):
        return next(self.transforms), {"checks": 12, "max_error_grid": .01}


class TabletopMapperTests(unittest.TestCase):
    def make_mapper(self, folder, *, anchored=True, points=None, boxes=None, transforms=None,
                    polygon=None, spread=3.):
        folder = Path(folder)
        reference = np.zeros((100, 100), np.uint8)
        cv2.imwrite(str(folder / "reference.jpg"), reference)
        plane = {"pixel_to_grid": np.eye(3).tolist(), "fit_crossings_frame0": [],
                 "frames": [{"checks": []}]}
        block = {
            "registered_top_pixel_to_paper_local_mm": np.eye(3).tolist(),
            "nominal_target_xy_mm": polygon or {
                "A": [0, 0], "B": [80, 0], "C": [80, 80], "D": [0, 80]},
        }
        (folder / "plane.json").write_text(json.dumps(plane), encoding="utf-8")
        (folder / "block.json").write_text(json.dumps(block), encoding="utf-8")
        config = {
            "schema_version": 1,
            "reference_image": "reference.jpg",
            "plane_result": "plane.json",
            "block_result": "block.json",
            "base_from_paper": [[2, 0], [0, -3]],
            "paper_anchor_mm": [10, 10] if anchored else None,
            "base_anchor_mm": [100, 200] if anchored else None,
            "uncertainty_mm": 4,
            "object_height_mm": 25,
            "minimum_hull_margin_mm": 0,
            "maximum_registered_spread_px": spread,
            "fixed_layout_id": "fixture-layout",
        }
        (folder / "mapping.json").write_text(json.dumps(config), encoding="utf-8")
        features = FakeFeatures(points or [[30, 40], [31, 39], [30, 40]],
                                boxes=boxes, transforms=transforms)
        return TabletopMapper.from_json(folder / "mapping.json", observer=features.observe,
                                        top_locator=features.top,
                                        paper_registrar=features.register)

    def test_fresh_registered_top_maps_to_paper_and_base(self):
        with tempfile.TemporaryDirectory() as folder:
            mapper = self.make_mapper(folder)
            frames = [np.zeros((100, 100, 3), np.uint8) for _ in range(3)]
            result = mapper.locate_frames(frames)
            np.testing.assert_allclose(result["paper_xy_mm"], [30, 40])
            np.testing.assert_allclose(result["object_xy_mm"], [140, 110])
            self.assertTrue(result["target_on_table"])
            self.assertTrue(result["usable_for_motion"])
            self.assertEqual(result["object_count"], 1)
            self.assertEqual(result["feature"], "registered_unobstructed_bright_top_face")
            self.assertGreaterEqual(result["uncertainty_mm"], 4)

    def test_per_frame_registration_is_applied_before_top_homography(self):
        with tempfile.TemporaryDirectory() as folder:
            translations = []
            for dx in (0, -1, 1):
                transform = np.eye(3)
                transform[0, 2] = dx
                translations.append(transform)
            mapper = self.make_mapper(folder, points=[[30, 40], [31, 40], [29, 40]],
                                      transforms=translations)
            frames = [np.zeros((100, 100, 3), np.uint8) for _ in range(3)]
            result = mapper.locate_frames(frames)
            np.testing.assert_allclose([row["registered_top_center_px"] for row in result["frames"]],
                                       [[30, 40], [30, 40], [30, 40]])
            self.assertEqual(result["pixel_spread_px"], 0)

    def test_paper_only_result_is_available_before_anchor(self):
        with tempfile.TemporaryDirectory() as folder:
            mapper = self.make_mapper(folder, anchored=False)
            frames = [np.zeros((100, 100, 3), np.uint8) for _ in range(3)]
            paper = mapper.locate_paper_frames(frames)
            self.assertFalse(paper["usable_for_motion"])
            self.assertNotIn("object_xy_mm", paper)
            with self.assertRaisesRegex(TabletopMappingError, "no fresh paper/base anchor"):
                # Feature iterators are consumed, so use a new mapper for the second call.
                self.make_mapper(folder, anchored=False).locate_frames(frames)

    def test_rejects_outside_unstable_truncated_and_too_few_frames(self):
        frame = np.zeros((100, 100, 3), np.uint8)
        with tempfile.TemporaryDirectory() as folder:
            outside = self.make_mapper(folder, points=[[90, 40]] * 3)
            with self.assertRaisesRegex(TabletopMappingError, "outside"):
                outside.locate_frames([frame] * 3)
        with tempfile.TemporaryDirectory() as folder:
            unstable = self.make_mapper(folder, points=[[20, 20], [30, 20], [20, 20]])
            with self.assertRaisesRegex(TabletopMappingError, "unstable"):
                unstable.locate_frames([frame] * 3)
        with tempfile.TemporaryDirectory() as folder:
            truncated = self.make_mapper(folder, points=[[20, 20]] * 3,
                                         boxes=[(0, 10, 20, 20)] * 3)
            with self.assertRaisesRegex(TabletopMappingError, "boundary"):
                truncated.locate_frames([frame] * 3)
        with tempfile.TemporaryDirectory() as folder:
            short = self.make_mapper(folder)
            with self.assertRaisesRegex(TabletopMappingError, "three fresh"):
                short.locate_frames([frame] * 2)

    def test_config_requires_paired_anchor_and_well_conditioned_matrix(self):
        with tempfile.TemporaryDirectory() as folder:
            mapper = self.make_mapper(folder)
            path = Path(folder) / "mapping.json"
            config = json.loads(path.read_text(encoding="utf-8"))
            config["base_anchor_mm"] = None
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(TabletopMappingError, "both be present"):
                TabletopMapper.from_json(path)
            config["paper_anchor_mm"] = None
            config["base_from_paper"] = [[1, 0], [0, 0]]
            path.write_text(json.dumps(config), encoding="utf-8")
            with self.assertRaisesRegex(TabletopMappingError, "singular"):
                TabletopMapper.from_json(path)


if __name__ == "__main__":
    unittest.main()
