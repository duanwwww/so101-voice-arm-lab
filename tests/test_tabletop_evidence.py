from copy import deepcopy
import unittest
from unittest.mock import patch

from arm_lab.tabletop_evidence import assess_wrist_evidence


def good_observation():
    return {
        "visible": True, "stable": True, "reference_gate_passed": True,
        "observed_frames": 3, "total_frames": 3,
        "median_center_px": [285.0, 250.0], "median_box_area_px": 1800.0,
        "maximum_spread_px": .5,
        "grid_roll_frames": 3, "table_grid_roll_deg": 2.0,
        "grid_roll_spread_deg": 1.0,
    }


class TabletopEvidenceTests(unittest.TestCase):
    def test_complete_stable_reference_passes(self):
        self.assertEqual(assess_wrist_evidence(good_observation(), require_roll=True),
                         {"accepted": True, "reasons": []})

    def test_occlusion_and_failed_reference_are_rejected(self):
        for field in ("visible", "stable", "reference_gate_passed"):
            for value in (False, None, 1, "true"):
                with self.subTest(field=field, value=value):
                    row = good_observation()
                    row[field] = value
                    self.assertFalse(assess_wrist_evidence(row)["accepted"])

    def test_partial_or_invalid_frame_counts_are_rejected(self):
        for observed, total in ((0, 3), (2, 3), (3, 4), (4, 3),
                                (3.0, 3), (True, 3), (3, None)):
            with self.subTest(observed=observed, total=total):
                row = good_observation()
                row.update(observed_frames=observed, total_frames=total)
                self.assertFalse(assess_wrist_evidence(row)["accepted"])

    def test_invalid_geometry_is_rejected_even_with_true_flags(self):
        invalid = {
            "median_center_px": ([float("nan"), 20], [20, float("inf")],
                                 [-1, 20], [20], [False, 20], "20,20"),
            "median_box_area_px": (0, -1, float("nan"), float("inf"), True),
            "maximum_spread_px": (-1, 4.01, float("nan"), float("inf"), True),
        }
        for field, values in invalid.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    row = good_observation()
                    row[field] = value
                    self.assertFalse(assess_wrist_evidence(row)["accepted"])

    def test_roll_uses_square_symmetry_and_five_degree_bound(self):
        for angle in (0, 5, -5, 90, 95, -95, 180):
            with self.subTest(angle=angle):
                row = good_observation()
                row["table_grid_roll_deg"] = angle
                self.assertTrue(assess_wrist_evidence(row, require_roll=True)["accepted"])
        for angle in (5.01, -5.01, 45, 80, float("nan"), float("inf"), True):
            with self.subTest(angle=angle):
                row = good_observation()
                row["table_grid_roll_deg"] = angle
                self.assertFalse(assess_wrist_evidence(row, require_roll=True)["accepted"])

    def test_roll_requires_three_samples_and_bounded_spread(self):
        for field, values in {
            "grid_roll_frames": (None, 2, 4, 3.0, True),
            "grid_roll_spread_deg": (None, -1, 5.01, float("nan"), True),
        }.items():
            for value in values:
                with self.subTest(field=field, value=value):
                    row = good_observation()
                    row[field] = value
                    self.assertFalse(assess_wrist_evidence(row, require_roll=True)["accepted"])
                    self.assertTrue(assess_wrist_evidence(row)["accepted"])

    def test_does_not_modify_input_and_rejects_missing_fields(self):
        row = good_observation()
        original = deepcopy(row)
        assess_wrist_evidence(row, require_roll=True)
        self.assertEqual(row, original)
        self.assertFalse(assess_wrist_evidence({})["accepted"])
        self.assertFalse(assess_wrist_evidence(None)["accepted"])

    def test_stored_camera_frames_replay_without_hardware_or_model(self):
        from scripts.replay_tabletop_evidence import GRIPPED_WRIST, default_cases, replay_case
        cases = default_cases()
        if not GRIPPED_WRIST.is_file() or any(not p.is_file() for _, paths in cases for p in paths):
            self.skipTest("Historical wrist images are not available")
        with (patch("arm_lab.tabletop_turn_runtime.TabletopTurnRuntime.__init__",
                    side_effect=AssertionError("runtime initialization is forbidden")),
              patch("arm_lab.tabletop_turn_runtime.CameraSource",
                    side_effect=AssertionError("live camera access is forbidden")),
              patch("arm_lab.tabletop_turn_runtime.BridgeClient",
                    side_effect=AssertionError("robot access is forbidden")),
              patch("arm_lab.tabletop_turn_runtime.ModelAccess",
                    side_effect=AssertionError("model access is forbidden"))):
            rows = [replay_case(name, paths, GRIPPED_WRIST) for name, paths in cases]
        for row in rows:
            self.assertEqual(row["status"], "replayed", row)
            self.assertFalse(row["hardware_access"])
            self.assertFalse(row["model_calls"])
            for gate in ("grasp", "preclose"):
                self.assertEqual(row[gate]["accepted"], not row[gate]["reasons"])
        # A genuine one-frame recording cannot satisfy a three-frame gate.
        self.assertFalse(rows[-1]["grasp"]["accepted"])
        tilted = next(row for row in rows if row["name"] == "tilted_high_hover")
        self.assertFalse(tilted["preclose"]["accepted"])
        self.assertIn("grid-roll error modulo 90 degrees exceeds 5 degrees",
                      tilted["preclose"]["reasons"])


if __name__ == "__main__":
    unittest.main()
