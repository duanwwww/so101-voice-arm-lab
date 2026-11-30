import unittest
from queue import Queue

import cv2
import numpy as np

from arm_lab.real_transfer_once import (EXPECTED_PLAN, BlueObservation,
                                        bounded_upward_request,
                                        bounded_vertical_request,
                                        observe_blue_square_orientation,
                                        observe_table_grid_roll,
                                        observe_single_blue,
                                        square_angle_delta_deg,
                                        stable_reference_gate,
                                        validate_model_plan)
from scripts.run_real_transfer_once import BridgeClient


class RealTransferOnceTests(unittest.TestCase):
    def test_bridge_read_timeout_is_real_and_latches_unknown(self):
        class LiveProcess:
            returncode = None

            @staticmethod
            def poll():
                return None

        bridge = BridgeClient.__new__(BridgeClient)
        bridge.process = LiveProcess()
        bridge.stdout_queue = Queue()
        bridge.response_unknown = False
        with self.assertRaises(TimeoutError):
            bridge._read_line(.01)
        self.assertTrue(bridge.response_unknown)

    def test_model_plan_accepts_only_reviewed_recipe(self):
        self.assertEqual(validate_model_plan(EXPECTED_PLAN), EXPECTED_PLAN)
        for changed in (
            {**EXPECTED_PLAN, "place": "air"},
            {**EXPECTED_PLAN, "delta_mm": {"x": 49, "y": 0}},
            {**EXPECTED_PLAN, "extra": True},
        ):
            with self.assertRaises(ValueError):
                validate_model_plan(changed)

    def test_single_blue_and_reference_gate(self):
        hsv = np.zeros((120, 160, 3), np.uint8)
        hsv[40:80, 60:100] = (110, 220, 220)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        row = observe_single_blue(frame)
        report = stable_reference_gate([row, row, row], row)
        self.assertEqual(report["frames"], 3)
        self.assertEqual(report["center_distance_from_reference_px"], 0)

    def test_reference_gate_rejects_shift_and_ambiguity(self):
        reference = BlueObservation((50, 50), (40, 40, 20, 20), 400, False)
        shifted = BlueObservation((70, 50), (60, 40, 20, 20), 400, False)
        with self.assertRaises(ValueError):
            stable_reference_gate([shifted] * 3, reference)
        hsv = np.zeros((120, 160, 3), np.uint8)
        hsv[20:45, 20:45] = (110, 220, 220)
        hsv[70:95, 100:125] = (110, 220, 220)
        with self.assertRaises(ValueError):
            observe_single_blue(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

    def test_single_blue_ignores_only_a_tiny_subordinate_speck(self):
        hsv = np.zeros((120, 160, 3), np.uint8)
        hsv[30:90, 50:110] = (110, 220, 220)
        hsv[95:99, 60:78] = (110, 220, 220)

        row = observe_single_blue(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

        self.assertEqual(row.box_xywh, (50, 30, 60, 60))

    def test_single_blue_ignores_recorded_small_wrist_background_patch(self):
        hsv = np.zeros((120, 180, 3), np.uint8)
        hsv[50:97, 40:80] = (110, 220, 220)   # 40x47 block
        hsv[10:27, 150:164] = (110, 220, 220)  # 14x17 reflection

        row = observe_single_blue(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

        self.assertEqual(row.box_xywh, (40, 50, 40, 47))

    def test_single_blue_ignores_border_glint_when_interior_block_exists(self):
        hsv = np.zeros((120, 180, 3), np.uint8)
        hsv[35:65, 75:100] = (110, 220, 220)   # Interior blue block.
        hsv[113:120, 10:42] = (110, 220, 220)  # Recorded-style edge glint.

        row = observe_single_blue(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

        self.assertEqual(row.box_xywh, (75, 35, 25, 30))

    def test_wrist_workspace_roi_excludes_large_right_side_blue_clutter(self):
        hsv = np.zeros((120, 180, 3), np.uint8)
        hsv[50:97, 40:80] = (110, 220, 220)
        hsv[10:110, 155:180] = (110, 220, 220)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        row = observe_single_blue(frame, workspace_roi=(0, 0, 140, 119))

        self.assertEqual(row.box_xywh, (40, 50, 40, 47))

    def test_wrist_mode_selects_largest_candidate_without_count_error(self):
        hsv = np.zeros((120, 180, 3), np.uint8)
        hsv[45:95, 45:90] = (110, 220, 220)
        hsv[65:90, 105:130] = (110, 220, 220)
        frame = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        row = observe_single_blue(
            frame, workspace_roi=(20, 20, 150, 110), select_largest=True)

        self.assertEqual(row.box_xywh, (45, 45, 45, 50))

    def test_wrist_mode_allows_fully_occluded_block(self):
        frame = np.zeros((120, 180, 3), np.uint8)

        row = observe_single_blue(
            frame, workspace_roi=(20, 20, 150, 110),
            select_largest=True, allow_missing=True)

        self.assertIsNone(row)

    def test_square_orientation_is_modulo_ninety_degrees(self):
        frame = np.zeros((180, 220, 3), np.uint8)
        rectangle = ((110.0, 90.0), (70.0, 70.0), 17.0)
        corners = np.int32(np.round(cv2.boxPoints(rectangle)))
        hsv = np.zeros_like(frame)
        cv2.fillConvexPoly(hsv, corners, (110, 220, 220))
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

        angle = observe_blue_square_orientation(
            bgr, workspace_roi=(20, 20, 200, 160))

        self.assertAlmostEqual(angle, 17.0, delta=1.0)
        self.assertAlmostEqual(square_angle_delta_deg(-44.0, 44.0), 2.0)

    def test_square_orientation_missing_is_nonfatal(self):
        frame = np.zeros((120, 180, 3), np.uint8)
        self.assertIsNone(observe_blue_square_orientation(
            frame, workspace_roi=(20, 20, 150, 110)))

    def test_table_grid_roll_tracks_camera_rotation_not_blue_outline(self):
        frame = np.full((480, 640, 3), 235, np.uint8)
        for x in range(-100, 740, 70):
            cv2.line(frame, (x, 0), (x, 300), (20, 20, 20), 2)
        for y in range(-100, 350, 70):
            cv2.line(frame, (0, y), (640, y), (20, 20, 20), 2)
        self.assertAlmostEqual(observe_table_grid_roll(frame), 0.0, delta=1.0)

        transform = cv2.getRotationMatrix2D((260, 95), 22.0, 1.0)
        rotated = cv2.warpAffine(
            frame, transform, (640, 480), borderValue=(235, 235, 235))
        self.assertAlmostEqual(observe_table_grid_roll(rotated), -22.0, delta=2.0)

    def test_vertical_residual_is_bounded_and_never_moves_up_from_below(self):
        self.assertIsNone(bounded_vertical_request(-2.0))
        self.assertEqual(bounded_vertical_request(-2.6), -3.0)
        self.assertEqual(bounded_vertical_request(-20), -8.0)
        with self.assertRaises(ValueError):
            bounded_vertical_request(3.0)

    def test_upward_recovery_is_bounded_and_never_moves_down(self):
        self.assertIsNone(bounded_upward_request(2.0))
        self.assertEqual(bounded_upward_request(2.6), 3.0)
        self.assertEqual(bounded_upward_request(20), 8.0)
        with self.assertRaises(ValueError):
            bounded_upward_request(-3.0)


if __name__ == "__main__":
    unittest.main()
