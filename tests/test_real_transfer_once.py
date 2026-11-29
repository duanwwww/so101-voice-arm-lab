import unittest
from queue import Queue

import cv2
import numpy as np

from arm_lab.real_transfer_once import (EXPECTED_PLAN, BlueObservation,
                                        bounded_upward_request,
                                        bounded_vertical_request,
                                        observe_single_blue,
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
