from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from scripts.contact_sample import ContactReader, JOINTS, build_stable_sample


def registers(value=0):
    return dict.fromkeys(JOINTS, value)


def frame(t):
    return {"monotonic_s": t, "positions": registers(), "torque": registers(),
            "status": registers(), "origin_base_mm": [150, 10, 60],
            "rotation_base_from_tool": np.eye(3).tolist()}


class ContactSampleTests(unittest.TestCase):
    def setUp(self):
        self.frames = [frame(10+i*.1) for i in range(5)]

    def test_selects_one_central_measured_pose_and_records_complete_evidence(self):
        self.frames[-1]["origin_base_mm"][0] += 0.1
        out = build_stable_sample(self.frames, now=10.42)
        self.assertEqual(out["monotonic_s"], 10.3)
        self.assertEqual(out["origin_base_mm"][0], 150.)
        self.assertEqual(out["window_frames"], self.frames)
        self.assertEqual(out["quality"]["selected_frame_index"], 3)
        self.assertEqual(out["quality"]["latest_monotonic_s"], 10.4)
        self.assertAlmostEqual(out["quality"]["origin_spread_mm"], 0.1)
        with self.assertRaises(ValueError):
            build_stable_sample(self.frames[:2], now=10.11)

    def test_requires_a_full_stationary_suffix_after_an_excursion(self):
        rows = [frame(10+i*.07) for i in range(11)]
        rows[3]["origin_base_mm"][0] += 4.
        with self.assertRaisesRegex(ValueError, "稳定区间"):
            build_stable_sample(rows[:8], now=10.50)
        result = build_stable_sample(rows, now=10.71)
        self.assertEqual(result["quality"]["stable_start_index"], 4)
        self.assertEqual(result["quality"]["samples"], 7)
        self.assertEqual(result["window_frames"][3]["origin_base_mm"][0], 154.)
        rows[3]["status"]["gripper"] = 1
        with self.assertRaisesRegex(ValueError, "报警"):
            build_stable_sample(rows, now=10.71)

    def test_rejects_continuing_motion_and_missing_register_evidence(self):
        rows = [frame(10+i*.07) for i in range(11)]
        for i, row in enumerate(rows):
            row["origin_base_mm"][0] += .7 * i
        with self.assertRaisesRegex(ValueError, "稳定区间"):
            build_stable_sample(rows, now=10.71)
        del rows[0]["torque"]["gripper"]
        with self.assertRaisesRegex(ValueError, "不完整"):
            build_stable_sample(rows, now=10.71)

    def test_rejects_stale_motion_nonfinite_torque_and_status(self):
        for key in ("stale", "moving", "wrist", "nonfinite", "torque", "status", "gap", "duplicate"):
            with self.subTest(key=key):
                rows = [frame(10+i*.1) for i in range(5)]
                if key == "moving":
                    rows[2]["origin_base_mm"][0] += 4
                elif key == "wrist":
                    rows[3]["positions"]["wrist_roll"] += 2
                elif key == "nonfinite":
                    rows[1]["origin_base_mm"][1] = np.nan
                elif key in ("torque", "status"):
                    rows[1][key]["gripper"] = 1
                elif key == "gap":
                    rows[0]["monotonic_s"] -= .2
                elif key == "duplicate":
                    rows[1]["monotonic_s"] = rows[0]["monotonic_s"]
                with self.assertRaises(ValueError):
                    build_stable_sample(rows, now=10.8 if key == "stale" else 10.41)

    def make_fake_hardware(self):
        handler = SimpleNamespace(is_open=False, writePort=Mock())
        bus = Mock(protocol_version=0, port_handler=handler)
        bus.motors = {j: SimpleNamespace(id=i) for i, j in enumerate(JOINTS, 1)}
        bus.connect.side_effect = lambda: setattr(handler, "is_open", True)
        bus.disconnect.side_effect = lambda disable_torque: setattr(handler, "is_open", False)
        cal = {j: {"id": i, "range_min": 0, "range_max": 4095, "homing_offset": 0}
               for i, j in enumerate(JOINTS, 1)}
        bus.read_calibration.return_value = cal
        robot = SimpleNamespace(bus=bus, calibration=cal, calibration_fpath=Path(__file__))
        arm = Mock(site=0)
        arm.fk.return_value = np.array([.15, .01, .06])
        arm.kin_data.site_xmat = np.array([np.eye(3)])
        bus.sync_read.side_effect = lambda *a, **kw: registers()
        return Mock(), robot, arm

    def test_context_uses_bus_only_validates_and_closes_without_torque_write(self):
        course, robot, arm = self.make_fake_hardware()
        with patch("scripts.contact_sample.prepare", return_value=(course, robot, arm)):
            with ContactReader(Path("."), "fake", "unit") as reader:
                row = reader.read_state()
                self.assertEqual(row["origin_base_mm"], [150, 10, 60])
                self.assertEqual(row["rotation_base_from_tool"], np.eye(3).tolist())
                robot.bus.sync_read.side_effect = lambda register, **kw: registers(int(register == "Status"))
                with self.assertRaisesRegex(ValueError, "status"):
                    reader.read_state()
            robot.bus.disconnect.assert_called_once_with(disable_torque=False)
            self.assertFalse(robot.bus.port_handler.is_open)
            course.validate_calibrated_positions.assert_called_once()

    def test_calibration_mismatch_closes_port(self):
        course, robot, arm = self.make_fake_hardware()
        robot.bus.read_calibration.return_value = {}
        with patch("scripts.contact_sample.prepare", return_value=(course, robot, arm)):
            with self.assertRaisesRegex(ValueError, "不匹配"):
                with ContactReader(Path("."), "fake", "unit"):
                    self.fail("unexpected acceptance")
        robot.bus.disconnect.assert_called_once_with(disable_torque=False)


if __name__ == "__main__":
    unittest.main()
