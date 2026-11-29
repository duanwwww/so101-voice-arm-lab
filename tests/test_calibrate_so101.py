"""Calibration safety tests with fake transports; no real port is opened."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from scripts.calibrate_so101 import (
    CalibrationPortGuard, ReadOnlyViolation, run_calibration, validate_calibration_packet,
)
from tests.test_so101_readonly import FakePort, frame


class CalibrationSafetyTests(unittest.TestCase):
    def test_only_calibration_writes_allowed(self):
        port = FakePort()
        guard = CalibrationPortGuard(port)
        guard.calibration_writes_enabled = True
        for address, value in [(9, 0), (11, 4095), (31, 4095)]:
            port.writePort(frame(3, [address, value & 255, value >> 8]))
        for address in (33, 40, 55):
            port.writePort(frame(3, [address, 0]))
        port.writePort(frame(0x83, [31, 2, 1, 0, 8, 2, 1, 0], 254))
        self.assertEqual(len(port.sent), 7)

    def test_goal_torque_enable_and_other_writes_blocked(self):
        port = FakePort()
        guard = CalibrationPortGuard(port)
        guard.calibration_writes_enabled = True
        invalid = [frame(3, [40, 1]), frame(3, [42, 0, 8]), frame(3, [33, 1]),
                   frame(3, [55, 1]), frame(3, [9, 0, 16]), frame(3, [31, 0, 16]),
                   frame(3, [9, 0, 0, 255, 15]), frame(0x83, [40, 1, 1, 1], 254),
                   frame(0x83, [42, 2, 1, 0, 8], 254), frame(3, [40, 0], 254)]
        for packet in invalid:
            with self.subTest(packet=packet), self.assertRaises(ReadOnlyViolation):
                port.writePort(packet)
        for opcode in set(range(256)) - {1, 2, 3, 0x82, 0x83}:
            with self.subTest(opcode=opcode), self.assertRaises(ReadOnlyViolation):
                port.writePort(frame(opcode))
        self.assertEqual(port.sent, [])

    def test_malformed_and_multi_packets_blocked(self):
        ping = frame(1)
        invalid = [ping + frame(3, [40, 1]), ping[:-1], b"\x00" + ping[1:],
                   frame(0x83, [9, 2, 1, 0], 254), frame(0x83, [40, 1, 1, 0, 1, 0], 254)]
        for packet in invalid:
            with self.subTest(packet=packet), self.assertRaises(ReadOnlyViolation):
                validate_calibration_packet(packet)

    def test_writes_blocked_before_backup_gate(self):
        port = FakePort()
        CalibrationPortGuard(port)
        with self.assertRaises(ReadOnlyViolation):
            port.writePort(frame(3, [40, 0]))
        self.assertEqual(port.sent, [])

    def make_robot(self, tmp, output, interrupt=False):
        calibration_path = Path(tmp) / "new_calibration.json"
        data = {f"joint{n}": {"id": n, "drive_mode": 0, "homing_offset": 0,
                             "range_min": 0, "range_max": 4095} for n in range(1, 7)}
        port = FakePort()
        disconnect_calls = []
        def connect():
            port.is_open = True
            port.writePort(frame(1))
        def disconnect(*, disable_torque):
            disconnect_calls.append(disable_torque)
            port.closePort()
        bus = SimpleNamespace(
            port_handler=port, protocol_version=0,
            motors={key: SimpleNamespace(id=item["id"]) for key, item in data.items()},
            connect=connect, disconnect=disconnect, read_calibration=lambda: data,
            read=lambda *args, **kwargs: 0,
        )
        def calibrate():
            # At the first attempted write the original snapshot is already durable on disk.
            backup = output.with_name(output.name + ".before.json")
            original = json.loads(backup.read_text(encoding="utf-8"))
            self.assertEqual(original["device_calibration"], data)
            self.assertEqual(len(original["motor_registers"]), 6)
            checkpoint = json.loads(output.read_text(encoding="utf-8"))
            self.assertTrue(checkpoint["original_state_backup_persisted"])
            port.writePort(frame(3, [40, 0]))
            if interrupt:
                raise KeyboardInterrupt("test interrupt")
            calibration_path.write_text(json.dumps(data), encoding="utf-8")
        robot = SimpleNamespace(bus=bus, calibration={}, calibration_fpath=calibration_path,
                                calibrate=calibrate)
        return robot, port, disconnect_calls

    def test_backup_before_write_and_success_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "calibration.json"
            robot, port, disconnects = self.make_robot(tmp, output)
            result = run_calibration("FAKE", "new_arm", output, lambda *args: robot,
                                     lambda prompt: "开始校准")
            self.assertEqual(result["status"], "calibration_complete_verified")
            self.assertEqual(disconnects, [False])
            self.assertFalse(port.is_open)
            self.assertEqual(len(result["transmit_guard"]["register_writes_attempted"]), 1)
            self.assertFalse(result["transmit_guard"]["calibration_writes_enabled"])

    def test_interrupted_calibration_is_incomplete_and_not_restored(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "calibration.json"
            robot, port, disconnects = self.make_robot(tmp, output, interrupt=True)
            result = run_calibration("FAKE", "new_arm", output, lambda *args: robot,
                                     lambda prompt: "开始校准")
            self.assertEqual(result["status"], "calibration_incomplete")
            self.assertFalse(result["automatic_restore"])
            self.assertEqual(port.sent, [frame(1), frame(3, [40, 0])])
            self.assertEqual(disconnects, [False])

    def test_existing_calibration_and_log_rejected_before_connect(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "calibration.json"
            robot, port, _ = self.make_robot(tmp, output)
            robot.calibration_fpath.write_text("{}", encoding="utf-8")
            result = run_calibration("FAKE", "new_arm", output, lambda *args: robot,
                                     lambda prompt: self.fail("Should not prompt"))
            self.assertEqual(result["status"], "failed_before_calibration_writes")
            self.assertEqual(port.sent, [])
            with self.assertRaises(FileExistsError):
                run_calibration("FAKE", "new_arm", output, lambda *args: self.fail("No creation"))


if __name__ == "__main__":
    unittest.main()
