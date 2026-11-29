"""Offline safety checks: never import a hardware driver or open a port."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from scripts.so101_readonly import (
    ReadOnlyPortGuard, ReadOnlyViolation, capture_report,
    compare_calibration, validate_read_packet,
)


def frame(instruction, params=(), motor_id=1):
    body = [motor_id, len(params) + 2, instruction, *params]
    return bytes([255, 255, *body, (~sum(body)) & 255])


class FakePort:
    is_open = False

    def __init__(self):
        self.sent = []

    def writePort(self, packet):
        self.sent.append(bytes(packet))
        return len(packet)

    def closePort(self):
        self.is_open = False


class ReadOnlyTests(unittest.TestCase):
    def test_read_packets_pass(self):
        port = FakePort()
        guard = ReadOnlyPortGuard(port)
        packets = [frame(1), frame(2, [56, 2]), frame(0x82, [56, 2, 1, 2], 254)]
        for packet in packets:
            port.writePort(packet)
        self.assertEqual(port.sent, packets)
        self.assertEqual(dict(guard.sent), {"PING": 1, "READ": 1, "SYNC_READ": 1})

    def test_every_nonread_instruction_blocked_before_transport(self):
        port = FakePort()
        guard = ReadOnlyPortGuard(port)
        for instruction in set(range(256)) - {1, 2, 0x82}:
            with self.subTest(instruction=instruction), self.assertRaises(ReadOnlyViolation):
                port.writePort(frame(instruction, [40, 1]))
        self.assertEqual(port.sent, [])
        self.assertEqual(len(guard.blocked), 253)

    def test_malformed_or_combined_frames_blocked(self):
        ping = frame(1)
        invalid = [b"", ping[:-1], b"\x00" + ping[1:], ping + ping,
                   ping[:-1] + bytes([ping[-1] ^ 1]), frame(1, [40, 1]),
                   frame(2, [40, 1, 1]), frame(2, [40, 0]), frame(2, [255, 2]),
                   frame(0x82, [56, 2, 1], 1), frame(0x82, [56, 2, 254], 254)]
        for packet in invalid:
            with self.subTest(packet=packet), self.assertRaises(ReadOnlyViolation):
                validate_read_packet(packet)

    def test_log_no_overwrite_before_robot_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "snapshot.json"
            output.write_text("old", encoding="utf-8")
            def forbidden(*args):
                self.fail("Robot must not be constructed when log exists")
            with self.assertRaises(FileExistsError):
                capture_report("FAKE", "fake", output, forbidden)
            self.assertEqual(output.read_text(encoding="utf-8"), "old")

    def test_unsafe_connection_attempt_blocked_and_disconnected_without_torque(self):
        port = FakePort()
        calls = []
        def connect():
            port.is_open = True
            port.writePort(frame(3, [40, 1]))  # unexpected torque-enable write
        def disconnect(*, disable_torque):
            calls.append(disable_torque)
            port.closePort()
        robot = SimpleNamespace(bus=SimpleNamespace(
            port_handler=port, protocol_version=0, connect=connect, disconnect=disconnect,
        ), calibration={}, calibration_fpath="fake.json")
        with tempfile.TemporaryDirectory() as tmp:
            result = capture_report("FAKE", "fake", Path(tmp) / "log.json", lambda *args: robot)
        self.assertEqual(result["status"], "error")
        self.assertEqual(port.sent, [])
        self.assertEqual(calls, [False])
        self.assertEqual(len(result["transmit_guard"]["blocked_packets"]), 1)

    def test_calibration_comparison_ignores_software_drive_mode(self):
        local = {"joint": {"id": 1, "homing_offset": 2, "range_min": 0,
                           "range_max": 4095, "drive_mode": 1}}
        device = {"joint": {**local["joint"], "drive_mode": 0}}
        self.assertTrue(compare_calibration(local, device)["matches_device_registers"])
        device["joint"]["homing_offset"] = 3
        self.assertFalse(compare_calibration(local, device)["matches_device_registers"])
        self.assertFalse(compare_calibration({}, {})["matches_device_registers"])


if __name__ == "__main__":
    unittest.main()
