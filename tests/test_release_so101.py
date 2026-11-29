"""Offline tests of the supported-arm release guard. Never access a serial port."""
import tempfile
import unittest
from pathlib import Path

from scripts.release_so101 import ReleaseOnlyGuard, release
from scripts.so101_readonly import ReadOnlyViolation
from tests.test_so101_readonly import FakePort, frame


class ReleaseTests(unittest.TestCase):
    def test_only_five_body_torque_off_writes_pass(self):
        port = FakePort()
        guard = ReleaseOnlyGuard(port)
        for motor in range(1, 6):
            port.writePort(frame(3, [40, 0], motor))
        self.assertEqual(len(guard.writes), 5)
        for motor, address, value in [(1, 40, 1), (6, 40, 0), (1, 42, 0), (1, 55, 0)]:
            with self.assertRaises(ReadOnlyViolation):
                port.writePort(frame(3, [address, value], motor))
        self.assertEqual(len(port.sent), 5)

    def test_bad_frames_and_broadcasts_never_reach_transport(self):
        port = FakePort()
        ReleaseOnlyGuard(port)
        valid = frame(3, [40, 0])
        for packet in [valid + valid, valid[:-1], b'', frame(0x83, [40, 1, 1, 0], 254),
                       valid[:-1] + bytes([valid[-1] ^ 1])]:
            with self.assertRaises(ReadOnlyViolation):
                port.writePort(packet)
        self.assertEqual(port.sent, [])

    def test_missing_support_and_existing_log_prevent_connection(self):
        def forbidden(*args):
            self.fail('Must reject before constructing a robot')
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / 'release.json'
            with self.assertRaises(RuntimeError):
                release('FAKE', 'fake', output, supported=False, factory=forbidden)
            self.assertFalse(output.exists())
            output.write_text('keep', encoding='utf-8')
            with self.assertRaises(FileExistsError):
                release('FAKE', 'fake', output, supported=True, factory=forbidden)
            self.assertEqual(output.read_text(encoding='utf-8'), 'keep')


if __name__ == '__main__':
    unittest.main()
