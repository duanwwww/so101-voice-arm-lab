"""Course startup voltage grace is a read-only check before taking control."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.teach_so101 import load_course
from tests.test_course_current_start import COURSE, FakeRobot


def jaw_reply(volts_tenths, *, status=0, packet_error=0):
    return [volts_tenths, 25, 0, status], 0, packet_error


@unittest.skipUnless((COURSE / "control.py").is_file(), "Adjacent course controller not present")
class GripperVoltageRetryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = load_course(COURSE)

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        log_dir = patch.object(self.course, "FAULT_LOG_DIR", Path(folder.name))
        log_dir.start()
        self.addCleanup(log_dir.stop)
        wait = patch.object(self.course.time, "sleep")
        wait.start()
        self.addCleanup(wait.stop)

    def device(self, replies, *, on_sync_read=None):
        robot = FakeRobot()
        bus = robot.bus
        bus.port_handler = object()
        replies = iter(replies)

        def read_jaw(port, motor_id, address, size):
            self.assertIs(port, bus.port_handler)
            self.assertEqual((motor_id, address, size), (6, 62, 4))
            return next(replies)

        jaw = Mock(side_effect=read_jaw)
        bus.packet_handler = SimpleNamespace(readTxRx=jaw)
        if on_sync_read:
            read = bus.sync_read

            def sample(register, *args, **kwargs):
                if jaw.call_count:
                    on_sync_read(register, bus.registers)
                return read(register, *args, **kwargs)

            bus.sync_read = sample
        self.addCleanup(self.assertEqual, bus.writes, [])
        return robot, jaw

    def test_single_low_gripper_read_needs_two_healthy_confirmations(self):
        robot, jaw = self.device([jaw_reply(38), jaw_reply(49), jaw_reply(49)])
        self.course.check_current_start_health(robot)
        self.assertEqual(jaw.call_count, 3)
        self.assertIsNone(getattr(robot, "_course_motor_fault", None))

    def test_healthy_gripper_does_not_delay_startup(self):
        robot, jaw = self.device([jaw_reply(49)])
        self.course.check_current_start_health(robot)
        self.assertEqual(jaw.call_count, 1)

    def test_grace_does_not_cover_overvoltage_or_large_undervoltage(self):
        for value in (37, 80, 81):
            with self.subTest(value=value):
                robot, jaw = self.device([jaw_reply(value)])
                with self.assertRaises(self.course.MotorStatusFault):
                    self.course.check_current_start_health(robot)
                self.assertEqual(jaw.call_count, 1)

    def test_healthy_readback_outside_the_grace_interval_is_not_recovery(self):
        robot, _ = self.device([jaw_reply(38), jaw_reply(49)])
        with patch.object(self.course.time, 'monotonic', side_effect=[100.,100.25]):
            with self.assertRaisesRegex(self.course.MotorStatusFault, '200 ms'):
                self.course.check_current_start_health(robot)

    def test_failed_communication_or_truncated_reply_cannot_confirm_recovery(self):
        for invalid in (([49, 25, 0, 0], -1, 0), ([49, 25, 0], 0, 0)):
            with self.subTest(reply=invalid):
                robot, jaw = self.device([jaw_reply(38), invalid])
                with self.assertRaises(self.course.MotorStatusFault):
                    self.course.check_current_start_health(robot)
                self.assertEqual(jaw.call_count, 2)
                self.assertIsNotNone(robot._course_motor_fault)

    def test_repeated_low_read_latches_even_after_one_normal_confirmation(self):
        for volts in ([38, 39], [38, 49, 39]):
            with self.subTest(volts=volts):
                robot, jaw = self.device([jaw_reply(v) for v in volts])
                with self.assertRaises(self.course.MotorStatusFault):
                    self.course.check_current_start_health(robot)
                self.assertEqual(jaw.call_count, len(volts))
                self.assertIsNotNone(robot._course_motor_fault)

    def test_gripper_hardware_fault_in_any_packet_latches_immediately(self):
        for prefix in ([], [jaw_reply(38)], [jaw_reply(38), jaw_reply(49)]):
            for fault in (jaw_reply(38, status=1), jaw_reply(49, packet_error=1)):
                with self.subTest(prefix=len(prefix), fault=fault):
                    robot, jaw = self.device([*prefix, fault])
                    with self.assertRaises(self.course.MotorStatusFault):
                        self.course.check_current_start_health(robot)
                    self.assertEqual(jaw.call_count, len(prefix) + 1)
                    self.assertIsNotNone(robot._course_motor_fault)

    def test_body_protection_and_body_voltage_keep_immediate_stop(self):
        for register, bad_value in (("Status", 1), ("Present_Voltage", 38)):
            with self.subTest(register=register):
                robot, jaw = self.device([jaw_reply(49)])
                robot.bus.registers[register]["shoulder_lift"] = bad_value
                with self.assertRaises(self.course.MotorStatusFault):
                    self.course.check_current_start_health(robot)
                self.assertLessEqual(jaw.call_count, 1)
                self.assertIsNotNone(robot._course_motor_fault)

    def test_recovery_rechecks_all_axes_for_fault_voltage_or_unexpected_torque(self):
        for field, value in (("Status", 4), ("Present_Voltage", 38), ("Torque_Enable", 1)):
            with self.subTest(field=field):
                def change(register, registers):
                    if register == field:
                        registers[field]["elbow_flex"] = value

                robot, jaw = self.device([jaw_reply(38), jaw_reply(49), jaw_reply(49)],
                                         on_sync_read=change)
                with self.assertRaises(self.course.ControlError):
                    self.course.check_current_start_health(robot)
                self.assertLessEqual(jaw.call_count, 2)
                if field != "Torque_Enable":
                    self.assertIsNotNone(robot._course_motor_fault)


if __name__ == "__main__":
    unittest.main()
