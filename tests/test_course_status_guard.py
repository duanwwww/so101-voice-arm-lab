"""Offline checks for the adjacent course controller's minimal status guard."""

import importlib.util
from contextlib import contextmanager
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


COURSE = Path(__file__).resolve().parents[2] / 'so101_lab_new'
if (COURSE / 'control.py').is_file():
    sys.path.insert(0, str(COURSE))
    try:
        spec = importlib.util.spec_from_file_location('course_control_status_test', COURSE / 'control.py')
        control = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(control)
    finally:
        sys.path.remove(str(COURSE))
else:
    control = None


@unittest.skipIf(control is None, 'Adjacent course controller not present')
class CourseStatusGuardTests(unittest.TestCase):
    def robot(self, status=None):
        return SimpleNamespace(
            id='fake', config=SimpleNamespace(port='FAKE', disable_torque_on_disconnect=False),
            bus=SimpleNamespace(sync_read=Mock(return_value=status or {'wrist_flex': 0}), is_connected=True),
            is_connected=True, send_action=Mock(return_value={'wrist_flex.pos': 1}), disconnect=Mock(),
        )

    def test_normal_command_path_is_preserved(self):
        robot = self.robot()
        result = control.send_action_checked(robot, {'wrist_flex.pos': 1}, 'test')
        robot.bus.sync_read.assert_called_once_with('Status', normalize=False)
        robot.send_action.assert_called_once_with({'wrist_flex.pos': 1})
        self.assertEqual(result, {'wrist_flex.pos': 1})

    def test_fault_is_saved_raw_and_cannot_resume_after_status_clears(self):
        robot = self.robot({'wrist_flex': 32, 'shoulder_lift': 0})
        with tempfile.TemporaryDirectory() as tmp, patch.object(control, 'FAULT_LOG_DIR', Path(tmp)):
            with self.assertRaises(control.ControlError):
                control.send_action_checked(robot, {'wrist_flex.pos': 1}, 'test')
            robot.send_action.assert_not_called()
            saved = json.loads(Path(robot._course_motor_fault['log_path']).read_text(encoding='utf-8'))
            self.assertEqual(saved['device_status_raw'], {'wrist_flex': 32, 'shoulder_lift': 0})
            robot.bus.sync_read.return_value = {'wrist_flex': 0, 'shoulder_lift': 0}
            with self.assertRaises(control.ControlError):
                control.send_action_checked(robot, {'wrist_flex.pos': 2}, 'test_again')
            self.assertEqual(robot.bus.sync_read.call_count, 1)
            self.assertEqual(len(list(Path(tmp).glob('*.json'))), 1)
            robot.send_action.assert_not_called()

    def test_fault_shutdown_skips_hold_but_keeps_supported_release(self):
        robot = self.robot()
        robot._course_motor_fault = {'device_status_raw': {'wrist_flex': 8}}
        with patch.object(control, 'hold_current_position') as hold, patch('builtins.input', return_value=''):
            control.shutdown_real(robot)
        hold.assert_not_called()
        self.assertTrue(robot.config.disable_torque_on_disconnect)
        robot.disconnect.assert_called_once()

    def test_normal_shutdown_still_holds_and_asks_for_release(self):
        robot = self.robot()
        with patch.object(control, 'hold_current_position') as hold, patch('builtins.input', return_value=''):
            control.shutdown_real(robot)
        hold.assert_called_once_with(robot)
        self.assertTrue(robot.config.disable_torque_on_disconnect)

    def test_unreadable_status_also_stops_without_sending_goal(self):
        robot = self.robot()
        robot.bus.sync_read.side_effect = OSError('fake disconnected bus')
        with tempfile.TemporaryDirectory() as tmp, patch.object(control, 'FAULT_LOG_DIR', Path(tmp)):
            with self.assertRaises(control.ControlError):
                control.send_action_checked(robot, {}, 'test')
        self.assertIsNone(robot._course_motor_fault['device_status_raw'])
        robot.send_action.assert_not_called()

    def test_diagnostic_loop_keeps_reading_after_clear_without_any_goal(self):
        robot = self.robot({'wrist_flex': 32})
        @contextmanager
        def keys():
            yield lambda: ''
        with tempfile.TemporaryDirectory() as tmp, patch.object(control, 'FAULT_LOG_DIR', Path(tmp)):
            with self.assertRaises(control.MotorStatusFault):
                control.send_action_checked(robot, {}, 'test')
            robot.bus.sync_read.return_value = {'wrist_flex': 0}
            robot.bus.sync_read.reset_mock()
            with patch.object(control, 'terminal_keys', keys), \
                 patch.object(control, 'read_key_batch', side_effect=[[], [], ['x']]), \
                 patch.object(control.time, 'sleep'):
                control.diagnostic_read_loop(robot)
            rows = [json.loads(line) for line in Path(robot._course_motor_fault['diagnostic_log_path']).read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[0]['registers']['Status'], {'wrist_flex': 0})
            self.assertEqual(robot.bus.sync_read.call_count, 8)
            self.assertEqual(robot._course_motor_fault['device_status_raw'], {'wrist_flex': 32})
            robot.send_action.assert_not_called()
            robot.disconnect.assert_not_called()


if __name__ == '__main__':
    unittest.main()
