"""Current-pose startup regressions: real course FK/units, fake six-axis bus, no hardware."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts.teach_so101 import load_course


COURSE = Path(__file__).resolve().parents[2] / 'so101_lab_new'
NAMES = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')
# Actual range and offset examples from the B robot's saved calibration (no serial access).
CAL_ROWS = [(820, 3445, 1976), (792, 3206, -2020), (904, 3102, -867),
            (919, 3204, -1468), (0, 4095, 2028), (2043, 3506, 739)]
REAL_JOINT = ['--backend', 'real', '--mode', 'joint', '--port', 'FAKE']


class FakeBus:
    def __init__(self, calibration):
        self.calibration = calibration
        self.positions = {n: (c.range_min + c.range_max) // 2 for n, c in calibration.items()}
        self.positions.update(shoulder_lift=1700, gripper=2073)
        self.goals = dict.fromkeys(NAMES, 0)
        self.reads, self.writes, self.disconnects = [], [], []
        self.is_connected = False
        self.staged = False
        self.seed_drift_ticks = 0
        self.goal_error_ticks = 0
        self.protocol_version = 0
        self.port_handler = object()
        self.packet_handler = SimpleNamespace(readTxRx=self.read_jaw_packet)
        self.motors = {n: SimpleNamespace(id=i) for i, n in enumerate(NAMES, 1)}
        values = {'Status': 0, 'Torque_Enable': 0, 'Operating_Mode': 0, 'Present_Voltage': 49,
                  'Min_Voltage_Limit': 40, 'Max_Voltage_Limit': 80, 'P_Coefficient': 16,
                  'I_Coefficient': 0, 'D_Coefficient': 32, 'Max_Torque_Limit': 1000,
                  'Protection_Current': 500, 'Overload_Torque': 80}
        self.registers = {key: dict.fromkeys(NAMES, v) for key, v in values.items()}
        for name, value in [('Max_Torque_Limit', 500), ('Protection_Current', 250), ('Overload_Torque', 25)]:
            self.registers[name]['gripper'] = value

    def connect(self):
        self.is_connected = True

    def read_jaw_packet(self, port, motor_id, address, length):
        assert (port, motor_id, address, length) == (self.port_handler, 6, 62, 4)
        voltage = self.read('Present_Voltage', 'gripper', normalize=False)
        status = self.read('Status', 'gripper', normalize=False)
        return [voltage, 25, 0, status], 0, status

    def disconnect(self, *, disable_torque):
        self.disconnects.append(disable_torque)
        self.is_connected = False

    def _normalize(self, raw_by_id):
        values = {}
        for i, raw in raw_by_id.items():
            name = NAMES[i-1]
            cal = self.calibration[name]
            if name == 'gripper':
                bounded = np.clip(raw, cal.range_min, cal.range_max)
                values[i] = 100 * (bounded - cal.range_min) / (cal.range_max - cal.range_min)
            else:
                values[i] = (raw - (cal.range_min + cal.range_max) / 2) * 360 / 4095
        return values

    def sync_read(self, name, motors=None, *, normalize=True, **kwargs):
        self.reads.append((name, normalize))
        if name in ('Present_Position', 'Goal_Position'):
            values = dict(self.positions if name == 'Present_Position' else self.goals)
            if self.staged:
                values['shoulder_pan'] += self.seed_drift_ticks if name == 'Present_Position' else self.goal_error_ticks
            if normalize:
                by_id = self._normalize({self.calibration[n].id: v for n, v in values.items()})
                values = {n: by_id[c.id] for n, c in self.calibration.items()}
        else:
            values = self.registers[name]
        keys = NAMES if motors is None else [motors] if isinstance(motors, str) else motors
        return {n: values[n] for n in keys}

    def read(self, name, motor, **kwargs):
        return self.sync_read(name, [motor], **kwargs)[motor]

    def sync_write(self, name, values, *, normalize=True, **kwargs):
        self.writes.append((name, dict(values), normalize))
        if name == 'Goal_Position' and normalize is False:
            self.goals.update(values)
            self.staged = True

    def enable_torque(self, *args, **kwargs):
        self.writes.append(('enable_torque', args, kwargs))
        self.registers['Torque_Enable'] = dict.fromkeys(NAMES, 1)

    def disable_torque(self, *args, **kwargs):
        self.writes.append(('disable_torque', args, kwargs))


class FakeRobot:
    def __init__(self):
        self.calibration = {n: SimpleNamespace(id=i, range_min=low, range_max=high,
                                               homing_offset=offset, drive_mode=0)
                            for i, (n, (low, high, offset)) in enumerate(zip(NAMES, CAL_ROWS), 1)}
        self.bus = FakeBus(self.calibration)
        self.id = 'fake'
        self.is_calibrated = True
        self.config = SimpleNamespace(position_p_coefficient=16, position_i_coefficient=0,
                                      position_d_coefficient=32, disable_torque_on_disconnect=False,
                                      port='FAKE')

    @property
    def is_connected(self):
        return self.bus.is_connected

    def configure(self):
        self.bus.writes.append(('configure', None, None))

    def get_observation(self):
        return {n + '.pos': v for n, v in self.bus.sync_read('Present_Position').items()}

    def send_action(self, action):
        self.bus.writes.append(('action', dict(action), True))
        return dict(action)

    def disconnect(self):
        self.bus.disconnect(disable_torque=self.config.disable_torque_on_disconnect)


@unittest.skipUnless((COURSE / 'control.py').is_file(), 'Adjacent course controller unavailable')
class CurrentStartTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.course = load_course(COURSE)

    def setUp(self):
        self.robot = FakeRobot()
        self.arm = self.course.ArmModel()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        fault_dir = patch.object(self.course, 'FAULT_LOG_DIR', Path(self.temp.name))
        fault_dir.start()
        self.addCleanup(fault_dir.stop)

    def test_middle_remains_default_and_current_is_accepted_for_real_control(self):
        self.assertEqual(self.course.parse_args(REAL_JOINT).start_pose, 'middle')
        self.assertEqual(self.course.parse_args(REAL_JOINT + ['--start-pose', 'current']).start_pose, 'current')
        ik = ['--backend', 'real', '--mode', 'ik', '--port', 'FAKE',
              '--model-alignment-confirmed', '--start-pose', 'current']
        self.assertEqual(self.course.parse_args(ik).start_pose, 'current')
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.course.parse_args(['--backend', 'sim', '--mode', 'joint',
                                    '--start-pose', 'current'])
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.course.parse_args(['--backend', 'real', '--mode', 'ik', '--port', 'FAKE',
                                    '--start-pose', 'current'])

    def test_in_range_nonmiddle_is_read_without_target_or_clipping(self):
        raw, q = self.course.read_current_start(self.arm, self.robot)
        self.assertEqual(raw, self.robot.bus.positions)
        actual = self.robot.bus.sync_read('Present_Position')
        self.assertLess(actual['shoulder_lift'], -10)
        expected = self.arm.from_observation({f'{n}.pos': actual[n] for n in NAMES})
        np.testing.assert_allclose(q, expected)
        self.assertFalse(self.robot.bus.writes)

    def test_folded_and_just_beyond_hard_limit_are_rejected_without_write(self):
        for shoulder in (813, 859):  # -104.26 and -100.22 degrees, both inside raw calibration.
            with self.subTest(raw=shoulder):
                self.robot.bus.positions['shoulder_lift'] = shoulder
                with self.assertRaises(self.course.PostureError):
                    self.course.read_current_start(self.arm, self.robot)
                self.assertFalse(self.robot.bus.writes)

    def test_raw_jaw_outside_calibration_cannot_be_hidden_by_normalized_zero(self):
        self.robot.bus.positions['gripper'] = self.robot.calibration['gripper'].range_min - 1
        self.assertEqual(self.robot.bus.sync_read('Present_Position')['gripper'], 0.)
        with self.assertRaises((self.course.ControlError, ValueError)):
            self.course.seed_current_start(self.arm, self.robot)
        self.assertFalse(self.robot.bus.writes)

    def test_seed_is_exact_raw_observation_not_enabled_or_normalized(self):
        raw = self.robot.bus.positions.copy()
        q = self.course.seed_current_start(self.arm, self.robot)
        self.assertEqual(self.robot.bus.writes, [('Goal_Position', raw, False)])
        self.assertIn(('Goal_Position', False), self.robot.bus.reads)
        expected = self.arm.from_observation({f'{n}.pos': v for n, v in self.robot.bus.sync_read('Present_Position').items()})
        np.testing.assert_allclose(q, expected)

    def test_mismatched_readback_or_three_tick_drift_never_enables(self):
        for attribute, error in [('goal_error_ticks', 1), ('seed_drift_ticks', 3)]:
            with self.subTest(attribute=attribute):
                robot = FakeRobot()
                setattr(robot.bus, attribute, error)
                with self.assertRaises((self.course.ControlError, ValueError)):
                    self.course.seed_current_start(self.arm, robot)
                self.assertTrue(robot.bus.staged)
                self.assertEqual(robot.bus.writes, [('Goal_Position', robot.bus.positions, False)])

    def test_health_fails_before_any_seed(self):
        for reg, value in [('Operating_Mode', 1), ('Torque_Enable', 1), ('Status', 1),
                           ('Present_Voltage', 38), ('P_Coefficient', 12), ('I_Coefficient', 4),
                           ('D_Coefficient', 0), ('Max_Torque_Limit', 501),
                           ('Protection_Current', 251), ('Overload_Torque', 26)]:
            with self.subTest(reg=reg):
                robot = FakeRobot()
                robot.bus.registers[reg]['gripper'] = value
                with self.assertRaises((self.course.ControlError, ValueError)):
                    self.course.seed_current_start(self.arm, robot)
                self.assertFalse(robot.bus.writes)
        robot = FakeRobot()
        robot.is_calibrated = False
        with self.assertRaises((self.course.ControlError, ValueError)):
            self.course.seed_current_start(self.arm, robot)
        self.assertFalse(robot.bus.writes)

    def test_a_dip_after_seeding_never_enables_or_writes_a_second_goal(self):
        original_read = self.robot.bus.sync_read
        def late_dip(register, *args, **kwargs):
            values = original_read(register, *args, **kwargs)
            if register == 'Present_Voltage' and self.robot.bus.staged and 'gripper' in values:
                values['gripper'] = 38
            return values
        with patch.object(self.robot.bus, 'sync_read', side_effect=late_dip):
            with self.assertRaises(self.course.MotorStatusFault):
                self.course.seed_current_start(self.arm, self.robot)
        self.assertEqual(self.robot.bus.writes, [('Goal_Position', self.robot.bus.positions, False)])
        self.assertIsNotNone(self.robot._course_motor_fault)

    def test_noninteractive_latched_alarm_disconnects_without_hold_write_or_waiting(self):
        robot = self.robot
        robot.bus.registers['Status']['gripper'] = 1
        follower = ModuleType('lerobot.robots.so_follower')
        follower.SO101FollowerConfig = lambda **kwargs: SimpleNamespace(**kwargs)
        follower.SO101Follower = lambda config: robot
        with patch.dict(sys.modules, {'lerobot.robots.so_follower': follower}), \
                patch.object(sys, 'stdin', StringIO()), redirect_stdout(StringIO()), \
                patch.object(self.course, 'diagnostic_read_loop') as diagnostic_loop:
            with self.assertRaises(SystemExit) as exc:
                self.course.main(REAL_JOINT + ['--start-pose', 'current'])
        self.assertNotEqual(exc.exception.code, 0)
        diagnostic_loop.assert_not_called()
        self.assertEqual(robot._course_motor_fault['device_status_raw']['gripper'], 1)
        self.assertEqual(robot.bus.disconnects, [False])
        self.assertFalse(robot.bus.writes)

    def run_terminal(self, robot, take_keys):
        follower = ModuleType('lerobot.robots.so_follower')
        follower.SO101FollowerConfig = lambda **kwargs: SimpleNamespace(**kwargs)
        follower.SO101Follower = lambda config: robot
        tty = SimpleNamespace(isatty=lambda: True)
        with patch.dict(sys.modules, {'lerobot.robots.so_follower': follower}), \
                patch.object(sys, 'stdin', tty), redirect_stdout(StringIO()), \
                patch.object(self.course, 'terminal_keys', side_effect=lambda: nullcontext(lambda: '')), \
                patch.object(self.course, 'read_key_batch', side_effect=take_keys), \
                patch('builtins.input', side_effect=EOFError('No support/release confirmation')):
            self.course.main(REAL_JOINT + ['--start-pose', 'current'])

    def test_terminal_current_takeover_k_repeat_then_one_joint_step(self):
        robot = self.robot
        robot.bus.positions.update(shoulder_lift=884, elbow_flex=3050)  # -98.02°, +92.04°
        seed = dict(robot.bus.positions)
        initial = robot.get_observation()
        commands = iter((['k'], ['k', 'k'], [], ['e'], ['x']))
        snapshots = []
        def keys(_):
            snapshots.append(list(robot.bus.writes))
            return next(commands)
        self.run_terminal(robot, keys)
        self.assertEqual(snapshots[0], [])
        self.assertEqual(snapshots[1], [('Goal_Position', seed, False), ('enable_torque', (), {})])
        self.assertEqual(snapshots[2], snapshots[1])
        self.assertEqual(snapshots[3], snapshots[1])
        first_step = snapshots[4]
        self.assertEqual(len(first_step), 3)
        kind, action, _ = first_step[-1]
        self.assertEqual(kind, 'action')
        self.assertEqual(set(action), set(initial))
        for axis in NAMES:
            key = axis + '.pos'
            c = robot.calibration[axis]
            if axis == 'gripper':
                raw = int(action[key] / 100 * (c.range_max - c.range_min) + c.range_min)
            else:
                raw = int(action[key] * 4095 / 360 + (c.range_min + c.range_max) / 2)
            if axis == 'elbow_flex':
                self.assertGreater(initial[key] - action[key], 0)
                self.assertLessEqual(initial[key] - action[key], 0.5 + 1e-8)
                self.assertTrue(0 < seed[axis] - raw <= 6)
            else:
                self.assertAlmostEqual(action[key], initial[key], places=8)
                self.assertEqual(raw, seed[axis])
        self.assertEqual(robot.bus.disconnects, [False])
    def test_terminal_partial_enable_failure_preserves_fault_and_no_goal_rewrite(self):
        robot = self.robot
        robot.bus.positions.update(shoulder_lift=884, elbow_flex=3050)
        def partial_enable():
            robot.bus.writes.append(('partial_enable', None, None))
            robot.bus.registers['Torque_Enable']['shoulder_pan'] = 1
            raise OSError('Simulated loss during enable')
        with patch.object(robot.bus, 'enable_torque', side_effect=partial_enable), \
                self.assertRaises(SystemExit):
            self.run_terminal(robot, lambda _: ['k'])
        self.assertEqual(robot.bus.writes, [('Goal_Position', robot.bus.positions, False),
                                            ('partial_enable', None, None)])
        self.assertEqual(robot._course_motor_fault['stage'], 'current_enable')
        self.assertEqual(robot.bus.registers['Torque_Enable']['shoulder_pan'], 1)
        self.assertEqual(robot.bus.disconnects, [False])
    def test_noninteractive_main_is_strictly_readonly_for_valid_and_invalid_start(self):
        follower = ModuleType('lerobot.robots.so_follower')
        follower.SO101FollowerConfig = lambda **kwargs: SimpleNamespace(**kwargs)
        for shoulder in (1700, 813):
            with self.subTest(raw=shoulder):
                robot = FakeRobot()
                robot.bus.positions['shoulder_lift'] = shoulder
                follower.SO101Follower = lambda config: robot
                output = StringIO()
                with patch.dict(sys.modules, {'lerobot.robots.so_follower': follower}), \
                        patch.object(sys, 'stdin', StringIO()), redirect_stdout(output), \
                        patch('builtins.input', side_effect=AssertionError('Noninteractive should never ask for motion')):
                    if shoulder == 813:
                        with self.assertRaises(SystemExit) as rejected:
                            self.course.main(REAL_JOINT + ['--start-pose', 'current'])
                        self.assertEqual(rejected.exception.code, 2)
                    else:
                        self.course.main(REAL_JOINT + ['--start-pose', 'current'])
                self.assertIn(f'姿态合格={shoulder == 1700}', output.getvalue())
                self.assertIn(('Present_Position', False), robot.bus.reads)
                self.assertFalse(robot.bus.writes)
                self.assertEqual(robot.bus.disconnects, [False])

    def test_default_middle_still_uses_course_active_configure_after_manual_confirmation(self):
        robot = self.robot
        robot.bus.positions['shoulder_lift'] = 1999  # Existing default middle startup.
        follower = ModuleType('lerobot.robots.so_follower')
        follower.SO101FollowerConfig = lambda **kwargs: SimpleNamespace(**kwargs)
        follower.SO101Follower = lambda config: robot
        with patch.dict(sys.modules, {'lerobot.robots.so_follower': follower}), \
                patch.object(sys, 'stdin', SimpleNamespace(isatty=lambda: True)), redirect_stdout(StringIO()), \
                patch('builtins.input', side_effect=['', EOFError('End without release')]) as prompt, \
                patch.object(self.course, 'terminal_keys', side_effect=lambda: nullcontext(lambda: '')), \
                patch.object(self.course, 'read_key_batch', return_value=['x']):
            self.course.main(REAL_JOINT)
        self.assertEqual(prompt.call_count, 2)
        self.assertEqual([w[0] for w in robot.bus.writes], ['Goal_Position', 'configure', 'action'])
        self.assertTrue(robot.bus.writes[0][2])  # Default path preserves its calibrated goal representation.
        self.assertEqual(robot.bus.disconnects, [False])


if __name__ == '__main__':
    unittest.main()
