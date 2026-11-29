"""Targeted handover/contact regressions for the formal bridge; fake bus only."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from tests.test_hold_session_local import Bus, Clock, hold as v2


@unittest.skipIf(v2 is None, 'Adjacent course controller unavailable')
class V2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        cal = {n: SimpleNamespace(id=i, homing_offset=0, range_min=0, range_max=4095)
               for i, n in enumerate(v2.JOINTS, 1)}
        self.bus, self.clock = Bus(cal), Clock()
        robot = SimpleNamespace(bus=self.bus, calibration=cal, id='None', config=SimpleNamespace(port='FAKE'))
        self.session = v2.HoldSession(robot, v2.ArmModel(), Path(self.tmp.name) / 'session-v2.json', self.clock)
        self.command_index = 0

    def tearDown(self):
        self.session.finish()
        self.tmp.cleanup()

    def command(self, op, **values):
        self.command_index += 1
        return self.session.command({'id': f'v2-{self.command_index}', 'op': op, **values})

    def test_predicted_gap_seventeen_is_waiting_not_contact_and_recovery_resumes(self):
        self.command('engage_hold')
        self.command('close_gripper')
        self.session.grip_goal = 2715
        self.session.goals['gripper'] = self.bus.goals['gripper'] = 2715
        self.bus.raw['gripper'] = 2724  # actual lag=9, next-goal gap=17
        count = len(self.bus.port_handler.sent)
        for _ in range(5):
            self.clock.advance(.16)
            self.session.tick()
        self.assertEqual(self.session.state, 'CLOSING')
        self.assertIsNone(self.session.active['contact_since'])
        self.assertFalse(self.session.grip_evidence)
        self.assertEqual(len(self.bus.port_handler.sent), count)
        self.bus.raw['gripper'] = 2720  # lag=5, next gap=13: safe to continue
        self.clock.advance(.16)
        self.session.tick()
        self.assertEqual(self.session.grip_goal, 2707)
        self.assertEqual(self.session.state, 'CLOSING')
        # A brief actual lag >12 must also reset if it recovers before 300ms.
        self.bus.raw['gripper'] = self.session.grip_goal + 15
        self.clock.advance(.16)
        self.session.tick()
        self.assertIsNotNone(self.session.active['contact_since'])
        self.bus.raw['gripper'] = self.session.grip_goal + 5
        self.clock.advance(.16)
        self.session.tick()
        self.assertIsNone(self.session.active['contact_since'])
        self.assertEqual(self.session.state, 'CLOSING')

    def test_adopt_is_zero_write_and_mismatched_goal_is_rejected(self):
        self.bus.torques = {n: 1 for n in v2.JOINTS}
        self.bus.goals['gripper'] = 2715
        self.bus.raw['gripper'] = 2720
        expected = dict(self.bus.goals)
        wrong = {**expected, 'gripper': 2714}
        with self.assertRaises(v2.SessionError):
            self.command('adopt_hold', expected_goals=wrong, open_raw=2731)
        self.assertEqual(self.bus.port_handler.sent, [])
        self.assertTrue(self.session.torque_may_be_enabled)
        result = self.command('adopt_hold', expected_goals=expected, open_raw=2731)
        self.assertEqual(result['state'], 'ENGAGED_HOLD')
        self.assertTrue(result['armed'])
        self.assertTrue(result['adoption_observe_only'])
        self.assertEqual(result['goals_raw'], expected)
        self.assertEqual(self.session.open_raw, 2731)
        self.assertEqual(self.session.grip_goal, 2715)
        self.clock.advance(.5)
        self.session.tick()
        self.assertEqual(self.bus.port_handler.sent, [])
        self.assertEqual(self.command('exit')['state'], 'HOLDING_UNKNOWN')

    def test_adopted_open_explicitly_exits_read_only_monitoring(self):
        self.bus.torques = {n: 1 for n in v2.JOINTS}
        self.bus.goals['gripper'] = 2715
        self.bus.raw['gripper'] = 2715
        expected = dict(self.bus.goals)
        self.command('adopt_hold', expected_goals=expected, open_raw=2731)
        result = self.command('open_gripper', supported_object=True)
        self.assertEqual(result['state'], 'OPENING')
        self.assertFalse(result['adoption_observe_only'])
        self.clock.advance(.16)
        self.session.tick()
        self.assertGreater(self.session.grip_goal, 2715)

    def test_open_hold_allows_body_alignment_then_close(self):
        self.command('engage_hold')
        self.session.state = 'OPEN_HOLD'
        self.command('move_relative', dx_mm=1, dy_mm=0, dz_mm=0,
                     path_reviewed=True)
        for _ in range(160):
            self.clock.advance(.05)
            self.session.tick()
            if self.session.active is None:
                break
        self.assertEqual(self.session.state, 'OPEN_HOLD')
        result = self.command('close_gripper', max_raw=100)
        self.assertEqual(result['state'], 'CLOSING')

    def test_first_body_command_exits_read_only_adoption(self):
        self.bus.torques = {n: 1 for n in v2.JOINTS}
        expected = dict(self.bus.goals)
        self.command('adopt_hold', expected_goals=expected,
                     open_raw=expected['gripper'])
        self.assertTrue(self.session.adoption_observe_only)
        self.command('move_relative', dx_mm=1, dy_mm=0, dz_mm=0,
                     path_reviewed=True)
        self.assertFalse(self.session.adoption_observe_only)
        self.assertEqual(self.session.active['kind'], 'body')

    def test_body_slew_starts_from_existing_goal_not_elastic_encoder_offset(self):
        self.command('engage_hold')
        self.bus.raw['elbow_flex'] += 17
        old_goal = self.bus.goals['elbow_flex']
        self.command('move_relative', dx_mm=1, dy_mm=0, dz_mm=0,
                     path_reviewed=True)
        self.clock.advance(.05)
        self.session.tick()
        self.assertIsNone(self.session.fault)
        self.assertLessEqual(abs(self.bus.goals['elbow_flex'] - old_goal),
                             round(2 * v2.TICKS_PER_DEG * .05) + 2)

    def test_relative_move_can_subtract_bounded_static_tracking_bias(self):
        self.command('engage_hold')
        self.bus.raw['elbow_flex'] += 17
        self.command('move_relative', dx_mm=1, dy_mm=0, dz_mm=0,
                     path_reviewed=True, compensate_static_error=True)
        physical = self.session.raw_from_q(
            self.session.active['physical_points'][-1])['elbow_flex']
        command = self.session.raw_from_q(
            self.session.active['points'][-1])['elbow_flex']
        self.assertEqual(physical - command, 17)
        self.assertEqual(self.session.grip_goal, self.bus.goals['gripper'])

    def test_known_hold_recovery_is_bounded_and_preserves_gripper(self):
        self.command('engage_hold')
        start = dict(self.bus.goals)
        target = {name: start[name] + (40 if name == 'elbow_flex' else 0)
                  for name in v2.BODY}
        original_gripper = start['gripper']
        result = self.command(
            'recover_known_body_hold', target_goals=target,
            path_reviewed=True, known_safe_reference=True,
            reference='fake prior hold')
        self.assertEqual(result['state'], 'BODY_MOVING')
        for _ in range(200):
            self.clock.advance(.05)
            self.session.tick()
            if self.session.active is None:
                break
        self.assertIsNone(self.session.fault)
        self.assertEqual(self.bus.goals['gripper'], original_gripper)
        self.assertEqual({name: self.bus.goals[name] for name in v2.BODY}, target)

    def test_arm_only_mode_isolates_gripper_status_and_refuses_gripper_goals(self):
        self.session.finish()
        cal = self.session.cal
        self.bus = Bus(cal)
        robot = SimpleNamespace(bus=self.bus, calibration=cal, id='None',
                                config=SimpleNamespace(port='FAKE'))
        self.session = v2.HoldSession(
            robot, v2.ArmModel(), Path(self.tmp.name) / 'arm-only.json', self.clock,
            arm_only_ignore_gripper_status=True)
        self.bus.status['gripper'] = 1
        result = self.command('observe')
        self.assertIsNone(result['fault'])
        self.assertGreaterEqual(result['isolated_gripper_status_count'], 1)
        self.bus.status['gripper'] = 0
        self.command('engage_hold')
        with self.assertRaises(v2.SessionError):
            self.command('close_gripper')
        with self.assertRaises(v2.SessionError):
            self.command('open_gripper', supported_object=True)

    def test_single_gripper_voltage_bit_needs_two_healthy_samples(self):
        self.session.finish()
        cal = self.session.cal
        self.bus = Bus(cal)
        original = self.bus.sync_read
        reads = {'status': 0}
        def transient(register, normalize=False):
            if register == 'Status':
                reads['status'] += 1
                values = {name: 0 for name in v2.JOINTS}
                if reads['status'] == 1:
                    values['gripper'] = 1
                return values
            return original(register, normalize=normalize)
        self.bus.sync_read = transient
        robot = SimpleNamespace(bus=self.bus, calibration=cal, id='None',
                                config=SimpleNamespace(port='FAKE'))
        self.session = v2.HoldSession(
            robot, v2.ArmModel(), Path(self.tmp.name) / 'transient.json', self.clock,
            recover_transient_gripper_status=True)
        result = self.command('observe')
        self.assertIsNone(result['fault'])
        self.assertEqual(result['recovered_gripper_status_count'], 1)
        self.assertGreaterEqual(reads['status'], 3)


if __name__ == '__main__': unittest.main()
