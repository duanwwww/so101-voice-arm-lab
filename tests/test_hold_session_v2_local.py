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


if __name__ == '__main__': unittest.main()
