"""Offline fake-bus checks for the close-and-lift bridge; never open COM."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from tests.test_so101_readonly import FakePort, frame

COURSE = Path(__file__).resolve().parents[2] / 'so101_lab_new'
if (COURSE / 'control.py').is_file() and (COURSE / 'so101_core.py').is_file():
    from scripts import real_task_bridge as hold
else:
    hold = None


class Clock:
    def __init__(self): self.t = 0.
    def __call__(self): return self.t
    def advance(self, dt=.16): self.t += dt


class Bus:
    def __init__(self, cal):
        self.cal = cal
        self.port_handler = FakePort()
        self.raw = {n: round(2047.5 + d * hold.TICKS_PER_DEG) for n, d in zip(hold.BODY, [-1.45, -27.60, 59.74, 72.70, 7.69])}
        self.raw['gripper'] = 2731
        self.goals = self.raw.copy()
        self.torques = {n: 0 for n in hold.JOINTS}
        self.status = {n: 0 for n in hold.JOINTS}
        self.fail_enable = None
        self.disconnect_values = []

    def connect(self): self.port_handler.is_open = True
    def read_calibration(self): return self.cal
    def disconnect(self, disable_torque=True):
        self.disconnect_values.append(disable_torque)
        self.port_handler.closePort()

    def sync_read(self, register, normalize=False):
        return dict({'Present_Position': self.raw, 'Goal_Position': self.goals,
                     'Torque_Enable': self.torques, 'Status': self.status,
                     'Operating_Mode': {n: 0 for n in hold.JOINTS},
                     'Present_Voltage': {n: 50 for n in hold.JOINTS},
                     'Present_Temperature': {n: 25 for n in hold.JOINTS}}[register])

    def sync_write(self, register, values, normalize=False):
        assert register == 'Goal_Position'
        params = [42, 2]
        for n, v in values.items(): params += [self.cal[n].id, v & 255, v >> 8]
        self.port_handler.writePort(frame(0x83, params, 254))
        self.goals.update(values)
        for n, v in values.items():
            if self.torques[n]: self.raw[n] = max(v, 2218) if n == 'gripper' else v

    def write(self, register, motor, value, normalize=False):
        assert register == 'Torque_Enable'
        if value == 1 and motor == self.fail_enable: raise OSError('injected partial enable')
        self.port_handler.writePort(frame(3, [40, value], self.cal[motor].id))
        self.torques[motor] = value


@unittest.skipIf(hold is None, 'Adjacent course controller unavailable')
class HoldingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        cal = {n: SimpleNamespace(id=i, homing_offset=0, range_min=0, range_max=4095)
               for i, n in enumerate(hold.JOINTS, 1)}
        self.bus, self.clock = Bus(cal), Clock()
        robot = SimpleNamespace(bus=self.bus, calibration=cal, id='None', config=SimpleNamespace(port='FAKE'))
        self.session = hold.HoldSession(robot, hold.ArmModel(), Path(self.tmp.name) / 'session.json', self.clock)
        self.command_index = 0

    def tearDown(self):
        if not self.session.stream.closed: self.session.finish()
        self.tmp.cleanup()

    def command(self, op, **values):
        self.command_index += 1
        return self.session.command({'id': f'test-{self.command_index}', 'op': op, **values})

    def engage(self): self.command('engage_hold')

    def grip(self):
        self.engage()
        self.command('close_gripper')
        for _ in range(100):
            self.clock.advance()
            self.session.tick()
            if self.session.active is None: break
        self.assertEqual(self.session.state, 'GRIP_HOLD')
        self.assertEqual(self.session.grip_goal, 2203)
        self.assertEqual(self.bus.raw['gripper'], 2218)

    def test_close_stops_on_contact_and_idle_never_repeats_goal(self):
        self.grip()
        count = len(self.bus.port_handler.sent)
        for _ in range(5):
            self.clock.advance(.5)
            self.session.tick()
        self.assertEqual(len(self.bus.port_handler.sent), count)

    def test_fault_latches_and_only_supported_release_can_write_torque_zero(self):
        self.engage()
        self.bus.status['wrist_flex'] = 8
        before = len(self.bus.port_handler.sent)
        self.clock.advance(.5)
        self.session.tick()
        self.assertEqual(self.session.state, 'FAULT_READONLY')
        with self.assertRaises(hold.SessionError): self.command('pause')
        with self.assertRaises(hold.SessionError): self.command('support_release')
        self.assertEqual(len(self.bus.port_handler.sent), before)
        self.command('support_release', supported=True)
        self.assertFalse(any(self.bus.torques.values()))
        self.assertEqual(self.bus.port_handler.sent[before:], [frame(3, [40, 0], i) for i in range(1, 7)])

    def test_partial_enable_failure_remains_potentially_armed_and_finish_never_releases(self):
        self.bus.fail_enable = 'shoulder_lift'
        with self.assertRaises(OSError): self.engage()
        self.assertTrue(self.session.armed)
        self.assertEqual(self.bus.torques['shoulder_pan'], 1)
        count = len(self.bus.port_handler.sent)
        self.session.finish()
        self.assertEqual(self.session.state, 'HOLDING_UNKNOWN')
        self.assertEqual(len(self.bus.port_handler.sent), count)
        self.assertEqual(self.bus.disconnect_values, [False])

    def test_soft_body_error_holds_only_once_without_touching_gripper(self):
        self.engage()
        grip_goal = self.session.grip_goal
        self.bus.raw['shoulder_pan'] += 100
        self.clock.advance(.5)
        self.session.tick()
        self.assertEqual(self.session.state, 'PAUSED_HOLD')
        count = len(self.bus.port_handler.sent)
        self.bus.raw['shoulder_pan'] += 100
        self.clock.advance(.5)
        self.session.tick()
        self.assertEqual(self.session.state, 'FAULT_READONLY')
        self.assertEqual(len(self.bus.port_handler.sent), count)
        self.assertEqual(self.session.grip_goal, grip_goal)
        with self.assertRaises(hold.SessionError): self.command('pause')
        self.assertEqual(self.session.state, 'FAULT_READONLY')

    def test_lift_return_preserve_gripper_and_lift_height_is_absolute(self):
        self.grip()
        goal = self.session.grip_goal
        with self.assertRaises(hold.SessionError): self.command('lift', mm=5)
        self.command('lift', mm=2)
        for _ in range(180):
            self.clock.advance(.05)
            self.session.tick()
            if self.session.active is None: break
        self.assertEqual(self.session.state, 'LIFTED_HOLD', self.session.fault)
        points = self.session.plan_lift(5)
        end_z = self.session.arm.fk(points[-1])[2]
        start_z = self.session.arm.fk(self.session.body_start_q)[2]
        self.assertAlmostEqual((end_z-start_z)*1000, 5, delta=.2)
        self.command('return_start')
        for _ in range(200):
            self.clock.advance(.05)
            self.session.tick()
            if self.session.active is None: break
        self.assertEqual(self.session.state, 'RETURNED_HOLD', self.session.fault)
        self.assertEqual(self.session.grip_goal, goal)
        with self.assertRaises(hold.SessionError): self.command('open_gripper')

    def test_request_id_is_idempotent_and_content_bound(self):
        request = {'id': 'same', 'op': 'observe'}
        first = self.session.command(request)
        self.assertEqual(first['actual']['goal_raw'], self.bus.goals)
        self.assertEqual(first['calibration_raw']['gripper'], {'min': 0, 'max': 4095})
        writes = len(self.bus.port_handler.sent)
        self.assertEqual(self.session.command(request), first)
        self.assertEqual(len(self.bus.port_handler.sent), writes)
        with self.assertRaises(hold.SessionError):
            self.session.command({'id': 'same', 'op': 'engage_hold'})

    def test_relative_descent_is_bounded_reviewed_and_preserves_gripper(self):
        self.engage()
        gripper = self.session.grip_goal
        start = self.session.arm.fk(self.session.q_from_raw(self.bus.raw)).copy()
        with self.assertRaises(hold.SessionError):
            self.command('move_relative', dx_mm=0, dy_mm=0, dz_mm=-2,
                         path_reviewed=True)
        with self.assertRaises(hold.SessionError):
            self.command('move_relative', dx_mm=0, dy_mm=0, dz_mm=-51,
                         path_reviewed=True, visual_clearance_verified=True)
        self.command('move_relative', dx_mm=0, dy_mm=0, dz_mm=-2,
                     path_reviewed=True, visual_clearance_verified=True)
        for _ in range(240):
            self.clock.advance(.05)
            self.session.tick()
            if self.session.active is None:
                break
        self.assertEqual(self.session.state, 'ENGAGED_HOLD', self.session.fault)
        end = self.session.arm.fk(self.session.q_from_raw(self.bus.raw))
        self.assertAlmostEqual((end[2] - start[2]) * 1000, -2, delta=.35)
        self.assertEqual(self.session.grip_goal, gripper)
        self.assertEqual(self.bus.goals['gripper'], gripper)

    def test_relative_path_uses_roughly_five_mm_waypoints(self):
        self.engage()
        points = self.session.plan_relative(10, 0, 0)
        self.assertEqual(len(points), 2)

    def test_body_timeout_scales_for_long_validated_paths(self):
        self.engage()
        point = self.session.q_from_raw(self.bus.raw)
        self.session.start_body([point.copy() for _ in range(10)], 'ENGAGED_HOLD')
        self.assertEqual(self.session.active['timeout_s'], 70.0)

    def test_known_body_timeout_resume_is_read_only_and_keeps_grasp_and_origin(self):
        self.grip()
        body_origin = dict(self.session.body_start)
        body_origin_q = self.session.body_start_q.copy()
        grasp_origin_q = self.session.grasp_start_q.copy()
        grip_goal = self.session.grip_goal
        open_raw = self.session.open_raw
        before_move = dict(self.bus.raw)
        self.command('move_relative', dx_mm=10, dy_mm=0, dz_mm=0,
                     path_reviewed=True)
        for _ in range(10):
            self.clock.advance(.05)
            self.session.tick()
        self.assertIsNotNone(self.session.active)
        self.assertNotEqual(before_move, self.bus.raw)
        self.session.pause_body('Body task timeout')
        self.assertEqual(self.session.state, 'PAUSED_HOLD')
        self.assertEqual(self.session.resumable_body_state, 'GRIP_HOLD')
        goals_after_pause = dict(self.bus.goals)
        position_after_pause = dict(self.bus.raw)
        writes_after_pause = len(self.bus.port_handler.sent)

        result = self.command('resume_known_hold')

        self.assertEqual(result['state'], 'GRIP_HOLD')
        self.assertIsNone(result['active'])
        self.assertIsNone(self.session.resumable_body_state)
        self.assertIsNone(self.session.fault)
        self.assertEqual(len(self.bus.port_handler.sent), writes_after_pause)
        self.assertEqual(self.bus.goals, goals_after_pause)
        self.assertEqual(self.bus.raw, position_after_pause)
        self.assertEqual(self.session.body_start, body_origin)
        self.assertEqual(self.session.body_start_q.tolist(), body_origin_q.tolist())
        self.assertEqual(self.session.grasp_start_q.tolist(), grasp_origin_q.tolist())
        self.assertEqual(self.session.grip_goal, grip_goal)
        self.assertEqual(self.session.open_raw, open_raw)

    def test_resume_replay_does_not_resume_a_new_action_or_write_goals(self):
        self.engage()
        self.command('move_relative', dx_mm=10, dy_mm=0, dz_mm=0,
                     path_reviewed=True)
        self.session.pause_body('Body task timeout')
        request = {'id': 'one-resume', 'op': 'resume_known_hold'}
        first = self.session.command(request)
        self.assertEqual(first['state'], 'ENGAGED_HOLD')
        self.command('move_relative', dx_mm=3, dy_mm=0, dz_mm=0,
                     path_reviewed=True)
        running_action = self.session.active
        writes_before = len(self.bus.port_handler.sent)
        self.assertEqual(self.session.command(request), first)
        self.assertIs(self.session.active, running_action)
        self.assertEqual(self.session.state, 'BODY_MOVING')
        self.assertEqual(len(self.bus.port_handler.sent), writes_before)
        with self.assertRaises(hold.SessionError):
            self.session.command({'id': 'one-resume', 'op': 'resume_known_hold', 'extra': True})

    def test_explicit_operator_pause_cannot_be_automatically_resumed(self):
        self.engage()
        self.command('move_relative', dx_mm=10, dy_mm=0, dz_mm=0,
                     path_reviewed=True)
        self.command('pause')
        self.assertEqual(self.session.state, 'PAUSED_HOLD')
        self.assertIsNone(self.session.resumable_body_state)
        writes_before = len(self.bus.port_handler.sent)
        with self.assertRaises(hold.SessionError):
            self.command('resume_known_hold')
        self.assertEqual(len(self.bus.port_handler.sent), writes_before)
        self.assertEqual(self.session.state, 'PAUSED_HOLD')

    def test_operator_pause_after_soft_stop_revokes_automatic_resume(self):
        self.engage()
        self.command('move_relative', dx_mm=10, dy_mm=0, dz_mm=0,
                     path_reviewed=True)
        self.session.pause_body('Body task timeout')
        self.assertEqual(self.session.resumable_body_state, 'ENGAGED_HOLD')
        self.command('pause')
        writes_before = len(self.bus.port_handler.sent)
        with self.assertRaises(hold.SessionError):
            self.command('resume_known_hold')
        self.assertIsNone(self.session.resumable_body_state)
        self.assertEqual(len(self.bus.port_handler.sent), writes_before)

    def test_gripper_contact_stop_is_not_a_resumable_body_pause(self):
        self.engage()
        self.command('close_gripper')
        self.bus.raw['gripper'] += 30
        self.clock.advance(.16)
        self.session.tick()
        self.assertEqual(self.session.state, 'PAUSED_HOLD')
        self.assertIsNone(self.session.resumable_body_state)
        gripper_goal = self.session.grip_goal
        writes_before = len(self.bus.port_handler.sent)
        with self.assertRaises(hold.SessionError):
            self.command('resume_known_hold')
        self.assertEqual(self.session.grip_goal, gripper_goal)
        self.assertEqual(len(self.bus.port_handler.sent), writes_before)

    def test_resume_cannot_clear_hardware_fault_even_after_status_recovers(self):
        self.engage()
        self.command('move_relative', dx_mm=10, dy_mm=0, dz_mm=0,
                     path_reviewed=True)
        self.session.pause_body('Body task timeout')
        self.bus.status['wrist_flex'] = 8
        writes_before = len(self.bus.port_handler.sent)
        with self.assertRaises(hold.SessionError):
            self.command('resume_known_hold')
        original_fault = self.session.fault
        self.assertIsNotNone(original_fault)
        self.assertEqual(self.session.state, 'FAULT_READONLY')
        self.bus.status['wrist_flex'] = 0
        with self.assertRaises(hold.SessionError):
            self.command('resume_known_hold')
        self.assertEqual(self.session.fault, original_fault)
        self.assertEqual(self.session.state, 'FAULT_READONLY')
        self.assertEqual(len(self.bus.port_handler.sent), writes_before)

    def test_resume_requires_settled_body_and_an_idle_hold(self):
        self.engage()
        with self.assertRaises(hold.SessionError):
            self.command('resume_known_hold')
        self.command('move_relative', dx_mm=10, dy_mm=0, dz_mm=0,
                     path_reviewed=True)
        with self.assertRaises(hold.SessionError):
            self.command('resume_known_hold')
        self.session.pause_body('Body task timeout')
        self.bus.raw['shoulder_pan'] += 100
        writes_before = len(self.bus.port_handler.sent)
        with self.assertRaises(hold.SessionError):
            self.command('resume_known_hold')
        self.assertEqual(self.session.state, 'PAUSED_HOLD')
        self.assertEqual(len(self.bus.port_handler.sent), writes_before)

    def test_packet_guard_blocks_config_and_unstaged_goal(self):
        for packet in [frame(3, [33, 0]), frame(3, [55, 0]), frame(3, [42, 0, 8]),
                       frame(3, [40, 0]), frame(1)+frame(1)]:
            with self.assertRaises(hold.SessionError): self.bus.port_handler.writePort(packet)


if __name__ == '__main__': unittest.main()
