"""Offline adapter contract checks; no serial, camera, network or model calls."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from arm_lab.turn_hardware import CourseMotion
from tests.test_hold_session_local import Bus, Clock, hold


JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex',
          'wrist_roll', 'gripper')


def receipt(state='ENGAGED_HOLD', *, active=None, fault=None):
    positions = dict(zip(JOINTS, (2048, 2139, 1934, 2048, 2048, 2300)))
    return {
        'state': state, 'armed': True, 'active': active, 'fault': fault,
        'gripper_goal_raw': positions['gripper'],
        'actual': {'raw': positions, 'goal_raw': positions.copy(),
                   'torque': {name: 1 for name in JOINTS}},
        'calibration_raw': {name: {'min': 0, 'max': 4095} for name in JOINTS},
    }


class ProbeModel:
    """Deterministic FK used to check conversion without robot hardware."""

    def __init__(self):
        self.observation = None
        self.site = 0
        self.kin_data = SimpleNamespace(site_xmat=np.zeros((1, 9)))

    def from_observation(self, observation):
        self.observation = observation.copy()
        return np.asarray([observation[f'{name}.pos'] for name in JOINTS])

    def fk(self, joints):
        self.kin_data.site_xmat[0] = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]).ravel()
        return np.array([.1 + joints[0] / 1000,
                         .2 + joints[1] / 1000,
                         .3 + joints[2] / 1000])


class ScriptedBridge:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.response_unknown = False

    def request(self, operation, **payload):
        self.requests.append((operation, deepcopy(payload)))
        if not self.replies:
            raise AssertionError('Unexpected extra bridge request')
        result = self.replies.pop(0)
        if isinstance(result, Exception):
            self.response_unknown = True
            raise result
        return deepcopy(result)


class CourseMotionTests(unittest.TestCase):
    def test_encoder_fk_uses_readback_calibration_and_returns_millimeters(self):
        raw = receipt()
        raw['calibration_raw']['shoulder_pan'] = {'min': 1000, 'max': 3000}
        arm = ProbeModel()
        bridge = ScriptedBridge([raw])
        motion = CourseMotion(bridge, arm)

        state = motion.state()

        degree = (raw['actual']['raw']['shoulder_pan'] - 2000) / (4095 / 360)
        self.assertAlmostEqual(arm.observation['shoulder_pan.pos'], degree)
        self.assertAlmostEqual(arm.observation['gripper.pos'], 2300 / 4095 * 100)
        self.assertAlmostEqual(state['xyz_mm'][0], 100 + degree)
        self.assertAlmostEqual(state['xyz_mm'][1], 200 + (2139 - 2047.5) / (4095 / 360))
        self.assertAlmostEqual(state['xyz_mm'][2], 300 + (1934 - 2047.5) / (4095 / 360))
        self.assertEqual(motion.rotation(), [[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        self.assertEqual(len(bridge.requests), 1)

    def test_six_axis_hold_is_not_grip_evidence(self):
        motion = CourseMotion(ScriptedBridge([receipt('GRIP_HOLD')]), ProbeModel())
        state = motion.state()
        self.assertTrue(state['held'])
        self.assertFalse(state['grip_contact'])
        for torque in ({}, {name: 1 for name in JOINTS[:-1]},
                       {**dict.fromkeys(JOINTS, 1), 'extra_axis': 1},
                       dict.fromkeys(JOINTS, True),
                       {**dict.fromkeys(JOINTS, 1), 'wrist_roll': 0}):
            with self.subTest(torque=torque):
                raw = receipt()
                raw['actual']['torque'] = torque
                observed = CourseMotion(ScriptedBridge([raw]), ProbeModel()).state()
                self.assertFalse(observed['held'])

    def test_adoption_requires_complete_hold_and_keeps_existing_goals(self):
        raw = receipt()
        bridge = ScriptedBridge([raw, raw])
        state = CourseMotion(bridge, ProbeModel()).adopt(open_raw=2700)
        self.assertTrue(state['held'])
        self.assertEqual(bridge.requests, [
            ('observe', {}),
            ('adopt_hold', {'expected_goals': raw['actual']['goal_raw'], 'open_raw': 2700}),
        ])
        for torque in ({}, dict.fromkeys(JOINTS[:-1], 1)):
            with self.subTest(torque=torque):
                bad = receipt()
                bad['actual']['torque'] = torque
                bridge = ScriptedBridge([bad])
                with self.assertRaises(RuntimeError):
                    CourseMotion(bridge, ProbeModel()).adopt(open_raw=2700)
                self.assertEqual(bridge.requests, [('observe', {})])

    def test_close_and_open_each_submit_once_then_only_poll_observations(self):
        bridge = ScriptedBridge([
            receipt('GRIP_MOVING', active={'kind': 'gripper'}),
            receipt('GRIP_MOVING', active={'kind': 'gripper'}),
            receipt('GRIP_HOLD'),
            receipt('GRIP_HOLD'),
            receipt('OPENING', active={'kind': 'gripper'}),
            receipt('OPEN_HOLD'),
            receipt('OPEN_HOLD'),
        ])
        motion = CourseMotion(bridge, ProbeModel(), max_close_raw=72)
        with patch('arm_lab.turn_hardware.time.sleep'):
            closed = motion.close_once('turn-1:close')
            held = motion.state()
            opened = motion.open_once('turn-1:open', supported_object=True)
            idle = motion.state()
        self.assertTrue(closed['grip_contact'])
        self.assertTrue(held['grip_contact'])
        self.assertFalse(opened['grip_contact'])
        self.assertFalse(idle['grip_contact'])
        commands = [item for item in bridge.requests if item[0] != 'observe']
        self.assertEqual(commands, [
            ('close_gripper', {'request_id': 'turn-1:close', 'max_raw': 72}),
            ('open_gripper', {'request_id': 'turn-1:open', 'supported_object': True}),
        ])
        self.assertTrue(idle['held'])

    def test_soft_gripper_pause_does_not_claim_contact_or_retry(self):
        bridge = ScriptedBridge([receipt('PAUSED_HOLD')])
        result = CourseMotion(bridge, ProbeModel()).close_once('close-paused')
        self.assertEqual(result['outcome'], 'paused_known')
        self.assertFalse(result['grip_contact'])
        self.assertEqual(len(bridge.requests), 1)

    def test_unknown_observe_adopt_or_resume_also_prevents_new_requests(self):
        for operation in ('state', 'adopt', 'resume_known_hold'):
            with self.subTest(operation=operation):
                replies = [receipt()] if operation == 'adopt' else []
                bridge = ScriptedBridge([*replies, TimeoutError('missing control receipt')])
                motion = CourseMotion(bridge, ProbeModel(), clearance=lambda *_: True)
                action = (lambda: motion.adopt(2700)) if operation == 'adopt' else getattr(motion, operation)
                with self.assertRaises(TimeoutError):
                    action()
                count = len(bridge.requests)
                for followup in (motion.state, motion.resume_known_hold,
                                 lambda: motion.close_once('must-not-close')):
                    with self.assertRaises(RuntimeError):
                        followup()
                self.assertEqual(len(bridge.requests), count)

    def test_unknown_receipt_latches_and_prevents_all_followup_operations(self):
        bridge = ScriptedBridge([TimeoutError('reply missing')])
        motion = CourseMotion(bridge, ProbeModel(), clearance=lambda *_: True)
        with self.assertRaises(TimeoutError):
            motion.move_relative(3, 0, 0, command_id='uncertain-move')
        self.assertTrue(motion.unknown)
        actions = [motion.state, lambda: motion.adopt(2700),
                   lambda: motion.move_relative(3, 0, 0, command_id='uncertain-move'),
                   lambda: motion.close_once('do-not-close'),
                   lambda: motion.open_once('do-not-open'), motion.resume_known_hold]
        for action in actions:
            with self.subTest(action=action):
                with self.assertRaises(RuntimeError):
                    action()
        self.assertEqual(len(bridge.requests), 1)

    def test_running_command_poll_deadline_is_unknown_not_completion(self):
        bridge = ScriptedBridge([receipt('BODY_MOVING', active={'kind': 'body'})])
        motion = CourseMotion(bridge, ProbeModel(), clearance=lambda *_: True)
        with patch('arm_lab.turn_hardware.time.monotonic', side_effect=[0., 91.]):
            result = motion.move_relative(3, 0, 0, command_id='deadline')
        self.assertEqual(result['outcome'], 'unknown')
        self.assertTrue(motion.unknown)
        with self.assertRaises(RuntimeError):
            motion.move_relative(3, 0, 0, command_id='deadline')
        self.assertEqual(len(bridge.requests), 1)

    def test_direction_and_reviewed_clearance_are_sent_to_existing_bridge(self):
        bridge = ScriptedBridge([receipt(), receipt()])
        reviewed = []
        motion = CourseMotion(bridge, ProbeModel(),
                              clearance=lambda *delta: reviewed.append(delta) or True)
        motion.move_relative(-25, 25, 0, command_id='two-axis')
        motion.move_relative(0, 0, -6, command_id='descent')
        self.assertEqual(reviewed, [(-25, 25, 0), (0, 0, -6)])
        self.assertEqual(bridge.requests[0], ('move_relative', {
            'request_id': 'two-axis', 'dx_mm': -25., 'dy_mm': 25., 'dz_mm': 0.,
            'path_reviewed': True, 'visual_clearance_verified': False,
            'compensate_static_error': True,
        }))
        self.assertTrue(bridge.requests[1][1]['visual_clearance_verified'])
        absent = ScriptedBridge([])
        with self.assertRaises(RuntimeError):
            CourseMotion(absent, ProbeModel()).move_relative(3, 0, 0, command_id='blocked')
        self.assertEqual(absent.requests, [])

    def test_strict_waypoint_checks_are_only_explicit_diagnostic_mode(self):
        bridge = ScriptedBridge([receipt()])
        CourseMotion(bridge, ProbeModel(), clearance=lambda *args: True,
                     strict_waypoint_checks=True).move_relative(8, 0, 0, 'diagnostic')
        self.assertEqual(bridge.requests[0][1]['strict_endpoint_mm'], 5.)
        self.assertEqual(bridge.requests[0][1]['strict_horizontal_z_mm'], 3.)


@unittest.skipIf(hold is None, 'Adjacent course controller unavailable')
class CourseAdapterFakeBusTests(unittest.TestCase):
    def test_real_course_bridge_close_open_and_fk_with_fake_motor_bus(self):
        with tempfile.TemporaryDirectory() as folder:
            cal = {name: SimpleNamespace(id=index, homing_offset=0, range_min=0, range_max=4095)
                   for index, name in enumerate(hold.JOINTS, 1)}
            bus, clock = Bus(cal), Clock()
            bus.raw['gripper'] = bus.goals['gripper'] = 2260
            robot = SimpleNamespace(bus=bus, calibration=cal, id='None', config=SimpleNamespace(port='FAKE'))
            arm = hold.ArmModel()
            session = hold.HoldSession(robot, arm, Path(folder) / 'session.json', clock)
            session.command({'id': 'engage', 'op': 'engage_hold'})

            class LocalBridge:
                response_unknown = False

                def __init__(self):
                    self.requests = []

                def request(self, operation, request_id=None, **payload):
                    self.requests.append(operation)
                    return session.command({'id': request_id or f'local-{len(self.requests)}',
                                            'op': operation, **payload})

            bridge = LocalBridge()
            motion = CourseMotion(bridge, arm)

            def advance(_duration):
                clock.advance(.16)
                session.tick()

            try:
                with patch('arm_lab.turn_hardware.time.sleep', side_effect=advance):
                    closed = motion.close_once('close-once')
                    closed_goal = session.grip_goal
                    idle = motion.state()
                    opened = motion.open_once('open-once', supported_object=True)
                self.assertEqual(closed['state'], 'GRIP_HOLD')
                self.assertTrue(closed['grip_contact'])
                self.assertTrue(idle['held'])
                self.assertEqual(idle['gripper_goal_raw'], closed_goal)
                self.assertEqual(opened['state'], 'OPEN_HOLD')
                self.assertFalse(opened['grip_contact'])
                self.assertTrue(opened['held'])
                self.assertEqual(bridge.requests.count('close_gripper'), 1)
                self.assertEqual(bridge.requests.count('open_gripper'), 1)
                expected = arm.fk(session.q_from_raw(bus.raw)) * 1000
                np.testing.assert_allclose(opened['xyz_mm'], expected, atol=1e-9)
                self.assertTrue(all(value == 1 for value in bus.torques.values()))
            finally:
                session.finish()


if __name__ == '__main__':
    unittest.main()
