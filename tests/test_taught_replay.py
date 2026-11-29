"""Offline fake-device commissioning checks; NOT real-motor or grasp validation."""
from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from scripts import replay_taught_grasp as replay_module
from scripts.teach_so101 import load_course


JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')


class FakeArm:
    def __init__(self):
        self.limits = np.array([[-2., 2.]]*5+[[-.2, 1.8]])

    def from_observation(self, observation):
        q = np.deg2rad([observation[f'{n}.pos'] for n in JOINTS])
        q[5] = -.2 + observation['gripper.pos']/50
        return q

    def to_action(self, q):
        values = np.rad2deg(q)
        values[5] = (q[5]+.2)*50
        return {f'{n}.pos': float(v) for n, v in zip(JOINTS, values)}


class FakeBus:
    def __init__(self):
        self.positions = dict.fromkeys(JOINTS, 0.)
        self.positions['gripper'] = 40.
        self.torques = dict.fromkeys(JOINTS, 0)
        self.status = dict.fromkeys(JOINTS, 0)
        self.goals_raw = dict.fromkeys(JOINTS, 2048)
        self.positions_raw = dict.fromkeys(JOINTS, 2050)
        self.load_raw = dict.fromkeys(JOINTS, 23)
        self.current_raw = dict.fromkeys(JOINTS, 3)
        self.voltage = dict.fromkeys(JOINTS, 80)
        self.lower_voltage = dict.fromkeys(JOINTS, 60)
        self.upper_voltage = dict.fromkeys(JOINTS, 140)
        self.operating_modes = dict.fromkeys(JOINTS, 0)
        self.writes = []
        self.is_connected = False
        self.position_error = None
        self.disconnect_calls = []

    def connect(self):
        self.is_connected = True

    def disconnect(self, *, disable_torque):
        self.disconnect_calls.append(disable_torque)
        if disable_torque:
            self.disable_torque()
        self.is_connected = False

    def sync_read(self, name, *, normalize=True, **_):
        if name == 'Present_Position' and self.position_error:
            raise self.position_error
        return dict({'Present_Position': self.positions if normalize else self.positions_raw,
                     'Present_Load': self.load_raw, 'Present_Current': self.current_raw,
                     'Torque_Enable': self.torques, 'Status': self.status,
                     'Goal_Position': self.goals_raw, 'Present_Voltage': self.voltage,
                     'Min_Voltage_Limit': self.lower_voltage, 'Max_Voltage_Limit': self.upper_voltage,
                     'Operating_Mode': self.operating_modes}[name])

    def sync_write(self, name, values, **_):
        self.writes.append((name, dict(values)))
        if name == 'Torque_Enable':
            self.torques.update(values)

    def disable_torque(self):
        self.writes.append(('DISABLE_TORQUE', {}))
        self.torques = dict.fromkeys(JOINTS, 0)

    def read_calibration(self):
        return {}


class FakeRobot:
    def __init__(self):
        self.bus = FakeBus()
        self.calibration = {}
        self.is_calibrated = True
        self.configure_count = 0
        self.configure_error = None
        self.actions = []

    def configure(self):
        self.configure_count += 1
        self.bus.sync_write('Torque_Enable', dict.fromkeys(JOINTS, 1))
        if self.configure_error:
            raise self.configure_error

    def send_action(self, action):
        self.actions.append(dict(action))
        self.bus.writes.append(('SEND_ACTION', dict(action)))


class FakeCameras:
    def __init__(self):
        self.on_save = None
        self.closed = False

    def start(self):
        pass

    def snapshot(self):
        return {}

    def save_marker(self, folder, label, snapshot):
        if self.on_save:
            self.on_save()
        return {'fake': {'label': label}}

    def close(self):
        self.closed = True


class TaughtReplayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Import only the course Python definitions; never call its hardware main.
        course_path = Path(__file__).resolve().parents[2]/'so101_lab_new'
        cls.original = load_course(course_path)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.robot, self.arm, self.cameras = FakeRobot(), FakeArm(), FakeCameras()
        original = self.original

        def validate(positions, _calibration):
            if set(positions) != set(JOINTS) or not np.isfinite(list(positions.values())).all():
                raise ValueError('Invalid six-axis positions')
            if not 0 <= positions['gripper'] <= 100:
                raise ValueError('Invalid jaw percentage')

        def latch(robot, stage, status, reason):
            if getattr(robot, '_course_motor_fault', None) is None:
                robot._course_motor_fault = {'stage': stage, 'status': status,
                                            'device_status_raw': status, 'reason': reason}
            return robot._course_motor_fault

        def check_status(robot, stage):
            status = robot.bus.sync_read('Status', normalize=False)
            if any(status.values()):
                latch(robot, stage, status, 'Fake motor alarm')
            if getattr(robot, '_course_motor_fault', None) is not None:
                raise original.MotorStatusFault('Fake latched alarm')

        def send_checked(robot, action, stage):
            check_status(robot, stage)
            robot.send_action(action)

        self.course = SimpleNamespace(
            JOINTS=JOINTS, RealController=original.RealController,
            TrackingError=original.TrackingError, PostureError=original.PostureError,
            MotorStatusFault=original.MotorStatusFault,
            validate_calibrated_positions=validate, latch_motor_fault=latch,
            check_motor_status=check_status, send_action_checked=send_checked,
            check_real_posture=original.check_real_posture,
            check_middle_position=original.check_middle_position)
        z = [0.]*5
        a, b = [1., 0, 0, 0, 0], [1., -1., 0, 0, 0]
        self.plan = {'body_joints': list(JOINTS[:5]), 'gripper_reference': [20., 40., 30.],
                     'marker_positions': {'home': {'gripper': 20.}, 'hover': {'gripper': 40.}, 'grasp': {'gripper': 30.}},
                     'local_motion_review': {'passed': True}, 'segments': {
                         'home_to_hover': [z, a], 'hover_to_grasp': [a, b],
                         'endpoint_hover_to_grasp': [a, b],
                         'endpoint_trial_lift': [b, a], 'endpoint_trial_lower': [a, b],
                         'endpoint_grasp_to_hover': [b, a]}}
        self.replay = replay_module.TaughtReplay(self.course, self.robot, self.arm,
                                                  self.plan, self.cameras, self.folder)
        self.addCleanup(lambda: self.replay.trace.close() if not self.replay.trace.closed else None)

    def command(self, op, **extra):
        return {'id': f'{op}-{len(self.replay.seen_commands)}', 'generation': self.replay.generation,
                'expires_at': time.time()+10, 'op': op, **extra}

    def arm_fake(self):
        q = self.replay.read_positions()
        self.replay.controller = self.course.RealController(self.arm, q, speed=3., max_speed=3.)
        self.replay.controller.speed[5] = np.ptp(self.arm.limits[5])*.02
        self.replay.enabled = True
        self.robot.bus.torques = dict.fromkeys(JOINTS, 1)
        self.replay.last_sent = self.arm.to_action(q)
        self.replay.jaw_hold = 40.
        self.replay.phase = 'moving_test'
        target = q.copy(); target[0] += np.deg2rad(4.)
        self.replay.pending = [target]
        self.replay.completed_phase = 'unverified_test'

    def run_iterations(self, count, after_iteration=None):
        calls = 0

        def sleeper(_):
            nonlocal calls
            calls += 1
            if after_iteration:
                after_iteration(calls)
            if calls >= count:
                self.replay.running = False

        with patch.object(replay_module, 'calibration_dict', return_value={}), \
             patch.object(replay_module, 'compare_calibration', return_value={'match': True}), \
             patch.object(replay_module.time, 'sleep', side_effect=sleeper), redirect_stdout(StringIO()):
            self.replay.run()
        return calls

    def trace_events(self):
        return [json.loads(line) for line in (self.folder/'trace.jsonl').read_text().splitlines()]

    def test_raw_active_samples_are_sequential_bounded_and_keep_real_feedback_separate(self):
        self.arm_fake()
        clock = time.monotonic()
        with patch.object(replay_module.time, 'monotonic') as monotonic, \
                patch.object(self.robot.bus, 'sync_read', wraps=self.robot.bus.sync_read) as reads:
            for index in range(len(replay_module.RAW_REGISTERS)):
                monotonic.return_value = clock + index * (replay_module.RAW_INTERVAL_S + .01)
                self.replay.tick()
                self.replay.tick()  # Same time: no second supplemental register request.
        rows = [x for x in self.trace_events() if x['kind'] == 'raw_register']
        self.assertEqual([x['register'] for x in rows], list(replay_module.RAW_REGISTERS))
        self.assertEqual(len([c for c in reads.call_args_list if 'num_retry' in c.kwargs]), len(rows))
        for c in reads.call_args_list:
            if 'num_retry' in c.kwargs:
                self.assertEqual(c.kwargs, {'normalize': False, 'num_retry': 0})
        self.assertTrue(all(r['reason'] == 'active_motion' and r['started_at'] <= r['finished_at']
                            and set(r['values']) == set(JOINTS) for r in rows))
        self.assertEqual(rows[1]['values'], self.robot.bus.goals_raw)
        self.assertEqual(rows[2]['values'], self.robot.bus.positions_raw)
        self.assertEqual(rows[2]['waypoint']['shoulder_pan.pos'], 4.)
        self.assertNotEqual(rows[2]['last_sent']['shoulder_pan.pos'], rows[2]['waypoint']['shoulder_pan.pos'])

    def test_waypoint_timeout_collects_original_registers_before_software_hold(self):
        self.arm_fake()
        self.replay.waypoint_started -= 16
        self.robot.bus.goals_raw['elbow_flex'] = 2019
        self.robot.bus.positions_raw['elbow_flex'] = 2085
        with redirect_stdout(StringIO()):
            self.replay.tick()
            self.replay.tick()
        self.assertEqual(self.replay.phase, 'paused_hold')
        rows = [x for x in self.trace_events() if x['kind'] == 'raw_register']
        self.assertEqual([r['register'] for r in rows], list(replay_module.RAW_REGISTERS))
        self.assertTrue(all(r['reason'] == 'before_tracking_hold' and r['phase'] == 'moving_test' for r in rows))
        self.assertEqual(rows[1]['values']['elbow_flex'], 2019)
        self.assertEqual(rows[2]['values']['elbow_flex'], 2085)
        self.assertEqual(rows[1]['last_sent'], self.robot.actions[0])
        self.assertEqual(len(self.robot.actions), 2)
        self.assertNotIn('DISABLE_TORQUE', [w[0] for w in self.robot.bus.writes])

    def test_diagnostic_failure_before_hold_keeps_current_goal_and_latches_first_fault(self):
        self.arm_fake()
        self.replay.waypoint_started -= 16
        original_read = self.robot.bus.sync_read
        def reject_goal(name, **kwargs):
            if name == 'Goal_Position':
                raise OSError('no response')
            return original_read(name, **kwargs)
        with patch.object(self.robot.bus, 'sync_read', side_effect=reject_goal):
            self.run_iterations(2)
        rows = self.trace_events()
        failure = [r for r in rows if r['kind'] == 'raw_register_error']
        self.assertEqual(len(failure), 1)
        self.assertEqual(failure[0]['register'], 'Goal_Position')
        self.assertEqual(self.replay.phase, 'fault_readonly')
        self.assertIn('no response', self.robot._course_motor_fault['reason'])
        self.assertEqual(len(self.robot.actions), 1)  # The normal send preceded the timeout.
        self.assertEqual(self.replay.pending, [])
        self.assertNotIn('DISABLE_TORQUE', [w[0] for w in self.robot.bus.writes])

    def test_transient_diagnostic_status_latches_before_followup_snapshot(self):
        self.arm_fake()
        original_read = self.robot.bus.sync_read
        notified = False
        def alarm_once(name, **kwargs):
            nonlocal notified
            v = original_read(name, **kwargs)
            if name == 'Status' and 'num_retry' in kwargs and not notified:
                v['gripper'] = 1
                notified = True
            return v
        with patch.object(self.robot.bus, 'sync_read', side_effect=alarm_once):
            self.run_iterations(3)
        self.assertEqual(self.replay.phase, 'fault_readonly')
        self.assertEqual(self.robot._course_motor_fault['device_status_raw']['gripper'], 1)
        rows = self.trace_events()
        latch = next(i for i, r in enumerate(rows) if r['kind'] == 'latched_fault')
        followup = [i for i, r in enumerate(rows) if r.get('reason') == 'after_fault_latched']
        self.assertEqual(len(followup), len(replay_module.RAW_REGISTERS))
        self.assertLess(latch, min(followup))
        self.assertEqual(rows[followup[0]]['values']['gripper'], 0)
        self.assertEqual(len(self.robot.actions), 1)
        self.assertNotIn('DISABLE_TORQUE', [w[0] for w in self.robot.bus.writes])

    def test_folded_startup_rejected_before_any_device_write(self):
        self.robot.bus.positions['shoulder_lift'] = -104.
        with self.assertRaises(self.course.PostureError):
            self.replay.handle(self.command('start'))
        self.assertEqual(self.robot.bus.writes, [])
        self.assertFalse(self.replay.enabled)
        self.assertEqual(self.robot.configure_count, 0)

    def test_pose_changed_while_saving_start_image_is_rechecked_before_seed(self):
        self.cameras.on_save = lambda: self.robot.bus.positions.update(shoulder_lift=-104.)
        with self.assertRaises(self.course.PostureError):
            self.replay.handle(self.command('start'))
        self.assertEqual(self.robot.bus.writes, [])

    def test_torque_changed_while_saving_start_image_is_rechecked_before_seed(self):
        self.cameras.on_save = lambda: self.robot.bus.torques.update(gripper=1)
        with self.assertRaises(replay_module.StageError):
            self.replay.handle(self.command('start'))
        self.assertEqual(self.robot.bus.writes, [])

    def test_soft_pause_retains_sent_jaw_and_cancels_body_without_release(self):
        self.arm_fake()
        self.robot.bus.positions.update(shoulder_pan=1.5, gripper=37.)
        self.replay.last_sent['gripper.pos'] = 35.
        with redirect_stdout(StringIO()):
            self.replay.pause('Test soft tracking pause')
        self.assertEqual(self.replay.phase, 'paused_hold')
        self.assertEqual(self.replay.pending, [])
        self.assertTrue(self.replay.running)
        self.assertEqual(self.robot.actions[-1]['gripper.pos'], 35.)
        self.assertAlmostEqual(self.robot.actions[-1]['shoulder_pan.pos'], 1.5)
        before = list(self.robot.bus.writes)
        self.replay.tick()
        self.assertEqual(self.robot.bus.writes, before)
        self.assertNotIn('DISABLE_TORQUE', [w[0] for w in before])
        state = json.loads((self.folder/'state.json').read_text())
        self.assertEqual(state['phase'], 'paused_hold')
        self.assertEqual(state['queued_waypoints'], 0)
        self.assertFalse(state['physical_grasp_verified'])
        self.assertFalse(state['task_success'])

    def test_hardware_fault_latches_readonly_even_if_raw_status_recovers(self):
        self.arm_fake()
        self.robot.bus.status['gripper'] = 1
        self.assertEqual(self.run_iterations(2, lambda n: self.robot.bus.status.update(gripper=0)), 2)
        self.assertEqual(self.replay.phase, 'fault_readonly')
        self.assertEqual(self.robot.bus.writes, [])
        self.assertEqual(self.replay.pending, [])
        self.assertIsNotNone(self.robot._course_motor_fault)
        self.replay.close_connection()
        self.assertEqual(self.robot.bus.writes, [])
        self.assertEqual(self.robot.bus.disconnect_calls, [False])

    def test_tracking_exception_pauses_but_keeps_fake_loop_alive(self):
        self.arm_fake()
        self.replay.last_sent['gripper.pos'] = 32.
        self.replay.controller.step = lambda *_: (_ for _ in ()).throw(self.course.TrackingError('Fake lag'))
        self.assertEqual(self.run_iterations(2), 2)
        self.assertEqual(self.replay.phase, 'paused_hold')
        self.assertEqual(len(self.robot.actions), 1)
        self.assertEqual(self.robot.actions[0]['gripper.pos'], 32.)
        self.assertFalse(any(w[0] == 'DISABLE_TORQUE' for w in self.robot.bus.writes))

    def test_expired_wrong_generation_and_duplicate_command_have_no_motion_effect(self):
        self.arm_fake()
        q_before = self.replay.pending[0].copy()
        for overrides in ({'generation': -1}, {'expires_at': time.time()-1}):
            with self.assertRaises(replay_module.StageError):
                self.replay.handle(self.command('start', **overrides))
            self.assertEqual(self.robot.bus.writes, [])
            np.testing.assert_array_equal(self.replay.pending[0], q_before)
        command = self.command('not-an-op')
        for _ in range(2):
            with self.assertRaises(replay_module.StageError):
                self.replay.handle(command)
        self.assertEqual(self.robot.bus.writes, [])

    def test_fault_phase_rejects_pause_and_stages_without_rewriting_goals(self):
        self.arm_fake()
        with redirect_stdout(StringIO()):
            self.replay.fault(RuntimeError('Fake hard fault'))
        for op in ('pause', 'start', 'approach', 'close'):
            with self.assertRaises(replay_module.StageError):
                self.replay.handle(self.command(op))
        self.replay.tick()
        self.assertEqual(self.replay.phase, 'fault_readonly')
        self.assertEqual(self.robot.bus.writes, [])

    def test_exit_while_running_cancels_once_and_disconnects_without_torque_release(self):
        self.arm_fake()
        self.robot.bus.is_connected = True
        self.replay.last_sent['gripper.pos'] = 31.
        with redirect_stdout(StringIO()):
            self.replay.close_connection()
        self.assertEqual(len(self.robot.actions), 1)
        self.assertEqual(self.robot.actions[-1]['gripper.pos'], 31.)
        self.assertEqual(self.robot.bus.disconnect_calls, [False])
        self.assertEqual(self.replay.pending, [])
        self.assertTrue(all(self.robot.bus.torques.values()))

    def test_partial_configure_failure_stays_faulted_without_automatic_release(self):
        self.robot.configure_error = OSError('Fake failure after enabling')
        (self.folder/'command.json').write_text(json.dumps(self.command('start')))
        self.run_iterations(2)
        self.assertTrue(self.replay.enabled)
        self.assertEqual(self.replay.phase, 'fault_readonly')
        self.assertEqual([w[0] for w in self.robot.bus.writes], ['Goal_Position', 'Torque_Enable'])
        self.replay.close_connection()
        self.assertEqual([w[0] for w in self.robot.bus.writes], ['Goal_Position', 'Torque_Enable'])

    def test_explicit_true_required_for_visual_confirmations(self):
        cases = [('hover_open', 'descend', 'visual_alignment_verified'),
                 ('at_grasp', 'close', 'jaws_clear_of_table_and_hands'),
                 ('closed_unverified', 'trial_lift', 'block_between_jaws'),
                 ('replaced_unverified', 'open', 'block_supported_by_table')]
        for phase, op, flag in cases:
            for bad in ('false', 'true', 1, [], None):
                self.replay.phase = phase
                with self.assertRaises(replay_module.StageError):
                    self.replay.handle(self.command(op, **{flag: bad}))
        self.assertEqual(self.robot.bus.writes, [])

    def test_local_path_requires_independent_review_before_queueing(self):
        self.arm_fake()
        self.replay.phase = 'hover_open'
        self.plan['local_motion_review']['passed'] = False
        before = self.replay.pending[0].copy()
        with self.assertRaises(replay_module.StageError):
            self.replay.handle(self.command('descend', visual_alignment_verified=True))
        np.testing.assert_array_equal(self.replay.pending[0], before)
        self.assertEqual(self.robot.bus.writes, [])

    def set_wrist_hover(self, image, age=.01):
        from arm_lab.real_vision import CapturedFrame, RealVision
        self.arm_fake()
        self.replay.phase = 'hover_open'
        self.replay.pending.clear()
        self.robot.bus.positions['shoulder_pan'] = 1.
        self.replay.read_positions()
        scene, annotated = RealVision(None, colors=['blue']).analyze(
            CapturedFrame(image, 'offline-wrist', time.time()))
        self.cameras.snapshot = lambda: {'wrist': (time.monotonic()-age, scene, image, annotated)}
        return scene

    def recorded_wrist_image(self, relative):
        import cv2
        path = Path(__file__).resolve().parents[1]/'outputs/hardware/20261129'/relative
        if not path.is_file():
            self.skipTest('Local recorded wrist image unavailable')
        image = cv2.imread(str(path))
        self.assertIsNotNone(image)
        return image

    def assert_wrist_blocks_descent(self):
        with self.assertRaises(replay_module.StageError):
            self.replay.handle(self.command('descend', visual_alignment_verified=True))
        self.assertEqual(self.replay.phase, 'hover_open')
        self.assertFalse(self.replay.pending)
        self.assertEqual(self.robot.bus.writes, [])

    def test_truncated_wall_patch_in_saved_current_image_blocks_descent(self):
        image = self.recorded_wrist_image('middle-check-2025352147/wrist.jpg')
        scene = self.set_wrist_hover(image)
        self.assertTrue(scene['objects'])
        self.assertTrue(all(obj['truncated'] for obj in scene['objects']))
        self.assert_wrist_blocks_descent()

    def test_absent_ambiguous_and_featureless_wrist_targets_block_descent(self):
        image = np.full((480, 640, 3), 220, np.uint8)
        for count in (0, 1, 2):
            with self.subTest(candidates=count):
                current = image.copy()
                for i in range(count):
                    current[160:240, 120+120*i:195+120*i] = (180, 90, 20)
                self.set_wrist_hover(current)
                self.assert_wrist_blocks_descent()

    def test_saved_true_hover_requires_manual_confirmation_and_fresh_semantic_image(self):
        image = self.recorded_wrist_image('blue-teach-04/attempt-01/hover-wrist.jpg')
        self.set_wrist_hover(image, age=2.)
        self.assert_wrist_blocks_descent()
        self.set_wrist_hover(image)
        with self.assertRaises(replay_module.StageError):
            self.replay.handle(self.command('descend'))
        with redirect_stdout(StringIO()):
            self.replay.handle(self.command('descend', visual_alignment_verified=True))
        self.assertEqual(self.replay.phase, 'moving_endpoint_hover_to_grasp')
        self.assertTrue(self.replay.pending)
        self.assertEqual(self.robot.bus.writes, [])  # Stage dispatch alone performs no motor writes.

    def test_real_course_controller_units_and_jaw_slew_limit(self):
        with redirect_stdout(StringIO()):
            self.replay.takeover()
        start = self.replay.read_positions()
        self.replay.controller.goal = start.copy()
        self.replay.controller.goal[0] += np.deg2rad(5.)
        self.replay.controller.goal[5] -= np.ptp(self.arm.limits[5])*.1
        action = self.replay.controller.step(start, .02, time.monotonic())
        self.assertAlmostEqual(action['shoulder_pan.pos'], .06, places=6)
        self.assertAlmostEqual(action['gripper.pos'], 39.96, places=6)
        self.assertEqual(self.robot.bus.writes[0][0], 'Goal_Position')
        self.assertEqual(self.robot.bus.writes[0][1]['gripper'], 40.)

    def test_existing_closure_lag_stops_before_another_tighter_goal(self):
        self.arm_fake()
        self.replay.phase = 'closing'
        self.replay.last_sent['gripper.pos'] = 39.
        self.robot.bus.positions['gripper'] = 40.
        target = self.replay.pending[0]
        target[5] = self.arm.from_observation({f'{n}.pos': (30. if n == 'gripper' else 0.) for n in JOINTS})[5]
        with redirect_stdout(StringIO()):
            self.replay.tick()
        self.assertEqual(self.replay.phase, 'closed_unverified')
        self.assertEqual(self.robot.actions, [])
        self.assertTrue(self.replay.contact_candidate)
        self.assertFalse(json.loads((self.folder/'state.json').read_text())['physical_grasp_verified'])

    @unittest.skipUnless(os.name == 'nt', 'Windows sharing semantics')
    def test_windows_reader_lock_does_not_exit_control_loop(self):
        import ctypes
        from ctypes import wintypes
        self.arm_fake()
        self.replay.publish()
        kernel = ctypes.WinDLL('kernel32', use_last_error=True)
        kernel.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD,
                                      wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
        kernel.CreateFileW.restype = wintypes.HANDLE
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel.CloseHandle.restype = wintypes.BOOL
        # Share read/write but intentionally deny deletion, as the observed reader did.
        handle = kernel.CreateFileW(str(self.folder/'state.json'), 0x80000000, 3, None, 3, 0, None)
        self.assertNotEqual(handle, wintypes.HANDLE(-1).value)
        try:
            self.assertEqual(self.run_iterations(4), 4)
            self.assertIn('PermissionError', self.replay.telemetry_error)
            self.assertGreaterEqual(len(self.robot.actions), 4)
            self.assertNotIn('DISABLE_TORQUE', [row[0] for row in self.robot.bus.writes])
        finally:
            kernel.CloseHandle(handle)
        self.replay.publish()
        self.assertIsNone(self.replay.telemetry_error)
        self.assertGreater(json.loads((self.folder/'state.json').read_text())['positions_sampled_at'], 0)

    def test_failed_read_marks_position_timestamp_invalid(self):
        self.replay.read_positions()
        self.assertIsNotNone(self.replay.positions_sampled_at)
        self.robot.bus.position_error = OSError('Disconnected')
        with self.assertRaises(OSError):
            self.replay.read_positions()
        self.assertIsNone(self.replay.positions_sampled_at)

    def reviewed_hold_fixture(self):
        """Existing powered hold with small feedback lag; no fake torque writes."""
        previous = self.folder/'previous-session'
        previous.mkdir()
        self.plan.update(robot_id='FAKE_REPLAY', recording_sha256='a'*64, calibration_sha256='b'*64)
        goals = {f'{n}.pos': 0. for n in JOINTS}
        goals['shoulder_pan.pos'] = .8
        goals['shoulder_lift.pos'] = -.6
        goals['gripper.pos'] = 40.
        self.robot.bus.positions.update(shoulder_pan=1.1, shoulder_lift=-.9, gripper=40.3)
        self.robot.bus.torques = dict.fromkeys(JOINTS, 1)
        self.robot.bus.is_connected = True
        self.robot.bus.goals_raw.update(shoulder_pan=2057, shoulder_lift=2041, gripper=2633)
        state = {'phase': 'fault_readonly', 'queued_waypoints': 0, 'last_sent': goals}
        diagnostic = {'calibration_matches': True,
                      'samples': [{'status': dict.fromkeys(JOINTS, 0), 'voltage': dict.fromkeys(JOINTS, 80)} for _ in range(30)],
                      'final_goals': dict(self.robot.bus.goals_raw),
                      'registers': {'Goal_Position': dict(self.robot.bus.goals_raw)}}
        for name, data in [('state.json', state), ('path-plan.json', self.plan), ('voltage-diagnostic.json', diagnostic)]:
            (previous/name).write_text(json.dumps(data), encoding='utf-8')
        (previous/'trace.jsonl').write_text('\n'.join(json.dumps({'kind': 'transition', 'phase': phase})
                                                      for phase in ('holding_start', 'fault_readonly')), encoding='utf-8')
        return previous, goals

    def test_reviewed_adoption_with_feedback_lag_idle_and_exit_never_writes(self):
        previous, goals = self.reviewed_hold_fixture()
        with patch.object(replay_module.time, 'sleep', return_value=None), redirect_stdout(StringIO()):
            self.replay.adopt_reviewed_hold(previous)
        self.assertEqual(self.replay.phase, 'holding_start')
        self.assertTrue(self.replay.enabled)
        self.assertEqual(self.robot.configure_count, 0)
        self.assertEqual(self.replay.last_sent, goals)
        self.assertNotEqual(self.replay.last_sent['shoulder_pan.pos'], self.robot.bus.positions['shoulder_pan'])
        self.assertNotEqual(self.replay.last_sent['gripper.pos'], self.robot.bus.positions['gripper'])
        np.testing.assert_allclose(self.replay.controller.command, self.arm.from_observation(goals))
        self.assertEqual(self.replay.reviewed_goals_raw, self.robot.bus.goals_raw)
        for _ in range(3):
            self.replay.tick()
        self.assertEqual(self.robot.bus.writes, [])
        with redirect_stdout(StringIO()):
            self.replay.close_connection()
        self.assertEqual(self.robot.bus.writes, [])
        self.assertEqual(self.robot.bus.disconnect_calls, [False])
        self.assertTrue(all(self.robot.bus.torques.values()))

    def assert_recovery_failure_stays_latched(self, register):
        previous, _ = self.reviewed_hold_fixture()
        observations = 0

        def fail_after_three_clean_observations(_):
            nonlocal observations
            observations += 1
            if observations == 3:
                if register == 'Status':
                    self.robot.bus.status['gripper'] = 1
                else:
                    # At the configured lower limit is explicitly NOT suitable.
                    self.robot.bus.voltage['gripper'] = self.robot.bus.lower_voltage['gripper']

        with patch.object(replay_module.time, 'sleep', side_effect=fail_after_three_clean_observations), redirect_stdout(StringIO()):
            self.replay.handle(self.command('resume_reviewed_hold', fault_reviewed=True, previous_session=str(previous)))
        self.assertEqual(observations, 3)
        self.assertEqual(self.replay.phase, 'fault_readonly')
        self.assertIsNotNone(self.robot._course_motor_fault)
        self.assertEqual(self.robot.configure_count, 0)
        self.assertEqual(self.robot.bus.writes, [])
        self.robot.bus.status['gripper'] = 0
        self.robot.bus.voltage['gripper'] = 80
        for _ in range(3):
            self.replay.tick()
        self.assertEqual(self.replay.phase, 'fault_readonly')
        with self.assertRaises(replay_module.StageError):
            self.replay.handle(self.command('resume_reviewed_hold', fault_reviewed=True, previous_session=str(previous)))
        self.replay.close_connection()
        self.assertEqual(self.robot.bus.writes, [])
        self.assertEqual(self.robot.bus.disconnect_calls, [False])
        state = json.loads((self.folder/'state.json').read_text())
        self.assertEqual(state['phase'], 'fault_readonly')
        self.assertFalse(state['physical_grasp_verified'])

    def test_status_during_reviewed_confirmation_latches_fault_without_retry(self):
        self.assert_recovery_failure_stays_latched('Status')

    def test_voltage_during_reviewed_confirmation_latches_fault_without_retry(self):
        self.assert_recovery_failure_stays_latched('Present_Voltage')


if __name__ == '__main__':
    unittest.main()
