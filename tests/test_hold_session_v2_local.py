"""Targeted handover/contact regressions for the formal bridge; fake bus only."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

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

    def test_predicted_gap_seventeen_shrinks_step_and_following_resumes(self):
        self.command('engage_hold')
        self.command('close_gripper')
        self.session.grip_goal = 2715
        self.session.goals['gripper'] = self.bus.goals['gripper'] = 2715
        self.bus.raw['gripper'] = 2724  # actual lag=9, next-goal gap=17
        count = len(self.bus.port_handler.sent)
        self.clock.advance(.16)
        self.session.tick()
        self.assertEqual(self.session.state, 'CLOSING')
        self.assertIsNone(self.session.active['contact_since'])
        self.assertFalse(self.session.grip_evidence)
        self.assertEqual(self.session.grip_goal, 2708)
        self.assertEqual(len(self.bus.port_handler.sent), count + 1)
        self.bus.raw['gripper'] = 2713  # lag=5, next gap=13: full step is safe again
        self.clock.advance(.16)
        self.session.tick()
        self.assertEqual(self.session.grip_goal, 2700)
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

    def test_low_lag_write_guard_uses_a_smaller_safe_close_step(self):
        self.command('engage_hold')
        self.command('close_gripper')
        self.session.grip_goal = 2248
        self.session.goals['gripper'] = self.bus.goals['gripper'] = 2248
        self.session.active['floor'] = 2238
        self.bus.raw['gripper'] = 2259  # lag=11; next 8-tick goal would have gap=19.
        writes = len(self.bus.port_handler.sent)
        self.clock.advance(.16)
        self.session.tick()
        self.assertEqual(self.session.state, 'CLOSING')
        self.assertFalse(self.session.grip_evidence)
        self.assertEqual(self.session.grip_goal, 2243)
        self.assertEqual(len(self.bus.port_handler.sent), writes + 1)
        step = [row['data'] for row in self.session.records
                if row['kind'] == 'grip_adaptive_step'][-1]
        self.assertEqual(step['desired_goal_raw'], 2240)
        self.assertEqual(step['predicted_lag_raw'], 16)

    def test_empty_low_lag_gripper_reaches_floor_without_false_contact(self):
        self.command('engage_hold')
        self.command('close_gripper')
        self.session.grip_goal = 2248
        self.session.goals['gripper'] = self.bus.goals['gripper'] = 2248
        self.session.active['floor'] = 2238
        for raw in (2259, 2254, 2249):
            self.bus.raw['gripper'] = raw
            self.clock.advance(.16)
            self.session.tick()
        self.assertEqual(self.session.state, 'PAUSED_HOLD')
        self.assertFalse(self.session.grip_evidence)
        self.assertEqual(self.session.grip_goal, 2238)
        self.assertIsNone(self.session.active)

    def test_verified_grip_can_tighten_ten_raw_ticks_in_small_steps(self):
        self.command('engage_hold')
        self.session.state = 'GRIP_HOLD'
        self.session.grip_evidence = True
        self.session.grip_goal = 2242
        self.session.grip_contact_goal = 2242
        self.session.goals['gripper'] = self.bus.goals['gripper'] = 2242
        self.bus.raw['gripper'] = 2255

        result = self.command('tighten_grip', amount_raw=10)
        self.assertEqual(result['state'], 'TIGHTENING')
        body_goals = {name: self.bus.goals[name] for name in v2.BODY}
        for _ in range(8):
            self.clock.advance(.16)
            self.session.tick()
            if self.session.active is None:
                break

        self.assertEqual(self.session.state, 'GRIP_HOLD')
        self.assertEqual(self.session.grip_goal, 2232)
        self.assertEqual({name: self.bus.goals[name] for name in v2.BODY},
                         body_goals)
        writes = [row['data']['raw']['gripper']
                  for row in self.session.records
                  if row['kind'] == 'goal_written' and
                  row['data'].get('reason') == 'gripper_tighten']
        self.assertEqual(writes, [2239, 2236, 2233, 2232])

    def test_tightening_requires_verified_hold_and_is_capped_at_eighteen(self):
        self.command('engage_hold')
        with self.assertRaisesRegex(v2.SessionError, 'verified GRIP_HOLD'):
            self.command('tighten_grip', amount_raw=10)
        self.session.state = 'GRIP_HOLD'
        self.session.grip_evidence = True
        self.session.grip_contact_goal = self.session.grip_goal
        with self.assertRaisesRegex(v2.SessionError, '1..18'):
            self.command('tighten_grip', amount_raw=19)

    def test_tightening_is_capped_at_eighteen_from_the_contact_goal(self):
        self.command('engage_hold')
        self.session.state = 'GRIP_HOLD'
        self.session.grip_evidence = True
        self.session.grip_goal = 2242
        self.session.grip_contact_goal = 2242
        self.session.goals['gripper'] = self.bus.goals['gripper'] = 2242
        self.bus.raw['gripper'] = 2255
        self.command('tighten_grip', amount_raw=10)
        for _ in range(8):
            self.clock.advance(.16)
            self.session.tick()
            if self.session.active is None:
                break
        with self.assertRaisesRegex(v2.SessionError, 'Cumulative.*18'):
            self.command('tighten_grip', amount_raw=9)

    def test_gripper_voltage_error_during_calibration_read_is_retried_read_only(self):
        self.session.recover_transient_gripper_status = True
        attempts = 0

        def read_calibration():
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError(
                    "Failed to read 'Min_Position_Limit' on id_=6 after 1 tries. "
                    "[RxPacketError] Input voltage error!")
            return self.bus.cal

        self.bus.read_calibration = read_calibration
        result = self.command('observe')

        self.assertEqual(result['state'], 'OBSERVING')
        self.assertEqual(attempts, 2)
        self.assertEqual(self.bus.port_handler.sent, [])
        retries = [row for row in self.session.records
                   if row['kind'] == 'transient_gripper_calibration_read_retry']
        self.assertEqual(len(retries), 1)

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

    def test_move_relative_defaults_to_qualified_two_degree_per_second_slew(self):
        self.command('engage_hold')

        result = self.command('move_relative', dx_mm=1, dy_mm=0, dz_mm=0,
                              path_reviewed=True)

        self.assertEqual(result['active']['speed_scale'], 1.0)
        self.assertEqual(result['active']['speed_deg_s'], 2.0)
        np.testing.assert_allclose(
            np.rad2deg(self.session.controller.speed[:5]), 2.0)
        self.assertAlmostEqual(
            float(np.rad2deg(self.session.controller.max_speed)), 2.0)

        # At dt=50 ms the packet-level guard permits at most three raw ticks
        # at the qualified 2 deg/s setting.  A four-tick write must therefore
        # be rejected before reaching the fake transport.
        name = v2.BODY[0]
        before = len(self.bus.port_handler.sent)
        with self.assertRaisesRegex(v2.SessionError, '2 degree/s slew allowance'):
            self.session.write_goals(
                {name: self.session.goals[name] + 4}, 'body_move', dt=.05)
        self.assertEqual(len(self.bus.port_handler.sent), before)

    def test_move_relative_double_scale_sets_four_degree_controller_and_guard(self):
        self.command('engage_hold')

        result = self.command('move_relative', dx_mm=1, dy_mm=0, dz_mm=0,
                              path_reviewed=True, speed_scale=2.0)

        self.assertEqual(result['active']['speed_scale'], 2.0)
        self.assertEqual(result['active']['speed_deg_s'], 4.0)
        np.testing.assert_allclose(
            np.rad2deg(self.session.controller.speed[:5]), 4.0)
        self.assertAlmostEqual(
            float(np.rad2deg(self.session.controller.max_speed)), 4.0)

        # The same four-tick write is legal at 4 deg/s, while a five-tick
        # follow-up remains outside the dynamically selected slew allowance.
        name = v2.BODY[0]
        before = len(self.bus.port_handler.sent)
        self.session.write_goals(
            {name: self.session.goals[name] + 4}, 'body_move', dt=.05)
        self.assertEqual(len(self.bus.port_handler.sent), before + 1)
        with self.assertRaisesRegex(v2.SessionError, '4 degree/s slew allowance'):
            self.session.write_goals(
                {name: self.session.goals[name] + 5}, 'body_move', dt=.05)

    def test_move_relative_rejects_invalid_speed_scale_without_motor_write(self):
        self.command('engage_hold')
        before = len(self.bus.port_handler.sent)

        for value in (True, float('nan'), .99, 2.01):
            with self.subTest(speed_scale=value):
                with self.assertRaisesRegex(
                        v2.SessionError, 'speed_scale must be finite in 1..2'):
                    self.command('move_relative', dx_mm=1, dy_mm=0, dz_mm=0,
                                 path_reviewed=True, speed_scale=value)
                self.assertIsNone(self.session.active)
                self.assertEqual(self.session.state, 'ENGAGED_HOLD')
                self.assertEqual(len(self.bus.port_handler.sent), before)

    def test_engage_current_pose_can_then_open_to_explicit_station_value(self):
        self.bus.raw['gripper'] = 2200
        self.bus.goals['gripper'] = 2200
        engaged = self.command('engage_hold', open_raw=2328)
        self.assertEqual(engaged['state'], 'ENGAGED_HOLD')
        self.assertEqual(engaged['gripper_goal_raw'], 2200)
        self.assertEqual(self.session.open_raw, 2328)
        self.command('open_gripper', supported_object=True)
        for _ in range(40):
            self.clock.advance(.16)
            self.session.tick()
            if self.session.active is None:
                break
        self.assertEqual(self.session.state, 'OPEN_HOLD')
        self.assertEqual(self.session.grip_goal, 2328)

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

    def test_recovery_uses_valid_feedback_when_stale_goal_is_outside_model(self):
        self.command('engage_hold')
        # With the fake 0..4095 calibration, raw 911 is just inside the
        # shoulder's -100 degree model limit; the held goal 906 is outside.
        self.bus.raw['shoulder_lift'] = 911
        self.bus.goals['shoulder_lift'] = 906
        self.session.goals['shoulder_lift'] = 906
        target = {name: self.bus.goals[name] for name in v2.BODY}
        target['shoulder_lift'] = 911

        result = self.command(
            'recover_known_body_hold', target_goals=target,
            path_reviewed=True, known_safe_reference=True,
            reference='fresh feedback inside model boundary')

        self.assertEqual(result['state'], 'BODY_MOVING')
        validation = [row['data'] for row in self.session.records
                      if row['kind'] == 'known_hold_recovery_validated'][-1]
        self.assertEqual(validation['interpolation_start'],
                         'fresh_encoder_feedback')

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
        self.assertEqual(result['recovered_voltage_status_count'], 1)
        self.assertGreaterEqual(reads['status'], 3)

    def test_single_wrist_roll_voltage_bit_needs_two_healthy_six_axis_samples(self):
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
                    values['wrist_roll'] = 1
                return values
            return original(register, normalize=normalize)
        self.bus.sync_read = transient
        robot = SimpleNamespace(bus=self.bus, calibration=cal, id='None',
                                config=SimpleNamespace(port='FAKE'))
        self.session = v2.HoldSession(
            robot, v2.ArmModel(), Path(self.tmp.name) / 'transient-wrist.json', self.clock,
            recover_transient_voltage_status=True)
        result = self.command('observe')
        self.assertIsNone(result['fault'])
        self.assertEqual(result['recovered_voltage_status_count'], 1)
        self.assertEqual(result['recovered_gripper_status_count'], 0)
        recovered = [row['data'] for row in self.session.records
                     if row['kind'] == 'observation' and 'initial_status' in row['data']]
        self.assertEqual(len(recovered), 1)
        self.assertEqual(recovered[0]['initial_status']['wrist_roll'], 1)
        self.assertEqual(recovered[0]['transient_voltage_status_motor'], 'wrist_roll')
        self.assertEqual(len(recovered[0]['transient_voltage_status_recovery_samples']), 2)
        self.assertEqual(self.bus.port_handler.sent, [])

    def test_persistent_wrist_roll_voltage_bit_still_latches_readonly_fault(self):
        self.session.finish()
        cal = self.session.cal
        self.bus = Bus(cal)
        original = self.bus.sync_read
        reads = {'status': 0}
        def persistent(register, normalize=False):
            if register == 'Status':
                reads['status'] += 1
                values = {name: 0 for name in v2.JOINTS}
                values['wrist_roll'] = 1
                return values
            return original(register, normalize=normalize)
        self.bus.sync_read = persistent
        robot = SimpleNamespace(bus=self.bus, calibration=cal, id='None',
                                config=SimpleNamespace(port='FAKE'))
        self.session = v2.HoldSession(
            robot, v2.ArmModel(), Path(self.tmp.name) / 'persistent-wrist.json', self.clock,
            recover_transient_voltage_status=True)
        result = self.command('observe')
        self.assertEqual(result['state'], 'FAULT_READONLY')
        self.assertIn('Nonzero raw Status', result['fault'])
        self.assertEqual(result['recovered_voltage_status_count'], 0)
        self.assertGreaterEqual(reads['status'], 2)
        self.assertEqual(self.bus.port_handler.sent, [])

    def test_voltage_recovery_rejects_multibit_multiple_motor_and_low_voltage(self):
        self.session.finish()
        cal = self.session.cal
        cases = [
            ('multi-bit', {'wrist_roll': 3}, False),
            ('multiple-motors', {'wrist_roll': 1, 'shoulder_pan': 1}, False),
            ('low-six-axis-voltage', {'wrist_roll': 1}, True),
        ]
        for index, (label, nonzero, low_voltage) in enumerate(cases):
            with self.subTest(label=label):
                if index:
                    self.session.finish()
                self.bus = Bus(cal)
                original = self.bus.sync_read
                reads = {'status': 0}
                def invalid(register, normalize=False, *, nonzero=nonzero,
                            low_voltage=low_voltage):
                    if register == 'Status':
                        reads['status'] += 1
                        values = {name: 0 for name in v2.JOINTS}
                        if reads['status'] == 1 or label != 'low-six-axis-voltage':
                            values.update(nonzero)
                        return values
                    if register == 'Present_Voltage' and low_voltage:
                        values = {name: 50 for name in v2.JOINTS}
                        values['shoulder_pan'] = 44
                        return values
                    return original(register, normalize=normalize)
                self.bus.sync_read = invalid
                robot = SimpleNamespace(bus=self.bus, calibration=cal, id='None',
                                        config=SimpleNamespace(port='FAKE'))
                self.session = v2.HoldSession(
                    robot, v2.ArmModel(),
                    Path(self.tmp.name) / f'invalid-voltage-{index}.json', self.clock,
                    recover_transient_voltage_status=True)
                result = self.command('observe')
                self.assertEqual(result['state'], 'FAULT_READONLY')
                self.assertIn('Nonzero raw Status', result['fault'])
                self.assertEqual(result['recovered_voltage_status_count'], 0)
                self.assertEqual(self.bus.port_handler.sent, [])

    def _adopt_recorded_frozen_elbow(self):
        """20261130 turn-probe-real-03 values; no dependency on local log files."""
        self.session.finish()
        limits = [(820, 3445), (792, 3206), (904, 3102),
                  (919, 3204), (0, 4095), (2043, 3506)]
        cal = {name: SimpleNamespace(id=i, homing_offset=0, range_min=low, range_max=high)
               for i, (name, (low, high)) in enumerate(zip(v2.JOINTS, limits), 1)}
        self.bus = Bus(cal)
        self.bus.raw = dict(zip(v2.JOINTS, [2128, 1881, 2690, 2059, 2155, 2323]))
        self.bus.goals = dict(zip(v2.JOINTS, [2129, 1878, 2659, 2048, 2156, 2328]))
        self.bus.torques = {name: 1 for name in v2.JOINTS}
        original_write = self.bus.sync_write
        def frozen_elbow(register, values, normalize=False):
            original_write(register, values, normalize=normalize)
            # The real record had an unmoving elbow and initially unmoving
            # wrist while shoulder followed. This reproduces its first leg.
            self.bus.raw.update(elbow_flex=2690, wrist_flex=2059,
                                shoulder_pan=2128, wrist_roll=2155, gripper=2323)
            if 'shoulder_lift' in values:
                self.bus.raw['shoulder_lift'] = values['shoulder_lift'] + 1
        self.bus.sync_write = frozen_elbow
        robot = SimpleNamespace(bus=self.bus, calibration=cal, id='None',
                                config=SimpleNamespace(port='FAKE'))
        self.session = v2.HoldSession(robot, v2.ArmModel(),
                                      Path(self.tmp.name) / 'recorded-elbow.json', self.clock)
        self.command('adopt_hold', expected_goals=dict(self.bus.goals), open_raw=2328)

    def _run_body_to_idle(self):
        for _ in range(400):
            self.clock.advance(.05)
            self.session.tick()
            if self.session.active is None:
                return
        self.fail('Body did not terminate within fake-clock budget')

    def _adopt_recorded_loaded_hold(self):
        """strict-06: body stays still until resetting goals removes load bias."""
        self.session.finish()
        limits = [(820, 3445), (792, 3206), (904, 3102),
                  (919, 3204), (0, 4095), (2043, 3506)]
        cal = {name: SimpleNamespace(id=i, homing_offset=0, range_min=low, range_max=high)
               for i, (name, (low, high)) in enumerate(zip(v2.JOINTS, limits), 1)}
        self.bus = Bus(cal)
        self.bus.raw = dict(zip(v2.JOINTS, [2122, 1837, 2703, 2073, 2155, 2323]))
        self.bus.goals = dict(zip(v2.JOINTS, [2128, 1787, 2690, 2073, 2156, 2328]))
        self.bus.torques = {name: 1 for name in v2.JOINTS}
        self.bus.load_reset_count = 0
        original_write = self.bus.sync_write
        def loaded_write(register, values, normalize=False):
            before = dict(self.bus.raw)
            removes_load_bias = (set(values) == set(v2.BODY) and
                                 all(values[n] == before[n] for n in v2.BODY) and
                                 any(self.bus.goals[n] != before[n] for n in v2.BODY))
            original_write(register, values, normalize=normalize)
            self.bus.raw = before
            if removes_load_bias:
                self.bus.load_reset_count += 1
                # First post-pause readback in the real strict-06 recording.
                for name, delta in [('shoulder_lift', 6), ('elbow_flex', 14), ('wrist_flex', 4)]:
                    self.bus.raw[name] += delta
        self.bus.sync_write = loaded_write
        robot = SimpleNamespace(bus=self.bus, calibration=cal, id='None',
                                config=SimpleNamespace(port='FAKE'))
        self.session = v2.HoldSession(robot, v2.ArmModel(),
                                      Path(self.tmp.name) / 'recorded-load.json', self.clock)
        self.command('adopt_hold', expected_goals=dict(self.bus.goals), open_raw=2328)

    def test_strict_stable_pause_preserves_loaded_goals_and_reports_zero_motion(self):
        self._adopt_recorded_loaded_hold()
        initial_raw = dict(self.bus.raw)
        self.command('move_relative', dx_mm=8, dy_mm=0, dz_mm=0,
                     path_reviewed=True, compensate_static_error=True,
                     strict_endpoint_mm=5, strict_horizontal_z_mm=3)
        self._run_body_to_idle()
        self.assertEqual(self.session.state, 'PAUSED_HOLD', self.session.fault)
        self.assertEqual(self.session.pause_strategy, 'retain_existing_goals')
        self.assertEqual(self.bus.raw, initial_raw)
        self.assertEqual(self.bus.load_reset_count, 0)
        writes = [r['data'] for r in self.session.records if r['kind'] == 'goal_written']
        self.assertTrue(writes)
        self.assertTrue(all(r['reason'] == 'body_move' for r in writes))
        self.assertEqual({n: self.bus.goals[n] for n in v2.BODY}, writes[-1]['raw'])
        self.assertEqual(self.bus.goals['gripper'], 2328)
        self.assertTrue(all(self.bus.torques.values()))
        paused = next(r['data'] for r in self.session.records if r['kind'] == 'paused_hold')
        self.assertTrue(paused['existing_goals_readback_verified'])
        self.assertFalse(paused['physical_pose_hold_verified'])
        checks = [r['data'] for r in self.session.records if r['kind'] == 'measured_waypoint_check']
        self.assertEqual(len(checks), 2)
        self.assertTrue(checks[0]['command_ramp_complete'])
        self.assertTrue(checks[0]['encoder_endpoint_within_tolerance'])
        self.assertFalse(checks[0]['encoder_position_changed'])
        self.assertEqual(checks[0]['actual_fk_delta_mm'], [0, 0, 0])
        self.assertFalse(checks[1]['encoder_endpoint_within_tolerance'])
        self.assertFalse(any(r['kind'] == 'body_completed' for r in self.session.records))

    def test_strict_stable_pause_readback_mismatch_is_readonly_fault_without_reset(self):
        self._adopt_recorded_loaded_hold()
        initial_raw = dict(self.bus.raw)
        original_read = self.bus.sync_read
        def changed_readback(register, normalize=False):
            result = original_read(register, normalize=normalize)
            if (register == 'Goal_Position' and self.session.active is None and
                    (self.session.pause_reason or '').startswith('Measured waypoint not reached')):
                result['shoulder_lift'] += 1
            return result
        self.bus.sync_read = changed_readback
        self.command('move_relative', dx_mm=8, dy_mm=0, dz_mm=0,
                     path_reviewed=True, compensate_static_error=True,
                     strict_endpoint_mm=5, strict_horizontal_z_mm=3)
        self._run_body_to_idle()
        self.assertEqual(self.session.state, 'FAULT_READONLY')
        self.assertIn('Existing goal readback changed', self.session.fault)
        self.assertEqual(self.bus.raw, initial_raw)
        self.assertEqual(self.bus.load_reset_count, 0)
        self.assertFalse(any(r['kind'] == 'goal_written' and r['data']['reason'] == 'body_pause_hold'
                             for r in self.session.records))
        self.assertTrue(all(self.bus.torques.values()))

    def test_recorded_load_fixture_demonstrates_legacy_goal_reset_drop(self):
        self._adopt_recorded_loaded_hold()
        before = self.session.arm.fk(self.session.q_from_raw(self.bus.raw)).copy()
        self.command('pause')  # Legacy explicit pause deliberately unchanged.
        after = self.session.arm.fk(self.session.q_from_raw(self.bus.raw))
        self.assertEqual(self.bus.load_reset_count, 1)
        self.assertAlmostEqual((after[2] - before[2]) * 1000, -6.479, delta=.01)

    def test_strict_recorded_elbow_freeze_pauses_before_next_waypoint_and_blocks_bias_accumulation(self):
        self._adopt_recorded_frozen_elbow()
        self.command('move_relative', dx_mm=8, dy_mm=0, dz_mm=0,
                     path_reviewed=True, compensate_static_error=True,
                     strict_endpoint_mm=5, strict_horizontal_z_mm=3)
        self.assertEqual(len(self.session.active['points']), 2)
        self._run_body_to_idle()
        result = self.session.public()
        self.assertEqual(result['state'], 'PAUSED_HOLD', result['fault'])
        self.assertIsNone(result['fault'])
        self.assertIn('Measured waypoint not reached', result['pause_reason'])
        evidence = result['last_endpoint_evidence']
        self.assertEqual(evidence['index'], 0)
        self.assertFalse(evidence['encoder_endpoint_reached'])
        self.assertGreater(evidence['desired_physical_fk_error_mm'], 5)
        self.assertIn('elbow_flex', evidence['nonresponding_joints'])
        self.assertTrue(result['static_compensation_blocked'])
        self.assertFalse(any(r['kind'] == 'body_completed' for r in self.session.records))
        self.assertEqual(self.session.resumable_body_state, 'ENGAGED_HOLD')
        self.assertEqual(self.bus.goals['gripper'], 2328)
        self.assertTrue(all(self.bus.torques.values()))
        writes = len(self.bus.port_handler.sent)
        self.command('resume_known_hold')
        self.assertEqual(len(self.bus.port_handler.sent), writes)
        with self.assertRaisesRegex(v2.SessionError, 'Static compensation blocked'):
            self.command('move_relative', dx_mm=8, dy_mm=0, dz_mm=0,
                         path_reviewed=True, compensate_static_error=True,
                         strict_endpoint_mm=5, strict_horizontal_z_mm=3)
        self.assertEqual(len(self.bus.port_handler.sent), writes)
        self.assertIsNone(self.session.fault)

    def test_legacy_recipe_without_strict_check_retains_command_completion_semantics(self):
        self._adopt_recorded_frozen_elbow()
        self.command('move_relative', dx_mm=8, dy_mm=0, dz_mm=0,
                     path_reviewed=True, compensate_static_error=True)
        self._run_body_to_idle()
        self.assertEqual(self.session.state, 'ENGAGED_HOLD', self.session.fault)
        self.assertIsNone(self.session.last_endpoint_evidence)
        self.assertTrue(any(r['kind'] == 'body_completed' for r in self.session.records))

    def test_strict_ideal_motion_reaches_each_measured_waypoint(self):
        self.command('engage_hold')
        self.command('move_relative', dx_mm=8, dy_mm=0, dz_mm=0,
                     path_reviewed=True, strict_endpoint_mm=5, strict_horizontal_z_mm=3)
        self._run_body_to_idle()
        self.assertEqual(self.session.state, 'ENGAGED_HOLD', self.session.fault)
        checks = [r['data'] for r in self.session.records if r['kind'] == 'measured_waypoint_check']
        self.assertEqual([r['index'] for r in checks], [0, 1])
        self.assertTrue(all(r['encoder_endpoint_reached'] and r['measured_stable_s'] >= .3 for r in checks))

    def test_strict_horizontal_height_limit_catches_error_below_endpoint_tolerance(self):
        self.command('engage_hold')
        q = self.session.q_from_raw(self.bus.raw)
        lower, _, ok = self.session.arm.ik(self.session.arm.fk(q) + np.array([0, 0, -.004]), q)
        self.assertTrue(ok)
        self.session.start_body([q], 'ENGAGED_HOLD', strict_endpoint_mm=5, strict_horizontal_z_mm=3)
        self.bus.raw.update(self.session.raw_from_q(lower))
        self._run_body_to_idle()
        evidence = self.session.last_endpoint_evidence
        self.assertEqual(self.session.state, 'PAUSED_HOLD', self.session.fault)
        self.assertLess(evidence['desired_physical_fk_error_mm'], 5)
        self.assertGreater(evidence['z_error_mm'], 3)

    def test_strict_requires_measured_stability_and_bounds_wait(self):
        self.command('engage_hold')
        q = self.session.q_from_raw(self.bus.raw)
        self.session.start_body([q], 'ENGAGED_HOLD', strict_endpoint_mm=5)
        raw = self.bus.raw['shoulder_pan']
        for index in range(30):
            self.bus.raw['shoulder_pan'] = raw + (2 if index % 2 else -2)
            self.clock.advance(.05)
            self.session.tick()
            if self.session.active is None:
                break
        self.assertEqual(self.session.state, 'PAUSED_HOLD', self.session.fault)
        evidence = self.session.last_endpoint_evidence
        self.assertLess(evidence['desired_physical_fk_error_mm'], 5)
        self.assertLess(evidence['measured_stable_s'], .3)
        self.assertLessEqual(evidence['waited_after_ramp_s'], 1.05)

    def test_invalid_strict_tolerance_is_rejected_without_motion(self):
        self.command('engage_hold')
        writes = len(self.bus.port_handler.sent)
        for value in [True, -1, 0, float('inf')]:
            with self.assertRaises(v2.SessionError):
                self.command('move_relative', dx_mm=8, dy_mm=0, dz_mm=0,
                             path_reviewed=True, strict_endpoint_mm=value)
        self.assertEqual(len(self.bus.port_handler.sent), writes)


if __name__ == '__main__': unittest.main()
