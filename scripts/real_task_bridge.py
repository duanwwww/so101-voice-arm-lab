"""Supervised SO-101 manipulation bridge using the course controller.

Run with the course Python. JSON-lines requests: observe, engage_hold,
adopt_hold(expected_goals=<six raw goals>,open_raw=<previous opening>),
move_relative, close_gripper, lift(mm), return_start,
open_gripper(supported_object=true), support_release(supported=true), exit.
Relative requests are limited to 50 mm and use approximately 5 mm IK waypoints;
the course controller still slew-limits every joint write. Every motion first
returns accepted; observe reports measured completion. EOF/error closes
communication without Torque=0. This session has no collision sensor and is
not an autonomous pick-and-place executable.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import datetime, timezone
import importlib.metadata
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import sys
import threading
import time

PROJECT = Path(__file__).resolve().parents[1]
COURSE = Path(os.environ.get('VOICE_ARM_COURSE_PATH',
                             PROJECT.parent / 'so101_lab_new')).resolve()
sys.path.insert(0, str(COURSE))
# Native libraries must initialize before a background Windows stdin reader.
import numpy as np
from so101_core import ArmModel, JOINTS
from control import RealController, TrackingError

BODY = tuple(JOINTS[:5])
TICKS_PER_DEG = 4095 / 360
BASE_BODY_SPEED_DEG_S = 2.0
MAX_BODY_SPEED_SCALE = 2.0


class SessionError(RuntimeError):
    pass


class PacketGuard:
    """Exact staged Goal/Torque allowlist; no configuration/calibration writes."""
    def __init__(self, handler, calibration):
        if handler.is_open:
            raise SessionError('Install packet guard before opening the port')
        self.transport = handler.writePort
        self.cal = {entry.id: entry for entry in calibration.values()}
        self.expected_goals = {}
        self.expected_torque = {}
        self.hard_fault = False
        self.counts = Counter()
        handler.writePort = self.write

    def write(self, packet):
        raw = bytes(packet)
        if len(raw) < 6 or raw[:2] != b'\xff\xff' or len(raw) != raw[3] + 4 or raw[3] < 2 or sum(raw[2:]) & 255 != 255:
            raise SessionError('Invalid or concatenated packet')
        op, params = raw[4], raw[5:-1]
        if op == 1:
            if params or raw[2] not in self.cal:
                raise SessionError('Invalid PING')
        elif op == 2:
            if raw[2] not in self.cal or len(params) != 2 or not params[1] or sum(params) > 256:
                raise SessionError('Invalid READ')
        elif op == 0x82:
            if raw[2] != 254 or len(params) < 3 or not params[1] or sum(params[:2]) > 256 or not set(params[2:]) <= set(self.cal):
                raise SessionError('Invalid SYNC_READ')
        else:
            if op == 3 and raw[2] in self.cal and len(params) >= 2:
                address, writes = params[0], [(raw[2], params[1:])]
            elif op == 0x83 and raw[2] == 254 and len(params) >= 4 and params[1] in (1, 2):
                address, width = params[:2]
                data = params[2:]
                if len(data) % (width + 1):
                    raise SessionError('Incomplete SYNC_WRITE')
                writes = [(data[i], data[i + 1:i + 1 + width]) for i in range(0, len(data), width + 1)]
            else:
                raise SessionError('Only PING/READ/SYNC_READ and staged writes are permitted')
            if len({motor for motor, _ in writes}) != len(writes):
                raise SessionError('Duplicate write motor')
            for motor, data in writes:
                value = int.from_bytes(data, 'little')
                if motor not in self.cal:
                    raise SessionError('Unexpected motor')
                if address == 42 and len(data) == 2:
                    cal = self.cal[motor]
                    if self.hard_fault or self.expected_goals.get(motor) != value or not cal.range_min <= value <= cal.range_max:
                        raise SessionError('Goal not explicitly staged, out of calibration, or fault locked')
                elif address == 40 and len(data) == 1 and value in (0, 1):
                    if self.expected_torque.get(motor) != value or (self.hard_fault and value == 1):
                        raise SessionError('Torque write not explicitly staged or enable fault locked')
                else:
                    raise SessionError(f'Forbidden register write {address}')
        count = self.transport(raw)
        self.counts[f'0x{op:02x}'] += 1
        return count


def calibration_dict(calibration):
    return {name: {'id': c.id, 'homing_offset': c.homing_offset,
                   'range_min': c.range_min, 'range_max': c.range_max}
            for name, c in calibration.items()}


class HoldSession:
    def __init__(self, robot, model, log_path, clock=time.monotonic,
                 arm_only_ignore_gripper_status=False,
                 recover_transient_gripper_status=False,
                 recover_transient_voltage_status=False):
        self.robot, self.bus, self.arm = robot, robot.bus, model
        self.clock = clock
        self.cal = robot.calibration
        if set(self.cal) != set(JOINTS) or any(self.cal[n].id != i for i, n in enumerate(JOINTS, 1)):
            raise SessionError('Six correctly identified calibrated joints are required')
        self.guard = PacketGuard(self.bus.port_handler, self.cal)
        for i, name in enumerate(BODY):
            half_span = (self.cal[name].range_max - self.cal[name].range_min) / TICKS_PER_DEG * math.pi / 360
            self.arm.limits[i] = [max(self.arm.limits[i, 0], -half_span), min(self.arm.limits[i, 1], half_span)]
        self.state, self.active = 'DISCONNECTED', None
        self.actual = None
        self.armed = False
        self.torque_may_be_enabled = False
        self.adoption_observe_only = False
        self.fault = None
        self.fault_snapshot = None
        self.goals = {}
        self.body_start = None
        self.body_start_q = None
        self.grasp_start_q = None
        self.body_history = []
        self.body_budget_deg = 30.0
        # This arm has a measured load-dependent static hold gap of about 5°.
        # New goals remain slew-limited; the wider feedback bound prevents that
        # known elastic gap from being mistaken for a new runaway command.
        self.body_tracking_limit_deg = 8.0
        # Cartesian requests may opt into at most twice the qualified course
        # speed.  This value is also consumed by the packet-level slew guard,
        # so increasing controller speed cannot silently bypass that guard.
        self.body_speed_deg_s = BASE_BODY_SPEED_DEG_S
        self.open_raw = None
        self.grip_goal = None
        self.grip_evidence = False
        self.grip_contact_goal = None
        self.first_lift_done = False
        self.pause_hold_used = False
        self.resumable_body_state = None
        self.pause_reason = None
        self.pause_strategy = None
        self.last_endpoint_evidence = None
        self.static_compensation_blocked = False
        self.calibration_verified = False
        self.last_poll = -math.inf
        self.last_step = self.clock()
        self.last_gripper_write = -math.inf
        self.arm_only_ignore_gripper_status = bool(arm_only_ignore_gripper_status)
        self.isolated_gripper_status_count = 0
        self.recover_transient_gripper_status = bool(recover_transient_gripper_status)
        self.recovered_gripper_status_count = 0
        self.recover_transient_voltage_status = bool(recover_transient_voltage_status)
        self.recovered_voltage_status_count = 0
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.log_path.open('x+', encoding='utf-8')
        self.records = []
        self.receipts = {}
        self.record('session_started', {'robot_id': str(robot.id), 'port': robot.config.port,
                                      'no_automatic_torque_release': True})

    def record(self, kind, data):
        self.records.append({'utc': datetime.now(timezone.utc).isoformat(), 'mono': self.clock(),
                             'kind': kind, 'data': deepcopy(data)})
        content = {'state': self.state, 'armed': self.armed,
                   'torque_may_be_enabled': self.torque_may_be_enabled or self.armed, 'fault': self.fault,
                   'fault_snapshot': self.fault_snapshot, 'records': self.records}
        self.stream.seek(0)
        json.dump(content, self.stream, ensure_ascii=False, indent=2)
        self.stream.write('\n')
        self.stream.truncate()
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def hard_fault(self, reason):
        if self.fault_snapshot is None:
            self.fault_snapshot = {'reason': reason, 'actual': deepcopy(self.actual),
                                   'goals': dict(self.goals), 'active': deepcopy(self.active)}
        self.fault = reason
        self.guard.hard_fault = True
        self.active = None
        self.state = 'FAULT_READONLY'
        self.record('fault_readonly', self.fault_snapshot)

    def connect(self):
        if self.bus.port_handler.is_open and self.calibration_verified:
            return
        if not self.bus.port_handler.is_open:
            self.bus.connect()
        actual_cal = None
        for attempt in range(1, 4):
            try:
                actual_cal = self.bus.read_calibration()
                break
            except Exception as exc:
                message = str(exc)
                transient_gripper_voltage = (
                    self.recover_transient_gripper_status and
                    'Input voltage error' in message and
                    ('id_=6' in message or 'id=6' in message))
                if not transient_gripper_voltage or attempt == 3:
                    raise
                self.record('transient_gripper_calibration_read_retry', {
                    'attempt': attempt,
                    'error': message,
                    'read_only_retry': True,
                })
                time.sleep(.1)
        assert actual_cal is not None
        if calibration_dict(actual_cal) != calibration_dict(self.cal):
            self.hard_fault('Device calibration differs from local None.json')
            raise SessionError(self.fault)
        self.calibration_verified = True
        self.state = 'OBSERVING'
        self.read()

    def read(self):
        try:
            # Read status first and latch immediately; diagnostics cannot overwrite it.
            status = self.bus.sync_read('Status', normalize=False)
            if set(status) != set(JOINTS):
                raise SessionError('Incomplete six-axis Status feedback')
            initial_status = dict(status)
            nonzero_status = [(name, value) for name, value in status.items() if value]
            voltage_motor = (nonzero_status[0][0]
                             if len(nonzero_status) == 1 and nonzero_status[0][1] == 1
                             else None)
            recovery_samples = []
            recover_voltage_bit = (
                voltage_motor is not None and
                (self.recover_transient_voltage_status or
                 (voltage_motor == 'gripper' and self.recover_transient_gripper_status)) and
                not (voltage_motor == 'gripper' and self.arm_only_ignore_gripper_status))
            if recover_voltage_bit:
                # One motor's voltage bit may clear immediately on this arm.
                # Never write through it: require two new all-clear samples with
                # healthy six-axis voltage before the current read may proceed.
                recovered = True
                for _ in range(2):
                    time.sleep(.05)
                    check_status = self.bus.sync_read('Status', normalize=False)
                    check_voltage = self.bus.sync_read('Present_Voltage', normalize=False)
                    recovery_samples.append({'status': dict(check_status),
                                             'voltage_raw': dict(check_voltage)})
                    if (set(check_status) != set(JOINTS) or set(check_voltage) != set(JOINTS) or
                            any(check_status.values()) or min(check_voltage.values()) < 45):
                        recovered = False
                        break
                if recovered:
                    status = recovery_samples[-1]['status']
                    self.recovered_voltage_status_count += 1
                    if voltage_motor == 'gripper':
                        self.recovered_gripper_status_count += 1
            core = {'status': dict(status), 'sampled_mono': self.clock(),
                    'sampling_note': 'Sequential register samples, not simultaneous physical metrology'}
            if recovery_samples:
                core['initial_status'] = initial_status
                core['transient_voltage_status_motor'] = voltage_motor
                core['transient_voltage_status_recovery_samples'] = recovery_samples
                if voltage_motor == 'gripper':
                    core['gripper_status_recovery_samples'] = recovery_samples
            self.actual = core
            body_status = {name: status[name] for name in BODY}
            gripper_only = bool(status['gripper']) and not any(body_status.values())
            if gripper_only and self.arm_only_ignore_gripper_status:
                self.isolated_gripper_status_count += 1
                core['gripper_status_isolated'] = True
                core['gripper_status_isolated_count'] = self.isolated_gripper_status_count
            elif any(status.values()):
                self.hard_fault(f'Nonzero raw Status: {status}')
            for register, key in [('Present_Position', 'raw'), ('Goal_Position', 'goal_raw'),
                                  ('Torque_Enable', 'torque'),
                                  ('Present_Voltage', 'voltage_raw'), ('Present_Temperature', 'temperature_raw')]:
                values = self.bus.sync_read(register, normalize=False)
                if set(values) != set(JOINTS) or any(not math.isfinite(float(v)) for v in values.values()):
                    raise SessionError(f'Incomplete/invalid six-axis {register} feedback')
                core[key] = dict(values)
                if key == 'torque':
                    self.torque_may_be_enabled = any(values.values())
            self.actual = core
            self.last_poll = self.clock()
            self.record('observation', core)
            return core
        except Exception as exc:
            self.hard_fault(f'Read failure: {type(exc).__name__}: {exc}')
            raise

    def q_from_raw(self, raw):
        obs = {}
        for name in JOINTS:
            cal, value = self.cal[name], raw[name]
            obs[f'{name}.pos'] = ((value - (cal.range_min + cal.range_max) / 2) / TICKS_PER_DEG
                                 if name != 'gripper' else 100 * (value - cal.range_min) / (cal.range_max - cal.range_min))
        return self.arm.from_observation(obs)

    def raw_from_q(self, q):
        return {name: round((self.cal[name].range_min + self.cal[name].range_max) / 2 + math.degrees(q[i]) * TICKS_PER_DEG)
                for i, name in enumerate(BODY)}

    def validate_pose(self, raw):
        if any(not self.cal[n].range_min <= raw[n] <= self.cal[n].range_max for n in JOINTS):
            raise SessionError('Current pose is outside calibration limits; observe remains available')
        q = self.q_from_raw(raw)
        if np.any(q < self.arm.limits[:, 0]) or np.any(q > self.arm.limits[:, 1]):
            raise SessionError('Current pose is outside the model/calibration intersection')
        return q

    def ensure_healthy(self):
        if not self.calibration_verified:
            raise SessionError('Calibration has not been verified against the device')
        if self.fault or self.guard.hard_fault:
            raise SessionError('FAULT_READONLY is latched; only observe/support_release/exit remain')
        if self.actual is None or set(self.actual.get('raw', {})) != set(JOINTS):
            raise SessionError('No complete fresh six-axis feedback')
        if self.armed and any(self.actual['torque'][n] != 1 for n in JOINTS):
            self.hard_fault('Torque feedback changed while holding')
            raise SessionError(self.fault)

    def write_goals(self, values, reason, dt=0.05):
        self.ensure_healthy()
        if values and all(self.goals.get(name) == value for name, value in values.items()):
            return  # Holding never requires repeating an unchanged Goal_Position.
        if reason.startswith('body') and 'gripper' in values:
            raise SessionError('Body movement must never rewrite the gripper goal')
        for name, value in values.items():
            cal = self.cal[name]
            if not isinstance(value, int) or not cal.range_min <= value <= cal.range_max:
                raise SessionError('Goal outside calibration')
            if name in BODY and self.body_start is not None:
                if abs(value - self.body_start[name]) > math.ceil(self.body_budget_deg * TICKS_PER_DEG):
                    raise SessionError(f'Body session budget exceeds {self.body_budget_deg:g} degrees')
                allowance = math.ceil(
                    self.body_speed_deg_s * TICKS_PER_DEG * min(dt, .05)) + 1
                if reason == 'body_move' and abs(value - self.goals[name]) > allowance:
                    raise SessionError(
                        f'Body command exceeds {self.body_speed_deg_s:g} degree/s slew allowance')
            if name == 'gripper' and reason != 'engage_seed':
                if reason == 'gripper_open':
                    in_range = cal.range_min <= value <= self.open_raw and value >= self.grip_goal
                else:
                    in_range = max(2187, cal.range_min) <= value <= self.open_raw
                if not in_range:
                    raise SessionError('Gripper goal outside this station/session range')
                if abs(value - self.grip_goal) > 8 or self.clock() - self.last_gripper_write < .149:
                    raise SessionError('Gripper step/rate exceeds 8 raw per 150ms')
        self.guard.expected_goals = {self.cal[n].id: v for n, v in values.items()}
        try:
            self.bus.sync_write('Goal_Position', values, normalize=False)
            self.goals.update(values)
            if 'gripper' in values:
                self.grip_goal = values['gripper']
                self.last_gripper_write = self.clock()
            self.record('goal_written', {'reason': reason, 'raw': values})
        except Exception as exc:
            self.hard_fault(f'Goal write unconfirmed: {exc}')
            raise
        finally:
            self.guard.expected_goals = {}

    def torque(self, value):
        if value == 1:
            self.ensure_healthy()
            self.armed = True  # Partial enable failures must remain HOLDING_UNKNOWN.
            self.torque_may_be_enabled = True
        self.guard.expected_torque = {self.cal[n].id: value for n in JOINTS}
        try:
            for name in JOINTS:
                self.bus.write('Torque_Enable', name, value, normalize=False)
            readback = self.bus.sync_read('Torque_Enable', normalize=False)
            if set(readback) != set(JOINTS) or any(v != value for v in readback.values()):
                raise SessionError('Six-axis torque readback mismatch')
            if self.actual:
                self.actual['torque'] = dict(readback)
            self.armed = bool(value)
            self.torque_may_be_enabled = bool(value)
            self.record('torque_verified', {'value': value, 'raw': readback})
        except Exception as exc:
            self.hard_fault(f'Torque result unknown: {exc}')
            raise
        finally:
            self.guard.expected_torque = {}

    def pause_body(self, reason, *, retain_existing_goals=False):
        self.pause_reason = str(reason)
        if reason == 'Explicit operator pause':
            self.resumable_body_state = None
        action = self.active
        self.active = None
        if self.fault or self.guard.hard_fault:
            self.state = 'FAULT_READONLY'
            raise SessionError('Protection/read fault remains latched; pause cannot rewrite a goal or clear the state')
        if self.pause_hold_used:
            self.state = 'PAUSED_HOLD'
            return
        self.read()
        self.ensure_healthy()
        if retain_existing_goals:
            readback = self.actual.get('goal_raw', {})
            if (set(readback) != set(JOINTS) or set(self.goals) != set(JOINTS) or
                    any(readback[n] != self.goals[n] for n in JOINTS)):
                self.hard_fault('Existing goal readback changed during stable endpoint pause; no goals rewritten')
                raise SessionError(self.fault)
        self.pause_hold_used = True
        self.pause_strategy = 'retain_existing_goals' if retain_existing_goals else 'reset_body_goals_to_actual'
        # Stable strict-endpoint pauses cancel only the queued path. Resetting
        # goals to measured positions removed the existing load offset and
        # caused a measured drop in strict-06; retain verified goals instead.
        # Other legacy cancellation paths retain their previous semantics.
        if self.armed and not retain_existing_goals:
            self.write_goals({n: int(self.actual['raw'][n]) for n in BODY}, 'body_pause_hold')
        self.state = 'PAUSED_HOLD'
        # Only a confirmed body cancellation can resume. Gripper contact stops,
        # explicit operator pauses and hardware faults are not automatic retries.
        self.resumable_body_state = (
            action['final_state'] if action and action.get('kind') == 'body'
            and reason != 'Explicit operator pause' else None)
        self.record('paused_hold', {'reason': reason, 'gripper_goal_unchanged': self.grip_goal,
                                   'strategy': self.pause_strategy,
                                   'existing_goals_readback_verified': retain_existing_goals,
                                   'physical_pose_hold_verified': False})

    def orientation(self, q):
        self.arm.fk(q)
        return self.arm.kin_data.site_xmat[self.arm.site].reshape(3, 3).copy()

    def plan_lift(self, millimetres):
        if not isinstance(millimetres, (int, float)) or isinstance(millimetres, bool) or not math.isfinite(millimetres) or not 0 < millimetres <= 5:
            raise SessionError('Lift must be within (0,5] mm')
        if not self.first_lift_done and millimetres > 2:
            raise SessionError('First supervised lift is limited to 1–2 mm')
        seed = self.validate_pose(self.actual['raw'])
        origin = self.grasp_start_q if self.grasp_start_q is not None else self.body_start_q
        start_xyz = self.arm.fk(origin)
        current_xyz = self.arm.fk(seed)
        current_height = (current_xyz[2] - start_xyz[2]) * 1000
        if millimetres <= current_height + .1:
            raise SessionError('Lift height must increase from current height; use return_start to lower')
        reference_rotation = self.orientation(origin)
        points, evidence = [], []
        heights = list(np.arange(current_height + 1, millimetres, 1)) + [float(millimetres)]
        for height in heights:
            xyz = start_xyz + np.array([0, 0, height / 1000])
            q, error, ok = self.arm.ik(xyz, seed)
            q[5] = seed[5]
            if not ok or error > .0002 or np.any(q < self.arm.limits[:, 0]) or np.any(q > self.arm.limits[:, 1]):
                raise SessionError('An IK waypoint failed model/calibration limits')
            delta = np.abs(np.rad2deg(q[:5] - self.body_start_q[:5]))
            rotation = self.orientation(q)
            angle = math.degrees(math.acos(float(np.clip((np.trace(reference_rotation.T @ rotation) - 1) / 2, -1, 1))))
            if np.max(delta) > self.body_budget_deg or angle > 5:
                raise SessionError('IK waypoint exceeds session joint/orientation budget')
            points.append(q.copy())
            evidence.append({'height_mm': height, 'residual_m': error, 'body_delta_deg': delta.tolist(), 'orientation_delta_deg': angle})
            seed = q
        self.record('lift_plan_validated', evidence)
        return points

    def plan_relative(self, dx_mm, dy_mm, dz_mm):
        values = (dx_mm, dy_mm, dz_mm)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or
               not math.isfinite(v) for v in values):
            raise SessionError('Relative XYZ needs three finite millimetre values')
        delta_mm = np.asarray(values, dtype=float)
        distance = float(np.linalg.norm(delta_mm))
        if not 0 < distance <= 50.0:
            raise SessionError('Each relative Cartesian step must be within (0,50] mm')
        seed = self.validate_pose(self.actual['raw'])
        start_xyz = self.arm.fk(seed)
        reference_rotation = self.orientation(seed)
        session_rotation = self.orientation(self.body_start_q)
        points, evidence = [], []
        # Real SO-101 joints showed a sizeable static-friction deadband: 1 mm
        # stop-and-settle targets are less repeatable than coarser motion.  Keep
        # the Cartesian path continuous but expose goals at roughly 5 mm
        # intervals, while the joint controller still slew-limits every write.
        waypoint_count = max(1, math.ceil(distance / 5.0))
        for index in range(1, waypoint_count + 1):
            alpha = min(1.0, index / waypoint_count)
            xyz = start_xyz + alpha * delta_mm / 1000
            q, error, ok = self.arm.ik(xyz, seed)
            q[5] = seed[5]
            if not ok or error > .0002 or np.any(q < self.arm.limits[:, 0]) or np.any(q > self.arm.limits[:, 1]):
                raise SessionError('A relative IK waypoint failed model/calibration limits')
            body_delta = np.abs(np.rad2deg(q[:5] - self.body_start_q[:5]))
            rotation = self.orientation(q)
            angle = math.degrees(math.acos(float(np.clip(
                (np.trace(reference_rotation.T @ rotation) - 1) / 2, -1, 1))))
            session_angle = math.degrees(math.acos(float(np.clip(
                (np.trace(session_rotation.T @ rotation) - 1) / 2, -1, 1))))
            if np.max(body_delta) > self.body_budget_deg or angle > 10 or session_angle > 10:
                raise SessionError('Relative waypoint exceeds session joint/orientation budget')
            points.append(q.copy())
            evidence.append({'fraction': alpha, 'residual_m': error,
                             'body_delta_deg': body_delta.tolist(),
                             'orientation_delta_deg': angle,
                             'session_orientation_delta_deg': session_angle})
            seed = q
        self.record('relative_plan_validated', {'delta_mm': delta_mm.tolist(),
                                                'waypoints': evidence,
                                                'collision_sensor': False})
        return points

    def start_body(self, points, final_state, static_bias_raw=None, *,
                   strict_endpoint_mm=None, strict_horizontal_z_mm=None,
                   speed_scale=1.0):
        for name, value in (('strict_endpoint_mm', strict_endpoint_mm),
                            ('strict_horizontal_z_mm', strict_horizontal_z_mm)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                      or not math.isfinite(value) or value <= 0):
                raise SessionError(f'{name} must be a positive finite millimetre tolerance')
        if (isinstance(speed_scale, bool) or
                not isinstance(speed_scale, (int, float)) or
                not math.isfinite(speed_scale) or
                not 1.0 <= float(speed_scale) <= MAX_BODY_SPEED_SCALE):
            raise SessionError(
                f'speed_scale must be finite in 1..{MAX_BODY_SPEED_SCALE:g}')
        if static_bias_raw is not None and self.static_compensation_blocked:
            raise SessionError('Static compensation blocked after a measured nonresponding joint; no accumulated retry')
        q = self.q_from_raw(self.actual['raw'])
        # The servo may be elastically offset from its existing hold goal.
        # Slew from the goal that is already on the device, otherwise that old
        # tracking gap would be misclassified as a newly commanded jump.
        command_raw = dict(self.actual['raw'])
        command_raw.update({name: self.goals[name] for name in BODY})
        command_q = self.q_from_raw(command_raw)
        self.body_speed_deg_s = BASE_BODY_SPEED_DEG_S * float(speed_scale)
        controller = RealController(self.arm, q,
                                    speed=self.body_speed_deg_s,
                                    max_speed=self.body_speed_deg_s,
                                    tracking_limit=8,
                                    stall_error=6, timeout=3.0)
        controller.command[:5] = command_q[:5]
        physical_points = [np.asarray(point, dtype=float).copy() for point in points]
        command_points = [point.copy() for point in physical_points]
        if static_bias_raw is not None:
            if set(static_bias_raw) != set(BODY):
                raise SessionError('Static compensation requires all five body biases')
            if any(abs(static_bias_raw[name]) > self.body_tracking_limit_deg * TICKS_PER_DEG
                   for name in BODY):
                raise SessionError('Static compensation exceeds the measured tracking bound')
            bias_rad = np.array([math.radians(static_bias_raw[name] / TICKS_PER_DEG)
                                 for name in BODY])
            for point in command_points:
                point[:5] -= bias_rad
                raw = self.raw_from_q(point)
                if any(not self.cal[name].range_min <= raw[name] <= self.cal[name].range_max
                       for name in BODY):
                    raise SessionError('Compensated body command leaves calibration')
            self.record('static_tracking_compensation', {
                'bias_raw_actual_minus_goal': dict(static_bias_raw),
                'bias_deg': {name: static_bias_raw[name] / TICKS_PER_DEG for name in BODY},
                'method': 'command target = desired physical joint target - measured static bias'})
        self.controller = controller
        self.active = {'kind': 'body', 'points': [p.tolist() for p in command_points],
                       'physical_points': [p.tolist() for p in physical_points], 'index': 0,
                       'final_state': final_state, 'settle_since': None, 'started': self.clock(),
                       'strict_endpoint_mm': strict_endpoint_mm,
                       'strict_horizontal_z_mm': strict_horizontal_z_mm,
                       'speed_scale': float(speed_scale),
                       'speed_deg_s': self.body_speed_deg_s,
                       'measured_stable_since': None, 'measured_stable_raw': None,
                       'waypoint_start_raw': {n: self.actual['raw'][n] for n in BODY},
                       'waypoint_start_goals': {n: self.goals[n] for n in BODY},
                       # Ten 5 mm waypoints can legitimately need more than the
                       # old fixed 40 s under payload and static friction.
                       'timeout_s': max(40.0, 7.0 * len(command_points))}
        self.pause_hold_used = False
        self.pause_reason = None
        self.pause_strategy = None
        self.controller.goal = command_points[0].copy()
        self.state = 'BODY_MOVING'
        self.last_step = self.clock()

    def strict_waypoint_ready(self, action, q, now):
        """Check encoder settling separately from command-ramp completion.

        The 0.3 s window preserves the existing settle duration. Its one-tick
        position band is encoder quantization, not physical millimetre accuracy.
        One second bounds waiting; no additional goal or compensation is sent.
        """
        desired = self.arm.fk(np.asarray(action['physical_points'][action['index']]))
        actual = self.arm.fk(q)
        error_mm = float(np.linalg.norm(actual - desired) * 1000)
        z_error_mm = float(abs(actual[2] - desired[2]) * 1000)
        raw = {n: self.actual['raw'][n] for n in BODY}
        reference = action['measured_stable_raw']
        if reference is None or any(abs(raw[n] - reference[n]) > 1 for n in BODY):
            action['measured_stable_raw'] = dict(raw)
            action['measured_stable_since'] = now
        stable_s = now - action['measured_stable_since']
        waited_s = now - action['settle_since']
        endpoint_ok = action['strict_endpoint_mm'] is None or error_mm <= action['strict_endpoint_mm']
        z_ok = action['strict_horizontal_z_mm'] is None or z_error_mm <= action['strict_horizontal_z_mm']
        reached = endpoint_ok and z_ok and stable_s >= .3
        if not reached and waited_s < 1.0:
            return False
        # Reuse the course controller's existing minimum-progress criterion;
        # identify missing joint response without inventing another torque limit.
        goal = self.raw_from_q(self.controller.goal)
        nonresponding = []
        for i, name in enumerate(BODY):
            demanded = goal[name] - action['waypoint_start_goals'][name]
            minimum = math.degrees(self.controller.minimum_progress[i]) * TICKS_PER_DEG
            progress = (raw[name] - action['waypoint_start_raw'][name]) * np.sign(demanded)
            if abs(demanded) >= minimum and progress < minimum:
                nonresponding.append(name)
        initial_q = self.q_from_raw({**self.actual['raw'], **action['waypoint_start_raw']})
        initial_q[5] = q[5]
        actual_delta_mm = (actual - self.arm.fk(initial_q)) * 1000
        evidence = {'index': action['index'], 'encoder_endpoint_reached': reached,
                    'command_ramp_complete': True,
                    'encoder_endpoint_within_tolerance': endpoint_ok and z_ok,
                    'encoder_position_changed': any(abs(raw[n] - action['waypoint_start_raw'][n]) > 1 for n in BODY),
                    'actual_fk_delta_mm': actual_delta_mm.tolist(),
                    'endpoint_meaning': 'Within configured encoder-FK tolerance; not proof of motion or independent physical validation',
                    'desired_physical_fk_error_mm': error_mm, 'z_error_mm': z_error_mm,
                    'strict_endpoint_mm': action['strict_endpoint_mm'],
                    'strict_horizontal_z_mm': action['strict_horizontal_z_mm'],
                    'measured_stable_s': stable_s, 'waited_after_ramp_s': waited_s,
                    'nonresponding_joints': nonresponding,
                    'independent_physical_measurement': False}
        self.last_endpoint_evidence = evidence
        self.record('measured_waypoint_check', evidence)
        if not reached:
            if nonresponding:
                self.static_compensation_blocked = True
            self.pause_body(f'Measured waypoint not reached: FK error {error_mm:.3f} mm, '
                            f'Z error {z_error_mm:.3f} mm; nonresponding joints {nonresponding}',
                            retain_existing_goals=stable_s >= .3)
        return reached

    def plan_return(self):
        current = self.validate_pose(self.actual['raw'])
        target = self.body_start_q.copy()
        target[5] = current[5]
        low = {n: min(min(p[n] for p in self.body_history), self.actual['raw'][n]) - 3 for n in BODY}
        high = {n: max(max(p[n] for p in self.body_history), self.actual['raw'][n]) + 3 for n in BODY}
        start_z, floor_z = self.arm.fk(current)[2], self.arm.fk(target)[2]
        previous_z = start_z
        reference_rotation = self.orientation(target)
        for alpha in np.linspace(0, 1, 21):
            q = current + alpha * (target - current)
            raw = self.raw_from_q(q)
            z = self.arm.fk(q)[2]
            rotation = self.orientation(q)
            angle = math.degrees(math.acos(float(np.clip((np.trace(reference_rotation.T @ rotation) - 1) / 2, -1, 1))))
            if np.any(q < self.arm.limits[:, 0]) or np.any(q > self.arm.limits[:, 1]):
                raise SessionError('Return interpolation leaves model/calibration limits')
            if any(not low[n] <= raw[n] <= high[n] or
                   abs(raw[n] - self.body_start[n]) > math.ceil(self.body_budget_deg*TICKS_PER_DEG)
                   for n in BODY):
                raise SessionError('Return interpolation leaves the recorded joint corridor/session budget')
            if z > start_z + .0002 or z < floor_z - .0002 or z > previous_z + .0002 or angle > 5:
                raise SessionError('Return would rise, undershoot the initial height, or exceed orientation budget')
            previous_z = z
        self.record('return_plan_validated', {'method': 'current measured pose to original start',
                                              'start_model_z_m': start_z, 'end_model_z_m': floor_z,
                                              'validation_samples': 21, 'physical_path_verified': False})
        return [current + alpha * (target - current) for alpha in (.25, .5, .75, 1)]

    def command(self, request):
        request_id = request.get('id')
        if not isinstance(request_id, str) or not request_id.strip() or len(request_id) > 160:
            raise SessionError('Every request needs a nonempty bounded id')
        encoded = json.dumps(request, sort_keys=True, separators=(',', ':'),
                             ensure_ascii=False).encode('utf-8')
        digest = hashlib.sha256(encoded).hexdigest()
        old = self.receipts.get(request_id)
        if old is not None:
            if old['request_sha256'] != digest:
                raise SessionError('A request id cannot be reused for different content')
            self.record('command_replay', {'id': request_id,
                                           'request_sha256': digest})
            return deepcopy(old['result'])
        result = self._command_once(request)
        self.receipts[request_id] = {'request_sha256': digest,
                                     'result': deepcopy(result)}
        return result

    def _command_once(self, request):
        op = request.get('op')
        self.record('command', request)
        if op == 'exit':
            self.active = None
            self.state = 'HOLDING_UNKNOWN' if self.armed or self.torque_may_be_enabled else 'EXITING'
            result = self.public()
            self.record('command_result', result)
            return result
        self.connect()
        if op == 'observe':
            self.read()
        elif op == 'pause':
            self.pause_body('Explicit operator pause')
        elif op == 'support_release':
            if request.get('supported') is not True:
                raise SessionError('Explicit supported=true is required to release torque')
            self.active = None
            self.torque(0)
            self.state = 'RELEASED'
        else:
            self.read()
            self.ensure_healthy()
            if op == 'resume_known_hold':
                if (not self.armed or self.active or self.state != 'PAUSED_HOLD'
                        or self.resumable_body_state not in
                        ('ENGAGED_HOLD', 'OPEN_HOLD', 'GRIP_HOLD', 'LIFTED_HOLD')):
                    raise SessionError('No known body cancellation is available to resume')
                if any(abs(self.actual['raw'][n] - self.goals[n]) >
                       self.body_tracking_limit_deg * TICKS_PER_DEG for n in BODY):
                    raise SessionError('Body has not settled after cancellation')
                self.state = self.resumable_body_state
                self.resumable_body_state = None
                self.pause_hold_used = False
                self.record('known_body_hold_resumed', {'state': self.state,
                    'goal_writes': False, 'gripper_goal_unchanged': self.grip_goal})
            elif op == 'adopt_hold':
                if self.armed or self.active:
                    raise SessionError('adopt_hold is only available before this process owns an active hold')
                expected = request.get('expected_goals')
                if not isinstance(expected, dict) or set(expected) != set(JOINTS) or any(isinstance(v, bool) or not isinstance(v, int) for v in expected.values()):
                    raise SessionError('expected_goals must contain exactly six integer raw goals')
                if any(self.actual['torque'][n] != 1 for n in JOINTS):
                    raise SessionError('Read-only adoption requires all six Torque_Enable values equal 1')
                q = self.validate_pose(self.actual['raw'])
                live_goals = self.bus.sync_read('Goal_Position', normalize=False)
                if set(live_goals) != set(JOINTS) or any(live_goals[n] != expected[n] for n in JOINTS):
                    raise SessionError(f'Existing six-axis goals do not match expected_goals: {live_goals}')
                if any(not self.cal[n].range_min <= live_goals[n] <= self.cal[n].range_max for n in JOINTS):
                    raise SessionError('Existing goals are outside the matching calibration')
                opening = request.get('open_raw')
                if isinstance(opening, bool) or not isinstance(opening, int) or not self.cal['gripper'].range_min <= opening <= self.cal['gripper'].range_max or opening < live_goals['gripper']:
                    raise SessionError('open_raw must be a calibrated integer opening >= existing gripper goal')
                # Observe again after the goal read: do not adopt on stale status/torque.
                self.read()
                self.ensure_healthy()
                if any(self.actual['torque'][n] != 1 for n in JOINTS):
                    raise SessionError('Torque changed during read-only adoption')
                q = self.validate_pose(self.actual['raw'])
                self.armed = True
                self.torque_may_be_enabled = True
                self.goals = {n: int(live_goals[n]) for n in JOINTS}
                self.body_start = {n: int(self.actual['raw'][n]) for n in BODY}
                self.body_start_q = q.copy()
                self.body_history = [dict(self.body_start)]
                self.open_raw = opening
                self.grip_goal = self.goals['gripper']
                self.grip_evidence = False
                self.pause_hold_used = False
                self.adoption_observe_only = True
                self.state = 'ENGAGED_HOLD'
                self.record('read_only_adopted', {'actual_raw': self.actual['raw'], 'expected_goals': expected,
                                                 'open_raw': opening, 'writes_or_enable_sent': False})
            elif op == 'engage_hold':
                if self.armed:
                    return self.public()
                q = self.validate_pose(self.actual['raw'])
                if any(self.actual['torque'].values()):
                    raise SessionError('All six motor torques must initially be off')
                mode = self.bus.sync_read('Operating_Mode', normalize=False)
                if set(mode) != set(JOINTS) or any(mode.values()):
                    raise SessionError('Position mode required; session does not reconfigure motors')
                seed = {n: int(self.actual['raw'][n]) for n in JOINTS}
                self.write_goals(seed, 'engage_seed')
                goals = self.bus.sync_read('Goal_Position', normalize=False)
                self.read()
                if set(goals) != set(JOINTS) or any(goals[n] != seed[n] or abs(self.actual['raw'][n] - seed[n]) > 5 for n in JOINTS):
                    raise SessionError('Initial pose/goal changed before torque enable; keep support')
                self.body_start = {n: seed[n] for n in BODY}
                self.body_start_q = q.copy()
                self.body_history = [dict(self.body_start)]
                requested_open = request.get('open_raw', seed['gripper'])
                if (isinstance(requested_open, bool) or
                        not isinstance(requested_open, int) or
                        not seed['gripper'] <= requested_open <= self.cal['gripper'].range_max):
                    raise SessionError(
                        'engage_hold open_raw must be a calibrated integer >= current gripper position')
                self.open_raw = requested_open
                self.grip_goal = self.open_raw
                # Torque is enabled against the measured seed.  The wider
                # opening is reached only by a later explicit open command.
                self.grip_goal = seed['gripper']
                self.torque(1)
                self.state = 'ENGAGED_HOLD'
            elif op == 'close_gripper':
                if self.arm_only_ignore_gripper_status:
                    raise SessionError('Arm-only isolation mode never writes gripper goals')
                if not self.armed or self.active or self.state not in ('ENGAGED_HOLD', 'OPEN_HOLD'):
                    raise SessionError('Gripper closing requires an idle open/engaged hold')
                maximum = request.get('max_raw', 600)
                if isinstance(maximum, bool) or not isinstance(maximum, int) or not 0 < maximum <= 600:
                    raise SessionError('max_raw must be an integer in 1..600')
                self.active = {
                    'kind': 'closing',
                    'floor': max(2187, self.cal['gripper'].range_min,
                                 self.open_raw - maximum),
                    'contact_since': None,
                }
                self.grip_evidence = False
                self.grip_contact_goal = None
                self.grasp_start_q = self.validate_pose(self.actual['raw']).copy()
                self.adoption_observe_only = False
                self.state = 'CLOSING'
            elif op == 'tighten_grip':
                if self.arm_only_ignore_gripper_status:
                    raise SessionError('Arm-only isolation mode never writes gripper goals')
                if (not self.armed or self.active or self.state != 'GRIP_HOLD' or
                        not self.grip_evidence):
                    raise SessionError('Bounded tightening requires an idle verified GRIP_HOLD')
                amount = request.get('amount_raw')
                if (isinstance(amount, bool) or not isinstance(amount, int) or
                        not 1 <= amount <= 18):
                    raise SessionError('amount_raw must be an integer in 1..18')
                target = max(2187, self.cal['gripper'].range_min,
                             self.grip_goal - amount)
                if self.grip_contact_goal is None:
                    raise SessionError('Verified grip has no contact-goal baseline')
                if self.grip_contact_goal - target > 18:
                    raise SessionError('Cumulative bounded tightening exceeds 18 raw')
                if target >= self.grip_goal:
                    raise SessionError('No bounded tightening range remains')
                self.active = {'kind': 'tightening', 'target': target,
                               'start_goal': self.grip_goal}
                self.adoption_observe_only = False
                self.state = 'TIGHTENING'
                self.record('grip_tighten_started', {
                    'start_goal_raw': self.grip_goal,
                    'target_goal_raw': target,
                    'amount_raw': self.grip_goal-target,
                })
            elif op == 'move_relative':
                if not self.armed or self.active or self.state not in ('ENGAGED_HOLD', 'OPEN_HOLD',
                                                                       'GRIP_HOLD', 'LIFTED_HOLD'):
                    raise SessionError('Relative movement requires an idle known holding state')
                if request.get('path_reviewed') is not True:
                    raise SessionError('Relative movement requires path_reviewed=true')
                dz = request.get('dz_mm', 0.0)
                if isinstance(dz, bool) or not isinstance(dz, (int, float)):
                    raise SessionError('dz_mm must be numeric')
                if dz < 0 and request.get('visual_clearance_verified') is not True:
                    raise SessionError('Downward movement requires visual_clearance_verified=true')
                strict_endpoint = request.get('strict_endpoint_mm')
                strict_z = request.get('strict_horizontal_z_mm')
                speed_scale = request.get('speed_scale', 1.0)
                if (isinstance(speed_scale, bool) or
                        not isinstance(speed_scale, (int, float)) or
                        not math.isfinite(speed_scale) or
                        not 1.0 <= float(speed_scale) <= MAX_BODY_SPEED_SCALE):
                    raise SessionError(
                        f'speed_scale must be finite in 1..{MAX_BODY_SPEED_SCALE:g}')
                for name, value in (('strict_endpoint_mm', strict_endpoint),
                                    ('strict_horizontal_z_mm', strict_z)):
                    if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                              or not math.isfinite(value) or value <= 0):
                        raise SessionError(f'{name} must be a positive finite millimetre tolerance')
                if request.get('compensate_static_error') is True and self.static_compensation_blocked:
                    raise SessionError('Static compensation blocked after a measured nonresponding joint; no accumulated retry')
                points = self.plan_relative(request.get('dx_mm', 0.0),
                                            request.get('dy_mm', 0.0), dz)
                # Adoption is read-only until the first explicit body command.
                # From this point the bridge owns only the five arm goals; the
                # gripper goal remains exactly the already-held value.
                self.adoption_observe_only = False
                bias = None
                if request.get('compensate_static_error') is True:
                    bias = {name: int(self.actual['raw'][name] - self.goals[name])
                            for name in BODY}
                horizontal = dz == 0 and (request.get('dx_mm', 0.0) != 0 or request.get('dy_mm', 0.0) != 0)
                self.start_body(points, self.state, static_bias_raw=bias,
                                strict_endpoint_mm=strict_endpoint,
                                strict_horizontal_z_mm=strict_z if horizontal else None,
                                speed_scale=float(speed_scale))
            elif op == 'recover_known_body_hold':
                if not self.armed or self.active or self.state != 'ENGAGED_HOLD':
                    raise SessionError('Known-hold recovery requires idle ENGAGED_HOLD')
                if request.get('path_reviewed') is not True or request.get('known_safe_reference') is not True:
                    raise SessionError('Known-hold recovery requires reviewed prior-pose evidence')
                target = request.get('target_goals')
                if (not isinstance(target, dict) or set(target) != set(BODY) or
                        any(isinstance(v, bool) or not isinstance(v, int) for v in target.values())):
                    raise SessionError('target_goals must contain exactly five integer body goals')
                if any(not self.cal[name].range_min <= target[name] <= self.cal[name].range_max
                       for name in BODY):
                    raise SessionError('Recovery target leaves calibration')
                if any(abs(target[name] - self.goals[name]) > math.ceil(10 * TICKS_PER_DEG)
                       for name in BODY):
                    raise SessionError('Recovery target exceeds 10 degrees from the current held goal')
                raw = dict(self.actual['raw'])
                raw.update(target)
                target_q = self.validate_pose(raw)
                # Validate the physical recovery from fresh encoder feedback.
                # A loaded joint's existing hold goal can sit a few raw ticks
                # beyond the model intersection while the measured arm is
                # still valid.  Treating that stale command as the physical
                # path origin made an inward recovery impossible by
                # construction.  Goal writes remain bounded by the ordinary
                # controller slew and the 10-degree recovery request limit.
                current_q = self.validate_pose(self.actual['raw'])
                for alpha in np.linspace(0, 1, 21):
                    q = current_q + alpha * (target_q - current_q)
                    if np.any(q < self.arm.limits[:, 0]) or np.any(q > self.arm.limits[:, 1]):
                        raise SessionError('Recovery interpolation leaves model/calibration limits')
                self.adoption_observe_only = False
                self.record('known_hold_recovery_validated', {
                    'target_goals': target, 'samples': 21,
                    'gripper_goal_unchanged': self.grip_goal,
                    'interpolation_start': 'fresh_encoder_feedback',
                    'physical_path_source': request.get('reference')})
                self.start_body([target_q], 'ENGAGED_HOLD')
            elif op == 'lift':
                if not self.armed or self.active or self.state not in ('GRIP_HOLD', 'LIFTED_HOLD') or not self.grip_evidence:
                    raise SessionError('Lift requires settled grip evidence and no active operation')
                self.start_body(self.plan_lift(request.get('mm', 1)), 'LIFTED_HOLD')
            elif op == 'return_start':
                if not self.armed or self.active or not self.body_history:
                    raise SessionError('No idle recorded body path to return')
                points = self.plan_return()
                if points:
                    self.start_body(points, 'RETURNED_HOLD')
                else:
                    self.state = 'RETURNED_HOLD'
            elif op == 'open_gripper':
                if self.arm_only_ignore_gripper_status:
                    raise SessionError('Arm-only isolation mode never writes gripper goals')
                if request.get('supported_object') is not True:
                    raise SessionError('Explicit supported_object=true is required before opening')
                if not self.armed or self.active:
                    raise SessionError('Opening requires idle holding state')
                self.active = {'kind': 'opening'}
                self.adoption_observe_only = False
                self.state = 'OPENING'
            else:
                raise SessionError(f'Unknown command {op!r}')
        result = self.public()
        self.record('command_result', result)
        return result

    def tick(self):
        if not self.bus.port_handler.is_open:
            return
        now = self.clock()
        if self.active is None and now - self.last_poll < .5:
            return
        try:
            self.read()
            if self.fault or not self.armed:
                return
            self.ensure_healthy()
            if self.adoption_observe_only:
                return  # Handover and its idle monitoring are strictly read-only.
            action = self.active
            # Monitor the body even when only the gripper is active or idle.
            if any(abs(self.actual['raw'][n] - self.goals[n]) >
                   self.body_tracking_limit_deg * TICKS_PER_DEG for n in BODY):
                if self.pause_hold_used:
                    self.hard_fault('Continued body drift after the single cancellation hold; no repeated goal resets')
                else:
                    self.pause_body(f'Body following error above {self.body_tracking_limit_deg:g} degrees')
                return
            if action is None:
                return
            kind = action['kind']
            if kind == 'closing':
                lag = self.actual['raw']['gripper'] - self.grip_goal
                candidate = max(action['floor'], self.grip_goal - 8)
                if abs(lag) > 24:
                    self.active, self.state = None, 'PAUSED_HOLD'
                    self.record('grip_paused', {'lag_raw': lag, 'goal_unchanged': self.grip_goal})
                elif lag > 12:
                    if action['contact_since'] is None:
                        action['contact_since'] = now
                    elif now - action['contact_since'] >= .3:
                        self.grip_evidence = True
                        self.grip_contact_goal = self.grip_goal
                        self.active, self.state = None, 'GRIP_HOLD'
                        self.record('grip_hold', {'lag_raw': lag, 'goal_raw': self.grip_goal,
                                                  'note': 'Encoder lag is only contact evidence; camera/operator must confirm object capture'})
                else:
                    # A short servo following lag is not contact. Any recovery
                    # to <=12 resets the 300ms continuous-contact requirement.
                    action['contact_since'] = None
                    # Ordinary empty-gripper stiction can leave 10--12 raw
                    # ticks of lag.  It is not contact.  If the normal 8-tick
                    # step would exceed the 16-tick write guard, shorten only
                    # this step so closing can continue without a large jump.
                    safe_candidate = max(
                        candidate, self.actual['raw']['gripper'] - 16)
                    if safe_candidate == self.grip_goal and candidate == self.grip_goal:
                        self.active, self.state = None, 'PAUSED_HOLD'
                        self.record('grip_paused', {'reason': 'Closing budget reached without contact evidence'})
                    elif (safe_candidate < self.grip_goal and
                          now - self.last_gripper_write >= .15):
                        self.write_goals({'gripper': safe_candidate}, 'gripper_close')
                        self.record('grip_adaptive_step', {
                            'goal_raw': safe_candidate,
                            'desired_goal_raw': candidate,
                            'predicted_lag_raw':
                                self.actual['raw']['gripper'] - safe_candidate,
                        })
            elif kind == 'tightening':
                lag = self.actual['raw']['gripper'] - self.grip_goal
                if abs(lag) > 28:
                    self.active, self.state = None, 'PAUSED_HOLD'
                    self.record('grip_paused', {
                        'reason': 'Bounded tightening exceeded 28 raw following lag',
                        'lag_raw': lag, 'goal_unchanged': self.grip_goal})
                elif self.grip_goal <= action['target']:
                    self.active, self.state = None, 'GRIP_HOLD'
                    self.record('grip_tighten_completed', {
                        'start_goal_raw': action['start_goal'],
                        'goal_raw': self.grip_goal,
                        'actual_raw': self.actual['raw']['gripper'],
                        'lag_raw': lag,
                    })
                elif now - self.last_gripper_write >= .15:
                    candidate = max(action['target'], self.grip_goal - 3)
                    if self.actual['raw']['gripper'] - candidate > 28:
                        self.active, self.state = None, 'PAUSED_HOLD'
                        self.record('grip_paused', {
                            'reason': 'Next tightening step exceeds 28 raw following lag',
                            'goal_unchanged': self.grip_goal})
                    else:
                        self.write_goals({'gripper': candidate}, 'gripper_tighten')
            elif kind == 'opening':
                if abs(self.actual['raw']['gripper'] - self.grip_goal) > 24:
                    self.active, self.state = None, 'PAUSED_HOLD'
                elif self.grip_goal >= self.open_raw and abs(self.actual['raw']['gripper'] - self.open_raw) <= 8:
                    self.active, self.state = None, 'OPEN_HOLD'
                elif now - self.last_gripper_write >= .15:
                    self.write_goals({'gripper': min(self.open_raw, self.grip_goal + 8)}, 'gripper_open')
            elif kind == 'body':
                q = self.validate_pose(self.actual['raw'])
                # Do not feed gripper contact lag into the body controller.
                q[5] = self.controller.command[5]
                self.controller.goal[5] = q[5]
                dt = min(max(now - self.last_step, 0), .05)
                self.controller.step(q, dt, now)
                targets = self.raw_from_q(self.controller.command)
                if any(targets[n] != self.goals[n] for n in BODY):
                    self.write_goals(targets, 'body_move', dt)
                    if targets != self.body_history[-1]:
                        self.body_history.append(dict(targets))
                goal = self.raw_from_q(self.controller.goal)
                ramp_done = all(abs(self.raw_from_q(self.controller.command)[n] - goal[n]) <= 1 for n in BODY)
                if ramp_done and action['settle_since'] is None:
                    action['settle_since'] = now
                if not ramp_done:
                    action['settle_since'] = None
                    action['measured_stable_since'] = None
                    action['measured_stable_raw'] = None
                strict = action.get('strict_endpoint_mm') is not None or action.get('strict_horizontal_z_mm') is not None
                measured_ready = (not strict or
                                  (ramp_done and self.strict_waypoint_ready(action, q, now)))
                if (self.active is not None and measured_ready and
                        action['settle_since'] is not None and now - action['settle_since'] >= .3):
                    physical_goal = np.asarray(action['physical_points'][action['index']])
                    physical_error_mm = float(np.linalg.norm(
                        self.arm.fk(q) - self.arm.fk(physical_goal)) * 1000)
                    self.record('waypoint_observed', {'index': action['index'], 'command_ramp_complete': True,
                                                      'encoder_error_deg': {n: (goal[n]-self.actual['raw'][n])/TICKS_PER_DEG for n in BODY},
                                                      'desired_physical_fk_error_mm': physical_error_mm,
                                                      'physical_completion_verified': False})
                    action['index'] += 1
                    if action['index'] == len(action['points']):
                        self.state, self.active = action['final_state'], None
                        if self.state == 'LIFTED_HOLD':
                            self.first_lift_done = True
                        self.record('body_completed', {'state': self.state, 'actual_raw': self.actual['raw'],
                                                       'gripper_goal_unchanged': self.grip_goal})
                    else:
                        self.controller.goal = np.array(action['points'][action['index']])
                        action['settle_since'] = None
                        action['measured_stable_since'] = None
                        action['measured_stable_raw'] = None
                        action['waypoint_start_raw'] = {n: self.actual['raw'][n] for n in BODY}
                        action['waypoint_start_goals'] = {n: self.goals[n] for n in BODY}
                if self.active and now - action['started'] > action['timeout_s']:
                    self.pause_body('Body task timeout')
        except TrackingError as exc:
            if not self.fault:
                try:
                    self.pause_body(str(exc))
                except Exception as hold_error:
                    self.hard_fault(f'Soft-error hold could not be confirmed: {hold_error}')
        except Exception as exc:
            if not self.fault:
                self.hard_fault(f'Execution result unknown: {type(exc).__name__}: {exc}')
        finally:
            self.last_step = now

    def public(self):
        return {'state': self.state, 'armed': self.armed, 'fault': self.fault,
                'torque_may_be_enabled': self.torque_may_be_enabled or self.armed,
                'adoption_observe_only': self.adoption_observe_only,
                'arm_only_ignore_gripper_status': self.arm_only_ignore_gripper_status,
                'isolated_gripper_status_count': self.isolated_gripper_status_count,
                'recover_transient_gripper_status': self.recover_transient_gripper_status,
                'recovered_gripper_status_count': self.recovered_gripper_status_count,
                'recover_transient_voltage_status': self.recover_transient_voltage_status,
                'recovered_voltage_status_count': self.recovered_voltage_status_count,
                'actual': deepcopy(self.actual), 'goals_raw': dict(self.goals),
                'gripper_goal_raw': self.grip_goal, 'active': deepcopy(self.active),
                'pause_reason': self.pause_reason,
                'pause_strategy': self.pause_strategy,
                'last_endpoint_evidence': deepcopy(self.last_endpoint_evidence),
                'static_compensation_blocked': self.static_compensation_blocked,
                'fault_snapshot': deepcopy(self.fault_snapshot),
                'calibration_raw': {name: {'min': self.cal[name].range_min,
                                           'max': self.cal[name].range_max}
                                    for name in JOINTS},
                'measurement': 'Encoder feedback; FK/IK are model estimates, not external metrology'}

    def finish(self):
        self.active = None
        self.state = 'HOLDING_UNKNOWN' if self.armed or self.torque_may_be_enabled else 'CLOSED'
        try:
            self.record('process_exit', {'state': self.state, 'torque_zero_sent': False,
                                         'note': 'If the process/communications fail while enabled, physically support the arm; do not assume release.'})
        finally:
            # Never hold/rewrite goals or disable torque in finally.
            if self.bus.port_handler.is_open:
                self.bus.disconnect(disable_torque=False)
            self.stream.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    parser.add_argument('--id', required=True, dest='robot_id')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm-only-ignore-gripper-status', action='store_true',
                        help='Isolate gripper-only Status while allowing five-axis body moves; '
                             'all gripper goal commands remain forbidden')
    parser.add_argument('--recover-transient-gripper-status', action='store_true',
                        help='Accept only a single gripper voltage-bit event followed by two '
                             'all-clear samples at >=4.5 V; no write occurs during recovery')
    parser.add_argument('--recover-transient-voltage-status', action='store_true',
                        help='Accept one motor Status=1 voltage-bit event only after two fresh '
                             'all-clear samples and all six voltages >=4.5 V; no write occurs')
    args = parser.parse_args()
    if importlib.metadata.version('lerobot') != '0.6.1':
        raise SessionError('Audited LeRobot 0.6.1 required')
    with redirect_stdout(sys.stderr):
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
        robot = SO101Follower(SO101FollowerConfig(port=args.port, id=args.robot_id, use_degrees=True,
                                                disable_torque_on_disconnect=False, cameras={}))
        session = HoldSession(robot, ArmModel(), args.out,
                              arm_only_ignore_gripper_status=args.arm_only_ignore_gripper_status,
                              recover_transient_gripper_status=args.recover_transient_gripper_status,
                              recover_transient_voltage_status=args.recover_transient_voltage_status)
    commands = queue.Queue(maxsize=32)
    def reader():
        for line in sys.stdin:
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError('JSON object required')
            except Exception as exc:
                item = {'op': '_invalid', 'error': str(exc)}
            commands.put(item)
        commands.put(None)
    threading.Thread(target=reader, daemon=True).start()
    print(json.dumps({'event': 'ready', 'connected': False, 'port': args.port,
                      'calibration_id': args.robot_id}, ensure_ascii=False), flush=True)
    try:
        while True:
            try:
                request = commands.get(timeout=.05)
            except queue.Empty:
                request = {}
            if request is None:
                break
            if request:
                try:
                    with redirect_stdout(sys.stderr):
                        result = session.command(request)
                    reply = {'id': request.get('id'), 'ok': True, 'result': result}
                except Exception as exc:
                    reply = {'id': request.get('id'), 'ok': False, 'error': f'{type(exc).__name__}: {exc}', 'result': session.public()}
                    session.record('command_error', reply)
                print(json.dumps(reply, ensure_ascii=False), flush=True)
                if request.get('op') == 'exit':
                    break
            with redirect_stdout(sys.stderr):
                session.tick()
    finally:
        with redirect_stdout(sys.stderr):
            session.finish()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
