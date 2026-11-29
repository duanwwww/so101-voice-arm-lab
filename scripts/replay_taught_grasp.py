"""Staged fixed-point commissioning using the ORIGINAL course controller.

No IK, inferred camera coordinates, automatic startup or automatic torque release.
This is a supervised replay experiment, not the autonomous vision pipeline.
The default only checks the recorded path. --monitor opens a read-only waiting
session; a fresh command file is required for every stage including takeover.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from arm_lab.taught_path import load_taught_path
from arm_lab.wrist_features import measure_wrist_cube
from scripts.teach_so101 import CameraEvidence, prepare, save_json
from scripts.so101_readonly import calibration_dict, compare_calibration


class StageError(ValueError):
    pass


class RawReadError(RuntimeError):
    """A supplementary bus read failed or returned an incomplete response."""


# STS3215 registers confirmed by the six-axis control-diagnostic capture.
RAW_REGISTERS = ('Status', 'Goal_Position', 'Present_Position', 'Present_Voltage',
                 'Present_Load', 'Present_Current')
RAW_INTERVAL_S = 0.15


class TaughtReplay:
    """Task scheduling only: position conversion, servo ramp and status latch are course APIs."""

    def __init__(self, course, robot, arm, plan, cameras, folder):
        self.course, self.robot, self.arm, self.plan = course, robot, arm, plan
        self.cameras, self.folder = cameras, folder
        self.phase, self.generation = 'waiting_start', 0
        self.controller = None
        self.enabled = False
        self.running = True
        self.pending = []
        self.completed_phase = None
        self.last_error = None
        self.positions = None
        self.positions_sampled_at = None
        self.telemetry_error = None
        self.last_sent = None
        self.jaw_hold = None
        self.seen_commands = set()
        self.last_tick = time.monotonic()
        self.waypoint_started = self.last_tick
        self.last_state = 0.0
        self.trace = (folder / 'trace.jsonl').open('x', encoding='utf-8')
        self.contact_candidate = False
        self.reviewed_goals_raw = None
        self.raw_register_index = 0
        self.next_raw_read = 0.0
        self.closed_floor = float(plan['marker_positions']['grasp']['gripper'])
        self.opening = float(plan['marker_positions']['hover']['gripper'])

    def event(self, kind, **data):
        self.trace.write(json.dumps({'time': time.time(), 'phase': self.phase,
                                     'kind': kind, **data}, ensure_ascii=False) + '\n')
        self.trace.flush()

    def transition(self, phase):
        self.phase = phase
        self.generation += 1
        self.event('transition', generation=self.generation)
        self.publish()
        print(json.dumps({'phase': phase, 'generation': self.generation}, ensure_ascii=False), flush=True)

    def publish(self):
        value = {
            'phase': self.phase, 'generation': self.generation,
            'time': time.time(), 'enabled_by_this_session': self.enabled,
            'positions': self.positions, 'last_sent': self.last_sent,
            'positions_sampled_at': self.positions_sampled_at,
            'telemetry_error': self.telemetry_error,
            'queued_waypoints': len(self.pending), 'last_error': self.last_error,
            'contact_candidate': self.contact_candidate,
            'physical_grasp_verified': False,
            'task_success': False,
            'note': 'Encoder/contact candidates are not proof of grasp. Review saved camera evidence.',
        }
        try:
            save_json(self.folder / 'state.json', value)
            self.telemetry_error = None
        except OSError as exc:
            # On Windows a concurrent Get-Content/open reader can briefly deny
            # os.replace(). Telemetry must not terminate the servo/control owner.
            # Retry at the next 250 ms publication, without blocking motion here.
            message = f'{type(exc).__name__}: {exc}'
            if message != self.telemetry_error:
                print('STATE PUBLICATION DEFERRED: ' + message, flush=True)
            self.telemetry_error = message

    def read_positions(self):
        self.positions_sampled_at = None
        positions = self.robot.bus.sync_read('Present_Position', normalize=True)
        self.course.validate_calibrated_positions(positions, self.robot.calibration)
        self.positions = {k: float(v) for k, v in positions.items()}
        self.positions_sampled_at = time.time()
        return self.arm.from_observation({f'{n}.pos': v for n, v in positions.items()})

    def record_view(self, label):
        snap = self.cameras.snapshot()
        evidence = self.cameras.save_marker(self.folder, label, snap)
        save_json(self.folder / f'{label}-cameras.json', evidence)
        self.event('camera_evidence', label=label, evidence=evidence)

    def send(self, action, stage):
        self.course.send_action_checked(self.robot, action, stage)
        self.last_sent = dict(action)

    def raw_sample(self, reason, registers, *, post_fault=False):
        """Single bus owner; each read timestamps its own response. No device writes."""
        waypoint = self.arm.to_action(self.pending[0]) if self.pending else None
        for register in registers:
            started = time.time()
            try:
                raw = self.robot.bus.sync_read(register, normalize=False, num_retry=0)
                if set(raw) != set(self.course.JOINTS):
                    raise RuntimeError(f'Incomplete six-axis {register} response: {raw}')
            except Exception as exc:
                self.event('raw_register_error', reason=reason, register=register,
                           started_at=started, finished_at=time.time(), error=str(exc))
                if post_fault:
                    return
                raise RawReadError(f'Diagnostic {register} read failed: {exc}') from exc
            completed = time.time()
            alarm = register == 'Status' and any(raw.values()) and not post_fault
            if alarm:
                self.course.latch_motor_fault(self.robot, self.phase, raw,
                                              'Nonzero status in raw diagnostic observation')
            self.event('raw_register', reason=reason, register=register, values=raw,
                       started_at=started, finished_at=completed, last_sent=self.last_sent,
                       waypoint=waypoint)
            if alarm:
                raise self.course.MotorStatusFault(f'Raw diagnostic alarm: {raw}')

    def tracking_pause(self, reason):
        # Freeze advancement and capture the outstanding hardware goal before
        # pause() replaces body targets. A read fault keeps the original goal.
        self.event('tracking_pause_requested', reason=reason, last_sent=self.last_sent)
        try:
            self.raw_sample('before_tracking_hold', RAW_REGISTERS)
        except Exception as exc:
            self.fault(exc)
            return
        self.pause(reason)

    def fault(self, exc):
        previous_phase = self.phase
        self.pending.clear()
        self.last_error = f'{type(exc).__name__}: {exc}'
        original = self.course.latch_motor_fault(self.robot, self.phase, None, self.last_error)
        self.transition('fault_readonly')
        self.event('latched_fault', source_phase=previous_phase, original=original)
        if self.enabled and previous_phase != 'fault_readonly' and original.get('device_status_raw'):
            self.raw_sample('after_fault_latched', RAW_REGISTERS, post_fault=True)
        # Deliberately no new position target and no torque-disable command.

    def pause(self, reason):
        """Cancel the body backlog, retain a previously sent jaw target, keep torque."""
        had_pending = bool(self.pending)
        self.pending.clear()
        self.last_error = reason
        if self.enabled and had_pending:
            try:
                q = self.read_positions()
                self.course.check_real_posture(self.arm, q)
                action = self.arm.to_action(q)
                if self.last_sent is not None:
                    action['gripper.pos'] = self.last_sent['gripper.pos']
                self.send(action, 'pause_cancel_backlog')
                self.jaw_hold = action['gripper.pos']
            except Exception as exc:
                self.fault(exc)
                return
        self.transition('paused_hold')

    def check_descent_image(self, snapshot):
        wrist = snapshot.get('wrist')
        if wrist is None:
            raise StageError('Descent needs the current wrist frame')
        captured, scene, image, _ = wrist
        if (not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3
                or image.dtype != np.uint8 or list(image.shape[1::-1]) != scene.get('image_size')):
            raise StageError('Descent needs the full, unannotated wrist image')
        # The feature detector rejects clipped, ambiguous and unresolved top faces.
        # Its single eligible cube may coexist with small unrelated blue patches.
        visual = measure_wrist_cube(image)
        feature = visual['feature']
        matches = []
        if visual['status'] == 'features_detected' and feature is not None:
            u, v = feature['top_face_center_px']
            for obj in scene.get('objects', []):
                if obj.get('color') == 'blue' and obj.get('truncated') is False:
                    x, y, w, h = obj['box']
                    if x <= u < x+w and y <= v < y+h:
                        matches.append(obj['box'])
        age = time.monotonic() - captured
        usable = visual['candidate_count'] == 1 and len(matches) == 1 and 0 <= age <= 1.5
        self.event('descent_wrist_check', age_s=age, feature_status=visual['status'],
                   feature=feature, matching_boxes=matches, eligible_image=usable)
        if not usable:
            raise StageError(f'Descent needs one fresh, complete blue cube with a resolved top face '
                             f'(wrist={visual["status"]}, matches={len(matches)})')

    def queue_body(self, segment, completed):
        try:
            snapshot = self.cameras.snapshot()
        except ValueError as exc:
            if segment == 'endpoint_hover_to_grasp':
                raise StageError(str(exc)) from exc
            raise
        if segment.startswith('endpoint_') and self.plan.get('local_motion_review', {}).get('passed') is not True:
            raise StageError('Endpoint path needs a completed local geometry review')
        if segment == 'endpoint_hover_to_grasp':
            self.check_descent_image(snapshot)
        points = self.plan['segments'][segment]
        if self.positions is None:
            raise StageError('No current joint observation')
        actual = np.array([self.positions[n] for n in self.plan['body_joints']])
        if np.max(np.abs(actual - np.array(points[0]))) > 2.0:
            raise StageError('Current body position does not match this recorded segment start')
        self.pending = []
        for body in points[1:]:
            pos = dict(zip(self.plan['body_joints'], body))
            pos['gripper'] = self.jaw_hold
            self.pending.append(self.arm.from_observation({f'{n}.pos': v for n, v in pos.items()}))
        if not self.pending:
            raise StageError('Empty path')
        self.completed_phase = completed
        self.waypoint_started = time.monotonic()
        self.transition('moving_' + segment)

    def queue_jaw(self, value, completed):
        self.cameras.snapshot()
        self.read_positions()
        # Preserve the reached body command. Replacing it with lagging feedback
        # here would accumulate gravity sag each time the jaw is opened/closed.
        pos = {n: self.last_sent[f'{n}.pos'] for n in self.course.JOINTS}
        pos['gripper'] = float(value)
        self.pending = [self.arm.from_observation({f'{n}.pos': v for n, v in pos.items()})]
        self.completed_phase = completed
        self.waypoint_started = time.monotonic()
        self.transition('closing' if completed == 'closed_unverified' else 'moving_jaw')

    def takeover(self):
        # Preserve original course startup: calibrated middle, seed current, configure.
        self.cameras.snapshot()
        q = self.read_positions()
        self.course.check_middle_position(self.arm, q, 10.0)
        expected = np.array(self.plan['segments']['home_to_hover'][0])
        actual = np.rad2deg(q[:5])
        if np.max(np.abs(actual - expected)) > 10.0:
            raise StageError('Pose is not near recorded home')
        if not self.robot.is_calibrated:
            raise StageError('Calibration changed')
        self.course.check_motor_status(self.robot, 'replay_startup')
        torques = self.robot.bus.sync_read('Torque_Enable', normalize=False)
        if set(torques) != set(self.course.JOINTS) or any(torques.values()):
            raise StageError('Startup requires all six motors off')
        self.record_view('before-takeover')
        # Check again after saving images; never seed a stale pose.
        q = self.read_positions()
        self.course.check_middle_position(self.arm, q, 10.0)
        if np.max(np.abs(np.rad2deg(q[:5]) - expected)) > 10.0:
            raise StageError('Pose changed away from recorded home during preparation')
        torques = self.robot.bus.sync_read('Torque_Enable', normalize=False)
        if set(torques) != set(self.course.JOINTS) or any(torques.values()):
            raise StageError('Torque changed during preparation')
        self.course.check_motor_status(self.robot, 'replay_seed')
        self.robot.bus.sync_write('Goal_Position', self.positions)
        self.enabled = True  # A configure failure may already have enabled some motors.
        self.robot.configure()
        self.controller = self.course.RealController(self.arm, q, speed=3.0, max_speed=3.0)
        # Cap jaw slew to 2 opening percentage points/s; no force/current assumptions.
        self.controller.speed[5] = np.ptp(self.arm.limits[5]) * 0.02
        self.last_sent = self.arm.to_action(q)
        self.jaw_hold = self.last_sent['gripper.pos']
        self.last_tick = time.monotonic()
        self.transition('holding_start')

    def adopt_reviewed_hold(self, previous_folder):
        """Explicit operator-reviewed recovery. Adopt existing goals; never clear/configure motors.

        The original course alarm checks remain unchanged. Another alarm stops
        the new trial. This method is not called automatically after a fault.
        """
        previous = Path(previous_folder)
        state = json.loads((previous / 'state.json').read_text(encoding='utf-8'))
        old_plan = json.loads((previous / 'path-plan.json').read_text(encoding='utf-8'))
        diagnostic = json.loads((previous / 'voltage-diagnostic.json').read_text(encoding='utf-8'))
        transitions = [json.loads(line)['phase'] for line in (previous/'trace.jsonl').read_text(encoding='utf-8').splitlines()
                       if json.loads(line).get('kind') == 'transition']
        if transitions[-2:] != ['holding_start', 'fault_readonly']:
            raise StageError('Only an alarm during stationary initial hold is eligible here')
        if state.get('phase') != 'fault_readonly' or state.get('queued_waypoints') != 0:
            raise StageError('Only a stopped holding session can be reviewed')
        if any(old_plan.get(k) != self.plan.get(k) for k in ('robot_id', 'recording_sha256', 'calibration_sha256')):
            raise StageError('Recovery source identity differs')
        if not diagnostic.get('calibration_matches') or diagnostic.get('error'):
            raise StageError('Missing clean diagnostic capture')
        if len(diagnostic.get('samples', [])) < 30 or any(any(s['status'].values()) for s in diagnostic['samples']):
            raise StageError('Diagnostic voltage/status review is incomplete')
        if diagnostic['final_goals'] != diagnostic['registers']['Goal_Position']:
            raise StageError('Goals changed during diagnostic handoff')
        modes = self.robot.bus.sync_read('Operating_Mode', normalize=False)
        if set(modes) != set(self.course.JOINTS) or any(modes.values()):
            raise StageError('Recovery requires six position-mode servos')
        q = self.read_positions()
        self.course.check_middle_position(self.arm, q, 10.0)
        for _ in range(20):
            status = self.robot.bus.sync_read('Status', normalize=False)
            voltage = self.robot.bus.sync_read('Present_Voltage', normalize=False)
            lower = self.robot.bus.sync_read('Min_Voltage_Limit', normalize=False)
            upper = self.robot.bus.sync_read('Max_Voltage_Limit', normalize=False)
            torque = self.robot.bus.sync_read('Torque_Enable', normalize=False)
            if any(set(x) != set(self.course.JOINTS) for x in (status, voltage, lower, upper, torque)):
                raise StageError('Incomplete recovery observation')
            self.event('recovery_observation', status=status, voltage=voltage, lower=lower, upper=upper, torque=torque)
            if any(status.values()) or any(torque[n] != 1 or not lower[n] < voltage[n] < upper[n] for n in status):
                raise StageError('Current status, torque or voltage is unsuitable for recovery')
            time.sleep(.05)
        if self.robot.bus.sync_read('Goal_Position', normalize=False) != diagnostic['final_goals']:
            raise StageError('Device goals differ from the reviewed hold')
        self.cameras.snapshot()
        target = self.arm.from_observation(state['last_sent'])
        q = self.read_positions()
        self.course.check_middle_position(self.arm, q, 10.0)
        self.course.check_real_posture(self.arm, target)
        if np.max(np.abs(np.rad2deg(q[:5] - target[:5]))) > 2.0:
            raise StageError('Body has moved away from the reviewed hold')
        if abs(self.positions['gripper'] - state['last_sent']['gripper.pos']) > .7:
            raise StageError('Jaw has moved away from the reviewed hold')
        self.course.check_motor_status(self.robot, 'reviewed_recovery')
        self.controller = self.course.RealController(self.arm, target, speed=3.0, max_speed=3.0)
        self.controller.speed[5] = np.ptp(self.arm.limits[5]) * .02
        self.last_sent = dict(state['last_sent'])
        self.reviewed_goals_raw = dict(diagnostic['final_goals'])
        self.jaw_hold = self.last_sent['gripper.pos']
        self.enabled = True
        self.last_error = None
        self.last_tick = time.monotonic()
        self.event('operator_reviewed_recovery', previous_session=str(previous.resolve()),
                   no_configure_or_torque_writes=True, original_status_checks_preserved=True)
        self.transition('holding_start')

    def handle(self, command):
        if command.get('id') in self.seen_commands or not isinstance(command.get('id'), str):
            raise StageError('Missing or repeated command ID')
        self.seen_commands.add(command['id'])
        if command.get('generation') != self.generation:
            raise StageError('Stale command generation')
        now = time.time()
        expiry = command.get('expires_at', 0)
        if not isinstance(expiry, (int, float)) or not np.isfinite(expiry) or not now < expiry <= now + 30:
            raise StageError('Command expired or expiry exceeds 30 seconds')
        op = command.get('op')
        self.event('command', command=command)
        if op == 'pause' and self.phase != 'fault_readonly':
            self.pause('Operator pause')
            return
        if op == 'release_supported':
            if command.get('support_confirmed') is not True:
                raise StageError('Explicit physical support confirmation required')
            self.pending.clear()
            self.robot.bus.disable_torque()
            torques = self.robot.bus.sync_read('Torque_Enable', normalize=False)
            if set(torques) != set(self.course.JOINTS) or any(torques.values()):
                raise RuntimeError('Cannot verify all six motors are off')
            self.event('release_verified', torque=torques)
            self.enabled = False
            self.transition('released_supported')
            self.running = False
            return
        if op == 'disconnect' and not self.enabled:
            self.running = False
            return
        if self.phase == 'waiting_start' and op == 'start':
            self.takeover()
            return
        if self.phase == 'waiting_start' and op == 'resume_reviewed_hold':
            if command.get('fault_reviewed') is not True:
                raise StageError('Explicit fault review required')
            try:
                self.adopt_reviewed_hold(command['previous_session'])
            except Exception as exc:
                self.fault(exc)
            return
        if self.phase == 'holding_start' and op == 'home':
            self.cameras.snapshot()
            q = self.read_positions()
            self.course.check_middle_position(self.arm, q, 10.0)
            self.course.check_motor_status(self.robot, 'before_home')
            torque = self.robot.bus.sync_read('Torque_Enable', normalize=False)
            if set(torque) != set(self.course.JOINTS) or any(v != 1 for v in torque.values()):
                raise StageError('Holding torque is no longer confirmed')
            if self.reviewed_goals_raw is not None:
                if self.robot.bus.sync_read('Goal_Position', normalize=False) != self.reviewed_goals_raw:
                    raise StageError('Reviewed hold changed before movement')
            p = dict(zip(self.plan['body_joints'], self.plan['segments']['home_to_hover'][0]))
            p['gripper'] = self.jaw_hold
            self.pending = [self.arm.from_observation({f'{n}.pos': v for n, v in p.items()})]
            self.completed_phase = 'at_home'
            self.waypoint_started = time.monotonic()
            self.transition('moving_home')
            return
        if self.phase == 'at_home' and op == 'approach':
            # Body path only; the empty jaw stays at its independent hold target.
            self.queue_body('home_to_hover', 'hover_closed')
            return
        if self.phase == 'hover_closed' and op == 'open':
            self.queue_jaw(self.opening, 'hover_open')
            return
        if self.phase == 'hover_open' and op == 'descend':
            if command.get('visual_alignment_verified') is not True:
                raise StageError('Fresh camera alignment review is required')
            self.queue_body('endpoint_hover_to_grasp', 'at_grasp')
            return
        if self.phase == 'at_grasp' and op == 'close':
            if command.get('jaws_clear_of_table_and_hands') is not True:
                raise StageError('Review jaws/table clearance before closing')
            self.queue_jaw(self.closed_floor, 'closed_unverified')
            return
        if self.phase == 'closed_unverified' and op == 'trial_lift':
            if command.get('block_between_jaws') is not True:
                raise StageError('Review actual block alignment before trial lift')
            self.queue_body('endpoint_trial_lift', 'trial_lift_unverified')
            return
        if self.phase == 'trial_lift_unverified' and op == 'lower':
            self.queue_body('endpoint_trial_lower', 'replaced_unverified')
            return
        if self.phase == 'replaced_unverified' and op == 'open':
            if command.get('block_supported_by_table') is not True:
                raise StageError('Review support before releasing block')
            self.queue_jaw(self.opening, 'placed_unverified')
            return
        if self.phase == 'placed_unverified' and op == 'retreat':
            self.queue_body('endpoint_grasp_to_hover', 'retreated_unverified')
            return
        raise StageError(f'{op!r} is not allowed in {self.phase!r}')

    def tick(self):
        now = time.monotonic()
        q = self.read_positions()
        if self.enabled and self.phase != 'fault_readonly':
            self.course.check_motor_status(self.robot, self.phase)
        if not self.enabled or self.phase in ('paused_hold', 'fault_readonly'):
            return
        self.cameras.snapshot()
        self.course.check_real_posture(self.arm, q)
        if not self.pending:
            # Servo firmware already holds the last goal. Idle monitoring must
            # not repeatedly rewrite it or inadvertently clear a hardware flag.
            return
        # Detect lag against the PREVIOUS successful command, before another closure.
        if self.phase == 'closing' and self.last_sent is not None:
            if self.positions['gripper'] - self.last_sent['gripper.pos'] > 0.7:
                self.jaw_hold = self.last_sent['gripper.pos']
                self.controller.goal = self.controller.command.copy()
                self.pending.clear()
                self.contact_candidate = True
                self.transition('closed_unverified')
                self.record_view('closed_unverified')
                return
        if self.pending:
            self.controller.goal = self.pending[0].copy()
        action = self.controller.step(q, now - self.last_tick, now)
        self.last_tick = now
        self.send(action, self.phase)
        if not self.pending:
            return
        target = self.pending[0]
        target_action = self.arm.to_action(target)
        body_error = float(np.max(np.abs(np.rad2deg(target[:5] - q[:5]))))
        jaw_error = abs(target_action['gripper.pos'] - self.positions['gripper'])
        command_done = np.max(np.abs(self.controller.command - target)) < 1e-6
        if command_done and body_error <= 1.2 and jaw_error <= 0.7:
            self.pending.pop(0)
            self.waypoint_started = now
            if not self.pending:
                self.jaw_hold = target_action['gripper.pos']
                self.transition(self.completed_phase)
                self.record_view(self.phase)
        elif now - self.waypoint_started > 15.0:
            self.tracking_pause(f'Waypoint did not settle: body={body_error:.2f} deg, jaw={jaw_error:.2f} percent')
            return
        if self.pending and now >= self.next_raw_read:
            register = RAW_REGISTERS[self.raw_register_index]
            self.raw_sample('active_motion', (register,))
            self.raw_register_index = (self.raw_register_index + 1) % len(RAW_REGISTERS)
            self.next_raw_read = time.monotonic() + RAW_INTERVAL_S

    def run(self):
        self.robot.bus.connect()
        if not self.robot.is_calibrated:
            raise StageError('Calibration mismatch')
        self.event('calibration', comparison=compare_calibration(
            calibration_dict(self.robot.calibration), calibration_dict(self.robot.bus.read_calibration())))
        self.cameras.start()
        self.publish()
        print('READ-ONLY WAITING: no torque enabled; waiting for a fresh start command.', flush=True)
        command_file = self.folder / 'command.json'
        while self.running:
            started = time.monotonic()
            try:
                if command_file.exists():
                    command = json.loads(command_file.read_text(encoding='utf-8'))
                    command_file.unlink()
                    try:
                        self.handle(command)
                    except (StageError, self.course.PostureError) as exc:
                        self.last_error = str(exc)
                        self.event('command_rejected', reason=str(exc))
                        print('COMMAND REJECTED: ' + str(exc), flush=True)
                self.tick()
            except self.course.TrackingError as exc:
                if self.enabled and self.pending and self.phase != 'fault_readonly':
                    self.tracking_pause(str(exc))
                else:
                    self.last_error = str(exc)
            except (self.course.PostureError, ValueError) as exc:
                if self.enabled and self.phase != 'fault_readonly':
                    self.pause(str(exc))
                else:
                    self.last_error = str(exc)
            except Exception as exc:
                if self.enabled:
                    if self.phase != 'fault_readonly':
                        self.fault(exc)
                    else:
                        self.last_error = str(exc)
                else:
                    self.last_error = str(exc)
            if started - self.last_state >= .25:
                self.publish()
                self.event('sample', positions=self.positions, last_sent=self.last_sent)
                self.last_state = started
            time.sleep(max(0, (.02 if self.enabled else .1) - (time.monotonic() - started)))

    def close_connection(self):
        if self.enabled and self.phase != 'fault_readonly':
            self.pause('Process exit: cancel pending motion without releasing torque')
        if self.robot.bus.is_connected:
            self.robot.bus.disconnect(disable_torque=False)
        self.cameras.close()
        self.trace.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recording', type=Path, required=True)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--course', type=Path, required=True)
    parser.add_argument('--port', required=True)
    parser.add_argument('--id', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--monitor', action='store_true')
    args = parser.parse_args()
    plan = load_taught_path(args.recording, args.calibration, expected_robot_id=args.id)
    args.out.mkdir(parents=True, exist_ok=False)
    from scripts.audit_taught_fingers import audit
    review = audit(args.course, args.recording)
    save_json(args.out / 'endpoint-finger-sweep.json', review)
    passed = all(
        row['min_vertex_step_dz_mm'] > 0
        for group in review['groups'].values()
        for section in ('full', 'trial_20_percent')
        for row in group[section].values()
    )
    plan['local_motion_review'] = {
        'passed': passed,
        'physical_validation': False,
        'recording_sha256': review['recording_sha256'],
        'report': 'endpoint-finger-sweep.json',
        'scope': 'Relative endpoint-path finger motion only; no absolute table or block registration.',
    }
    save_json(args.out / 'path-plan.json', plan)
    if not passed:
        raise StageError('Endpoint path does not monotonically raise both finger meshes in the offline checks')
    if not args.monitor:
        print(json.dumps({'status': 'offline_plan_only', 'motor_writes': 0,
                          'out': str(args.out.resolve())}))
        return
    data = json.loads(args.recording.read_text(encoding='utf-8'))
    course, robot, arm = prepare({'serial_port': args.port, 'calibration_id': args.id}, args.course)
    if hashlib.sha256(robot.calibration_fpath.read_bytes()).hexdigest() != data['metadata']['calibration_sha256']:
        raise StageError('Actual controller calibration file differs from recorded calibration')
    for points in plan['segments'].values():
        for point in points:
            q = np.zeros(6)
            q[:5] = np.deg2rad(point)
            q[5] = np.mean(arm.limits[5])
            course.check_real_posture(arm, q)
    cameras = CameraEvidence(data['metadata']['camera_streams'])
    replay = TaughtReplay(course, robot, arm, plan, cameras, args.out)
    try:
        replay.run()
    except KeyboardInterrupt:
        pass
    finally:
        replay.close_connection()


if __name__ == '__main__':
    main()
