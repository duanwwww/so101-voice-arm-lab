"""Collect bounded real local vision/motion data with the course bridge.

No grasp or torque enable/release. Requires an existing open six-axis hold,
reviewed clear local work area and both live camera services. Default is observe.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT.parent / 'so101_lab_new'
sys.path.insert(0, str(COURSE))
from so101_core import ArmModel
from arm_lab.real_transfer_once import observe_single_blue
from arm_lab.real_vision import CameraSource
from arm_lab.turn_hardware import CourseMotion
from scripts.run_real_transfer_once import BridgeClient, Journal, save_json


class CameraEvidence:
    def __init__(self, out):
        self.out = out
        self.previous = {}
        self.sources = {name: CameraSource(mjpeg_url=f'http://127.0.0.1:{port}/stream.mjpg')
                        for name, port in [('fixed', 8782), ('wrist', 8780)]}

    def capture(self, label):
        result = {}
        for name, port in [('fixed', 8782), ('wrist', 8780)]:
            rows = []
            for i in range(6):
                deadline = time.monotonic() + 3
                while True:
                    with urlopen(f'http://127.0.0.1:{port}/status', timeout=2) as response:
                        status = json.load(response)
                    if status.get('error') or status['age_s'] > .75:
                        raise RuntimeError(f'{name}: stale or failed camera')
                    if status['count'] > self.previous.get(name, -1):
                        break
                    if time.monotonic() > deadline:
                        raise RuntimeError(f'{name}: camera sequence stopped')
                    time.sleep(.05)
                frame = self.sources[name].read()
                path = self.out / f'{label}-{name}-{i}.jpg'
                if not cv2.imwrite(str(path), frame.bgr):
                    raise OSError(f'Cannot save {path}')
                self.previous[name] = status['count']
                try:
                    blue = observe_single_blue(frame.bgr)
                    if blue.truncated:
                        raise ValueError('Blue target truncated')
                except ValueError:
                    # Reobserve transient occlusion; never move on this frame.
                    time.sleep(.1)
                    continue
                rows.append({'status': status, 'blue': asdict(blue), 'path': str(path)})
                if len(rows) == 3:
                    break
                time.sleep(.08)
            if len(rows) < 3:
                raise RuntimeError(f'{name}: no three valid observations within six frames')
            pixels = np.array([r['blue']['center_px'] for r in rows])
            median = np.median(pixels, axis=0)
            spread = float(np.max(np.linalg.norm(pixels - median, axis=1)))
            if spread > 4:
                raise RuntimeError(f'{name}: unstable blue target ({spread:.2f}px)')
            result[name] = {'pixel': median.tolist(), 'spread_px': spread, 'frames': rows,
                            'source_id': f'mjpeg:http://127.0.0.1:{port}/stream.mjpg',
                            'frame_id': rows[-1]['status']['count']}
        return result

    def close(self):
        for source in self.sources.values():
            source.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--port', default='COM11')
    parser.add_argument('--id', default='voice_arm_so101_20261129_b')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--axis-response', action='store_true',
                        help='Sample four 8 mm XY commands at the current reviewed elevated pose')
    parser.add_argument('--resume-from', type=Path,
                        help='Prior nonfaulted probe journal; keeps its original absolute targets')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    journal = Journal(args.out / 'result.json')
    cameras, bridge = CameraEvidence(args.out), None
    try:
        scene = cameras.capture('initial')
        journal.event('initial_scene', evidence=scene)
        bridge = BridgeClient(course_python=COURSE / '.venv/Scripts/python.exe',
                              port=args.port, robot_id=args.id,
                              bridge_log=args.out / 'bridge.json',
                              stderr_log=args.out / 'bridge.stderr.log')
        # This is a diagnostic sampler. Normal task motion keeps the successful
        # course recipe semantics and evaluates residuals at task stages.
        motion = CourseMotion(bridge, ArmModel(), event=journal.event,
                              strict_waypoint_checks=True)
        initial = motion.state()
        journal.event('initial_readonly', state=initial)
        if not args.execute:
            journal.finish('observed', 'No motion, enable or torque release requested')
            return
        raw = initial['raw']['actual']
        if raw['goal_raw']['gripper'] != 2328 or abs(raw['raw']['gripper'] - 2328) > 8:
            raise RuntimeError('Existing hold is not the verified empty open gripper')
        motion.adopt(2328)
        origin = np.array(initial['xyz_mm'])
        reference_scene = scene
        completed_labels = set()
        if args.resume_from:
            prior = json.loads(args.resume_from.read_text(encoding='utf-8'))
            if prior.get('status') != 'stopped_holding':
                raise RuntimeError('Only a stopped probe can be resumed')
            previous_states = [e['result'] for e in prior['events'] if e['kind'] == 'motion_receipt']
            if any(s.get('fault') or s.get('outcome') != 'completed' for s in previous_states):
                raise RuntimeError('Cannot resume an unknown or faulted probe')
            origin = np.array(next(e['state']['xyz_mm'] for e in prior['events']
                                   if e['kind'] == 'initial_readonly'))
            reference_scene = next(e['evidence'] for e in prior['events'] if e['kind'] == 'initial_scene')
            completed_labels = {e['label'] for e in prior['events'] if e['kind'] == 'sample'}
            ancestors = [e for e in prior['events'] if e['kind'] == 'retained_probe_origin']
            if ancestors:
                origin = np.array(ancestors[-1]['xyz_mm'])
                ancestor = json.loads(Path(ancestors[-1]['source']).read_text(encoding='utf-8'))
                completed_labels.update(e['label'] for e in ancestor['events'] if e['kind'] == 'sample')
            journal.event('retained_probe_origin', source=str(args.resume_from), xyz_mm=origin.tolist())

        def footprint(observation):
            boxes = np.array([r['blue']['box_xywh'] for r in observation['fixed']['frames']])
            return np.median(boxes, axis=0)

        fixed_box = footprint(reference_scene)
        clearance_index = 0

        def clearance(dx, dy, dz):
            nonlocal clearance_index
            clearance_index += 1
            current = np.array(motion.state()['xyz_mm'])
            candidate = current + [dx, dy, dz]
            # Bounded, reviewed empty-jaw probe above the current pose only.
            if (np.linalg.norm(candidate[:2] - origin[:2]) > 18 or
                    candidate[2] < origin[2] + 5 and dz < 0 or
                    (dx or dy) and current[2] < origin[2] - 3 or
                    candidate[2] > origin[2] + 25 or
                    np.linalg.norm([dx, dy, dz]) > 12):
                return False
            fresh = cameras.capture(f'gate-{clearance_index:02}')
            journal.event('fresh_clearance_observation', evidence=fresh)
            # The fingers occlude the interior HSV mass: its centroid changed
            # 7 px while all four bounding edges stayed within 1 px on probe 1.
            # Guard the observed outer footprint, not that occlusion-sensitive mass.
            box = footprint(fresh)
            # Upper edges can be hidden by the elevated fingers. The visible
            # left/right and bottom footprint remain within the reviewed window.
            edges = np.array([box[0], box[0] + box[2], box[1] + box[3]])
            original_edges = np.array([fixed_box[0], fixed_box[0] + fixed_box[2], fixed_box[1] + fixed_box[3]])
            return bool(np.max(np.abs(edges - original_edges)) <= 3)

        motion.clearance = clearance
        samples = []
        commands = 0

        def sample(label):
            evidence = cameras.capture(label)
            state = motion.state()
            row = {'label': label, 'tool_xyz_mm': state['xyz_mm'],
                   'tool_rotation': motion.rotation(),
                   'object_pixel': evidence['wrist']['pixel'],
                   'frame_id': evidence['wrist']['frame_id'],
                   'evidence': evidence, 'state': state}
            samples.append(row)
            save_json(args.out / 'samples.json', samples)
            journal.event('sample', label=label, tool_xyz_mm=row['tool_xyz_mm'],
                          object_pixel=row['object_pixel'])
            print(json.dumps({'sample': label, 'xyz_mm': row['tool_xyz_mm'],
                              'wrist_pixel': row['object_pixel']}), flush=True)

        def reach(label, target):
            nonlocal commands
            # Each correction recomputes the remaining absolute residual.
            previous_error = None
            stagnant = 0
            for attempt in range(7):
                current = np.array(motion.state()['xyz_mm'])
                residual = np.array(target) - current
                if np.linalg.norm(residual[:2]) <= 3 and abs(residual[2]) <= 3:
                    sample(label)
                    return
                error = float(np.linalg.norm(residual))
                stagnant = stagnant + 1 if previous_error is not None and error > previous_error - .5 else 0
                if attempt == 6 or stagnant >= 2:
                    raise RuntimeError(f'{label}: residual did not converge within correction budget')
                previous_error = error
                if abs(residual[2]) > 3:
                    delta = [0., 0., float(np.clip(residual[2], -8, 8))]
                else:
                    length = float(np.linalg.norm(residual[:2]))
                    xy = residual[:2] * min(1., 8 / length)
                    delta = [float(xy[0]), float(xy[1]), 0.]
                commands += 1
                result = motion.move_relative(*delta, f'probe:{label}:{attempt}')
                if result['outcome'] == 'paused_known':
                    motion.resume_known_hold()
                elif result['outcome'] != 'completed':
                    raise RuntimeError(f'Probe stopped: {result["outcome"]}')
            raise RuntimeError(f'{label}: correction budget exhausted')

        sample('start-open')
        if args.axis_response:
            for label, delta in [('response-x8', [8, 0, 0]), ('response-y8', [0, 8, 0]),
                                 ('response-xminus8', [-8, 0, 0]), ('response-yminus8', [0, -8, 0])]:
                if label in completed_labels:
                    continue
                for repair in range(3):
                    height_gap = float(origin[2] - motion.state()['xyz_mm'][2])
                    if height_gap <= 3:
                        break
                    if repair == 2:
                        raise RuntimeError('Axis probe could not restore its starting clearance')
                    result = motion.move_relative(0, 0, min(8., max(6., height_gap)),
                                                  command_id=f'axis:{label}:height:{repair}')
                    if result['outcome'] != 'completed':
                        raise RuntimeError(f'Height repair stopped: {result["outcome"]}')
                    sample(f'{label}-height-{repair}')
                result = motion.move_relative(*delta, command_id=f'axis:{label}')
                if result['outcome'] != 'completed':
                    raise RuntimeError(f'Axis sample stopped: {result["outcome"]}')
                sample(label)
            journal.finish('axis_response_completed', 'Four real XY commands sampled; no grasp or accuracy claim',
                           final_state=motion.state())
            return
        hover = origin + [0, 0, 15]
        reach('hover-origin', hover)
        reach('fit-x8', hover + [8, 0, 0])
        reach('fit-y8', hover + [0, 8, 0])
        reach('check-xy4', hover + [4, 4, 0])
        reach('return-hover', hover)
        journal.finish('probe_completed', 'Real empty-gripper local samples; no pick/place attempted',
                       commands=commands, final_state=motion.state())
    except Exception as exc:
        journal.finish('stopped_holding', f'{type(exc).__name__}: {exc}')
        print(f'STOPPED: {exc}', flush=True)
        raise
    finally:
        if bridge is not None:
            bridge.close()
        cameras.close()


if __name__ == '__main__':
    main()
