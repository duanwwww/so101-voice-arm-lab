"""Torque-off SO-101 voltage/status sampling and offline read-pair log analysis."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import time

from arm_lab.teaching import JOINTS
from scripts.so101_readonly import make_robot, ReadOnlyPortGuard


def _byte(value):
    return type(value) is int and 0 <= value <= 255


def _six(values):
    return isinstance(values, dict) and set(values) == set(JOINTS) and all(_byte(v) for v in values.values())


def _off(values):
    return _six(values) and not any(values.values())


def _limits(values):
    if len(values) != 2 or not all(_byte(v) for v in values) or values[0] >= values[1]:
        raise ValueError('Expected a measured pair of lower/upper voltage limits in raw 0.1 V units')
    return values


def _runs(flags, stamps):
    runs = []
    index = 0
    while index < len(flags):
        if flags[index] is not True:
            index += 1
            continue
        first = index
        while index + 1 < len(flags) and flags[index + 1] is True:
            index += 1
        runs.append({'first_index': first, 'last_index': index, 'count': index - first + 1,
                     'first_observed_at': stamps[first], 'last_observed_at': stamps[index],
                     'prior_negative_observed_at': stamps[first-1] if first and flags[first-1] is False else None,
                     'next_negative_observed_at': stamps[index+1] if index+1 < len(flags) and flags[index+1] is False else None})
        index += 1
    return {'positive_samples': sum(f is True for f in flags), 'unknown_samples': flags.count(None),
            'isolated_positive_runs': sum(r['count'] == 1 for r in runs),
            'consecutive_positive_runs': sum(r['count'] > 1 for r in runs), 'runs': runs}


def classify(capture, limits, *, limit_source):
    low, high = _limits(limits)
    types = ('voltage_outside_limits', 'group_jaw_status', 'direct_jaw_status', 'direct_packet_error')
    flags = {name: [] for name in types}
    group_times, direct_times, volts, failures, other_faults = [], [], [], [], []
    first_anomaly = None
    other_axes = Counter()
    rows = capture['rows']
    for i, row in enumerate(rows):
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError(f'Unexpected six-field row at index {i}')
        t_group, t_single, status, data, comm, packet = row
        if not all(type(t) in (int, float) and math.isfinite(t) for t in (t_group, t_single)):
            raise ValueError(f'Invalid host timestamp at row {i}')
        if t_group > t_single or (direct_times and t_group < direct_times[-1]):
            raise ValueError(f'Out-of-order host timestamps at row {i}')
        group_times.append(t_group)
        direct_times.append(t_single)
        good_group = _six(status)
        good_single = (type(comm) is int and comm == 0 and _byte(packet)
                       and isinstance(data, list) and len(data) == 4 and all(_byte(x) for x in data))
        if not (good_group and good_single):
            failures.append({'index': i, 'group_complete': good_group, 'direct_complete': good_single,
                             'communication_result': comm, 'packet_error': packet})
        if good_group:
            other_axes.update(n for n in JOINTS[:-1] if status[n])
        if good_single:
            volts.append(data[0])
        if (good_group and status['gripper'] & ~1) or (good_single and (data[3] | packet) & ~1):
            other_faults.append(i)
        flags['voltage_outside_limits'].append((data[0] < low or data[0] > high) if good_single else None)
        flags['group_jaw_status'].append(bool(status['gripper']) if good_group else None)
        flags['direct_jaw_status'].append(bool(data[3]) if good_single else None)
        flags['direct_packet_error'].append(bool(packet) if good_single else None)
        if first_anomaly is None and (any(f[-1] is True for f in flags.values()) or
                                      (good_group and any(status.values()))):
            first_anomaly = {'index': i, 'row': row}
    return {'samples': len(rows), 'limits_raw': list(limits), 'limit_source': limit_source,
            'observed_voltage_raw_min_max': [min(volts), max(volts)] if volts else None,
            'sample_window_s': round(direct_times[-1] - group_times[0], 6) if rows else None,
            'timestamp_semantics': 'First host stamp is before the group query; second is after the consecutive ID6 read. These bracket the pair, not the device sampling times.',
            'torque_off_observed_before_and_after': _off(capture.get('before')) and _off(capture.get('after')),
            'series': {name: _runs(f, group_times if name == 'group_jaw_status' else direct_times)
                       for name, f in flags.items()},
            'first_anomaly': first_anomaly, 'communication_or_incomplete_rows': failures,
            'additional_nonvoltage_jaw_fault_indices': other_faults,
            'other_axis_status_counts': dict(other_axes), 'capture_errors': capture.get('errors', []),
            'guard': capture.get('guard'), 'motion_authorized': False,
            'interpretation': 'Indices are zero-based. Times are host observations from sequential reads. '
            'A run counts consecutive positive observations; adjacent negatives constrain observation gaps only. '
            'Physical pulse duration, continuous voltage and fitness for motion are undetermined.'}


def acquire(port, robot_id, output, *, samples, interval, factory=make_robot):
    if not 1 <= samples <= 100000 or not math.isfinite(interval) or not 0.01 <= interval <= 10:
        raise ValueError('Use 1..100000 pairs, with period 0.01..10 seconds')
    with Path(output).open('x', encoding='utf-8') as stream:
        log = {'robot_id': robot_id, 'port': port, 'rows': [], 'before': None, 'after': None,
               'errors': [], 'guard': None, 'interval_s': interval,
               'timestamp_semantics': 'Host wall time before group query and after ID6 direct read.'}
        bus = guard = None
        try:
            bus = factory(port, robot_id).bus
            if bus.protocol_version != 0 or {n: m.id for n, m in bus.motors.items()} != dict(zip(JOINTS, range(1, 7))):
                raise ValueError('Expected the six mapped SO-101 motors on protocol 0')
            guard = ReadOnlyPortGuard(bus.port_handler)
            bus.connect()
            log['before'] = bus.sync_read('Torque_Enable', normalize=False)
            if not _off(log['before']):
                raise RuntimeError('All six axes must be off before sampling')
            log['voltage_limits_raw'] = _limits([bus.read(register, 'gripper', normalize=False)
                                                for register in ('Min_Voltage_Limit', 'Max_Voltage_Limit')])
            for i in range(samples):
                started = time.monotonic()
                if i and not _off(bus.sync_read('Torque_Enable', normalize=False)):
                    raise RuntimeError('Torque-off prerequisite changed; sampling stopped')
                t_group = time.time()
                group = None
                try:
                    group = bus.sync_read('Status', normalize=False, num_retry=0)
                    if not _six(group):
                        raise RuntimeError(f'Incomplete group status: {group}')
                    data, comm, packet = bus.packet_handler.readTxRx(bus.port_handler, 6, 62, 4)
                except (Exception, KeyboardInterrupt):
                    log['rows'].append([t_group, time.time(), group, [], None, None])
                    raise
                log['rows'].append([t_group, time.time(), group, list(data), comm, packet])
                if comm != 0 or len(data) != 4:
                    raise RuntimeError(f'Direct read failed at pair {i}: comm={comm}, length={len(data)}')
                if i + 1 < samples:
                    time.sleep(max(0.0, interval - (time.monotonic() - started)))
        except (Exception, KeyboardInterrupt) as exc:
            log['errors'].append(f'{type(exc).__name__}: {exc}')
        finally:
            if guard is not None and bus.port_handler.is_open:
                try:
                    log['after'] = bus.sync_read('Torque_Enable', normalize=False, num_retry=0)
                    if not _off(log['after']):
                        raise RuntimeError('Final six-axis torque-off state unconfirmed')
                except Exception as exc:
                    log['errors'].append(f'Final read: {exc}')
                try:
                    bus.disconnect(disable_torque=False)
                except Exception as exc:
                    log['errors'].append(f'Disconnect: {exc}')
                    try:
                        bus.port_handler.closePort()
                    except Exception as close_exc:
                        log['errors'].append(f'Close: {close_exc}')
            if guard:
                log['guard'] = guard.summary()
            json.dump(log, stream, ensure_ascii=False)
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='mode', required=True)
    record = cmds.add_parser('capture')
    record.add_argument('--port', required=True)
    record.add_argument('--id', required=True)
    record.add_argument('--samples', type=int, default=1200)
    record.add_argument('--interval', type=float, default=0.012)
    record.add_argument('--out', type=Path, required=True)
    replay = cmds.add_parser('analyze')
    replay.add_argument('capture', type=Path)
    replay.add_argument('--limits-from', type=Path, help='Same-arm saved diagnostic with ID6 measured voltage limits')
    replay.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'capture':
        log = acquire(args.port, args.id, args.out, samples=args.samples, interval=args.interval)
        print(json.dumps({'rows': len(log['rows']), 'errors': log['errors'], 'output': str(args.out)}))
        return int(bool(log['errors']))
    payload = args.capture.read_bytes()
    log = json.loads(payload.decode('utf-8-sig'))
    if 'voltage_limits_raw' in log:
        if args.limits_from:
            parser.error('Capture already contains measured voltage limits')
        limits, source = log['voltage_limits_raw'], {'capture': args.capture.name}
    elif args.limits_from:
        source_bytes = args.limits_from.read_bytes()
        saved = json.loads(source_bytes.decode('utf-8-sig'))
        if log.get('robot_id') is not None and saved.get('robot_id') != log['robot_id']:
            raise ValueError('Limit source robot ID differs from capture')
        regs = saved['motor_registers']['gripper']
        limits = [regs['Min_Voltage_Limit'], regs['Max_Voltage_Limit']]
        source = {'file': str(args.limits_from), 'sha256': hashlib.sha256(source_bytes).hexdigest(),
                  'robot_id': saved.get('robot_id'), 'capture_contains_robot_id': 'robot_id' in log}
    else:
        parser.error('Legacy capture: supply --limits-from with measured ID6 limits')
    report = classify(log, limits, limit_source=source)
    report.update(capture=args.capture.name, capture_sha256=hashlib.sha256(payload).hexdigest())
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
    print(json.dumps({'samples': report['samples'], 'output': str(args.out)}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
