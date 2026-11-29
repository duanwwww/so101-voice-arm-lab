"""Offline read-pair analyzer and guarded capture tests; no devices."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from arm_lab.teaching import JOINTS
from scripts.so101_voltage_pairs import acquire, classify


def row(i, voltage=49, status=0, comm=0, packet=None):
    group = dict.fromkeys(JOINTS, 0)
    group['gripper'] = status
    return [float(i), i + .001, group, [voltage, 24, 0, status], comm, status if packet is None else packet]


class VoltagePairTests(unittest.TestCase):
    def test_sustained_observations_and_missing_sample_brackets(self):
        rows = [row(1), row(2, 38, 1), row(3, 39, 1), row(4, 49, comm=-6),
                row(5, 39, 1), row(6, status=4), row(7)]
        report = classify({'rows': rows}, [40, 80], limit_source='synth')
        flags = report['series']['voltage_outside_limits']
        self.assertEqual(flags['consecutive_positive_runs'], 1)
        self.assertEqual(flags['isolated_positive_runs'], 1)
        self.assertEqual(flags['unknown_samples'], 1)
        self.assertIsNone(flags['runs'][0]['next_negative_observed_at'])
        self.assertIsNone(flags['runs'][1]['prior_negative_observed_at'])
        self.assertEqual(flags['runs'][0]['last_observed_at'], 3.001)
        self.assertEqual(report['additional_nonvoltage_jaw_fault_indices'], [5])
        self.assertEqual(report['communication_or_incomplete_rows'][0]['index'], 3)
        self.assertEqual(report['observed_voltage_raw_min_max'], [38, 49])
        self.assertFalse(report['motion_authorized'])

    def test_single_packet_alarm_and_group_result_are_independent(self):
        r = row(0, voltage=40, packet=1)
        r[2]['wrist_roll'] = 2
        d = classify({'rows': [r]}, [40, 80], limit_source='synth')
        self.assertEqual(d['series']['voltage_outside_limits']['positive_samples'], 0)
        self.assertEqual(d['series']['direct_jaw_status']['positive_samples'], 0)
        self.assertEqual(d['series']['direct_packet_error']['positive_samples'], 1)
        self.assertEqual(d['other_axis_status_counts'], {'wrist_roll': 1})
        self.assertFalse(d['communication_or_incomplete_rows'])

    def test_torque_on_refuses_even_one_pair_preserves_guard_and_disconnects_without_release(self):
        zero = dict.fromkeys(JOINTS, 0)
        calls = []
        port = SimpleNamespace(is_open=False, writePort=lambda data: len(data))
        def connect():
            port.is_open = True
        def disconnect(*, disable_torque):
            calls.append(('disconnect', disable_torque))
            port.is_open = False
        def read(name, **kwargs):
            calls.append(name)
            return {**zero, 'elbow_flex': 1}
        bus = SimpleNamespace(port_handler=port, protocol_version=0, connect=connect, disconnect=disconnect,
                              motors={n: SimpleNamespace(id=i) for i, n in enumerate(JOINTS, 1)},
                              sync_read=read)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'capture.json'
            value = acquire('fake', 'test', path, samples=1, interval=.01,
                            factory=lambda *_: SimpleNamespace(bus=bus))
            self.assertEqual(value, json.loads(path.read_text()))
        self.assertEqual(value['rows'], [])
        self.assertTrue(value['errors'])
        self.assertEqual(calls, ['Torque_Enable', 'Torque_Enable', ('disconnect', False)])
        self.assertEqual(value['guard']['allowed_packets_sent'], {})

    def test_successful_fake_pair_replays_legacy_layout(self):
        zero = dict.fromkeys(JOINTS, 0)
        port = SimpleNamespace(is_open=False, writePort=lambda data: len(data))
        def direct(handler, servo, address, length):
            self.assertIs(handler, port)
            self.assertEqual((servo, address, length), (6, 62, 4))
            return [38, 24, 0, 1], 0, 1
        bus = SimpleNamespace(protocol_version=0, port_handler=port,
            motors={n: SimpleNamespace(id=i) for i, n in enumerate(JOINTS, 1)},
            connect=lambda: setattr(port, 'is_open', True),
            disconnect=lambda *, disable_torque: self.assertIs(disable_torque, False),
            sync_read=lambda name, **kw: {**zero, 'gripper': int(name == 'Status')},
            read=lambda reg, *_args, **_kw: 40 if reg == 'Min_Voltage_Limit' else 80,
            packet_handler=SimpleNamespace(readTxRx=direct))
        with tempfile.TemporaryDirectory() as tmp:
            log = acquire('fake', 'test', Path(tmp)/'data.json', samples=1, interval=.01,
                          factory=lambda *_: SimpleNamespace(bus=bus))
        self.assertEqual(log['errors'], [])
        report = classify(log, log['voltage_limits_raw'], limit_source='fake')
        self.assertEqual(report['series']['group_jaw_status']['positive_samples'], 1)
        self.assertEqual(report['series']['voltage_outside_limits']['positive_samples'], 1)
        self.assertTrue(report['torque_off_observed_before_and_after'])
