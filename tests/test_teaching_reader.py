"""Pure fake-bus checks: no driver imports, connections or hardware access."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.teaching_reader import JOINTS, SampleReadError, TeachingReader


def axes(value):
    return dict.fromkeys(JOINTS, value)


class FakeBus:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.resets = 0
        self.port_handler = SimpleNamespace(ser=SimpleNamespace(reset_input_buffer=self.reset))

    def reset(self):
        self.resets += 1

    def sync_read(self, register, **kwargs):
        self.calls.append((register, kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class TeachingReaderTests(unittest.TestCase):
    def test_one_timeout_restarts_entire_sample_without_mixing_frames(self):
        bus = FakeBus([axes(10), TimeoutError("late torque"), axes(20), axes(0), axes(0)])
        reader = TeachingReader(bus)
        with patch("scripts.teaching_reader.time.sleep"):
            sample = reader.read(7.5)
        self.assertEqual(sample["positions"], axes(20))
        self.assertEqual(sample["t"], 7.5)
        self.assertEqual([c[0] for c in bus.calls],
                         ["Present_Position", "Torque_Enable", "Present_Position", "Torque_Enable", "Status"])
        self.assertTrue(all(c[1] == {"normalize": c[0] == "Present_Position", "num_retry": 0}
                            for c in bus.calls))
        self.assertEqual(sample["read_events"][0]["partial"], {"positions": axes(10)})
        self.assertEqual(sample["read_events"][0]["register"], "Torque_Enable")
        self.assertEqual(bus.resets, 1)
        self.assertEqual(reader.stats["attempts"], 2)
        self.assertEqual(reader.stats["successes"], 1)

    def test_continuous_timeout_is_bounded_and_retains_all_errors(self):
        bus = FakeBus([ConnectionError("missing")] * 3)
        reader = TeachingReader(bus)
        with patch("scripts.teaching_reader.time.sleep"), self.assertRaises(SampleReadError) as caught:
            reader.read(1)
        self.assertEqual(len(bus.calls), 3)
        self.assertEqual(len(caught.exception.events), 3)
        self.assertEqual(len(reader.events), 3)
        self.assertEqual(reader.stats["failures"], 1)
        self.assertEqual(reader.stats["read_errors"], 3)

    def test_guard_violation_propagates_without_retry(self):
        class ReadOnlyViolation(RuntimeError):
            pass
        error = ReadOnlyViolation("write forbidden")
        bus = FakeBus([error])
        reader = TeachingReader(bus)
        with self.assertRaises(ReadOnlyViolation) as caught:
            reader.read(1)
        self.assertIs(caught.exception, error)
        self.assertEqual(len(bus.calls), 1)
        self.assertEqual(bus.resets, 0)
        self.assertEqual(reader.stats["failures"], 1)

    def test_missing_axis_is_value_error_and_not_retried(self):
        incomplete = axes(0)
        incomplete.pop("gripper")
        bus = FakeBus([incomplete])
        reader = TeachingReader(bus)
        with self.assertRaises(ValueError):
            reader.read(1)
        self.assertEqual(len(bus.calls), 1)
        self.assertEqual(reader.events[0]["partial"]["positions"], incomplete)

    def test_nonzero_torque_in_failed_sample_is_not_washed_away(self):
        bus = FakeBus([axes(10), axes(1), OSError("status unavailable"), axes(20)])
        reader = TeachingReader(bus)
        with self.assertRaises(SampleReadError) as caught:
            reader.read(1)
        self.assertEqual(len(bus.calls), 3)
        self.assertEqual(caught.exception.events[0]["partial"]["torque"], axes(1))
        self.assertEqual(bus.resets, 0)

    def test_complete_nonzero_status_is_returned_unchanged(self):
        status = axes(0)
        status["wrist_flex"] = 32
        bus = FakeBus([axes(10), axes(0), status])
        sample = TeachingReader(bus).read(3)
        self.assertEqual(sample["status"], status)
        self.assertEqual(sample["read_events"], [])
        self.assertEqual(len(bus.calls), 3)

    def test_expired_budget_stops_after_blocked_read_returns(self):
        now = [0.0]
        bus = FakeBus([axes(10)])
        original = bus.sync_read
        def delayed(*args, **kwargs):
            result = original(*args, **kwargs)
            now[0] += 0.5
            return result
        bus.sync_read = delayed
        reader = TeachingReader(bus, budget_s=0.4)
        with patch("scripts.teaching_reader.time.monotonic", side_effect=lambda: now[0]):
            with self.assertRaises(SampleReadError) as caught:
                reader.read(1)
        self.assertEqual(len(bus.calls), 1)
        self.assertEqual(caught.exception.events[0]["kind"], "budget_exceeded")
        self.assertEqual(reader.stats["max_acquisition_s"], 0.5)

    def test_each_call_reports_only_its_events_but_reader_accumulates(self):
        bus = FakeBus([TimeoutError("once"), axes(10), axes(0), axes(0), axes(20), axes(0), axes(0)])
        reader = TeachingReader(bus)
        with patch("scripts.teaching_reader.time.sleep"):
            first = reader.read(1)
            second = reader.read(2)
        self.assertEqual(len(first["read_events"]), 1)
        self.assertEqual(second["read_events"], [])
        self.assertEqual(len(reader.events), 1)
        self.assertEqual(reader.stats["sample_calls"], 2)
        self.assertEqual(reader.stats["successes"], 2)


if __name__ == "__main__":
    unittest.main()
