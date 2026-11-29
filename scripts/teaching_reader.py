"""Bounded, read-only SO101 samples; importing this module never opens a port.

The caller owns the bus exclusively. A sample consists of three sequential reads,
not a simultaneous measurement. This class never connects, writes motor registers,
changes serial settings, or substitutes values from an earlier sample.
"""

from copy import deepcopy
import math
import time


JOINTS = (
    "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper",
)
REGISTERS = (
    ("positions", "Present_Position"),
    ("torque", "Torque_Enable"),
    ("status", "Status"),
)
RETRYABLE = (ConnectionError, OSError, TimeoutError)


class SampleReadError(ConnectionError):
    """No complete sample was obtained; events retain every failed attempt."""

    def __init__(self, message, events):
        super().__init__(message)
        self.events = deepcopy(events)


class TeachingReader:
    def __init__(self, bus, *, attempts=3, budget_s=0.4):
        if type(attempts) is not int or attempts < 1:
            raise ValueError("attempts must be a positive integer")
        if not math.isfinite(budget_s) or budget_s <= 0:
            raise ValueError("budget_s must be finite and positive")
        self.bus = bus
        self.attempts = attempts
        self.budget_s = float(budget_s)
        self.events = []
        self.stats = {
            "sample_calls": 0, "successes": 0, "failures": 0,
            "attempts": 0, "read_errors": 0, "max_acquisition_s": 0.0,
        }

    def read(self, t):
        started = time.monotonic()
        call_events = []
        self.stats["sample_calls"] += 1
        succeeded = False

        def record(kind, attempt, register, error, partial):
            event = {
                "kind": kind, "t": t, "time": time.time(),
                "elapsed_s": time.monotonic() - started,
                "attempt": attempt, "register": register,
                "error": f"{type(error).__name__}: {error}",
                "partial": deepcopy(partial),
            }
            call_events.append(event)
            self.events.append(event)
            return event

        try:
            for attempt in range(1, self.attempts + 1):
                if time.monotonic() - started >= self.budget_s:
                    raise SampleReadError("Sample acquisition budget exhausted", call_events)
                self.stats["attempts"] += 1
                partial = {}
                budget_exceeded = False
                register = None
                try:
                    for label, register in REGISTERS:
                        values = self.bus.sync_read(
                            register, normalize=(register == "Present_Position"), num_retry=0,
                        )
                        partial[label] = deepcopy(values)
                        if not isinstance(values, dict) or set(values) != set(JOINTS):
                            raise ValueError(f"{register} must return exactly all six SO101 joints")
                        if time.monotonic() - started > self.budget_s:
                            budget_exceeded = True
                            raise TimeoutError("Sample acquisition exceeded its time budget")
                except Exception as exc:
                    self.stats["read_errors"] += 1
                    event = record("budget_exceeded" if budget_exceeded else "read_error",
                                   attempt, register, exc, partial)
                    # Guard violations, schema errors and programming errors retain their
                    # original exception types and never trigger another bus transaction.
                    if not isinstance(exc, RETRYABLE):
                        raise
                    unsafe_partial = {
                        label: values for label, values in partial.items()
                        if label in ("torque", "status") and any(values.values())
                    }
                    if unsafe_partial:
                        event["retry_refused"] = "nonzero_torque_or_status_in_partial_sample"
                        raise SampleReadError("Incomplete sample contains nonzero torque/status", call_events) from exc
                    if budget_exceeded or attempt == self.attempts:
                        raise SampleReadError("Unable to acquire a complete sample", call_events) from exc
                    remaining = self.budget_s - (time.monotonic() - started)
                    if remaining <= 0.02:
                        event["retry_refused"] = "time_budget_exhausted"
                        raise SampleReadError("Sample acquisition budget exhausted", call_events) from exc
                    time.sleep(0.02)
                    if time.monotonic() - started >= self.budget_s:
                        event["retry_refused"] = "time_budget_exhausted"
                        raise SampleReadError("Sample acquisition budget exhausted", call_events) from exc
                    # clearPort() in this SDK only flushes TX. Discard late RX only
                    # after the failed transaction and backoff, with an exclusive bus.
                    serial = getattr(getattr(self.bus, "port_handler", None), "ser", None)
                    reset_rx = getattr(serial, "reset_input_buffer", None)
                    if callable(reset_rx):
                        try:
                            reset_rx()
                            event["rx_buffer_reset"] = True
                        except Exception as reset_exc:
                            record("rx_reset_error", attempt, register, reset_exc, partial)
                            if not isinstance(reset_exc, RETRYABLE):
                                raise
                            raise SampleReadError("Failed to clear late serial replies", call_events) from reset_exc
                    continue

                # Nonzero values in a COMPLETE sample are returned unchanged for the
                # caller's read-only warning policy; successful reads are not retried.
                succeeded = True
                self.stats["successes"] += 1
                return {"t": t, **partial, "read_events": deepcopy(call_events)}
            raise SampleReadError("No sample acquired", call_events)
        finally:
            if not succeeded:
                self.stats["failures"] += 1
            self.stats["max_acquisition_s"] = max(
                self.stats["max_acquisition_s"], time.monotonic() - started,
            )
