"""Validate a torque-off demonstration trace; no devices, models, or replay.

Body positions are calibrated degrees; gripper position is opening percent.
The recent stability window is 0.4 seconds, with at least four valid samples
spanning at least 0.3 seconds.
Metadata remains shared so the recorder may attach marker image references;
samples, markers, and exported data are independent snapshots.
"""
from collections import deque
from copy import deepcopy
import math
from numbers import Real


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")
BODY = JOINTS[:5]
_NEXT_MARKER = {"waiting_home": "home", "recording_approach": "hover",
                "recording_descent": "grasp"}
_PHASE_AFTER = {"home": "recording_approach", "hover": "recording_descent",
                "grasp": "complete"}
_EPS = 1e-9


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite number")
    try:
        number = float(value)
    except (OverflowError, TypeError, ValueError):
        raise ValueError(f"{label} must be a finite number") from None
    if not math.isfinite(number):
        raise ValueError(f"{label} must be a finite number")
    return number


def _joint_values(values, label):
    if not isinstance(values, dict) or set(values) != set(JOINTS):
        raise ValueError(f"{label} must contain exactly all six joints")
    return {name: _number(values[name], f"{label}.{name}") for name in JOINTS}


class TeachingTrace:
    """Record home -> hover -> grasp with validation, without authorizing motion.

    Invalid sample data permanently invalidates this instance. A wrong marker
    name/order or an unstable marker leaves the recording phase unchanged, so
    the operator may wait and mark again. Home posture/model limits are checked
    by the caller using the existing course functions. Explicit warning mode
    preserves nonzero motor Status samples for read-only data collection, but
    never permits a marker while such a sample remains in the stable window.
    """

    def __init__(self, metadata: dict, *, record_status_warnings=False):
        if not isinstance(metadata, dict):
            raise ValueError("metadata must be a dictionary")
        if not isinstance(record_status_warnings, bool):
            raise ValueError("record_status_warnings must be an explicit boolean")
        self.metadata = metadata
        self.record_status_warnings = record_status_warnings
        self.phase = "waiting_home"
        self.samples = []
        self.markers = {}
        self.status_warnings = []
        self._motor_status_clean = True
        self._window = deque()
        self._last_sample = None
        self._failure = None

    def _check_phase(self):
        if self.phase not in (*_NEXT_MARKER, "complete"):
            raise ValueError(f"Unknown teaching phase: {self.phase!r}")
        if self._failure is not None:
            raise ValueError(f"Teaching trace was interrupted and cannot resume: {self._failure}")

    def add_sample(self, t: float, positions: dict, torque: dict, status: dict):
        self._check_phase()
        if self.phase == "complete":
            raise ValueError("Teaching trace is complete; no further samples may be added")
        try:
            timestamp = _number(t, "t")
            pose = _joint_values(positions, "positions")
            torques = _joint_values(torque, "torque")
            statuses = _joint_values(status, "status")
            if any(torques.values()):
                raise ValueError("All six torque values must be zero during teaching")
            if any(statuses.values()):
                self._motor_status_clean = False
                if not self.record_status_warnings:
                    raise ValueError("All six motor status values must be zero during teaching")
            previous = self._last_sample
            if previous is not None:
                gap = timestamp - previous["t"]
                if gap <= 0:
                    raise ValueError("Sample timestamps must strictly increase")
                if self.phase != "waiting_home":
                    if gap > 0.5 + _EPS:
                        raise ValueError("Recording sample gap exceeds 0.5 seconds")
                    if any(abs(pose[name] - previous["positions"][name]) > 5 + _EPS for name in BODY):
                        raise ValueError("Adjacent body joint jump exceeds 5 degrees")
            if self.phase == "recording_descent":
                hover = self.markers["hover"]["positions"]
                if any(abs(pose[name] - hover[name]) > 30 + _EPS for name in BODY):
                    raise ValueError("Descent leaves the 30-degree joint range around hover")
        except ValueError as exc:
            self._failure = str(exc)
            raise
        sample = {"t": timestamp, "positions": pose,
                  "torque": {name: 0 for name in JOINTS},
                  "status": {name: int(value) if value.is_integer() else value for name, value in statuses.items()}}
        if any(statuses.values()):
            self.status_warnings.append({"t": timestamp, "status": deepcopy(sample["status"])})
        self._last_sample = sample
        self._window.append(sample)
        while self._window and timestamp - self._window[0]["t"] > 0.4 + _EPS:
            self._window.popleft()
        if self.phase != "waiting_home":
            self.samples.append(deepcopy(sample))

    def preview_marker(self, name):
        """Validate a prospective marker without committing a sample or phase."""
        self._check_phase()
        expected = _NEXT_MARKER.get(self.phase)
        if not isinstance(name, str) or name != expected:
            raise ValueError(f"Expected marker {expected!r} in phase {self.phase!r}")
        if len(self._window) < 4:
            raise ValueError("A marker requires at least four samples within the latest 0.4 seconds")
        if any(any(sample["status"].values()) for sample in self._window):
            raise ValueError("A marker requires zero motor Status throughout the recent stable window")
        if self._window[-1]["t"] - self._window[0]["t"] < 0.3 - _EPS:
            raise ValueError("Stable samples must span at least 0.3 seconds")
        for joint in JOINTS:
            values = [sample["positions"][joint] for sample in self._window]
            limit = 2 if joint == "gripper" else 1
            if max(values) - min(values) > limit + _EPS:
                raise ValueError(f"Recent {joint} positions are not stable enough for a marker")
        current = self._window[-1]
        if name != "home":
            previous_name = "home" if name == "hover" else "hover"
            previous = self.markers[previous_name]["positions"]
            differences = [abs(current["positions"][joint] - previous[joint]) for joint in BODY]
            if max(differences) < 0.2 - _EPS:
                raise ValueError("The next marker must differ by at least 0.2 degrees in a body joint")
            if name == "grasp" and max(differences) > 30 + _EPS:
                raise ValueError("Hover-to-grasp joint change exceeds 30 degrees")
        return {"sample_index": 0 if name == "home" else len(self.samples) - 1,
                "t": current["t"], "positions": deepcopy(current["positions"])}

    def mark(self, name):
        marker = self.preview_marker(name)
        if name == "home":
            self.samples.append(deepcopy(self._window[-1]))
        self.markers[name] = deepcopy(marker)
        self.phase = _PHASE_AFTER[name]
        return marker

    def as_dict(self):
        return deepcopy({
            "schema_version": 1, "metadata": self.metadata, "phase": self.phase,
            "samples": self.samples, "markers": self.markers,
            "units": {"t": "seconds", "body_positions": "degrees", "gripper_position": "opening_percent"},
            "read_only_demonstration": True, "no_grasp_validation": True,
            "motor_status_clean": self._motor_status_clean, "status_warnings": self.status_warnings,
            "replay_ready": False,
            "recording_error": self._failure,
        })
