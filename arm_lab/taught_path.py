"""Prepare geometry from a torque-off demonstration, without a hardware backend."""
import hashlib
import json
import math
import re
from copy import deepcopy
from pathlib import Path

from .teaching import BODY, JOINTS


UNITS = {"t": "seconds", "body_positions": "degrees", "gripper_position": "opening_percent"}
MAX_STEP_DEG = 0.5
TRIAL_DEG = 2.0


def _num(value, label):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{label} must be a finite number")
    return float(value)


def _joint_values(mapping, label):
    if not isinstance(mapping, dict) or set(mapping) != set(JOINTS):
        raise ValueError(f"{label} needs all six named axes")
    return [_num(mapping[n], f"{label}.{n}") for n in JOINTS]


def _distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def _mix(a, b, fraction):
    return [x + (y - x) * fraction for x, y in zip(a, b, strict=True)]


def _same_line(a, b, c):
    # Only remove a point on the segment, never a reversal or a genuine bend.
    axis = max(range(len(a)), key=lambda i: abs(c[i] - a[i]))
    if c[axis] == a[axis]:
        return False
    fraction = (b[axis] - a[axis]) / (c[axis] - a[axis])
    return 0 < fraction < 1 and _distance(b, _mix(a, c, fraction)) <= 1e-9


def _waypoints(raw):
    vertices = []
    for row in raw:
        if vertices and row == vertices[-1]:
            continue
        if len(vertices) >= 2 and _same_line(vertices[-2], vertices[-1], row):
            vertices.pop()
        vertices.append(row)
    points = [vertices[0]]
    for start, end in zip(vertices, vertices[1:]):
        divisions = math.ceil(_distance(start, end) / MAX_STEP_DEG)
        points.extend(_mix(start, end, j / divisions) for j in range(1, divisions))
        points.append(end)
    return points


def _trial(reverse_path):
    # Cut at the first crossing of the two-degree box around the grasp marker.
    start = reverse_path[0]
    prefix = [start]
    for a, b in zip(reverse_path, reverse_path[1:]):
        if _distance(start, b) <= TRIAL_DEG:
            prefix.append(b)
            if _distance(start, b) == TRIAL_DEG:
                break
            continue
        crossings = []
        for origin, previous, end in zip(start, a, b, strict=True):
            if abs(end - origin) > TRIAL_DEG:
                boundary = origin + math.copysign(TRIAL_DEG, end - origin)
                crossings.append((boundary - previous) / (end - previous))
        prefix.append(_mix(a, b, min(crossings)))
        break
    return prefix


def _markers(record, samples):
    markers = record.get("markers")
    if not isinstance(markers, dict) or set(markers) != {"home", "hover", "grasp"}:
        raise ValueError("Missing or extra trajectory markers")
    indices = []
    for name in ("home", "hover", "grasp"):
        marker = markers[name]
        index = marker.get("sample_index")
        if type(index) is not int or not 0 <= index < len(samples):
            raise ValueError(f"Invalid marker index: {name}")
        row = samples[index]
        if (_num(marker.get("t"), name) != row["t"] or
                _joint_values(marker.get("positions"), name) != _joint_values(row["positions"], name)):
            raise ValueError(f"Marker differs from the recorded sample: {name}")
        indices.append(index)
    if not (indices[0] == 0 < indices[1] < indices[2] == len(samples) - 1):
        raise ValueError("Markers must span the complete home/hover/grasp route")
    return indices[1]


def prepare_taught_path(recording, *, expected_robot_id, expected_calibration_sha256):
    """Return arrays of five calibrated body angles in degrees, in BODY order."""
    if not isinstance(recording, dict) or recording.get("schema_version") != 1:
        raise ValueError("Unsupported teaching recording")
    if (recording.get("phase") != "complete" or recording.get("recording_valid") is not True
            or recording.get("recording_error") is not None
            or recording.get("read_only_demonstration") is not True):
        raise ValueError("Expected a complete, valid torque-off capture")
    if recording.get("units") != UNITS:
        raise ValueError("Unexpected recording units")
    meta = recording.get("metadata", {})
    if not expected_robot_id or meta.get("robot_id") != expected_robot_id:
        raise ValueError("Robot identity mismatch")
    if (not isinstance(expected_calibration_sha256, str)
            or not re.fullmatch(r"[0-9a-f]{64}", expected_calibration_sha256)
            or meta.get("calibration_sha256") != expected_calibration_sha256):
        raise ValueError("Calibration SHA256 mismatch")
    samples = recording.get("samples")
    if not isinstance(samples, list) or len(samples) < 3:
        raise ValueError("Incomplete sample sequence")
    body, gripper, timestamps, gaps = [], [], [], []
    for index, sample in enumerate(samples):
        t = _num(sample.get("t"), "t")
        if any(_joint_values(sample.get("status"), "status")) or any(_joint_values(sample.get("torque"), "torque")):
            raise ValueError(f"Nonzero formal status/torque at sample {index}")
        pose = _joint_values(sample.get("positions"), "positions")
        if not 0 <= pose[-1] <= 100:
            raise ValueError("Gripper reference outside 0..100 percent")
        if body:
            gap = t - timestamps[-1]
            if not 0 < gap <= 0.5 + 1e-9 or _distance(body[-1], pose[:-1]) > 5 + 1e-9:
                raise ValueError(f"Nonmonotonic time, sample gap or body discontinuity at {index}")
            gaps.append(gap)
        body.append(pose[:-1])
        gripper.append(pose[-1])
        timestamps.append(t)
    hover = _markers(recording, samples)
    history = {key: deepcopy(recording.get(key)) for key in
               ("recording_status", "motor_status_clean", "first_invalid_sample",
                "status_warnings", "communication_events", "replay_ready")}
    warnings = list(history["status_warnings"] or [])
    first_invalid = history["first_invalid_sample"]
    if first_invalid and first_invalid.get("t") is not None and first_invalid.get("status"):
        warnings.append(first_invalid)
    for warning in warnings:
        if timestamps[0] <= _num(warning.get("t"), "warning t") <= timestamps[-1]:
            if any(_joint_values(warning.get("status"), "warning status")):
                raise ValueError("Formal interval contains a status warning")
    approach = _waypoints(body[:hover + 1])
    descent = _waypoints(body[hover:])
    reverse = list(reversed(descent))
    trial = _trial(reverse)
    grasp_pose, hover_pose = body[-1], body[hover]
    partial = _mix(grasp_pose, hover_pose, 0.20)
    endpoint_trial = _waypoints([grasp_pose, partial])
    endpoint_return = endpoint_trial + _waypoints([partial, hover_pose])[1:]
    return {
        "robot_id": expected_robot_id, "calibration_sha256": expected_calibration_sha256,
        "body_joints": list(BODY), "units": "degrees", "segments": {
            "home_to_hover": approach, "hover_to_grasp": descent, "grasp_to_hover": reverse,
            "hover_to_home": list(reversed(approach)), "trial_lift": trial,
            "trial_lower": list(reversed(trial)),
            "endpoint_grasp_to_hover": endpoint_return,
            "endpoint_hover_to_grasp": list(reversed(endpoint_return)),
            "endpoint_trial_lift": endpoint_trial,
            "endpoint_trial_lower": list(reversed(endpoint_trial)),
        }, "gripper_reference": gripper, "sample_times_s": timestamps, "history": history,
        "marker_positions": {name: deepcopy(item["positions"]) for name, item in recording["markers"].items()},
        "sample_count": len(samples), "hover_sample_index": hover,
        "duration_s": timestamps[-1] - timestamps[0], "max_sample_gap_s": max(gaps),
        "max_step_deg": MAX_STEP_DEG, "trial_joint_excursion_deg": _distance(trial[0], trial[-1]),
        "trial_vertical_direction_verified": False, "physical_validation": False, "replay_ready": False,
        "recorded_reverse_status": "not_for_lift_without_vertical_path_check",
        "endpoint_trial_fraction": 0.20,
        "endpoint_trial_joint_excursion_deg": _distance(grasp_pose, partial),
        "endpoint_origin": "Computed five-axis interpolation between recorded endpoints; intermediate poses are new.",
        "scope": "Offline body-joint geometry; reference jaw values are not closure commands. "
                 "The trial_lift candidate can initially lower the tool. Review the entire approach "
                 "and reverse path; the segment name records intent only.",
    }


def load_taught_path(recording_path, calibration_path, *, expected_robot_id):
    """Compare the recording with the independently supplied calibration file."""
    payload = Path(recording_path).read_bytes()
    recording = json.loads(payload.decode("utf-8-sig"))
    calibration = Path(calibration_path).read_bytes()
    if recording.get("metadata", {}).get("calibration") != json.loads(calibration.decode("utf-8-sig")):
        raise ValueError("Embedded joint calibration differs from the supplied file")
    plan = prepare_taught_path(recording, expected_robot_id=expected_robot_id,
                              expected_calibration_sha256=hashlib.sha256(calibration).hexdigest())
    plan["recording_sha256"] = hashlib.sha256(payload).hexdigest()
    return plan
