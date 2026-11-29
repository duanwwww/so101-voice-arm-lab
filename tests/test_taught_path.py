"""Offline checks for joint-space geometry and recording identity."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from arm_lab.taught_path import load_taught_path, prepare_taught_path
from arm_lab.teaching import JOINTS

CAL = {name: {"id": i} for i, name in enumerate(JOINTS, 1)}
CAL_BYTES = json.dumps(CAL).encode()
SHA = hashlib.sha256(CAL_BYTES).hexdigest()


def capture():
    samples = []
    for i, (x, y) in enumerate(((0, 0), (1, 0), (1, 1), (1, 2), (1, 3), (4, 3))):
        pose = dict.fromkeys(JOINTS, 0)
        pose.update(shoulder_pan=x, shoulder_lift=y, gripper=10 + i)
        samples.append({"t": 5 + i * 0.1, "positions": pose,
                        "status": dict.fromkeys(JOINTS, 0), "torque": dict.fromkeys(JOINTS, 0)})
    markers = {name: {"sample_index": i, "t": samples[i]["t"], "positions": samples[i]["positions"].copy()}
               for name, i in (("home", 0), ("hover", 3), ("grasp", 5))}
    status = dict.fromkeys(JOINTS, 0)
    status["gripper"] = 1
    return {"schema_version": 1, "phase": "complete", "recording_valid": True,
            "read_only_demonstration": True, "replay_ready": False,
            "units": {"t": "seconds", "body_positions": "degrees", "gripper_position": "opening_percent"},
            "metadata": {"robot_id": "demo", "calibration_sha256": SHA, "calibration": CAL},
            "samples": samples, "markers": markers, "motor_status_clean": False,
            "status_warnings": [{"t": 2, "status": status}], "communication_events": [{"t": 1}]}


def prepare(data):
    return prepare_taught_path(data, expected_robot_id="demo", expected_calibration_sha256=SHA)


class TaughtPathTests(unittest.TestCase):
    def test_corner_waypoints_and_reversals(self):
        data = capture()
        before = json.dumps(data)
        plan = prepare(data)
        seg = plan["segments"]
        self.assertIn([1, 0, 0, 0, 0], seg["home_to_hover"])
        self.assertIn([1, 3, 0, 0, 0], seg["hover_to_grasp"])
        self.assertEqual(seg["hover_to_home"], seg["home_to_hover"][::-1])
        self.assertEqual(seg["grasp_to_hover"], seg["hover_to_grasp"][::-1])
        self.assertEqual(seg["trial_lift"][-1], [2, 3, 0, 0, 0])
        self.assertEqual(seg["trial_lower"], seg["trial_lift"][::-1])
        self.assertEqual(seg["endpoint_trial_lift"][0], seg["grasp_to_hover"][0])
        self.assertEqual(seg["endpoint_trial_lower"], seg["endpoint_trial_lift"][::-1])
        self.assertEqual(seg["endpoint_grasp_to_hover"][:len(seg["endpoint_trial_lift"])], seg["endpoint_trial_lift"])
        self.assertEqual(seg["endpoint_hover_to_grasp"], seg["endpoint_grasp_to_hover"][::-1])
        self.assertAlmostEqual(plan["endpoint_trial_joint_excursion_deg"], 0.6)
        for route in seg.values():
            for a, b in zip(route, route[1:]):
                self.assertLessEqual(max(abs(x - y) for x, y in zip(a, b)), 0.5 + 1e-9)
        self.assertFalse(plan["physical_validation"])
        self.assertFalse(plan["replay_ready"])
        self.assertEqual(plan["history"]["status_warnings"], data["status_warnings"])
        self.assertEqual(plan["history"]["communication_events"], data["communication_events"])
        self.assertEqual(plan["gripper_reference"], list(range(10, 16)))
        self.assertEqual(plan["marker_positions"]["hover"]["gripper"], 13)
        self.assertFalse(plan["trial_vertical_direction_verified"])
        self.assertEqual(before, json.dumps(data))

    def test_rejects_formal_fault_missing_joint_bad_marker_and_invalid_timing(self):
        for label, mutate in [
            ("torque", lambda d: d["samples"][1]["torque"].update(gripper=1)),
            ("status", lambda d: d["samples"][1]["status"].update(wrist_roll=1)),
            ("missing", lambda d: d["samples"][1]["positions"].pop("elbow_flex")),
            ("marker", lambda d: d["markers"]["hover"]["positions"].update(wrist_roll=3)),
            ("last", lambda d: d["markers"]["grasp"].update(sample_index=4)),
            ("time", lambda d: d["samples"][1].update(t=5)),
            ("gap", lambda d: d["samples"][1].update(t=5.8)),
            ("units", lambda d: d["units"].update(body_positions="radians")),
            ("finite", lambda d: d["samples"][1]["positions"].update(gripper=float("nan"))),
            ("warning", lambda d: d["status_warnings"][0].update(t=5.2)),
            ("hash", lambda d: d["metadata"].update(calibration_sha256="0" * 64)),
            ("identity", lambda d: d["metadata"].update(robot_id="other")),
        ]:
            with self.subTest(label):
                d = capture()
                mutate(d)
                with self.assertRaises(ValueError):
                    prepare(d)

    def test_exact_corner_and_trial_cut_when_crossing_between_waypoints(self):
        data = capture()
        data["samples"][-1]["positions"].update(shoulder_pan=4.3, shoulder_lift=3.4)
        data["markers"]["grasp"]["positions"] = data["samples"][-1]["positions"].copy()
        d = prepare(data)
        self.assertAlmostEqual(d["trial_joint_excursion_deg"], 2)
        self.assertAlmostEqual(d["segments"]["trial_lift"][-1][0], 2.3)
        self.assertAlmostEqual(d["segments"]["trial_lift"][-1][1], 3.4 - 2 * 0.4 / 3.3)

    def test_identity_matches_calibration_file_bytes_and_contents(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec, cal = Path(tmp) / "rec.json", Path(tmp) / "cal.json"
            data = capture()
            rec.write_text(json.dumps(data))
            cal.write_bytes(CAL_BYTES)
            self.assertEqual(load_taught_path(rec, cal, expected_robot_id="demo")["sample_count"], 6)
            cal.write_bytes(CAL_BYTES + b" ")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                load_taught_path(rec, cal, expected_robot_id="demo")
            cal.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "Embedded"):
                load_taught_path(rec, cal, expected_robot_id="demo")
