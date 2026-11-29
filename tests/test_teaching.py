"""Pure-data teaching tests; no serial port, camera, inference, or motion."""
import copy
import json
import unittest

from arm_lab.teaching import JOINTS, TeachingTrace


def pose(shoulder=0.0, gripper=50.0):
    values = dict.fromkeys(JOINTS, 0.0)
    values.update(shoulder_lift=shoulder, gripper=gripper)
    return values


ZERO = dict.fromkeys(JOINTS, 0)


class TeachingTests(unittest.TestCase):
    def setUp(self):
        self.metadata = {"robot_id": "FAKE", "marker_images": {}}
        self.trace = TeachingTrace(self.metadata)
        self.time = 0.0

    def sample(self, positions=None, dt=0.1, trace=None):
        self.time += dt
        (trace or self.trace).add_sample(self.time, positions or pose(), ZERO, ZERO)

    def stable(self, positions=None, count=6):
        for _ in range(count):
            self.sample(positions)

    def home(self):
        self.stable()
        return self.trace.mark("home")

    def test_ideal_home_hover_grasp_trace_keeps_full_samples_and_explicit_limits(self):
        self.stable(count=12)
        self.assertEqual(self.trace.samples, [])
        home = self.trace.mark("home")
        self.assertEqual(home["sample_index"], 0)
        self.assertEqual(self.trace.samples[0]["t"], self.time)
        self.assertEqual(self.trace.phase, "recording_approach")
        for angle in (3, 6, 9):
            self.sample(pose(angle))
        self.stable(pose(9))
        hover = self.trace.mark("hover")
        self.assertEqual(self.trace.phase, "recording_descent")
        for angle in (12, 15):
            self.sample(pose(angle))
        self.stable(pose(15))
        grasp = self.trace.mark("grasp")
        self.assertEqual(self.trace.phase, "complete")
        for marker in (home, hover, grasp):
            self.assertEqual(self.trace.samples[marker["sample_index"]]["positions"], marker["positions"])
            self.assertEqual(self.trace.samples[marker["sample_index"]]["t"], marker["t"])
        self.metadata["marker_images"]["grasp"] = "grasp.jpg"
        result = self.trace.as_dict()
        self.assertEqual(result["metadata"]["marker_images"]["grasp"], "grasp.jpg")
        self.assertEqual(result["schema_version"], 1)
        self.assertTrue(result["read_only_demonstration"])
        self.assertTrue(result["no_grasp_validation"])
        self.assertIsNone(result["recording_error"])
        self.assertNotIn("ready_for_actuation", result)
        self.assertNotIn("readyforactuation", result)
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            self.sample(pose(15))

    def test_missing_extra_axes_nonzero_registers_and_nonfinite_data_never_enter_samples(self):
        bad_cases = []
        for field in ("positions", "torque", "status"):
            missing = pose() if field == "positions" else ZERO.copy()
            del missing["gripper"]
            bad_cases.append({field: missing})
            bad_cases.append({field: {**(pose() if field == "positions" else ZERO), "extra_axis": 0}})
            bad_cases.append({field: {**(pose() if field == "positions" else ZERO), "wrist_flex": float("nan")}})
        bad_cases += [{"torque": {**ZERO, "gripper": 1}}, {"status": {**ZERO, "elbow_flex": 32}},
                      {"t": float("inf")}, {"t": 10**400},
                      {"positions": {**pose(), "gripper": float("inf")}},
                      {"positions": {**pose(), "shoulder_pan": True}}]
        for overrides in bad_cases:
            with self.subTest(overrides=overrides):
                self.setUp()
                self.home()
                before = self.trace.as_dict()
                values = {"t": self.time + 0.1, "positions": pose(), "torque": ZERO, "status": ZERO}
                values.update(overrides)
                with self.assertRaises(ValueError):
                    self.trace.add_sample(**values)
                self.assertEqual(self.trace.samples, before["samples"])
                self.assertEqual(self.trace.markers, before["markers"])
                with self.assertRaisesRegex(ValueError, "cannot resume"):
                    self.trace.add_sample(self.time + 0.2, pose(), ZERO, ZERO)
                with self.assertRaisesRegex(ValueError, "cannot resume"):
                    self.trace.mark("hover")

    def test_recording_gap_and_body_jump_are_terminal_but_exact_boundaries_are_allowed(self):
        for dt, angle in ((0.5001, 0), (0.1, 5.0001), (0, 0), (-0.1, 0)):
            with self.subTest(dt=dt, angle=angle):
                self.setUp()
                self.home()
                count = len(self.trace.samples)
                with self.assertRaises(ValueError):
                    self.sample(pose(angle), dt=dt)
                self.assertEqual(len(self.trace.samples), count)
        self.setUp()
        self.home()
        self.sample(pose(5), dt=0.5)
        self.assertEqual(self.trace.samples[-1]["positions"]["shoulder_lift"], 5)

    def test_waiting_home_does_not_accumulate_path_or_reject_manual_repositioning(self):
        self.sample(pose(-40))
        self.sample(pose(20), dt=2)
        self.stable()
        self.assertEqual(self.trace.samples, [])
        self.trace.mark("home")
        self.assertEqual(len(self.trace.samples), 1)
        self.assertEqual(self.trace.samples[0]["positions"], pose())

    def test_stability_requires_recent_frames_and_checks_body_and_gripper_spans(self):
        for poses in ([pose()] * 3, [pose()] * 3 + [pose(1.01)],
                      [pose(gripper=50)] * 3 + [pose(gripper=52.01)]):
            with self.subTest(poses=poses):
                self.setUp()
                for value in poses:
                    self.sample(value)
                before = self.trace.as_dict()
                with self.assertRaises(ValueError):
                    self.trace.mark("home")
                self.assertEqual(self.trace.as_dict(), before)
                self.stable(poses[-1])
                self.trace.mark("home")
        self.setUp()
        self.stable()
        self.sample(dt=0.6)  # Old stable observations cannot satisfy the recent window.
        with self.assertRaises(ValueError):
            self.trace.mark("home")

    def test_four_near_instant_samples_do_not_establish_stability(self):
        for _ in range(4):
            self.sample(dt=0.01)
        before = self.trace.as_dict()
        with self.assertRaisesRegex(ValueError, "0.3 seconds"):
            self.trace.preview_marker("home")
        self.assertEqual(self.trace.as_dict(), before)
        for _ in range(3):
            self.sample(dt=0.1)
        self.trace.mark("home")

    def test_marker_order_unknown_names_and_unknown_phase_do_not_mutate_state(self):
        self.stable()
        for name in ("hover", "grasp", "unknown", None):
            before = self.trace.as_dict()
            with self.assertRaises(ValueError):
                self.trace.mark(name)
            self.assertEqual(self.trace.as_dict(), before)
        self.trace.mark("home")
        before = self.trace.as_dict()
        with self.assertRaises(ValueError):
            self.trace.mark("home")
        self.assertEqual(self.trace.as_dict(), before)
        self.trace.phase = "unknown_phase"
        before = self.trace.as_dict()
        with self.assertRaises(ValueError):
            self.trace.mark("hover")
        with self.assertRaises(ValueError):
            self.sample()
        self.assertEqual(self.trace.as_dict(), before)

    def test_hover_and_grasp_need_body_motion_not_only_gripper_changes(self):
        self.home()
        self.stable(pose(0.199, 60))
        before = self.trace.as_dict()
        with self.assertRaises(ValueError):
            self.trace.mark("hover")
        self.assertEqual(self.trace.as_dict(), before)
        self.stable(pose(0.2, 60))
        self.trace.mark("hover")
        self.stable(pose(0.2, 65))
        with self.assertRaises(ValueError):
            self.trace.mark("grasp")
        self.stable(pose(0.4, 65))
        self.trace.mark("grasp")

    def test_descent_range_covers_intermediate_samples_and_does_not_accept_returning_from_large_detour(self):
        self.home()
        self.stable(pose(1))
        self.trace.mark("hover")
        for angle in (6, 11, 16, 21, 26, 31):
            self.sample(pose(angle))
        before = copy.deepcopy(self.trace.samples)
        with self.assertRaisesRegex(ValueError, "30-degree"):
            self.sample(pose(31.1))
        self.assertEqual(self.trace.samples, before)
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            self.sample(pose(30))

    def test_input_and_export_snapshots_cannot_change_recorded_positions(self):
        original = pose()
        self.stable(original)
        marker = self.trace.mark("home")
        original["shoulder_pan"] = 999
        marker["positions"]["shoulder_pan"] = 999
        exported = self.trace.as_dict()
        exported["samples"][0]["positions"]["shoulder_pan"] = 999
        self.assertEqual(self.trace.samples[0]["positions"]["shoulder_pan"], 0)
        self.assertEqual(self.trace.markers["home"]["positions"]["shoulder_pan"], 0)

    def test_preview_has_identical_validation_and_result_without_committing_any_phase(self):
        for name, angle in (("home", 0), ("hover", 2), ("grasp", 3)):
            self.stable(pose(angle))
            before = self.trace.as_dict()
            preview = self.trace.preview_marker(name)
            self.assertEqual(self.trace.as_dict(), before)
            self.assertEqual(preview, self.trace.preview_marker(name))
            self.assertEqual(self.trace.mark(name), preview)
        self.assertEqual(self.trace.phase, "complete")

    def test_preview_failure_and_uncommitted_preview_do_not_accept_a_marker(self):
        before = self.trace.as_dict()
        with self.assertRaises(ValueError):
            self.trace.preview_marker("home")
        with self.assertRaises(ValueError):
            self.trace.preview_marker("hover")
        self.assertEqual(self.trace.as_dict(), before)
        self.stable()
        preview = self.trace.preview_marker("home")
        preview["positions"]["shoulder_pan"] = 99
        self.assertEqual(self.trace.phase, "waiting_home")
        self.assertEqual(self.trace.samples, [])
        self.assertEqual(self.trace.markers, {})
        self.assertEqual(self.trace.mark("home")["positions"]["shoulder_pan"], 0)
        self.stable(pose(2))
        self.trace.preview_marker("hover")
        # A new invalid sample after the preview must prevent later commitment.
        with self.assertRaises(ValueError):
            self.sample(pose(2), dt=0.6)
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            self.trace.mark("hover")
        self.assertNotIn("hover", self.trace.markers)

    def test_warning_mode_preserves_status_during_descent_but_requires_clean_window_to_mark(self):
        self.trace = TeachingTrace(self.metadata, record_status_warnings=True)
        self.home()
        self.stable(pose(2))
        self.trace.mark("hover")
        self.time += 0.1
        warning_t = self.time
        warned_status = {**ZERO, "gripper": 1}
        self.trace.add_sample(warning_t, pose(2.5), ZERO, warned_status)
        self.assertEqual(self.trace.samples[-1]["status"], warned_status)
        self.assertEqual(self.trace.status_warnings, [{"t": warning_t, "status": warned_status}])
        self.assertIsNone(self.trace.as_dict()["recording_error"])
        before = self.trace.as_dict()
        for mark in (self.trace.preview_marker, self.trace.mark):
            with self.assertRaisesRegex(ValueError, "zero motor Status"):
                mark("grasp")
            self.assertEqual(self.trace.as_dict(), before)
        self.sample(pose(2.5))
        with self.assertRaisesRegex(ValueError, "zero motor Status"):
            self.trace.mark("grasp")  # One clean sample does not erase the warning window.
        self.stable(pose(2.5))
        self.trace.mark("grasp")
        result = self.trace.as_dict()
        self.assertEqual(result["phase"], "complete")
        self.assertFalse(result["motor_status_clean"])
        self.assertFalse(result["replay_ready"])
        self.assertTrue(result["no_grasp_validation"])
        self.assertEqual(result["status_warnings"], [{"t": warning_t, "status": warned_status}])
        retained = next(sample for sample in result["samples"] if sample["t"] == warning_t)
        self.assertEqual(retained["status"]["gripper"], 1)
        warned_status["gripper"] = 0
        self.assertEqual(self.trace.status_warnings[0]["status"]["gripper"], 1)

    def test_strict_default_still_rejects_status_and_clean_trace_never_authorizes_replay(self):
        self.home()
        before = copy.deepcopy(self.trace.samples)
        with self.assertRaisesRegex(ValueError, "status values must be zero"):
            self.trace.add_sample(self.time + 0.1, pose(), ZERO, {**ZERO, "gripper": 1})
        self.assertEqual(self.trace.samples, before)
        self.assertFalse(self.trace.as_dict()["motor_status_clean"])
        with self.assertRaisesRegex(ValueError, "cannot resume"):
            self.sample()
        clean = TeachingTrace({}).as_dict()
        self.assertTrue(clean["motor_status_clean"])
        self.assertEqual(clean["status_warnings"], [])
        self.assertFalse(clean["replay_ready"])

    def test_warning_mode_does_not_relax_torque_missing_nan_gap_or_jump_checks(self):
        cases = [
            {"torque": {**ZERO, "wrist_flex": 1}},
            {"status": {name: 0 for name in JOINTS[:-1]}},
            {"positions": {name: 0 for name in JOINTS[:-1]}},
            {"status": {**ZERO, "gripper": float("nan")}},
            {"positions": {**pose(), "shoulder_pan": float("nan")}},
            {"dt": 0.6},
            {"positions": pose(5.01)},
        ]
        for case in cases:
            with self.subTest(case=case):
                self.setUp()
                self.trace = TeachingTrace(self.metadata, record_status_warnings=True)
                self.home()
                values = {"t": self.time + case.get("dt", 0.1), "positions": pose(),
                          "torque": ZERO, "status": ZERO}
                values.update({key: value for key, value in case.items() if key != "dt"})
                before = copy.deepcopy(self.trace.samples)
                with self.assertRaises(ValueError):
                    self.trace.add_sample(**values)
                self.assertEqual(self.trace.samples, before)
                with self.assertRaisesRegex(ValueError, "cannot resume"):
                    self.trace.add_sample(self.time + 0.2, pose(), ZERO, ZERO)

    def test_warning_before_home_remains_audited_without_accumulating_waiting_samples(self):
        self.trace = TeachingTrace(self.metadata, record_status_warnings=True)
        self.trace.add_sample(0, pose(), ZERO, {**ZERO, "gripper": 1})
        self.assertEqual(self.trace.samples, [])
        self.stable()
        self.trace.mark("home")
        self.assertEqual(len(self.trace.samples), 1)
        result = self.trace.as_dict()
        self.assertEqual(len(result["status_warnings"]), 1)
        self.assertFalse(result["motor_status_clean"])

    def test_warning_mode_requires_explicit_boolean(self):
        for value in ("true", 1, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TeachingTrace({}, record_status_warnings=value)


if __name__ == "__main__":
    unittest.main()
