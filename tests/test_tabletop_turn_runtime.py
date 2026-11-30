import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call, patch

import numpy as np
import cv2

from arm_lab.tabletop_turn_runtime import (
    EXTRA_TRANSPORT_LIFT_MM,
    ELBOW_READY_RAW,
    FAST_BODY_SPEED_SCALE,
    JOINTS,
    SUCCESS_TOOL_FROM_BLOCK_XY_MM,
    TICKS_PER_DEG,
    WRIST_ROLL_HORIZONTAL_RAW,
    TabletopTurnRuntime,
    TurnStopped,
)


class FakeJournal:
    def __init__(self):
        self.path = Path("fake-turn.json")
        self.finished = []

    def finish(self, status, message, **data):
        self.finished.append((status, message, data))


def runtime_shell(folder):
    runtime = TabletopTurnRuntime.__new__(TabletopTurnRuntime)
    runtime.output = Path(folder)
    runtime.journal = FakeJournal()
    runtime.motion_unknown = False
    runtime.motion_hold_reason = None
    runtime.hold_adopted = False
    runtime.cancel_requested = False
    runtime.cancelled = lambda: False
    runtime.holding_object = False
    runtime.grip_visual_confirmed = False
    runtime.independent_lift_verified = False
    runtime.last_transcript = ""
    runtime.initial_object_xy = None
    runtime.grasp_target_xy = None
    runtime.locked_waypoints = []
    runtime.tool_waypoints = []
    runtime.motion_index = 0
    runtime.event = Mock()
    return runtime


def good_wrist():
    return {"visible": True, "stable": True, "reference_gate_passed": True,
            "observed_frames": 3, "total_frames": 3,
            "median_center_px": [285.0, 250.0], "median_box_area_px": 11000.0,
            "maximum_spread_px": .5, "table_grid_roll_deg": 1.0,
            "grid_roll_spread_deg": .5, "grid_roll_frames": 3}


class TabletopTurnRuntimeTests(unittest.TestCase):
    def test_saved_frame_replays_the_exact_recognition_pixels(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            runtime.capture_index = 0
            frame = np.random.default_rng(10).integers(0, 256, (32, 48, 3), dtype=np.uint8)
            source = Mock()
            source.read.return_value.bgr = frame
            with (patch("arm_lab.tabletop_turn_runtime.CameraSource", return_value=source),
                  patch("arm_lab.tabletop_turn_runtime.time.sleep")):
                captured = runtime._capture("offline://pixels", "evidence", 1)
            saved = cv2.imread(str(Path(folder) / "001-evidence-1.png"))
            np.testing.assert_array_equal(saved, captured[0])
            np.testing.assert_array_equal(saved, frame)
            source.close.assert_called_once()

    def test_wrist_observation_missing_is_recorded_and_nonfatal(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            runtime.hardware = SimpleNamespace(wrist_url="mock://wrist")
            black = np.zeros((480, 640, 3), dtype=np.uint8)
            runtime._capture = Mock(return_value=[black, black, black])

            result = runtime.wrist_observe("occluded")

            self.assertFalse(result["visible"])
            self.assertEqual(result["observed_frames"], 0)
            runtime.event.assert_called_once_with(
                "wrist_observation", label="occluded", result=result)

    def test_elbow_ready_rebases_stale_joint_goal_to_valid_feedback(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            bridges = [Mock(response_unknown=False), Mock(response_unknown=False)]
            runtime._new_bridge = Mock(side_effect=bridges)
            current = {
                "shoulder_pan": 2144, "shoulder_lift": 857,
                "elbow_flex": ELBOW_READY_RAW + 180,
                "wrist_flex": 2367, "wrist_roll": 2041,
            }
            actual = dict(current)
            # Recorded regression: the held shoulder goal was 0.40 degrees
            # beyond the model limit while encoder feedback remained valid.
            actual["shoulder_lift"] = 862
            maximum_step = int(9.0*(4095/360))
            first = dict(actual)
            first["elbow_flex"] -= maximum_step
            final = dict(first)
            final["elbow_flex"] = ELBOW_READY_RAW

            def state(goals, raw=None):
                return {"actual": {
                    "goal_raw": {**goals, "gripper": 2328},
                    "raw": {**(raw or goals), "gripper": 2321},
                }}

            runtime._adopt = Mock(side_effect=[
                state(current, actual), state(first)])
            runtime._request = Mock(return_value={})
            runtime._wait_body = Mock(side_effect=[
                state(first), state(final)])
            runtime._fk = Mock(return_value=np.array([219.0, 1.0, 18.0]))

            result = runtime._recover_nominal_standby()

            np.testing.assert_allclose(result, [219.0, 1.0, 18.0])
            targets = [call.kwargs["target_goals"]
                       for call in runtime._request.call_args_list]
            self.assertEqual(targets, [first, final])
            for before, after in zip([actual, first], targets):
                self.assertLessEqual(
                    max(abs(after[name]-before[name])
                        for name in current), maximum_step)
                for name in current:
                    if name != "elbow_flex":
                        self.assertEqual(after[name], before[name])
            self.assertEqual(targets[0]["shoulder_lift"], 862)
            for bridge in bridges:
                bridge.close.assert_called_once_with()

    @patch("arm_lab.tabletop_turn_runtime.time.sleep", return_value=None)
    def test_zero_status_voltage_dip_is_resampled_not_accepted(self, _sleep):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            bridge = Mock(response_unknown=False)
            runtime._new_bridge = Mock(return_value=bridge)
            runtime._check_cancel = Mock()

            def state(voltage):
                return {
                    "fault": None, "active": None,
                    "actual": {
                        "status": {name: 0 for name in JOINTS},
                        "torque": {name: 1 for name in JOINTS},
                        "voltage_raw": {name: voltage for name in JOINTS},
                        "goal_raw": {name: 2328 if name == "gripper" else 2000
                                     for name in JOINTS},
                    },
                }

            runtime._request = Mock(side_effect=[state(36), state(48)])

            result = runtime.observe_hold()

            self.assertEqual(result["actual"]["voltage_raw"]["gripper"], 48)
            self.assertEqual(runtime._request.call_count, 2)
            runtime.event.assert_any_call(
                "transient_low_voltage_resample", attempt=1,
                sample_label="observe-hold",
                voltage_raw={name: 36 for name in JOINTS},
                evidence="status bits are zero and torque remains enabled")
            bridge.close.assert_called_once_with()

    @patch("arm_lab.tabletop_turn_runtime.time.sleep", return_value=None)
    def test_adopt_resamples_one_low_voltage_before_gripper_command(self, _sleep):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            runtime._check_cancel = Mock()
            bridge = Mock(response_unknown=False)

            def state(voltage):
                return {
                    "fault": None, "active": None,
                    "actual": {
                        "status": {name: 0 for name in JOINTS},
                        "torque": {name: 1 for name in JOINTS},
                        "voltage_raw": {name: voltage for name in JOINTS},
                        "goal_raw": {name: 2328 if name == "gripper" else 2000
                                     for name in JOINTS},
                        "raw": {name: 2328 if name == "gripper" else 2000
                                for name in JOINTS},
                    },
                    "calibration_raw": {name: {"min": 0, "max": 4095}
                                        for name in JOINTS},
                }

            low, healthy, held = state(41), state(48), state(48)
            runtime._request = Mock(side_effect=[low, healthy, held])
            runtime._fk = Mock(return_value=np.array([230.0, 0.0, -17.5]))

            result = runtime._adopt(bridge, require_open=True)

            self.assertIs(result, held)
            self.assertEqual(runtime._request.call_count, 3)
            runtime.event.assert_any_call(
                "transient_low_voltage_resample", attempt=1,
                sample_label="adopt",
                voltage_raw={name: 41 for name in JOINTS},
                evidence="status bits are zero and torque remains enabled")

    @patch("arm_lab.tabletop_turn_runtime.time.sleep", return_value=None)
    @patch("arm_lab.tabletop_turn_runtime.time.monotonic",
           side_effect=[0.0, 0.0, 101.0])
    def test_fresh_body_timeout_remains_known_for_cleanup(self, _clock, _sleep):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            bridge = Mock(response_unknown=False)
            runtime._check_cancel = Mock()
            runtime._request = Mock(return_value={
                "state": "ENGAGED_HOLD", "active": {"kind": "body"},
                "fault": None,
            })

            with self.assertRaisesRegex(TurnStopped, "回执超时"):
                runtime._wait_body(bridge, {"ENGAGED_HOLD"}, "transfer")

            self.assertFalse(runtime.motion_unknown)
            runtime.event.assert_any_call(
                "known_motion_timeout", label="transfer",
                expected=["ENGAGED_HOLD"])

    @patch("arm_lab.tabletop_turn_runtime.time.sleep", return_value=None)
    @patch("arm_lab.tabletop_turn_runtime.time.monotonic",
           side_effect=[0.0, 0.0, 26.0])
    def test_fresh_close_timeout_remains_known_for_cleanup(self, _clock, _sleep):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            bridge = Mock(response_unknown=False)
            runtime._new_bridge = Mock(return_value=bridge)
            runtime._adopt = Mock(return_value={"state": "ENGAGED_HOLD"})
            runtime._check_cancel = Mock()
            closing = {
                "state": "ENGAGED_HOLD",
                "active": {"kind": "closing", "floor": 2238},
                "gripper_goal_raw": 2248,
                "actual": {"raw": {"gripper": 2259}},
            }
            runtime._request = Mock(side_effect=[{}, closing])

            with self.assertRaisesRegex(TurnStopped, "闭爪结果超时"):
                runtime._close_and_lift()

            self.assertFalse(runtime.motion_unknown)
            runtime.event.assert_any_call(
                "known_close_timeout", state="ENGAGED_HOLD",
                active=closing["active"], gripper_goal_raw=2248,
                gripper_actual_raw=2259)
            bridge.close.assert_called_once_with()

    def test_verified_grip_gets_one_extra_lift_without_more_closing(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            bridge = Mock(response_unknown=False)
            runtime._new_bridge = Mock(return_value=bridge)
            runtime._adopt = Mock(return_value={"state": "ENGAGED_HOLD"})
            runtime._check_cancel = Mock()
            gripped = {
                "state": "GRIP_HOLD", "active": None,
                "gripper_goal_raw": 2248,
                "actual": {"raw": {"gripper": 2259}},
            }
            tightened = {
                "state": "GRIP_HOLD", "active": None,
                "gripper_goal_raw": 2238,
                "actual": {"raw": {"gripper": 2259}},
            }
            lifted = dict(tightened)
            before = np.array([250.0, 10.0, -17.0])
            after = np.array([248.5, 9.760, -9.3])
            higher = np.array([250.0, 10.0, -7.5])
            runtime._request = Mock(side_effect=[{}, gripped, {}, {}])
            runtime._wait_body = Mock(side_effect=[tightened, lifted])
            runtime._fk = Mock(side_effect=[before, after])
            runtime.wrist_observe = Mock(return_value=good_wrist())
            runtime.move_z = Mock(return_value=higher)

            result, goal = runtime._close_and_lift()

            self.assertEqual(goal, 2238)
            np.testing.assert_allclose(result, higher)
            close_calls = [call for call in runtime._request.call_args_list
                           if len(call.args) > 1 and call.args[1] == "close_gripper"]
            self.assertEqual(len(close_calls), 1)
            operations = [call.args[1] for call in runtime._request.call_args_list]
            self.assertLess(operations.index("close_gripper"),
                            operations.index("tighten_grip"))
            lift_call = next(row for row in runtime._request.call_args_list
                             if row.args[1] == "move_relative")
            self.assertEqual(lift_call.kwargs["strict_endpoint_mm"], 5.0)
            runtime.move_z.assert_called_once_with(
                float(after[2] + EXTRA_TRANSPORT_LIFT_MM),
                "transport-clearance", require_open=False,
                tolerance_mm=4.0)
            runtime.wrist_observe.assert_any_call(
                "transport-clearance-gate", reference=ANY,
                center_limit_px=14.0, area_ratio_min=.50,
                area_ratio_max=1.75)

    def test_recorded_undertravelled_lift_keeps_grip_and_stops_transfer(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            bridge = Mock(response_unknown=False)
            runtime._new_bridge = Mock(return_value=bridge)
            runtime._adopt = Mock(return_value={"state": "ENGAGED_HOLD"})
            gripped = {
                "state": "GRIP_HOLD", "active": None,
                "gripper_goal_raw": 2248,
                "actual": {"raw": {"gripper": 2259}},
            }
            tightened = {**gripped, "gripper_goal_raw": 2238}
            runtime._request = Mock(side_effect=[{}, gripped, {}, {}])
            runtime._wait_body = Mock(return_value=tightened)
            runtime._fk = Mock(side_effect=[
                np.array([250.0, 10.0, -17.0]),
                np.array([246.779, 9.760, -15.207]),
            ])
            runtime.wrist_observe = Mock(return_value=good_wrist())
            runtime.move_z = Mock()
            runtime._open = Mock()

            with self.assertRaisesRegex(TurnStopped, "试抬|trial-lift.*编码器终点未通过"):
                runtime._close_and_lift()

            self.assertTrue(runtime.holding_object)
            self.assertFalse(runtime._cleanup()["attempted"])
            runtime.move_z.assert_not_called()
            runtime._open.assert_not_called()
            bridge.close.assert_called_once_with()

    def test_direct_fault_receipt_prevents_cleanup_reopening_a_bridge(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            bridge = Mock(response_unknown=False)
            bridge.request.return_value = {"fault": "persistent voltage fault"}
            runtime._new_bridge = Mock()

            with self.assertRaisesRegex(TurnStopped, "硬件故障"):
                runtime._request(bridge, "observe")

            self.assertFalse(runtime.motion_unknown)
            self.assertFalse(runtime._cleanup()["attempted"])
            runtime._new_bridge.assert_not_called()

    def test_large_z_descent_uses_full_requests_without_attempt_budget(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            pose = np.array([205.0, 0.0, 494.0])
            requests = []

            runtime.observe_pose = Mock(side_effect=lambda: pose.copy())
            runtime.wrist_observe = Mock(return_value={"visible": True})

            def move_once(delta, label, *, require_open, speed_scale=1.0):
                requests.append(np.asarray(delta, dtype=float).copy())
                pose[:] = pose + delta
                return pose.copy()

            runtime.move_once = Mock(side_effect=move_once)

            result = runtime.move_z(-6.0, "large-descent", require_open=True)

            self.assertEqual(len(requests), 10)
            self.assertTrue(all(np.linalg.norm(step) <= 50.0 for step in requests))
            np.testing.assert_allclose(requests[0], [0.0, 0.0, -50.0])
            np.testing.assert_allclose(result, [205.0, 0.0, -6.0])
            # A blue-object view is not a measurement of descent clearance.
            runtime.wrist_observe.assert_not_called()

    def test_vertical_ik_rejection_tries_five_mm_before_three_mm(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            pose = np.array([236.8, -3.6, 72.6])
            requests = []
            runtime.observe_pose = Mock(side_effect=lambda: pose.copy())
            runtime.wrist_observe = Mock(return_value={"visible": True})

            def move_once(delta, label, *, require_open, speed_scale=1.0):
                step = float(np.asarray(delta)[2])
                requests.append(step)
                if len(requests) == 1:
                    raise RuntimeError(
                        "A relative IK waypoint failed model/calibration limits")
                pose[:] = pose + np.asarray(delta)
                return pose.copy()

            runtime.move_once = Mock(side_effect=move_once)
            result = runtime.move_z(
                66.35, "seed-sensitive-z", require_open=True,
                maximum_step_mm=6.25, tolerance_mm=2.0)

            self.assertEqual(requests, [-6.25, -5.0])
            np.testing.assert_allclose(result, [236.8, -3.6, 67.6])

    def test_horizontal_move_requires_endpoint_and_z_drift_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            bridge = Mock(response_unknown=False)
            runtime._new_bridge = Mock(return_value=bridge)
            runtime._adopt = Mock(return_value={"state": "OPEN_HOLD"})
            runtime._check_cancel = Mock()
            runtime._request = Mock(return_value={})
            runtime._wait_body = Mock(return_value={"state": "OPEN_HOLD"})
            runtime._fk = Mock(side_effect=[
                np.array([235.0, -2.0, 35.0]),
                np.array([235.0, -6.0, 35.0]),
            ])

            result = runtime.move_once(
                np.array([0.0, -4.0, 0.0]), "fine-horizontal",
                require_open=True, speed_scale=2.0,
                compensate_static_error=False)

            np.testing.assert_allclose(result, [235.0, -6.0, 35.0])
            request = runtime._request.call_args.kwargs
            self.assertEqual(request["strict_endpoint_mm"], 5.0)
            self.assertEqual(request["strict_horizontal_z_mm"], 3.0)
            self.assertEqual(request["speed_scale"], 2.0)
            bridge.close.assert_called_once_with()

    def test_descent_does_not_require_a_blue_block_in_the_wrist_view(self):
        for view in ({"visible": False}, {**good_wrist(), "stable": False},
                     {**good_wrist(), "observed_frames": 2}):
            with self.subTest(view=view), tempfile.TemporaryDirectory() as folder:
                runtime = runtime_shell(folder)
                bridge = Mock(response_unknown=False)
                runtime._new_bridge = Mock(return_value=bridge)
                runtime._adopt = Mock(return_value={"state": "OPEN_HOLD"})
                runtime._fk = Mock(side_effect=[np.array([205., 0., 40.]),
                                               np.array([205., 0., 35.])])
                runtime.wrist_observe = Mock(return_value=view)
                runtime._request = Mock()
                runtime._wait_body = Mock(return_value={"state": "OPEN_HOLD"})
                result = runtime.move_once(np.array([0., 0., -5.]), "descend", require_open=True)
                np.testing.assert_allclose(result, [205., 0., 35.])
                self.assertEqual(runtime._request.call_args.args[1], "move_relative")
                runtime.wrist_observe.assert_not_called()
                bridge.close.assert_called_once()

    def test_measured_endpoint_pause_is_not_resumed_or_cleaned_up(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            bridge = Mock(response_unknown=False)
            paused = {
                "state": "PAUSED_HOLD", "active": None, "fault": None,
                "pause_reason": "Measured waypoint not reached: FK error 7.05 mm",
                "pause_strategy": "retain_existing_goals",
                "last_endpoint_evidence": {
                    "encoder_endpoint_reached": False,
                    "desired_physical_fk_error_mm": 7.05,
                    "z_error_mm": 5.34,
                    "nonresponding_joints": ["elbow_flex"],
                },
                "static_compensation_blocked": True,
            }
            runtime._request = Mock(return_value=paused)
            runtime._fk = Mock(return_value=np.array([231.5, -4.1, 27.1]))
            runtime._new_bridge = Mock()

            with self.assertRaisesRegex(TurnStopped, "编码器未到位"):
                runtime._wait_body(bridge, {"ENGAGED_HOLD"}, "refined-hover")

            runtime._request.assert_called_once_with(bridge, "observe")
            self.assertFalse(runtime.motion_unknown)
            self.assertIsNotNone(runtime.motion_hold_reason)
            cleanup = runtime._cleanup()
            self.assertFalse(cleanup["attempted"])
            runtime._new_bridge.assert_not_called()

    def test_recorded_false_completion_cannot_start_another_xy_correction(self):
        # Both real retry-04 receipts claimed ENGAGED_HOLD after a horizontal
        # request had actually lowered the tool. The third case isolates Z
        # drift below the otherwise acceptable 5 mm Cartesian tolerance.
        cases = [
            ([-.28452436, -4.23922640, 0], [-4.19641939, -1.75164158, -5.34213456]),
            ([3.91189503, -2.48758482, 0], [-7.02459613, .10240041, -11.70158147]),
            ([0, -4, 0], [0, -4, -4]),
        ]
        for delta, actual_delta in cases:
            with self.subTest(delta=delta), tempfile.TemporaryDirectory() as folder:
                runtime = runtime_shell(folder)
                bridge = Mock(response_unknown=False)
                runtime._new_bridge = Mock(return_value=bridge)
                runtime._adopt = Mock(return_value={"state": "OPEN_HOLD"})
                runtime._request = Mock(return_value={})
                runtime._wait_body = Mock(return_value={"state": "OPEN_HOLD"})
                before = np.array([235.71481039, -2.39218928, 32.44660655])
                after = before + actual_delta
                runtime._fk = Mock(side_effect=[before, after] * 3)
                runtime.observe_pose = Mock(return_value=before.copy())

                with self.assertRaisesRegex(TurnStopped, "编码器终点未通过"):
                    runtime.move_xy(before[:2] + delta[:2], "refined-hover",
                                    require_open=True, tolerance_mm=2.0)

                self.assertEqual(runtime._request.call_count, 1)
                bridge.close.assert_called_once_with()
                self.assertFalse(runtime._cleanup()["attempted"])
                self.assertFalse(any(c.args[0] == "motion_receipt"
                                     for c in runtime.event.call_args_list))

    def test_hardware_fault_retains_first_fault_without_cleanup_motion(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            bridge = Mock(response_unknown=False)
            runtime._request = Mock(return_value={
                "state": "FAULT_READONLY", "active": None,
                "fault": "wrist_roll persistent Status=1",
            })
            runtime._new_bridge = Mock()

            with self.assertRaisesRegex(TurnStopped, "硬件故障"):
                runtime._wait_body(bridge, {"GRIP_HOLD"}, "transfer")

            self.assertFalse(runtime._cleanup()["attempted"])
            runtime._new_bridge.assert_not_called()
            self.assertIn("wrist_roll", runtime.motion_hold_reason)

    def test_original_approach_aligns_roll_then_descends_to_grasp(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            origin = np.array([240.0, 15.0])
            runtime._recover_nominal_standby = Mock(
                return_value=np.array([205.0, 0.0, 150.0]))
            runtime.move_xy = Mock()
            runtime.move_z = Mock()
            order = Mock()
            order.attach_mock(runtime.move_z, "z")
            order.attach_mock(runtime.move_xy, "xy")
            runtime.locate = Mock(return_value={"object_xy_mm": origin.tolist()})
            runtime._align_wrist_roll = Mock(return_value={"visible": True})
            runtime.wrist_observe = Mock(return_value={"visible": True})
            runtime._preclose_y_refine = Mock(return_value={"visible": True})
            runtime.observe_pose = Mock(return_value=np.array([240.0, 15.0, -17.5]))

            refined, pose = runtime._approach(origin)

            calibrated = origin + SUCCESS_TOOL_FROM_BLOCK_XY_MM
            self.assertEqual(order.method_calls[:2], [
                call.z(35.0, "approach-working-height", require_open=True,
                       tolerance_mm=3.0,
                       speed_scale=FAST_BODY_SPEED_SCALE),
                call.xy(origin, "coarse-hover", require_open=True,
                        compensate_static_error=True,
                        speed_scale=FAST_BODY_SPEED_SCALE),
            ])
            self.assertEqual(runtime.move_z.call_args_list, [
                call(35.0, "approach-working-height", require_open=True,
                     tolerance_mm=3.0,
                     speed_scale=FAST_BODY_SPEED_SCALE),
                call(-9.0, "pregrasp-height", require_open=True),
                call(-9.0, "pregrasp-height-reset", require_open=True,
                     maximum_step_mm=8.0, tolerance_mm=2.0),
                call(-17.5, "grasp-height", require_open=True,
                     maximum_step_mm=8.0, tolerance_mm=2.0),
                call(-17.5, "grasp-height-reset", require_open=True,
                     maximum_step_mm=8.0, tolerance_mm=3.0),
            ])
            self.assertEqual(
                [row.args[1] for row in runtime.move_xy.call_args_list],
                ["coarse-hover", "refined-hover", "pregrasp-planar-recovery",
                 "calibrated-grasp-offset", "grasp-planar-recovery"])
            for index, row in enumerate(runtime.move_xy.call_args_list):
                expected = calibrated if index in {3, 4} else origin
                np.testing.assert_allclose(row.args[0], expected)
                self.assertTrue(row.kwargs["require_open"])
                self.assertTrue(row.kwargs["compensate_static_error"])
            self.assertEqual(runtime._align_wrist_roll.call_count, 2)
            runtime.wrist_observe.assert_called_once_with(
                "calibrated-offset-observe")
            np.testing.assert_allclose(refined, calibrated)
            np.testing.assert_allclose(pose, [240.0, 15.0, -17.5])

    def test_limited_xy_forwards_fast_scale_without_changing_step_cap(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            pose = np.array([0.0, 0.0, 35.0])
            calls = []
            runtime.observe_pose = Mock(side_effect=lambda: pose.copy())

            def move_once(delta, label, *, require_open,
                          speed_scale=1.0, compensate_static_error=True):
                calls.append((np.asarray(delta).copy(), speed_scale))
                pose[:] = pose + delta
                return pose.copy()

            runtime.move_once = Mock(side_effect=move_once)
            result = runtime._limited_xy(
                np.array([40.0, 0.0]), "coarse", require_open=True,
                step_cap_mm=50.0, attempts=2, tolerance_mm=3.0,
                speed_scale=FAST_BODY_SPEED_SCALE)

            np.testing.assert_allclose(result, [40.0, 0.0, 35.0])
            self.assertEqual(len(calls), 1)
            np.testing.assert_allclose(calls[0][0], [40.0, 0.0, 0.0])
            self.assertEqual(calls[0][1], 2.0)

    def test_preclose_wrist_observation_never_drives_xy(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            observation = {
                **good_wrist(),
                "visible": True,
                "median_center_px": [277.0, 224.0],
                "median_box_area_px": 11124.0,
                "stable": True,
                "reference_gate_passed": True,
                "table_grid_roll_deg": 1.0,
                "grid_roll_spread_deg": .5,
            }
            runtime.wrist_observe = Mock(return_value=observation)
            runtime.move_once = Mock()

            result = runtime._preclose_y_refine()

            self.assertIs(result, observation)
            runtime.wrist_observe.assert_called_once_with(
                "preclose-observe", reference=ANY, center_limit_px=18.0,
                area_ratio_min=.70, area_ratio_max=1.35)
            runtime.move_once.assert_not_called()
            runtime.event.assert_called_once_with(
                "preclose_grasp_geometry", verified=True,
                observation=observation, grid_roll_error_deg=1.0,
                interpretation=("the successful reference fixes the jaw corridor; "
                                "available grid lines refine the calibrated wrist pose"),
            )

    def test_visible_wrong_grip_view_stops_before_transport(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            observation = {
                "visible": True, "stable": True,
                "reference_gate_passed": False,
                "reference_gate_note": "center outside reference",
            }

            with self.assertRaisesRegex(TurnStopped, "未通过稳定夹持参考门"):
                runtime._accept_grip_view(observation, "抬升后")

    def test_occluded_grip_view_stops_without_releasing_a_possible_payload(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            observation = {
                "visible": False, "observed_frames": 0,
                "status": "occluded_or_not_detected",
            }

            runtime.holding_object = True
            with self.assertRaisesRegex(TurnStopped, "未通过稳定夹持参考门"):
                runtime._accept_grip_view(observation, "闭爪后")
            self.assertTrue(runtime.holding_object)
            self.assertFalse(runtime._cleanup()["attempted"])

    def test_wrist_roll_uses_successful_raw_anchor_and_grid_verification(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            runtime.wrist_observe = Mock(side_effect=[
                {**good_wrist(), "table_grid_roll_deg": 23.0,
                 "grid_roll_spread_deg": 1.0},
                {**good_wrist(), "table_grid_roll_deg": -2.0,
                 "grid_roll_spread_deg": 1.0},
            ])
            runtime.observe_hold = Mock(return_value={
                "actual": {
                    "goal_raw": {name: (2328 if name == "gripper" else 2000)
                                 for name in JOINTS},
                    "raw": {name: (2328 if name == "gripper" else 2000)
                            for name in JOINTS},
                    "status": {name: 0 for name in JOINTS},
                    "torque": {name: 1 for name in JOINTS},
                    "voltage_raw": {name: 48 for name in JOINTS},
                },
                "calibration_raw": {"wrist_roll": {"min": 0, "max": 4095}},
                "fault": None, "active": None,
            })
            runtime.observe_hold.return_value["actual"]["goal_raw"]["wrist_roll"] = 2488
            runtime._restore_wrist_roll = Mock(return_value=WRIST_ROLL_HORIZONTAL_RAW)

            result = runtime._align_wrist_roll()

            self.assertAlmostEqual(result["table_grid_roll_deg"], -2.0)
            runtime._restore_wrist_roll.assert_called_once_with(
                2488, WRIST_ROLL_HORIZONTAL_RAW, "wrist-roll-horizontal")
            aligned = [call for call in runtime.event.call_args_list
                       if call.args and call.args[0] == "wrist_roll_aligned"]
            self.assertEqual(len(aligned), 1)

    def test_missing_wrist_grid_does_not_prevent_calibrated_roll_motion(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            observation = {"visible": False, "status": "occluded_or_not_detected"}
            runtime.wrist_observe = Mock(side_effect=[observation, observation])
            runtime.observe_hold = Mock(return_value={
                "actual": {
                    "goal_raw": {name: (2328 if name == "gripper" else 2000)
                                  for name in JOINTS},
                    "raw": {name: (2328 if name == "gripper" else 2000)
                            for name in JOINTS},
                    "status": {name: 0 for name in JOINTS},
                    "torque": {name: 1 for name in JOINTS},
                    "voltage_raw": {name: 48 for name in JOINTS},
                },
                "calibration_raw": {"wrist_roll": {"min": 0, "max": 4095}},
                "fault": None, "active": None,
            })
            runtime.observe_hold.return_value["actual"]["goal_raw"]["wrist_roll"] = 2488
            runtime._restore_wrist_roll = Mock(return_value=WRIST_ROLL_HORIZONTAL_RAW)

            self.assertEqual(runtime._align_wrist_roll(), observation)
            runtime._restore_wrist_roll.assert_called_once_with(
                2488, WRIST_ROLL_HORIZONTAL_RAW, "wrist-roll-horizontal")
            self.assertIsNone(runtime.motion_hold_reason)
            self.assertEqual(runtime.event.call_args.args,
                             ("wrist_roll_raw_anchor_unverified",))

    def test_preclose_missing_or_failed_view_stops_before_close_and_cleanup(self):
        for observation in ({"visible": False},
                            {**good_wrist(), "reference_gate_passed": False}):
            with self.subTest(observation=observation), tempfile.TemporaryDirectory() as folder:
                runtime = runtime_shell(folder)
                runtime.hold_adopted = True
                runtime.wrist_observe = Mock(return_value=observation)
                runtime._new_bridge = Mock()
                with self.assertRaisesRegex(TurnStopped, "闭爪前腕部几何未通过"):
                    runtime._preclose_y_refine()
                self.assertFalse(runtime._cleanup()["attempted"])
                runtime._new_bridge.assert_not_called()

    def test_preclose_jaw_match_does_not_require_visible_grid_lines(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            observation = {key: value for key, value in good_wrist().items()
                           if key not in {"table_grid_roll_deg", "grid_roll_spread_deg",
                                          "grid_roll_frames"}}
            runtime.wrist_observe = Mock(return_value=observation)
            self.assertEqual(runtime._preclose_y_refine(), observation)
            self.assertIsNone(runtime.motion_hold_reason)

    def test_contact_then_failed_camera_never_tightens_lifts_or_opens(self):
        for observation in ({"visible": False},
                            {**good_wrist(), "reference_gate_passed": False}):
            with self.subTest(observation=observation), tempfile.TemporaryDirectory() as folder:
                runtime = runtime_shell(folder)
                bridge = Mock(response_unknown=False)
                runtime._new_bridge = Mock(return_value=bridge)
                runtime._adopt = Mock(return_value={"state": "ENGAGED_HOLD"})
                runtime._request = Mock(side_effect=[{}, {
                    "state": "GRIP_HOLD", "active": None,
                    "gripper_goal_raw": 2248, "actual": {"raw": {"gripper": 2259}},
                }])
                runtime.wrist_observe = Mock(return_value=observation)
                with self.assertRaises(TurnStopped):
                    runtime._close_and_lift()
                self.assertEqual([row.args[1] for row in runtime._request.call_args_list],
                                 ["close_gripper", "observe"])
                self.assertTrue(runtime.holding_object)
                self.assertFalse(runtime._cleanup()["attempted"])
                bridge.close.assert_called_once()

    def test_small_grid_residual_is_corrected_instead_of_stopping(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            runtime.wrist_observe = Mock(side_effect=[
                {**good_wrist(), "table_grid_roll_deg": -5.3,
                 "grid_roll_spread_deg": .3},
                {**good_wrist(), "table_grid_roll_deg": .4,
                 "grid_roll_spread_deg": .4},
            ])
            state = {
                "actual": {
                    "goal_raw": {name: (2328 if name == "gripper" else 2000)
                                  for name in JOINTS},
                    "raw": {name: (2328 if name == "gripper" else 2000)
                            for name in JOINTS},
                    "status": {name: 0 for name in JOINTS},
                    "torque": {name: 1 for name in JOINTS},
                    "voltage_raw": {name: 48 for name in JOINTS},
                },
                "calibration_raw": {"wrist_roll": {"min": 0, "max": 4095}},
                "fault": None, "active": None,
            }
            state["actual"]["goal_raw"]["wrist_roll"] = WRIST_ROLL_HORIZONTAL_RAW
            runtime.observe_hold = Mock(return_value=state)
            runtime._restore_wrist_roll = Mock()
            corrected_raw = WRIST_ROLL_HORIZONTAL_RAW + int(round(5.3*TICKS_PER_DEG))
            runtime._rotate_wrist_roll_once = Mock(return_value={
                "after_goal_raw": corrected_raw,
            })

            result = runtime._align_wrist_roll()

            self.assertAlmostEqual(result["table_grid_roll_deg"], .4)
            runtime._restore_wrist_roll.assert_not_called()
            runtime._rotate_wrist_roll_once.assert_called_once()
            self.assertAlmostEqual(
                runtime._rotate_wrist_roll_once.call_args.args[0], 5.3)
            self.assertEqual(runtime._rotate_wrist_roll_once.call_args.args[1],
                             "wrist-roll-grid-correct-1")

    def test_object_destinations_are_locked_as_ordered_absolute_waypoints(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            runtime._inside_calibrated_area = Mock(
                side_effect=[(True, 12.0, [1.0, 2.0]),
                             (True, 8.0, [3.0, 4.0])])
            plan = {
                "operation": "pick_transfer_place", "object": "blue",
                "frame": "robot_base", "place": "table",
                "moves": [{"dx_mm": -25.0, "dy_mm": 0.0},
                          {"dx_mm": 0.0, "dy_mm": 25.0}],
            }

            result = runtime._validate_waypoints(plan, np.array([250.0, 10.0]))

            self.assertEqual(result, [[225.0, 10.0], [225.0, 35.0]])
            self.assertEqual(runtime._inside_calibrated_area.call_count, 2)
            event = runtime.event.call_args
            self.assertEqual(event.args, ("locked_object_waypoints",))
            self.assertEqual(event.kwargs["origin_xy_mm"], [250.0, 10.0])
            self.assertEqual(event.kwargs["waypoints"][1]["base_xy_mm"], [225.0, 35.0])

    def test_known_prewrite_rejection_retries_with_a_smaller_step(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            pose = np.array([0.0, 0.0, 10.0])
            requests = []

            def observe_pose():
                return pose.copy()

            def move_once(delta, label, *, require_open,
                          compensate_static_error=True, speed_scale=1.0):
                requests.append(np.asarray(delta, dtype=float).copy())
                if len(requests) == 1:
                    raise RuntimeError(
                        "Relative waypoint exceeds session joint/orientation budget")
                pose[:] = pose + delta
                return pose.copy()

            runtime.observe_pose = observe_pose
            runtime.move_once = move_once

            result = runtime.move_xy(np.array([25.0, 0.0]), "coarse",
                                     require_open=True)

            self.assertLessEqual(abs(result[0]-25.0), 3.0)
            self.assertAlmostEqual(np.linalg.norm(requests[0]), 20.0)
            self.assertTrue(all(np.linalg.norm(row) <= 10.0001 for row in requests[1:]))
            runtime.event.assert_any_call(
                "known_planning_rejection", label="coarse", retry=1,
                error="Relative waypoint exceeds session joint/orientation budget")

    def test_ask_and_ignore_finish_without_any_motion_or_cleanup(self):
        cases = [
            ({"operation": "ask", "question": "请补充单位。"}, "clarify"),
            ({"operation": "ignore"}, "ignored"),
        ]
        for plan, expected in cases:
            with self.subTest(plan=plan), tempfile.TemporaryDirectory() as folder:
                runtime = runtime_shell(folder)
                runtime.plan_audio = Mock(return_value=(
                    "测试转写", dict(plan), dict(plan), {"object_xy_mm": [250, 10]}))
                runtime._validate_waypoints = Mock(
                    side_effect=AssertionError("motion path must not be built"))
                runtime._cleanup = Mock(
                    side_effect=AssertionError("no cleanup motion is needed"))

                receipt = runtime.run_audio(b"offline-audio")

                self.assertEqual(receipt["status"], expected)
                runtime._validate_waypoints.assert_not_called()
                runtime._cleanup.assert_not_called()
                self.assertEqual(runtime.journal.finished[0][0], expected)

    def test_c02_followup_binds_current_transcript_as_dialogue_answer(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            runtime.locate = Mock(return_value={
                "object_xy_mm": [250.0, 10.0], "uncertainty_mm": 6.0})
            captured = {}

            class FakeAccess:
                def transcribe(self, audio, approved_once):
                    self.audio = audio
                    self.approved_once = approved_once
                    return "毫米。"

                def chat_json(self, prompt, payload, key, approved_once):
                    captured["payload"] = payload
                    return {"operation": "ignore"}

            def fake_payload(text, scene, dialogue=None, **limits):
                captured["text"] = text
                captured["dialogue"] = dialogue
                captured["scene"] = scene
                captured["limits"] = limits
                return {"runtime": "payload"}

            prior = {"command": "把蓝色木块向前移动五。",
                     "question": "请补充距离单位。"}
            with (patch("arm_lab.tabletop_turn_runtime.ModelAccess",
                        return_value=FakeAccess()),
                  patch("arm_lab.tabletop_turn_runtime.campus_api_key",
                        return_value="local-test-key"),
                  patch("arm_lab.tabletop_turn_runtime.planning_payload",
                        side_effect=fake_payload),
                  patch("arm_lab.tabletop_turn_runtime.normalize_plan",
                        return_value={"operation": "ignore"})):
                transcript, _, normalized, _ = runtime.plan_audio(
                    b"offline-audio", dialogue=prior)

            self.assertEqual(transcript, "毫米。")
            self.assertEqual(normalized, {"operation": "ignore"})
            self.assertEqual(captured["dialogue"], {
                "command": prior["command"],
                "question": prior["question"],
                "answer": "毫米。",
            })

    def test_known_failure_runs_cleanup_and_preserves_its_receipt(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            plan = {
                "operation": "pick_transfer_place", "object": "blue",
                "frame": "robot_base", "place": "table",
                "moves": [{"dx_mm": 10.0, "dy_mm": 0.0}],
            }
            runtime.plan_audio = Mock(return_value=(
                "向前十毫米", plan, plan, {"object_xy_mm": [250.0, 10.0]}))
            runtime._validate_waypoints = Mock(
                side_effect=TurnStopped("终点超出当前标定区"))
            runtime._cleanup = Mock(return_value={
                "attempted": True, "completed": True,
                "final_fk_mm": [205.0, 0.0, 20.0],
            })

            receipt = runtime.run_audio(b"offline-audio")

            self.assertEqual(receipt["status"], "stopped")
            self.assertTrue(receipt["cleanup"]["completed"])
            runtime._cleanup.assert_called_once_with()
            final = runtime.journal.finished[0]
            self.assertEqual(final[0], "stopped")
            self.assertTrue(final[2]["cleanup"]["completed"])

    def test_initial_vision_failure_does_not_open_hardware_for_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            runtime.last_transcript = ""
            runtime.plan_audio = Mock(side_effect=TurnStopped("Blue region too small"))
            runtime._new_bridge = Mock()

            receipt = runtime.run_audio(b"saved-audio")

            self.assertEqual(receipt["status"], "stopped")
            self.assertFalse(receipt["cleanup"]["attempted"])
            runtime._new_bridge.assert_not_called()


if __name__ == "__main__":
    unittest.main()
