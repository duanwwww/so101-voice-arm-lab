import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

from arm_lab.tabletop_outcome import (evaluate_tabletop_outcome,
                                     tool_targets_from_locked_objects)
from arm_lab.tabletop_turn_runtime import SUCCESS_TOOL_FROM_BLOCK_XY_MM
from arm_lab.turn_task import normalized_waypoints
from tests.test_tabletop_turn_runtime import runtime_shell, good_wrist

ROOT = Path(__file__).resolve().parents[1]


class TabletopOutcomeTests(unittest.TestCase):
    def outcome(self, **overrides):
        values = dict(initial_xy=[250, 10], final_xy=[260, 10], target_xy=[260, 10],
                      initial_uncertainty_mm=.5, final_uncertainty_mm=.5,
                      grip_visual_confirmed=True, independent_lift_verified=True,
                      release_verified=True, returned_to_standby=True)
        values.update(overrides)
        return evaluate_tabletop_outcome(**values)

    def test_success_requires_all_evidence_not_just_correct_final_position(self):
        self.assertEqual(self.outcome()["status"], "completed")
        for name in ("grip_visual_confirmed", "independent_lift_verified",
                     "release_verified", "returned_to_standby"):
            with self.subTest(name=name):
                result = self.outcome(**{name: False})
                self.assertEqual(result["status"], "unverified")
                self.assertFalse(result["task_success_verified"])
                self.assertIn(name, result["unverified_reasons"])

    def test_both_observation_errors_count_and_small_unresolved_motion_cannot_pass(self):
        result = self.outcome(initial_uncertainty_mm=6, final_uncertainty_mm=6)
        self.assertEqual(result["error_plus_uncertainty_mm"], 12)
        self.assertEqual(result["status"], "unverified")
        result = self.outcome(final_xy=[250, 10], target_xy=[251, 10])
        self.assertEqual(result["placement_accuracy_status"], "pass")
        self.assertFalse(result["object_displacement_verified"])
        self.assertEqual(result["status"], "unverified")

    def test_invalid_uncertainty_never_becomes_a_success(self):
        for value in (-1, float("nan"), float("inf"), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.outcome(initial_uncertainty_mm=value)

    def test_clearly_wrong_placement_is_failed_even_after_successful_execution(self):
        result = self.outcome(final_xy=[200, 10], initial_uncertainty_mm=6,
                              final_uncertainty_mm=8)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["placement_accuracy_status"], "fail")
        self.assertFalse(result["task_success_verified"])

    def test_saved_completed_log_is_reclassified_without_changing_the_source(self):
        from scripts.replay_tabletop_evidence import TURN_LOG, replay_turn_log
        if not TURN_LOG.is_file():
            self.skipTest("Local historical turn log is unavailable")
        original = TURN_LOG.read_bytes()
        row = replay_turn_log(TURN_LOG)
        self.assertEqual(row["status"], "replayed", row)
        self.assertEqual(row["old_status"], "completed")
        self.assertEqual(row["outcome"]["status"], "failed")
        self.assertAlmostEqual(row["outcome"]["placement_error_norm_mm"], 61.691310052)
        self.assertGreater(row["outcome"]["placement_error_lower_bound_mm"], 46)
        self.assertEqual(TURN_LOG.read_bytes(), original)

    def test_recorded_lift_drift_does_not_shift_locked_multisegment_targets(self):
        record = json.loads((ROOT / "results/real_voice_e2e_20261130/summary.json")
                            .read_text(encoding="utf-8"))
        drift = np.array(record["motion"]["lift_encoder_fk_delta_mm"][:2])
        origin = np.array(record["alignment"]["grasp_baseline_fk_mm"][:2])
        plan = {"operation": "pick_transfer_place", "object": "blue",
                "frame": "robot_base", "place": "table",
                "moves": [{"dx_mm": -25., "dy_mm": 0.},
                          {"dx_mm": 0., "dy_mm": 25.}]}
        locked = normalized_waypoints(plan, origin.tolist())
        offset = SUCCESS_TOOL_FROM_BLOCK_XY_MM
        actual = tool_targets_from_locked_objects(locked, offset)
        old_rebased = np.asarray(normalized_waypoints(plan, (origin+offset+drift).tolist()))
        np.testing.assert_allclose(np.array(actual) - old_rebased, [-drift, -drift])
        np.testing.assert_allclose(actual[0], origin + [-25, 0] + offset)
        np.testing.assert_allclose(actual[1], origin + [-25, 25] + offset)
        self.assertEqual(locked, normalized_waypoints(plan, origin.tolist()))

    def test_runtime_keeps_pre_lift_targets_and_reports_unverified_after_execution(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            origin = np.array([250., 10.])
            plan = {"operation": "pick_transfer_place", "moves": [
                {"dx_mm": 10., "dy_mm": 0.}]}
            runtime._validate_waypoints = Mock(return_value=[[260., 10.]])
            runtime._approach = Mock(return_value=(
                origin+SUCCESS_TOOL_FROM_BLOCK_XY_MM, np.array([248., 14., -17.5])))
            runtime._close_and_lift = Mock(return_value=(np.array([244., 12., -8.]), 2238))
            runtime.grip_visual_confirmed = True
            runtime._transfer = Mock()
            runtime.move_z = Mock()
            runtime.wrist_observe = Mock(return_value=good_wrist())
            runtime.fixed_presence = Mock()
            runtime._open = Mock()
            runtime._standby = Mock(return_value=np.array([205., 0., 35.]))
            runtime.locate = Mock(return_value={"object_xy_mm": [260., 10.], "uncertainty_mm": .5})

            receipt = runtime._run_planned(lambda: (
                "向前十毫米", plan, plan,
                {"object_xy_mm": origin.tolist(), "uncertainty_mm": .5}))

            np.testing.assert_allclose(runtime._transfer.call_args.args[0],
                                       [[260., 10.]+SUCCESS_TOOL_FROM_BLOCK_XY_MM])
            self.assertEqual(receipt["status"], "unverified")
            self.assertTrue(receipt["execution_completed"])
            self.assertFalse(receipt["physical_grasp_and_move_verified"])
            self.assertIn("independent_lift_verified", receipt["unverified_reasons"])
            self.assertEqual(runtime.journal.finished[0][0], "unverified")

    def test_failed_transfer_view_stops_before_next_segment(self):
        with tempfile.TemporaryDirectory() as folder:
            runtime = runtime_shell(folder)
            runtime.holding_object = True
            runtime.hold_adopted = True
            runtime.observe_pose = Mock(return_value=np.array([250., 10., 10.]))
            runtime.move_xy = Mock(return_value=np.array([260., 10., 10.]))
            runtime.wrist_observe = Mock(return_value={**good_wrist(), "visible": False})
            runtime._open = Mock()
            with self.assertRaisesRegex(Exception, "未通过稳定夹持参考门"):
                runtime._transfer([[260, 10], [260, 20]], 10.)
            self.assertEqual(runtime.move_xy.call_count, 1)
            self.assertFalse(runtime._cleanup()["attempted"])
            runtime._open.assert_not_called()


if __name__ == "__main__":
    unittest.main()
