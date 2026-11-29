"""Deterministic turn tests with nonideal feedback; no physical devices."""
import math
import unittest
from copy import deepcopy

from arm_lab.turn_flow import TurnConfig, TurnFlow


def plan(*moves):
    return {"operation": "pick_transfer_place", "object": "blue", "frame": "robot_base",
            "moves": [{"dx_mm": x, "dy_mm": y} for x, y in moves], "place": "table"}


class FakeMotion:
    def __init__(self):
        self.xyz = [0.0, 0.0, 20.0]
        self.block = [0.0, 0.0]
        self.goal = 2328
        self.mode = "OPEN_HOLD"
        self.carrying = False
        self.commands = []
        self.resume_count = 0
        self.partial_once = False
        self.partial_used = False
        self.unknown_once = False
        self.close_unknown = False
        self.close_paused = False
        self.sag = 0.0
        self.sag_used = False
        self.stall = False
        self.fault = None

    def state(self):
        return {"xyz_mm": list(self.xyz), "held": True, "gripper_goal_raw": self.goal,
                "state": self.mode, "fault": self.fault}

    def move_relative(self, dx, dy, dz, command_id):
        self.commands.append({"kind": "move", "id": command_id, "delta": [dx, dy, dz],
                              "before": list(self.xyz), "carrying": self.carrying,
                              "goal": self.goal})
        delta = [dx, dy, dz]
        factor = 0.0 if self.stall else 1.0
        partial = self.partial_once and not self.partial_used and self.carrying and bool(dx or dy)
        if partial:
            factor = .5
            self.partial_used = True
        self.xyz = [self.xyz[i] + factor * delta[i] for i in range(3)]
        if self.carrying and (dx or dy) and self.sag and not self.sag_used:
            self.xyz[2] -= self.sag
            self.sag_used = True
        if self.unknown_once:
            self.unknown_once = False
            return {"outcome": "unknown"}
        if partial:
            self.mode = "PAUSED_HOLD"
            return {"outcome": "paused_known", **self.state()}
        return {"outcome": "completed", **self.state()}

    def resume_known_hold(self):
        assert self.mode == "PAUSED_HOLD"
        self.resume_count += 1
        self.mode = "GRIP_HOLD" if self.carrying else "OPEN_HOLD"
        return self.state()

    def close_once(self, command_id):
        self.commands.append({"kind": "close", "id": command_id})
        self.carrying = True
        self.goal = 2238
        self.mode = "GRIP_HOLD"
        if self.close_unknown:
            return {"outcome": "unknown"}
        if self.close_paused:
            self.mode = "PAUSED_HOLD"
            return {"outcome": "paused_known", **self.state()}
        return {"outcome": "completed", "grip_contact": True, **self.state()}

    def open_once(self, command_id, supported_object):
        assert supported_object
        self.commands.append({"kind": "open", "id": command_id})
        self.block = list(self.xyz[:2])
        self.carrying = False
        self.goal = 2328
        self.mode = "OPEN_HOLD"
        return {"outcome": "completed", **self.state()}


class FakeVision:
    def __init__(self, motion):
        self.motion = motion
        self.locations = []
        self.support = True
        self.gripped = True
        self.independent_lift = True

    def locate(self):
        self.locations.append(list(self.motion.block))
        return {"object_xy_mm": list(self.motion.block), "uncertainty_mm": .2,
                "target_on_table": True, "frame_id": str(len(self.locations))}

    def grip_ok(self):
        return self.gripped and self.motion.carrying

    def lift_ok(self):
        return self.independent_lift and self.motion.carrying and self.motion.xyz[2] >= 8

    def support_ok(self, expected_xy):
        return {"pass": self.support and abs(self.motion.xyz[2]) <= 3,
                "kind": "fake_table_support"}

    def placement_ok(self, expected_xy):
        error = math.dist(self.motion.block, expected_xy)
        return {"pass": not self.motion.carrying and error + .2 <= 5,
                "object_xy_mm": list(self.motion.block), "uncertainty_mm": .2,
                "error_mm": error}


class TurnFlowTests(unittest.TestCase):
    def setUp(self):
        self.motion = FakeMotion()
        self.vision = FakeVision(self.motion)
        self.flow = TurnFlow(self.motion, self.vision, TurnConfig(
            grasp_z_mm=0, grasp_height_provenance="fake calibrated table fixture"))

    def test_two_ordered_segments_use_one_grip_and_original_targets(self):
        result = self.flow.run("compound", plan((-25, 0), (0, 25)))
        self.assertEqual(result["status"], "success", result.get("message"))
        self.assertEqual(result["object_waypoints_xy_mm"], [[-25, 0], [-25, 25]])
        self.assertEqual([c["kind"] for c in self.motion.commands].count("close"), 1)
        self.assertEqual([c["kind"] for c in self.motion.commands].count("open"), 1)
        stages = [e for e in result["events"] if e["kind"] == "segment_complete"]
        self.assertEqual([e["index"] for e in stages], [1, 2])
        self.assertLessEqual(math.dist(self.motion.block, [-25, 25]), 5)
        moving = [c for c in self.motion.commands if c["kind"] == "move" and c["carrying"]]
        self.assertTrue(all(c["goal"] == 2238 for c in moving))
        self.assertTrue(result["physical_lift_independently_verified"])

    def test_every_turn_relocates_and_task_id_is_idempotent(self):
        first = self.flow.run("one", plan((10, 0)))
        self.assertEqual(first["status"], "success")
        command_count = len(self.motion.commands)
        self.assertEqual(self.flow.run("one", plan((10, 0))), first)
        self.assertEqual(len(self.motion.commands), command_count)
        with self.assertRaises(ValueError):
            self.flow.run("one", plan((-10, 0)))
        self.motion.block = [20.0, 5.0]
        second = self.flow.run("two", plan((-10, 0)))
        self.assertEqual(second["status"], "success", second.get("message"))
        self.assertEqual(second["object_start_xy_mm"], [20, 5])
        self.assertEqual(second["expected_object_final_xy_mm"], [10, 5])

    def test_partial_motion_recovery_uses_remaining_displacement(self):
        self.motion.partial_once = True
        result = self.flow.run("partial", plan((-25, 0)))
        self.assertEqual(result["status"], "success", result.get("message"))
        self.assertEqual(self.motion.resume_count, 1)
        self.assertEqual(result["soft_recoveries"], 1)
        rows = [c for c in self.motion.commands if c["kind"] == "move" and c["delta"][0]]
        self.assertLessEqual(abs(self.motion.block[0] + 25), 3)
        self.assertEqual(rows[0]["delta"], [-25, 0, 0])
        self.assertNotEqual(rows[0]["id"], rows[1]["id"])
        self.assertEqual(result["object_waypoints_xy_mm"], [[-25, 0]])

    def test_horizontal_sag_is_corrected_before_next_horizontal_step(self):
        self.motion.sag = 6.0
        result = self.flow.run("sag", plan((25, 0)))
        self.assertEqual(result["status"], "success", result.get("message"))
        rows = [c for c in self.motion.commands if c["kind"] == "move" and c["carrying"]]
        first_horizontal = next(i for i, c in enumerate(rows) if c["delta"][0])
        self.assertGreater(rows[first_horizontal + 1]["delta"][2], 0)
        self.assertEqual(rows[first_horizontal + 1]["delta"][:2], [0, 0])

    def test_smaller_configured_horizontal_limit_applies_to_residuals(self):
        flow = TurnFlow(self.motion, self.vision,
                        TurnConfig(grasp_z_mm=0,
                                   grasp_height_provenance="fake calibrated table fixture",
                                   max_horizontal_step_mm=5))
        result = flow.run("short-steps", plan((14, 0)))
        self.assertEqual(result["status"], "success", result.get("message"))
        moves = [c for c in self.motion.commands if c["kind"] == "move"]
        self.assertTrue(all(math.hypot(*c["delta"][:2]) <= 5 for c in moves))

    def test_unknown_motion_does_not_resend_or_open(self):
        self.motion.unknown_once = True
        result = self.flow.run("unknown", plan((10, 0)))
        self.assertEqual(result["status"], "stopped")
        self.assertEqual(len(self.motion.commands), 1)
        self.assertIn("no resend", result["message"])
        self.assertEqual(self.motion.resume_count, 0)

    def test_unknown_or_paused_closing_never_tightens_again(self):
        for mode in ("close_unknown", "close_paused"):
            with self.subTest(mode=mode):
                motion = FakeMotion()
                setattr(motion, mode, True)
                result = TurnFlow(motion, FakeVision(motion), {
                    "grasp_z_mm": 0,
                    "grasp_height_provenance": "fake calibrated table fixture",
                }).run(mode, plan((10, 0)))
                self.assertEqual(result["status"], "stopped")
                kinds = [c["kind"] for c in motion.commands]
                self.assertEqual(kinds.count("close"), 1)
                self.assertNotIn("open", kinds)
                self.assertEqual(motion.resume_count, 0)

    def test_no_progress_stops_with_finite_commands(self):
        self.motion.stall = True
        result = self.flow.run("stall", plan((10, 0)))
        self.assertEqual(result["status"], "stopped")
        self.assertIn("did not improve", result["message"])
        self.assertLessEqual(len(self.motion.commands), 2)

    def test_no_support_does_not_open(self):
        self.vision.support = False
        result = self.flow.run("unsupported", plan((10, 0)))
        self.assertEqual(result["status"], "stopped")
        self.assertIn("Support evidence", result["message"])
        self.assertNotIn("open", [c["kind"] for c in self.motion.commands])
        self.assertTrue(self.motion.carrying)

    def test_missing_independent_lift_is_not_reported_as_measured(self):
        class ProxyVision:
            def __init__(self, vision):
                self.locate = vision.locate
                self.grip_ok = vision.grip_ok
                self.support_ok = vision.support_ok
                self.placement_ok = vision.placement_ok

        result = TurnFlow(self.motion, ProxyVision(self.vision), {
            "grasp_z_mm": 0,
            "grasp_height_provenance": "fake calibrated table fixture",
        }).run("proxy", plan((10, 0)))
        self.assertEqual(result["status"], "unverified")
        self.assertFalse(result["physical_lift_independently_verified"])
        self.assertTrue(any(e.get("method") == "encoder_fk_and_wrist_grip_proxy" for e in result["events"]))

    def test_invalid_normalized_plan_fails_before_movement(self):
        bad_plans = [plan((True, 0)), plan((51, 0)), plan((25, 25)),
                     plan((50, 0), (-50, 0), (10, 0))]
        for i, bad in enumerate(bad_plans):
            result = self.flow.run(f"bad-{i}", bad)
            self.assertEqual(result["status"], "stopped")
        self.assertFalse(self.motion.commands)

    def test_hardware_fault_stops_before_any_action(self):
        self.motion.fault = "persistent voltage protection"
        result = self.flow.run("fault", plan((10, 0)))
        self.assertEqual(result["status"], "stopped")
        self.assertFalse(self.motion.commands)

    def test_adapter_pass_cannot_override_actual_object_error(self):
        self.vision.placement_ok = lambda expected_xy: {
            "pass": True, "object_xy_mm": [1000, 1000], "uncertainty_mm": .2}
        result = self.flow.run("wrong-final", plan((10, 0)))
        self.assertEqual(result["status"], "stopped")
        self.assertIn("error plus uncertainty", result["message"])

    def test_unknown_resume_does_not_continue_motion(self):
        self.motion.partial_once = True
        self.motion.resume_known_hold = lambda: {"outcome": "unknown"}
        result = self.flow.run("unknown-resume", plan((25, 0)))
        self.assertEqual(result["status"], "stopped")
        self.assertIn("resume result is unknown", result["message"])
        self.assertEqual([c["kind"] for c in self.motion.commands].count("open"), 0)

    def test_arm_hold_without_grip_contact_cannot_start_transport(self):
        original_close = self.motion.close_once

        def incomplete_close(command_id):
            result = original_close(command_id)
            self.motion.mode = "ENGAGED_HOLD"
            result["state"] = "ENGAGED_HOLD"
            return result

        self.motion.close_once = incomplete_close
        result = self.flow.run("no-contact", plan((10, 0)))
        self.assertEqual(result["status"], "stopped")
        self.assertIn("GRIP_HOLD", result["message"])
        close_at = next(i for i, c in enumerate(self.motion.commands) if c["kind"] == "close")
        self.assertEqual(len(self.motion.commands), close_at + 1)

    def test_missing_table_or_contact_evidence_fails_closed(self):
        self.vision.locate = lambda: {
            "object_xy_mm": [0.0, 0.0], "uncertainty_mm": .2,
        }
        result = self.flow.run("missing-table", plan((10, 0)))
        self.assertEqual(result["status"], "stopped")
        self.assertIn("Target-on-table", result["message"])
        self.assertEqual(self.motion.commands, [])

        motion = FakeMotion()
        vision = FakeVision(motion)
        original_close = motion.close_once
        def no_contact_field(command_id):
            value = original_close(command_id)
            value.pop("grip_contact")
            return value
        motion.close_once = no_contact_field
        flow = TurnFlow(motion, vision, TurnConfig(
            grasp_z_mm=0, grasp_height_provenance="fake calibrated table fixture"))
        result = flow.run("missing-contact", plan((10, 0)))
        self.assertEqual(result["status"], "stopped")
        self.assertIn("contact evidence", result["message"])
        self.assertNotIn("open", [row["kind"] for row in motion.commands])

    def test_grasp_height_requires_calibration_provenance(self):
        with self.assertRaisesRegex(ValueError, "grasp_height_provenance"):
            TurnConfig(grasp_z_mm=0)


if __name__ == "__main__":
    unittest.main()
