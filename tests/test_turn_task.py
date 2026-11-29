"""Offline task-contract tests: no audio model, network, camera or serial I/O."""
from copy import deepcopy
import json
from pathlib import Path
import unittest

from arm_lab.turn_task import (TURN_TASK_PROMPT, normalize_plan,
                               normalized_waypoints, planning_payload)


ROOT = Path(__file__).resolve().parents[1]


def task(*moves):
    return {"operation": "pick_transfer_place", "object": "blue", "frame": "robot_base",
            "moves": list(moves or [{"direction": "forward", "value": 10, "unit": "mm"}]),
            "place": "table"}


class TurnTaskTests(unittest.TestCase):
    def test_ten_manifest_oracles_convert_units_and_keep_segment_order(self):
        suite = json.loads((ROOT / "configs" / "real_voice_e2e.json").read_text(encoding="utf-8"))
        self.assertEqual(len(suite["core_cases"]), 10)
        for case in suite["core_cases"]:
            with self.subTest(case=case["id"]):
                original = deepcopy(case["expected"])
                plan = normalize_plan(case["expected"], grid_pitch_mm=50)
                targets = normalized_waypoints(plan, [100, 200])
                self.assertEqual(targets[-1], [100 + case["expected_delta_mm"][0],
                                              200 + case["expected_delta_mm"][1]])
                if "expected_waypoints_from_object_start_mm" in case:
                    self.assertEqual(targets, [[100 + p[0], 200 + p[1]]
                                              for p in case["expected_waypoints_from_object_start_mm"]])
                self.assertEqual(case["expected"], original)
                # The expected answer above is only a scoring fixture.  It
                # must not be sent through the runtime planning payload.
                payload = planning_payload(case["reference"], {
                    "objects": [{"id": "blue_1", "color": "blue"}],
                    "expected": case["expected"], "allowed_recipe": case["expected"],
                    "reference": "SECRET_ORACLE",
                })
                self.assertEqual(set(payload), {"command", "scene", "capabilities"})
                self.assertNotIn("SECRET_ORACLE", json.dumps(payload))
                self.assertNotIn("moves", payload["capabilities"])

    def test_compound_destinations_are_from_object_origin_and_stay_ordered(self):
        plan = normalize_plan(task(
            {"direction": "backward", "value": 25, "unit": "mm"},
            {"direction": "left", "value": 2.5, "unit": "cm"}))
        self.assertEqual(plan["moves"], [{"dx_mm": -25.0, "dy_mm": 0.0},
                                         {"dx_mm": 0.0, "dy_mm": 25.0}])
        targets = normalized_waypoints(plan, [230.0, -20.0])
        self.assertEqual(targets, [[205.0, -20.0], [205.0, 5.0]])
        targets[0][0] = 0
        self.assertEqual(normalized_waypoints(plan, [230.0, -20.0]),
                         [[205.0, -20.0], [205.0, 5.0]])

    def test_grid_needs_explicit_scale_and_two_grids_do_not_bypass_limit(self):
        one_grid = task({"direction": "left", "value": 1, "unit": "grid"})
        with self.assertRaises(ValueError):
            normalize_plan(one_grid)
        self.assertEqual(normalize_plan(one_grid, grid_pitch_mm=50)["moves"],
                         [{"dx_mm": 0.0, "dy_mm": 50.0}])
        with self.assertRaises(ValueError):
            normalize_plan(task({"direction": "left", "value": 2, "unit": "grid"}), grid_pitch_mm=50)

    def test_cumulative_distance_counts_backtracking_not_net_displacement(self):
        with self.assertRaisesRegex(ValueError, "cumulative"):
            normalize_plan(task(*[
                {"direction": direction, "value": 40, "unit": "mm"}
                for direction in ("forward", "backward", "left", "right")]))
        accepted = normalize_plan(task(
            {"direction": "forward", "value": 50, "unit": "mm"},
            {"direction": "backward", "value": 50, "unit": "mm"}))
        self.assertEqual(normalized_waypoints(accepted, [0, 0]), [[50.0, 0.0], [0.0, 0.0]])

    def test_rejects_boolean_nonfinite_strings_and_invalid_structure(self):
        for value in (True, False, None, "10", float("nan"), float("inf"), -1, 0, 10**400):
            with self.subTest(value=repr(value)), self.assertRaises(ValueError):
                normalize_plan(task({"direction": "forward", "value": value, "unit": "mm"}))
        cases = [None, [], {}, {**task(), "extra": True}, {**task(), "object": "red"},
                 {**task(), "frame": "camera"}, {**task(), "place": "air"},
                 {**task(), "moves": []}, {**task(), "moves": task()["moves"] * 5},
                 task({"direction": "forward", "value": 10}),
                 task({"direction": "forward", "value": 10, "unit": "mm", "raw": 2240}),
                 task({"direction": "forward", "value": 10, "unit": []}),
                 task({"direction": [], "value": 10, "unit": "mm"}),
                 task({"direction": "diagonal", "value": 10, "unit": "mm"})]
        for raw in cases:
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                normalize_plan(raw)

    def test_control_replies_cannot_smuggle_motion(self):
        self.assertEqual(normalize_plan({"operation": "ignore"}), {"operation": "ignore"})
        self.assertEqual(normalize_plan({"operation": "ask", "question": " 请补充单位。 "}),
                         {"operation": "ask", "question": "请补充单位。"})
        for raw in ({"operation": "ignore", "moves": []},
                    {"operation": "ask", "question": "请补充单位", "moves": []},
                    {"operation": "ask", "question": " "},
                    {"operation": "ask", "question": True}):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                normalize_plan(raw)

    def test_waypoints_reject_raw_model_plans_and_invalid_coordinates(self):
        with self.assertRaises(ValueError):
            normalized_waypoints(task(), [0, 0])
        plan = normalize_plan(task())
        for origin in ([True, 0], [0, float("nan")], [0], "0,0"):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                normalized_waypoints(plan, origin)
        for move in ({"dx_mm": 1, "dy_mm": 1}, {"dx_mm": 0, "dy_mm": 0},
                     {"dx_mm": 1, "dy_mm": 0, "raw": 2000}):
            with self.subTest(move=move), self.assertRaises(ValueError):
                normalized_waypoints({**plan, "moves": [move]}, [0, 0])

    def test_payload_filters_nested_oracles_and_preserves_original_transcript(self):
        command = "  把蓝色木块向后、向左各二十五毫米。  "
        payload = planning_payload(command, {
            "frame": "robot_base", "grid_pitch_mm": 50, "object_count": 1,
            "objects": [{"id": "blue_1", "color": "blue", "xy_mm": [200, 20],
                         "uncertainty_mm": 2, "on_table": True,
                         "expected": "ORACLE", "raw_image": "SECRET"}],
            "allowed_recipe": "ORACLE", "reference_text": "ORACLE", "api_key": "SECRET",
        }, {"command": "向前移动五", "question": "什么单位？", "answer": "毫米",
            "expected": "ORACLE"})
        self.assertEqual(payload["command"], command)
        self.assertEqual(payload["scene"]["grid_pitch_mm"], 50.0)
        self.assertEqual(set(payload["dialogue"]), {"command", "question", "answer"})
        encoded = json.dumps(payload, ensure_ascii=False)
        self.assertNotIn("ORACLE", encoded)
        self.assertNotIn("SECRET", encoded)
        self.assertNotIn("+X50", TURN_TASK_PROMPT)
        self.assertNotIn('"x":50', TURN_TASK_PROMPT)

    def test_payload_rejects_contradictory_scene_or_unsafe_numeric_types(self):
        for scene in ({"object_count": 2, "objects": [{}]},
                      {"grid_pitch_mm": True}, {"grid_pitch_mm": 0},
                      {"holding": "false"}, {"frame": "camera"},
                      {"objects": [{"xy_mm": [0, float("inf")]}]},
                      {"objects": [{"on_table": "yes"}]}):
            with self.subTest(scene=scene), self.assertRaises(ValueError):
                planning_payload("向前十毫米", scene)
        for budget in (True, 0, float("nan"), "50"):
            with self.subTest(budget=budget), self.assertRaises(ValueError):
                normalize_plan(task(), max_step_mm=budget)


if __name__ == "__main__":
    unittest.main()
