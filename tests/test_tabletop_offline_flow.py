"""Positive orchestration tests with ideal feedback; no physical-success claim."""
from copy import deepcopy
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from arm_lab.tabletop_turn_runtime import (
    JOINTS, OPEN_RAW, PRECLOSE_WRIST, STANDBY_XYZ_MM,
    SUCCESS_TOOL_FROM_BLOCK_XY_MM, WRIST_ROLL_HORIZONTAL_RAW, TabletopTurnRuntime,
)
from scripts.replay_tabletop_evidence import HISTORY, RETRY04


class MemoryJournal:
    def __init__(self, path):
        self.path, self.events, self.result = path, [], None

    def event(self, kind, **data):
        self.events.append({"kind": kind, **data})

    def finish(self, status, message, **data):
        self.result = {"status": status, "message": message, **data}


class IdealPlant:
    """Boundary fixture: immediate XYZ feedback, no dynamics or collision model."""
    def __init__(self):
        self.pose = STANDBY_XYZ_MM.copy()
        self.object_xy = np.array([240.0, 10.0])
        self.goals = {name: 2048 for name in JOINTS}
        self.goals.update(elbow_flex=2800, gripper=OPEN_RAW,
                          wrist_roll=WRIST_ROLL_HORIZONTAL_RAW + 75)
        self.state, self.carrying = "ENGAGED_HOLD", False
        self.commands = []

    def snapshot(self):
        return {
            "state": self.state, "active": None, "fault": None,
            "fixture_pose_mm": self.pose.tolist(),
            "gripper_goal_raw": self.goals["gripper"],
            "actual": {
                "goal_raw": dict(self.goals), "raw": dict(self.goals),
                "status": dict.fromkeys(JOINTS, 0),
                "torque": dict.fromkeys(JOINTS, 1),
                "voltage_raw": dict.fromkeys(JOINTS, 49),
            },
            "calibration_raw": {name: {"min": 0, "max": 4095} for name in JOINTS},
        }

    def request(self, op, **values):
        self.commands.append((op, deepcopy(values)))
        if op == "adopt_hold":
            self.state = "ENGAGED_HOLD"
        elif op == "recover_known_body_hold":
            self.goals.update(values["target_goals"])
        elif op == "move_relative":
            self.pose += [values["dx_mm"], values["dy_mm"], values["dz_mm"]]
            if self.carrying:
                self.object_xy = self.pose[:2] - SUCCESS_TOOL_FROM_BLOCK_XY_MM
        elif op == "close_gripper":
            self.goals["gripper"] = 2240
            self.state, self.carrying = "GRIP_HOLD", True
        elif op == "tighten_grip":
            self.goals["gripper"] -= values["amount_raw"]
        elif op == "open_gripper":
            self.goals["gripper"] = OPEN_RAW
            self.state, self.carrying = "OPEN_HOLD", False
        elif op != "observe":
            raise AssertionError(f"Unexpected boundary operation: {op}")
        return self.snapshot()


def runtime_fixture(folder, plant):
    runtime = TabletopTurnRuntime.__new__(TabletopTurnRuntime)
    runtime.output = Path(folder)
    runtime.journal = MemoryJournal(runtime.output / "turn.json")
    runtime.hardware = SimpleNamespace(fixed_url="fixture://fixed", wrist_url="fixture://wrist")
    runtime.progress = lambda event: None
    runtime.cancelled = lambda: False
    runtime.motion_unknown = runtime.cancel_requested = runtime.hold_adopted = False
    runtime.motion_hold_reason = None
    runtime.holding_object = runtime.grip_visual_confirmed = False
    runtime.independent_lift_verified = False
    runtime.initial_object_xy = runtime.grasp_target_xy = None
    runtime.locked_waypoints, runtime.tool_waypoints = [], []
    runtime.last_transcript = ""
    runtime.motion_index = runtime.capture_index = 0
    runtime._fk = lambda state: np.asarray(state["fixture_pose_mm"], dtype=float)

    def new_bridge(label):
        runtime.motion_index += 1
        return SimpleNamespace(request=plant.request, close=lambda: None, response_unknown=False)

    runtime._new_bridge = new_bridge
    runtime.mapper = SimpleNamespace(
        config=SimpleNamespace(paper_anchor_mm=np.zeros(2), base_anchor_mm=np.zeros(2),
                               base_from_paper=np.eye(2), minimum_hull_margin_mm=0),
        valid_hull=np.float32([[[0, -100]], [[400, -100]], [[400, 100]], [[0, 100]]]),
        locate_frames=lambda frames: {
            "object_xy_mm": plant.object_xy.tolist(), "uncertainty_mm": 1.0,
            "paper_xy_mm": plant.object_xy.tolist(), "base_spread_mm": 0.0,
        },
    )
    return runtime


class OfflineFlowTests(unittest.TestCase):
    def read_frames(self, paths):
        if any(not path.is_file() for path in paths):
            self.skipTest("Recorded image fixtures are unavailable")
        images = [cv2.imread(str(path)) for path in paths]
        self.assertTrue(all(image is not None for image in images))
        return images

    def test_real_grid_survives_missing_blue_and_allows_calibrated_roll(self):
        frames = self.read_frames([
            RETRY04 / f"004-wrist-roll-horizontal-verify-{i}.jpg" for i in (1, 2, 3)])
        with tempfile.TemporaryDirectory() as folder:
            plant = IdealPlant()
            runtime = runtime_fixture(folder, plant)
            runtime._capture = lambda *_args, **_kwargs: frames
            with patch("arm_lab.tabletop_turn_runtime.observe_single_blue", return_value=None):
                observed = runtime._align_wrist_roll()
            self.assertFalse(observed["visible"])
            self.assertEqual(observed["grid_roll_frames"], 3)
            self.assertLess(abs(observed["table_grid_roll_deg"]), 5)
            self.assertEqual(plant.goals["wrist_roll"], WRIST_ROLL_HORIZONTAL_RAW)
            events = [row["kind"] for row in runtime.journal.events]
            self.assertLess(events.index("wrist_roll_request"), events.index("wrist_roll_aligned"))
            self.assertIsNone(runtime.motion_hold_reason)

    def test_no_grid_retains_raw_alignment_without_claiming_visual_verification(self):
        with tempfile.TemporaryDirectory() as folder:
            plant = IdealPlant()
            runtime = runtime_fixture(folder, plant)
            runtime._capture = lambda *_args, **_kwargs: [np.zeros((480, 640, 3), np.uint8)] * 3
            observed = runtime._align_wrist_roll()
            self.assertFalse(observed["visible"])
            self.assertNotIn("table_grid_roll_deg", observed)
            self.assertEqual(plant.goals["wrist_roll"], WRIST_ROLL_HORIZONTAL_RAW)
            events = [row["kind"] for row in runtime.journal.events]
            self.assertIn("wrist_roll_raw_anchor_unverified", events)
            self.assertNotIn("wrist_roll_aligned", events)
            self.assertIsNone(runtime.motion_hold_reason)

    def test_text_turn_executes_descent_release_and_standby_without_fabricating_lift_proof(self):
        gripped = self.read_frames([
            HISTORY / f"left10-run-02/frames/grip-verified-{i}.jpg" for i in (1, 2, 3)])
        preclose = self.read_frames([PRECLOSE_WRIST])[0]
        raw_plan = {"operation": "pick_transfer_place", "object": "blue",
                    "frame": "robot_base", "place": "table",
                    "moves": [{"direction": "forward", "value": 1, "unit": "cm"}]}
        with tempfile.TemporaryDirectory() as folder:
            plant = IdealPlant()
            runtime = runtime_fixture(folder, plant)
            camera_labels = []

            def stored_camera(url, label, count=3):
                camera_labels.append(label)
                if url == runtime.hardware.fixed_url:
                    # The ideal boundary's known cube is deliberately separate
                    # from the real recorded wrist observations used below.
                    frame = np.zeros((480, 640, 3), np.uint8)
                    frame[160:190, 280:310] = (255, 0, 0)
                    return [frame.copy() for _ in range(count)]
                if label.startswith("preclose"):
                    return [preclose.copy() for _ in range(count)]
                if "clearance" in label and not plant.carrying:
                    return [np.zeros_like(preclose) for _ in range(count)]
                return [gripped[i % len(gripped)].copy() for i in range(count)]

            runtime._capture = stored_camera
            planner = Mock()
            planner.chat_json.return_value = raw_plan
            with (patch("arm_lab.tabletop_turn_runtime.campus_api_key", return_value="offline-fixture"),
                  patch("arm_lab.tabletop_turn_runtime.ModelAccess", return_value=planner),
                  patch("arm_lab.tabletop_turn_runtime.time.sleep", return_value=None)):
                result = runtime.run_text("把蓝色木块向前移动1厘米。")

            self.assertTrue(result.get("execution_completed"), result)
            self.assertEqual(result["status"], "unverified")
            self.assertFalse(result["task_success_verified"])
            self.assertFalse(result["independent_lift_verified"])
            self.assertEqual(result["placement_accuracy_status"], "pass")
            self.assertTrue(result["release_verified"])
            self.assertTrue(result["returned_to_standby"])
            np.testing.assert_allclose(result["expected_delta_mm"], [10, 0])
            np.testing.assert_allclose(plant.pose[:2], STANDBY_XYZ_MM[:2])
            planner.chat_json.assert_called_once()
            operations = [op for op, _ in plant.commands]
            self.assertEqual(operations.count("close_gripper"), 1)
            self.assertEqual(operations.count("open_gripper"), 1)
            self.assertTrue(any(op == "move_relative" and values["dz_mm"] < 0
                                for op, values in plant.commands))
            events = [row["kind"] for row in runtime.journal.events]
            self.assertLess(events.index("object_released"), events.index("standby_verified"))
            self.assertIn("turn-final", camera_labels)


if __name__ == "__main__":
    unittest.main()
