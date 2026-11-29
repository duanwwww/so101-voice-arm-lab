"""Independent real-session review tests; no hardware, camera, ASR, or cloud calls."""
import copy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from arm_lab.planner import Intent, joined
from arm_lab.real_bridge import HardwareError
from arm_lab.real_web import RealSession


class FakeBridge:
    def __init__(self):
        self.calls = []
        self.fail_state_after_move = False
        self.state = {"connected": True, "calibrated": True, "armed": True, "armed_joints": ["wrist_flex"],
                      "fault": None, "control_generation": 0,
                      "raw_positions": {"wrist_flex": 2047},
                      "arm_baseline_raw": {"wrist_flex": 2047}, "motion": None}

    def request(self, op, **kwargs):
        self.calls.append((op, kwargs))
        if op == "move_joint":
            self.state["motion"] = {"status": "running" if self.fail_state_after_move else "completed",
                                    "encoder_delta_deg": {"wrist_flex": kwargs["delta_deg"]}}
        elif op == "state" and self.fail_state_after_move and self.state["motion"]:
            self.fail_state_after_move = False
            raise HardwareError("injected state read failure after acceptance")
        elif op == "pause":
            self.state["control_generation"] += 1
            if self.state["motion"]:
                self.state["motion"]["status"] = "paused"
        return copy.deepcopy(self.state)


class FakeAccess:
    def __init__(self, intent):
        self.intent, self.last_reply = intent, None
        self.entered = self.release = None

    def plan(self, *args, **kwargs):
        if self.entered:
            self.entered.set()
            if not self.release.wait(3):
                raise AssertionError("Test failed to release planner")
        return self.intent


class RealWebReviewTests(unittest.TestCase):
    def make_session(self, intent):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        bridge, access = FakeBridge(), FakeAccess(intent)
        session = RealSession({"output_dir": folder.name, "commissioning_ready": True},
                              bridge=bridge, vision=object(), access=access)
        session.hardware = copy.deepcopy(bridge.state)
        session.camera_error = None
        session.camera_at = session.last_heartbeat = time.monotonic()
        session.scene = {"objects": [], "holding": None, "calibrated": False}
        session.jpeg = b"fake test evidence; not a camera image"
        return session, bridge, access

    def test_mixed_sequence_is_rejected_before_any_wrist_motion(self):
        session, bridge, _ = self.make_session(joined([
            Intent("wrist", "wrist_flex", 2.5), Intent("move", "z", 5)]))
        receipt = session.execute(str(uuid4()), "先手腕向下转两度半，再向上移动五毫米")
        self.assertEqual(receipt["status"], "rejected")
        self.assertFalse(any(op == "move_joint" for op, _ in bridge.calls))

    def test_stale_camera_prevents_motion_dispatch(self):
        session, bridge, _ = self.make_session(Intent("wrist", "wrist_flex", 2.5))
        session.camera_at -= 10
        receipt = session.execute(str(uuid4()), "手腕向下转两度半")
        self.assertNotIn(receipt["status"], ("encoder_verified", "success"))
        self.assertFalse(any(op == "move_joint" for op, _ in bridge.calls))

    def test_pause_during_planning_does_not_revive_plan(self):
        session, bridge, access = self.make_session(Intent("wrist", "wrist_flex", 2.5))
        access.entered, access.release = threading.Event(), threading.Event()
        result = []
        worker = threading.Thread(target=lambda: result.append(
            session.execute(str(uuid4()), "手腕向下转两度半")))
        worker.start()
        try:
            self.assertTrue(access.entered.wait(2))
            session.pause("independent test pause")
        finally:
            access.release.set()
            worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertTrue(result)
        self.assertFalse(any(op == "move_joint" for op, _ in bridge.calls))

    def test_state_failure_after_motion_acceptance_requests_hold(self):
        session, bridge, _ = self.make_session(Intent("wrist", "wrist_flex", 2.5))
        bridge.fail_state_after_move = True
        receipt = session.execute(str(uuid4()), "手腕向下转两度半")
        self.assertTrue(any(op == "move_joint" for op, _ in bridge.calls))
        self.assertTrue(any(op == "pause" for op, _ in bridge.calls),
                        "An error receipt does not cancel a previously accepted trajectory")
        self.assertNotEqual(bridge.state["motion"]["status"], "running")
        self.assertNotIn(receipt["status"], ("encoder_verified", "success"))

    def test_monitor_read_error_requests_hold_not_only_ui_pause(self):
        session, bridge, _ = self.make_session(Intent("observe"))
        request = bridge.request
        failed = False

        def one_failed_sample(op, **kwargs):
            nonlocal failed
            if op == "state" and not failed:
                failed = True
                raise HardwareError("injected monitor read failure")
            if op == "state":
                session.stop_event.set()
            return request(op, **kwargs)

        bridge.request = one_failed_sample
        session._monitor_loop()
        self.assertTrue(any(op == "pause" for op, _ in bridge.calls))
        self.assertTrue(session.paused)

    def test_observe_preserves_unknown_holding_and_completion(self):
        session, _, _ = self.make_session(Intent("observe"))
        receipt = session.execute(str(uuid4()), "查看")
        self.assertIsNone(receipt["before"]["holding"])
        self.assertIsNone(receipt["after"]["holding"])
        self.assertEqual(receipt["visual_verification"], "unknown")

    def test_failed_hold_is_not_forgotten_when_state_reads_recover(self):
        session, bridge, _ = self.make_session(Intent("observe"))
        bridge.state["motion"] = {"status": "running"}
        request = bridge.request
        state_calls = pause_calls = 0

        def fail_monitor_and_first_hold(op, **kwargs):
            nonlocal state_calls, pause_calls
            if op == "state":
                state_calls += 1
                if state_calls == 1:
                    raise HardwareError("initial monitor read failed")
                if state_calls >= 3:
                    session.stop_event.set()
            if op == "pause":
                pause_calls += 1
                if pause_calls == 1:
                    raise HardwareError("first hold also unconfirmed")
            return request(op, **kwargs)

        bridge.request = fail_monitor_and_first_hold
        session._monitor_loop()
        self.assertGreaterEqual(pause_calls, 2,
                                "Recovered running feedback must not silently renew an unconfirmed motion")
        self.assertNotEqual(bridge.state["motion"]["status"], "running")

    def test_monitor_protection_fault_locks_once_without_goal_or_pause(self):
        session, bridge, _ = self.make_session(Intent("observe"))
        bridge.state.update(fault="injected motor protection", motion={"status": "running"})
        session.hold_pending = True
        session.camera_at -= 10
        before_epoch = session.epoch
        request, samples = bridge.request, 0

        def repeated_fault(op, **kwargs):
            nonlocal samples
            if op == "state":
                samples += 1
                if samples == 3:
                    session.stop_event.set()
            return request(op, **kwargs)

        bridge.request = repeated_fault
        session._monitor_loop()
        self.assertEqual([op for op, _ in bridge.calls], ["state"] * 3)
        self.assertEqual(session.epoch, before_epoch + 1)
        self.assertTrue(session.paused)
        self.assertFalse(session.hold_pending)
        state = session.state()
        self.assertFalse(state["ready_to_arm"])
        self.assertTrue(state["hardware"]["hold_inhibited"])
        self.assertFalse(state["hardware"]["hold_confirmed"])

    def test_protection_latch_survives_clear_feedback_and_later_read_error(self):
        session, bridge, _ = self.make_session(Intent("observe"))
        bridge.state.update(fault="first protection evidence", motion={"status": "running"})
        request, samples = bridge.request, 0

        def transient_fault_then_read_error(op, **kwargs):
            nonlocal samples
            if op == "state":
                samples += 1
                if samples == 2:
                    bridge.state["fault"] = None
                if samples == 3:
                    raise HardwareError("later communication failure")
                if samples == 4:
                    session.stop_event.set()
            return request(op, **kwargs)

        bridge.request = transient_fault_then_read_error
        session._monitor_loop()
        self.assertTrue(all(op == "state" for op, _ in bridge.calls))
        state = session.state()
        self.assertEqual(state["hardware"]["fault"], "first protection evidence")
        self.assertFalse(state["hardware"]["hold_confirmed"])
        self.assertTrue(state["paused"])

    def test_user_pause_after_motor_fault_does_not_write_or_claim_hold(self):
        session, bridge, _ = self.make_session(Intent("observe"))
        session._accept_hardware({**bridge.state, "fault": "injected motor protection"})
        result = session.pause()
        self.assertEqual(bridge.calls, [])
        self.assertFalse(result["hold_confirmed"])
        self.assertIn("未发送位置保持指令", result["message"])
        self.assertFalse(session.hold_pending)

    def test_motor_fault_during_planning_invalidates_old_plan_without_hold(self):
        session, bridge, access = self.make_session(Intent("wrist", "wrist_flex", 2.5))
        access.entered, access.release = threading.Event(), threading.Event()
        result = []
        worker = threading.Thread(target=lambda: result.append(
            session.execute(str(uuid4()), "手腕向下转两度半")))
        worker.start()
        try:
            self.assertTrue(access.entered.wait(2))
            session._accept_hardware({**bridge.state, "fault": "injected motor protection"})
        finally:
            access.release.set()
            worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertTrue(result)
        self.assertNotIn(result[0]["status"], ("success", "encoder_verified"))
        self.assertFalse(any(op in {"move_joint", "pause", "arm"} for op, _ in bridge.calls))

    def test_pause_reply_with_motor_fault_does_not_claim_hold(self):
        session, bridge, _ = self.make_session(Intent("observe"))
        bridge.state["fault"] = "protection detected by pause reply"
        result = session.pause()
        self.assertFalse(result["hold_confirmed"])
        self.assertTrue(session.state()["hardware"]["hold_inhibited"])
        self.assertNotIn("已请求保持当前位置", result["message"])

    def test_first_fault_preserves_full_feedback_in_unique_persistent_evidence(self):
        session, bridge, _ = self.make_session(Intent("observe"))
        first = {**bridge.state, "fault": "first motor protection",
                 "fault_snapshot": {"status_raw": {"wrist_flex": 32}},
                 "protection_snapshot": {"decoded": ["test protection"]}}
        expected = copy.deepcopy(first)
        session._accept_hardware(first)
        first["fault_snapshot"]["status_raw"]["wrist_flex"] = 0
        session._accept_hardware({**bridge.state, "fault": "later fault"})
        paths = list(session.folder.glob("hardware-fault-*.json"))
        self.assertEqual(len(paths), 1)
        saved = json.loads(paths[0].read_text(encoding="utf-8"))
        self.assertEqual(saved["hardware"], expected)
        self.assertTrue(saved["recorded_at"])
        self.assertEqual(session.state()["hardware"]["fault_evidence_path"], str(paths[0]))
        self.assertEqual(bridge.calls, [])

    def test_evidence_write_failure_does_not_release_fault_or_write_to_device(self):
        session, bridge, _ = self.make_session(Intent("observe"))
        with patch("arm_lab.real_web.Path.open", side_effect=OSError("injected disk failure")):
            session._accept_hardware({**bridge.state, "fault": "injected motor protection"})
        state = session.state()
        self.assertTrue(state["paused"])
        self.assertFalse(state["ready_to_arm"])
        self.assertTrue(state["hardware"]["hold_inhibited"])
        self.assertIn("disk failure", state["hardware"]["fault_evidence_error"])
        self.assertEqual(bridge.calls, [])

    def test_command_feedback_fault_is_latched_and_saved_without_monitor(self):
        session, bridge, _ = self.make_session(Intent("wrist", "wrist_flex", 2.5))
        bridge.state["fault"] = "protection observed by command"
        receipt = session.execute(str(uuid4()), "手腕向下转两度半")
        self.assertNotIn(receipt["status"], ("success", "encoder_verified"))
        self.assertTrue(session.paused)
        self.assertEqual(len(list(session.folder.glob("hardware-fault-*.json"))), 1)
        self.assertFalse(any(op in {"move_joint", "pause", "arm"} for op, _ in bridge.calls))


if __name__ == "__main__":
    unittest.main()
