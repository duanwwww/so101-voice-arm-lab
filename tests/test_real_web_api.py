"""HTTP boundary tests with synthetic image/audio bytes and in-memory device/model doubles."""
import copy
import hashlib
import json
from pathlib import Path
import re
import tempfile
import time
import unittest
from uuid import uuid4

import cv2
from fastapi.testclient import TestClient
import numpy as np

from arm_lab.planner import Intent
from arm_lab.real_web import RealSession, create_real_app


class FakeBridge:
    def __init__(self):
        self.calls = []
        self.feedback = {
            "connected": True, "calibrated": True, "armed_joints": ["wrist_flex"],
            "joint_angles_deg": {"wrist_flex": 0.0}, "torques": {"wrist_flex": 1},
            "raw_positions": {"wrist_flex": 2047}, "arm_baseline_raw": {"wrist_flex": 2047},
            "control_generation": 0, "motion": None, "fault": None,
        }

    def request(self, operation, **kwargs):
        self.calls.append((operation, kwargs))
        if operation == "move_joint":
            self.feedback["joint_angles_deg"]["wrist_flex"] += kwargs["delta_deg"]
            self.feedback["motion"] = {"status": "completed", "encoder_delta_deg": kwargs["delta_deg"]}
        elif operation == "pause":
            self.feedback["control_generation"] += 1
            self.feedback["motion"] = {"status": "paused"}
        elif operation == "arm":
            self.feedback["armed_joints"] = list(kwargs["joints"])
        elif operation == "release":
            self.feedback["control_generation"] += 1
            self.feedback["armed_joints"] = []
            self.feedback["torques"] = dict.fromkeys(
                ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"), 0)
        return copy.deepcopy(self.feedback)


class FakeAccess:
    asr_model = "SenseVoiceSmall-test-double"

    def __init__(self):
        self.plan_calls = []
        self.audio_calls = []
        self.last_reply = None

    def plan(self, text, scene, **kwargs):
        self.plan_calls.append((text, copy.deepcopy(scene), kwargs))
        self.last_reply = {"kind": "wrist", "axis": "wrist_flex", "amount": 1.0}
        return Intent("wrist", "wrist_flex", 1.0)

    def transcribe(self, audio, **kwargs):
        self.audio_calls.append((len(audio), kwargs))
        return "手腕向下转一度"


class FakeSession(RealSession):
    """Exercise real session validation while replacing startup, hardware and model I/O."""

    def __init__(self, output_dir):
        self.fake_bridge = FakeBridge()
        self.fake_access = FakeAccess()
        super().__init__({"output_dir": output_dir, "commissioning_ready": True},
                         bridge=self.fake_bridge, vision=object(), access=self.fake_access)
        self.hardware = copy.deepcopy(self.fake_bridge.feedback)
        self.scene = {"objects": [], "calibrated": False, "holding": None,
                      "grasp_verification": "unknown", "task_completion": "unknown"}
        self.camera_error = None
        self.camera_at = self.last_heartbeat = time.monotonic()
        ok, encoded = cv2.imencode(".jpg", np.zeros((12,16,3), dtype=np.uint8))
        assert ok
        self.jpeg = encoded.tobytes()
        self.started = self.closed = False

    def start(self):
        self.started = True

    def close(self):
        self.closed = True


class RealWebApiTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.session = FakeSession(temp.name)
        self.app = create_real_app({}, session=self.session)
        self.client = TestClient(self.app, base_url="http://127.0.0.1:8781",
                                 headers={"Origin": "http://127.0.0.1:8781"})
        self.client.__enter__()
        self.addCleanup(self.client.__exit__, None, None, None)

    def command(self, **updates):
        body = {"id": str(uuid4()), "text": "手腕向下转一度", "issued_at_ms": round(time.time()*1000)}
        body.update(updates)
        return body

    def test_all_cross_site_posts_reject_before_side_effects(self):
        for headers in ({"Origin": "https://unrelated.example"},
                        {"Origin": "http://127.0.0.1:8781", "Sec-Fetch-Site": "cross-site"}):
            for path in ("/api/commands", "/api/transcribe", "/api/arm", "/api/pause", "/api/release", "/api/heartbeat"):
                with self.subTest(path=path, headers=headers):
                    if path == "/api/transcribe":
                        response = self.client.post(path, files={"file": ("test.wav", b"fake")}, headers=headers)
                    else:
                        response = self.client.post(path, json=self.command() if path.endswith("commands") else {}, headers=headers)
                    self.assertEqual(response.status_code,403)
        self.assertEqual(self.session.fake_bridge.calls,[])
        self.assertEqual(self.session.fake_access.plan_calls,[])
        self.assertEqual(self.session.fake_access.audio_calls,[])
        self.assertEqual(list(self.session.folder.iterdir()),[])
        self.assertEqual(self.client.post("/api/heartbeat",json={}).json(),{"ok":True})

    def test_expired_and_far_future_commands_never_reach_planner_or_motor(self):
        for shift in (-61000, 61000):
            response = self.client.post("/api/commands",json=self.command(issued_at_ms=round(time.time()*1000)+shift))
            self.assertEqual(response.status_code,409)
            self.assertIn("过期",response.json()["detail"])
        self.assertEqual(self.session.fake_access.plan_calls,[])
        self.assertEqual(self.session.fake_bridge.calls,[])

    def test_completed_request_id_is_not_executed_twice_even_after_memory_eviction(self):
        body = self.command()
        first = self.client.post("/api/commands",json=body)
        self.assertEqual(first.status_code,200)
        receipt = first.json()
        self.assertEqual(receipt["status"],"encoder_verified")
        self.assertEqual(receipt["intent"]["kind"],"wrist")
        self.assertEqual(receipt["raw_model_reply"]["amount"],1.0)
        self.assertIsNone(receipt["measurement"]["independent_measurement"])
        self.assertEqual(self.client.post("/api/commands",json=body).json(),receipt)
        self.session.receipts.clear()
        self.assertEqual(self.client.post("/api/commands",json=body).json(),receipt)
        self.assertEqual(len(self.session.fake_access.plan_calls),1)
        self.assertEqual(sum(op == "move_joint" for op,_ in self.session.fake_bridge.calls),1)
        conflicting = self.client.post("/api/commands",json={**body,"text":"手腕向上转一度"})
        self.assertEqual(conflicting.status_code,409)
        self.assertEqual(sum(op == "move_joint" for op,_ in self.session.fake_bridge.calls),1)

    def test_empty_and_oversize_audio_reject_without_asr_or_saved_audio(self):
        for audio in (b"", b"x"*(4*1024*1024+1)):
            response = self.client.post("/api/transcribe",files={"file":("test.wav",audio,"audio/wav")})
            self.assertEqual(response.status_code,400)
        self.assertEqual(self.session.fake_access.audio_calls,[])
        self.assertEqual(list(self.session.folder.iterdir()),[])

    def test_audio_size_boundaries_round_trip_with_audit_without_real_asr(self):
        for size in (1, 4*1024*1024):
            audio = b"x"*size
            response = self.client.post("/api/transcribe",files={"file":("test.wav",audio,"audio/wav")})
            self.assertEqual(response.status_code,200)
            result = response.json()
            self.assertEqual(result["text"],"手腕向下转一度")
            self.assertEqual(result["model"],FakeAccess.asr_model)
            self.assertEqual(result["audio_sha256"],hashlib.sha256(audio).hexdigest())
            self.assertEqual((self.session.folder/(result["id"]+".audio")).read_bytes(),audio)
            self.assertEqual(json.loads((self.session.folder/(result["id"]+"-asr.json")).read_text(encoding="utf-8")),result)
        self.assertEqual([size for size,_ in self.session.fake_access.audio_calls],[1,4*1024*1024])
        self.assertEqual(self.session.fake_access.plan_calls,[])

    def test_camera_returns_exact_session_bytes_and_missing_frame_is_503(self):
        response = self.client.get("/camera.jpg")
        self.assertEqual(response.status_code,200)
        self.assertEqual(response.headers["content-type"],"image/jpeg")
        self.assertEqual(response.headers["cache-control"],"no-store")
        self.assertEqual(response.content,self.session.jpeg)
        self.assertEqual(cv2.imdecode(np.frombuffer(response.content,np.uint8),cv2.IMREAD_COLOR).shape,(12,16,3))
        self.session.jpeg = b""
        self.assertEqual(self.client.get("/camera.jpg").status_code,503)

    def test_arm_not_ready_is_rejected_by_server_not_only_disabled_button(self):
        self.session.config["commissioning_ready"] = False
        self.assertFalse(self.client.get("/api/state").json()["ready_to_arm"])
        response = self.client.post("/api/arm",json={})
        self.assertEqual(response.status_code,409)
        self.assertFalse(any(op == "arm" for op,_ in self.session.fake_bridge.calls))

    def test_release_requires_literal_support_confirmation(self):
        for body, expected in (({}, 422), ({"confirm_supported": "true"}, 422),
                               ({"confirm_supported": 1}, 422), ({"confirm_supported": False}, 409)):
            with self.subTest(body=body):
                response = self.client.post("/api/release", json=body)
                self.assertEqual(response.status_code, expected)
        self.assertEqual(self.session.fake_bridge.calls, [])

    def test_release_remains_available_with_fault_and_stale_camera_and_saves_receipt(self):
        self.session._accept_hardware({**self.session.hardware, "fault": "latched motor protection"})
        self.session.camera_at -= 10
        epoch = self.session.epoch
        response = self.client.post("/api/release", json={"confirm_supported": True})
        self.assertEqual(response.status_code, 200)
        receipt = response.json()
        self.assertEqual(receipt["status"], "released")
        self.assertTrue(receipt["torque_release_verified"])
        self.assertEqual(receipt["hardware_after"]["fault"], "latched motor protection")
        self.assertEqual(self.session.fake_bridge.calls, [("release", {"confirm_supported": True})])
        self.assertTrue(self.session.paused)
        self.assertGreater(self.session.epoch, epoch)
        self.assertEqual(json.loads((self.session.folder / (receipt["id"] + ".json")).read_text(encoding="utf-8")), receipt)

    def test_release_requires_complete_six_motor_zero_readback(self):
        original = self.session.fake_bridge.request
        for invalid in ({}, {"wrist_flex": 0}, {"gripper": 1}, {"gripper": "0"}):
            with self.subTest(invalid=invalid):
                def incomplete_feedback(op, **kwargs):
                    result = original(op, **kwargs)
                    result["torques"] = invalid if len(invalid) != 1 or "gripper" not in invalid else {
                        **result["torques"], **invalid}
                    return result
                self.session.fake_bridge.request = incomplete_feedback
                receipt = self.client.post("/api/release", json={"confirm_supported": True}).json()
                self.assertEqual(receipt["status"], "unverified")
                self.assertFalse(receipt["torque_release_verified"])
                self.assertNotIn("卸力完成", receipt["message"])

    def test_release_error_is_recorded_without_retry_or_hold(self):
        calls = []
        def fail_release(op, **kwargs):
            calls.append(op)
            raise RuntimeError("injected release timeout")
        self.session.fake_bridge.request = fail_release
        response = self.client.post("/api/release", json={"confirm_supported": True})
        receipt = response.json()
        self.assertEqual(receipt["status"], "error")
        self.assertFalse(receipt["torque_release_verified"])
        self.assertEqual(calls, ["release"])
        self.assertTrue((self.session.folder / (receipt["id"] + ".json")).is_file())
        self.assertTrue(self.session.paused)
        self.assertFalse(self.session.release_pending)

    def test_arm_is_rejected_while_release_is_pending(self):
        self.session.release_pending = True
        response = self.client.post("/api/arm", json={})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(self.session.fake_bridge.calls, [])

    def test_page_api_schema_and_unknown_physical_status_agree(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code,200)
        page = response.text
        self.assertIn("真机 · 初次接入",page)
        self.assertIn("接通机械臂保持",page)
        self.assertIn("托稳后卸力", page)
        self.assertIn("window.confirm", page)
        self.assertIn("单次及累计 ±3°",page)
        self.assertIn("五个臂关节保持当前位置",page)
        paths = {route.path for route in self.app.routes}
        page_calls = set(re.findall(r'api\("(/api/[^"?]+)"',page))
        self.assertTrue(page_calls)
        self.assertTrue(page_calls <= paths,page_calls-paths)
        state = self.client.get("/api/state").json()
        self.assertEqual(state["mode"],"real")
        self.assertEqual(state["stage"],"wrist_commissioning")
        self.assertTrue({"hardware","vision","camera_age_s","ready_to_arm","busy","last_receipt"} <= state.keys())
        self.assertTrue({"connected","calibrated","armed_joints","joint_angles_deg","torques","motion","fault"} <= state["hardware"].keys())
        self.assertIsNone(state["vision"]["holding"])
        self.assertFalse(state["vision"]["calibrated"])
        self.assertEqual(state["vision"]["task_completion"],"unknown")
        self.assertTrue(self.session.started)
        self.assertEqual(self.client.post("/api/commands",json=self.command(id="not-a-uuid")).status_code,422)
        self.assertEqual(self.client.post("/api/commands",json=self.command(text="")).status_code,422)
        self.assertEqual(self.session.fake_access.plan_calls,[])


if __name__ == "__main__":
    unittest.main()
