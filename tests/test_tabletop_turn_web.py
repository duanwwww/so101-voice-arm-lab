from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from arm_lab.tabletop_turn_web import create_app
import arm_lab.tabletop_turn_web as turn_web


class TabletopTurnWebTests(unittest.TestCase):
    def test_one_turn_runs_injected_executor_and_persists_receipt(self):
        calls = []

        def executor(audio, folder, case_id, publish):
            calls.append((audio.read_bytes(), folder, case_id))
            publish("locating", "fresh location")
            return {"status": "completed", "returned_to_standby": True}

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            with TestClient(create_app(executor=executor, output_root=root)) as client:
                response = client.post(
                    "/api/turn",
                    data={"case_id": "V01"},
                    files={"audio": ("turn.webm", b"audio-data", "audio/webm")},
                )
                self.assertEqual(response.status_code, 202)
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    state = client.get("/api/state").json()
                    if not state["busy"]:
                        break
                    time.sleep(.01)
                self.assertEqual(state["phase"], "completed")
                self.assertEqual(state["receipt"]["status"], "completed")
                self.assertTrue(state["receipt"]["returned_to_standby"])
                self.assertEqual(calls[0][0], b"audio-data")
                self.assertEqual(calls[0][2], "V01")
                self.assertTrue((calls[0][1] / "request.json").is_file())
                self.assertTrue((calls[0][1] / "receipt.json").is_file())

    def test_rejects_bad_case_empty_audio_and_concurrent_turn(self):
        def slow_executor(audio, folder, case_id, publish):
            time.sleep(.15)
            return {"status": "completed"}

        with TemporaryDirectory() as temporary:
            with TestClient(create_app(executor=slow_executor,
                                       output_root=Path(temporary))) as client:
                bad = client.post("/api/turn", data={"case_id": "../bad"},
                                  files={"audio": ("x", b"a", "audio/webm")})
                self.assertEqual(bad.status_code, 400)
                empty = client.post("/api/turn", data={"case_id": "V01"},
                                    files={"audio": ("x", b"", "audio/webm")})
                self.assertEqual(empty.status_code, 400)
                first = client.post("/api/turn", data={"case_id": "V01"},
                                    files={"audio": ("x", b"a", "audio/webm")})
                self.assertEqual(first.status_code, 202)
                second = client.post("/api/turn", data={"case_id": "V02"},
                                     files={"audio": ("x", b"b", "audio/webm")})
                self.assertEqual(second.status_code, 409)

    def test_executor_exception_is_stopped_unlocked_and_next_turn_can_run(self):
        calls = 0

        def flaky_executor(audio, folder, case_id, publish):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("injected executor failure")
            return {"status": "completed"}

        with TemporaryDirectory() as temporary:
            with TestClient(create_app(executor=flaky_executor,
                                       output_root=Path(temporary))) as client:
                first = client.post("/api/turn", data={"case_id": "V01"},
                                    files={"audio": ("x", b"a", "audio/webm")})
                self.assertEqual(first.status_code, 202)
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    state = client.get("/api/state").json()
                    if not state["busy"]:
                        break
                    time.sleep(.01)
                self.assertEqual(state["phase"], "stopped")
                self.assertFalse(state["locked"])
                self.assertEqual(state["receipt"]["status"], "stopped")

                second = client.post("/api/turn", data={"case_id": "V02"},
                                     files={"audio": ("x", b"b", "audio/webm")})
                self.assertEqual(second.status_code, 202)

    def test_request_persistence_failure_rolls_back_busy_and_lock(self):
        with TemporaryDirectory() as temporary:
            with TestClient(create_app(executor=lambda *args: {"status": "completed"},
                                       output_root=Path(temporary))) as client:
                with patch.object(turn_web, "_write_json",
                                  side_effect=OSError("disk unavailable")):
                    response = client.post(
                        "/api/turn", data={"case_id": "V01"},
                        files={"audio": ("x", b"a", "audio/webm")})
                self.assertEqual(response.status_code, 409)
                state = client.get("/api/state").json()
                self.assertFalse(state["busy"])
                self.assertFalse(state["locked"])
                self.assertEqual(state["phase"], "stopped")

    def test_receipt_and_failure_persistence_errors_cannot_leave_busy(self):
        original = turn_web._write_json
        calls = 0

        def fail_after_request(path, value):
            nonlocal calls
            calls += 1
            if calls > 1:
                raise OSError("disk became unavailable")
            original(path, value)

        with TemporaryDirectory() as temporary:
            with TestClient(create_app(executor=lambda *args: {"status": "completed"},
                                       output_root=Path(temporary))) as client:
                with patch.object(turn_web, "_write_json", side_effect=fail_after_request):
                    response = client.post(
                        "/api/turn", data={"case_id": "V01"},
                        files={"audio": ("x", b"a", "audio/webm")})
                    self.assertEqual(response.status_code, 202)
                    deadline = time.monotonic() + 2
                    while time.monotonic() < deadline:
                        state = client.get("/api/state").json()
                        if not state["busy"]:
                            break
                        time.sleep(.01)
                self.assertFalse(state["busy"])
                self.assertFalse(state["locked"])
                self.assertEqual(state["phase"], "stopped")
                self.assertIn("persistence_error", state["receipt"])

    def test_late_progress_from_finished_turn_is_ignored(self):
        callbacks = []

        def executor(audio, folder, case_id, publish):
            callbacks.append(publish)
            return {"status": "completed"}

        with TemporaryDirectory() as temporary:
            with TestClient(create_app(executor=executor,
                                       output_root=Path(temporary))) as client:
                response = client.post(
                    "/api/turn", data={"case_id": "V01"},
                    files={"audio": ("x", b"a", "audio/webm")})
                self.assertEqual(response.status_code, 202)
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    before = client.get("/api/state").json()
                    if not before["busy"]:
                        break
                    time.sleep(.01)
                callbacks[0]("stale", "late worker update")
                after = client.get("/api/state").json()
                self.assertEqual(after["phase"], before["phase"])
                self.assertEqual(after["message"], before["message"])


if __name__ == "__main__":
    unittest.main()
