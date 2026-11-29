"""Persistent pipe regression; FAKE port and state/close only, never connect."""

import json
import os
from pathlib import Path
import queue
import subprocess
import sys
from threading import Thread
import time
import unittest


class PersistentProtocolTests(unittest.TestCase):
    def test_replies_arrive_while_stdin_remains_open(self):
        root = Path(__file__).resolve().parents[1]
        course_python = root.parent / "so101_lab_new/.venv/Scripts/python.exe"
        if not course_python.is_file():
            self.skipTest("Course LeRobot driver environment is not installed")
        executable = str(course_python)
        process = subprocess.Popen(
            [executable, "-u", "-B", str(root / "scripts/hardware_bridge.py"),
             "--port", "FAKE", "--id", "fake"],
            cwd=root, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", env=dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1"),
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        lines = queue.Queue()
        def read_lines():
            while line := process.stdout.readline():
                lines.put(json.loads(line))
        reader = Thread(target=read_lines, daemon=True)
        reader.start()
        try:
            self.assertEqual(lines.get(timeout=5)["event"], "ready")
            for request_id in ("first", "second"):
                started = time.monotonic()
                process.stdin.write(json.dumps({"id": request_id, "op": "state"}) + "\n")
                process.stdin.flush()
                response = lines.get(timeout=1)
                self.assertLess(time.monotonic() - started, 1)
                self.assertEqual(response["id"], request_id)
                self.assertFalse(response["ok"])
                self.assertIn("Send connect first", response["error"])
                self.assertFalse(process.stdin.closed)
            process.stdin.write(json.dumps({"id": "last", "op": "close"}) + "\n")
            process.stdin.flush()
            response = lines.get(timeout=1)
            self.assertEqual(response["id"], "last")
            self.assertTrue(response["ok"])
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.terminate()  # FAKE-port test process; it never called connect.
                process.wait(timeout=5)
            reader.join(timeout=1)
            process.stdout.close()
            process.stderr.close()


if __name__ == "__main__":
    unittest.main()
