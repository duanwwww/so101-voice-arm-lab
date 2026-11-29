"""JSON-lines client for the isolated course LeRobot environment."""
import json
import os
from pathlib import Path
import subprocess
from threading import Event, Lock, Thread
from uuid import uuid4


class HardwareError(RuntimeError):
    pass


class BridgeClient:
    def __init__(self, python, port, robot_id, log_dir):
        executable = Path(python).resolve()
        if not executable.is_file():
            raise HardwareError("找不到课程驱动环境的 Python")
        self.pending = {}
        self.lock = Lock()
        self.write_lock = Lock()
        self.closed = False
        folder = Path(log_dir)
        folder.mkdir(parents=True, exist_ok=True)
        self.error_log = (folder / "bridge-stderr.log").open("a", encoding="utf-8")
        root = Path(__file__).resolve().parents[1]
        env = dict(os.environ, PYTHONUTF8="1", PYTHONUNBUFFERED="1")
        self.process = subprocess.Popen(
            [str(executable), "-u", "-B", str(root / "scripts/hardware_bridge.py"),
             "--port", port, "--id", robot_id], cwd=root, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=self.error_log, text=True, encoding="utf-8", env=env,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
        self.reader = Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        try:
            for line in self.process.stdout:
                try:
                    response = json.loads(line)
                except ValueError:
                    continue
                with self.lock:
                    waiter = self.pending.get(response.get("id"))
                    if waiter:
                        waiter[1].update(response)
                        waiter[0].set()
        finally:
            with self.lock:
                for event, box in self.pending.values():
                    box.update(ok=False, error="真机驱动进程已断开")
                    event.set()

    def request(self, op, *, timeout=10, **params):
        if self.closed or self.process.poll() is not None:
            raise HardwareError("真机驱动未运行")
        request_id = str(uuid4())
        event, box = Event(), {}
        with self.lock:
            self.pending[request_id] = (event, box)
        try:
            with self.write_lock:
                self.process.stdin.write(json.dumps({"id": request_id, "op": op, **params}) + "\n")
                self.process.stdin.flush()
            if not event.wait(timeout):
                raise HardwareError(f"驱动 {op} 请求超时；动作结果未知，禁止自动重试")
            if not box.get("ok"):
                raise HardwareError(box.get("error", "驱动请求失败"))
            return box["result"]
        except (OSError, BrokenPipeError) as exc:
            raise HardwareError("驱动通信中断；动作结果未知") from exc
        finally:
            with self.lock:
                self.pending.pop(request_id, None)

    def close(self):
        if self.closed:
            return
        try:
            if self.process.poll() is None:
                self.request("close")
        finally:
            self.closed = True
            if self.process.stdin:
                self.process.stdin.close()
            # EOF requests a hold in the child. Never force a torque release here.
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
            self.error_log.close()
