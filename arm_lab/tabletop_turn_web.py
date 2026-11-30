"""Small local UI for independent, turn-based tabletop trials.

The web layer deliberately does not know how to drive an SO-101.  A caller
injects one blocking ``executor`` callback.  This keeps microphone/camera UI
code separate from the deterministic motion state machine and makes the
default application incapable of opening a serial port.

Executor contract::

    receipt = executor(audio_path, turn_directory, case_id, publish)

``publish(phase, message)`` may be called from the executor thread.  The
returned receipt must be a JSON object.  Only one turn can be active at a time.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
from threading import Lock
from typing import Any, Callable
from uuid import uuid4

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from .web import same_origin_request


Executor = Callable[[Path, Path, str, Callable[[str, str], None]], dict[str, Any]]
CASE_ID = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
MAX_AUDIO_BYTES = 4 * 1024 * 1024
VALID_CASES = {"V01", "V02", "V03", "V04", "V05", "V06", "V07", "V08",
               "V09", "V10", "C02"}


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2),
                    encoding="utf-8")


def _unconfigured_executor(audio: Path, output: Path, case_id: str,
                           publish: Callable[[str, str], None]) -> dict[str, Any]:
    del audio, output, case_id, publish
    raise RuntimeError("真机流水线执行器尚未接入；未访问串口，也未产生运动。")


class TurnCoordinator:
    def __init__(self, output_root: Path, executor: Executor):
        self.output_root = output_root.resolve()
        self.executor = executor
        self.lock = Lock()
        self.active_task: asyncio.Task | None = None
        self.state: dict[str, Any] = {
            "busy": False,
            "phase": "ready",
            "message": "请随机摆放蓝块，再录制本回合口令。",
            "turn_id": None,
            "case_id": None,
            "receipt": None,
            "locked": False,
        }

    def snapshot(self) -> dict[str, Any]:
        with self.lock:
            # JSON round-trip prevents callers mutating nested receipt data.
            return json.loads(json.dumps(self.state, ensure_ascii=False))

    def publish(self, phase: str, message: str) -> None:
        if not isinstance(phase, str) or not phase or not isinstance(message, str):
            raise ValueError("phase and message must be non-empty strings")
        with self.lock:
            self.state.update(phase=phase, message=message)

    def _publish_turn(self, turn_id: str, phase: str, message: str) -> None:
        """Ignore progress emitted after its turn has already finished."""
        if not isinstance(phase, str) or not phase or not isinstance(message, str):
            raise ValueError("phase and message must be non-empty strings")
        with self.lock:
            if (not self.state.get("busy") or
                    self.state.get("turn_id") != turn_id):
                return
            self.state.update(phase=phase, message=message)

    async def submit(self, audio: bytes, case_id: str, content_type: str | None) -> str:
        if not CASE_ID.fullmatch(case_id):
            raise ValueError("case_id must contain only letters, digits, '_' or '-'")
        if case_id not in VALID_CASES:
            raise ValueError("case_id is not one of the 11 reviewed tabletop trials")
        if not 0 < len(audio) <= MAX_AUDIO_BYTES:
            raise ValueError("audio must contain 1 byte to 4 MiB")
        with self.lock:
            if self.state["busy"]:
                raise RuntimeError("上一回合尚未结束")
            if self.state.get("locked"):
                raise RuntimeError("上一回合未安全归位，界面保持锁止；请先核对回执和现场")
            turn_id = str(uuid4())
            self.state = {
                "busy": True,
                "phase": "queued",
                "message": "录音已提交，等待流水线处理。",
                "turn_id": turn_id,
                "case_id": case_id,
                "receipt": None,
                "locked": False,
            }
        folder = self.output_root / turn_id
        try:
            folder.mkdir(parents=True, exist_ok=False)
            audio_path = folder / "input.audio"
            audio_path.write_bytes(audio)
            request = {
                "schema_version": 1,
                "turn_id": turn_id,
                "case_id": case_id,
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "content_type": content_type,
                "audio_bytes": len(audio),
                "audio_sha256": hashlib.sha256(audio).hexdigest(),
            }
            _write_json(folder / "request.json", request)
        except Exception as exc:
            failure = {
                "schema_version": 1,
                "turn_id": turn_id,
                "case_id": case_id,
                "status": "stopped",
                "error": f"{type(exc).__name__}: {exc}",
            }
            with self.lock:
                if self.state.get("turn_id") == turn_id:
                    self.state.update(
                        busy=False, phase="stopped",
                        message=f"回合准备失败，可修复后重试：{exc}",
                        receipt=failure, locked=False)
            raise RuntimeError(f"回合准备失败，可重试：{exc}") from exc
        self.active_task = asyncio.create_task(
            self._run(turn_id, case_id, audio_path, folder))
        return turn_id

    async def _run(self, turn_id: str, case_id: str, audio: Path, folder: Path) -> None:
        current_task = asyncio.current_task()
        receipt = None
        try:
            self._publish_turn(
                turn_id, "processing", "正在执行语音识别、规划、重新定位与真机流水线。")
            receipt = await asyncio.to_thread(
                self.executor, audio, folder, case_id,
                lambda phase, message: self._publish_turn(
                    turn_id, phase, message))
            if not isinstance(receipt, dict):
                raise TypeError("executor receipt must be a JSON object")
            persisted = {
                "schema_version": 1,
                "turn_id": turn_id,
                "case_id": case_id,
                **receipt,
            }
            _write_json(folder / "receipt.json", persisted)
            status = str(receipt.get("status", "unverified"))
            phase = ("completed" if status == "completed" else
                     "unverified" if status == "unverified" else
                     "failed" if status == "failed" else
                     "clarify" if status == "clarify" else
                     "ignored" if status == "ignored" else "stopped")
            default_message = (
                "本回合已收尾并返回待机；可随机移动蓝块后开始下一回合。"
                if status == "completed" else str(receipt.get("message", status)))
            # Routine planning/vision failures remain retryable. A measured
            # tracking stop or unknown physical outcome must not be bypassed
            # by starting a new runtime with an empty fault history.
            safe_for_next = (
                (status in {"completed", "clarify", "ignored", "stopped", "cancelled"}
                 or (status in {"unverified", "failed"} and receipt.get("returned_to_standby") is True
                     and receipt.get("release_verified") is True))
                and not receipt.get("motion_hold_reason")
                and not receipt.get("motion_unknown"))
            with self.lock:
                if self.state.get("turn_id") == turn_id:
                    self.state.update(
                        busy=False,
                        phase=phase,
                        message=default_message,
                        receipt=persisted,
                        locked=not safe_for_next,
                    )
        except Exception as exc:
            physical_stop = isinstance(receipt, dict) and bool(
                receipt.get("motion_hold_reason") or receipt.get("motion_unknown"))
            failure = {
                "schema_version": 1,
                "turn_id": turn_id,
                "case_id": case_id,
                "status": "stopped",
                "error": f"{type(exc).__name__}: {exc}",
            }
            if physical_stop:
                failure.update(
                    motion_hold_reason=receipt.get("motion_hold_reason"),
                    motion_unknown=bool(receipt.get("motion_unknown")))
            try:
                _write_json(folder / "failure.json", failure)
            except Exception as persist_exc:
                failure["persistence_error"] = (
                    f"{type(persist_exc).__name__}: {persist_exc}")
            with self.lock:
                if self.state.get("turn_id") == turn_id:
                    self.state.update(
                        busy=False,
                        phase="stopped",
                        message=(f"回执保存失败，保留运动停止锁：{exc}" if physical_stop else
                                 f"本回合未完成，可修复后重试：{exc}"),
                        receipt=failure,
                        locked=physical_stop,
                    )
        finally:
            if self.active_task is current_task:
                self.active_task = None

    async def close(self) -> None:
        task = self.active_task
        if task is not None and not task.done():
            await asyncio.shield(task)

    def request_stop(self) -> bool:
        with self.lock:
            if not self.state["busy"]:
                return False
            self.state.update(phase="stopping",
                              message="正在停止后续阶段并保持当前位置。")
        cancel = getattr(self.executor, "cancel", None)
        if callable(cancel):
            cancel()
            return True
        return False


def create_app(*, executor: Executor | None = None,
               output_root: Path = Path("outputs/hardware/turn-ui"),
               fixed_camera_url: str = "http://127.0.0.1:8782/stream.mjpg",
               wrist_camera_url: str = "http://127.0.0.1:8780/stream.mjpg") -> FastAPI:
    coordinator = TurnCoordinator(output_root, executor or _unconfigured_executor)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.coordinator = coordinator
        yield
        await coordinator.close()

    app = FastAPI(title="SO-101 回合制语音抓放", lifespan=lifespan)

    @app.middleware("http")
    async def origin_guard(request: Request, call_next):
        if request.method == "POST" and not same_origin_request(request):
            return JSONResponse({"detail": "请从当前本机控制页提交请求"},
                                status_code=403)
        return await call_next(request)

    @app.get("/")
    def home():
        return FileResponse(Path(__file__).with_name("static") / "tabletop_turn.html")

    @app.get("/api/state")
    def state():
        return {
            **coordinator.snapshot(),
            "fixed_camera_url": fixed_camera_url,
            "wrist_camera_url": wrist_camera_url,
        }

    @app.post("/api/turn", status_code=202)
    async def turn(case_id: str = Form(...), audio: UploadFile = File(...)):
        blob = await audio.read(MAX_AUDIO_BYTES + 1)
        try:
            turn_id = await coordinator.submit(blob, case_id, audio.content_type)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(409, str(exc)) from exc
        return {"accepted": True, "turn_id": turn_id}

    @app.post("/api/stop")
    async def stop():
        if not coordinator.request_stop():
            raise HTTPException(409, "当前没有可停止的活动回合")
        return {"accepted": True, "message": "停止请求已送达；保持扭矩不会自动卸力"}

    return app

