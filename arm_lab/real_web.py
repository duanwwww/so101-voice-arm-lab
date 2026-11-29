"""Real SO-101 commissioning console. No Simulator and no simulated sensor evidence."""
import argparse
import asyncio
import copy
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
from threading import Event, Lock, Thread
import time
from uuid import UUID, uuid4

import cv2
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, Field

from .flow import interaction_intent
from .model_access import ModelAccess, ModelFailure, PLAN_PROMPT_SHA256, WEB_PLANNER_MODEL
from .planner import actions
from .real_bridge import BridgeClient, HardwareError
from .real_vision import CameraSource, RealVision
from .web import same_origin_request


class AuditedAccess(ModelAccess):
    def __init__(self):
        super().__init__(planner_model=WEB_PLANNER_MODEL)
        self.last_reply = None

    def chat_json(self, instructions, task, key, approved_once):
        reply = super().chat_json(instructions, task, key, approved_once)
        self.last_reply = reply
        return reply


def commissioning_issue(intent):
    """Validate the entire sequence before the first physical step."""
    steps = actions(intent)
    if any(item.kind not in {"wrist", "observe"} for item in steps):
        return "真机初次接入仅开放转腕和观察；XYZ、抓放及归位需完成实物对齐与工位标定。整段任务未执行。"
    if any(item.kind == "wrist" and not 0 < abs(item.amount) <= 3 for item in steps):
        return "当前真机单次转腕限于 3 度以内。"
    displacement = 0
    for item in steps:
        if item.kind == "wrist":
            displacement += item.amount
            if abs(displacement) > 3:
                return "整段转腕累计偏移超过 3 度；不能拆分指令绕过限额。"
    return None


def check_monitor_image(bgr):
    # A fresh timestamp alone cannot make a covered/corrupt camera usable for control.
    if float((bgr.max(axis=2) > 15).mean()) < 0.005:
        raise HardwareError("相机画面近乎全黑，请检查镜头、连接与照明；未通过运动监控检查")


class RealSession:
    def __init__(self, config, *, bridge=None, vision=None, access=None):
        self.config = config
        self.folder = Path(config["output_dir"]).resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.bridge = bridge
        self.vision = vision or RealVision(CameraSource(mjpeg_url=config["camera_url"]))
        self.access = access or AuditedAccess()
        self.lock = Lock()
        self.arm_release_lock = Lock()
        self.stop_event = Event()
        self.hardware = {"connected": False, "armed_joints": [], "fault": None}
        self.scene = {"objects": [], "holding": None, "calibrated": False}
        self.jpeg = b""
        self.camera_at = 0.0
        self.camera_error = "等待真实相机"
        self.last_heartbeat = 0.0
        self.busy = False
        self.epoch = 0
        self.paused = False
        self.local_fault = None
        self.driver_fault = None
        self.fault_evidence_path = None
        self.fault_evidence_error = None
        self.hold_pending = False
        self.release_pending = False
        self.pending_question = None
        self.receipts = OrderedDict()
        self.inflight = set()
        self.latest = None
        self.threads = []

    def start(self):
        if self.bridge is None:
            self.bridge = BridgeClient(self.config["driver_python"], self.config["serial_port"],
                                       self.config["calibration_id"], self.folder)
        try:
            self._accept_hardware(self.bridge.request("connect"))  # Read-only; no torque enable.
        except Exception:
            self.bridge.close()
            raise
        for target in (self._camera_loop, self._monitor_loop):
            thread = Thread(target=target, daemon=True)
            thread.start()
            self.threads.append(thread)

    def _camera_loop(self):
        import httpx
        while not self.stop_event.is_set():
            try:
                # Receiving an old JPEG from a live HTTP process is not a fresh camera observation.
                with httpx.Client(timeout=2, trust_env=False) as client:
                    health = client.get(self.config["camera_status_url"]).raise_for_status().json()
                if health.get("error") or health.get("age_s") is None or health["age_s"] > 1:
                    raise HardwareError("相机源已断开或画面过期")
                scene, bgr = self.vision.observe()
                check_monitor_image(bgr)
                ok, jpg = cv2.imencode(".jpg", bgr)
                if not ok:
                    raise HardwareError("真实画面编码失败")
                with self.lock:
                    self.scene, self.jpeg = scene, jpg.tobytes()
                    self.camera_at, self.camera_error = time.monotonic(), None
            except Exception as exc:
                with self.lock:
                    self.camera_error = str(exc)
            self.stop_event.wait(0.25)

    def _accept_hardware(self, hardware):
        """Latch motor protection without writing a goal that could clear it."""
        evidence = None
        with self.lock:
            self.hardware = hardware
            if hardware.get("fault") and not self.driver_fault:
                self.driver_fault = str(hardware["fault"])
                self.epoch += 1
                evidence = {"recorded_at": datetime.now(timezone.utc).isoformat(),
                            "hardware": copy.deepcopy(hardware)}
            if self.driver_fault:
                self.paused = True
                self.hold_pending = False
        if evidence is not None:
            path = self.folder / f"hardware-fault-{uuid4()}.json"
            try:
                with path.open("x", encoding="utf-8") as handle:
                    json.dump(evidence, handle, ensure_ascii=False, indent=2)
            except Exception as exc:
                # Evidence storage failure must never release the safety latch.
                with self.lock:
                    self.fault_evidence_error = str(exc)
            else:
                with self.lock:
                    self.fault_evidence_path = str(path)

    def _monitor_loop(self):
        while not self.stop_event.is_set():
            try:
                hardware = self.bridge.request("state", timeout=4)
                self._accept_hardware(hardware)
                with self.lock:
                    armed = bool(hardware.get("armed_joints"))
                    expired = time.monotonic() - self.last_heartbeat > 3
                    stale = bool(self.camera_error) or time.monotonic() - self.camera_at > 2
                    still_running = (hardware.get("motion") or {}).get("status") == "running"
                    should_pause = not self.driver_fault and not self.release_pending and armed and (self.hold_pending or (self.paused and still_running)
                                              or (not self.paused and (expired or stale)))
                if should_pause:
                    self.pause("浏览器心跳或真实画面超时")
            except Exception as exc:
                hold_error = None
                hold_confirmed = False
                try:
                    result = self.pause("驱动监控异常")
                    hold_confirmed = result["hold_confirmed"]
                    if not hold_confirmed:
                        hold_error = result["message"]
                except Exception as hold_exc:
                    hold_error = str(hold_exc)
                with self.lock:
                    self.local_fault = str(exc)
                    self.hardware = {**self.hardware, "fault": str(exc),
                                     "hold_confirmed": hold_confirmed, "hold_error": hold_error}
                    self.paused = True
                    self.epoch += 1
            self.stop_event.wait(0.2)

    def heartbeat(self):
        with self.lock:
            self.last_heartbeat = time.monotonic()

    def state(self):
        with self.lock:
            hardware = {**self.hardware}
            if self.driver_fault or self.local_fault:
                hardware["fault"] = self.driver_fault or self.local_fault
            hardware["hold_pending"] = self.hold_pending
            hardware["hold_inhibited"] = bool(self.driver_fault)
            if self.driver_fault:
                hardware["hold_confirmed"] = False
                hardware["fault_evidence_path"] = self.fault_evidence_path
                hardware["fault_evidence_error"] = self.fault_evidence_error
            angles = hardware.get("joint_angles_deg", {})
            body_joints = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
            middle_ready = bool(hardware.get("armed_joints")) or all(
                isinstance(angles.get(name), (float, int)) and not isinstance(angles[name], bool)
                and math.isfinite(angles[name]) and abs(angles[name]) <= 20 for name in body_joints)
            return {"mode": "real", "stage": "wrist_commissioning", "hardware": hardware,
                    "vision": self.scene, "camera_age_s": round(time.monotonic() - self.camera_at, 3),
                    "camera_error": self.camera_error, "busy": self.busy, "paused": self.paused,
                    "release_pending": self.release_pending,
                    "ready_to_arm": bool(self.config.get("commissioning_ready")) and not self.camera_error
                    and time.monotonic() - self.camera_at < 2 and not hardware.get("fault")
                    and not self.release_pending
                    and bool(hardware.get("connected")) and bool(hardware.get("calibrated")) and middle_ready,
                    "arm_pose_ready": middle_ready,
                    "last_receipt": self.latest,
                    "limitations": ["仅腕关节 ±3°；速度 3°/s", "编码器反馈不等于独立测量",
                                    "持物状态未知；XYZ、抓放及归位尚未接通", "未实现实机自动避碰"]}

    def arm(self):
        with self.lock:
            if self.release_pending:
                raise HardwareError("卸力请求正在处理中，不能接通电机")
        with self.arm_release_lock:
            # The monitor cache can predate a hand-moved, torque-disabled pose.
            self._accept_hardware(self.bridge.request("state"))
            if not self.state()["ready_to_arm"]:
                raise HardwareError("需要现场就绪、实时画面，以及五个臂关节接近校准中位（各 ±20°）；未使能电机")
            with self.lock:
                if self.busy or self.release_pending or time.monotonic() - self.last_heartbeat > 3:
                    raise HardwareError("需要空闲状态和当前浏览器心跳")
            result = self.bridge.request("arm", confirm=True, joints=[
                "shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"])
            self._accept_hardware(result)
            with self.lock:
                if not self.driver_fault and not self.release_pending:
                    self.paused = False
            return result

    def release(self, supported=False):
        if supported is not True:
            raise HardwareError("卸力前必须确认机械臂已被托稳；卸力后会失去支撑")
        with self.lock:
            if self.release_pending:
                raise HardwareError("卸力请求正在处理中，请勿重复提交")
            self.release_pending = True
            self.epoch += 1
            self.paused = True
            self.hold_pending = False
        receipt = {"id": str(uuid4()), "mode": "real", "kind": "manual_release",
                   "text": "人工确认托稳后卸力", "started_at": datetime.now(timezone.utc).isoformat(),
                   "status": "unverified", "torque_release_verified": False}
        try:
            with self.arm_release_lock:
                hardware = self.bridge.request("release", confirm_supported=True)
                self._accept_hardware(hardware)
            torques = hardware.get("torques", {})
            motors = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")
            verified = all(isinstance(torques.get(name), (int, bool)) and torques[name] == 0
                           for name in motors)
            receipt.update(hardware_after=self.state()["hardware"], torque_release_verified=verified,
                           status="released" if verified else "unverified",
                           message="六个电机扭矩均读回 0，卸力完成；原故障仍保留。" if verified else
                           "尚未确认六个电机全部卸力，请继续托稳并检查现场；没有自动重试。")
        except Exception as exc:
            receipt.update(status="error", message="卸力结果未确认，请继续托稳并检查现场：" + str(exc))
        finally:
            with self.lock:
                self.paused = True
                self.release_pending = False
        return self._save_receipt(receipt)

    def pause(self, reason="用户暂停"):
        with self.lock:
            self.epoch += 1
            self.paused = True
            fault = self.driver_fault or self.hardware.get("fault")
            self.hold_pending = not bool(fault)
        if fault:
            return {"status": "paused", "hold_confirmed": False,
                    "message": reason + "；驱动故障已锁定，未发送位置保持指令，保持状态未确认。",
                    "hardware": self.state()["hardware"]}
        try:
            result = self.bridge.request("pause")
        except Exception as exc:
            with self.lock:
                self.local_fault = "停止保持尚未确认：" + str(exc)
            raise
        self._accept_hardware(result)
        with self.lock:
            self.hold_pending = False
            fault = self.driver_fault
        if fault:
            return {"status": "paused", "hold_confirmed": False,
                    "message": reason + "；驱动故障已锁定，未确认位置保持，请现场检查。",
                    "hardware": self.state()["hardware"]}
        return {"status": "paused", "hold_confirmed": True,
                "message": reason + "；已请求保持当前位置，扭矩未自动释放。", "hardware": result}

    def _save_receipt(self, receipt):
        with (self.folder / (receipt["id"] + ".json")).open("x", encoding="utf-8") as handle:
            json.dump(receipt, handle, ensure_ascii=False, indent=2)
        with self.lock:
            self.receipts[receipt["id"]] = receipt
            self.latest = receipt
            while len(self.receipts) > 128:
                self.receipts.popitem(last=False)
        return receipt

    def execute(self, command_id, text, reply_to=None):
        directive = interaction_intent(text)
        with self.lock:
            old = self.receipts.get(command_id)
            old_path = self.folder / (command_id + ".json")
            if old is None and old_path.is_file():
                old = json.loads(old_path.read_text(encoding="utf-8"))
            if old:
                if old["text"] != text:
                    raise HardwareError("同一请求 ID 不得用于不同指令")
                return old
            if command_id in self.inflight:
                raise HardwareError("同一请求正在处理中，未重复执行")
            if self.busy and (not directive or directive.kind not in {"pause", "ignore", "status"}):
                raise HardwareError("上一任务尚未结束；可以继续录音、查询或暂停")
            regular = not directive or directive.kind == "ask"
            if regular:
                self.busy = True
            epoch = self.epoch
            scene = json.loads(json.dumps(self.scene))
            previous = self.pending_question
            self.inflight.add(command_id)
        started = time.monotonic()
        motion_attempted = False
        receipt = {"id": command_id, "text": text, "mode": "real", "status": "started",
                   "started_at": datetime.now(timezone.utc).isoformat(), "before": scene,
                   "steps": [], "measurement": {}, "prompt_sha256": PLAN_PROMPT_SHA256,
                   "visual_verification": "unknown", "raw_model_reply": None}
        try:
            if directive and directive.kind in {"ignore", "pause", "status", "resume"}:
                if directive.kind == "pause":
                    result = self.pause()
                    receipt.update(status=result["status"], message=result["message"])
                elif directive.kind == "resume":
                    receipt.update(status="clarify", message="请在现场确认后点击接通机械臂保持；旧任务不会重放。")
                elif directive.kind == "ignore":
                    receipt.update(status="ignored", message="本条禁止指令不产生动作。")
                else:
                    receipt.update(status="observed", message="已读取真实相机和关节状态；持物情况尚未确认。")
                receipt["planner"] = "local_control"
            else:
                original_hardware = self.bridge.request("state")
                self._accept_hardware(original_hardware)
                control_generation = original_hardware.get("control_generation")
                if reply_to:
                    if not previous or previous["id"] != reply_to:
                        raise HardwareError("追问已失效，请重新发出完整指令")
                    scene["dialogue"] = {k: previous[k] for k in ("command", "question")}
                self.access.last_reply = None
                intent = directive or self.access.plan(text, scene, approved_once=True)
                receipt.update(intent=asdict(intent), raw_model_reply=self.access.last_reply,
                               planner="local_control" if directive else WEB_PLANNER_MODEL)
                if intent.kind == "ask":
                    receipt.update(status="clarify", message=intent.message)
                    with self.lock:
                        self.pending_question = {"id": command_id, "command": text, "question": intent.message}
                elif issue := commissioning_issue(intent):
                    receipt.update(status="rejected", message=issue)
                else:
                    with self.lock:
                        if epoch != self.epoch:
                            raise HardwareError("规划期间任务已暂停；旧计划已作废")
                    if any(item.kind == "wrist" for item in actions(intent)):
                        self._check_execution_ready()
                        # Check all prefixes against the immutable arm baseline, not just individual steps.
                        hardware = self.bridge.request("state")
                        self._accept_hardware(hardware)
                        offset = (hardware["raw_positions"]["wrist_flex"] -
                                  hardware["arm_baseline_raw"]["wrist_flex"]) * 360 / 4095
                        for item in actions(intent):
                            if item.kind == "wrist":
                                offset += item.amount
                                if abs(offset) > 3:
                                    raise HardwareError("整段动作将超出首次接通姿态 ±3°，未执行任何步骤")
                    receipt.update(status="success", message="已完成观察；持物状态仍未确认。")
                    for item in actions(intent):
                        if item.kind == "observe":
                            continue
                        self._check_execution_ready()
                        with self.lock:
                            if epoch != self.epoch:
                                raise HardwareError("任务已暂停")
                            before_jpeg = self.jpeg
                        (self.folder / f"{command_id}-step{len(receipt['steps']) + 1}-before.jpg").write_bytes(before_jpeg)
                        if control_generation is None:
                            raise HardwareError("驱动未提供暂停代次，拒绝运动")
                        motion_attempted = True
                        accepted = self.bridge.request("move_joint", joint="wrist_flex", delta_deg=item.amount,
                                                       expected_generation=control_generation)
                        receipt["steps"].append({"action": "wrist", "requested_deg": item.amount, "accepted": accepted})
                        deadline = time.monotonic() + 12
                        while True:
                            current = self.bridge.request("state")
                            self._accept_hardware(current)
                            motion = current.get("motion") or {}
                            if motion.get("status") != "running":
                                break
                            with self.lock:
                                cancelled = epoch != self.epoch
                            if cancelled or time.monotonic() > deadline:
                                self.pause("任务取消或动作等待超时")
                            time.sleep(0.05)
                        receipt["steps"][-1]["feedback"] = current
                        receipt["measurement"] = {"encoder_delta_deg": motion.get("encoder_delta_deg"),
                                                  "independent_measurement": None}
                        if motion.get("status") != "completed" or current.get("fault"):
                            receipt.update(status="unverified", message="未确认动作到位：" + str(current.get("fault") or motion.get("status")))
                            break
                        receipt.update(status="encoder_verified", message="腕关节编码器已确认到位；实际方向和角度仍需画面或量具独立核验。")
                    with self.lock:
                        self.pending_question = None
            with self.lock:
                receipt["after"] = self.scene
                if self.jpeg:
                    (self.folder / f"{command_id}-after.jpg").write_bytes(self.jpeg)
            receipt["hardware_after"] = self.bridge.request("state")
            self._accept_hardware(receipt["hardware_after"])
        except Exception as exc:
            receipt.update(status="error", message=str(exc))
            if motion_attempted:
                try:
                    receipt["exception_hold"] = self.pause("执行异常，取消剩余动作")
                except Exception as hold_exc:
                    receipt["exception_hold"] = {"confirmed": False, "error": str(hold_exc)}
        finally:
            receipt["wall_seconds"] = round(time.monotonic() - started, 3)
        try:
            return self._save_receipt(receipt)
        finally:
            with self.lock:
                self.inflight.discard(command_id)
                if regular:
                    self.busy = False

    def _check_execution_ready(self):
        state = self.state()
        if not state["ready_to_arm"] or state["paused"]:
            raise HardwareError("现场就绪、实时画面或暂停状态未通过检查")
        if "wrist_flex" not in state["hardware"].get("armed_joints", []):
            raise HardwareError("腕关节尚未接通；已生成计划，但没有运动")
        with self.lock:
            if time.monotonic() - self.last_heartbeat > 3:
                raise HardwareError("控制端心跳过期")

    def close(self):
        self.stop_event.set()
        for thread in self.threads:
            thread.join(timeout=4)
        if self.bridge:
            self.bridge.close()
        self.vision.source.close()


class RealCommand(BaseModel):
    id: UUID
    text: str = Field(min_length=1, max_length=600)
    issued_at_ms: int
    reply_to: UUID | None = None


class RealRelease(BaseModel):
    confirm_supported: bool = Field(strict=True)


def create_real_app(config, *, session=None):
    session = session or RealSession(config)
    asr_lock = asyncio.Lock()

    @asynccontextmanager
    async def lifespan(app):
        await asyncio.to_thread(session.start)
        app.state.session = session
        try:
            yield
        finally:
            await asyncio.to_thread(session.close)

    app = FastAPI(title="SO-101 真机调试", lifespan=lifespan)

    @app.middleware("http")
    async def origin_guard(request, call_next):
        if request.method == "POST" and not same_origin_request(request):
            return JSONResponse({"detail": "请从当前控制台发送请求"}, status_code=403)
        return await call_next(request)

    @app.exception_handler(HardwareError)
    async def hardware_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(ModelFailure)
    async def model_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=502)

    @app.get("/")
    def home():
        return FileResponse(Path(__file__).with_name("static") / "real.html")

    @app.get("/api/state")
    def state():
        return session.state()

    @app.get("/camera.jpg")
    def camera():
        with session.lock:
            frame = session.jpeg
        if not frame:
            raise HTTPException(503, "等待真实相机画面")
        return Response(frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.post("/api/heartbeat")
    def heartbeat():
        session.heartbeat()
        return {"ok": True}

    @app.post("/api/arm")
    async def arm():
        return await asyncio.to_thread(session.arm)

    @app.post("/api/pause")
    async def pause():
        return await asyncio.to_thread(session.pause)

    @app.post("/api/release")
    async def release(body: RealRelease):
        return await asyncio.to_thread(session.release, body.confirm_supported)

    @app.post("/api/commands")
    async def command(body: RealCommand):
        if abs(time.time() * 1000 - body.issued_at_ms) > 60000:
            raise HTTPException(409, "请求时间过期，请重新发送")
        return await asyncio.to_thread(session.execute, str(body.id), body.text,
                                       str(body.reply_to) if body.reply_to else None)

    @app.post("/api/transcribe")
    async def transcribe(file: UploadFile = File(...)):
        audio = await file.read(4 * 1024 * 1024 + 1)
        if not 0 < len(audio) <= 4 * 1024 * 1024:
            raise HTTPException(400, "录音应为 1 字节到 4 MiB")
        key = str(uuid4())
        (session.folder / (key + ".audio")).write_bytes(audio)
        started = time.monotonic()
        async with asr_lock:
            text = await asyncio.to_thread(session.access.transcribe, audio, approved_once=True)
        result = {"id": key, "text": text, "model": session.access.asr_model,
                  "audio_sha256": hashlib.sha256(audio).hexdigest(),
                  "wall_seconds": round(time.monotonic() - started, 3)}
        (session.folder / (key + "-asr.json")).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        return result

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8781)
    args = parser.parse_args()
    load_dotenv()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    import uvicorn
    uvicorn.run(create_real_app(config), host="127.0.0.1", port=args.port, access_log=False)


if __name__ == "__main__":
    main()
