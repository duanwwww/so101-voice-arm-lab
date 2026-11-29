"""One-shot DeepSeek-planned, deterministic SO-101 real transfer.

The model is called only by ``prepare`` and may select one reviewed recipe.
``execute`` never calls a model: it rechecks the cameras, adopts the existing
six-axis hold, and runs a fixed state machine through ``real_task_bridge.py``.
Unknown motion outcomes, failed visual gates and persistent hardware faults stop
the run without releasing torque or repeating a physical command.
"""
from __future__ import annotations

import argparse
from contextlib import suppress
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
from typing import Any

import cv2
import numpy as np

from arm_lab.model_access import ModelAccess, campus_api_key
from arm_lab.real_transfer_once import (EXPECTED_PLAN, REAL_TRANSFER_PROMPT,
                                        bounded_upward_request, bounded_vertical_request, encoder_fk_mm,
                                        observe_single_blue, stable_reference_gate,
                                        validate_model_plan)
from arm_lab.real_vision import CameraSource


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMMAND = "抓取当前夹口中的蓝色木块，沿机械臂固定底座的 X 轴正方向移动 50 毫米，然后放回桌面。"


def save_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Journal:
    def __init__(self, path: Path, initial: dict[str, Any] | None = None):
        self.path = path
        self.data = initial or {"schema_version": 1, "status": "running", "events": []}
        save_json(self.path, self.data)

    def event(self, kind: str, **data: Any) -> None:
        self.data["events"].append({
            "utc": datetime.now(timezone.utc).isoformat(),
            "monotonic_s": time.monotonic(),
            "kind": kind,
            **data,
        })
        save_json(self.path, self.data)

    def finish(self, status: str, message: str, **data: Any) -> None:
        self.data.update(status=status, message=message, **data)
        self.event("finished", status=status, message=message)


def reference(path: Path):
    image = cv2.imread(str(path))
    if image is None:
        raise RuntimeError(f"Cannot read reference image: {path}")
    return image, observe_single_blue(image)


def camera_gate(source: CameraSource, reference_observation, output: Path, label: str,
                *, center_limit_px: float = 10.0,
                area_ratio_min: float = .70, area_ratio_max: float = 1.35):
    output.mkdir(parents=True, exist_ok=True)
    rows, images = [], []
    last_error = None
    for index in range(5):
        try:
            captured = source.read()
            row = observe_single_blue(captured.bgr)
            rows.append(row)
            images.append(captured.bgr)
            if len(rows) == 3:
                break
        except (OSError, ValueError) as exc:
            last_error = exc
        time.sleep(.12)
    if len(rows) != 3:
        raise RuntimeError(f"{label}: camera gate collected only {len(rows)} valid frames: {last_error}")
    result = stable_reference_gate(
        rows, reference_observation, center_limit_px=center_limit_px,
        area_ratio_min=area_ratio_min, area_ratio_max=area_ratio_max)
    files = []
    for index, image in enumerate(images, 1):
        path = output / f"{label}-{index}.jpg"
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"Cannot save camera evidence: {path}")
        files.append(str(path))
    result["evidence"] = files
    return result, rows[-1]


class BridgeClient:
    def __init__(self, *, course_python: Path, port: str, robot_id: str,
                 bridge_log: Path, stderr_log: Path):
        self.counter = 0
        self.response_unknown = False
        stderr_log.parent.mkdir(parents=True, exist_ok=True)
        self.stderr_stream = stderr_log.open("x", encoding="utf-8")
        command = [
            str(course_python), "-u", str(ROOT / "scripts" / "real_task_bridge.py"),
            "--port", port, "--id", robot_id, "--out", str(bridge_log),
            "--recover-transient-gripper-status",
            "--recover-transient-voltage-status",
        ]
        self.process = subprocess.Popen(
            command, cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.stderr_stream, text=True, encoding="utf-8", bufsize=1)
        self.stdout_queue: queue.Queue[str | None] = queue.Queue()

        def read_stdout() -> None:
            try:
                for line in self.process.stdout:
                    self.stdout_queue.put(line)
            finally:
                self.stdout_queue.put(None)

        self.stdout_thread = threading.Thread(target=read_stdout, daemon=True)
        self.stdout_thread.start()
        try:
            ready = self._read_line(20)
            if ready.get("event") != "ready":
                raise RuntimeError(f"Bridge did not become ready: {ready}")
        except Exception:
            self.close()
            raise

    def _read_line(self, timeout_s: float) -> dict[str, Any]:
        # A background reader is required on Windows: TextIO.readline() blocks
        # and would make a nominal timeout ineffective when a live child stops
        # replying.  Once a timeout occurs, no later request may be sent.
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self.response_unknown = True
                raise TimeoutError("Bridge response timeout; command was not resent")
            try:
                line = self.stdout_queue.get(timeout=min(.1, remaining))
            except queue.Empty:
                if self.process.poll() is not None:
                    self.response_unknown = True
                    raise RuntimeError(f"Bridge exited with code {self.process.returncode}")
                continue
            if line is None:
                self.response_unknown = True
                raise RuntimeError(f"Bridge stdout closed with code {self.process.poll()}")
            try:
                return json.loads(line)
            except json.JSONDecodeError as exc:
                self.response_unknown = True
                raise RuntimeError("Bridge returned malformed JSON; result is unknown") from exc

    def request(self, op: str, *, request_id: str | None = None, **payload: Any) -> dict[str, Any]:
        self.counter += 1
        identifier = request_id or f"real-transfer:{self.counter:04d}:{op}"
        body = {"id": identifier, "op": op, **payload}
        try:
            self.process.stdin.write(json.dumps(body, ensure_ascii=False) + "\n")
            self.process.stdin.flush()
        except Exception as exc:
            self.response_unknown = True
            raise RuntimeError("Bridge command write result is unknown") from exc
        reply = self._read_line(10)
        if reply.get("id") != identifier:
            self.response_unknown = True
            raise RuntimeError("Bridge receipt id mismatch")
        if reply.get("ok") is not True:
            raise RuntimeError(reply.get("error", "Bridge rejected request"))
        return reply["result"]

    def wait_idle(self, expected_states: set[str], *, timeout_s: float = 60) -> dict[str, Any]:
        started = time.monotonic()
        while time.monotonic() - started <= timeout_s:
            state = self.request("observe")
            if state.get("fault"):
                raise RuntimeError(f"Bridge fault: {state['fault']}")
            if state.get("active") is None:
                if state.get("state") not in expected_states:
                    raise RuntimeError(f"Unexpected held state: {state.get('state')}")
                return state
            time.sleep(.25)
        raise TimeoutError("Physical action did not settle; it was not resent")

    def close(self) -> None:
        if getattr(self, "process", None) is not None and self.process.poll() is None:
            if self.response_unknown:
                # Do not enqueue another request behind an unknown result.
                with suppress(Exception):
                    self.process.stdin.close()
            else:
                with suppress(Exception):
                    self.request("exit")
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                # Termination sends no motor/register command.  Device torque
                # remains as-is, matching the bridge's no-auto-release rule.
                with suppress(Exception):
                    self.process.terminate()
                with suppress(Exception):
                    self.process.wait(timeout=3)
        with suppress(Exception):
            self.stderr_stream.close()


def prepare(args) -> int:
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    journal = Journal(output / "prepare.json", {
        "schema_version": 1,
        "status": "preparing",
        "command": args.command,
        "events": [],
    })
    fixed_source = CameraSource(mjpeg_url=args.fixed_url, timeout_s=1.5)
    wrist_source = CameraSource(mjpeg_url=args.wrist_url, timeout_s=1.5)
    try:
        _, fixed_reference = reference(args.fixed_reference)
        _, wrist_reference = reference(args.wrist_reference)
        fixed_gate, _ = camera_gate(fixed_source, fixed_reference, output / "frames",
                                    "prepare-fixed", center_limit_px=8)
        wrist_gate, _ = camera_gate(wrist_source, wrist_reference, output / "frames",
                                    "prepare-wrist", center_limit_px=10)
        journal.event("camera_preflight", fixed=fixed_gate, wrist=wrist_gate)
        task = {
            "command": args.command,
            "scene": {
                "object_count": 1,
                "object_color": "blue",
                "gripper_state": "OPEN_HOLD",
                "object_is_between_open_jaws": True,
                "fixed_camera": fixed_gate,
                "wrist_camera": wrist_gate,
            },
            "allowed_recipe": EXPECTED_PLAN,
        }
        key = campus_api_key()
        if not key:
            raise RuntimeError("Missing SJTU DeepSeek credential")
        access = ModelAccess(planner_model="deepseek-reasoner", max_tokens=160, timeout=120)
        raw_plan = access.chat_json(REAL_TRANSFER_PROMPT, task, key, approved_once=True)
        plan = validate_model_plan(raw_plan)
        journal.event("deepseek_plan", model="deepseek-reasoner", raw=raw_plan,
                      validated=plan, calls=access.used["deepseek"],
                      sent_scope="command and numeric camera summary only; no image bytes")
        prepared = {
            "schema_version": 1,
            "prepared_at_unix": time.time(),
            "command": args.command,
            "plan": plan,
            "model": "deepseek-reasoner",
            "fixed_url": args.fixed_url,
            "wrist_url": args.wrist_url,
            "fixed_reference": str(args.fixed_reference.resolve()),
            "wrist_reference": str(args.wrist_reference.resolve()),
            "fixed_reference_sha256": file_sha256(args.fixed_reference),
            "wrist_reference_sha256": file_sha256(args.wrist_reference),
            "prepare_camera_gate": {"fixed": fixed_gate, "wrist": wrist_gate},
        }
        save_json(output / "prepared-plan.json", prepared)
        journal.finish("prepared", "DeepSeek plan and camera preflight passed",
                       prepared_plan=str(output / "prepared-plan.json"))
        print(json.dumps({"status": "prepared", "plan": plan,
                          "path": str(output / "prepared-plan.json")}, ensure_ascii=False))
        return 0
    except Exception as exc:
        journal.finish("stopped", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        fixed_source.close()
        wrist_source.close()


def execute(args) -> int:
    prepared_path = args.prepared.resolve()
    prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
    plan = validate_model_plan(prepared.get("plan"))
    if time.time() - float(prepared.get("prepared_at_unix", 0)) > args.maximum_plan_age_s:
        raise RuntimeError("Prepared model plan is stale; no hardware action sent")
    fixed_reference_path = Path(prepared["fixed_reference"])
    wrist_reference_path = Path(prepared["wrist_reference"])
    if (file_sha256(fixed_reference_path) != prepared["fixed_reference_sha256"] or
            file_sha256(wrist_reference_path) != prepared["wrist_reference_sha256"]):
        raise RuntimeError("Camera reference changed after DeepSeek planning")

    output = prepared_path.parent
    execution_journal = output / "execution.json"
    if execution_journal.exists() or (output / "bridge.json").exists() or (output / "bridge.stderr.log").exists():
        raise RuntimeError("Execution audit files already exist; use resume for a known PAUSED_HOLD stop")
    journal = Journal(execution_journal, {
        "schema_version": 1,
        "status": "running",
        "plan": plan,
        "events": [],
    })
    fixed_source = CameraSource(mjpeg_url=prepared["fixed_url"], timeout_s=1.5)
    wrist_source = CameraSource(mjpeg_url=prepared["wrist_url"], timeout_s=1.5)
    bridge = None
    try:
        _, fixed_reference = reference(fixed_reference_path)
        _, wrist_open_reference = reference(wrist_reference_path)
        _, wrist_grip_reference = reference(args.gripped_wrist_reference)
        fixed_gate, _ = camera_gate(fixed_source, fixed_reference, output / "frames",
                                    "execute-fixed-preflight", center_limit_px=8)
        wrist_gate, _ = camera_gate(wrist_source, wrist_open_reference, output / "frames",
                                    "execute-wrist-preflight", center_limit_px=10)
        journal.event("execute_preflight", fixed=fixed_gate, wrist=wrist_gate)

        course_root = args.course_root.resolve()
        sys.path.insert(0, str(course_root))
        from so101_core import ArmModel, JOINTS
        model = ArmModel()
        bridge = BridgeClient(
            course_python=args.course_python.resolve(), port=args.port, robot_id=args.robot_id,
            bridge_log=output / "bridge.json", stderr_log=output / "bridge.stderr.log")
        observed = bridge.request("observe")
        actual = observed["actual"]
        if (observed.get("fault") is not None or observed.get("active") is not None or
                any(actual["status"].values()) or any(value != 1 for value in actual["torque"].values()) or
                min(actual["voltage_raw"].values()) < 45):
            raise RuntimeError("Six-axis preflight state is not healthy and held")
        expected_goals = {name: int(actual["goal_raw"][name]) for name in JOINTS}
        open_raw = expected_goals["gripper"]
        if not 2300 <= open_raw <= 2360:
            raise RuntimeError(f"Unexpected open gripper reference: {open_raw}")
        held = bridge.request("adopt_hold", expected_goals=expected_goals, open_raw=open_raw)
        calibration = held["calibration_raw"]
        baseline_xyz = encoder_fk_mm(model, held["actual"]["raw"], calibration, JOINTS)
        journal.event("hold_adopted", baseline_fk_mm=baseline_xyz.tolist(), state=held)

        bridge.request("close_gripper", max_raw=90)
        gripped = bridge.wait_idle({"GRIP_HOLD"}, timeout_s=20)
        grip_goal = int(gripped["gripper_goal_raw"])
        if not 2230 <= grip_goal <= 2250:
            raise RuntimeError(f"Unexpected contact-limited gripper goal: {grip_goal}")
        grip_gate, _ = camera_gate(wrist_source, wrist_grip_reference, output / "frames",
                                   "grip-verified", center_limit_px=12,
                                   area_ratio_min=.65, area_ratio_max=1.40)
        journal.event("grip_verified", gripper_goal_raw=grip_goal, wrist=grip_gate)

        before_lift = encoder_fk_mm(model, gripped["actual"]["raw"], calibration, JOINTS)
        bridge.request("move_relative", dx_mm=0.0, dy_mm=0.0, dz_mm=8.0,
                       path_reviewed=True, compensate_static_error=True)
        lifted = bridge.wait_idle({"GRIP_HOLD"}, timeout_s=45)
        after_lift = encoder_fk_mm(model, lifted["actual"]["raw"], calibration, JOINTS)
        lift_delta = after_lift - before_lift
        if not 3.0 <= lift_delta[2] <= 10.0:
            raise RuntimeError(f"Measured lift is outside [3,10] mm: {lift_delta.tolist()}")
        if lifted["gripper_goal_raw"] != grip_goal:
            raise RuntimeError("Gripper goal changed during lift")
        lift_gate, _ = camera_gate(wrist_source, wrist_grip_reference, output / "frames",
                                   "lift-verified", center_limit_px=14,
                                   area_ratio_min=.60, area_ratio_max=1.50)
        journal.event("lift_verified", encoder_fk_delta_mm=lift_delta.tolist(), wrist=lift_gate)

        before_transfer = after_lift
        bridge.request("move_relative", dx_mm=float(plan["delta_mm"]["x"]),
                       dy_mm=float(plan["delta_mm"]["y"]), dz_mm=0.0,
                       path_reviewed=True, compensate_static_error=True)
        transferred = bridge.wait_idle({"GRIP_HOLD"}, timeout_s=90)
        after_transfer = encoder_fk_mm(model, transferred["actual"]["raw"], calibration, JOINTS)
        transfer_delta = after_transfer - before_transfer
        if not 45.0 <= transfer_delta[0] <= 55.0 or abs(transfer_delta[1]) > 3.0 or abs(transfer_delta[2]) > 3.0:
            raise RuntimeError(f"Measured transfer left the reviewed corridor: {transfer_delta.tolist()}")
        if transferred["gripper_goal_raw"] != grip_goal:
            raise RuntimeError("Gripper goal changed during transfer")
        transfer_gate, _ = camera_gate(wrist_source, wrist_grip_reference, output / "frames",
                                       "transfer-verified", center_limit_px=15,
                                       area_ratio_min=.55, area_ratio_max=1.55)
        journal.event("transfer_verified", encoder_fk_delta_mm=transfer_delta.tolist(),
                      wrist=transfer_gate)

        current = transferred
        prior_abs_error = None
        for attempt in range(1, 5):
            xyz = encoder_fk_mm(model, current["actual"]["raw"], calibration, JOINTS)
            error = float(baseline_xyz[2] - xyz[2])
            command = bounded_vertical_request(error)
            journal.event("vertical_residual", attempt=attempt, current_fk_mm=xyz.tolist(),
                          baseline_z_mm=float(baseline_xyz[2]), error_mm=error,
                          command_mm=command)
            if command is None:
                break
            if attempt == 4:
                raise RuntimeError("Transport-height recovery budget exhausted")
            if prior_abs_error is not None and abs(error) >= prior_abs_error - .2:
                raise RuntimeError("Vertical residual did not monotonically improve")
            prior_abs_error = abs(error)
            bridge.request("move_relative", dx_mm=0.0, dy_mm=0.0, dz_mm=command,
                           path_reviewed=True, visual_clearance_verified=True,
                           compensate_static_error=True)
            current = bridge.wait_idle({"GRIP_HOLD"}, timeout_s=45)
        else:
            raise RuntimeError("Vertical residual correction budget exhausted")

        support_reference_gate, support_reference = camera_gate(
            fixed_source, observe_single_blue(fixed_source.read().bgr), output / "frames",
            "support-gate", center_limit_px=5, area_ratio_min=.75, area_ratio_max=1.30)
        journal.event("support_gate", fixed=support_reference_gate,
                      encoder_fk_mm=encoder_fk_mm(model, current["actual"]["raw"], calibration, JOINTS).tolist())
        bridge.request("open_gripper", supported_object=True)
        opened = bridge.wait_idle({"OPEN_HOLD"}, timeout_s=25)
        if opened["gripper_goal_raw"] != open_raw:
            raise RuntimeError("Gripper did not return to the adopted open goal")

        bridge.request("move_relative", dx_mm=0.0, dy_mm=0.0, dz_mm=5.0,
                       path_reviewed=True, compensate_static_error=True)
        retreated = bridge.wait_idle({"OPEN_HOLD"}, timeout_s=45)
        final_gate, _ = camera_gate(fixed_source, support_reference, output / "frames",
                                    "final-fixed", center_limit_px=5,
                                    area_ratio_min=.75, area_ratio_max=1.30)
        if retreated.get("fault") is not None or any(retreated["actual"]["status"].values()):
            raise RuntimeError("Final six-axis state is not healthy")
        journal.event("final_verified", fixed=final_gate, state=retreated)
        journal.finish("success", "DeepSeek-selected fixed transfer completed",
                       baseline_fk_mm=baseline_xyz.tolist(),
                       lift_delta_mm=lift_delta.tolist(), transfer_delta_mm=transfer_delta.tolist(),
                       final_state=retreated["state"])
        print(json.dumps({"status": "success", "lift_delta_mm": lift_delta.tolist(),
                          "transfer_delta_mm": transfer_delta.tolist(),
                          "journal": str(journal.path)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        journal.finish("stopped", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if bridge is not None:
            bridge.close()
        fixed_source.close()
        wrist_source.close()


def event_data(execution: dict[str, Any], kind: str) -> dict[str, Any]:
    rows = [row for row in execution.get("events", []) if row.get("kind") == kind]
    if len(rows) != 1:
        raise RuntimeError(f"Expected exactly one {kind!r} event, observed {len(rows)}")
    return rows[0]


def resume(args) -> int:
    """Resume the one known timeout stop without replanning or manual jogging."""
    execution_path = args.execution.resolve()
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    if execution.get("status") != "stopped" or "PAUSED_HOLD" not in execution.get("message", ""):
        raise RuntimeError("Resume accepts only the recorded deterministic PAUSED_HOLD stop")
    plan = validate_model_plan(execution.get("plan"))
    prepared_path = execution_path.parent / "prepared-plan.json"
    prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
    validate_model_plan(prepared.get("plan"))
    if file_sha256(Path(prepared["fixed_reference"])) != prepared["fixed_reference_sha256"]:
        raise RuntimeError("Fixed-camera reference changed after planning")
    if file_sha256(Path(prepared["wrist_reference"])) != prepared["wrist_reference_sha256"]:
        raise RuntimeError("Wrist-camera reference changed after planning")

    hold_event = event_data(execution, "hold_adopted")
    lift_event = event_data(execution, "lift_verified")
    grip_event = event_data(execution, "grip_verified")
    baseline_xyz = np.asarray(hold_event["baseline_fk_mm"], dtype=float)
    lift_delta = np.asarray(lift_event["encoder_fk_delta_mm"], dtype=float)
    if baseline_xyz.shape != (3,) or lift_delta.shape != (3,) or not np.isfinite(
            np.r_[baseline_xyz, lift_delta]).all():
        raise RuntimeError("Recorded FK evidence is invalid")
    target_transport_xyz = baseline_xyz + lift_delta + np.asarray(
        [float(plan["delta_mm"]["x"]), float(plan["delta_mm"]["y"]), 0.0])
    open_raw = int(hold_event["state"]["gripper_goal_raw"])
    grip_goal = int(grip_event["gripper_goal_raw"])
    if not 2300 <= open_raw <= 2360 or not 2230 <= grip_goal <= 2250:
        raise RuntimeError("Recorded gripper evidence is outside the reviewed values")

    run_label = args.run_label
    if not run_label or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for character in run_label):
        raise RuntimeError("run-label must contain only letters, digits, '-' or '_'")
    output = execution_path.parent
    journal_path = output / f"{run_label}.json"
    bridge_log_path = output / f"bridge-{run_label}.json"
    stderr_log_path = output / f"bridge-{run_label}.stderr.log"
    if any(path.exists() for path in (journal_path, bridge_log_path, stderr_log_path)):
        raise RuntimeError("run-label already has audit files; choose a new label")
    journal = Journal(journal_path, {
        "schema_version": 1,
        "status": "running",
        "source_execution": str(execution_path),
        "plan": plan,
        "events": [],
    })
    fixed_source = CameraSource(mjpeg_url=prepared["fixed_url"], timeout_s=1.5)
    wrist_source = CameraSource(mjpeg_url=prepared["wrist_url"], timeout_s=1.5)
    bridge = None
    try:
        _, wrist_grip_reference = reference(args.gripped_wrist_reference)
        wrist_gate, _ = camera_gate(
            wrist_source, wrist_grip_reference, output / "frames", f"{run_label}-wrist-preflight",
            center_limit_px=18, area_ratio_min=.50, area_ratio_max=1.70)
        # The fixed view has legitimately moved since the initial pick.  Use a
        # fresh frame only as the reference for a three-frame stability gate.
        fixed_now = observe_single_blue(fixed_source.read().bgr)
        fixed_gate, _ = camera_gate(
            fixed_source, fixed_now, output / "frames", f"{run_label}-fixed-preflight",
            center_limit_px=5, area_ratio_min=.75, area_ratio_max=1.30)
        journal.event("resume_preflight", fixed=fixed_gate, wrist=wrist_gate,
                      target_transport_fk_mm=target_transport_xyz.tolist())

        course_root = args.course_root.resolve()
        sys.path.insert(0, str(course_root))
        from so101_core import ArmModel, JOINTS
        model = ArmModel()
        bridge = BridgeClient(
            course_python=args.course_python.resolve(), port=args.port, robot_id=args.robot_id,
            bridge_log=bridge_log_path, stderr_log=stderr_log_path)
        observed = bridge.request("observe")
        actual = observed["actual"]
        if (observed.get("fault") is not None or observed.get("active") is not None or
                any(actual["status"].values()) or
                any(value != 1 for value in actual["torque"].values()) or
                min(actual["voltage_raw"].values()) < 45):
            raise RuntimeError("Resume preflight is not a healthy six-axis hold")
        expected_goals = {name: int(actual["goal_raw"][name]) for name in JOINTS}
        if expected_goals["gripper"] != grip_goal:
            raise RuntimeError("Live gripper goal no longer matches the verified grip")
        grip_lag = int(actual["raw"]["gripper"] - grip_goal)
        if not 8 <= grip_lag <= 30:
            raise RuntimeError(f"Live contact lag is outside the reviewed range: {grip_lag}")
        held = bridge.request("adopt_hold", expected_goals=expected_goals, open_raw=open_raw)
        calibration = held["calibration_raw"]
        current_xyz = encoder_fk_mm(model, held["actual"]["raw"], calibration, JOINTS)
        journal.event("resume_hold_adopted", current_fk_mm=current_xyz.tolist(),
                      grip_lag_raw=grip_lag, state=held)

        # First restore the already-reviewed transport height.  This avoids
        # continuing sideways while the prior timeout hold is near the table.
        previous_error = None
        current = held
        for attempt in range(1, 5):
            current_xyz = encoder_fk_mm(model, current["actual"]["raw"], calibration, JOINTS)
            error = float(target_transport_xyz[2] - current_xyz[2])
            command = bounded_upward_request(error, tolerance_mm=1.5)
            journal.event("transport_height_residual", attempt=attempt,
                          current_fk_mm=current_xyz.tolist(), error_mm=error,
                          command_mm=command)
            if command is None:
                break
            if attempt == 4:
                raise RuntimeError("Transport-height recovery budget exhausted")
            if previous_error is not None and error >= previous_error - .4:
                raise RuntimeError("Transport-height recovery did not monotonically improve")
            previous_error = error
            bridge.request("move_relative", dx_mm=0.0, dy_mm=0.0, dz_mm=command,
                           path_reviewed=True, compensate_static_error=True)
            current = bridge.wait_idle({"ENGAGED_HOLD"}, timeout_s=55)
            if current["gripper_goal_raw"] != grip_goal:
                raise RuntimeError("Gripper goal changed during height recovery")
            camera_gate(wrist_source, wrist_grip_reference, output / "frames",
                        f"{run_label}-lift-{attempt}", center_limit_px=18,
                        area_ratio_min=.50, area_ratio_max=1.70)

        # Continue to the original model-space target, with at most two
        # measured residuals.  Unknown outcomes are never resent.
        previous_abs_error = None
        for attempt in range(1, 4):
            current_xyz = encoder_fk_mm(model, current["actual"]["raw"], calibration, JOINTS)
            error_x = float(target_transport_xyz[0] - current_xyz[0])
            journal.event("horizontal_residual", attempt=attempt,
                          current_fk_mm=current_xyz.tolist(), error_x_mm=error_x)
            if abs(error_x) <= 5.0:
                break
            if attempt == 3:
                raise RuntimeError("Horizontal recovery budget exhausted")
            if not 0 < error_x <= 40.0:
                raise RuntimeError(f"Remaining X is outside the reviewed recovery corridor: {error_x:.2f} mm")
            if previous_abs_error is not None and abs(error_x) >= previous_abs_error - 1.0:
                raise RuntimeError("Horizontal recovery did not monotonically improve")
            previous_abs_error = abs(error_x)
            bridge.request("move_relative", dx_mm=max(3.0, error_x), dy_mm=0.0, dz_mm=0.0,
                           path_reviewed=True, compensate_static_error=True)
            current = bridge.wait_idle({"ENGAGED_HOLD"}, timeout_s=85)
            if current["gripper_goal_raw"] != grip_goal:
                raise RuntimeError("Gripper goal changed during horizontal recovery")
            camera_gate(wrist_source, wrist_grip_reference, output / "frames",
                        f"{run_label}-transfer-{attempt}", center_limit_px=20,
                        area_ratio_min=.45, area_ratio_max=1.80)

        current_xyz = encoder_fk_mm(model, current["actual"]["raw"], calibration, JOINTS)
        if abs(current_xyz[0] - target_transport_xyz[0]) > 5.0:
            raise RuntimeError("Horizontal target was not reached within 5 mm")
        if abs(current_xyz[1] - target_transport_xyz[1]) > 5.0:
            raise RuntimeError("Horizontal recovery left the reviewed Y corridor")
        journal.event("transfer_recovered", current_fk_mm=current_xyz.tolist(),
                      target_fk_mm=target_transport_xyz.tolist())

        # Descend to the recorded table-height proxy.  Fresh fixed-camera
        # stability is required before each downward command.
        prior_abs_error = None
        support_reference = None
        for attempt in range(1, 5):
            xyz = encoder_fk_mm(model, current["actual"]["raw"], calibration, JOINTS)
            error = float(baseline_xyz[2] - xyz[2])
            command = bounded_vertical_request(error)
            journal.event("placement_height_residual", attempt=attempt,
                          current_fk_mm=xyz.tolist(), baseline_z_mm=float(baseline_xyz[2]),
                          error_mm=error, command_mm=command)
            if command is None:
                break
            if attempt == 4:
                raise RuntimeError("Placement-height correction budget exhausted")
            if prior_abs_error is not None and abs(error) >= prior_abs_error - .3:
                raise RuntimeError("Placement-height residual did not monotonically improve")
            prior_abs_error = abs(error)
            fixed_now = observe_single_blue(fixed_source.read().bgr)
            camera_gate(fixed_source, fixed_now, output / "frames",
                        f"{run_label}-descent-clear-{attempt}", center_limit_px=5,
                        area_ratio_min=.75, area_ratio_max=1.30)
            bridge.request("move_relative", dx_mm=0.0, dy_mm=0.0, dz_mm=command,
                           path_reviewed=True, visual_clearance_verified=True,
                           compensate_static_error=True)
            current = bridge.wait_idle({"ENGAGED_HOLD"}, timeout_s=55)

        support_reference = observe_single_blue(fixed_source.read().bgr)
        support_gate, _ = camera_gate(
            fixed_source, support_reference, output / "frames", f"{run_label}-support-gate",
            center_limit_px=5, area_ratio_min=.75, area_ratio_max=1.30)
        journal.event("support_gate", fixed=support_gate,
                      encoder_fk_mm=encoder_fk_mm(
                          model, current["actual"]["raw"], calibration, JOINTS).tolist())
        bridge.request("open_gripper", supported_object=True)
        opened = bridge.wait_idle({"OPEN_HOLD"}, timeout_s=25)
        if opened["gripper_goal_raw"] != open_raw:
            raise RuntimeError("Gripper did not return to the recorded open goal")

        bridge.request("move_relative", dx_mm=0.0, dy_mm=0.0, dz_mm=5.0,
                       path_reviewed=True, compensate_static_error=True)
        retreated = bridge.wait_idle({"OPEN_HOLD"}, timeout_s=55)
        final_gate, _ = camera_gate(
            fixed_source, support_reference, output / "frames", f"{run_label}-final-fixed",
            center_limit_px=8, area_ratio_min=.65, area_ratio_max=1.50)
        if retreated.get("fault") is not None or any(retreated["actual"]["status"].values()):
            raise RuntimeError("Final six-axis state is not healthy")
        final_xyz = encoder_fk_mm(model, retreated["actual"]["raw"], calibration, JOINTS)
        journal.event("final_verified", fixed=final_gate, final_fk_mm=final_xyz.tolist(),
                      state=retreated)
        journal.finish("success", "Fixed recovery completed the DeepSeek-selected transfer",
                       target_transport_fk_mm=target_transport_xyz.tolist(),
                       final_fk_mm=final_xyz.tolist(), final_state=retreated["state"])
        print(json.dumps({"status": "success", "journal": str(journal.path),
                          "target_transport_fk_mm": target_transport_xyz.tolist(),
                          "final_fk_mm": final_xyz.tolist()}, ensure_ascii=False))
        return 0
    except Exception as exc:
        journal.finish("stopped", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if bridge is not None:
            bridge.close()
        fixed_source.close()
        wrist_source.close()


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    prepare_cmd = sub.add_parser("prepare")
    prepare_cmd.add_argument("--out", type=Path, required=True)
    prepare_cmd.add_argument("--command", default=DEFAULT_COMMAND)
    prepare_cmd.add_argument("--fixed-url", default="http://127.0.0.1:8782/stream.mjpg")
    prepare_cmd.add_argument("--wrist-url", default="http://127.0.0.1:8780/stream.mjpg")
    prepare_cmd.add_argument("--fixed-reference", type=Path, default=ROOT / "outputs/hardware/20261130/success-place-open-fixed.jpg")
    prepare_cmd.add_argument("--wrist-reference", type=Path, default=ROOT / "outputs/hardware/20261130/success-place-open-wrist.jpg")
    prepare_cmd.set_defaults(function=prepare)

    execute_cmd = sub.add_parser("execute")
    execute_cmd.add_argument("--prepared", type=Path, required=True)
    execute_cmd.add_argument("--course-root", type=Path, default=ROOT.parent / "so101_lab_new")
    execute_cmd.add_argument("--course-python", type=Path, default=ROOT.parent / "so101_lab_new/.venv/Scripts/python.exe")
    execute_cmd.add_argument("--gripped-wrist-reference", type=Path, default=ROOT / "outputs/hardware/20261130/lifted-gripped-wrist.jpg")
    execute_cmd.add_argument("--port", default="COM11")
    execute_cmd.add_argument("--robot-id", default="voice_arm_so101_20261129_b")
    execute_cmd.add_argument("--maximum-plan-age-s", type=float, default=900)
    execute_cmd.set_defaults(function=execute)

    resume_cmd = sub.add_parser("resume")
    resume_cmd.add_argument("--execution", type=Path, required=True)
    resume_cmd.add_argument("--course-root", type=Path, default=ROOT.parent / "so101_lab_new")
    resume_cmd.add_argument("--course-python", type=Path, default=ROOT.parent / "so101_lab_new/.venv/Scripts/python.exe")
    resume_cmd.add_argument("--gripped-wrist-reference", type=Path, default=ROOT / "outputs/hardware/20261130/lifted-gripped-wrist.jpg")
    resume_cmd.add_argument("--port", default="COM11")
    resume_cmd.add_argument("--robot-id", default="voice_arm_so101_20261129_b")
    resume_cmd.add_argument("--run-label", default="resume-02")
    resume_cmd.set_defaults(function=resume)
    return cli


def main() -> int:
    args = parser().parse_args()
    return args.function(args)


if __name__ == "__main__":
    raise SystemExit(main())
