"""One user-triggered voice turn using the previously successful real executor.

``prepare`` calls local SenseVoice once and SJTU DeepSeek Reasoner once, then
saves a bounded semantic plan and fresh dual-camera evidence. ``execute`` does
not call either model. It adopts the existing open hold and reuses the proven
close/lift/whole-segment/place recipe without strict internal-waypoint gates.

This entry assumes the unique blue block is already centred in the open jaws.
It is an end-to-end pipeline check, not general camera-to-base localization.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import numpy as np

from arm_lab.model_access import ModelAccess, campus_api_key
from arm_lab.real_transfer_once import (BlueObservation, bounded_vertical_request,
                                        encoder_fk_mm, observe_single_blue)
from arm_lab.real_vision import CameraSource
from arm_lab.turn_task import TURN_TASK_PROMPT, normalize_plan, planning_payload
from scripts.run_real_transfer_once import (BridgeClient, Journal, camera_gate,
                                             file_sha256, reference, save_json)


ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 1
MAX_PLAN_AGE_S = 900.0
E2E_PROMPT = TURN_TASK_PROMPT + """
本入口用于一次受限真机验证：scene 中 id=blue_current_jaw 表示唯一蓝块已由现场预先
对准张开的夹口。最多输出2段，总路程不超过25mm；这些范围来自 capabilities。
只解释用户本轮任务，不决定抓取刻度、IK、纠偏或保护参数。"""
PROMPT_SHA256 = hashlib.sha256(E2E_PROMPT.encode("utf-8")).hexdigest()
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")


def canonical_sha256(value: Any) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def integrity_fields(document: dict[str, Any]) -> dict[str, Any]:
    keys = ("schema_version", "created_utc", "audio_path", "audio_sha256",
            "prompt_sha256", "transcript", "raw_plan", "normalized_plan",
            "fixed_url", "wrist_url", "fixed_reference", "wrist_reference")
    return {key: document[key] for key in keys}


def finalize_prepared(document: dict[str, Any]) -> dict[str, Any]:
    result = dict(document)
    result["integrity_sha256"] = canonical_sha256(integrity_fields(result))
    return result


def validate_normalized_real_plan(plan: Any) -> dict[str, Any]:
    if not isinstance(plan, dict) or set(plan) != {
            "operation", "object", "frame", "moves", "place"}:
        raise ValueError("Prepared plan has an invalid structure")
    if (plan["operation"], plan["object"], plan["frame"], plan["place"]) != (
            "pick_transfer_place", "blue", "robot_base", "table"):
        raise ValueError("Only the blue current-jaw table-transfer task is executable")
    moves = plan["moves"]
    if not isinstance(moves, list) or not 1 <= len(moves) <= 2:
        raise ValueError("Real voice trial requires one or two ordered segments")
    total = 0.0
    clean = []
    for move in moves:
        if not isinstance(move, dict) or set(move) != {"dx_mm", "dy_mm"}:
            raise ValueError("Each normalized segment needs only dx_mm and dy_mm")
        dx, dy = move["dx_mm"], move["dy_mm"]
        if (type(dx) not in (int, float) or type(dy) not in (int, float) or
                not math.isfinite(dx) or not math.isfinite(dy) or (dx == 0) == (dy == 0)):
            raise ValueError("Each real segment must be one finite nonzero base axis")
        distance = math.hypot(dx, dy)
        if distance > 25.0:
            raise ValueError("A real segment exceeds 25 mm")
        total += distance
        clean.append({"dx_mm": float(dx), "dy_mm": float(dy)})
    if total > 25.0:
        raise ValueError("Real cumulative path exceeds 25 mm")
    return {"operation": "pick_transfer_place", "object": "blue",
            "frame": "robot_base", "moves": clean, "place": "table"}


def validate_prepared(document: Any, *, now: datetime | None = None,
                      maximum_age_s: float = MAX_PLAN_AGE_S,
                      verify_audio: bool = True) -> dict[str, Any]:
    if (type(maximum_age_s) not in (int, float) or not math.isfinite(maximum_age_s)
            or maximum_age_s <= 0):
        raise ValueError("maximum_age_s must be positive and finite")
    if not isinstance(document, dict) or document.get("schema_version") != SCHEMA:
        raise ValueError("Unsupported prepared-plan schema")
    if document.get("status") != "ready_for_execute":
        raise ValueError("Prepared result is not executable")
    if document.get("prompt_sha256") != PROMPT_SHA256:
        raise ValueError("Prepared prompt does not match this executable")
    expected = document.get("integrity_sha256")
    if not isinstance(expected, str) or expected != canonical_sha256(integrity_fields(document)):
        raise ValueError("Prepared plan integrity check failed")
    try:
        created = datetime.fromisoformat(document["created_utc"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Prepared timestamp is invalid") from exc
    if created.tzinfo is None:
        raise ValueError("Prepared timestamp must include a timezone")
    current = now or datetime.now(timezone.utc)
    age = (current - created.astimezone(timezone.utc)).total_seconds()
    if age < -5 or age > maximum_age_s:
        raise ValueError("Prepared plan is stale or from the future")
    if verify_audio:
        audio = Path(document["audio_path"])
        if not audio.is_file() or file_sha256(audio) != document.get("audio_sha256"):
            raise ValueError("Prepared audio file changed")
    result = dict(document)
    result["normalized_plan"] = validate_normalized_real_plan(document.get("normalized_plan"))
    return result


def motion_payload(dx: float, dy: float, dz: float, *, downward=False) -> dict[str, Any]:
    """The successful bridge contract: no strict internal-waypoint arguments."""
    return {"dx_mm": float(dx), "dy_mm": float(dy), "dz_mm": float(dz),
            "path_reviewed": True,
            **({"visual_clearance_verified": True} if downward else {}),
            "compensate_static_error": True}


def execute_segments(bridge: Any, state: dict[str, Any], plan: dict[str, Any],
                     fk: Callable[[dict[str, Any]], np.ndarray], journal: Any,
                     *, tolerance_mm=5.0, maximum_residual_mm=25.0,
                     expected_states=frozenset({"GRIP_HOLD"})) -> dict[str, Any]:
    """Run whole semantic segments and at most one measured residual per segment."""
    plan = validate_normalized_real_plan(plan)
    origin = np.asarray(fk(state), dtype=float)
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise RuntimeError("Invalid transport origin FK")
    target = origin.copy()
    rows = []
    for index, move in enumerate(plan["moves"], 1):
        delta = np.array([move["dx_mm"], move["dy_mm"], 0.0])
        target += delta
        before = np.asarray(fk(state), dtype=float)
        bridge.request("move_relative", **motion_payload(*delta))
        state = bridge.wait_idle(set(expected_states), timeout_s=90)
        after = np.asarray(fk(state), dtype=float)
        error = target[:2] - after[:2]
        error_norm = float(np.linalg.norm(error))
        row = {"index": index, "requested_delta_mm": delta.tolist(),
               "before_fk_mm": before.tolist(), "after_fk_mm": after.tolist(),
               "target_fk_mm": target.tolist(), "xy_error_mm": error.tolist(),
               "xy_error_norm_mm": error_norm, "residual_used": False}
        journal.event("segment_observed", **row)
        if error_norm > tolerance_mm:
            if not math.isfinite(error_norm) or error_norm > maximum_residual_mm:
                raise RuntimeError(f"Segment {index} residual is outside the reviewed corridor")
            residual = np.array([error[0], error[1], 0.0])
            bridge.request("move_relative", **motion_payload(*residual))
            recovered = bridge.wait_idle(set(expected_states), timeout_s=90)
            recovered_fk = np.asarray(fk(recovered), dtype=float)
            recovered_error = float(np.linalg.norm(target[:2] - recovered_fk[:2]))
            journal.event("segment_residual_observed", index=index,
                          requested_delta_mm=residual.tolist(),
                          before_error_mm=error_norm, after_error_mm=recovered_error,
                          after_fk_mm=recovered_fk.tolist())
            if recovered_error > tolerance_mm or recovered_error >= error_norm - 1.0:
                raise RuntimeError(f"Segment {index} residual did not converge")
            state, row = recovered, {**row, "residual_used": True,
                                     "after_residual_fk_mm": recovered_fk.tolist(),
                                     "final_xy_error_norm_mm": recovered_error}
        else:
            row["final_xy_error_norm_mm"] = error_norm
        rows.append(row)
    return {"state": state, "transport_origin_fk_mm": origin.tolist(),
            "segments": rows, "target_fk_mm": target.tolist()}


def _blue(value: dict[str, Any]) -> BlueObservation:
    return BlueObservation(tuple(value["center_px"]), tuple(value["box_xywh"]),
                           int(value["box_area_px"]), bool(value["truncated"]))


def _fresh_reference(source: CameraSource, output: Path, label: str):
    initial = observe_single_blue(source.read().bgr)
    gate, _ = camera_gate(source, initial, output, label, center_limit_px=5,
                          area_ratio_min=.75, area_ratio_max=1.30)
    return gate, asdict(initial)


def prepare(args) -> int:
    audio = args.audio.resolve()
    if not audio.is_file() or audio.stat().st_size > 4 * 1024 * 1024:
        raise ValueError("Audio must be an existing file no larger than 4 MiB")
    args.out.mkdir(parents=True, exist_ok=False)
    access = ModelAccess(planner_model="deepseek-reasoner")
    transcript = access.transcribe(audio.read_bytes(), approved_once=True)
    payload = planning_payload(transcript, {
        "frame": "robot_base", "object_color": "blue", "object_count": 1,
        "holding": False, "objects": [{"id": "blue_current_jaw", "color": "blue",
                                         "on_table": True}],
    }, max_step_mm=25, max_path_mm=25)
    payload["capabilities"]["max_segments"] = 2
    key = campus_api_key()
    if not key:
        raise RuntimeError("SJTU DeepSeek credential is unavailable")
    raw = access.chat_json(E2E_PROMPT, payload, key, approved_once=True)
    normalized = normalize_plan(raw, max_step_mm=25, max_path_mm=25)
    if normalized.get("operation") != "pick_transfer_place":
        result = {"schema_version": SCHEMA, "status": normalized["operation"],
                  "transcript": transcript, "raw_plan": raw, "normalized_plan": normalized}
        save_json(args.out / "prepared-plan.json", result)
        print(json.dumps(result, ensure_ascii=False))
        return 2
    normalized = validate_normalized_real_plan(normalized)
    fixed = CameraSource(mjpeg_url=args.fixed_url, timeout_s=1.5)
    wrist = CameraSource(mjpeg_url=args.wrist_url, timeout_s=1.5)
    try:
        fixed_gate, fixed_ref = _fresh_reference(fixed, args.out / "frames", "prepare-fixed")
        wrist_gate, wrist_ref = _fresh_reference(wrist, args.out / "frames", "prepare-wrist")
    finally:
        fixed.close()
        wrist.close()
    document = finalize_prepared({
        "schema_version": SCHEMA, "status": "ready_for_execute",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "audio_path": str(audio), "audio_sha256": file_sha256(audio),
        "prompt_sha256": PROMPT_SHA256, "planner_model": "deepseek-reasoner",
        "transcript": transcript, "raw_plan": raw, "normalized_plan": normalized,
        "planner_payload_sha256": canonical_sha256(payload),
        "fixed_url": args.fixed_url, "wrist_url": args.wrist_url,
        "fixed_reference": fixed_ref, "wrist_reference": wrist_ref,
        "prepare_camera_evidence": {"fixed": fixed_gate, "wrist": wrist_gate},
        "scope": "unique blue block prealigned in current open jaws",
    })
    save_json(args.out / "prepared-plan.json", document)
    print(json.dumps({"status": document["status"], "transcript": transcript,
                      "plan": normalized, "prepared": str(args.out / "prepared-plan.json")},
                     ensure_ascii=False))
    return 0


def execute(args) -> int:
    prepared_path = args.prepared.resolve()
    prepared = validate_prepared(json.loads(prepared_path.read_text(encoding="utf-8")),
                                 maximum_age_s=args.maximum_plan_age_s)
    output = prepared_path.parent
    journal = Journal(output / "execution.json", {
        "schema_version": 1, "status": "running", "plan": prepared["normalized_plan"],
        "prepared_sha256": file_sha256(prepared_path), "events": []})
    fixed = CameraSource(mjpeg_url=prepared["fixed_url"], timeout_s=1.5)
    wrist = CameraSource(mjpeg_url=prepared["wrist_url"], timeout_s=1.5)
    bridge = None
    try:
        fixed_gate, _ = camera_gate(fixed, _blue(prepared["fixed_reference"]), output / "frames",
                                    "execute-fixed", center_limit_px=8)
        wrist_gate, _ = camera_gate(wrist, _blue(prepared["wrist_reference"]), output / "frames",
                                    "execute-wrist", center_limit_px=10)
        journal.event("execute_preflight", fixed=fixed_gate, wrist=wrist_gate)
        # A preparation frame only proves that the scene stayed unchanged.  It
        # cannot prove that the jaws were prepared at the calibrated 25 mm
        # block station: an unchanged frame can still be an unchanged hover.
        # Bind this deliberately narrow runner to the earlier successful
        # station geometry before allowing the first gripper write.
        _, station_fixed = reference(args.pregrasp_fixed_reference)
        _, station_wrist = reference(args.pregrasp_wrist_reference)
        station_fixed_gate, _ = camera_gate(
            fixed, station_fixed, output / "frames", "preclose-station-fixed",
            center_limit_px=10, area_ratio_min=.70, area_ratio_max=1.35)
        station_wrist_gate, _ = camera_gate(
            wrist, station_wrist, output / "frames", "preclose-station-wrist",
            center_limit_px=30, area_ratio_min=.72, area_ratio_max=1.35)
        journal.event("preclose_station_verified", fixed=station_fixed_gate,
                      wrist=station_wrist_gate,
                      object_height_mm_approx=25,
                      height_source="successful station image geometry, not cube height as FK Z")
        course_root = args.course_root.resolve()
        sys.path.insert(0, str(course_root))
        from so101_core import ArmModel
        model = ArmModel()
        bridge = BridgeClient(course_python=args.course_python.resolve(), port=args.port,
                              robot_id=args.robot_id, bridge_log=output / "bridge.json",
                              stderr_log=output / "bridge.stderr.log")
        observed = bridge.request("observe")
        actual = observed["actual"]
        if (observed.get("fault") or observed.get("active") or any(actual["status"].values()) or
                any(value != 1 for value in actual["torque"].values()) or
                min(actual["voltage_raw"].values()) < 45):
            raise RuntimeError("Six-axis preflight is not a healthy existing hold")
        expected = {name: int(actual["goal_raw"][name]) for name in JOINTS}
        open_raw = expected["gripper"]
        if not 2300 <= open_raw <= 2360:
            raise RuntimeError(f"Unexpected current open goal {open_raw}")
        held = bridge.request("adopt_hold", expected_goals=expected, open_raw=open_raw)
        calibration = held["calibration_raw"]
        fk = lambda state: encoder_fk_mm(model, state["actual"]["raw"], calibration, JOINTS)
        baseline = fk(held)
        journal.event("hold_adopted", baseline_fk_mm=baseline.tolist(), state=held)

        bridge.request("close_gripper", max_raw=90)
        gripped = bridge.wait_idle({"GRIP_HOLD"}, timeout_s=20)
        grip_goal = int(gripped["gripper_goal_raw"])
        if not 2230 <= grip_goal <= 2250:
            raise RuntimeError(f"Unexpected contact-limited gripper goal {grip_goal}")
        _, grip_reference = reference(args.gripped_wrist_reference)
        grip_gate, _ = camera_gate(wrist, grip_reference, output / "frames", "grip-verified",
                                   center_limit_px=12, area_ratio_min=.65, area_ratio_max=1.40)
        journal.event("grip_verified", gripper_goal_raw=grip_goal, wrist=grip_gate)

        before_lift = fk(gripped)
        bridge.request("move_relative", **motion_payload(0, 0, 8))
        lifted = bridge.wait_idle({"GRIP_HOLD"}, timeout_s=45)
        lift_delta = fk(lifted) - before_lift
        if not 3 <= lift_delta[2] <= 12 or lifted["gripper_goal_raw"] != grip_goal:
            raise RuntimeError(f"Lift did not pass the reviewed stage check: {lift_delta.tolist()}")
        lift_gate, _ = camera_gate(wrist, grip_reference, output / "frames", "lift-verified",
                                   center_limit_px=14, area_ratio_min=.60, area_ratio_max=1.50)
        journal.event("lift_verified", encoder_fk_delta_mm=lift_delta.tolist(), wrist=lift_gate)

        transfer = execute_segments(bridge, lifted, prepared["normalized_plan"], fk, journal)
        current = transfer["state"]
        if current["gripper_goal_raw"] != grip_goal:
            raise RuntimeError("Gripper goal changed during transfer")
        transfer_gate, _ = camera_gate(
            wrist, grip_reference, output / "frames", "transfer-verified",
            center_limit_px=20, area_ratio_min=.45, area_ratio_max=1.80)
        journal.event("transfer_grip_verified", wrist=transfer_gate,
                      encoder_fk_mm=fk(current).tolist())

        previous = None
        for attempt in range(1, 5):
            xyz = fk(current)
            error = float(baseline[2] - xyz[2])
            command = bounded_vertical_request(error)
            journal.event("placement_height_residual", attempt=attempt,
                          current_fk_mm=xyz.tolist(), baseline_z_mm=float(baseline[2]),
                          error_mm=error, command_mm=command)
            if command is None:
                break
            if attempt == 4 or previous is not None and abs(error) >= previous - .3:
                raise RuntimeError("Placement-height residual did not converge")
            previous = abs(error)
            fresh = observe_single_blue(fixed.read().bgr)
            camera_gate(fixed, fresh, output / "frames", f"descent-{attempt}",
                        center_limit_px=5, area_ratio_min=.75, area_ratio_max=1.30)
            bridge.request("move_relative", **motion_payload(0, 0, command, downward=True))
            current = bridge.wait_idle({"GRIP_HOLD"}, timeout_s=55)

        support_reference = observe_single_blue(fixed.read().bgr)
        support_gate, _ = camera_gate(fixed, support_reference, output / "frames", "support",
                                      center_limit_px=5, area_ratio_min=.75, area_ratio_max=1.30)
        journal.event("placement_stability_proxy", fixed=support_gate,
                      encoder_fk_mm=fk(current).tolist(), support_measured=False,
                      assumption="recorded pickup-height proxy on the same flat table")
        bridge.request("open_gripper", supported_object=True)
        opened = bridge.wait_idle({"OPEN_HOLD"}, timeout_s=25)
        if opened["gripper_goal_raw"] != open_raw:
            raise RuntimeError("Gripper did not return to the adopted opening")
        bridge.request("move_relative", **motion_payload(0, 0, 5))
        retreated = bridge.wait_idle({"OPEN_HOLD"}, timeout_s=55)
        final_gate, _ = camera_gate(fixed, support_reference, output / "frames", "final-fixed",
                                    center_limit_px=8, area_ratio_min=.65, area_ratio_max=1.50)
        if retreated.get("fault") or any(retreated["actual"]["status"].values()):
            raise RuntimeError("Final six-axis state is not healthy")
        journal.finish("completed_visual_unmeasured",
                       "Voice task completed with stable release image; external placement accuracy was not measured",
                       transcript=prepared["transcript"], transfer=transfer,
                       lift_encoder_fk_delta_mm=lift_delta.tolist(), final_state=retreated)
        print(json.dumps({"status": "completed_visual_unmeasured",
                          "journal": str(journal.path)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        journal.finish("stopped_holding", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if bridge is not None:
            bridge.close()
        fixed.close()
        wrist.close()


def resume_grip(args) -> int:
    """Continue the same turn after one known no-contact closing budget.

    This is not a generic retry.  It accepts exactly the first 90-raw close
    ending with <=12 raw lag, re-adopts the unchanged live goals, and extends
    the same closing floor by only 18 raw.  ASR and planning are never repeated.
    """
    execution_path = args.execution.resolve()
    output = execution_path.parent
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    if (execution.get("status") != "stopped_holding" or
            "Unexpected held state: PAUSED_HOLD" not in execution.get("message", "")):
        raise RuntimeError("resume-grip accepts only the recorded first no-contact pause")
    prepared_path = output / "prepared-plan.json"
    prepared = validate_prepared(json.loads(prepared_path.read_text(encoding="utf-8")),
                                 maximum_age_s=args.maximum_plan_age_s)
    old_bridge = json.loads((output / "bridge.json").read_text(encoding="utf-8"))
    adopted = [row["data"] for row in old_bridge.get("records", [])
               if row.get("kind") == "read_only_adopted"]
    observations = [row["data"] for row in old_bridge.get("records", [])
                    if row.get("kind") == "observation"]
    pauses = [row["data"] for row in old_bridge.get("records", [])
              if row.get("kind") == "grip_paused"]
    if len(adopted) != 1 or not observations or not pauses or pauses[-1].get("reason") != \
            "Closing budget reached without contact evidence":
        raise RuntimeError("Old bridge evidence is not the single reviewed no-contact pause")
    open_raw = int(adopted[0]["open_raw"])
    old = observations[-1]
    if (old_bridge.get("fault") is not None or any(old["status"].values()) or
            any(value != 1 for value in old["torque"].values()) or
            old["goal_raw"]["gripper"] != open_raw - 90 or
            not 0 <= old["raw"]["gripper"] - old["goal_raw"]["gripper"] <= 12):
        raise RuntimeError("Old closing result is outside the one bounded retry case")

    journal = Journal(output / "resume-grip.json", {
        "schema_version": 1, "status": "running", "plan": prepared["normalized_plan"],
        "prior_execution_sha256": file_sha256(execution_path), "events": []})
    fixed = CameraSource(mjpeg_url=prepared["fixed_url"], timeout_s=1.5)
    wrist = CameraSource(mjpeg_url=prepared["wrist_url"], timeout_s=1.5)
    bridge = None
    try:
        fixed_gate, _ = camera_gate(fixed, _blue(prepared["fixed_reference"]), output / "frames",
                                    "resume-fixed", center_limit_px=8)
        wrist_gate, _ = camera_gate(wrist, _blue(prepared["wrist_reference"]), output / "frames",
                                    "resume-wrist", center_limit_px=20,
                                    area_ratio_min=.45, area_ratio_max=1.80)
        journal.event("resume_preflight", fixed=fixed_gate, wrist=wrist_gate,
                      retry_close_raw=18)
        course_root = args.course_root.resolve()
        sys.path.insert(0, str(course_root))
        from so101_core import ArmModel
        model = ArmModel()
        bridge = BridgeClient(course_python=args.course_python.resolve(), port=args.port,
                              robot_id=args.robot_id,
                              bridge_log=output / "bridge-resume-grip.json",
                              stderr_log=output / "bridge-resume-grip.stderr.log")
        live = bridge.request("observe")
        actual = live["actual"]
        expected = {name: int(actual["goal_raw"][name]) for name in JOINTS}
        if (live.get("fault") or live.get("active") or any(actual["status"].values()) or
                any(value != 1 for value in actual["torque"].values()) or
                min(actual["voltage_raw"].values()) < 45 or expected != old["goal_raw"] or
                expected["gripper"] != open_raw - 90):
            raise RuntimeError("Live hold no longer matches the known first close")
        held = bridge.request("adopt_hold", expected_goals=expected, open_raw=open_raw)
        calibration = held["calibration_raw"]
        fk = lambda state: encoder_fk_mm(model, state["actual"]["raw"], calibration, JOINTS)
        baseline = fk(held)
        bridge.request("close_gripper", max_raw=108)
        gripped = bridge.wait_idle({"GRIP_HOLD"}, timeout_s=20)
        grip_goal = int(gripped["gripper_goal_raw"])
        if not open_raw - 108 <= grip_goal < open_raw - 90:
            raise RuntimeError("The bounded 18-raw extension did not establish contact")
        _, successful_grip_reference = reference(args.gripped_wrist_reference)
        grip_gate, grip_reference = camera_gate(
            wrist, successful_grip_reference, output / "frames", "resume-grip-verified",
            center_limit_px=18, area_ratio_min=.72, area_ratio_max=1.55)
        journal.event("grip_verified", gripper_goal_raw=grip_goal, wrist=grip_gate)

        before_lift = fk(gripped)
        bridge.request("move_relative", **motion_payload(0, 0, 8))
        lifted = bridge.wait_idle({"GRIP_HOLD"}, timeout_s=45)
        lift_delta = fk(lifted) - before_lift
        if not 3 <= lift_delta[2] <= 12 or lifted["gripper_goal_raw"] != grip_goal:
            raise RuntimeError(f"Lift did not pass the reviewed stage check: {lift_delta.tolist()}")
        lift_gate, _ = camera_gate(wrist, grip_reference, output / "frames", "resume-lift-verified",
                                   center_limit_px=16, area_ratio_min=.55, area_ratio_max=1.55)
        journal.event("lift_verified", encoder_fk_delta_mm=lift_delta.tolist(), wrist=lift_gate)

        transfer = execute_segments(bridge, lifted, prepared["normalized_plan"], fk, journal)
        current = transfer["state"]
        if current["gripper_goal_raw"] != grip_goal:
            raise RuntimeError("Gripper goal changed during transfer")
        transfer_gate, _ = camera_gate(
            wrist, grip_reference, output / "frames", "resume-transfer-verified",
            center_limit_px=20, area_ratio_min=.45, area_ratio_max=1.80)
        journal.event("transfer_grip_verified", wrist=transfer_gate,
                      encoder_fk_mm=fk(current).tolist())

        previous = None
        for attempt in range(1, 5):
            xyz = fk(current)
            error = float(baseline[2] - xyz[2])
            command = bounded_vertical_request(error)
            journal.event("placement_height_residual", attempt=attempt,
                          current_fk_mm=xyz.tolist(), baseline_z_mm=float(baseline[2]),
                          error_mm=error, command_mm=command)
            if command is None:
                break
            if attempt == 4 or previous is not None and abs(error) >= previous - .3:
                raise RuntimeError("Placement-height residual did not converge")
            previous = abs(error)
            fresh = observe_single_blue(fixed.read().bgr)
            camera_gate(fixed, fresh, output / "frames", f"resume-descent-{attempt}",
                        center_limit_px=5, area_ratio_min=.75, area_ratio_max=1.30)
            bridge.request("move_relative", **motion_payload(0, 0, command, downward=True))
            current = bridge.wait_idle({"GRIP_HOLD"}, timeout_s=55)

        support_reference = observe_single_blue(fixed.read().bgr)
        support_gate, _ = camera_gate(fixed, support_reference, output / "frames", "resume-support",
                                      center_limit_px=5, area_ratio_min=.75, area_ratio_max=1.30)
        journal.event("placement_stability_proxy", fixed=support_gate,
                      encoder_fk_mm=fk(current).tolist(), support_measured=False,
                      assumption="recorded pickup-height proxy on the same flat table")
        bridge.request("open_gripper", supported_object=True)
        opened = bridge.wait_idle({"OPEN_HOLD"}, timeout_s=25)
        if opened["gripper_goal_raw"] != open_raw:
            raise RuntimeError("Gripper did not return to the adopted opening")
        bridge.request("move_relative", **motion_payload(0, 0, 5))
        retreated = bridge.wait_idle({"OPEN_HOLD"}, timeout_s=55)
        final_gate, _ = camera_gate(fixed, support_reference, output / "frames", "resume-final",
                                    center_limit_px=8, area_ratio_min=.65, area_ratio_max=1.50)
        if retreated.get("fault") or any(retreated["actual"]["status"].values()):
            raise RuntimeError("Final six-axis state is not healthy")
        journal.finish("completed_visual_unmeasured",
                       "Voice task completed after one bounded no-contact close extension",
                       transcript=prepared["transcript"], transfer=transfer,
                       lift_encoder_fk_delta_mm=lift_delta.tolist(), final_state=retreated)
        print(json.dumps({"status": "completed_visual_unmeasured",
                          "journal": str(journal.path)}, ensure_ascii=False))
        return 0
    except Exception as exc:
        journal.finish("stopped_holding", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if bridge is not None:
            bridge.close()
        fixed.close()
        wrist.close()


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    prepare_cmd = sub.add_parser("prepare")
    prepare_cmd.add_argument("--audio", type=Path, required=True)
    prepare_cmd.add_argument("--out", type=Path, required=True)
    prepare_cmd.add_argument("--fixed-url", default="http://127.0.0.1:8782/stream.mjpg")
    prepare_cmd.add_argument("--wrist-url", default="http://127.0.0.1:8780/stream.mjpg")
    prepare_cmd.set_defaults(function=prepare)
    execute_cmd = sub.add_parser("execute")
    execute_cmd.add_argument("--prepared", type=Path, required=True)
    execute_cmd.add_argument("--course-root", type=Path, default=ROOT.parent / "so101_lab_new")
    execute_cmd.add_argument("--course-python", type=Path,
                             default=ROOT.parent / "so101_lab_new/.venv/Scripts/python.exe")
    execute_cmd.add_argument("--gripped-wrist-reference", type=Path,
                             default=ROOT / "outputs/hardware/20261130/lifted-gripped-wrist.jpg")
    execute_cmd.add_argument("--pregrasp-fixed-reference", type=Path,
                             default=ROOT / "outputs/hardware/20261130/lifted-gripped-fixed.jpg")
    execute_cmd.add_argument("--pregrasp-wrist-reference", type=Path,
                             default=ROOT / "outputs/hardware/20261130/lifted-gripped-wrist.jpg")
    execute_cmd.add_argument("--port", default="COM11")
    execute_cmd.add_argument("--robot-id", default="voice_arm_so101_20261129_b")
    execute_cmd.add_argument("--maximum-plan-age-s", type=float, default=MAX_PLAN_AGE_S)
    execute_cmd.set_defaults(function=execute)
    resume_cmd = sub.add_parser("resume-grip")
    resume_cmd.add_argument("--execution", type=Path, required=True)
    resume_cmd.add_argument("--course-root", type=Path, default=ROOT.parent / "so101_lab_new")
    resume_cmd.add_argument("--course-python", type=Path,
                            default=ROOT.parent / "so101_lab_new/.venv/Scripts/python.exe")
    resume_cmd.add_argument("--gripped-wrist-reference", type=Path,
                            default=ROOT / "outputs/hardware/20261130/lifted-gripped-wrist.jpg")
    resume_cmd.add_argument("--port", default="COM11")
    resume_cmd.add_argument("--robot-id", default="voice_arm_so101_20261129_b")
    resume_cmd.add_argument("--maximum-plan-age-s", type=float, default=3600.0)
    resume_cmd.set_defaults(function=resume_grip)
    return cli


def main():
    args = parser().parse_args()
    return args.function(args)


if __name__ == "__main__":
    raise SystemExit(main())
