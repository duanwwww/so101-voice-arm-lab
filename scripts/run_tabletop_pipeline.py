"""Deterministic real-tabletop orchestration for the SO-101 course arm.

The command deliberately reuses ``real_task_bridge.py`` and the course
``ArmModel``.  It is an orchestrator, not another servo controller.  ``standby``
adopts the existing open six-axis hold, raises the empty gripper, and moves to a
repeatable high/retracted Cartesian station.  Later turn commands use the same
station so the operator can move the block between turn-based trials.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
from threading import Event, Lock
import time
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv

from arm_lab.real_vision import CameraSource
from arm_lab.real_transfer_once import encoder_fk_mm
from arm_lab.model_access import campus_api_key
from arm_lab.tabletop_mapping import TabletopMapper
from arm_lab.tabletop_turn_runtime import RuntimeHardware, TabletopTurnRuntime
from arm_lab.tabletop_turn_web import create_app as create_turn_app
from scripts.run_real_transfer_once import BridgeClient, Journal


ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT.parent / "so101_lab_new"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")
STANDBY_XYZ_MM = np.array([205.0, 0.0, 10.0])
GRID_CALIBRATION = ROOT / "outputs/hardware/20261129/grid-plane-01"
FIXED_CAMERA_URL = "http://127.0.0.1:8782/stream.mjpg"
# The blue block's robot-base position after the last independently verified
# successful transfer.  A fresh fixed-camera observation at this unchanged
# position supplies the missing translation for the local paper->base map.
KNOWN_BLOCK_ANCHOR_XY_MM = np.array([252.38811435080214, 10.792523943142955])
# Paper X is almost base X and paper Y is reflected into base Y.  This local
# similarity fit is intentionally conservative; wrist vision must still refine
# the coarse approach before contact.
BASE_FROM_PAPER = np.array([
    [0.99986981, 0.02089848],
    [0.02089848, -0.99986981],
])


def _healthy_open_observation(state: dict[str, Any]) -> tuple[dict[str, int], int]:
    actual = state.get("actual", {})
    if (state.get("fault") or state.get("active") or
            set(actual.get("status", {})) != set(JOINTS) or
            any(actual["status"].values()) or
            set(actual.get("torque", {})) != set(JOINTS) or
            any(value != 1 for value in actual["torque"].values()) or
            min(actual.get("voltage_raw", {}).values(), default=0) < 45):
        raise RuntimeError("Standby requires a healthy existing six-axis hold")
    goals = {name: int(actual["goal_raw"][name]) for name in JOINTS}
    open_raw = goals["gripper"]
    if not 2300 <= open_raw <= 2360:
        raise RuntimeError(f"Standby requires an empty open gripper; goal={open_raw}")
    return goals, open_raw


class StandbyMover:
    """Absolute FK targeting through bounded relative bridge requests."""

    def __init__(self, bridge: BridgeClient, model: Any, calibration: dict[str, Any],
                 journal: Journal):
        self.bridge, self.model, self.calibration, self.journal = (
            bridge, model, calibration, journal)
        self.command = 0

    def fk(self, state: dict[str, Any]) -> np.ndarray:
        return encoder_fk_mm(self.model, state["actual"]["raw"],
                             self.calibration, JOINTS)

    def move(self, state: dict[str, Any], delta: np.ndarray, label: str) -> dict[str, Any]:
        delta = np.asarray(delta, dtype=float)
        if delta.shape != (3,) or not np.isfinite(delta).all() or np.linalg.norm(delta) > 50.001:
            raise RuntimeError(f"Invalid bounded standby step: {delta.tolist()}")
        self.command += 1
        before = self.fk(state)
        request_id = f"tabletop-standby:{self.command:03d}:{label}"
        self.journal.event("motion_request", request_id=request_id, label=label,
                           requested_delta_mm=delta.tolist(), before_fk_mm=before.tolist())
        self.bridge.request("move_relative", request_id=request_id,
                            dx_mm=float(delta[0]), dy_mm=float(delta[1]), dz_mm=float(delta[2]),
                            path_reviewed=True, visual_clearance_verified=bool(delta[2] < 0),
                            compensate_static_error=True)
        # An adopted empty hold is named ENGAGED_HOLD until the gripper has
        # explicitly completed an open operation.  Both states mean the same
        # open target is retained; neither authorizes a close.
        result = self.bridge.wait_idle({"ENGAGED_HOLD", "OPEN_HOLD"}, timeout_s=90)
        after = self.fk(result)
        self.journal.event("motion_receipt", request_id=request_id, label=label,
                           after_fk_mm=after.tolist(), actual_delta_mm=(after-before).tolist(),
                           state=result["state"])
        return result

    def reach_z(self, state: dict[str, Any], target_z: float, label: str) -> dict[str, Any]:
        previous = None
        attempt = 0
        while True:
            attempt += 1
            current = self.fk(state)
            error = float(target_z-current[2])
            # The standby Z is a minimum clearance, not a contact height.  An
            # already-higher arm must stay high instead of being driven back
            # toward the table merely to match an arbitrary nominal number.
            if error <= 3.0:
                return state
            if previous is not None and error >= previous-.3:
                raise RuntimeError("Standby vertical residual did not improve")
            previous = error
            step = min(50.0, max(3.0, error))
            state = self.move(state, np.array([0.0, 0.0, step]),
                              f"{label}-{attempt}")

    def reach_xy(self, state: dict[str, Any], target_xy: np.ndarray,
                 target_z: float) -> dict[str, Any]:
        previous = None
        for attempt in range(8):
            state = self.reach_z(state, target_z, f"restore-height-{attempt+1}")
            current = self.fk(state)
            residual = np.asarray(target_xy, dtype=float)-current[:2]
            error = float(np.linalg.norm(residual))
            if error <= 4.0:
                return state
            if previous is not None and error >= previous-.5:
                raise RuntimeError("Standby horizontal residual did not improve")
            previous = error
            # Keep one session's wrist-orientation drift below the course
            # bridge budget.  A later full turn may re-adopt between semantic
            # stages, but standby should normally finish in these 20 mm chunks.
            step = residual*min(1.0, 20.0/error)
            state = self.move(state, np.array([step[0], step[1], 0.0]),
                              f"retract-{attempt+1}")
        raise RuntimeError("Standby horizontal correction budget exhausted")


def _save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _capture_fixed_frames(output: Path, label: str, count: int = 3) -> list[np.ndarray]:
    """Capture fresh fixed-camera evidence without touching the robot bus."""
    source = CameraSource(mjpeg_url=FIXED_CAMERA_URL, timeout_s=2.0)
    frames: list[np.ndarray] = []
    try:
        for index in range(count):
            frame = source.read().bgr
            path = output / f"{label}-fixed-{index + 1}.jpg"
            if not cv2.imwrite(str(path), frame):
                raise OSError(f"Could not save fixed-camera frame: {path}")
            frames.append(frame)
            time.sleep(.12)
    finally:
        source.close()
    return frames


def _mapping_document(args: argparse.Namespace, *, paper_anchor=None) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "reference_image": str((args.calibration_root / "fixed-00.jpg").resolve()),
        "plane_result": str((args.calibration_root / "paper-result.json").resolve()),
        "block_result": str((args.calibration_root / "block-result.json").resolve()),
        "base_from_paper": BASE_FROM_PAPER.tolist(),
        "paper_anchor_mm": None if paper_anchor is None else list(map(float, paper_anchor)),
        "base_anchor_mm": (None if paper_anchor is None else
                           [float(args.anchor_x_mm), float(args.anchor_y_mm)]),
        "uncertainty_mm": float(args.uncertainty_mm),
        "object_height_mm": 25.0,
        "minimum_hull_margin_mm": -5.0,
        "maximum_registered_spread_px": 3.0,
        "fixed_layout_id": "grid-paper-fixed-camera-20261129",
    }


def anchor_mapping(args: argparse.Namespace) -> int:
    """Anchor the image map from two independent, motion-free camera bursts."""
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    unanchored_path = output / "tabletop-map-unanchored.json"
    _save_json(unanchored_path, _mapping_document(args))
    first_frames = _capture_fixed_frames(output, "anchor", 3)
    first = TabletopMapper.from_json(unanchored_path).locate_paper_frames(first_frames)

    anchored_path = output / "tabletop-map.json"
    _save_json(anchored_path, _mapping_document(args, paper_anchor=first["paper_xy_mm"]))
    second_frames = _capture_fixed_frames(output, "verify", 3)
    second = TabletopMapper.from_json(anchored_path).locate_frames(second_frames)
    expected = np.array([args.anchor_x_mm, args.anchor_y_mm], dtype=float)
    cross_burst_error = float(np.linalg.norm(np.asarray(second["object_xy_mm"])-expected))
    if cross_burst_error > 4.0:
        raise RuntimeError(
            f"Fresh mapping verification disagreed by {cross_burst_error:.2f} mm")
    result = {
        "schema_version": 1,
        "status": "mapping_ready",
        "mapping_config": str(anchored_path),
        "known_base_anchor_xy_mm": expected.tolist(),
        "anchor_paper_xy_mm": first["paper_xy_mm"],
        "verified_object_xy_mm": second["object_xy_mm"],
        "cross_burst_error_mm": cross_burst_error,
        "reported_uncertainty_mm": second["uncertainty_mm"],
        "first_burst": first,
        "verification_burst": second,
    }
    _save_json(output / "anchor-result.json", result)
    print(json.dumps({key: result[key] for key in (
        "status", "mapping_config", "known_base_anchor_xy_mm",
        "verified_object_xy_mm", "cross_burst_error_mm", "reported_uncertainty_mm")},
        ensure_ascii=False))
    return 0


def locate_block(args: argparse.Namespace) -> int:
    """Run one fresh, read-only block localization through the saved map."""
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    frames = _capture_fixed_frames(output, "locate", 3)
    result = TabletopMapper.from_json(args.mapping).locate_frames(frames)
    _save_json(output / "localization.json", result)
    print(json.dumps({
        "status": "localized",
        "object_xy_mm": result["object_xy_mm"],
        "uncertainty_mm": result["uncertainty_mm"],
        "paper_xy_mm": result["paper_xy_mm"],
        "calibration_hull_margin_mm": result["calibration_hull_margin_mm"],
        "output": str(output / "localization.json"),
    }, ensure_ascii=False))
    return 0


class PipelineTurnExecutor:
    """Bind the microphone UI to one deterministic hardware runtime per turn."""

    def __init__(self, mapping: Path, hardware: RuntimeHardware):
        self.mapping = mapping.resolve()
        self.hardware = hardware
        self.lock = Lock()
        self.cancel_event = Event()
        self.pending: dict[str, str] | None = None
        self.pending_case: str | None = None

    @staticmethod
    def _message(event: dict[str, Any]) -> str:
        kind = event.get("kind")
        if kind == "fixed_localization":
            xy = event.get("object_xy_mm", [0, 0])
            return f"固定相机已锁定蓝块：X={xy[0]:.1f}，Y={xy[1]:.1f} mm。"
        if kind == "asr_transcript":
            return f"SenseVoice 转写：{event.get('transcript', '')}"
        if kind == "voice_plan":
            return f"转写与 Reasoner 规划完成：{event.get('transcript', '')}"
        if kind == "motion_request":
            return f"正在执行 {event.get('label', '运动阶段')}。"
        if kind == "motion_stopped_holding":
            return str(event.get("reason", "运动未通过验证，已停止后续动作。"))
        if kind == "wrist_y_correction":
            return "腕部画面正在进行有界 Y 向精调。"
        if kind == "grip_and_lift_observed":
            return "夹持参考图与编码器试抬已通过；最终结果仍需独立验收。"
        if kind == "object_released":
            return "已在桌面高度释放，正在退离并归位。"
        if kind == "standby_verified":
            return "机械臂已回到高位待机。"
        return str(kind or "processing")

    def __call__(self, audio: Path, turn_directory: Path, case_id: str,
                 publish) -> dict[str, Any]:
        self.cancel_event.clear()
        with self.lock:
            dialogue = (dict(self.pending) if self.pending_case == case_id and
                        self.pending is not None else None)
            if self.pending_case != case_id:
                self.pending = None
                self.pending_case = None

        def progress(event: dict[str, Any]) -> None:
            publish(str(event.get("kind", "processing")), self._message(event))

        runtime = TabletopTurnRuntime(
            self.mapping, turn_directory / "pipeline", hardware=self.hardware,
            progress=progress, cancelled=self.cancel_event.is_set)
        receipt = runtime.run_audio(audio.read_bytes(), dialogue=dialogue)
        receipt["case_id"] = case_id
        with self.lock:
            if receipt.get("status") == "clarify":
                self.pending_case = case_id
                self.pending = {
                    "command": str(receipt.get("transcript", "")),
                    "question": str(receipt.get("message", "")),
                }
            else:
                self.pending = None
                self.pending_case = None
        return receipt

    def cancel(self) -> None:
        self.cancel_event.set()


def serve_turns(args: argparse.Namespace) -> int:
    load_dotenv(ROOT / ".env", override=False)
    if not campus_api_key():
        raise RuntimeError(
            "未找到上海交大 DeepSeek 凭据；请在项目 .env 中配置 SJTU_DEEPSEEK_API_KEY")
    hardware = RuntimeHardware(
        port=args.port, robot_id=args.robot_id,
        course_root=args.course_root.resolve(),
        course_python=args.course_python.resolve(),
        fixed_url=args.fixed_url, wrist_url=args.wrist_url)
    executor = PipelineTurnExecutor(args.mapping, hardware)
    app = create_turn_app(
        executor=executor, output_root=args.out,
        fixed_camera_url=args.fixed_url, wrist_camera_url=args.wrist_url)
    import uvicorn
    uvicorn.run(app, host=args.host, port=args.web_port, access_log=False)
    return 0


def standby(args: argparse.Namespace) -> int:
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    journal = Journal(output/"standby.json", {
        "schema_version": 1, "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "target_xyz_mm": STANDBY_XYZ_MM.tolist(), "events": []})
    bridge = None
    try:
        sys.path.insert(0, str(args.course_root.resolve()))
        from so101_core import ArmModel
        model = ArmModel()
        bridge = BridgeClient(course_python=args.course_python.resolve(), port=args.port,
                              robot_id=args.robot_id,
                              bridge_log=output/"bridge.json",
                              stderr_log=output/"bridge.stderr.log")
        observed = bridge.request("observe")
        goals, open_raw = _healthy_open_observation(observed)
        held = bridge.request("adopt_hold", expected_goals=goals, open_raw=open_raw)
        mover = StandbyMover(bridge, model, held["calibration_raw"], journal)
        start = mover.fk(held)
        journal.event("hold_adopted", start_fk_mm=start.tolist(), open_raw=open_raw)
        state = mover.reach_z(held, float(STANDBY_XYZ_MM[2]), "initial-clearance")
        state = mover.reach_xy(state, STANDBY_XYZ_MM[:2], float(STANDBY_XYZ_MM[2]))
        state = mover.reach_z(state, float(STANDBY_XYZ_MM[2]), "final-height")
        final = mover.fk(state)
        xy_error = float(np.linalg.norm(final[:2]-STANDBY_XYZ_MM[:2]))
        if (xy_error > 6.0 or final[2] < STANDBY_XYZ_MM[2]-3.0 or
                state.get("fault") or any(state["actual"]["status"].values())):
            raise RuntimeError(
                f"Standby endpoint did not verify: xy_error={xy_error:.2f} mm, z={final[2]:.2f} mm")
        journal.finish("standby_open_hold", "Empty arm moved to the repeatable tabletop standby",
                       final_fk_mm=final.tolist(), endpoint_xy_error_mm=xy_error,
                       final_state=state["state"])
        print(json.dumps({"status": "standby_open_hold", "final_fk_mm": final.tolist(),
                          "endpoint_xy_error_mm": xy_error, "journal": str(journal.path)},
                         ensure_ascii=False))
        return 0
    except Exception as exc:
        journal.finish("stopped_holding", f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if bridge is not None:
            bridge.close()


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="command", required=True)
    home = sub.add_parser("standby", help="raise and retract an existing empty open hold")
    home.add_argument("--out", type=Path, required=True)
    home.add_argument("--port", default="COM11")
    home.add_argument("--robot-id", default="voice_arm_so101_20261129_b")
    home.add_argument("--course-root", type=Path, default=COURSE)
    home.add_argument("--course-python", type=Path,
                      default=COURSE/".venv/Scripts/python.exe")
    home.set_defaults(function=standby)
    anchor = sub.add_parser(
        "anchor-map", help="anchor and verify the fixed-camera paper-to-base mapping")
    anchor.add_argument("--out", type=Path, required=True)
    anchor.add_argument("--calibration-root", type=Path, default=GRID_CALIBRATION)
    anchor.add_argument("--anchor-x-mm", type=float,
                        default=float(KNOWN_BLOCK_ANCHOR_XY_MM[0]))
    anchor.add_argument("--anchor-y-mm", type=float,
                        default=float(KNOWN_BLOCK_ANCHOR_XY_MM[1]))
    anchor.add_argument("--uncertainty-mm", type=float, default=6.0)
    anchor.set_defaults(function=anchor_mapping)
    locate = sub.add_parser("locate", help="locate the blue block without moving the arm")
    locate.add_argument("--out", type=Path, required=True)
    locate.add_argument("--mapping", type=Path, required=True)
    locate.set_defaults(function=locate_block)
    serve = sub.add_parser("serve", help="serve the complete turn-based real pipeline UI")
    serve.add_argument("--mapping", type=Path,
                       default=ROOT / "outputs/hardware/20261130/tabletop-map-anchor-02/tabletop-map.json")
    serve.add_argument("--out", type=Path,
                       default=ROOT / "outputs/hardware/20261130/tabletop-turn-ui")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--web-port", type=int, default=8783)
    serve.add_argument("--port", default="COM11")
    serve.add_argument("--robot-id", default="voice_arm_so101_20261129_b")
    serve.add_argument("--course-root", type=Path, default=COURSE)
    serve.add_argument("--course-python", type=Path,
                       default=COURSE / ".venv/Scripts/python.exe")
    serve.add_argument("--fixed-url", default=FIXED_CAMERA_URL)
    serve.add_argument("--wrist-url", default="http://127.0.0.1:8780/stream.mjpg")
    serve.set_defaults(function=serve_turns)
    return cli


def main() -> int:
    args = parser().parse_args()
    return args.function(args)


if __name__ == "__main__":
    raise SystemExit(main())
