"""One unattended, turn-based blue-block transfer on the current SO-101 layout.

The language model selects only ordered base-frame displacements.  All camera
sampling, target locking, Cartesian motion, grasping, bounded recovery, release,
measurement and return-to-standby behavior is deterministic code built on the
course bridge.  The module never enables or releases torque; it adopts the
existing six-axis hold and leaves it enabled.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Callable

import cv2
import numpy as np

from arm_lab.model_access import ModelAccess, campus_api_key
from arm_lab.real_transfer_once import (BlueObservation, encoder_fk_mm,
                                        observe_blue_square_orientation,
                                        observe_table_grid_roll,
                                        observe_single_blue,
                                        square_angle_delta_deg,
                                        stable_reference_gate)
from arm_lab.real_vision import CameraSource
from arm_lab.tabletop_mapping import TabletopMapper, TabletopMappingError
from arm_lab.tabletop_evidence import assess_wrist_evidence
from arm_lab.tabletop_outcome import (evaluate_tabletop_outcome,
                                     tool_targets_from_locked_objects)
from arm_lab.turn_task import (TURN_TASK_PROMPT, normalize_plan,
                               normalized_waypoints, planning_payload)
from scripts.run_real_transfer_once import BridgeClient, Journal


ROOT = Path(__file__).resolve().parents[1]
COURSE = ROOT.parent / "so101_lab_new"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex",
          "wrist_flex", "wrist_roll", "gripper")
OPEN_RAW = 2328
# Keep the empty gripper above the fixed camera's block top-face view.  The old
# 10 mm standby repeatedly overlapped a block near x=196 mm and made the next
# turn's otherwise valid localization fail before any motion.
STANDBY_XYZ_MM = np.array([205.0, 0.0, 35.0])
# The first autonomous V02 close stopped at FK Z=-14.37 mm because the old
# -16 mm target allowed a 2 mm residual.  Its wrist frame showed the block
# still ahead of the fingertip pockets and an empty 108-raw close followed.
# Two independently successful grasps reached about -15.8 and -17.6 mm, so
# request -17.5 mm; the existing 2 mm endpoint tolerance keeps this inside the
# observed successful band without adding blind contact descent.
GRASP_Z_MM = -17.5
PREGRASP_Z_MM = -9.0
EXTRA_TRANSPORT_LIFT_MM = 5.0
SINGLE_LIFT_MM = 20.0
MAX_CARTESIAN_REQUEST_MM = 50.0
FAST_BODY_SPEED_SCALE = 2.0
# Cartesian moves need an encoder-FK endpoint check, with an additional Z-drift
# check for horizontal moves.  Without these the bridge
# used to declare success when the command ramp finished even while the real
# joints were still several degrees behind, which converted a 4 mm XY refine
# into an 11 mm Z drop on the real arm.  These are tracking tolerances, not new
# workspace or joint limits; the outer visual/FK loop still corrects XY.
MOTION_ENDPOINT_TOLERANCE_MM = 5.0
HORIZONTAL_Z_DRIFT_TOLERANCE_MM = 3.0
# A 90-raw empty close was previously treated as the whole grasp attempt.
# On the 25 mm course block it can stop just short of contact (the measured
# result was goal 2238 / actual 2241).  The already reviewed successful
# recovery extended that same close by 18 raw, so make 108 raw the ordinary
# contact-search budget.  The bridge still advances in adaptive <=16-raw
# writes and stops as soon as sustained encoder contact is observed.
GRIP_CLOSE_BUDGET_RAW = 108
TICKS_PER_DEG = 4095 / 360
WRIST_ROLL_TARGET_IMAGE_DEG = 0.0
WRIST_ROLL_TOLERANCE_DEG = 5.0
WRIST_ROLL_PROBE_DEG = 5.0
WRIST_ROLL_MAX_STEP_DEG = 8.0
# This is the roll goal from the operator-confirmed successful pick/place on
# this calibrated arm.  The wrist image from that grasp has an almost level
# tabletop grid.  It is an independent sanity anchor for the visual estimate,
# not a replacement for the live camera check.
WRIST_ROLL_HORIZONTAL_RAW = 2155
WRIST_GRASP_TARGET_PX = np.array([285.0, 250.0])
WRIST_XY_PROBE_MM = 5.0
WRIST_XY_TOLERANCE_PX = 18.0
# Tool-center offset measured in the same unchanged base/camera layout during
# the operator-confirmed successful grasp.  It is stronger evidence than
# treating the block centroid itself as the gripper center: the wrist camera
# and finger pockets are physically offset from the FK tool point.
SUCCESS_TOOL_FROM_BLOCK_XY_MM = np.array([
    -1.75605182649018,
    3.912229089002485,
])
# A small elbow reserve is sufficient to leave the near-limit IK branch.  Do
# not force the whole arm to calibration middle under load.
ELBOW_READY_RAW = 2900
FIXED_URL = "http://127.0.0.1:8782/stream.mjpg"
WRIST_URL = "http://127.0.0.1:8780/stream.mjpg"
# Only inspect the gripper workspace.  This excludes the blue room divider at
# the right while retaining every block position observed in successful runs.
WRIST_BLUE_ROI = (100, 40, 520, 479)
PRECLOSE_WRIST = (ROOT / "results/offline_tabletop_repair_20261130/fixtures/"
                  "pre-close-wrist.jpg")
GRIPPED_WRIST = (ROOT / "results/real_voice_e2e_20261130/left10-run-02/frames/"
                 "grip-verified-2.jpg")


class TurnStopped(RuntimeError):
    """A known state cannot complete the requested autonomous turn."""


@dataclass(frozen=True)
class RuntimeHardware:
    port: str = "COM11"
    robot_id: str = "voice_arm_so101_20261129_b"
    course_root: Path = COURSE
    course_python: Path = COURSE / ".venv/Scripts/python.exe"
    fixed_url: str = FIXED_URL
    wrist_url: str = WRIST_URL


def _json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def _blue_reference(path: Path) -> BlueObservation:
    image = cv2.imread(str(path))
    if image is None:
        raise TurnStopped(f"无法读取腕部参考画面：{path}")
    return observe_single_blue(image)


def _health(state: dict[str, Any], *, require_open: bool) -> None:
    actual = state.get("actual", {})
    if (state.get("fault") or state.get("active") or
            set(actual.get("status", {})) != set(JOINTS) or
            any(actual["status"].values()) or
            set(actual.get("torque", {})) != set(JOINTS) or
            any(value != 1 for value in actual["torque"].values()) or
            min(actual.get("voltage_raw", {}).values(), default=0) < 45):
        raise TurnStopped("当前不是健康、静止的六轴保持状态")
    goal = int(actual.get("goal_raw", {}).get("gripper", -1))
    if require_open and not 2300 <= goal <= 2360:
        raise TurnStopped(f"新回合要求空爪张开，当前夹爪目标为 {goal}")
    if not 2187 <= goal <= 2360:
        raise TurnStopped(f"夹爪目标超出本流水线已验证范围：{goal}")


def _is_transient_voltage_only(state: dict[str, Any]) -> bool:
    """Return whether only a low voltage sample prevents a healthy hold."""
    actual = state.get("actual", {})
    voltage = actual.get("voltage_raw", {})
    return bool(
        not state.get("fault") and state.get("active") is None and
        set(actual.get("status", {})) == set(JOINTS) and
        not any(actual["status"].values()) and
        set(actual.get("torque", {})) == set(JOINTS) and
        all(value == 1 for value in actual["torque"].values()) and
        set(voltage) == set(JOINTS) and min(voltage.values()) < 45)


class TabletopTurnRuntime:
    """Stateful runner used by the local UI, one invocation per submitted turn."""

    def __init__(self, mapping: str | Path, output: str | Path, *,
                 hardware: RuntimeHardware | None = None,
                 progress: Callable[[dict[str, Any]], None] | None = None,
                 cancelled: Callable[[], bool] | None = None):
        self.mapping_path = Path(mapping).resolve()
        self.mapper = TabletopMapper.from_json(self.mapping_path)
        self.output = Path(output).resolve()
        self.output.mkdir(parents=True, exist_ok=False)
        self.hardware = hardware or RuntimeHardware()
        self.progress = progress or (lambda event: None)
        self.cancelled = cancelled or (lambda: False)
        self.journal = Journal(self.output / "turn.json", {
            "schema_version": 1, "status": "running",
            "created_utc": datetime.now(timezone.utc).isoformat(), "events": []})
        self.motion_index = 0
        self.capture_index = 0
        self.motion_unknown = False
        self.motion_hold_reason: str | None = None
        self.hold_adopted = False
        self.cancel_requested = False
        self.last_transcript = ""
        self.holding_object = False
        self.grip_visual_confirmed = False
        # FK rise and a wrist reference match are not independent lift metrology.
        # Remains false until a calibrated external height observation exists.
        self.independent_lift_verified = False
        self.initial_object_xy: np.ndarray | None = None
        self.grasp_target_xy: np.ndarray | None = None
        self.locked_waypoints: list[list[float]] = []
        self.tool_waypoints: list[list[float]] = []
        sys.path.insert(0, str(self.hardware.course_root.resolve()))
        from so101_core import ArmModel
        self.model = ArmModel()

    def event(self, kind: str, **data: Any) -> None:
        self.journal.event(kind, **data)
        self.progress({"kind": kind, **data})

    def _capture(self, url: str, label: str, count: int = 3) -> list[np.ndarray]:
        self.capture_index += 1
        source = CameraSource(mjpeg_url=url, timeout_s=2.0)
        frames: list[np.ndarray] = []
        try:
            for index in range(count):
                frame = source.read().bgr
                path = self.output / f"{self.capture_index:03d}-{label}-{index + 1}.png"
                if not cv2.imwrite(str(path), frame):
                    raise OSError(f"无法保存相机证据：{path}")
                frames.append(frame)
                time.sleep(.12)
        finally:
            source.close()
        return frames

    def locate(self, label: str) -> dict[str, Any]:
        result = self.mapper.locate_frames(self._capture(
            self.hardware.fixed_url, label, 5))
        self.event("fixed_localization", label=label,
                   object_xy_mm=result["object_xy_mm"],
                   uncertainty_mm=result["uncertainty_mm"],
                   paper_xy_mm=result["paper_xy_mm"],
                   frame_spread_mm=result["base_spread_mm"])
        return result

    def wrist_observe(self, label: str, *, reference: Path | None = None,
                      center_limit_px: float = 22.0,
                      area_ratio_min: float = .60,
                      area_ratio_max: float = 1.55) -> dict[str, Any]:
        frames = self._capture(self.hardware.wrist_url, label, 3)
        candidates = [observe_single_blue(
            frame,
            workspace_roi=WRIST_BLUE_ROI,
            select_largest=True,
            allow_missing=True,
        ) for frame in frames]
        orientation_candidates = [observe_blue_square_orientation(
            frame, workspace_roi=WRIST_BLUE_ROI) for frame in frames]
        grid_roll_candidates = [observe_table_grid_roll(frame) for frame in frames]
        observations = [row for row in candidates if row is not None]
        if not observations:
            result: dict[str, Any] = {
                "visible": False,
                "observed_frames": 0,
                "total_frames": len(frames),
                "status": "occluded_or_not_detected",
            }
        else:
            center = np.median(np.asarray([row.center_px for row in observations]), axis=0)
            spread = float(max(np.linalg.norm(np.asarray(row.center_px) - center)
                               for row in observations))
            result = {
                "visible": True,
                "observed_frames": len(observations),
                "total_frames": len(frames),
                "median_center_px": center.tolist(), "maximum_spread_px": spread,
                "median_box_area_px": float(np.median([row.box_area_px for row in observations])),
                "stable": spread <= 4.0 and not any(row.truncated for row in observations),
            }
        # Paper-grid rotation is a separate feature. It remains measurable
        # when the cube is outside the wrist view during high-hover alignment.
        orientations = [value for value in orientation_candidates
                        if value is not None]
        if orientations:
            anchor = float(orientations[0])
            unwrapped = np.asarray([
                anchor + square_angle_delta_deg(value, anchor)
                for value in orientations
            ], dtype=float)
            orientation = square_angle_delta_deg(float(np.median(unwrapped)))
            orientation_spread = max(
                abs(square_angle_delta_deg(value, orientation))
                for value in orientations)
            result.update(
                block_orientation_deg=orientation,
                orientation_spread_deg=float(orientation_spread),
                orientation_frames=len(orientations),
            )
        grid_rolls = [value for value in grid_roll_candidates
                      if value is not None]
        if grid_rolls:
            anchor = float(grid_rolls[0])
            unwrapped = np.asarray([
                anchor + square_angle_delta_deg(value, anchor)
                for value in grid_rolls
            ], dtype=float)
            grid_roll = square_angle_delta_deg(float(np.median(unwrapped)))
            grid_spread = max(
                abs(square_angle_delta_deg(value, grid_roll))
                for value in grid_rolls)
            result.update(
                table_grid_roll_deg=grid_roll,
                grid_roll_spread_deg=float(grid_spread),
                grid_roll_frames=len(grid_rolls),
            )
        if reference is not None:
            try:
                result.update(stable_reference_gate(
                    observations, _blue_reference(reference),
                    center_limit_px=center_limit_px,
                    area_ratio_min=area_ratio_min, area_ratio_max=area_ratio_max))
                result["reference_gate_passed"] = True
            except ValueError as exc:
                # Wrist vision is an auxiliary observation.  Occlusion,
                # partial visibility, or an unstable component is recorded,
                # never promoted to a turn-stopping recognition exception.
                result["reference_gate_passed"] = False
                result["reference_gate_note"] = str(exc)
        self.event("wrist_observation", label=label, result=result)
        return result

    def fixed_presence(self, label: str) -> dict[str, Any]:
        frames = self._capture(self.hardware.fixed_url, label, 3)
        observations = [observe_single_blue(frame) for frame in frames]
        center = np.median(np.asarray([row.center_px for row in observations]), axis=0)
        spread = float(max(np.linalg.norm(np.asarray(row.center_px)-center)
                           for row in observations))
        if spread > 4.0 or any(row.truncated for row in observations):
            raise TurnStopped(f"固定相机中的蓝块不稳定或被截断：{spread:.2f}px")
        result = {"median_center_px": center.tolist(),
                  "maximum_spread_px": spread,
                  "median_box_area_px": float(np.median(
                      [row.box_area_px for row in observations]))}
        self.event("fixed_presence", label=label, result=result)
        return result

    def _new_bridge(self, label: str) -> BridgeClient:
        self.motion_index += 1
        prefix = self.output / f"bridge-{self.motion_index:03d}-{label}"
        return BridgeClient(
            course_python=self.hardware.course_python.resolve(),
            port=self.hardware.port, robot_id=self.hardware.robot_id,
            bridge_log=prefix.with_suffix(".json"),
            stderr_log=prefix.with_suffix(".stderr.log"))

    def _request(self, bridge: BridgeClient, op: str, **payload: Any) -> dict[str, Any]:
        try:
            result = bridge.request(op, **payload)
            if result.get("fault"):
                self._stop_motion_holding(
                    f"{op} 硬件故障：{result['fault']}", operation=op, state=result)
            return result
        except Exception:
            if bridge.response_unknown:
                self.motion_unknown = True
            raise

    def _check_cancel(self, bridge: BridgeClient | None = None) -> None:
        if self.motion_hold_reason:
            raise TurnStopped(self.motion_hold_reason)
        if not self.cancelled():
            return
        self.cancel_requested = True
        if bridge is not None and not bridge.response_unknown:
            self._request(bridge, "pause", request_id="tabletop:user-stop")
        raise TurnStopped("用户请求停止；已取消后续阶段并保持当前位置")

    def _fk(self, state: dict[str, Any]) -> np.ndarray:
        return encoder_fk_mm(self.model, state["actual"]["raw"],
                             state["calibration_raw"], JOINTS)

    def _adopt(self, bridge: BridgeClient, *, require_open: bool) -> dict[str, Any]:
        self._check_cancel()
        observed = self._observe_healthy(
            bridge, require_open=require_open, sample_label="adopt")
        goals = {name: int(observed["actual"]["goal_raw"][name]) for name in JOINTS}
        held = self._request(bridge, "adopt_hold", expected_goals=goals,
                             open_raw=OPEN_RAW)
        self.hold_adopted = True
        self.event("hold_adopted", require_open=require_open,
                   gripper_goal_raw=goals["gripper"], fk_mm=self._fk(held).tolist())
        return held

    def _observe_healthy(self, bridge: BridgeClient, *, require_open: bool,
                         sample_label: str) -> dict[str, Any]:
        """Read a healthy hold, rejecting persistent rather than one-shot dips."""
        for attempt in range(1, 4):
            self._check_cancel()
            observed = self._request(bridge, "observe")
            if _is_transient_voltage_only(observed) and attempt < 3:
                self.event(
                    "transient_low_voltage_resample", attempt=attempt,
                    sample_label=sample_label,
                    voltage_raw=dict(observed["actual"]["voltage_raw"]),
                    evidence="status bits are zero and torque remains enabled")
                time.sleep(.15)
                continue
            _health(observed, require_open=require_open)
            return observed
        raise AssertionError("unreachable voltage resample loop")

    def _wait_body(self, bridge: BridgeClient, expected: set[str], label: str,
                   timeout_s: float = 100.0, *,
                   resume_body: bool = True) -> dict[str, Any]:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self._check_cancel(bridge)
            state = self._request(bridge, "observe")
            if state.get("fault"):
                self._stop_motion_holding(
                    f"{label} 硬件故障：{state['fault']}", label=label, state=state)
            if state.get("active") is not None:
                time.sleep(.25)
                continue
            if state.get("state") in expected:
                return state
            if state.get("state") == "PAUSED_HOLD":
                endpoint = state.get("last_endpoint_evidence")
                if (state.get("static_compensation_blocked") or
                        (endpoint is not None and
                         endpoint.get("encoder_endpoint_reached") is not True)):
                    # Restoring a hold state does not complete the cancelled
                    # path. Do not discard its failed measurement by resuming
                    # or by opening a fresh bridge for cleanup/correction.
                    self._stop_motion_holding(
                        f"{label} 编码器未到位，保留已有保持目标："
                        f"{state.get('pause_reason')}", label=label, state=state)
                if not resume_body:
                    raise TurnStopped(f"{label} 暂停，不能自动恢复该夹爪动作")
                # Only a cancelled body path is resumable.  The bridge rejects
                # gripper/unknown pauses, so this cannot silently repeat a close.
                resumed = self._request(bridge, "resume_known_hold")
                self.event("known_body_pause_recovered", label=label,
                           pause_reason=state.get("pause_reason"),
                           pause_strategy=state.get("pause_strategy"),
                           fk_mm=self._fk(resumed).tolist())
                return resumed
            raise TurnStopped(f"{label} 结束于未预期保持状态：{state.get('state')}")
        # Reaching the local deadline after receiving fresh state replies is a
        # known in-progress hold, not an unknown serial outcome.  The caller
        # may safely re-observe and perform bounded cleanup.  _request() alone
        # marks motion_unknown when BridgeClient actually loses a response.
        self.event("known_motion_timeout", label=label, expected=sorted(expected))
        raise TurnStopped(f"{label} 回执超时；不重发同一运动")

    def _stop_motion_holding(self, reason: str, **evidence: Any) -> None:
        if self.motion_hold_reason is None:
            self.motion_hold_reason = reason
            self.event("motion_stopped_holding", reason=reason, **evidence)
        raise TurnStopped(self.motion_hold_reason)

    def _verify_cartesian_endpoint(self, before: np.ndarray, after: np.ndarray,
                                   delta: np.ndarray, label: str) -> None:
        """Verify the entire request, not just the last bridge waypoint."""
        error = after - (before + delta)
        error_mm = float(np.linalg.norm(error))
        horizontal = abs(float(delta[2])) <= 1e-9 and np.linalg.norm(delta[:2]) > 0
        z_drift_mm = float(abs(after[2] - before[2]))
        if (not np.isfinite(error).all() or error_mm > MOTION_ENDPOINT_TOLERANCE_MM or
                (horizontal and z_drift_mm > HORIZONTAL_Z_DRIFT_TOLERANCE_MM)):
            self._stop_motion_holding(
                f"{label} 编码器终点未通过：误差 {error_mm:.2f}mm，"
                f"Z 位移 {after[2]-before[2]:.2f}mm", label=label,
                requested_delta_mm=delta.tolist(),
                actual_delta_mm=(after-before).tolist(),
                endpoint_error_mm=error_mm, horizontal_z_drift_mm=z_drift_mm)

    def observe_hold(self) -> dict[str, Any]:
        bridge = self._new_bridge("observe-pose")
        try:
            return self._observe_healthy(
                bridge, require_open=False, sample_label="observe-hold")
        finally:
            bridge.close()

    def observe_pose(self) -> np.ndarray:
        return self._fk(self.observe_hold())

    @staticmethod
    def _known_planning_rejection(exc: Exception) -> bool:
        text = str(exc)
        return any(token in text for token in (
            "IK waypoint", "session joint/orientation budget",
            "Relative waypoint exceeds", "calibration limits"))

    def move_once(self, delta: np.ndarray, label: str, *, require_open: bool,
                  compensate_static_error: bool = True,
                  speed_scale: float = 1.0) -> np.ndarray:
        delta = np.asarray(delta, dtype=float)
        if (delta.shape != (3,) or not np.isfinite(delta).all() or
                not 0 < np.linalg.norm(delta) <= MAX_CARTESIAN_REQUEST_MM + .001):
            raise TurnStopped(f"非法笛卡尔步长：{delta.tolist()}")
        if (isinstance(speed_scale, bool) or
                not isinstance(speed_scale, (int, float)) or
                not math.isfinite(speed_scale) or
                not 1.0 <= float(speed_scale) <= FAST_BODY_SPEED_SCALE):
            raise TurnStopped(f"非法速度倍率：{speed_scale}")
        bridge = self._new_bridge(label)
        try:
            held = self._adopt(bridge, require_open=require_open)
            before = self._fk(held)
            request_id = f"tabletop:{self.motion_index:03d}:{label}"
            self.event("motion_request", request_id=request_id, label=label,
                       requested_delta_mm=delta.tolist(), before_fk_mm=before.tolist(),
                       speed_scale=float(speed_scale))
            try:
                self._check_cancel()
                horizontal = (abs(float(delta[2])) <= 1e-9 and
                              float(np.linalg.norm(delta[:2])) > 0.0)
                self._request(
                    bridge,
                    "move_relative", request_id=request_id,
                    dx_mm=float(delta[0]), dy_mm=float(delta[1]), dz_mm=float(delta[2]),
                    path_reviewed=True,
                    visual_clearance_verified=bool(delta[2] < 0),
                    compensate_static_error=compensate_static_error,
                    speed_scale=float(speed_scale),
                    strict_endpoint_mm=MOTION_ENDPOINT_TOLERANCE_MM,
                    strict_horizontal_z_mm=(HORIZONTAL_Z_DRIFT_TOLERANCE_MM
                                             if horizontal else None))
            except Exception:
                raise
            result = self._wait_body(
                bridge, {"ENGAGED_HOLD", "OPEN_HOLD", "GRIP_HOLD", "LIFTED_HOLD"},
                label)
            after = self._fk(result)
            self._verify_cartesian_endpoint(before, after, delta, label)
            self.event("motion_receipt", request_id=request_id, label=label,
                       actual_delta_mm=(after-before).tolist(), after_fk_mm=after.tolist(),
                       state=result["state"])
            return after
        finally:
            bridge.close()

    def _rotate_wrist_roll_once(self, delta_deg: float, label: str) -> dict[str, Any]:
        """Rotate only wrist_roll while preserving four arm goals and opening."""
        if (not math.isfinite(delta_deg) or abs(delta_deg) < .25 or
                abs(delta_deg) > WRIST_ROLL_MAX_STEP_DEG + 1e-6):
            raise TurnStopped(f"非法腕部旋转步长：{delta_deg}")
        bridge = self._new_bridge(label)
        try:
            held = self._adopt(bridge, require_open=True)
            goals = {
                name: int(held["actual"]["goal_raw"][name])
                for name in JOINTS[:-1]
            }
            before_goal = goals["wrist_roll"]
            target_goal = before_goal + int(round(delta_deg*TICKS_PER_DEG))
            limits = held["calibration_raw"]["wrist_roll"]
            if not int(limits["min"]) <= target_goal <= int(limits["max"]):
                raise TurnStopped("腕部旋转将超出当前机械臂标定范围")
            goals["wrist_roll"] = target_goal
            self.event(
                "wrist_roll_request", label=label,
                requested_delta_deg=float(delta_deg),
                before_goal_raw=before_goal, target_goal_raw=target_goal,
                other_joint_goals_unchanged=True)
            self._request(
                bridge, "recover_known_body_hold",
                request_id=f"tabletop:wrist-roll:{self.motion_index:03d}:{label}",
                target_goals=goals, path_reviewed=True,
                known_safe_reference=True,
                reference="wrist-camera block-edge alignment at pregrasp height")
            result = self._wait_body(
                bridge, {"ENGAGED_HOLD"}, label, timeout_s=45.0)
            after_goal = int(result["actual"]["goal_raw"]["wrist_roll"])
            actual_raw = int(result["actual"]["raw"]["wrist_roll"])
            report = {
                "before_goal_raw": before_goal,
                "after_goal_raw": after_goal,
                "actual_raw": actual_raw,
                "requested_delta_deg": float(delta_deg),
                "goal_delta_deg": (after_goal-before_goal)/TICKS_PER_DEG,
            }
            self.event("wrist_roll_receipt", label=label, **report)
            return report
        finally:
            bridge.close()

    def _restore_wrist_roll(self, current_raw: int, target_raw: int,
                            label: str) -> int:
        """Return to the best observed roll in reviewed <=8 degree segments."""
        stagnant = 0
        while abs(target_raw-current_raw) > round(.5*TICKS_PER_DEG):
            delta_deg = float(np.clip(
                (target_raw-current_raw)/TICKS_PER_DEG,
                -WRIST_ROLL_MAX_STEP_DEG, WRIST_ROLL_MAX_STEP_DEG))
            report = self._rotate_wrist_roll_once(delta_deg, label)
            updated = int(report["after_goal_raw"])
            stagnant = stagnant + 1 if updated == current_raw else 0
            if stagnant >= 2:
                break
            current_raw = updated
        return current_raw

    def _align_wrist_roll(self) -> dict[str, Any]:
        """Move to the proven horizontal roll and verify it from paper grid lines.

        The blue cube outline is not a roll reference: perspective exposes a
        mixture of top and side faces and can make the wrong min-area edge look
        horizontal.  The camera is rigid on the wrist, so the tabletop grid is
        the live visual reference.  The raw goal comes from the successful
        pick/place on this same calibrated arm and prevents a bad line fit from
        commanding an arbitrary rotation.
        """
        # Correct the known joint pose first. A pre-alignment blue detection
        # is neither necessary for this motion nor a measurement of camera roll.
        before = self.wrist_observe("wrist-roll-align-0")
        state = self.observe_hold()
        _health(state, require_open=True)
        current_raw = int(state["actual"]["goal_raw"]["wrist_roll"])
        limits = state["calibration_raw"]["wrist_roll"]
        target_raw = int(WRIST_ROLL_HORIZONTAL_RAW)
        if not int(limits["min"]) <= target_raw <= int(limits["max"]):
            raise TurnStopped("成功抓取的水平腕角超出当前标定范围")

        start_grid = before.get("table_grid_roll_deg")
        start_spread = float(before.get("grid_roll_spread_deg", math.inf))
        moved = current_raw != target_raw
        if moved:
            current_raw = self._restore_wrist_roll(
                current_raw, target_raw, "wrist-roll-horizontal")
        after = (self.wrist_observe("wrist-roll-horizontal-verify")
                 if moved else before)
        angle_value = after.get("table_grid_roll_deg")
        spread = float(after.get("grid_roll_spread_deg", math.inf))
        if angle_value is None:
            self.event(
                "wrist_roll_raw_anchor_unverified", goal_raw=current_raw,
                target_goal_raw=target_raw,
                reason="table grid unavailable; retained calibrated wrist pose")
            return after
        error = square_angle_delta_deg(
            float(angle_value), WRIST_ROLL_TARGET_IMAGE_DEG)
        # The successful raw anchor gets the camera close to level.  Pose and
        # perspective can leave a few degrees of repeatable residual (the first
        # real retry measured -5.3 degrees at raw 2155).  Correct that residual
        # from the grid itself instead of aborting at a hard boundary.
        for visual_attempt in range(1, 3):
            if spread <= 5.0 and abs(error) <= WRIST_ROLL_TOLERANCE_DEG:
                break
            if spread > 5.0:
                break
            correction_deg = float(np.clip(
                -error, -WRIST_ROLL_MAX_STEP_DEG,
                WRIST_ROLL_MAX_STEP_DEG))
            if abs(correction_deg) < 1.0:
                correction_deg = math.copysign(1.0, correction_deg)
            movement = self._rotate_wrist_roll_once(
                correction_deg, f"wrist-roll-grid-correct-{visual_attempt}")
            current_raw = int(movement["after_goal_raw"])
            after = self.wrist_observe(
                f"wrist-roll-grid-verify-{visual_attempt}")
            angle_value = after.get("table_grid_roll_deg")
            spread = float(after.get("grid_roll_spread_deg", math.inf))
            if angle_value is None:
                break
            error = square_angle_delta_deg(
                float(angle_value), WRIST_ROLL_TARGET_IMAGE_DEG)

        raw_offset_deg = (current_raw-target_raw)/TICKS_PER_DEG
        if (abs(raw_offset_deg) > 12.0 or spread > 5.0 or
                angle_value is None or abs(error) > WRIST_ROLL_TOLERANCE_DEG):
            self._stop_motion_holding(
                "腕部网格校验未达到水平："
                f"角度误差 {error:.1f}°，离散度 {spread:.1f}°，"
                f"腕角 {current_raw}/{target_raw}")
        self.event(
            "wrist_roll_aligned", goal_raw=current_raw,
            target_goal_raw=target_raw, final_error_deg=error,
            calibrated_raw_offset_deg=raw_offset_deg,
            grid_roll_spread_deg=spread,
            start_grid_roll_deg=start_grid,
            start_grid_roll_spread_deg=start_spread,
            evidence="table grid plus successful calibrated wrist goal")
        return after

    @staticmethod
    def _visible_wrist_center(observation: dict[str, Any]) -> np.ndarray | None:
        if not observation.get("visible"):
            return None
        center = np.asarray(observation.get("median_center_px"), dtype=float)
        if center.shape != (2,) or not np.isfinite(center).all():
            return None
        return center

    def _wrist_xy_align(self) -> np.ndarray:
        """Learn the live base-Y to wrist-u mapping and center between jaws.

        Wrist-v changes strongly with descent, so it is a height cue rather
        than a planar target.  The horizontal wrist coordinate is the useful
        between-fingers error on this camera.  One safe +Y probe learns its
        sign and scale; subsequent corrections stay at pregrasp height.  The
        caller restores Z once after alignment.
        """
        observation = self.wrist_observe("wrist-xy-align-0")
        center = self._visible_wrist_center(observation)
        pose = self.observe_pose()
        if center is None:
            self.event("wrist_xy_alignment_skipped",
                       reason="blue block temporarily not visible")
            return pose[:2]
        target_u = float(WRIST_GRASP_TARGET_PX[0])
        if abs(float(center[0])-target_u) <= WRIST_XY_TOLERANCE_PX:
            self.event("wrist_xy_aligned", attempts=0,
                       center_px=center.tolist(), fk_mm=pose.tolist())
            return pose[:2]

        before_pose, before_center = pose, center
        try:
            self.move_once(np.array([0.0, WRIST_XY_PROBE_MM, 0.0]),
                           "wrist-y-probe", require_open=True,
                           compensate_static_error=True)
        except Exception as exc:
            if self._known_planning_rejection(exc) and not self.motion_unknown:
                self.event("wrist_xy_probe_rejected", error=str(exc))
                return pose[:2]
            raise
        pose = self.observe_pose()
        probed = self.wrist_observe("wrist-y-probe-observe")
        center = self._visible_wrist_center(probed)
        if center is None:
            self.event("wrist_xy_alignment_skipped",
                       reason="blue block disappeared after Y probe")
            return pose[:2]
        actual_dy = float(pose[1]-before_pose[1])
        pixel_du = float(center[0]-before_center[0])
        if abs(actual_dy) < 1.0 or abs(pixel_du) < 1.0:
            self.event("wrist_xy_alignment_skipped",
                       reason="live Y probe was unresponsive",
                       actual_dy_mm=actual_dy, pixel_du=pixel_du)
            return pose[:2]
        slope = pixel_du/actual_dy
        self.event("wrist_y_slope_learned", px_per_mm=slope,
                   actual_dy_mm=actual_dy, pixel_du=pixel_du)

        for attempt in range(1, 5):
            error_u = target_u-float(center[0])
            if abs(error_u) <= WRIST_XY_TOLERANCE_PX:
                self.event("wrist_xy_aligned", attempts=attempt-1,
                           center_px=center.tolist(), fk_mm=pose.tolist(),
                           residual_u_px=error_u)
                return pose[:2]
            delta_y = float(np.clip(error_u/slope, -25.0, 25.0))
            if not math.isfinite(delta_y):
                break
            if abs(delta_y) < 3.0:
                delta_y = math.copysign(3.0, delta_y)
            before_pose, before_center = pose, center
            try:
                self.move_once(np.array([0.0, delta_y, 0.0]),
                               f"wrist-xy-correct-{attempt}",
                               require_open=True,
                               compensate_static_error=True)
            except Exception as exc:
                if self._known_planning_rejection(exc) and not self.motion_unknown:
                    self.event("wrist_xy_correction_rejected", attempt=attempt,
                               error=str(exc))
                    break
                raise
            pose = self.observe_pose()
            observed = self.wrist_observe(
                f"wrist-xy-correct-observe-{attempt}")
            updated = self._visible_wrist_center(observed)
            if updated is None:
                break
            step_dy = float(pose[1]-before_pose[1])
            step_du = float(updated[0]-before_center[0])
            if abs(step_dy) >= 1.0 and abs(step_du) >= 1.0:
                slope = step_du/step_dy
            center = updated

        self.event("wrist_xy_alignment_best_effort",
                   center_px=center.tolist(), fk_mm=pose.tolist(),
                   residual_u_px=target_u-float(center[0]))
        return pose[:2]

    def move_xy(self, target_xy: np.ndarray, label: str, *, require_open: bool,
                tolerance_mm: float = 4.0,
                compensate_static_error: bool = True,
                speed_scale: float = 1.0) -> np.ndarray:
        target = np.asarray(target_xy, dtype=float)
        if target.shape != (2,) or not np.isfinite(target).all():
            raise TurnStopped("目标 XY 无效")
        previous = math.inf
        stagnant = 0
        planning_retries = 0
        step_cap = 20.0
        for attempt in range(1, 10):
            current = self.observe_pose()
            residual = target-current[:2]
            error = float(np.linalg.norm(residual))
            self.event("xy_residual", label=label, attempt=attempt,
                       current_fk_mm=current.tolist(), target_xy_mm=target.tolist(),
                       error_mm=error)
            if error <= tolerance_mm:
                return current
            if error >= previous-.15:
                stagnant += 1
            else:
                stagnant = 0
            if stagnant >= 2:
                raise TurnStopped(f"{label} 的 XY 残差未收敛：{error:.2f}mm")
            previous = error
            step_length = min(step_cap, error)
            step = residual * (step_length/error)
            try:
                result = self.move_once(np.array([step[0], step[1], 0.0]),
                                        f"{label}-{attempt}",
                                        require_open=require_open,
                                        compensate_static_error=compensate_static_error,
                                        speed_scale=speed_scale)
                planning_retries = 0
                if not require_open:
                    self.wrist_observe(f"{label}-held-{attempt}")
            except Exception as exc:
                if (self._known_planning_rejection(exc) and step_length > 6.0 and
                        planning_retries < 2):
                    planning_retries += 1
                    step_cap = max(5.0, step_cap/2.0)
                    previous = math.inf
                    self.event("known_planning_rejection", label=label,
                               retry=planning_retries, error=str(exc))
                    stagnant = 0
                    continue
                raise
        raise TurnStopped(f"{label} 超出 XY 自动纠偏预算")

    def move_z(self, target_z: float, label: str, *, require_open: bool,
               maximum_step_mm: float | None = None,
               tolerance_mm: float = 4.0,
               speed_scale: float = 1.0) -> np.ndarray:
        if (not math.isfinite(target_z) or not math.isfinite(tolerance_mm) or
                not 2.0 <= tolerance_mm <= 5.0):
            raise TurnStopped("目标 Z 无效")
        if (maximum_step_mm is not None and
                (not math.isfinite(maximum_step_mm) or maximum_step_mm <= 0)):
            raise TurnStopped("Z 步长无效")
        previous = math.inf
        stagnant = 0
        # A semantic target height has no outer correction budget.  Each
        # request uses the bridge's full reviewed Cartesian allowance; the
        # bridge still validates the continuous path with intermediate IK
        # waypoints and the controller still slew-limits every joint write.
        step_cap = min(float(maximum_step_mm or MAX_CARTESIAN_REQUEST_MM),
                       MAX_CARTESIAN_REQUEST_MM)
        planning_retries = 0
        attempt = 0
        while True:
            attempt += 1
            current = self.observe_pose()
            residual = float(target_z-current[2])
            error = abs(residual)
            self.event("z_residual", label=label, attempt=attempt,
                       current_fk_mm=current.tolist(), target_z_mm=float(target_z),
                       error_mm=residual)
            if error <= tolerance_mm:
                return current
            if error >= previous-.15:
                stagnant += 1
            else:
                stagnant = 0
            if stagnant >= 2:
                raise TurnStopped(f"{label} 的 Z 残差未收敛：{residual:.2f}mm")
            previous = error
            step = math.copysign(min(step_cap, error), residual)
            try:
                self.move_once(np.array([0.0, 0.0, step]), f"{label}-{attempt}",
                               require_open=require_open,
                               speed_scale=speed_scale)
                planning_retries = 0
            except Exception as exc:
                if self._known_planning_rejection(exc) and abs(step) > 3.1:
                    planning_retries += 1
                    # The course IK is seed-sensitive near this arm's elbow
                    # boundary: the recorded pose rejected 6.25 and 3 mm but
                    # solved the same vertical direction at 5 mm.  Preserve a
                    # 5 mm fallback before dropping to the 3 mm floor instead
                    # of skipping directly from 6.25 to 3.125 mm.
                    step_cap = (max(5.0, step_cap/2.0)
                                if step_cap > 5.0 else 3.0)
                    previous = math.inf
                    self.event("known_vertical_planning_rejection", label=label,
                               retry=planning_retries, new_step_cap_mm=step_cap,
                               error=str(exc))
                    stagnant = 0
                    continue
                raise
            if not require_open:
                self.wrist_observe(f"{label}-held-{attempt}")

    def _stage(self, index: int, name: str, status: str, **data: Any) -> None:
        self.event("pipeline_stage", index=index, name=name, status=status, **data)

    def _limited_xy(self, target_xy: np.ndarray, label: str, *,
                    require_open: bool, step_cap_mm: float,
                    attempts: int, tolerance_mm: float,
                    speed_scale: float = 1.0) -> np.ndarray:
        """Bounded XY stage; fine stages may use up to ten corrections."""
        target = np.asarray(target_xy, dtype=float)
        if (target.shape != (2,) or not np.isfinite(target).all() or
                not 1 <= attempts <= 10 or not 3.0 <= step_cap_mm <= 50.0):
            raise TurnStopped("有限 XY 阶段参数无效")
        current = self.observe_pose()
        command_cap = float(step_cap_mm)
        for attempt in range(1, attempts + 1):
            residual = target-current[:2]
            error = float(np.linalg.norm(residual))
            self.event("limited_xy_residual", label=label, attempt=attempt,
                       current_fk_mm=current.tolist(), target_xy_mm=target.tolist(),
                       error_mm=error)
            if error <= tolerance_mm:
                return current
            cap = command_cap
            length = min(cap, error)
            if cap <= 8.0 and length < 3.0:
                length = 3.0
            step = residual*(length/error)
            try:
                current = self.move_once(
                    np.array([step[0], step[1], 0.0]),
                    f"{label}-{attempt}", require_open=require_open,
                    speed_scale=speed_scale)
            except Exception as exc:
                if (attempt < attempts and self._known_planning_rejection(exc) and
                        not self.motion_unknown):
                    command_cap = max(3.0, command_cap/2.0)
                    self.event("limited_xy_retry", label=label,
                               attempt=attempt,
                               new_step_cap_mm=command_cap,
                               error=str(exc))
                    current = self.observe_pose()
                    continue
                raise
        current = self.observe_pose()
        error = float(np.linalg.norm(target-current[:2]))
        if error > tolerance_mm:
            raise TurnStopped(
                f"{label} 在 {attempts} 次 XY 上限后残差 {error:.2f}mm")
        return current

    def _limited_z(self, target_z: float, label: str, *,
                   require_open: bool, step_cap_mm: float,
                   attempts: int, tolerance_mm: float,
                   speed_scale: float = 1.0) -> np.ndarray:
        """Bounded Z stage with an explicit command-count ceiling."""
        if (not math.isfinite(target_z) or not 1 <= attempts <= 10 or
                not 3.0 <= step_cap_mm <= 50.0):
            raise TurnStopped("有限 Z 阶段参数无效")
        current = self.observe_pose()
        command_cap = float(step_cap_mm)
        descent_observed = False
        for attempt in range(1, attempts + 1):
            residual = float(target_z-current[2])
            self.event("limited_z_residual", label=label, attempt=attempt,
                       current_fk_mm=current.tolist(), target_z_mm=float(target_z),
                       error_mm=residual)
            if abs(residual) <= tolerance_mm:
                return current
            cap = command_cap
            magnitude = min(cap, abs(residual))
            if cap <= 8.0 and magnitude < 3.0:
                magnitude = 3.0
            step = math.copysign(magnitude, residual)
            if step < 0 and not descent_observed:
                self.wrist_observe(f"{label}-clearance")
                descent_observed = True
            try:
                current = self.move_once(
                    np.array([0.0, 0.0, step]),
                    f"{label}-{attempt}", require_open=require_open,
                    speed_scale=speed_scale)
            except Exception as exc:
                if (attempt < attempts and self._known_planning_rejection(exc) and
                        not self.motion_unknown):
                    command_cap = max(3.0, command_cap/2.0)
                    self.event("limited_z_retry", label=label,
                               attempt=attempt,
                               new_step_cap_mm=command_cap,
                               error=str(exc))
                    current = self.observe_pose()
                    continue
                raise
        current = self.observe_pose()
        residual = float(target_z-current[2])
        if abs(residual) > tolerance_mm:
            raise TurnStopped(
                f"{label} 在 {attempts} 次 Z 上限后残差 {residual:.2f}mm")
        return current

    def _inside_calibrated_area(self, base_xy: list[float]) -> tuple[bool, float, list[float]]:
        config = self.mapper.config
        paper = (config.paper_anchor_mm + np.linalg.inv(config.base_from_paper) @
                 (np.asarray(base_xy, dtype=float)-config.base_anchor_mm))
        margin = float(cv2.pointPolygonTest(
            self.mapper.valid_hull, tuple(float(value) for value in paper), True))
        return margin >= config.minimum_hull_margin_mm, margin, paper.tolist()

    def _recover_nominal_standby(self) -> np.ndarray:
        """Create elbow reserve from fresh feedback, not an invalid stale goal.

        A loaded joint may hold a goal a fraction of a degree beyond the
        model/calibration intersection while its encoder remains just inside.
        Reusing that stale goal made the otherwise safe elbow recovery fail
        before motion.  Rebase the five body targets to fresh encoder feedback;
        unchanged joints move only by their existing hold gap.
        """
        maximum_step_raw = int(9.0*TICKS_PER_DEG)
        for index in range(1, 5):
            bridge = self._new_bridge(f"elbow-ready-{index}")
            try:
                held = self._adopt(bridge, require_open=True)
                goals = {name: int(held["actual"]["goal_raw"][name])
                         for name in JOINTS[:5]}
                feedback = {name: int(held["actual"]["raw"][name])
                            for name in JOINTS[:5]}
                remaining = max(
                    0, feedback["elbow_flex"]-ELBOW_READY_RAW)
                if remaining == 0:
                    result = self._fk(held)
                    self.event("elbow_ready_verified", fk_mm=result.tolist(),
                               elbow_goal_raw=goals["elbow_flex"],
                               other_goals_rebased_to_feedback=False)
                    return result
                target = dict(feedback)
                target["elbow_flex"] = max(
                    ELBOW_READY_RAW,
                    feedback["elbow_flex"]-maximum_step_raw)
                rebased = {
                    name: target[name]-goals[name]
                    for name in JOINTS[:5] if name != "elbow_flex"
                    and target[name] != goals[name]
                }
                self.event(
                    "elbow_ready_target", attempt=index,
                    target_goals=target,
                    other_joint_rebase_raw=rebased,
                    source="fresh encoder feedback")
                self._request(
                    bridge, "recover_known_body_hold",
                    request_id=f"tabletop:elbow-ready:{index}",
                    target_goals=target, path_reviewed=True,
                    known_safe_reference=True,
                    reference="bounded elbow reserve before Cartesian IK")
                held = self._wait_body(
                    bridge, {"ENGAGED_HOLD"},
                    f"elbow-ready-{index}")
                if target["elbow_flex"] == ELBOW_READY_RAW:
                    result = self._fk(held)
                    self.event("elbow_ready_verified", fk_mm=result.tolist(),
                               elbow_goal_raw=ELBOW_READY_RAW,
                               other_goals_rebased_to_feedback=bool(rebased))
                    return result
            finally:
                bridge.close()
        raise TurnStopped("肘关节预留角度超过分段预算")

    def _validate_waypoints(self, plan: dict[str, Any], origin: np.ndarray) -> list[list[float]]:
        waypoints = normalized_waypoints(plan, origin.tolist())
        rows = []
        for index, target in enumerate(waypoints, 1):
            inside, margin, paper = self._inside_calibrated_area(target)
            rows.append({"index": index, "base_xy_mm": target,
                         "paper_xy_mm": paper, "hull_margin_mm": margin})
            if not inside:
                raise TurnStopped(
                    f"第 {index} 段终点超出当前标定区：边界余量 {margin:.1f}mm")
        self.event("locked_object_waypoints", origin_xy_mm=origin.tolist(), waypoints=rows)
        return waypoints

    def _approach(self, origin: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Original proven multi-stage approach used before the 11-step trial."""
        current = self._recover_nominal_standby()
        current = self.move_z(
            float(STANDBY_XYZ_MM[2]), "approach-working-height",
            require_open=True, tolerance_mm=3.0,
            speed_scale=FAST_BODY_SPEED_SCALE)
        current = self.move_xy(
            origin, "coarse-hover", require_open=True,
            compensate_static_error=True,
            speed_scale=FAST_BODY_SPEED_SCALE)
        self._align_wrist_roll()
        try:
            refined = self.locate("level-view-pick-lock")
            refined_xy = np.asarray(refined["object_xy_mm"], dtype=float)
            if np.linalg.norm(refined_xy-origin) > 10.0:
                raise TurnStopped("水平视角复测与回合起点相差超过 10mm")
        except TabletopMappingError as exc:
            refined_xy = origin.copy()
            self.event("level_view_lock_unavailable", error=str(exc),
                       retained_object_xy_mm=refined_xy.tolist())
        self.move_xy(
            refined_xy, "refined-hover", require_open=True,
            compensate_static_error=True)
        self.move_z(PREGRASP_Z_MM, "pregrasp-height", require_open=True)
        self.move_z(
            PREGRASP_Z_MM, "pregrasp-height-reset", require_open=True,
            maximum_step_mm=8.0, tolerance_mm=2.0)
        self._align_wrist_roll()
        self.move_xy(
            refined_xy, "pregrasp-planar-recovery", require_open=True,
            compensate_static_error=True)
        self.wrist_observe("calibrated-offset-observe")
        calibrated_xy = refined_xy + SUCCESS_TOOL_FROM_BLOCK_XY_MM
        self.move_xy(
            calibrated_xy, "calibrated-grasp-offset", require_open=True,
            compensate_static_error=True)
        self.move_z(
            GRASP_Z_MM, "grasp-height", require_open=True,
            maximum_step_mm=8.0, tolerance_mm=2.0)
        self.move_z(
            GRASP_Z_MM, "grasp-height-reset", require_open=True,
            maximum_step_mm=8.0, tolerance_mm=3.0)
        self.move_xy(
            calibrated_xy, "grasp-planar-recovery", require_open=True,
            compensate_static_error=True)
        self._preclose_y_refine()
        pose = self.observe_pose()
        return calibrated_xy, pose

    def _preclose_y_refine(self) -> dict[str, Any]:
        """Verify the cube is in the proven jaw corridor before closing.

        The wrist camera is not registered to the robot base across changing
        height and wrist pose.  A prior local pixel/Jacobian approximation
        moved an already centred block toward one finger.  Fixed-camera
        localization owns XY; the wrist view is a final relational gate, not
        an uncalibrated Cartesian controller.
        """
        try:
            observed = self.wrist_observe(
                "preclose-observe", reference=PRECLOSE_WRIST,
                center_limit_px=18.0, area_ratio_min=.70,
                area_ratio_max=1.35)
        except Exception as exc:
            self._stop_motion_holding(f"闭爪前腕部观测失败：{exc}")
        assessment = assess_wrist_evidence(observed)

        grid_value = observed.get("table_grid_roll_deg")
        grid_spread = float(observed.get("grid_roll_spread_deg", math.inf))
        grid_error = (None if grid_value is None else square_angle_delta_deg(
            float(grid_value), WRIST_ROLL_TARGET_IMAGE_DEG))
        reference_ok = bool(observed.get("reference_gate_passed"))
        # _align_wrist_roll already restored the calibrated joint pose. A
        # visible grid refines that pose; absent grid lines at low height do
        # not invalidate a measured cube-in-jaw reference match.
        roll_ok = (grid_error is None or
                   (abs(grid_error) <= WRIST_ROLL_TOLERANCE_DEG and
                    grid_spread <= 5.0))
        geometry_ok = assessment["accepted"] and reference_ok and roll_ok
        self.event(
            "preclose_grasp_geometry",
            verified=geometry_ok, observation=observed,
            grid_roll_error_deg=grid_error,
            interpretation=("the successful reference fixes the jaw corridor; "
                            "available grid lines refine the calibrated wrist pose"),
        )
        if not geometry_ok:
            note = observed.get("reference_gate_note")
            if note is None and not roll_ok:
                note = ("table-grid roll is not horizontal: "
                        f"error={grid_error}, spread={grid_spread}")
            note = note or "unknown wrist geometry"
            self._stop_motion_holding(
                f"闭爪前腕部几何未通过：{note}",
                observation=observed, assessment=assessment)
        return observed

    def _close_and_lift(self, *, grasp_z_mm: float = GRASP_Z_MM) -> tuple[np.ndarray, int]:
        for close_attempt in (1, 2):
            if close_attempt == 2:
                # A verified no-contact close is recovered by reopening and
                # re-running visual alignment.  It is never treated as a
                # reason to tighten farther in the same pose.
                self._open()
                self.move_z(PREGRASP_Z_MM, "regrasp-retreat",
                            require_open=True, tolerance_mm=5.0)
                if self.grasp_target_xy is None:
                    raise TurnStopped("重抓缺少锁定的木块起点")
                self.move_xy(self.grasp_target_xy, "regrasp-align",
                             require_open=True, tolerance_mm=3.0)
                self.move_z(PREGRASP_Z_MM, "regrasp-height-reset",
                            require_open=True, maximum_step_mm=8.0,
                            tolerance_mm=5.0)
                self._align_wrist_roll()
                self.wrist_observe("regrasp-calibrated-offset-observe")
                # Use an asymmetric-safe target: -18.5 +/-3 mm accepts the
                # observed harmless deep overshoot, but can never accept a
                # high pose above -15.5 mm.  The old -17.5 +/-5 rule accepted
                # -13.86 mm and immediately produced another empty close.
                regrasp_z_mm = float(grasp_z_mm - 1.0)
                self.move_z(regrasp_z_mm, "regrasp-height",
                            require_open=True, maximum_step_mm=8.0,
                            tolerance_mm=3.0)
                self.move_xy(self.grasp_target_xy,
                             "regrasp-planar-recovery",
                             require_open=True, tolerance_mm=2.0)
                self.move_z(regrasp_z_mm, "regrasp-height-final",
                            require_open=True, maximum_step_mm=8.0,
                            tolerance_mm=3.0)
                self._preclose_y_refine()
            bridge = self._new_bridge(f"close-{close_attempt}")
            try:
                held = self._adopt(bridge, require_open=True)
                self._check_cancel()
                self.event(
                    "close_gripper_requested", attempt=close_attempt,
                    open_goal_raw=int(held.get("actual", {}).get(
                        "goal_raw", {}).get("gripper", OPEN_RAW)),
                    maximum_close_raw=GRIP_CLOSE_BUDGET_RAW)
                self._request(bridge, "close_gripper",
                              request_id=f"tabletop:close:{close_attempt}",
                              max_raw=GRIP_CLOSE_BUDGET_RAW)
                deadline = time.monotonic()+25
                result = held
                while time.monotonic() < deadline:
                    self._check_cancel(bridge)
                    result = self._request(bridge, "observe")
                    if result.get("fault"):
                        raise TurnStopped(f"闭爪硬件故障：{result['fault']}")
                    if result.get("active") is None:
                        break
                    time.sleep(.2)
                if result.get("active") is not None:
                    # A stream of fresh ``observe`` replies proves that the
                    # outcome is still known even when the close state machine
                    # has not declared contact.  Only BridgeClient response
                    # loss (_request) is allowed to set motion_unknown.  This
                    # lets cleanup inspect/open a known, partially closed hold
                    # instead of leaving the whole UI permanently locked.
                    self.event(
                        "known_close_timeout",
                        state=result.get("state"),
                        active=result.get("active"),
                        gripper_goal_raw=result.get("gripper_goal_raw"),
                        gripper_actual_raw=result.get("actual", {}).get(
                            "raw", {}).get("gripper"),
                    )
                    raise TurnStopped("闭爪结果超时；不重复同一命令")
                if result.get("state") != "GRIP_HOLD":
                    goal = int(result.get("gripper_goal_raw", -1))
                    actual = int(result["actual"]["raw"]["gripper"])
                    known_no_contact = (
                                        goal == OPEN_RAW-GRIP_CLOSE_BUDGET_RAW and
                                        0 <= actual-goal <= 12)
                    self.event("close_not_gripped", attempt=close_attempt,
                               state=result.get("state"), goal_raw=goal,
                               actual_raw=actual, known_no_contact=known_no_contact)
                    if known_no_contact and close_attempt == 1:
                        continue
                    raise TurnStopped("闭爪未形成可验证接触，拒绝继续收紧")
                goal = int(result["gripper_goal_raw"])
                # Conservative cleanup treats encoder contact as potentially
                # holding an object even if the following camera gate fails.
                self.holding_object = True
                self.grip_visual_confirmed = False
                grip_observation = self._held_wrist_observe(
                    "grip-gate", reference=GRIPPED_WRIST,
                    center_limit_px=24.0,
                    area_ratio_min=.65, area_ratio_max=1.50)
                grip_center = self._visible_wrist_center(grip_observation)
                if (grip_center is not None and
                        float(np.linalg.norm(
                            grip_center-WRIST_GRASP_TARGET_PX)) > 80.0):
                    self.event(
                        "false_grip_contact", attempt=close_attempt,
                        center_px=grip_center.tolist(),
                        target_px=WRIST_GRASP_TARGET_PX.tolist(),
                        note="motor contact occurred with blue block outside jaw workspace")
                    self._stop_motion_holding("闭爪接触发生在夹指外侧，拒绝误判为已抓取")
                self.holding_object = True
                self._request(bridge, "tighten_grip",
                              request_id="tabletop:bounded-grip-tighten",
                              amount_raw=10)
                tightened = self._wait_body(
                    bridge, {"GRIP_HOLD"}, "bounded-grip-tighten",
                    timeout_s=12.0, resume_body=False)
                goal = int(tightened["gripper_goal_raw"])
                self.event(
                    "bounded_grip_tightened", amount_raw=10,
                    gripper_goal_raw=goal,
                    gripper_actual_raw=int(
                        tightened["actual"]["raw"]["gripper"]))
                before = self._fk(tightened)
                self._check_cancel()
                self._request(bridge, "move_relative",
                              request_id="tabletop:trial-lift",
                              dx_mm=0.0, dy_mm=0.0, dz_mm=8.0,
                              path_reviewed=True,
                              compensate_static_error=True,
                              strict_endpoint_mm=MOTION_ENDPOINT_TOLERANCE_MM)
                lifted = self._wait_body(bridge, {"GRIP_HOLD"}, "trial-lift")
                after = self._fk(lifted)
                self._verify_cartesian_endpoint(
                    before, after, np.array([0.0, 0.0, 8.0]), "trial-lift")
                delta = after-before
                # Contact and the wrist view supplement the measured endpoint;
                # they cannot excuse an under-travelled lift or prove clearance
                # on their own. The following stage adds transport clearance.
                if not 1.0 <= delta[2] <= 12.0 or lifted["gripper_goal_raw"] != goal:
                    raise TurnStopped(f"试抬未达到已验证范围：{delta.tolist()}")
                self._held_wrist_observe("lift-gate", reference=GRIPPED_WRIST,
                                   center_limit_px=24.0,
                                   area_ratio_min=.55, area_ratio_max=1.65)
                self.grip_visual_confirmed = True
                self.event("grip_and_lift_observed", gripper_goal_raw=goal,
                           independent_lift_verified=False,
                           lift_encoder_fk_delta_mm=delta.tolist(),
                           transport_fk_mm=after.tolist())
            finally:
                bridge.close()

            # FK rise and the wrist view do not independently measure lift.
            # Raise it a little farther in a fresh, known-hold session so the
            # subsequent horizontal transfer has more table clearance.  No
            # additional close command is sent, and the wrist camera verifies
            # that the object is still present after the extra lift.
            higher = self.move_z(
                float(after[2] + EXTRA_TRANSPORT_LIFT_MM),
                "transport-clearance", require_open=False,
                tolerance_mm=4.0)
            self._held_wrist_observe("transport-clearance-gate",
                               reference=GRIPPED_WRIST,
                               center_limit_px=14.0,
                               area_ratio_min=.50, area_ratio_max=1.75)
            time.sleep(2.0)
            self._held_wrist_observe("stable-grip-hold-gate",
                               reference=GRIPPED_WRIST,
                               center_limit_px=14.0,
                               area_ratio_min=.50, area_ratio_max=1.75)
            self.event(
                "transport_clearance_verified",
                gripper_goal_raw=goal,
                requested_extra_lift_mm=EXTRA_TRANSPORT_LIFT_MM,
                actual_extra_fk_delta_mm=(higher-after).tolist(),
                transport_fk_mm=higher.tolist(),
            )
            return higher, goal
        raise TurnStopped("两次视觉对准后的单次闭爪均未形成接触")

    def _close_and_single_lift(self) -> tuple[np.ndarray, int]:
        """Stages 6-7: one close transaction followed by one 20 mm lift."""
        self._stage(6, "close", "started")
        bridge = self._new_bridge("close-once")
        try:
            held = self._adopt(bridge, require_open=True)
            self._check_cancel()
            self.event(
                "close_gripper_requested", attempt=1,
                open_goal_raw=int(held["actual"]["goal_raw"]["gripper"]),
                maximum_close_raw=GRIP_CLOSE_BUDGET_RAW)
            self._request(bridge, "close_gripper",
                          request_id="tabletop:simple-close",
                          max_raw=GRIP_CLOSE_BUDGET_RAW)
            deadline = time.monotonic()+25.0
            result = held
            while time.monotonic() < deadline:
                self._check_cancel(bridge)
                result = self._request(bridge, "observe")
                if result.get("fault"):
                    raise TurnStopped(f"闭爪硬件故障：{result['fault']}")
                if result.get("active") is None:
                    break
                time.sleep(.2)
            if result.get("active") is not None:
                raise TurnStopped("单次闭爪结果超时")
            if result.get("state") != "GRIP_HOLD":
                goal = int(result.get("gripper_goal_raw", -1))
                actual = int(result.get("actual", {}).get("raw", {}).get(
                    "gripper", -1))
                self.event("close_not_gripped", attempt=1,
                           state=result.get("state"), goal_raw=goal,
                           actual_raw=actual, automatic_regrasp=False)
                raise TurnStopped("单次闭爪未形成可验证接触")

            self.holding_object = True
            closed_view = self._held_wrist_observe(
                "simple-grip-gate", reference=GRIPPED_WRIST,
                center_limit_px=30.0,
                area_ratio_min=.50, area_ratio_max=1.75)
            closed_confirmed = True
            self._request(bridge, "tighten_grip",
                          request_id="tabletop:simple-bounded-tighten",
                          amount_raw=10)
            tightened = self._wait_body(
                bridge, {"GRIP_HOLD"}, "simple-bounded-tighten",
                timeout_s=12.0, resume_body=False)
            goal = int(tightened["gripper_goal_raw"])
            self._stage(6, "close", "completed",
                        gripper_goal_raw=goal)

            self._stage(7, "lift", "started")
            before = self._fk(tightened)
            self._request(
                bridge, "move_relative", request_id="tabletop:single-lift",
                dx_mm=0.0, dy_mm=0.0, dz_mm=SINGLE_LIFT_MM,
                path_reviewed=True, compensate_static_error=True,
                strict_endpoint_mm=MOTION_ENDPOINT_TOLERANCE_MM)
            lifted = self._wait_body(
                bridge, {"GRIP_HOLD"}, "single-lift", timeout_s=100.0)
            after = self._fk(lifted)
            self._verify_cartesian_endpoint(
                before, after, np.array([0.0, 0.0, SINGLE_LIFT_MM]), "single-lift")
            delta = after-before
            if not 1.0 <= delta[2] <= SINGLE_LIFT_MM+10.0:
                raise TurnStopped(f"单次抬升没有明确向上进展：{delta.tolist()}")
            lifted_view = self._held_wrist_observe(
                "single-lift-gate", reference=GRIPPED_WRIST,
                center_limit_px=34.0,
                area_ratio_min=.45, area_ratio_max=1.90)
            lifted_confirmed = self._accept_grip_view(
                lifted_view, "抬升后")
            self.grip_visual_confirmed = bool(
                closed_confirmed and lifted_confirmed)
            self.event(
                "grip_evidence_summary",
                encoder_contact_verified=True,
                bounded_tighten_completed=True,
                lift_encoder_fk_delta_mm=delta.tolist(),
                closed_wrist_confirmed=closed_confirmed,
                lifted_wrist_confirmed=lifted_confirmed,
                wrist_visual_confirmed=self.grip_visual_confirmed,
                independent_lift_verified=False,
                note="腕部参考门与编码器已通过，尚不构成独立离桌测量")
            self.event("single_lift_verified",
                       requested_lift_mm=SINGLE_LIFT_MM,
                       actual_fk_delta_mm=delta.tolist(),
                       transport_fk_mm=after.tolist())
            self._stage(7, "lift", "completed", fk_mm=after.tolist())
            return after, goal
        finally:
            bridge.close()

    def _accept_grip_view(self, observation: dict[str, Any], stage: str) -> bool:
        """Missing/failed evidence stops further motion without releasing grip."""
        assessment = assess_wrist_evidence(observation)
        if not assessment["accepted"]:
            self.grip_visual_confirmed = False
            self._stop_motion_holding(
                f"{stage}腕部证据未通过稳定夹持参考门："
                + "; ".join(assessment["reasons"]),
                stage=stage, observation=observation, assessment=assessment)
        return True

    def _held_wrist_observe(self, label: str, **kwargs: Any) -> dict[str, Any]:
        kwargs.setdefault("reference", GRIPPED_WRIST)
        try:
            observed = self.wrist_observe(label, **kwargs)
        except Exception as exc:
            self._stop_motion_holding(f"{label} 腕部观测失败：{exc}", stage=label)
        self._accept_grip_view(observed, label)
        return observed

    def _transfer(self, waypoints: list[list[float]], transport_z: float) -> np.ndarray:
        current = self.observe_pose()
        for index, target in enumerate(waypoints, 1):
            current = self.move_xy(np.asarray(target), f"transfer-{index}",
                                   require_open=False, tolerance_mm=4.0)
            if current[2] < transport_z-3.0:
                current = self.move_z(transport_z, f"transfer-height-{index}",
                                      require_open=False)
            self._held_wrist_observe(f"transfer-grip-{index}", reference=GRIPPED_WRIST,
                               center_limit_px=30.0,
                               area_ratio_min=.45, area_ratio_max=1.85)
        return current

    def _transfer_simple(self, target_xy: list[float]) -> np.ndarray:
        """Stage 8: collapse all semantic displacements into one XY endpoint."""
        target = np.asarray(target_xy, dtype=float)
        self._stage(8, "target-xy", "started", target_xy_mm=target.tolist())
        current = self._limited_xy(
            target, "target-xy", require_open=False,
            step_cap_mm=50.0, attempts=10, tolerance_mm=5.0,
            speed_scale=FAST_BODY_SPEED_SCALE)
        self._held_wrist_observe("target-xy-grip", reference=GRIPPED_WRIST,
                           center_limit_px=36.0,
                           area_ratio_min=.40, area_ratio_max=2.0)
        self._stage(8, "target-xy", "completed", fk_mm=current.tolist())
        return current

    def _place_simple(self, target_xy: list[float], target_z: float) -> np.ndarray:
        """Stage 9: one main lower, then bounded XY/Z micro-corrections."""
        target = np.asarray(target_xy, dtype=float)
        self._stage(9, "place-lower", "started",
                    target_xy_mm=target.tolist(), target_z_mm=float(target_z))
        self._limited_z(
            float(target_z), "place-main-z", require_open=False,
            step_cap_mm=50.0, attempts=10, tolerance_mm=5.0)
        self._limited_xy(
            target, "place-fine-xy", require_open=False,
            step_cap_mm=8.0, attempts=10, tolerance_mm=4.0)
        current = self._limited_z(
            float(target_z), "place-fine-z", require_open=False,
            step_cap_mm=8.0, attempts=10, tolerance_mm=4.0)
        self._held_wrist_observe("place-support", reference=GRIPPED_WRIST,
                           center_limit_px=40.0,
                           area_ratio_min=.35, area_ratio_max=2.20)
        self._stage(9, "place-lower", "completed", fk_mm=current.tolist())
        return current

    def _reset_simple(self) -> np.ndarray:
        """Stage 11: raise, retract in XY, and settle at standby height."""
        self._stage(11, "reset", "started")
        self._limited_z(
            float(STANDBY_XYZ_MM[2]), "reset-main-z", require_open=True,
            step_cap_mm=50.0, attempts=10, tolerance_mm=5.0,
            speed_scale=FAST_BODY_SPEED_SCALE)
        self._limited_xy(
            STANDBY_XYZ_MM[:2], "reset-main-xy", require_open=True,
            step_cap_mm=50.0, attempts=10, tolerance_mm=8.0,
            speed_scale=FAST_BODY_SPEED_SCALE)
        current = self._limited_z(
            float(STANDBY_XYZ_MM[2]), "reset-fine-z", require_open=True,
            step_cap_mm=8.0, attempts=10, tolerance_mm=4.0)
        self._stage(11, "reset", "completed", fk_mm=current.tolist())
        return current

    def _open(self) -> np.ndarray:
        bridge = self._new_bridge("release")
        try:
            held = self._adopt(bridge, require_open=False)
            self._check_cancel()
            self._request(bridge, "open_gripper", request_id="tabletop:release",
                          supported_object=True)
            opened = self._wait_body(bridge, {"OPEN_HOLD"}, "release",
                                     timeout_s=30, resume_body=False)
            if opened["gripper_goal_raw"] != OPEN_RAW:
                raise TurnStopped("夹爪没有回到本回合张开目标")
            self.holding_object = False
            self.event("object_released", fk_mm=self._fk(opened).tolist())
            return self._fk(opened)
        finally:
            bridge.close()

    def _standby(self) -> np.ndarray:
        current = self.observe_pose()
        if current[2] < STANDBY_XYZ_MM[2]-3:
            current = self.move_z(float(STANDBY_XYZ_MM[2]), "return-clearance",
                                  require_open=True,
                                  speed_scale=FAST_BODY_SPEED_SCALE)
        current = self.move_xy(STANDBY_XYZ_MM[:2], "return-standby",
                               require_open=True, tolerance_mm=4.0,
                               speed_scale=FAST_BODY_SPEED_SCALE)
        if current[2] < STANDBY_XYZ_MM[2]-3:
            current = self.move_z(float(STANDBY_XYZ_MM[2]), "return-final-height",
                                  require_open=True,
                                  speed_scale=FAST_BODY_SPEED_SCALE)
        self.event("standby_verified", fk_mm=current.tolist())
        return current

    def _cleanup(self) -> dict[str, Any]:
        if self.motion_hold_reason:
            return {"attempted": False, "reason": self.motion_hold_reason,
                    "existing_goals_retained": True}
        if not self.hold_adopted:
            return {"attempted": False,
                    "reason": "turn failed before hold adoption; no hardware cleanup needed"}
        if self.motion_unknown or self.cancel_requested:
            return {"attempted": False,
                    "reason": ("user stop requested; current hold was retained"
                               if self.cancel_requested else
                               "motion outcome unknown; no further command was sent")}
        if self.holding_object:
            return {"attempted": False,
                    "reason": "possible payload retained; no unverified lowering or release"}
        try:
            live = self.observe_hold()
            gripper_goal = int(live["actual"]["goal_raw"]["gripper"])
            if gripper_goal < 2300:
                self._open()
            current = self.observe_pose()
            if current[2] < STANDBY_XYZ_MM[2]-3:
                self.move_z(float(STANDBY_XYZ_MM[2]), "cleanup-clearance",
                            require_open=True)
            final = self._standby()
            return {"attempted": True, "completed": True,
                    "final_fk_mm": final.tolist()}
        except Exception as exc:
            return {"attempted": True, "completed": False,
                    "error": f"{type(exc).__name__}: {exc}"}

    def plan_audio(self, audio: bytes, *, dialogue: dict[str, str] | None = None
                   ) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
        if not 0 < len(audio) <= 4*1024*1024:
            raise ValueError("录音必须为 1 字节到 4 MiB")
        before = self.locate("turn-start")
        access = ModelAccess(planner_model="deepseek-reasoner")
        transcript = access.transcribe(audio, approved_once=True)
        self.last_transcript = transcript
        self.event("asr_transcript", transcript=transcript,
                   audio_sha256=hashlib.sha256(audio).hexdigest())
        planner_dialogue = None
        if dialogue is not None:
            planner_dialogue = dict(dialogue)
            planner_dialogue.setdefault("answer", transcript)
        payload = planning_payload(transcript, {
            "frame": "robot_base", "object_color": "blue", "object_count": 1,
            "holding": False, "grid_pitch_mm": 50.0,
            "objects": [{"id": "blue_current", "color": "blue", "on_table": True,
                         "xy_mm": before["object_xy_mm"],
                         "uncertainty_mm": before["uncertainty_mm"]}],
        }, dialogue=planner_dialogue, max_step_mm=50.0, max_path_mm=100.0)
        key = campus_api_key()
        if not key:
            raise TurnStopped("本机未配置上海交大 DeepSeek 凭据")
        raw = access.chat_json(TURN_TASK_PROMPT, payload, key, approved_once=True)
        normalized = normalize_plan(raw, grid_pitch_mm=50.0,
                                    max_step_mm=50.0, max_path_mm=100.0)
        self.event("voice_plan", transcript=transcript, raw_plan=raw,
                   normalized_plan=normalized,
                   audio_sha256=hashlib.sha256(audio).hexdigest())
        return transcript, raw, normalized, before

    def plan_text(self, transcript: str, *,
                  dialogue: dict[str, str] | None = None
                  ) -> tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]:
        """Plan one real turn from supplied text, bypassing ASR only.

        The scene observation, DeepSeek planner, JSON normalizer and physical
        executor are identical to :meth:`plan_audio` / :meth:`run_audio`.
        This entry point is used to qualify the motion pipeline before speech
        recognition is added back to the experiment.
        """
        transcript = str(transcript).strip()
        if not transcript or len(transcript) > 500:
            raise ValueError("文字口令必须为 1 到 500 个字符")
        before = self.locate("turn-start")
        self.last_transcript = transcript
        self.event("text_command", transcript=transcript)
        planner_dialogue = None
        if dialogue is not None:
            planner_dialogue = dict(dialogue)
            planner_dialogue.setdefault("answer", transcript)
        payload = planning_payload(transcript, {
            "frame": "robot_base", "object_color": "blue", "object_count": 1,
            "holding": False, "grid_pitch_mm": 50.0,
            "objects": [{"id": "blue_current", "color": "blue", "on_table": True,
                         "xy_mm": before["object_xy_mm"],
                         "uncertainty_mm": before["uncertainty_mm"]}],
        }, dialogue=planner_dialogue, max_step_mm=50.0, max_path_mm=100.0)
        key = campus_api_key()
        if not key:
            raise TurnStopped("本机未配置上海交大 DeepSeek 凭据")
        access = ModelAccess(planner_model="deepseek-reasoner")
        raw = access.chat_json(TURN_TASK_PROMPT, payload, key, approved_once=True)
        normalized = normalize_plan(raw, grid_pitch_mm=50.0,
                                    max_step_mm=50.0, max_path_mm=100.0)
        self.event("text_plan", transcript=transcript, raw_plan=raw,
                   normalized_plan=normalized)
        return transcript, raw, normalized, before

    def run_audio(self, audio: bytes, *, dialogue: dict[str, str] | None = None
                  ) -> dict[str, Any]:
        audio_path = self.output / "input.audio"
        audio_path.write_bytes(audio)
        return self._run_planned(lambda: self.plan_audio(audio, dialogue=dialogue))

    def run_text(self, transcript: str, *, dialogue: dict[str, str] | None = None
                 ) -> dict[str, Any]:
        """Execute one complete real turn from text instead of microphone audio."""
        (self.output / "input.txt").write_text(
            str(transcript).strip() + "\n", encoding="utf-8")
        return self._run_planned(
            lambda: self.plan_text(transcript, dialogue=dialogue))

    def _run_planned(self, planner: Callable[
            [], tuple[str, dict[str, Any], dict[str, Any], dict[str, Any]]]
                     ) -> dict[str, Any]:
        transcript = ""
        plan: dict[str, Any] | None = None
        try:
            transcript, raw, plan, before = planner()
            self._check_cancel()
            if plan["operation"] in {"ask", "ignore"}:
                status = "clarify" if plan["operation"] == "ask" else "ignored"
                message = plan.get("question", "禁止口令未产生动作")
                self.journal.finish(status, message, transcript=transcript,
                                    raw_plan=raw, normalized_plan=plan)
                return {"status": status, "message": message,
                        "transcript": transcript, "plan": plan,
                        "journal": str(self.journal.path)}
            origin = np.asarray(before["object_xy_mm"], dtype=float)
            self.initial_object_xy = origin.copy()
            self.locked_waypoints = self._validate_waypoints(plan, origin)
            self.tool_waypoints = tool_targets_from_locked_objects(
                self.locked_waypoints, SUCCESS_TOOL_FROM_BLOCK_XY_MM)
            self.event("locked_tool_waypoints",
                       object_origin_xy_mm=origin.tolist(),
                       tool_from_object_xy_mm=SUCCESS_TOOL_FROM_BLOCK_XY_MM.tolist(),
                       waypoints=self.tool_waypoints,
                       basis="turn-start object targets plus calibrated grasp offset")
            refined_xy, grasp_pose = self._approach(origin)
            # The unobstructed turn-start position remains the scoring origin.
            # The high-hover result is used only as the local gripper target.
            self.grasp_target_xy = refined_xy
            self.event("grasp_target_refined",
                       turn_start_object_xy_mm=self.initial_object_xy.tolist(),
                       grasp_target_xy_mm=refined_xy.tolist(),
                       difference_mm=(refined_xy-self.initial_object_xy).tolist())
            transport_pose, grip_goal = self._close_and_lift()
            self.event("transport_start_observed",
                       transport_fk_mm=transport_pose.tolist(),
                       locked_targets_unchanged=True)
            self._transfer(self.tool_waypoints, float(transport_pose[2]))
            self.move_z(float(grasp_pose[2]), "placement-height",
                        require_open=False)
            self._held_wrist_observe("placement-support", reference=GRIPPED_WRIST,
                               center_limit_px=34.0,
                               area_ratio_min=.42, area_ratio_max=1.95)
            self.fixed_presence("placement-support-fixed")
            self._open()
            self.move_z(float(STANDBY_XYZ_MM[2]), "release-retreat",
                        require_open=True,
                        speed_scale=FAST_BODY_SPEED_SCALE)
            final_fk = self._standby()
            final = self.locate("turn-final")
            outcome = evaluate_tabletop_outcome(
                self.initial_object_xy, final["object_xy_mm"], self.locked_waypoints[-1],
                before["uncertainty_mm"], final["uncertainty_mm"],
                grip_visual_confirmed=self.grip_visual_confirmed,
                independent_lift_verified=self.independent_lift_verified,
                release_verified=not self.holding_object,
                returned_to_standby=True)
            result = {
                **outcome,
                "message": ("抓放任务的证据与位置精度均通过验收"
                            if outcome["task_success_verified"] else
                            "执行流程已结束并归位，但木块落点误差超出验收范围"
                            if outcome["status"] == "failed" else
                            "执行流程已结束并归位，但抓放成功未通过完整证据验收"),
                "execution_completed": True,
                "transcript": transcript, "plan": plan,
                "gripper_goal_raw": grip_goal,
                "final_standby_fk_mm": final_fk.tolist(),
                "journal": str(self.journal.path),
            }
            self.journal.finish(result["status"], result["message"], **{
                key: value for key, value in result.items()
                if key not in {"status", "message", "journal"}})
            return result
        except Exception as exc:
            transcript = transcript or self.last_transcript
            if self.holding_object and self.motion_hold_reason is None:
                self.motion_hold_reason = f"持物阶段停止，保留夹持目标：{exc}"
            cleanup = self._cleanup()
            message = f"{type(exc).__name__}: {exc}"
            status = "cancelled" if self.cancel_requested else "stopped"
            self.journal.finish(status, message, transcript=transcript,
                                normalized_plan=plan, cleanup=cleanup,
                                motion_unknown=self.motion_unknown,
                                motion_hold_reason=self.motion_hold_reason)
            return {"status": status, "message": message,
                    "transcript": transcript, "plan": plan,
                    "motion_unknown": self.motion_unknown,
                    "motion_hold_reason": self.motion_hold_reason,
                    "cleanup": cleanup, "journal": str(self.journal.path)}

