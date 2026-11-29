"""Deterministic visual-servo policy for one pick-and-lift task.

This module does not open a camera, a serial port, or a robot.  It coordinates
explicit vision and motion adapters so that the real runner can use the course
controller without hiding retry semantics inside prompts.

The policy deliberately distinguishes a known rejection from an unknown motion
outcome.  A rejected/no-motion command may be replanned.  A timeout or partial
motion is never dispatched again until the adapter can resolve its receipt.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import time
from typing import Any, Protocol


class OutcomeUnknown(RuntimeError):
    """The transport cannot establish whether a motion was executed."""


class FlowStopped(RuntimeError):
    """The flow has reached a terminal, evidence-backed stop."""


class RecoverableMotion(RuntimeError):
    """A motion ended in a known held state and may be replanned."""

    def __init__(self, message: str, receipt: "MotionReceipt"):
        super().__init__(message)
        self.receipt = receipt


@dataclass(frozen=True)
class VisionObservation:
    frame_id: str
    captured_monotonic_s: float
    target_xy_mm: tuple[float, float] | None
    tool_xy_mm: tuple[float, float] | None
    uncertainty_mm: float
    target_count: int = 1
    target_on_table: bool | None = None
    target_between_jaws: bool | None = None
    target_lift_mm: float | None = None
    target_moves_with_tool: bool | None = None


@dataclass(frozen=True)
class MotionCommand:
    command_id: str
    kind: str
    payload: dict[str, Any]
    request_fingerprint: str


@dataclass(frozen=True)
class MotionReceipt:
    command_id: str
    request_fingerprint: str
    outcome: str
    state_known: bool
    hold_confirmed: bool
    known_no_motion: bool = False
    retryable: bool = False
    message: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)


class VisionAdapter(Protocol):
    def observe(self, phase: str) -> VisionObservation:
        ...


class MotionAdapter(Protocol):
    def lookup(self, command_id: str) -> MotionReceipt | None:
        ...

    def dispatch(self, command: MotionCommand) -> MotionReceipt:
        ...


@dataclass(frozen=True)
class PickLiftTask:
    task_id: str
    target_color: str
    hover_z_mm: float
    descent_mm: float
    trial_lift_mm: float = 2.0
    final_lift_mm: float = 5.0
    minimum_verified_lift_mm: float = 3.0
    start_at_hover: bool = False

    def __post_init__(self):
        if not self.task_id or self.target_color not in {"red", "blue", "yellow"}:
            raise ValueError("Task needs an id and a supported target color")
        if not isinstance(self.start_at_hover, bool):
            raise ValueError("start_at_hover must be a boolean")
        values = (self.hover_z_mm, self.descent_mm, self.trial_lift_mm,
                  self.final_lift_mm, self.minimum_verified_lift_mm)
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool)
                   and math.isfinite(v) for v in values):
            raise ValueError("Task distances must be finite numbers")
        if not 0 < self.descent_mm <= 40 or not 0 < self.trial_lift_mm < self.final_lift_mm <= 50:
            raise ValueError("Task distances exceed the bounded pick-and-lift envelope")
        if not 0 < self.minimum_verified_lift_mm <= self.final_lift_mm:
            raise ValueError("Lift verification threshold is outside the commanded lift")


@dataclass(frozen=True)
class PickPolicy:
    stable_frames: int = 3
    observation_attempts: int = 7
    maximum_frame_age_s: float = 0.75
    maximum_frame_spread_mm: float = 2.0
    hover_tolerance_mm: float = 4.0
    correction_step_mm: float = 4.0
    correction_total_mm: float = 10.0
    correction_attempts: int = 3
    descent_step_mm: float = 4.0
    soft_motion_retries: int = 2
    grasp_attempts: int = 2
    receipt_resolution_attempts: int = 2

    def __post_init__(self):
        integers = (self.stable_frames, self.observation_attempts, self.correction_attempts,
                    self.soft_motion_retries, self.grasp_attempts,
                    self.receipt_resolution_attempts)
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in integers):
            raise ValueError("Retry counts must be positive integers")
        values = (self.maximum_frame_age_s, self.maximum_frame_spread_mm,
                  self.hover_tolerance_mm, self.correction_step_mm,
                  self.correction_total_mm, self.descent_step_mm)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("Policy distances and times must be positive")
        if self.stable_frames > self.observation_attempts:
            raise ValueError("Observation budget cannot be smaller than the stable-frame window")


@dataclass
class FlowReport:
    task_id: str
    status: str = "running"
    phase: str = "created"
    message: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)


def _xy(value: tuple[float, float] | None, name: str) -> tuple[float, float]:
    if value is None or len(value) != 2 or not all(math.isfinite(float(v)) for v in value):
        raise ValueError(f"Missing or invalid {name}")
    return float(value[0]), float(value[1])


class ClosedLoopPick:
    """Run one bounded pick-and-lift flow through injected real or fake adapters."""

    def __init__(self, task: PickLiftTask, vision: VisionAdapter, motion: MotionAdapter,
                 *, policy: PickPolicy | None = None, journal: Path | None = None,
                 clock=time.monotonic):
        self.task = task
        self.vision = vision
        self.motion = motion
        self.policy = policy or PickPolicy()
        self.journal = Path(journal) if journal is not None else None
        self.clock = clock
        self.report = FlowReport(task.task_id)

    def _persist(self):
        if self.journal is None:
            return
        self.journal.parent.mkdir(parents=True, exist_ok=True)
        payload = {"task": asdict(self.task), "policy": asdict(self.policy),
                   "report": asdict(self.report)}
        pending = self.journal.with_suffix(self.journal.suffix + ".tmp")
        pending.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(self.journal)

    def _event(self, kind: str, **data):
        self.report.events.append({"monotonic_s": self.clock(), "phase": self.report.phase,
                                   "kind": kind, **data})
        self._persist()

    def _phase(self, value: str):
        self.report.phase = value
        self._event("phase")

    def _stable_observation(self, phase: str, *, require_tool: bool,
                            require_lift: bool = False) -> VisionObservation:
        accepted: list[VisionObservation] = []
        errors = []
        for _ in range(self.policy.observation_attempts):
            try:
                row = self.vision.observe(phase)
                age = self.clock() - row.captured_monotonic_s
                target = _xy(row.target_xy_mm, "target XY")
                tool = _xy(row.tool_xy_mm, "tool XY") if require_tool else row.tool_xy_mm
                if row.target_count != 1:
                    raise ValueError(f"expected one target, observed {row.target_count}")
                if not math.isfinite(row.uncertainty_mm) or row.uncertainty_mm < 0:
                    raise ValueError("invalid vision uncertainty")
                if age < 0 or age > self.policy.maximum_frame_age_s:
                    raise ValueError(f"stale frame age {age:.3f}s")
                if require_lift and (row.target_lift_mm is None or
                                     not math.isfinite(row.target_lift_mm)):
                    raise ValueError("lift height is not independently observable")
                accepted.append(row)
                accepted = accepted[-self.policy.stable_frames:]
                if len(accepted) < self.policy.stable_frames:
                    continue
                targets = [tuple(map(float, item.target_xy_mm)) for item in accepted]
                tools = ([tuple(map(float, item.tool_xy_mm)) for item in accepted]
                         if require_tool else [])
                target_mid = tuple(median(v[i] for v in targets) for i in (0, 1))
                tool_mid = tuple(median(v[i] for v in tools) for i in (0, 1)) if tools else None
                spread = max(math.dist(target_mid, value) for value in targets)
                if tools:
                    spread = max(spread, max(math.dist(tool_mid, value) for value in tools))
                if spread > self.policy.maximum_frame_spread_mm:
                    errors.append(f"frame spread {spread:.3f}mm")
                    accepted.pop(0)
                    continue
                result = VisionObservation(
                    frame_id="|".join(item.frame_id for item in accepted),
                    captured_monotonic_s=max(item.captured_monotonic_s for item in accepted),
                    target_xy_mm=target_mid, tool_xy_mm=tool_mid,
                    uncertainty_mm=max(item.uncertainty_mm for item in accepted) + spread,
                    target_count=1,
                    target_on_table=accepted[-1].target_on_table,
                    target_between_jaws=accepted[-1].target_between_jaws,
                    target_lift_mm=(median(item.target_lift_mm for item in accepted)
                                    if require_lift else accepted[-1].target_lift_mm),
                    target_moves_with_tool=accepted[-1].target_moves_with_tool)
                self._event("observation", label=phase, accepted=True,
                            value=asdict(result), spread_mm=spread)
                return result
            except (ValueError, OSError) as exc:
                errors.append(str(exc))
                self._event("observation", label=phase, accepted=False, error=str(exc))
        raise FlowStopped(f"{phase}: no stable observation after "
                          f"{self.policy.observation_attempts} attempts: {errors[-3:]}")

    def _command(self, kind: str, payload: dict[str, Any], label: str) -> MotionReceipt:
        request = json.dumps({"kind": kind, "payload": payload}, sort_keys=True,
                             separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        fingerprint = hashlib.sha256(request).hexdigest()
        command_id = f"{self.task.task_id}:{label}"
        command = MotionCommand(command_id, kind, payload, fingerprint)
        existing = self.motion.lookup(command_id)
        try:
            result = existing or self.motion.dispatch(command)
        except OutcomeUnknown:
            result = None
        if result is None or result.outcome == "unknown":
            for _ in range(self.policy.receipt_resolution_attempts):
                result = self.motion.lookup(command_id)
                if result is not None and result.outcome != "unknown":
                    break
            if result is None or result.outcome == "unknown":
                self._event("motion", command=asdict(command), outcome="unknown")
                raise FlowStopped(f"{label}: motion outcome unknown; command was not resent")
        if result.command_id != command_id:
            raise FlowStopped(f"{label}: receipt id mismatch")
        if result.request_fingerprint != fingerprint:
            raise FlowStopped(f"{label}: command id was previously used for a different payload")
        self._event("motion", command=asdict(command), receipt=asdict(result))
        if result.outcome == "completed" and result.state_known and result.hold_confirmed:
            return result
        if ((result.outcome == "rejected" and result.known_no_motion) or
                (result.retryable and result.state_known and result.hold_confirmed)):
            raise RecoverableMotion(result.message or result.outcome, result)
        raise FlowStopped(f"{label}: {result.message or result.outcome}; automatic resend refused")

    def _motion_with_replan(self, kind: str, payload: dict[str, Any], label: str):
        last = None
        for attempt in range(1, self.policy.soft_motion_retries + 1):
            try:
                return self._command(kind, payload, f"{label}-try{attempt}")
            except RecoverableMotion as exc:
                last = exc
                self._event("replan", label=label, attempt=attempt, reason=str(exc))
                if attempt < self.policy.soft_motion_retries:
                    self._stable_observation(f"recover-{label}", require_tool=False)
        raise FlowStopped(f"{label}: retry budget exhausted: {last}")

    def _align(self) -> VisionObservation:
        total = 0.0
        for attempt in range(self.policy.correction_attempts + 1):
            row = self._stable_observation("verify_hover", require_tool=True)
            target, tool = _xy(row.target_xy_mm, "target XY"), _xy(row.tool_xy_mm, "tool XY")
            ex, ey = target[0] - tool[0], target[1] - tool[1]
            error = math.hypot(ex, ey)
            self._event("alignment", error_xy_mm=[ex, ey], norm_mm=error,
                        uncertainty_mm=row.uncertainty_mm)
            if error + row.uncertainty_mm <= self.policy.hover_tolerance_mm:
                return row
            if attempt >= self.policy.correction_attempts:
                break
            step = min(self.policy.correction_step_mm, error)
            dx, dy = ex * step / error, ey * step / error
            if total + step > self.policy.correction_total_mm:
                raise FlowStopped("visual correction exceeds the bounded total travel")
            try:
                self._command("move_relative", {"dx_mm": dx, "dy_mm": dy, "dz_mm": 0.0},
                              f"visual-correction-{attempt + 1}")
            except RecoverableMotion as exc:
                if not exc.receipt.known_no_motion:
                    actual = exc.receipt.evidence.get("actual_delta_mm")
                    if (not isinstance(actual, list) or len(actual) != 3 or
                            not all(isinstance(v, (int, float)) and math.isfinite(v)
                                    for v in actual)):
                        raise FlowStopped("partial visual correction lacks measured travel") from exc
                    total += math.hypot(actual[0], actual[1])
                self._event("correction_retry", attempt=attempt + 1,
                            known_no_motion=exc.receipt.known_no_motion)
                continue
            total += step
        raise FlowStopped("tool did not enter the image-based hover tolerance")

    def _descend(self):
        remaining = self.task.descent_mm
        index = 0
        while remaining > 1e-9:
            index += 1
            step = min(remaining, self.policy.descent_step_mm)
            before = self._stable_observation(f"descent-{index}-before", require_tool=True)
            if before.target_on_table is False:
                raise FlowStopped("target moved before grasp; descent stopped")
            target, tool = _xy(before.target_xy_mm, "target XY"), _xy(before.tool_xy_mm, "tool XY")
            if math.dist(target, tool) + before.uncertainty_mm > self.policy.hover_tolerance_mm:
                raise FlowStopped("descent corridor lost visual alignment")
            self._motion_with_replan("move_relative", {"dx_mm": 0.0, "dy_mm": 0.0,
                                                        "dz_mm": -step},
                                     f"descent-{index}")
            remaining -= step

    def _one_grasp_attempt(self, attempt: int) -> tuple[bool, bool]:
        self._phase(f"grasp_attempt_{attempt}_descend")
        self._descend()
        self._phase(f"grasp_attempt_{attempt}_close")
        # One close command per attempt.  A partial/unknown close is never tightened again.
        try:
            self._command("close_gripper", {"mode": "single_contact_limited"},
                          f"grasp-{attempt}-close")
        except RecoverableMotion as exc:
            raise FlowStopped(f"gripper close needs inspection, not repeated tightening: {exc}") from exc
        closed = self._stable_observation(f"grasp-{attempt}-closed", require_tool=True)
        if closed.target_between_jaws is False:
            return False, False
        self._phase(f"grasp_attempt_{attempt}_trial_lift")
        self._motion_with_replan("lift", {"height_mm": self.task.trial_lift_mm},
                                 f"grasp-{attempt}-trial-lift")
        lifted = self._stable_observation(f"grasp-{attempt}-trial-lift-check",
                                          require_tool=True, require_lift=True)
        return (bool(lifted.target_moves_with_tool is True and
                     lifted.target_lift_mm >= self.task.trial_lift_mm * 0.6), True)

    def _recover_failed_grasp(self, attempt: int, trial_lifted: bool):
        self._phase(f"grasp_attempt_{attempt}_recover")
        if trial_lifted:
            self._motion_with_replan("move_relative", {"dx_mm": 0.0, "dy_mm": 0.0,
                                                        "dz_mm": -self.task.trial_lift_mm},
                                     f"grasp-{attempt}-lower")
        self._motion_with_replan("open_gripper", {"mode": "release_once"},
                                 f"grasp-{attempt}-open")
        self._motion_with_replan("move_absolute", {"z_mm": self.task.hover_z_mm},
                                 f"grasp-{attempt}-retreat")
        scene = self._stable_observation(f"grasp-{attempt}-recovery-check", require_tool=True)
        if scene.target_on_table is not True:
            raise FlowStopped("failed grasp recovery cannot confirm the block on the table")
        self._align()

    def run(self) -> FlowReport:
        try:
            self._phase("locate")
            located = self._stable_observation("locate", require_tool=False)
            target = _xy(located.target_xy_mm, "target XY")
            if not self.task.start_at_hover:
                self._phase("coarse_hover")
                self._motion_with_replan("move_absolute",
                                         {"x_mm": target[0], "y_mm": target[1],
                                          "z_mm": self.task.hover_z_mm}, "coarse-hover")
            else:
                self._event("coarse_hover_skipped", reason="task explicitly starts at verified hover")
            self._phase("visual_align")
            self._align()
            grasped = False
            for attempt in range(1, self.policy.grasp_attempts + 1):
                grasped, trial_lifted = self._one_grasp_attempt(attempt)
                if grasped:
                    break
                if attempt < self.policy.grasp_attempts:
                    self._recover_failed_grasp(attempt, trial_lifted)
            if not grasped:
                raise FlowStopped("trial lift did not visually verify a grasp")
            self._phase("full_lift")
            self._motion_with_replan("lift", {"height_mm": self.task.final_lift_mm},
                                     "full-lift")
            verified = self._stable_observation("full-lift-check", require_tool=True,
                                                require_lift=True)
            if not (verified.target_moves_with_tool is True and
                    verified.target_lift_mm >= self.task.minimum_verified_lift_mm):
                raise FlowStopped("full lift lacks independent image confirmation")
            self.report.status = "success"
            self.report.phase = "complete"
            self.report.message = "pick and lift verified by motion receipts and images"
            self._event("complete", verified_lift_mm=verified.target_lift_mm)
        except FlowStopped as exc:
            self.report.status = "stopped"
            self.report.message = str(exc)
            self._event("stopped", reason=str(exc))
        return self.report
