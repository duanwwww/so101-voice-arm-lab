"""Turn-based pick/place policy; all devices are injected adapters.

This module opens no serial port, camera or model.  Targets are anchored to the
freshly located block once per turn.  Known soft holds are recovered in the same
session; an uncertain physical outcome is never replayed.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import time
from typing import Any


class TurnStopped(RuntimeError):
    pass


def _finite(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _vector(value: Any, length: int, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length or not all(map(_finite, value)):
        raise TurnStopped(f"Invalid {name}")
    return [float(item) for item in value]


@dataclass(frozen=True)
class TurnConfig:
    grasp_z_mm: float
    grasp_height_provenance: str = ""
    tool_offset_xy_mm: tuple[float, float] = (0.0, 0.0)
    hover_height_mm: float = 15.0
    transport_height_mm: float = 12.0
    tolerance_mm: float = 3.0
    max_horizontal_step_mm: float = 50.0
    max_vertical_step_mm: float = 8.0
    min_correction_mm: float = 3.0
    max_corrections: int = 3
    soft_retries: int = 2
    maximum_localization_uncertainty_mm: float = 5.0
    final_object_tolerance_mm: float = 5.0
    object_drift_limit_mm: float = 3.0
    maximum_commands: int = 128

    def __post_init__(self):
        if not _finite(self.grasp_z_mm):
            raise ValueError("grasp_z_mm must be a calibrated finite height")
        if (not isinstance(self.grasp_height_provenance, str) or
                not self.grasp_height_provenance.strip()):
            raise ValueError("grasp_height_provenance must identify the calibrated tool-height reference")
        _vector(self.tool_offset_xy_mm, 2, "tool offset")
        for name in ("hover_height_mm", "transport_height_mm", "tolerance_mm",
                     "max_horizontal_step_mm", "max_vertical_step_mm", "min_correction_mm",
                     "maximum_localization_uncertainty_mm", "final_object_tolerance_mm", "object_drift_limit_mm"):
            if not _finite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive and finite")
        if not (self.tolerance_mm <= self.min_correction_mm <= self.max_vertical_step_mm <= 8
                and self.min_correction_mm <= self.max_horizontal_step_mm <= 50):
            raise ValueError("Invalid motion bounds")
        if self.transport_height_mm <= self.tolerance_mm or self.hover_height_mm < self.transport_height_mm:
            raise ValueError("Hover and transport heights must exceed motion tolerance")
        for name in ("max_corrections", "soft_retries", "maximum_commands"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")


class TurnFlow:
    """One complete task per run, with an idle physical scene between turns.

    Motion methods return dictionaries containing ``outcome`` (completed,
    paused_known, unknown or fault).  ``state()`` returns ``xyz_mm``, ``held``,
    ``gripper_goal_raw``, ``state`` and ``fault``.  ``held`` means confirmed arm
    torque/position hold, not proof that the block was grasped.

    ``vision.locate()`` provides fresh, calibrated resting-object XY.  The
    optional ``support_ok(expected_xy)`` distinguishes the pre-opening support
    check from ``placement_ok(expected_xy)`` after release.  For adapters with
    only placement_ok, it is called at both points and must handle both phases.
    ``grip_ok()`` confirms a block between jaws, not independent lift height.
    Optional ``lift_ok()`` supplies independent physical lift evidence.
    """

    def __init__(self, motion, vision, config, journal_callback=None):
        self.motion, self.vision = motion, vision
        if isinstance(config, dict):
            allowed = {item.name for item in fields(TurnConfig)}
            config = TurnConfig(**{key: value for key, value in config.items() if key in allowed})
        if not isinstance(config, TurnConfig):
            raise TypeError("config must be a TurnConfig or dict")
        self.config = config
        self.journal_callback = journal_callback
        self._results: dict[str, tuple[str, dict]] = {}
        self._running = False

    def _event(self, kind, **data):
        event = {"monotonic_s": time.monotonic(), "phase": self.report["phase"],
                 "kind": kind, **deepcopy(data)}
        self.report["events"].append(event)
        if self.journal_callback is not None:
            self.journal_callback(deepcopy(event))

    def _phase(self, phase):
        self.report["phase"] = phase
        self._event("phase")

    def _state(self):
        state = self.motion.state()
        if not isinstance(state, dict) or state.get("fault"):
            raise TurnStopped(f"Hardware state fault: {state}")
        if state.get("held") is not True:
            raise TurnStopped("Six-axis hold is not confirmed")
        state = deepcopy(state)
        state["xyz_mm"] = _vector(state.get("xyz_mm"), 3, "encoder FK")
        if type(state.get("gripper_goal_raw")) is not int:
            raise TurnStopped("Invalid gripper goal readback")
        if self.grip_goal is not None and state["gripper_goal_raw"] != self.grip_goal:
            raise TurnStopped("Gripper goal changed while carrying object")
        return state

    def _locate(self):
        value = self.vision.locate()
        if not isinstance(value, dict):
            raise TurnStopped("Invalid target observation")
        xy = _vector(value.get("object_xy_mm"), 2, "object position")
        uncertainty = value.get("uncertainty_mm")
        if not _finite(uncertainty) or not 0 <= uncertainty <= self.config.maximum_localization_uncertainty_mm:
            raise TurnStopped("Object localization uncertainty exceeds configured limit")
        if value.get("object_count", 1) != 1:
            raise TurnStopped("Target must be a unique blue block")
        if value.get("target_on_table") is not True:
            raise TurnStopped("Target-on-table evidence is required")
        self._event("target_observation", observation=value)
        return xy

    def _grip_check(self):
        if self.vision.grip_ok() is not True:
            raise TurnStopped("Wrist observation no longer verifies the held block")

    def _identifier(self, label):
        self.command_count += 1
        if self.command_count > self.config.maximum_commands:
            raise TurnStopped("Turn command budget exhausted")
        return f"{self.task_id}:{self.command_count:03d}:{label}"

    def _receipt(self, receipt, *, allow_soft):
        if not isinstance(receipt, dict):
            raise TurnStopped("Motion outcome unknown; no resend")
        self._event("motion_receipt", receipt=receipt)
        outcome = receipt.get("outcome")
        if outcome in ("unknown", "fault") or receipt.get("fault"):
            raise TurnStopped(f"Motion {outcome or 'fault'}; no resend")
        if outcome == "paused_known":
            if not allow_soft:
                raise TurnStopped("Gripper outcome paused; no repeated closing/opening")
            state = self._state()
            if state.get("state") != "PAUSED_HOLD":
                raise TurnStopped("Soft-stop receipt does not match a known paused hold")
            if self.soft_recoveries >= self.config.soft_retries:
                raise TurnStopped("Soft-recovery budget exhausted")
            if self.grip_goal is not None:
                self._grip_check()
            self.soft_recoveries += 1
            recovery = self.motion.resume_known_hold()
            self._event("resume_known_hold", attempt=self.soft_recoveries, receipt=recovery)
            if (not isinstance(recovery, dict) or recovery.get("fault") or
                    recovery.get("outcome") in {"unknown", "fault"}):
                raise TurnStopped("Known-hold resume result is unknown; no further motion")
            state = self._state()
            if state.get("state") == "PAUSED_HOLD":
                raise TurnStopped("Known hold did not resume")
            return state
        if outcome != "completed":
            raise TurnStopped(f"Unhandled motion outcome {outcome!r}; no resend")
        state = self._state()
        # Contact belongs to the completed close receipt.  A later generic
        # state snapshot only proves torque/position hold and must not erase or
        # invent that evidence.
        if "grip_contact" in receipt:
            state["grip_contact"] = receipt["grip_contact"]
        return state

    def _move(self, delta, label):
        before = self._state()
        identifier = self._identifier(label)
        self._event("motion_request", command_id=identifier, delta_mm=delta,
                    before_fk_mm=before["xyz_mm"])
        try:
            receipt = self.motion.move_relative(*delta, command_id=identifier)
        except Exception as exc:
            raise TurnStopped(f"Motion result unknown: {exc}; no resend") from exc
        return self._receipt(receipt, allow_soft=True)

    def _reach_z(self, target, label, *, carrying):
        start = self._state()["xyz_mm"]
        initial_gap = abs(target - start[2])
        budget = math.ceil(initial_gap / self.config.max_vertical_step_mm) + self.config.max_corrections
        previous_error = None
        for attempt in range(budget + 1):
            state = self._state()
            current = state["xyz_mm"]
            error = target - current[2]
            self._event("z_residual", label=label, target_z_mm=target, current_fk_mm=current,
                        error_mm=error, attempt=attempt)
            if abs(error) <= self.config.tolerance_mm:
                return state
            if attempt == budget:
                raise TurnStopped(f"{label}: vertical correction budget exhausted")
            # If a previous command crossed the target beyond tolerance, do
            # not oscillate against a table or alternate up/down indefinitely.
            if previous_error is not None and error * previous_error < 0:
                raise TurnStopped(f"{label}: vertical target was overshot")
            if previous_error is not None and abs(error) >= abs(previous_error) - .2:
                raise TurnStopped(f"{label}: vertical residual did not improve")
            previous_error = error
            if carrying:
                self._grip_check()
            command = math.copysign(min(self.config.max_vertical_step_mm,
                                        max(abs(error), self.config.min_correction_mm)), error)
            self._move([0.0, 0.0, command], label)
        raise TurnStopped(f"{label}: unreachable correction exit")

    def _reach_xy(self, target, target_z, label, *, carrying):
        start = self._state()["xyz_mm"]
        gap = math.dist(start[:2], target)
        budget = math.ceil(gap / self.config.max_horizontal_step_mm) + self.config.max_corrections
        previous_error = None
        for attempt in range(budget + 1):
            # Every horizontal chunk restores height first.  Vertical motion
            # can change XY; read again afterwards, keeping the same target.
            self._reach_z(target_z, f"{label}-height", carrying=carrying)
            state = self._state()
            current = state["xyz_mm"]
            delta = [target[i] - current[i] for i in (0, 1)]
            error = math.hypot(*delta)
            self._event("xy_residual", label=label, target_xy_mm=target, current_fk_mm=current,
                        error_mm=error, attempt=attempt)
            if error <= self.config.tolerance_mm:
                if carrying:
                    self._grip_check()
                return state
            if attempt == budget:
                raise TurnStopped(f"{label}: horizontal correction budget exhausted")
            if previous_error is not None and error >= previous_error - .2:
                raise TurnStopped(f"{label}: horizontal residual did not improve")
            previous_error = error
            if carrying:
                self._grip_check()
            # Keep the successful recipe's complete segment/residual request.
            # The course bridge already interpolates about 5 mm IK waypoints;
            # adding an outer 8 mm cap unnecessarily creates small dead-band moves.
            cap = self.config.max_horizontal_step_mm
            step = min(cap, max(error, self.config.min_correction_mm))
            self._move([delta[0] * step / error, delta[1] * step / error, 0.0], label)
        raise TurnStopped(f"{label}: unreachable correction exit")

    def _check_plan(self, plan):
        if not isinstance(plan, dict) or (plan.get("operation"), plan.get("object"), plan.get("frame"), plan.get("place")) != (
                "pick_transfer_place", "blue", "robot_base", "table"):
            raise TurnStopped("Flow requires a normalized blue pick/transfer/place task")
        moves = plan.get("moves")
        if not isinstance(moves, list) or not 1 <= len(moves) <= 4:
            raise TurnStopped("Task requires one to four ordered moves")
        result = []
        for move in moves:
            if not isinstance(move, dict) or set(move) != {"dx_mm", "dy_mm"}:
                raise TurnStopped("Move must contain only normalized dx_mm and dy_mm")
            delta = _vector([move["dx_mm"], move["dy_mm"]], 2, "plan delta")
            if not 0 < math.hypot(*delta) <= 50 or (delta[0] != 0 and delta[1] != 0):
                raise TurnStopped("Each task segment must be one axis and <=50 mm")
            result.append(delta)
        if sum(math.hypot(*delta) for delta in result) > 100:
            raise TurnStopped("Task cumulative path exceeds 100 mm")
        return result

    def run(self, task_id, normalized_plan):
        if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 80:
            raise ValueError("A nonempty task_id of at most 80 characters is required")
        digest = hashlib.sha256(json.dumps(normalized_plan, sort_keys=True, allow_nan=False).encode()).hexdigest()
        if task_id in self._results:
            old_digest, result = self._results[task_id]
            if old_digest != digest:
                raise ValueError("task_id already identifies a different task")
            return deepcopy(result)
        if self._running:
            raise RuntimeError("Turn already running; new speech tasks are not queued")
        self._running = True
        self.task_id, self.grip_goal = task_id, None
        self.command_count, self.soft_recoveries = 0, 0
        self.report = {"task_id": task_id, "status": "running", "phase": "created",
                       "plan": deepcopy(normalized_plan), "config": asdict(self.config), "events": [],
                       "physical_lift_independently_verified": False}
        try:
            moves = self._check_plan(normalized_plan)
            self._phase("locate")
            origin = self._locate()
            initial = self._state()
            if initial.get("state") in {"GRIP_HOLD", "LIFTED_HOLD", "PAUSED_HOLD"}:
                raise TurnStopped("New turn requires an idle empty/open known hold")
            offset = list(self.config.tool_offset_xy_mm)
            grasp_xy = [origin[i] + offset[i] for i in (0, 1)]
            target = list(origin)
            targets = []
            for delta in moves:
                target = [target[i] + delta[i] for i in (0, 1)]
                targets.append(list(target))
            self.report.update(object_start_xy_mm=origin, object_waypoints_xy_mm=targets,
                               expected_object_final_xy_mm=targets[-1])
            self._event("targets_locked", object_start_xy_mm=origin, object_targets_xy_mm=targets)

            self._phase("approach")
            hover_z = self.config.grasp_z_mm + self.config.hover_height_mm
            safe_z = max(hover_z, initial["xyz_mm"][2])
            self._reach_z(safe_z, "raise-before-approach", carrying=False)
            self._reach_xy(grasp_xy, safe_z, "approach-xy", carrying=False)
            fresh = self._locate()
            if math.dist(fresh, origin) > self.config.object_drift_limit_mm:
                raise TurnStopped("Block moved after the turn target was locked")
            self._phase("descend")
            self._reach_z(self.config.grasp_z_mm, "grasp-descent", carrying=False)
            # Height changes can shift XY.  Do not slide against a resting
            # object: stop instead of attempting a low-height lateral fix.
            state = self._state()
            if math.dist(state["xyz_mm"][:2], grasp_xy) > self.config.tolerance_mm:
                raise TurnStopped("Low-height grasp alignment left tolerance")
            fresh = self._locate()
            if math.dist(fresh, origin) > self.config.object_drift_limit_mm:
                raise TurnStopped("Block moved before gripper closing")
            self._phase("close_once")
            receipt = self.motion.close_once(self._identifier("close"))
            closed = self._receipt(receipt, allow_soft=False)
            if closed.get("state") != "GRIP_HOLD" or closed.get("grip_contact") is not True:
                raise TurnStopped("Closing did not establish GRIP_HOLD contact evidence")
            self.grip_goal = closed["gripper_goal_raw"]
            self._grip_check()

            self._phase("lift")
            before_lift = closed["xyz_mm"]
            transport_z = self.config.grasp_z_mm + self.config.transport_height_mm
            lifted = self._reach_z(transport_z, "transport-lift", carrying=True)
            self._grip_check()
            self.report["lift_encoder_fk_delta_mm"] = [lifted["xyz_mm"][i] - before_lift[i] for i in range(3)]
            if hasattr(self.vision, "lift_ok"):
                lift_evidence = self.vision.lift_ok()
                self._event("independent_lift_evidence", result=lift_evidence)
                if lift_evidence is not True:
                    raise TurnStopped("Independent lift verification failed")
                self.report["physical_lift_independently_verified"] = True
            else:
                self._event("lift_evidence", method="encoder_fk_and_wrist_grip_proxy",
                            independent_height_measurement=False)

            for index, object_target in enumerate(targets, 1):
                self._phase(f"transfer_{index}")
                tool_target = [object_target[i] + offset[i] for i in (0, 1)]
                reached = self._reach_xy(tool_target, transport_z, f"segment-{index}", carrying=True)
                self._event("segment_complete", index=index, object_target_xy_mm=object_target,
                            actual_tool_fk_mm=reached["xyz_mm"])

            self._phase("place")
            lowered = self._reach_z(self.config.grasp_z_mm, "place-descent", carrying=True)
            support_fn = getattr(self.vision, "support_ok", self.vision.placement_ok)
            support = support_fn(targets[-1])
            self._event("support_evidence", result=support, encoder_fk_mm=lowered["xyz_mm"])
            if not isinstance(support, dict) or support.get("pass") is not True:
                raise TurnStopped("Support evidence did not pass; gripper kept closed")
            self._phase("open_once")
            self.grip_goal = None  # Expected release is the only allowed change.
            opened = self._receipt(self.motion.open_once(self._identifier("open"), supported_object=True),
                                   allow_soft=False)
            if opened.get("state") != "OPEN_HOLD":
                raise TurnStopped("Release did not settle in OPEN_HOLD")
            self._phase("retreat")
            self._reach_z(hover_z, "empty-retreat", carrying=False)
            self._phase("verify_final")
            placement = self.vision.placement_ok(targets[-1])
            self._event("placement_evidence", result=placement)
            if not isinstance(placement, dict) or placement.get("pass") is not True:
                raise TurnStopped("Final object placement not confirmed")
            object_final = _vector(placement.get("object_xy_mm"), 2, "final object position")
            final_uncertainty = placement.get("uncertainty_mm")
            if (not _finite(final_uncertainty) or final_uncertainty < 0 or
                    math.dist(object_final, targets[-1]) + final_uncertainty > self.config.final_object_tolerance_mm):
                raise TurnStopped("Measured placement error plus uncertainty exceeds tolerance")
            final = self._state()
            verified = self.report['physical_lift_independently_verified']
            self.report.update(status="success" if verified else "unverified", phase="complete", final_state=final,
                               message=("Placement and independent lift evidence passed" if verified else
                                        "Placement observed; independent lift evidence is missing"),
                               object_final_xy_mm=object_final,
                               object_actual_delta_mm=[object_final[i] - origin[i] for i in (0, 1)],
                               object_error_mm=math.dist(object_final, targets[-1]),
                               placement_evidence=deepcopy(placement))
            self._event("complete")
        except Exception as exc:
            self.report.update(status="stopped", message=f"{type(exc).__name__}: {exc}")
            # No finally action moves the robot, re-closes the gripper or
            # releases torque.  The adapter retains its last confirmed hold.
            self._event("stopped", reason=self.report["message"])
        finally:
            self.report.update(command_count=self.command_count, soft_recoveries=self.soft_recoveries)
            self._results[task_id] = (digest, deepcopy(self.report))
            self._running = False
        return deepcopy(self.report)
