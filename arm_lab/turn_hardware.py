"""Turn-flow adapter for the existing course bridge, never a servo controller.

Motion receipts report encoder FK, not externally measured tool position.
An unknown receipt is never retried. Closing/opening each have unique receipts.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

from .real_transfer_once import encoder_fk_mm

JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll', 'gripper')


def all_held(actual):
    torque = actual.get('torque', {})
    return set(torque) == set(JOINTS) and all(type(v) is int and v == 1 for v in torque.values())


class CourseMotion:
    def __init__(self, bridge, arm, *, max_close_raw=90,
                 event: Callable | None = None, clearance: Callable | None = None,
                 strict_waypoint_checks=False):
        self.bridge, self.arm = bridge, arm
        self.max_close_raw = max_close_raw
        self.event = event or (lambda *args, **kwargs: None)
        self.clearance = clearance
        self.last = None
        self.unknown = False
        self.grip_confirmed = False
        self.strict_waypoint_checks = bool(strict_waypoint_checks)

    def _request(self, operation, **payload):
        if self.unknown or self.bridge.response_unknown:
            self.unknown = True
            raise RuntimeError('Unknown receipt; no further session requests')
        try:
            return self.bridge.request(operation, **payload)
        except Exception:
            if self.bridge.response_unknown:
                self.unknown = True
            raise

    def _convert(self, raw, outcome="completed"):
        self.last = raw
        if outcome == "unknown":
            pass
        elif raw.get("fault"):
            outcome = "fault"
        elif raw.get("state") == "PAUSED_HOLD":
            outcome = "paused_known"
        return {"outcome": outcome, "xyz_mm": encoder_fk_mm(
                    self.arm, raw['actual']['raw'], raw['calibration_raw'], JOINTS).tolist(),
                "held": bool(raw.get('armed')) and all_held(raw['actual']),
                "grip_contact": self.grip_confirmed,
                "gripper_goal_raw": raw.get("gripper_goal_raw"),
                "state": raw["state"], "fault": raw.get("fault"),
                "endpoint_evidence": raw.get('last_endpoint_evidence'),
                "pause_reason": raw.get('pause_reason'),
                "raw": raw}

    def state(self):
        if self.unknown:
            raise RuntimeError("Motion result unknown; this session cannot issue new requests")
        return self._convert(self._request("observe"))

    def adopt(self, open_raw):
        before = self.state()["raw"]
        actual = before["actual"]
        if before.get("fault") or before.get("active"):
            raise RuntimeError("Cannot adopt an active/faulted session")
        if not all_held(actual):
            raise RuntimeError("This entry requires the existing enabled hold; no automatic enable")
        result = self._request("adopt_hold", expected_goals=actual["goal_raw"],
                                     open_raw=open_raw)
        return self._convert(result)

    def _operation(self, operation, command_id, **payload):
        if self.unknown:
            raise RuntimeError("Unknown result is not repeatable")
        self.event("motion_request", command_id=command_id, operation=operation, payload=payload)
        try:
            raw = self._request(operation, request_id=command_id, **payload)
            deadline = time.monotonic() + 90
            while raw.get("active") is not None and not raw.get("fault"):
                if time.monotonic() > deadline:
                    # Known bridge state may still be executing; don't resend or
                    # pretend the last observed position is its final position.
                    self.unknown = True
                    return self._convert(raw, "unknown")
                time.sleep(.25)
                raw = self._request("observe")
            result = self._convert(raw)
            self.event("motion_receipt", command_id=command_id, result=result)
            return result
        except Exception:
            if self.bridge.response_unknown:
                self.unknown = True
            raise

    def move_relative(self, dx, dy, dz, command_id):
        if self.clearance is None or not self.clearance(dx, dy, dz):
            raise RuntimeError("No current reviewed clearance evidence for this movement")
        diagnostic = ({'strict_endpoint_mm': 5., 'strict_horizontal_z_mm': 3.}
                      if self.strict_waypoint_checks else {})
        return self._operation("move_relative", command_id,
                               dx_mm=float(dx), dy_mm=float(dy), dz_mm=float(dz),
                               path_reviewed=True, visual_clearance_verified=dz < 0,
                               compensate_static_error=True, **diagnostic)

    def resume_known_hold(self):
        if self.unknown:
            raise RuntimeError('Unknown result cannot resume')
        raw = self._request("resume_known_hold")
        result = self._convert(raw)
        self.event("same_session_resume", result=result)
        return result

    def close_once(self, command_id):
        result = self._operation("close_gripper", command_id, max_raw=self.max_close_raw)
        # Contact only; TurnFlow must additionally require camera evidence.
        self.grip_confirmed = result["state"] == "GRIP_HOLD"
        result["grip_contact"] = self.grip_confirmed
        return result

    def open_once(self, command_id, supported_object=True):
        result = self._operation("open_gripper", command_id, supported_object=supported_object)
        if result["state"] == "OPEN_HOLD":
            self.grip_confirmed = False
            result["grip_contact"] = False
        return result

    def rotation(self):
        # encoder_fk_mm updates the course kinematic scratch state.
        if self.last is None:
            self.state()
        encoder_fk_mm(self.arm, self.last['actual']['raw'], self.last['calibration_raw'], JOINTS)
        return np.asarray(self.arm.kin_data.site_xmat[self.arm.site]).reshape(3, 3).tolist()
