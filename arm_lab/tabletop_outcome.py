"""Pure target and outcome rules; no camera, model service or hardware access."""
from __future__ import annotations

import math
import numpy as np


def _xy(value):
    point = np.asarray(value, dtype=float)
    if point.shape != (2,) or not np.isfinite(point).all():
        raise ValueError("Expected two finite base-frame millimetre coordinates")
    return point


def tool_targets_from_locked_objects(object_waypoints, tool_from_object_xy):
    """Convert original object targets using a qualified, fixed tool offset.

    The offset is valid only for the calibrated grasp orientation. A changed
    orientation requires its own calibrated transform, not a new motion origin.
    """
    offset = _xy(tool_from_object_xy)
    if not object_waypoints:
        raise ValueError("At least one locked object target is required")
    return [(_xy(point) + offset).tolist() for point in object_waypoints]


def evaluate_tabletop_outcome(initial_xy, final_xy, target_xy,
                              initial_uncertainty_mm, final_uncertainty_mm, *,
                              grip_visual_confirmed, independent_lift_verified,
                              release_verified, returned_to_standby):
    initial, final, target = map(_xy, (initial_xy, final_xy, target_xy))
    for value in (initial_uncertainty_mm, final_uncertainty_mm):
        if (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
            raise ValueError("Both observations require finite nonnegative uncertainty")
    actual, expected = final - initial, target - initial
    error = final - target
    # No calibrated covariance model currently justifies cancelling shared bias.
    uncertainty = float(initial_uncertainty_mm + final_uncertainty_mm)
    error_norm = float(np.linalg.norm(error))
    bound = error_norm + uncertainty
    lower_bound = max(0.0, error_norm - uncertainty)
    placement_passed = bound <= 5.0
    placement_status = ("pass" if placement_passed else
                        "fail" if lower_bound > 5.0 else "unconfirmed")
    movement_resolved = (float(np.linalg.norm(actual)) > uncertainty and
                         float(np.dot(actual, expected)) > 0.0)
    evidence = {
        "grip_visual_confirmed": grip_visual_confirmed is True,
        "independent_lift_verified": independent_lift_verified is True,
        "object_displacement_verified": movement_resolved,
        "placement_accuracy_verified": placement_passed,
        "release_verified": release_verified is True,
        "returned_to_standby": returned_to_standby is True,
    }
    missing = [name for name, verified in evidence.items() if not verified]
    verified = not missing
    return {
        "status": ("completed" if verified else
                   "failed" if placement_status == "fail" else "unverified"),
        "task_success_verified": verified,
        "physical_flow_completed": verified,
        "physical_grasp_and_move_verified": (
            evidence["grip_visual_confirmed"] and evidence["independent_lift_verified"]
            and movement_resolved and placement_passed),
        "placement_accuracy_status": placement_status,
        **evidence,
        "unverified_reasons": missing,
        "initial_object_xy_mm": initial.tolist(),
        "expected_delta_mm": expected.tolist(),
        "measured_delta_mm": actual.tolist(),
        "placement_error_mm": error.tolist(),
        "placement_error_norm_mm": error_norm,
        "initial_uncertainty_mm": float(initial_uncertainty_mm),
        "final_uncertainty_mm": float(final_uncertainty_mm),
        "measurement_uncertainty_mm": uncertainty,
        "uncertainty_method": "sum of start and end bounds; no bias cancellation assumed",
        "error_plus_uncertainty_mm": bound,
        "placement_error_lower_bound_mm": lower_bound,
    }
