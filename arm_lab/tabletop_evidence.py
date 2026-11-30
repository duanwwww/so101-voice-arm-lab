"""Pure validation of wrist observations; no camera, robot or model access."""
from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Integral, Real
from typing import Any


def _finite_number(value: Any) -> bool:
    return (isinstance(value, Real) and not isinstance(value, bool)
            and math.isfinite(value))


def _frame_count(value: Any) -> bool:
    return isinstance(value, Integral) and not isinstance(value, bool) and value >= 3


def assess_wrist_evidence(observation: Mapping[str, Any], *,
                          require_roll: bool = False,
                          require_reference: bool = True) -> dict[str, Any]:
    """Require a complete stable reference match before accepting image evidence.

    Acceptance is a visual gate, not independent proof of grasp or lift. Roll
    is the table-grid image angle modulo 90 degrees, not a base-frame yaw.
    """
    reasons: list[str] = []
    if not isinstance(observation, Mapping):
        return {"accepted": False, "reasons": ["observation must be a mapping"]}
    fields = ("visible", "stable") + (("reference_gate_passed",) if require_reference else ())
    for field in fields:
        if observation.get(field) is not True:
            reasons.append(f"{field} must be true")

    observed = observation.get("observed_frames")
    total = observation.get("total_frames")
    if not _frame_count(observed) or not _frame_count(total):
        reasons.append("at least three valid captured frames are required")
    elif observed != total:
        reasons.append("every captured frame must contain a valid observation")

    center = observation.get("median_center_px")
    if (not isinstance(center, (list, tuple)) or len(center) != 2
            or not all(_finite_number(value) and value >= 0 for value in center)):
        reasons.append("median_center_px must contain two finite nonnegative coordinates")
    area = observation.get("median_box_area_px")
    if not _finite_number(area) or area <= 0:
        reasons.append("median_box_area_px must be finite and positive")
    spread = observation.get("maximum_spread_px")
    if not _finite_number(spread) or not 0 <= spread <= 4.0:
        # This is the existing wrist_observe stability bound, independently
        # checked so a contradictory stable=True cannot bypass its meaning.
        reasons.append("maximum_spread_px must be finite and within 0..4 pixels")

    if require_roll:
        roll_frames = observation.get("grid_roll_frames")
        if (not _frame_count(roll_frames) or
                (_frame_count(total) and roll_frames > total)):
            reasons.append("at least three valid grid-roll frames are required")
        angle = observation.get("table_grid_roll_deg")
        if not _finite_number(angle):
            reasons.append("table_grid_roll_deg must be finite")
        elif abs((float(angle) + 45.0) % 90.0 - 45.0) > 5.0:
            reasons.append("grid-roll error modulo 90 degrees exceeds 5 degrees")
        roll_spread = observation.get("grid_roll_spread_deg")
        if not _finite_number(roll_spread) or not 0 <= roll_spread <= 5.0:
            reasons.append("grid_roll_spread_deg must be finite and within 0..5 degrees")

    return {"accepted": not reasons, "reasons": reasons}
