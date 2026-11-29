"""Pure validation helpers for one current-layout real transfer trial.

DeepSeek may select only the high-level task.  These helpers deliberately keep
camera gates, encoder FK checks, gripper values and retry limits deterministic.
They do not open a camera, serial port or network connection.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Any, Iterable

import cv2
import numpy as np

from .vision import detect


REAL_TRANSFER_PROMPT = """把用户任务翻译成一个严格 JSON，不解释、不输出代码块。
唯一允许的执行计划格式是
{"operation":"pick_transfer_place","object":"blue","delta_mm":{"x":50,"y":0},"place":"table"}。
它表示抓取当前夹口中的唯一蓝块，沿固定底座 +X 平移 50 毫米并放回同一桌面。
不得输出关节角、夹爪刻度、下降量、重试或其他动作；无法精确对应就返回
{"operation":"ask","question":"简短中文问题"}。"""

EXPECTED_PLAN = {
    "operation": "pick_transfer_place",
    "object": "blue",
    "delta_mm": {"x": 50, "y": 0},
    "place": "table",
}


def validate_model_plan(value: Any) -> dict[str, Any]:
    """Accept exactly the one pre-reviewed high-level recipe."""
    if value != EXPECTED_PLAN:
        raise ValueError("DeepSeek did not return the single reviewed real-task recipe")
    return {
        "operation": value["operation"],
        "object": value["object"],
        "delta_mm": dict(value["delta_mm"]),
        "place": value["place"],
    }


@dataclass(frozen=True)
class BlueObservation:
    center_px: tuple[float, float]
    box_xywh: tuple[int, int, int, int]
    box_area_px: int
    truncated: bool


def observe_single_blue(bgr: np.ndarray) -> BlueObservation:
    if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected uint8 BGR frame")
    scene = detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), {}, colors=["blue"])
    objects = scene.get("objects", [])
    if len(objects) != 1:
        raise ValueError(f"Expected exactly one blue candidate, observed {len(objects)}")
    obj = objects[0]
    box = tuple(int(v) for v in obj["box"])
    if len(box) != 4:
        raise ValueError("Invalid blue bounding box")
    x, y, width, height = box
    frame_h, frame_w = bgr.shape[:2]
    truncated = x <= 0 or y <= 0 or x + width >= frame_w or y + height >= frame_h
    center = tuple(float(v) for v in obj["pixel"])
    return BlueObservation(center, box, width * height, truncated)


def stable_reference_gate(observations: Iterable[BlueObservation], reference: BlueObservation,
                          *, center_limit_px: float = 10.0,
                          area_ratio_min: float = 0.70,
                          area_ratio_max: float = 1.35,
                          spread_limit_px: float = 3.0) -> dict[str, Any]:
    rows = list(observations)
    if len(rows) < 3:
        raise ValueError("Camera gate needs at least three fresh observations")
    if reference.truncated or any(row.truncated for row in rows):
        raise ValueError("Blue candidate touches an image boundary")
    centers = np.asarray([row.center_px for row in rows], dtype=float)
    median_center = np.median(centers, axis=0)
    spread = float(np.max(np.linalg.norm(centers - median_center, axis=1)))
    distance = float(np.linalg.norm(median_center - np.asarray(reference.center_px)))
    areas = np.asarray([row.box_area_px for row in rows], dtype=float)
    area = float(np.median(areas))
    ratio = area / reference.box_area_px
    if spread > spread_limit_px:
        raise ValueError(f"Blue candidate is unstable across frames: {spread:.2f}px")
    if distance > center_limit_px:
        raise ValueError(f"Blue candidate left the reviewed reference window: {distance:.2f}px")
    if not area_ratio_min <= ratio <= area_ratio_max:
        raise ValueError(f"Blue candidate area ratio {ratio:.3f} is outside the reviewed range")
    return {
        "frames": len(rows),
        "median_center_px": median_center.tolist(),
        "center_distance_from_reference_px": distance,
        "maximum_frame_spread_px": spread,
        "median_box_area_px": area,
        "area_ratio_to_reference": ratio,
        "reference": asdict(reference),
    }


def encoder_fk_mm(model: Any, raw: dict[str, int], calibration: dict[str, dict[str, int]],
                  joints: Iterable[str]) -> np.ndarray:
    names = tuple(joints)
    if set(raw) != set(names) or set(calibration) != set(names):
        raise ValueError("FK requires all and only the six calibrated joints")
    ticks_per_degree = 4095 / 360
    observation = {}
    for name in names:
        limits = calibration[name]
        low, high = limits["min"], limits["max"]
        value = raw[name]
        if (type(low) is not int or type(high) is not int or type(value) is not int or
                not low < high or not low <= value <= high):
            raise ValueError("Invalid calibrated raw position")
        observation[f"{name}.pos"] = (
            100 * (value - low) / (high - low) if name == "gripper" else
            (value - (low + high) / 2) / ticks_per_degree
        )
    xyz = np.asarray(model.fk(model.from_observation(observation)), dtype=float) * 1000
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        raise ValueError("Model returned invalid FK")
    return xyz


def bounded_vertical_request(error_mm: float, *, tolerance_mm: float = 2.5,
                             minimum_command_mm: float = 3.0,
                             maximum_command_mm: float = 8.0) -> float | None:
    """Return one downward residual command or None when already near baseline.

    Positive error means the tool is below its pre-grasp baseline.  The fixed
    pipeline never corrects upward from that condition because the object may
    already be pressing on the table.
    """
    values = (error_mm, tolerance_mm, minimum_command_mm, maximum_command_mm)
    if not all(type(value) in (int, float) and math.isfinite(value) for value in values):
        raise ValueError("Vertical correction values must be finite numbers")
    if not 0 < tolerance_mm <= minimum_command_mm <= maximum_command_mm:
        raise ValueError("Invalid vertical correction bounds")
    if error_mm > tolerance_mm:
        raise ValueError("Tool is below the recorded pre-grasp baseline")
    if abs(error_mm) <= tolerance_mm:
        return None
    # Only downward residuals reach this branch.  A minimum 3 mm request is
    # intentional: 1 mm stop-and-settle moves were swallowed by static friction.
    return -min(max(abs(error_mm), minimum_command_mm), maximum_command_mm)


def bounded_upward_request(error_mm: float, *, tolerance_mm: float = 2.5,
                           minimum_command_mm: float = 3.0,
                           maximum_command_mm: float = 8.0) -> float | None:
    """Return one bounded upward recovery command.

    ``error_mm`` is the recorded transport height minus the current encoder-FK
    height.  Recovery never commands downward motion: a negative error beyond
    tolerance means the arm is already higher than the reviewed transport
    plane and therefore stops the autonomous run.
    """
    values = (error_mm, tolerance_mm, minimum_command_mm, maximum_command_mm)
    if not all(type(value) in (int, float) and math.isfinite(value) for value in values):
        raise ValueError("Vertical recovery values must be finite numbers")
    if not 0 < tolerance_mm <= minimum_command_mm <= maximum_command_mm:
        raise ValueError("Invalid upward recovery bounds")
    if error_mm < -tolerance_mm:
        raise ValueError("Tool is above the recorded transport height")
    if abs(error_mm) <= tolerance_mm:
        return None
    return min(max(error_mm, minimum_command_mm), maximum_command_mm)
