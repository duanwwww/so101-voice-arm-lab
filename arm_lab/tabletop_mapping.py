"""Current-layout blue-block localization on the ruled tabletop.

This module does not open a camera, serial port, or model connection.  It maps
three or more already captured fixed-camera frames in two explicit stages:

1. re-register every frame to the ruled paper and locate the unobstructed blue
   block's bright top face in paper-local millimetres;
2. apply a separately recorded local paper-to-robot-base transform.

The calibration is deliberately local.  Moving the fixed camera, paper, or
robot base invalidates it.  A gripper-obscured block is also rejected: the
top-face calibration must not be fed a colour-mask centroid or bounding-box
centre whose parallax differs from the feature used during calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Iterable

import cv2
import numpy as np

from arm_lab.real_transfer_once import BlueObservation, observe_single_blue
from scripts.evaluate_grid_block import register_paper, top_center
from scripts.evaluate_grid_plane import project


class TabletopMappingError(ValueError):
    """Fresh image evidence cannot support the current-layout mapping."""


def _finite(value: Any, shape: tuple[int, ...], name: str) -> np.ndarray:
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise TabletopMappingError(f"{name} must be finite with shape {shape}")
    return result


def _positive(value: Any, name: str, *, allow_zero: bool = False) -> float:
    if type(value) not in (int, float) or not np.isfinite(value):
        raise TabletopMappingError(f"{name} must be finite")
    result = float(value)
    if result < 0 if allow_zero else result <= 0:
        raise TabletopMappingError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")
    return result


def _bounded_number(value: Any, name: str, minimum: float, maximum: float) -> float:
    if type(value) not in (int, float) or not np.isfinite(value):
        raise TabletopMappingError(f"{name} must be finite")
    result = float(value)
    if not minimum <= result <= maximum:
        raise TabletopMappingError(f"{name} must be in [{minimum}, {maximum}]")
    return result


def _read_json(path: Path, name: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise TabletopMappingError(f"Could not read {name}: {path}") from exc
    if not isinstance(value, dict):
        raise TabletopMappingError(f"{name} must contain a JSON object")
    return value


def _resolve(config_path: Path, value: Any, name: str) -> Path:
    if not isinstance(value, str) or not value.strip():
        raise TabletopMappingError(f"{name} path is required")
    path = Path(value)
    if not path.is_absolute():
        path = config_path.parent / path
    return path.resolve()


@dataclass(frozen=True)
class TabletopMappingConfig:
    reference_image: Path
    plane_result: dict[str, Any]
    block_result: dict[str, Any]
    base_from_paper: np.ndarray
    paper_anchor_mm: np.ndarray | None
    base_anchor_mm: np.ndarray | None
    uncertainty_mm: float
    object_height_mm: float
    minimum_hull_margin_mm: float
    maximum_registered_spread_px: float
    fixed_layout_id: str


class TabletopMapper:
    """Map fresh unobstructed blue-block frames to paper and local base XY."""

    def __init__(self, config: TabletopMappingConfig, *,
                 observer: Callable[[np.ndarray], BlueObservation] = observe_single_blue,
                 paper_registrar: Callable = register_paper,
                 top_locator: Callable = top_center):
        if not isinstance(config, TabletopMappingConfig):
            raise TypeError("config must be TabletopMappingConfig")
        self.config = config
        self.observer = observer
        self.paper_registrar = paper_registrar
        self.top_locator = top_locator
        self.reference = cv2.imread(str(config.reference_image), cv2.IMREAD_GRAYSCALE)
        if self.reference is None:
            raise TabletopMappingError(f"Could not load reference image: {config.reference_image}")
        self.reference_to_grid = _finite(config.plane_result.get("pixel_to_grid"), (3, 3),
                                         "plane pixel_to_grid")
        if abs(np.linalg.det(self.reference_to_grid)) < 1e-12:
            raise TabletopMappingError("plane pixel_to_grid is singular")
        self.top_reference_to_paper = _finite(
            config.block_result.get("registered_top_pixel_to_paper_local_mm"), (3, 3),
            "block top homography")
        if abs(np.linalg.det(self.top_reference_to_paper)) < 1e-12:
            raise TabletopMappingError("block top homography is singular")
        targets = config.block_result.get("nominal_target_xy_mm")
        if not isinstance(targets, dict) or any(name not in targets for name in "ABCD"):
            raise TabletopMappingError("block result needs A-D calibration targets")
        points = np.float32([_finite(targets[name], (2,), f"target {name}") for name in "ABCD"])
        self.valid_hull = cv2.convexHull(points)
        if len(self.valid_hull) < 3 or abs(cv2.contourArea(self.valid_hull)) < 1:
            raise TabletopMappingError("A-D calibration footprint is degenerate")

    @classmethod
    def from_json(cls, path: str | Path, **kwargs) -> "TabletopMapper":
        config_path = Path(path).resolve()
        raw = _read_json(config_path, "tabletop mapping config")
        if raw.get("schema_version") != 1:
            raise TabletopMappingError("Unsupported tabletop mapping schema")
        reference = _resolve(config_path, raw.get("reference_image"), "reference_image")
        plane = _read_json(_resolve(config_path, raw.get("plane_result"), "plane_result"),
                           "plane_result")
        block = _read_json(_resolve(config_path, raw.get("block_result"), "block_result"),
                           "block_result")
        matrix = _finite(raw.get("base_from_paper"), (2, 2), "base_from_paper")
        if abs(np.linalg.det(matrix)) < 1e-6 or np.linalg.cond(matrix) > 10:
            raise TabletopMappingError("base_from_paper is singular or ill-conditioned")
        paper_anchor = raw.get("paper_anchor_mm")
        base_anchor = raw.get("base_anchor_mm")
        if (paper_anchor is None) != (base_anchor is None):
            raise TabletopMappingError("paper and base anchors must either both be present or both be absent")
        paper_anchor_array = None if paper_anchor is None else _finite(
            paper_anchor, (2,), "paper_anchor_mm")
        base_anchor_array = None if base_anchor is None else _finite(
            base_anchor, (2,), "base_anchor_mm")
        layout_id = raw.get("fixed_layout_id")
        if not isinstance(layout_id, str) or not layout_id.strip():
            raise TabletopMappingError("fixed_layout_id is required")
        config = TabletopMappingConfig(
            reference_image=reference,
            plane_result=plane,
            block_result=block,
            base_from_paper=matrix,
            paper_anchor_mm=paper_anchor_array,
            base_anchor_mm=base_anchor_array,
            uncertainty_mm=_positive(raw.get("uncertainty_mm"), "uncertainty_mm"),
            object_height_mm=_positive(raw.get("object_height_mm"), "object_height_mm"),
            # This layout's ruled-paper registration is verified beyond the
            # asymmetric A-D block-height hull (notably its missing upper-left
            # corner).  Keep extrapolation explicit and bounded rather than
            # accepting an arbitrary point elsewhere on the table.
            minimum_hull_margin_mm=_bounded_number(
                raw.get("minimum_hull_margin_mm", 0.),
                "minimum_hull_margin_mm", -200.0, 50.0),
            maximum_registered_spread_px=_positive(raw.get("maximum_registered_spread_px", 3.),
                                                   "maximum_registered_spread_px"),
            fixed_layout_id=layout_id.strip(),
        )
        return cls(config, **kwargs)

    @property
    def anchored(self) -> bool:
        return self.config.paper_anchor_mm is not None and self.config.base_anchor_mm is not None

    def paper_to_base(self, paper_xy_mm: Iterable[float]) -> np.ndarray:
        if not self.anchored:
            raise TabletopMappingError("The tabletop mapping has no fresh paper/base anchor")
        point = _finite(paper_xy_mm, (2,), "paper_xy_mm")
        return (self.config.base_anchor_mm + self.config.base_from_paper @
                (point - self.config.paper_anchor_mm))

    def _one(self, frame: np.ndarray) -> dict[str, Any]:
        if (not isinstance(frame, np.ndarray) or frame.dtype != np.uint8 or
                frame.ndim != 3 or frame.shape[2] != 3):
            raise TabletopMappingError("Each frame must be a uint8 BGR image")
        try:
            observation = self.observer(frame)
        except Exception as exc:
            raise TabletopMappingError(f"Expected exactly one blue block: {exc}") from exc
        if observation.truncated:
            raise TabletopMappingError("Blue block touches the image boundary")
        box = tuple(int(value) for value in observation.box_xywh)
        try:
            top_px, _ = self.top_locator(frame, box)
            current_to_grid, registration = self.paper_registrar(
                self.reference, frame, self.config.plane_result, box)
        except Exception as exc:
            raise TabletopMappingError(f"Top-face or paper registration failed: {exc}") from exc
        current_to_grid = _finite(current_to_grid, (3, 3), "current paper registration")
        if abs(np.linalg.det(current_to_grid)) < 1e-12:
            raise TabletopMappingError("Current paper registration is singular")
        registered = project([_finite(top_px, (2,), "top center")],
                             np.linalg.inv(self.reference_to_grid) @ current_to_grid)[0]
        paper = project([registered], self.top_reference_to_paper)[0]
        signed_margin = float(cv2.pointPolygonTest(self.valid_hull,
                                                   tuple(float(x) for x in paper), True))
        if signed_margin < self.config.minimum_hull_margin_mm:
            raise TabletopMappingError(
                f"Blue block lies outside the calibrated A-D footprint (margin {signed_margin:.2f} mm)")
        x, y, width, height = box
        return {
            "box_xywh": list(box),
            "bbox_center_px": [x + width / 2., y + height / 2.],
            "top_center_px": np.asarray(top_px, dtype=float).tolist(),
            "registered_top_center_px": registered.tolist(),
            "paper_xy_mm": paper.tolist(),
            "paper_registration": registration,
            "calibration_hull_margin_mm": signed_margin,
        }

    def locate_paper_frames(self, frames: Iterable[np.ndarray]) -> dict[str, Any]:
        rows = []
        rejected = []
        for frame in frames:
            try:
                rows.append(self._one(frame))
            except TabletopMappingError as exc:
                rejected.append(str(exc))
        if len(rows) < 3:
            detail = rejected[-1] if rejected else "no frames were supplied"
            raise TabletopMappingError(
                "At least three fresh valid fixed-camera frames are required; "
                f"accepted {len(rows)}, rejected {len(rejected)} ({detail})")
        registered = np.asarray([row["registered_top_center_px"] for row in rows], dtype=float)
        paper = np.asarray([row["paper_xy_mm"] for row in rows], dtype=float)
        raw_top = np.asarray([row["top_center_px"] for row in rows], dtype=float)
        boxes = np.asarray([row["bbox_center_px"] for row in rows], dtype=float)
        registered_median = np.median(registered, axis=0)
        paper_median = np.median(paper, axis=0)
        spread_px = float(np.linalg.norm(registered - registered_median, axis=1).max())
        if spread_px > self.config.maximum_registered_spread_px:
            raise TabletopMappingError(
                f"Registered blue top is unstable across frames ({spread_px:.2f} px)")
        paper_spread = float(np.linalg.norm(paper - paper_median, axis=1).max())
        result = {
            "color": "blue",
            "object_count": 1,
            "target_on_table": True,
            "object_height_mm": self.config.object_height_mm,
            "paper_xy_mm": paper_median.tolist(),
            "top_center_px": np.median(raw_top, axis=0).tolist(),
            "registered_top_center_px": registered_median.tolist(),
            "bbox_center_px": np.median(boxes, axis=0).tolist(),
            "pixel_spread_px": spread_px,
            "paper_spread_mm": paper_spread,
            "calibration_hull_margin_mm": float(min(row["calibration_hull_margin_mm"] for row in rows)),
            "fixed_layout_id": self.config.fixed_layout_id,
            "frames": rows,
            "rejected_frame_count": len(rejected),
            "feature": "registered_unobstructed_bright_top_face",
            "usable_for_motion": self.anchored,
            "mapping_reason": (None if self.anchored else
                               "fresh paper/base anchor has not been recorded"),
        }
        return result

    def locate_frames(self, frames: Iterable[np.ndarray]) -> dict[str, Any]:
        result = self.locate_paper_frames(frames)
        if not self.anchored:
            raise TabletopMappingError("The tabletop mapping has no fresh paper/base anchor")
        base_rows = np.asarray([self.paper_to_base(row["paper_xy_mm"])
                                for row in result["frames"]])
        base = np.median(base_rows, axis=0)
        base_spread = float(np.linalg.norm(base_rows - base, axis=1).max())
        result.update(
            object_xy_mm=base.tolist(),
            uncertainty_mm=float(self.config.uncertainty_mm + base_spread),
            base_spread_mm=base_spread,
            usable_for_motion=True,
            mapping_reason=None,
            mapping_scope="fixed-layout local coarse localization; wrist refinement still required",
        )
        return result
