"""Fresh, per-turn camera evidence and a bounded local wrist-camera Jacobian.

No motor/model access. Pixel observations remain pixel-only without an independently
checked base calibration. A local Jacobian converts *pixel errors* to relative base
XY corrections; it is not a camera-to-base object-position calibration.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from urllib.parse import urlsplit, urlunsplit

import httpx
import cv2
import numpy as np

from arm_lab.real_vision import CameraSource, RealVision, load_calibration


class VisionEvidenceError(ValueError):
    """Current observations cannot support the requested vision operation."""


def _finite(value, shape, name):
    result = np.asarray(value, dtype=float)
    if result.shape != shape or not np.isfinite(result).all():
        raise VisionEvidenceError(f"Invalid {name}: expected finite shape {shape}")
    return result


def _positive(value, name, *, zero=False):
    value = float(value)
    if not np.isfinite(value) or (value < 0 if zero else value <= 0):
        raise VisionEvidenceError(f"Invalid {name}")
    return value


def _rotation(value):
    result = _finite(value, (3, 3), "tool_rotation")
    if (not np.allclose(result.T @ result, np.eye(3), atol=1e-5, rtol=0)
            or not np.isclose(np.linalg.det(result), 1., atol=1e-5, rtol=0)):
        raise VisionEvidenceError("tool_rotation must be a proper rotation matrix")
    return result


def _angle(a, b):
    return float(np.degrees(np.arccos(np.clip((np.trace(a.T @ b) - 1.) / 2., -1., 1.))))


@dataclass
class LocalWristJacobian:
    """Empirical d(pixel)/d(base-tool-XY) for a stationary object and local pose.

    Fit samples use actual settled encoder FK, not requested waypoints. Their
    uncertainty is therefore empirical prediction error relative to that FK,
    not a guaranteed physical millimetre accuracy. Keep camera mount, block,
    height and wrist orientation fixed while collecting both fit and check data.
    """

    jacobian_px_per_mm: np.ndarray
    origin_tool_xyz_mm: np.ndarray
    origin_tool_rotation: np.ndarray
    origin_object_pixel: np.ndarray
    source_id: str
    image_size: tuple[int, int]
    max_radius_mm: float
    max_height_change_mm: float
    max_rotation_change_deg: float
    uncertainty_mm: float
    report: dict

    @classmethod
    def fit(cls, samples, check_samples, *, source_id, image_size,
            max_radius_mm=20., max_height_change_mm=3., max_rotation_change_deg=5.,
            max_validation_error_mm=3., max_condition_number=15., min_axis_excitation_mm=2.):
        """Fit >=3 noncollinear poses and assess >=1 distinct held-out pose.

        Each sample: tool_xyz_mm, tool_rotation (3x3), object_pixel (u,v),
        frame_id. Repeat/near-duplicate XY points cannot be the held-out check.
        The caller must supply already fresh/stable observations (TurnVision).
        """
        limits = [_positive(x, name) for x, name in (
            (max_radius_mm, "max_radius_mm"), (max_height_change_mm, "max_height_change_mm"),
            (max_rotation_change_deg, "max_rotation_change_deg"),
            (max_validation_error_mm, "max_validation_error_mm"),
            (max_condition_number, "max_condition_number"),
            (min_axis_excitation_mm, "min_axis_excitation_mm"))]
        radius, height, angle, tolerance, condition_limit, excitation_limit = limits
        if not isinstance(source_id, str) or not source_id:
            raise VisionEvidenceError("source_id is required")
        size = _finite(image_size, (2,), "image_size")
        if min(size) <= 0 or not np.equal(size, size.astype(int)).all():
            raise VisionEvidenceError("image_size must contain two positive integers")
        if len(samples) < 3 or len(check_samples) < 1:
            raise VisionEvidenceError("Need >=3 fit poses and >=1 independent check pose")
        all_rows = [*samples, *check_samples]
        xyz = np.array([_finite(row["tool_xyz_mm"], (3,), "tool_xyz_mm") for row in all_rows])
        pixels = np.array([_finite(row["object_pixel"], (2,), "object_pixel") for row in all_rows])
        rotations = [_rotation(row["tool_rotation"]) for row in all_rows]
        ids = [str(row.get("frame_id", "")) for row in all_rows]
        if any(not key for key in ids) or len(set(ids)) != len(ids):
            raise VisionEvidenceError("Samples need distinct nonempty source frame_id values")
        if (pixels < 0).any() or (pixels >= size).any():
            raise VisionEvidenceError("Observed object pixel is outside image")
        n = len(samples)
        origin, rotation = xyz[0], rotations[0]
        if np.linalg.norm(xyz[:, :2] - origin[:2], axis=1).max() > radius:
            raise VisionEvidenceError("Calibration sample exceeds local XY radius")
        if abs(xyz[:, 2] - origin[2]).max() > height:
            raise VisionEvidenceError("Calibration samples changed tool height")
        if max(_angle(rotation, r) for r in rotations) > angle:
            raise VisionEvidenceError("Calibration samples changed wrist orientation")
        xy = xyz[:, :2] - origin[:2]
        for point in xy[n:]:
            if np.linalg.norm(xy[:n] - point, axis=1).min() < .5:
                raise VisionEvidenceError("Held-out XY point overlaps fitting poses")
        centered = xy[:n] - xy[:n].mean(axis=0)
        axes = np.linalg.svd(centered, compute_uv=False)
        if len(axes) < 2 or axes[-1] < excitation_limit:
            raise VisionEvidenceError("Fit poses do not excite two independent XY directions")
        design = np.column_stack([np.ones(n), xy[:n]])
        weights, _, rank, _ = np.linalg.lstsq(design, pixels[:n], rcond=None)
        jacobian = weights[1:].T
        if rank < 3 or np.linalg.matrix_rank(jacobian) < 2:
            raise VisionEvidenceError("Singular local wrist Jacobian")
        condition = float(np.linalg.cond(jacobian))
        if condition > condition_limit:
            raise VisionEvidenceError("Local wrist Jacobian is ill-conditioned")
        prediction = weights[0] + xy @ jacobian.T
        pixel_errors = prediction - pixels
        metric_errors = np.linalg.norm(np.linalg.solve(jacobian, pixel_errors.T).T, axis=1)
        if metric_errors.max() > tolerance:
            raise VisionEvidenceError(f"Local fit/check residual {metric_errors.max():.2f} mm exceeds limit")
        # Half-pixel quantization plus largest observed residual. This excludes
        # unknown encoder-model systematic error and unobserved object motion.
        quantization = float(np.linalg.norm(np.linalg.inv(jacobian), 2) * np.sqrt(.5))
        uncertainty = float(metric_errors.max() + quantization)
        report = {"fit_count": n, "check_count": len(check_samples),
                  "fit_frame_ids": ids[:n], "check_frame_ids": ids[n:],
                  "fit_errors_mm": metric_errors[:n].tolist(),
                  "check_errors_mm": metric_errors[n:].tolist(),
                  "check_errors_px": np.linalg.norm(pixel_errors[n:], axis=1).tolist(),
                  "condition_number": condition, "min_axis_excitation_mm": float(axes[-1]),
                  "reference": "settled_encoder_fk_not_external_metrology",
                  "scope": "local_pixel_error_to_relative_base_xy_only",
                  "object_motion_observable": False,
                  "global_base_mapping": False, "height_or_contact_verified": False}
        return cls(jacobian, origin, rotation, weights[0], source_id, tuple(int(x) for x in size),
                   radius, height, angle, uncertainty, report)

    def correct(self, object_pixel, target_pixel, tool_xyz_mm, tool_rotation, *,
                source_id=None, image_size=None, max_step_mm=10.):
        """Return one bounded relative XY correction, without authorizing motors.

        A desired image point must have a physical meaning at this same height.
        Image center alone is not automatically the jaw grasp point.
        """
        if source_id is not None and source_id != self.source_id:
            raise VisionEvidenceError("Wrist source changed")
        if image_size is not None and tuple(image_size) != self.image_size:
            raise VisionEvidenceError("Wrist image size changed")
        pose = _finite(tool_xyz_mm, (3,), "tool_xyz_mm")
        if np.linalg.norm(pose[:2] - self.origin_tool_xyz_mm[:2]) > self.max_radius_mm:
            raise VisionEvidenceError("Tool left calibrated local XY radius")
        if abs(pose[2] - self.origin_tool_xyz_mm[2]) > self.max_height_change_mm:
            raise VisionEvidenceError("Tool height left local calibration")
        if _angle(self.origin_tool_rotation, _rotation(tool_rotation)) > self.max_rotation_change_deg:
            raise VisionEvidenceError("Tool orientation left local calibration")
        observed = _finite(object_pixel, (2,), "object_pixel")
        desired = _finite(target_pixel, (2,), "target_pixel")
        for point in (observed, desired):
            if (point < 0).any() or (point >= self.image_size).any():
                raise VisionEvidenceError("Pixel outside local source image")
        error = desired - observed
        full = np.linalg.solve(self.jacobian_px_per_mm, error)
        length = float(np.linalg.norm(full))
        limit = _positive(max_step_mm, "max_step_mm")
        delta = full * min(1., limit / length) if length else full
        if np.linalg.norm(pose[:2] + delta - self.origin_tool_xyz_mm[:2]) > self.max_radius_mm:
            raise VisionEvidenceError("Correction would leave calibrated XY radius")
        return {"delta_xy_mm": delta.tolist(), "unclipped_delta_xy_mm": full.tolist(),
                "pixel_error": error.tolist(), "step_clipped": length > limit,
                "uncertainty_mm": self.uncertainty_mm,
                "scope": self.report["scope"], "object_xy_mm": None,
                "height_or_contact_verified": False}

    def to_dict(self):
        return {"schema_version": 1, "jacobian_px_per_mm": self.jacobian_px_per_mm.tolist(),
                "origin_tool_xyz_mm": self.origin_tool_xyz_mm.tolist(),
                "origin_tool_rotation": self.origin_tool_rotation.tolist(),
                "origin_object_pixel": self.origin_object_pixel.tolist(),
                "source_id": self.source_id, "image_size": list(self.image_size),
                "max_radius_mm": self.max_radius_mm,
                "max_height_change_mm": self.max_height_change_mm,
                "max_rotation_change_deg": self.max_rotation_change_deg,
                "uncertainty_mm": self.uncertainty_mm, "report": self.report}


class TurnVision:
    """Capture new stable evidence on every call; never fall back to a last target.

    Config: camera_url (or mjpeg_url), status_url (default same host /status),
    calibration_path (optional), workspace_roi, frame_count>=3,
    target_on_calibrated_plane (explicit task assumption, default False).
    reference_locator(frame, calibration) must observe current fixed references;
    it must not simply return calibration.fit_pixels from an old file.
    """

    def __init__(self, config, *, source=None, calibration=None, health_reader=None,
                 reference_locator=None, sleeper=time.sleep, monotonic=time.monotonic):
        self.config = dict(config)
        url = config.get("camera_url", config.get("mjpeg_url"))
        if source is None and not url:
            raise ValueError("camera_url or an injected camera source is required")
        self.source = source if source is not None else CameraSource(mjpeg_url=url)
        self.calibration = calibration
        if calibration is None and config.get("calibration_path"):
            self.calibration = load_calibration(Path(config["calibration_path"]))
        self.reference_locator = reference_locator
        self.frame_count = int(config.get("frame_count", 3))
        if self.frame_count < 3:
            raise ValueError("Each turn requires at least three fresh frames")
        self.max_age_s = _positive(config.get("max_age_s", 1.), "max_age_s")
        self.max_spread_px = _positive(config.get("max_spread_px", 3.), "max_spread_px")
        self.timeout_s = _positive(config.get("fresh_frame_timeout_s", 2.), "fresh_frame_timeout_s")
        self.sleep, self.monotonic = sleeper, monotonic
        if health_reader is None:
            parsed = urlsplit(url or "")
            status_url = config.get("status_url", urlunsplit((parsed.scheme, parsed.netloc, "/status", "", "")))
            if parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
                raise ValueError("TurnVision requires the loopback preview health endpoint")
            def health_reader():
                response = httpx.get(status_url, timeout=self.timeout_s, headers={"Cache-Control": "no-store"})
                response.raise_for_status()
                return response.json()
        self.health_reader = health_reader
        self._last_count = None
        self._last_received = None
        self._identity = None
        self._source_id = None
        self._evidence_dir = Path(config["evidence_dir"]).resolve() if config.get("evidence_dir") else None
        self._evidence_prefix = str(time.time_ns())
        if self._evidence_dir is not None:
            self._evidence_dir.mkdir(parents=True, exist_ok=True)

    def _health(self):
        health = dict(self.health_reader())
        try:
            count = int(health["count"])
            age = float(health["age_s"])
            identity = (health["backend"], health["device"], tuple(health["size"]))
        except (KeyError, ValueError, TypeError) as exc:
            raise VisionEvidenceError("Missing preview sequence/age/source metadata") from exc
        if health.get("error") or count < 1 or not np.isfinite(age) or not 0 <= age <= self.max_age_s:
            raise VisionEvidenceError("Stale or unhealthy camera preview")
        if self._identity is not None and identity != self._identity:
            raise VisionEvidenceError("Camera source identity changed")
        return health, identity

    def _capture(self):
        deadline = self.monotonic() + self.timeout_s
        while True:
            before, identity = self._health()
            if self._last_count is None or int(before["count"]) > self._last_count:
                break
            if self.monotonic() >= deadline:
                raise VisionEvidenceError("Camera source sequence did not advance")
            self.sleep(.08)
        frame = self.source.read()
        after, after_identity = self._health()
        if (identity != after_identity or after["count"] < before["count"]
                or tuple(frame.bgr.shape[1::-1]) != identity[2]):
            raise VisionEvidenceError("Camera identity/resolution/sequence changed during capture")
        if self._source_id is not None and frame.source_id != self._source_id:
            raise VisionEvidenceError("Camera frame source_id changed")
        if (not np.isfinite(frame.received_at)
                or self._last_received is not None and frame.received_at <= self._last_received):
            raise VisionEvidenceError("Repeated frame receipt timestamp")
        self._identity, self._last_count = identity, int(after["count"])
        self._last_received = frame.received_at
        self._source_id = frame.source_id
        evidence = {"frame_id": f"{frame.source_id}:{before['count']}-{after['count']}",
                    "source_id": frame.source_id, "source_count_before": int(before["count"]),
                    "source_count_after": int(after["count"]),
                    "source_age_s": after["age_s"], "received_at": frame.received_at,
                    "sequence_association": "preview_status_bracket_not_jpeg_exposure_id"}
        if self._evidence_dir is not None:
            path = self._evidence_dir / f"{self._evidence_prefix}-{self._last_count}.jpg"
            if not cv2.imwrite(str(path), frame.bgr):
                raise VisionEvidenceError("Could not save camera evidence")
            evidence["frame_path"] = str(path)
        return frame, evidence

    def locate(self, color="blue"):
        vision = RealVision(self.source, self.calibration, colors=[color],
                            workspace_roi=self.config.get("workspace_roi"))
        rows = []
        for _ in range(self.frame_count):
            frame, evidence = self._capture()
            references = (self.reference_locator(frame, self.calibration)
                          if self.reference_locator is not None and self.calibration is not None else None)
            scene, _ = vision.analyze(frame, reference_pixels=references,
                                     target_on_calibrated_plane=self.config.get("target_on_calibrated_plane", False))
            objects = scene["objects"]
            if len(objects) != 1 or objects[0].get("truncated"):
                raise VisionEvidenceError(f"Need exactly one complete {color} candidate; got {len(objects)}")
            rows.append(evidence | {"object": objects[0], "calibration_reason": scene["calibration_reason"],
                                    "reference_check": scene["reference_check"]})
        pixels = np.array([r["object"]["pixel"] for r in rows], dtype=float)
        median = np.median(pixels, axis=0)
        spread = float(np.linalg.norm(pixels - median, axis=1).max())
        if spread > self.max_spread_px:
            raise VisionEvidenceError(f"Object is unstable across fresh frames ({spread:.2f} px)")
        mapped = all("xy_mm" in r["object"] for r in rows)
        xy, uncertainty = None, None
        reason = next((r["object"].get("mapping_reason") or r["calibration_reason"]
                       for r in rows if "xy_mm" not in r["object"]), None)
        if mapped:
            coordinates = np.array([r["object"]["xy_mm"] for r in rows])
            xy = np.median(coordinates, axis=0)
            uncertainty = float(self.calibration.report["validation_max_error_mm"]
                                + np.linalg.norm(coordinates - xy, axis=1).max())
        return {"color": color, "object_pixel": median.tolist(),
                "object_xy_mm": None if xy is None else xy.tolist(), "uncertainty_mm": uncertainty,
                "pixel_spread_px": spread, "usable_for_motion": mapped, "mapping_reason": reason,
                "source_id": rows[0]["source_id"], "image_size": list(frame.bgr.shape[1::-1]),
                "frames": rows, "source_frame_ids": [r["frame_id"] for r in rows],
                "plane_z_mm": self.calibration.plane_z_mm if mapped else None,
                "target_plane_is_task_assumption": mapped,
                "uncertainty_scope": "heldout_mapping_residual_plus_observed_spread_not_physical_error_bound",
                "grasp_verified": None, "lift_verified": None}

    def observe_grip(self, color="blue", *, jaw_roi=None):
        result = self.locate(color)
        inside = None
        if jaw_roi is not None:
            x0, y0, x1, y1 = _finite(jaw_roi, (4,), "jaw_roi")
            if x0 >= x1 or y0 >= y1:
                raise VisionEvidenceError("Invalid jaw ROI")
            x, y = result["object_pixel"]
            inside = bool(x0 <= x <= x1 and y0 <= y <= y1)
        return result | {"object_visible": True, "object_center_in_jaw_roi": inside,
                         "grasp_verified": None, "lift_verified": None,
                         "verification_reason": "Stable color inside jaws alone does not establish contact or lift"}

    def close(self):
        self.source.close()
