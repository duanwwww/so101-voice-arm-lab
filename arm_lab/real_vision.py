"""Real-camera observations; no simulated camera parameters or inferred grasp success.

Calibration JSON uses schema_version=1, source_id, image_size=[width,height],
plane_z_mm (the observed resting target's TOP plane in robot base coordinates),
fit_points and validation_points, each [{"pixel":[u,v],"xy_mm":[x,y]}, ...].
At least four fit points and one distinct held-out point are required. Reprojection
errors are measured in millimetres, not pixels. Optional station_regions_mm maps
names to measured convex polygons; no A/B/C positions are supplied by this module.

Recheck fixed reference points after moving the camera/base, changing resolution,
focus or crop, or touching the mount. Resolution/source checks alone cannot detect
camera movement. A planar mapping cannot locate a raised object. Lens distortion
and off-plane centroids remain error sources and must be covered by held-out checks.
"""
from dataclasses import dataclass
import ipaddress
import json
import math
from pathlib import Path
import time
from urllib.parse import urlsplit

import cv2
import httpx
import numpy as np

from .vision import detect, validate_colors, validate_workspace_roi


@dataclass
class CapturedFrame:
    bgr: np.ndarray
    source_id: str
    received_at: float  # Host receipt time, not exposure time.


class CameraSource:
    """Explicit USB or local preview MJPEG input. Construction never opens a device."""

    def __init__(self, *, device=None, mjpeg_url=None, backend="dshow", timeout_s=3.0):
        if (device is None) == (mjpeg_url is None):
            raise ValueError("Specify exactly one USB device or local MJPEG URL")
        if backend not in {"dshow", "msmf"}:
            raise ValueError("Unsupported USB camera backend")
        if isinstance(device, bool) or (device is not None and (not isinstance(device, int) or device < 0)):
            raise ValueError("USB device must be an explicit non-negative index")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("Camera timeout must be positive and finite")
        if mjpeg_url is not None:
            parts = urlsplit(mjpeg_url)
            try:
                local = parts.hostname == "localhost" or ipaddress.ip_address(parts.hostname).is_loopback
            except ValueError:
                local = False
            if parts.scheme != "http" or not local or parts.username or parts.password or parts.fragment:
                raise ValueError("Only explicit local HTTP MJPEG URLs without credentials are supported")
        self.device, self.mjpeg_url, self.backend = device, mjpeg_url, backend
        self.timeout_s = timeout_s
        self.source_id = f"usb:{backend}:{device}" if device is not None else f"mjpeg:{mjpeg_url}"
        self._cap = None

    def read(self):
        if self.device is not None:
            if self._cap is None:
                self._cap = cv2.VideoCapture(self.device, {"dshow": cv2.CAP_DSHOW, "msmf": cv2.CAP_MSMF}[self.backend])
            if not self._cap.isOpened():
                self.close()
                raise OSError("Cannot open the specified USB camera")
            ok, frame = self._cap.read()
            if not ok or frame is None:
                self.close()
                raise OSError("USB camera returned no frame")
        else:
            # Reconnect for each sample, avoiding queued frames from a long-lived stream.
            # The preview service still needs its own source-age/health watchdog.
            data = bytearray()
            started = time.monotonic()
            with httpx.stream("GET", self.mjpeg_url, timeout=self.timeout_s,
                              follow_redirects=False, trust_env=False) as response:
                if response.status_code != 200:
                    raise OSError(f"Local camera HTTP status {response.status_code}")
                frame = None
                for chunk in response.iter_bytes(chunk_size=4096):
                    data.extend(chunk)
                    if len(data) > 8 * 1024 * 1024 or time.monotonic() - started > self.timeout_s:
                        raise OSError("Local camera frame exceeded size/time limit")
                    start = data.find(b"\xff\xd8")
                    end = data.find(b"\xff\xd9", start + 2) if start >= 0 else -1
                    if end >= 0:
                        frame = cv2.imdecode(np.frombuffer(data[start:end+2], np.uint8), cv2.IMREAD_COLOR)
                        break
                if frame is None:
                    raise OSError("Local camera returned no valid JPEG frame")
        _check_image(frame)
        return CapturedFrame(frame, self.source_id, time.time())

    def close(self):
        if self._cap is not None:
            self._cap.release()
            self._cap = None


def _check_image(image):
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a uint8 BGR image with three channels")
    if image.shape[0] < 2 or image.shape[1] < 2 or image.shape[0] * image.shape[1] > 3840 * 2160:
        raise ValueError("Frame size must be non-empty and at most 4K")


def _points(rows, key, minimum):
    try:
        points = np.asarray([row[key] for row in rows], dtype=np.float64)
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError(f"Invalid {key} calibration points") from exc
    if points.ndim != 2 or points.shape[1:] != (2,) or len(points) < minimum or not np.isfinite(points).all():
        raise ValueError(f"Need at least {minimum} finite two-dimensional {key} points")
    if len(np.unique(points, axis=0)) != len(points):
        raise ValueError(f"Duplicate {key} calibration points")
    return points


def _project(matrix, pixels):
    pixels = np.atleast_2d(np.asarray(pixels, dtype=np.float64))
    q = np.column_stack((pixels, np.ones(len(pixels)))) @ matrix.T
    if not np.isfinite(q).all() or np.any(np.abs(q[:, 2]) < 1e-10):
        raise ValueError("Unstable planar projection")
    return q[:, :2] / q[:, 2:]


def _inside(polygon, points):
    contour = np.asarray(polygon, dtype=np.float32)
    return all(cv2.pointPolygonTest(contour, tuple(map(float, p)), False) >= 0 for p in points)


@dataclass
class PlaneCalibration:
    source_id: str
    image_size: tuple
    plane_z_mm: float
    homography: np.ndarray
    support_pixels: np.ndarray
    fit_pixels: np.ndarray
    max_reference_drift_px: float
    station_regions_mm: dict
    report: dict

    def reference_drift(self, reference_pixels):
        """Measured current pixels for ALL fit landmarks, in the same order; no automatic tracker."""
        current = np.asarray(reference_pixels, dtype=float)
        if current.shape != self.fit_pixels.shape or not np.isfinite(current).all():
            raise ValueError("Reference pixels must match all calibration landmarks in order")
        errors = np.linalg.norm(current - self.fit_pixels, axis=1)
        return {"status": "passed" if errors.max() <= self.max_reference_drift_px else "failed",
                "maximum_drift_px": float(errors.max()), "limit_px": self.max_reference_drift_px}


def fit_calibration(spec):
    """Fit measured pixel/base coordinates; fail closed on degenerate or inaccurate calibration."""
    if not isinstance(spec, dict):
        raise ValueError("Calibration JSON must be an object")
    if spec.get("schema_version") != 1 or not isinstance(spec.get("source_id"), str) or not spec["source_id"]:
        raise ValueError("Calibration requires schema_version=1 and explicit source_id")
    size = spec.get("image_size")
    if not isinstance(size, list) or len(size) != 2 or any(isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in size):
        raise ValueError("image_size must contain positive integer width and height")
    plane = float(spec.get("plane_z_mm", float("nan")))
    limit = float(spec.get("max_error_mm", 5.0))
    drift = float(spec.get("max_reference_drift_px", 3.0))
    if not all(math.isfinite(n) for n in (plane, limit, drift)) or limit <= 0 or drift <= 0:
        raise ValueError("Calibration plane and error thresholds must be finite; thresholds positive")
    fit = spec.get("fit_points", [])
    heldout = spec.get("validation_points", [])
    pixels, xy = _points(fit, "pixel", 4), _points(fit, "xy_mm", 4)
    valid_pixels, valid_xy = _points(heldout, "pixel", 1), _points(heldout, "xy_mm", 1)
    for points in (pixels, xy):
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            raise ValueError("Calibration points must not be collinear")
    for a, b in ((pixels, valid_pixels), (xy, valid_xy)):
        if np.any(np.linalg.norm(a[:, None] - b[None, :], axis=2) < 1e-6):
            raise ValueError("Held-out validation points must be distinct from fitting points")
    all_pixels = np.vstack((pixels, valid_pixels))
    if np.any(all_pixels < 0) or np.any(all_pixels >= size):
        raise ValueError("Calibration pixels lie outside the specified image")
    hull = cv2.convexHull(pixels.astype(np.float32)).reshape(-1, 2)
    if not _inside(hull, valid_pixels):
        raise ValueError("Validate points inside the calibrated support region")
    matrix, _ = cv2.findHomography(pixels, xy, method=0)
    if matrix is None or not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) < 3:
        raise ValueError("Cannot fit a non-degenerate homography")
    denominator = np.column_stack((hull, np.ones(len(hull)))) @ matrix[2]
    if not (np.all(denominator > 1e-10) or np.all(denominator < -1e-10)):
        raise ValueError("Homography crosses a projection singularity inside the support region")
    train_errors = np.linalg.norm(_project(matrix, pixels) - xy, axis=1)
    errors = np.linalg.norm(_project(matrix, valid_pixels) - valid_xy, axis=1)
    if max(train_errors.max(), errors.max()) > limit:
        raise ValueError(f"Calibration exceeds {limit:g} mm: fit {train_errors.max():.3f}, held-out {errors.max():.3f}")
    regions = {}
    for name, polygon in spec.get("station_regions_mm", {}).items():
        polygon = np.asarray(polygon, dtype=np.float32)
        if not isinstance(name, str) or not name or polygon.ndim != 2 or polygon.shape[1:] != (2,) or len(polygon) < 3 or not np.isfinite(polygon).all():
            raise ValueError("Station regions require names and finite XY polygons in mm")
        if not cv2.isContourConvex(polygon) or abs(cv2.contourArea(polygon)) < 1e-6:
            raise ValueError("Station polygons must be convex, ordered and non-degenerate")
        regions[name] = polygon
    report = {"fit_count": len(fit), "validation_count": len(heldout),
              "fit_max_error_mm": float(train_errors.max()), "validation_errors_mm": errors.tolist(),
              "validation_max_error_mm": float(errors.max()), "validation_rmse_mm": float(np.sqrt(np.mean(errors**2))),
              "max_error_mm": limit}
    return PlaneCalibration(spec["source_id"], tuple(size), plane, matrix, hull, pixels, drift, regions, report)


def load_calibration(path):
    """Load point measurements and refit; stored matrix/results cannot bypass validation."""
    return fit_calibration(json.loads(Path(path).read_text(encoding="utf-8-sig")))


class RealVision:
    def __init__(self, source, calibration=None, *, colors=None, workspace_roi=None):
        """Configure color candidates and an inclusive XYXY ROI in original pixels.

        Filtering never crops the image or changes calibration coordinates.
        These settings do not establish calibration, object identity, or grasp success.
        """
        self.source = source
        self.calibration = calibration
        selected = validate_colors(colors)
        self.colors = None if colors is None else selected
        self.workspace_roi = validate_workspace_roi(workspace_roi)

    def observe(self, *, target_on_calibrated_plane=False, reference_pixels=None):
        return self.analyze(self.source.read(), target_on_calibrated_plane=target_on_calibrated_plane,
                            reference_pixels=reference_pixels)

    def analyze(self, frame, *, target_on_calibrated_plane=False, reference_pixels=None):
        """Return (scene, annotated BGR). Missing/invalid geometry only yields pixel candidates."""
        _check_image(frame.bgr)
        objects = detect(cv2.cvtColor(frame.bgr, cv2.COLOR_BGR2RGB), {},
                         colors=self.colors, workspace_roi=self.workspace_roi)["objects"]
        size = tuple(frame.bgr.shape[1::-1])
        cal = self.calibration
        reference = {"status": "not_checked"}
        reason = "missing_calibration"
        if cal is not None:
            if frame.source_id != cal.source_id:
                reason = "source_changed"
            elif size != cal.image_size:
                reason = "resolution_changed"
            elif reference_pixels is None:
                reason = "fixed_references_not_checked"
            else:
                reference = cal.reference_drift(reference_pixels)
                reason = ("fixed_references_moved" if reference["status"] != "passed" else
                          "target_plane_not_confirmed" if not target_on_calibrated_plane else None)
        calibrated = reason is None
        image = frame.bgr.copy()
        for obj in objects:
            x, y, w, h = obj["box"]
            corners = np.array([[x,y], [x+w-1,y], [x+w-1,y+h-1], [x,y+h-1]], dtype=float)
            obj["kind"] = f"{obj.get('color', 'red')}_color_candidate"
            truncated = x == 0 or y == 0 or x+w == size[0] or y+h == size[1]
            obj["truncated"] = truncated
            if calibrated and not truncated and _inside(cal.support_pixels, corners):
                obj["xy_mm"] = _project(cal.homography, obj["pixel"])[0].tolist()
                obj["plane_z_mm"] = cal.plane_z_mm
                footprint = _project(cal.homography, corners)
                slots = [name for name, polygon in cal.station_regions_mm.items() if _inside(polygon, footprint)]
                obj["slot"] = slots[0] if len(slots) == 1 else None
            elif calibrated:
                obj["mapping_reason"] = "truncated_candidate" if truncated else "outside_calibrated_region"
            cv2.rectangle(image, (x, y), (x+w-1, y+h-1), (0,255,255), 2)
        scene = {"backend": "real_camera", "source_id": frame.source_id,
                 "image_size": list(size), "received_at": frame.received_at,
                 "timestamp_kind": "host_receipt_not_exposure", "objects": objects,
                 "calibrated": calibrated, "calibration_reason": reason, "reference_check": reference,
                 "holding": None, "grasp_verification": "unknown", "task_completion": "unknown",
                 "verification_reason": "Color candidates and jaw position do not establish grasp or completed placement"}
        if cal is not None:
            scene["calibration_report"] = dict(cal.report)
        if self.colors is not None or self.workspace_roi is not None:
            scene["detection"] = {"colors": list(validate_colors(self.colors)),
                                  "workspace_roi": list(self.workspace_roi) if self.workspace_roi is not None else None,
                                  "roi_format": "inclusive_xyxy"}
        if self.workspace_roi is not None:
            left, top, right, bottom = self.workspace_roi
            cv2.rectangle(image, (left, top), (right, bottom), (100, 220, 100), 1)
        return scene, image

    def close(self):
        self.source.close()
