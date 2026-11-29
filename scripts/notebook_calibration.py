"""Notebook-only camera intrinsic diagnostics; never accesses a robot.

The user-specified cover is 253 mm horizontally and 183 mm vertically. Keep
landscape orientation and expose the complete, flat brown TOP cover. This is
not a robot calibration, camera-to-base transform, or permission to move.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time

import cv2
import numpy as np


WIDTH_MM, HEIGHT_MM = 253.0, 183.0
BOARD = np.array([[0, 0, 0], [WIDTH_MM, 0, 0],
                  [WIDTH_MM, HEIGHT_MM, 0], [0, HEIGHT_MM, 0]], np.float32)


def ordered_quad(points):
    """TL, TR, BR, BL for a landscape cover kept upright in the image."""
    p = np.asarray(points, np.float64).reshape(4, 2)
    p = p[np.argsort(np.arctan2(p[:, 1]-p[:, 1].mean(), p[:, 0]-p[:, 0].mean()))]
    p = np.roll(p, -int(np.argmin(p.sum(axis=1))), axis=0)
    if p[1, 0] < p[-1, 0]:
        p = p[[0, 3, 2, 1]]
    return p


def _intersection(a, b):
    p = np.cross(a, b)
    if abs(p[2]) < 1e-8:
        raise ValueError("Near-parallel adjacent cover edges")
    return p[:2]/p[2]


def detect_cover(bgr):
    """Find an unobscured brown cover and refine straight edges, excluding corners.

    Reject obvious clipping/notches; an image detector cannot certify absence of
    every occlusion, cover bending, or wrong brown rectangle. Review saved frames.
    """
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError("Expected a BGR image")
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array([12, 45, 60], np.uint8), np.array([42, 255, 255], np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        raise ValueError("No brown cover candidate")
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    hull_area = cv2.contourArea(cv2.convexHull(contour))
    if area < .025*w*h or hull_area <= 0 or area/hull_area < .97:
        raise ValueError("Cover too small or contour visibly occluded/non-convex")
    x, y, bw, bh = cv2.boundingRect(contour)
    if x <= 3 or y <= 3 or x+bw >= w-3 or y+bh >= h-3:
        raise ValueError("Cover clipped by image boundary")
    poly = cv2.approxPolyDP(contour, .018*cv2.arcLength(contour, True), True)
    if len(poly) != 4 or not cv2.isContourConvex(poly):
        raise ValueError("Cover is not an unobscured quadrilateral")
    corners = ordered_quad(poly)
    if min(np.linalg.norm(np.roll(corners, -1, axis=0)-corners, axis=1)) < 55:
        raise ValueError("Cover edge too short for useful corner measurements")
    if not .91 <= area/abs(cv2.contourArea(corners.astype(np.float32))) <= 1.06:
        raise ValueError("Cover contour differs substantially from its quadrilateral")
    lines, rms = [], []
    center = corners.mean(axis=0)
    # Locate the transition into saturated brown TOP material; pale page edges
    # below the cover are excluded by a local interior-relative threshold.
    for i in range(4):
        a, b = corners[i], corners[(i+1) % 4]
        v = b-a
        normal = np.array([-v[1], v[0]])/np.linalg.norm(v)
        if normal @ (center-(a+b)/2) < 0:
            normal *= -1
        edge = []
        for fraction in np.linspace(.18, .82, 40):
            p = a+fraction*v
            offsets = np.linspace(-7, 10, 69)
            samples = p+offsets[:, None]*normal
            xs, ys = samples[:, 0].astype(np.float32), samples[:, 1].astype(np.float32)
            saturation = cv2.remap(hsv[:, :, 1].astype(np.float32), xs[None], ys[None], cv2.INTER_LINEAR)[0]
            inside = float(np.median(saturation[offsets >= 6]))
            if inside < 65:
                continue
            threshold = max(55, .72*inside)
            crossings = np.flatnonzero((saturation[:-1] < threshold) & (saturation[1:] >= threshold))
            if not len(crossings):
                continue
            j = int(crossings[np.argmin(abs(offsets[crossings]))])
            d = offsets[j]+(offsets[j+1]-offsets[j])*(threshold-saturation[j])/(saturation[j+1]-saturation[j])
            edge.append(p+d*normal)
        if len(edge) < 28:
            raise ValueError("Insufficient continuous visible top-cover edge")
        points = np.asarray(edge, np.float32)
        vx, vy, px, py = cv2.fitLine(points, cv2.DIST_HUBER, 0, .01, .01).ravel()
        line = np.array([-vy, vx, vy*px-vx*py], np.float64)
        error = float(np.sqrt(np.mean((points @ line[:2]+line[2])**2)))
        if error > 1.5:
            raise ValueError("Cover edge is bent/occluded or poorly localized")
        lines.append(line)
        rms.append(error)
    refined = np.array([_intersection(lines[(i-1) % 4], lines[i]) for i in range(4)])
    if np.max(np.linalg.norm(refined-corners, axis=1)) > 9:
        raise ValueError("Refined cover corners inconsistent with visible contour")
    if not cv2.isContourConvex(refined.astype(np.float32)):
        raise ValueError("Invalid refined quadrilateral")
    return {"corners_px": refined.tolist(), "order": ["TL", "TR", "BR", "BL"],
            "edge_line_rmse_px": rms, "contour_solidity": area/hull_area,
            "corner_uncertainty_px_approx": 2.0,
            "uncertainty_kind": "engineering allowance, not measured statistical sigma",
            "occlusion_verified": False}


def _fit(views, image_size, initial_focal=None):
    w, h = image_size
    focal = float(initial_focal or w)
    k = np.array([[focal, 0, w/2], [0, focal, h/2], [0, 0, 1]], np.float64)
    flags = (cv2.CALIB_USE_INTRINSIC_GUESS | cv2.CALIB_FIX_ASPECT_RATIO |
             cv2.CALIB_FIX_PRINCIPAL_POINT | cv2.CALIB_ZERO_TANGENT_DIST |
             cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2 | cv2.CALIB_FIX_K3 |
             cv2.CALIB_FIX_K4 | cv2.CALIB_FIX_K5 | cv2.CALIB_FIX_K6)
    rms, k, distortion, rvecs, tvecs = cv2.calibrateCamera(
        [BOARD.copy() for _ in views], [np.asarray(v, np.float32) for v in views],
        tuple(image_size), k, np.zeros(5), flags=flags,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-10))
    if (not np.isfinite(rms) or not np.isfinite(k).all() or k[0, 0] <= 0
            or not np.isfinite(distortion).all()):
        raise ValueError("Non-finite or non-positive intrinsic solution")
    per_view, normals = [], []
    for uv, r, t in zip(views, rvecs, tvecs):
        projected = cv2.projectPoints(BOARD, r, t, k, distortion)[0].reshape(-1, 2)
        per_view.append(float(np.sqrt(np.mean(np.sum((projected-uv)**2, axis=1)))))
        normals.append(cv2.Rodrigues(r)[0][:, 2])
    return {"focal_px": float(k[0, 0]), "K": k.tolist(), "distortion": distortion.ravel().tolist(),
            "train_rmse_px": float(rms), "per_view_train_rmse_px": per_view,
            "normals_camera": np.asarray(normals)}


def fit_intrinsics(views, image_size):
    views = [np.asarray(v, np.float64) for v in views]
    if len(views) < 4 or any(v.shape != (4, 2) or not np.isfinite(v).all() for v in views):
        raise ValueError("Need at least four complete finite four-corner views")
    if len(image_size) != 2 or min(image_size) < 10:
        raise ValueError("Invalid image size")
    starts = [_fit(views, image_size, initial_focal=image_size[0]*scale) for scale in (.7, 1., 1.5)]
    best = min(starts, key=lambda r: r["train_rmse_px"])
    loo = []
    for i in range(len(views)):
        try:
            result = _fit(views[:i]+views[i+1:], image_size, best["focal_px"])
            loo.append({"omitted_view": i, "focal_px": result["focal_px"], "remaining_views_train_rmse_px": result["train_rmse_px"]})
        except (cv2.error, ValueError) as exc:
            loo.append({"omitted_view": i, "error": str(exc)})
    focals = [r["focal_px"] for r in loo if "focal_px" in r]
    normal = best.pop("normals_camera")
    # Ignore normal sign; board coordinate convention may point away from viewer.
    pair_angles = np.degrees(np.arccos(np.clip(abs(normal @ normal.T), 0, 1)))
    normal_span = float(pair_angles.max())
    relative_span = float(np.ptp(focals)/best["focal_px"]) if focals else None
    warnings = []
    if len(views) < 6:
        warnings.append("Partial collection: fewer than six views; target is ten")
    if not .2*image_size[0] < best["focal_px"] < 5*image_size[0]:
        warnings.append("Focal outside broad diagnostic bounds")
    if best["train_rmse_px"] > 2.0:
        warnings.append("Training residual exceeds 2 px")
    if len(focals) != len(views) or relative_span is None or relative_span > .1:
        warnings.append("Leave-one-view-out focal unstable or incomplete")
    if normal_span < 15:
        warnings.append("Insufficient tilt diversity; translation alone cannot constrain focal")
    if np.ptp([s["focal_px"] for s in starts])/best["focal_px"] > .05:
        warnings.append("Focal depends on optimization initialization")
    return {"schema_version": 1, "purpose": "camera_intrinsic_diagnostic_only", "image_size": list(image_size),
            "cover_dimensions_mm": [WIDTH_MM, HEIGHT_MM], "dimensions_source": "user provided, not standard B5",
            "model_assumptions": ["flat rectangular TOP cover", "landscape corner order consistent",
                                  "fixed camera focus/resolution", "square pixels", "principal point at image center", "zero distortion"],
            "view_count": len(views), "fit": best, "leave_one_view_out": loo,
            "loo_focal_relative_peak_to_peak": relative_span, "estimated_normal_span_deg": normal_span,
            "initial_focal_runs": [{k: v for k, v in s.items() if k != "normals_camera"} for s in starts],
            "conditional_intrinsics_checks_passed": not warnings, "warnings": warnings,
            "validation_limit": "LOVO measures focal stability after refitting, not independent held-out pose/pixel or physical accuracy. All four corners in each retained view are fitting observations.",
            "usable_for_motion": False, "robot_calibration_exported": False,
            "camera_to_robot_base_known": False, "physical_accuracy_verified": False}


def _write(path, document):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(document, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def capture(url, out, *, seconds=120., target_views=10, start_file=None):
    """Explicit live opt-in: existing localhost MJPEG only, never opens USB/COM."""
    from arm_lab.real_vision import CameraSource
    if not 1 <= seconds <= 120 or not 4 <= target_views <= 10:
        raise ValueError("Capture bounds: 1..120 seconds and 4..10 views")
    out.mkdir(parents=True, exist_ok=True)
    path = out/'capture.json'
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    source = CameraSource(mjpeg_url=url, timeout_s=2.)
    doc = {"schema_version": 1, "started_utc": datetime.now(timezone.utc).isoformat(),
           "source_id": source.source_id, "cover_dimensions_mm": [WIDTH_MM, HEIGHT_MM],
           "status": "waiting_for_start" if start_file else "collecting", "views": [], "raw_frames": [], "usable_for_motion": False,
           "camera_to_robot_base_known": False, "instruction": "Keep full brown TOP cover visible in landscape orientation; tilt and move the notebook while camera stays fixed. Hold each pose still for at least 0.5 seconds."}
    _write(path, doc)
    if start_file:
        start_file = Path(start_file)
        if start_file.exists():
            raise FileExistsError("Start trigger must not exist when preparing capture")
        print(f"READY: waiting for start trigger {start_file}", flush=True)
        try:
            while not start_file.exists():
                time.sleep(.1)
        except KeyboardInterrupt:
            doc["status"] = "cancelled_before_capture"
            _write(path, doc)
            return doc
        doc["status"] = "collecting"
        doc["capture_started_utc"] = datetime.now(timezone.utc).isoformat()
        _write(path, doc)
    started = time.monotonic()
    deadline = started+seconds
    stable_since, stable_anchor, last_notice = None, None, ""
    last_raw = -float('inf')
    try:
        while time.monotonic() < deadline:
            try:
                source.timeout_s = min(2., max(.01, deadline-time.monotonic()))
                frame = source.read()
                size = list(frame.bgr.shape[1::-1])
                if "image_size" in doc and size != doc["image_size"]:
                    raise RuntimeError("Camera resolution changed")
                doc["image_size"] = size
                # Preserve the observation BEFORE running a fallible detector.
                # Hand color/partial occlusion must not erase calibration data.
                now = time.monotonic()
                if now-last_raw >= .5:
                    raw_name = f"raw-{len(doc['raw_frames'])+1:03}.jpg"
                    if not cv2.imwrite(str(out/raw_name), frame.bgr):
                        raise OSError("Failed to save raw frame")
                    doc["raw_frames"].append({"image": raw_name, "received_at": frame.received_at})
                    last_raw = now
                    _write(path, doc)
                detection = detect_cover(frame.bgr)
                corners = np.array(detection["corners_px"])
                annotated = frame.bgr.copy()
                cv2.polylines(annotated, [np.rint(corners).astype(np.int32)], True, (0, 220, 0), 2)
                cv2.putText(annotated, f"Notebook views {len(doc['views'])}/{target_views}",
                            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, .6, (0, 220, 0), 2)
                cv2.imwrite(str(out/'latest-detection.jpg'), annotated)
                now = time.monotonic()
                if stable_anchor is None or np.max(np.linalg.norm(corners-stable_anchor, axis=1)) > 2.:
                    stable_anchor, stable_since = corners.copy(), now
                different = all(float(np.sqrt(np.mean(np.sum((corners-np.array(v["corners_px"]))**2, axis=1)))) >= 10
                                for v in doc["views"])
                if len(doc["views"]) < target_views and different and now-stable_since >= .5:
                    name = f"view-{len(doc['views'])+1:02}.jpg"
                    if not cv2.imwrite(str(out/name), frame.bgr):
                        raise OSError("Failed to save captured frame")
                    doc["views"].append({"image": name, "received_at": frame.received_at,
                                         "timestamp_kind": "host receipt, not exposure", **detection})
                    _write(path, doc)
                    print(f"Saved {len(doc['views'])}/{target_views}: {name}", flush=True)
                    stable_since, stable_anchor = None, None
                notice = "Hold still / change notebook tilt and position"
            except ValueError as exc:
                stable_since, stable_anchor = None, None
                notice = str(exc)
            if notice != last_notice:
                print(notice, flush=True)
                last_notice = notice
            time.sleep(min(.08, max(0., deadline-time.monotonic())))
        doc["status"] = "capture_complete_pending_review"
    except KeyboardInterrupt:
        doc["status"] = "interrupted_partial_saved"
    except Exception as exc:
        doc["status"] = "failed_partial_saved"
        doc["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        source.close()
        doc["elapsed_s"] = time.monotonic()-started
        _write(path, doc)
    return doc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    detect = sub.add_parser("detect"); detect.add_argument("image", type=Path); detect.add_argument("--out", type=Path)
    collect = sub.add_parser("capture"); collect.add_argument("--url", required=True); collect.add_argument("--out", required=True, type=Path)
    collect.add_argument("--seconds", type=float, default=120.); collect.add_argument("--views", type=int, default=10)
    collect.add_argument("--start-file", type=Path, help="Prepare first; begin timing only when this new local file appears")
    fit = sub.add_parser("fit"); fit.add_argument("capture", type=Path); fit.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        result = capture(args.url, args.out, seconds=args.seconds, target_views=args.views, start_file=args.start_file)
    elif args.command == "fit":
        data = json.loads(args.capture.read_text(encoding="utf-8-sig"))
        result = fit_intrinsics([v["corners_px"] for v in data["views"]], data["image_size"])
        result["source_capture"] = str(args.capture.resolve())
    else:
        result = detect_cover(cv2.imread(str(args.image)))
    if args.command != "capture" and args.out:
        if args.out.exists():
            raise FileExistsError(args.out)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        _write(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
