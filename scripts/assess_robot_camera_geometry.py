"""Offline CAD-to-image consistency check; never connects to a camera or robot.

Input contains explicit base-frame XYZ / pixel correspondences. Outputs are
diagnostics only, not an accepted real_vision calibration or motion targets.
Focal length is scanned; the principal point and lens distortion are assumptions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def solve(xyz, uv, focal, center):
    k = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1.]], float)
    ok, r, t = cv2.solvePnP(xyz, uv, k, None, flags=cv2.SOLVEPNP_SQPNP)
    if not ok:
        return None
    r, t = cv2.solvePnPRefineLM(xyz, uv, k, None, r, t)
    rotation = cv2.Rodrigues(r)[0]
    if np.min((xyz @ rotation.T + t.reshape(3))[:, 2]) <= 0:
        return None
    projected = cv2.projectPoints(xyz, r, t, k, None)[0].reshape(-1, 2)
    errors = np.linalg.norm(projected - uv, axis=1)
    return {"focal_px": float(focal), "train_rmse_px": float(np.sqrt(np.mean(errors**2))),
            "rvec": r.ravel().tolist(), "tvec_mm": t.ravel().tolist(),
            "K": k.tolist(), "camera_center_base_mm": (-rotation.T @ t).ravel().tolist()}


def project(result, xyz):
    return cv2.projectPoints(np.asarray(xyz, float), np.array(result["rvec"]),
                             np.array(result["tvec_mm"]), np.array(result["K"]),
                             None)[0].reshape(-1, 2)


def target_plane_point(result, pixel, z):
    rotation = cv2.Rodrigues(np.array(result["rvec"]))[0]
    center = np.array(result["camera_center_base_mm"])
    direction = rotation.T @ np.linalg.solve(np.array(result["K"]), [*pixel, 1.])
    if abs(direction[2]) < 1e-8:
        return None
    distance = (z - center[2]) / direction[2]
    return (center + distance * direction).tolist() if distance > 0 else None


def assess(spec):
    fit = [p for p in spec["points"] if p["split"] == "fit"]
    held = [p for p in spec["points"] if p["split"] == "heldout"]
    if len(fit) < 6 or not held:
        raise ValueError("Need at least six fitting points and a distinct held-out set")
    if any("observation_id" not in p or "pose" not in p for p in fit + held):
        raise ValueError("Every point needs observation_id and pose for split checks")
    if len({p["observation_id"] for p in fit + held}) != len(fit + held):
        raise ValueError("Repeated observation IDs")
    if {p["pose"] for p in fit} & {p["pose"] for p in held}:
        raise ValueError("Hold out an entire pose; do not reuse a fit pose")
    x = np.array([p["xyz_base_mm"] for p in fit], float)
    uv = np.array([p["pixel"] for p in fit], float)
    width, height = spec["image_size"]
    center = [width / 2, height / 2]
    focal = np.array(spec.get("focal_scan_px", list(range(250, 1501, 10))), float)
    candidates = [r for f in focal if (r := solve(x, uv, f, center)) is not None]
    candidates.sort(key=lambda r: r["train_rmse_px"])
    if not candidates:
        raise ValueError("No positive-depth solution")
    best = candidates[0]
    held_xyz = np.array([p["xyz_base_mm"] for p in held], float)
    held_uv = np.array([p["pixel"] for p in held], float)
    for r in candidates:
        errors = np.linalg.norm(project(r, held_xyz) - held_uv, axis=1)
        r["heldout_rmse_px"] = float(np.sqrt(np.mean(errors**2)))
        r["heldout_max_px"] = float(np.max(errors))
    near = [r for r in candidates if r["train_rmse_px"] <= best["train_rmse_px"] + 0.25]
    sensitivity = []
    rng = np.random.default_rng(101)
    # Pixel-only sensitivity is conditional on CAD geometry and joint angles.
    # It does not include joint zero error, table height or unknown distortion.
    for _ in range(30):
        jittered = uv + rng.normal(0, 1., uv.shape)
        subset = [r for f in focal if (r := solve(x, jittered, f, center)) is not None]
        if subset:
            sensitivity.append(min(subset, key=lambda r: r["train_rmse_px"]))
    conditional_intersections = []
    for z in spec.get("diagnostic_plane_z_mm", []):
        points = [v for r in near if (v := target_plane_point(r, spec["target_pixel"], z)) is not None]
        jitter = [v for r in sensitivity if (v := target_plane_point(r, spec["target_pixel"], z)) is not None]
        conditional_intersections.append({"assumed_unmeasured_plane_z_mm": z,
            "near_fit_valid_intersections": len(points), "jitter_valid_intersections": len(jitter),
            "best_ray_intersection_mm": target_plane_point(best, spec["target_pixel"], z),
            "near_fit_xyz_peak_to_peak_mm": np.ptp(points, axis=0).tolist() if points else None,
            "pixel_jitter_xyz_p05_mm": np.percentile(jitter, 5, axis=0).tolist() if jitter else None,
            "pixel_jitter_xyz_p95_mm": np.percentile(jitter, 95, axis=0).tolist() if jitter else None})
    return {"schema_version": 1, "purpose": "offline_consistency_diagnostic_only",
        "usable_for_motion": False, "motion_commands_sent": 0,
        "assumptions": ["square pixels", "principal point at image center", "zero lens distortion",
                        "course CAD and reported joint zero assumed, not independently verified"],
        "fit_count": len(fit), "heldout_count": len(held),
        "best_by_fit_only": best, "focal_scan_at_boundary": best["focal_px"] in [min(focal), max(focal)],
        "fit_point_cloud_singular_values_mm": np.linalg.svd(x-x.mean(axis=0), compute_uv=False).tolist(),
        "near_best_focal_range_px": [min(r["focal_px"] for r in near), max(r["focal_px"] for r in near)],
        "pixel_perturbations_attempted": 30, "pixel_perturbations_solved": len(sensitivity),
        "conditional_target_ray_diagnostics": conditional_intersections,
        "sensitivity_limit": "1px iid perturbation only; not a physical accuracy confidence interval. Excludes systematic feature bias, target pixel, principal point, joint/model, plane and lens errors. SQPNP/LM does not enumerate every ambiguous solution branch.",
        "all_focal_candidates": candidates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"Will not overwrite {args.out}")
    spec = json.loads(args.spec.read_text(encoding="utf-8"))
    result = assess(spec)
    result["source_spec"] = str(args.spec.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "all_focal_candidates"}, indent=2))


if __name__ == "__main__":
    main()
