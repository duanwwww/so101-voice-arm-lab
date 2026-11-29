"""Offline fixed-finger pivot calibration and four-point paper survey, in mm.

Each pose is a JSON mapping containing origin_base_mm and rotation_base_from_tool
for the course gripperframe. Columns of the rotation are its axes in base space.
The human operator identifies the same physical fixed-jaw corner for all touches.
"""

from itertools import combinations

import numpy as np


GRID = {"A": [-1, -1], "B": [1, -1], "P": [0, 1], "E": [0, 0]}
NEAR_GRID = {"A": [-1, -1], "B": [-2, 0], "P": [0, 1], "E": [-1, 0]}
TOLERANCE_MM = 3.0


def _pose(row):
    try:
        origin = np.asarray(row["origin_base_mm"], dtype=float)
        rotation = np.asarray(row["rotation_base_from_tool"], dtype=float)
    except (TypeError, KeyError, ValueError) as exc:
        raise ValueError("Pose needs gripperframe origin_base_mm and rotation_base_from_tool") from exc
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Invalid gripperframe origin (expected three finite millimetres)")
    if (rotation.shape != (3, 3) or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0, atol=1.e-5)
            or abs(np.linalg.det(rotation) - 1.) > 1.e-5):
        raise ValueError("Invalid gripperframe rotation (expected a proper rotation)")
    return origin, rotation


def _estimate(origins, rotations):
    # o_i + R_i @ tip = anchor. Subtract each side's mean to eliminate anchor.
    design = (rotations - rotations.mean(axis=0)).reshape(-1, 3)
    delta = (origins.mean(axis=0) - origins).ravel()
    tip, _, rank, singular = np.linalg.lstsq(design, delta, rcond=None)
    # The dimensionless weakest directional excitation also rejects tiny motions
    # about multiple axes which would have a good condition number in isolation.
    excitation = float(singular[-1] / np.sqrt(len(origins)))
    if rank < 3 or excitation < 0.05:
        raise ValueError("A orientations insufficient: change wrist pitch and roll at the same corner")
    predicted = origins + rotations @ tip
    anchor = predicted.mean(axis=0)
    return tip, anchor, np.linalg.norm(predicted - anchor, axis=1), excitation


def three_pose_pivot(a_poses):
    """Fit three orientations; additional existing touches are predictions, never fit data."""
    if len(a_poses) < 3:
        raise ValueError("At least 3 different wrist poses touching A are needed")
    poses = [_pose(p) for p in a_poses]
    origins, rotations = map(np.stack, zip(*poses))

    def excitation(indices):
        group = rotations[list(indices)]
        design = (group - group.mean(axis=0)).reshape(9, 3)
        return np.linalg.svd(design, compute_uv=False)[-1]

    # Choose for geometric conditioning alone, independently of the measured origins.
    ids = max(combinations(range(len(poses)), 3), key=excitation)
    tip, center, errors, strength = _estimate(origins[list(ids)], rotations[list(ids)])
    if max(errors) > TOLERANCE_MM:
        raise ValueError(f"A three-pose model residual {max(errors):.1f} mm exceeds tolerance")
    held = [i for i in range(len(poses)) if i not in ids]
    withheld_errors = [float(np.linalg.norm(origins[i] + rotations[i] @ tip - center)) for i in held]
    return {"samples": len(poses), "fit_indices_one_based": [i+1 for i in ids],
            "additional_indices_one_based": [i+1 for i in held],
            "additional_A_prediction_errors_mm": withheld_errors,
            "additional_A_within_tolerance": max(withheld_errors) <= TOLERANCE_MM if held else None,
            "tip_offset_local_mm": tip.tolist(), "anchor_base_mm": center.tolist(),
            "fit_residuals_mm": errors.tolist(), "min_directional_excitation": strength,
            "motion_authorized": False}


def fit_pivot(a_poses):
    """Fit the fixed tip at A. Raise ValueError on weak geometry or inconsistent touch."""
    if len(a_poses) <= 3:
        return three_pose_pivot(a_poses)
    poses = [_pose(p) for p in a_poses]
    origins, rotations = map(np.stack, zip(*poses))
    tip, anchor, residuals, excitation = _estimate(origins, rotations)
    held_errors = []
    for i in range(len(poses)):
        keep = np.arange(len(poses)) != i
        partial_tip, partial_anchor, _, _ = _estimate(origins[keep], rotations[keep])
        held_errors.append(float(np.linalg.norm(origins[i] + rotations[i] @ partial_tip - partial_anchor)))
    if max(held_errors) > TOLERANCE_MM or residuals.max() > TOLERANCE_MM:
        raise ValueError(f"A repeat touches disagree: maximum independent error {max(held_errors):.1f} mm")
    return {
        "samples": len(poses),
        "tip_offset_local_mm": tip.tolist(),
        "anchor_base_mm": anchor.tolist(),
        "fit_residuals_mm": residuals.tolist(),
        "leave_one_out_mm": held_errors,
        "min_directional_excitation": excitation,
    }


def _tip_position(pose, offset):
    origin, rotation = _pose(pose)
    return origin + rotation @ offset


def build_survey(a_poses, contacts, *, paper_sha256, block_sha256, grid_points=None, three_pose=False):
    """Return a solve_paper_base survey, the pivot check, and optional measured cube height."""
    if not isinstance(contacts, dict) or not all(key in contacts for key in ("B", "P", "E")):
        raise ValueError("Need B, P, and independent E paper touches")
    pivot = three_pose_pivot(a_poses) if three_pose else fit_pivot(a_poses)
    offset = np.asarray(pivot["tip_offset_local_mm"])
    points = {"A": np.asarray(pivot["anchor_base_mm"])}
    for label in ("B", "P", "E"):
        points[label] = _tip_position(contacts[label], offset)

    # Same isotropic grid fit as the offline survey consumer. E never influences the fit.
    fit_labels = ("A", "B", "P")
    layout = GRID if grid_points is None else grid_points
    if not isinstance(layout, dict) or set(layout) != set(GRID):
        raise ValueError("Grid layout needs A, B, P, E")
    ij = np.asarray([layout[k] for k in (*fit_labels, "E")], dtype=float)
    if ij.shape != (4, 2) or not np.isfinite(ij).all():
        raise ValueError("Grid layout needs four finite 2D points")
    grid, check_grid = ij[:3], ij[3]
    edges = (grid[1:] - grid[0]).T
    if np.linalg.matrix_rank(edges) < 2:
        raise ValueError("Grid layout has collinear or coincident fit points")
    weights = np.linalg.solve(edges, check_grid - grid[0])
    if min(*weights, 1. - sum(weights)) <= 1.e-9:
        raise ValueError("Grid layout needs E strictly inside the A/B/P triangle")
    xyz = np.array([points[k] for k in fit_labels])
    centered = grid - grid.mean(axis=0)
    left, singular, right_t = np.linalg.svd(centered.T @ (xyz - xyz.mean(axis=0)), full_matrices=False)
    if singular[0] <= 0 or singular[1] < .01 * singular[0]:
        raise ValueError("A, B, P touches are collinear or coincident")
    basis = left @ right_t
    scale = singular.sum() / np.square(centered).sum()
    origin = xyz.mean(axis=0) - scale * grid.mean(axis=0) @ basis
    e_predicted = origin + scale * check_grid @ basis
    fit_error = np.linalg.norm(origin + scale * grid @ basis - xyz, axis=1)
    e_error = float(np.linalg.norm(e_predicted - points["E"]))
    if fit_error.max() > TOLERANCE_MM:
        raise ValueError(f"A/B/P do not form the marked grid triangle: error {fit_error.max():.1f} mm")
    if e_error > TOLERANCE_MM:
        raise ValueError(f"E independent paper check error {e_error:.1f} mm")

    def survey_point(label):
        return {"label": label, "grid_ij": list(layout[label]), "base_xyz_mm": points[label].tolist()}

    survey = {"paper_sha256": paper_sha256, "block_sha256": block_sha256,
              "fit": [survey_point(k) for k in fit_labels], "check": [survey_point("E")]}
    result = {"survey": survey, "pivot": pivot, "check_E_error_mm": e_error,
              "paper_fit_residuals_mm": fit_error.tolist(), "cube_height_mm": None}
    if "TOP" in contacts:
        top = _tip_position(contacts["TOP"], offset)
        normal = np.cross(*basis)
        if abs(normal[2]) < 1.e-6:
            raise ValueError("Cannot measure vertical height above a vertical paper plane")
        # Use E as our independently touched zero. Correct a slight lateral offset
        # between TOP and E for the measured table slope.
        displacement = top - points["E"]
        height = float(normal @ displacement / normal[2])
        if height <= 0:
            raise ValueError("TOP touch must be above the paper at E")
        result.update(cube_height_mm=height, top_base_mm=top.tolist(),
                      top_to_e_lateral_offset_mm=float(np.linalg.norm(displacement[:2])))
    return result
