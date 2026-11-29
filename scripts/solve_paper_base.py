"""Offline paper-grid to SO-101 base survey; no IK or devices.

Run python -m scripts.solve_paper_base --vision vision.json --plane paper-result.json
--block block-result.json [--survey measured.json --cube-height-mm H --clearance-mm C].
Survey JSON requires paper_sha256, block_sha256, fit and check. Each point is
{"grid_ij":[i,j],"base_xyz_mm":[x,y,z]} on the same paper plane and robot base.
Use three or more noncollinear fit points enclosing the target and at least one
different, independently measured check point inside their hull. The cube height
is the measured base-vertical height above the paper at its footprint center;
clearance is additional height along base +Z. Use the original paper/base setup
and the same cube/view used in the elevated-feature calibration.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from arm_lab.real_vision import _inside
from scripts.evaluate_grid_plane import project


def nums(value, shape, label):
    x = np.asarray(value)
    if x.shape != shape or x.dtype.kind not in 'ifu' or not np.isfinite(x).all():
        raise ValueError(f'Invalid {label}: expected finite numeric shape {shape}')
    return x.astype(float)


def number(value, label):
    return float(nums(value, (), label))


def nonnegative(value, label):
    value = number(value, label)
    if value < 0:
        raise ValueError(f'Negative {label}')
    return value


def hull(points):
    return cv2.convexHull(np.asarray(points, dtype=np.float32)).reshape(-1, 2)


def observation(vision, plane, block):
    pitch = nums(plane['pitch_xy_mm_assumed'], (2,), 'nominal paper increments')
    if min(pitch) <= 0:
        raise ValueError('Invalid original paper coordinate increments')
    homography = nums(block['registered_top_pixel_to_paper_local_mm'], (3, 3), 'block calibration')
    if np.linalg.matrix_rank(homography) < 3:
        raise ValueError('Degenerate block calibration')
    fitted = block['registered_top_center_pixels']
    pixels = np.array([nums(fitted[k], (2,), f'block fit {k}') for k in 'ABCD'])
    support = hull(pixels)
    if abs(cv2.contourArea(support)) < 1:
        raise ValueError('Degenerate block image support')
    frames = vision['fixed']
    if not isinstance(frames, list) or len(frames) < 2:
        raise ValueError('Need multiple independent fixed-camera frames')
    prior_t, prior_count, source = None, None, None
    points = []
    for r in frames:
        health = r['health']
        t = number(r['received_at'], 'frame time')
        count = number(health['count'], 'frame counter')
        identity = (health['backend'], health['device'], tuple(health['size']))
        if ((source is not None and (source != identity or t <= prior_t or count <= prior_count))
                or health.get('error') or not 0 <= number(health['age_s'], 'frame age') <= 1.0):
            raise ValueError('Stale, repeated, unhealthy or mixed fixed-camera frames')
        prior_t, prior_count, source = t, count, identity
        if len(r['objects']) != 1 or r['objects'][0].get('color') != 'blue' or r['objects'][0].get('truncated') is not False:
            raise ValueError('Missing, ambiguous or clipped blue observation')
        x, y, width, height = nums(r['objects'][0]['box'], (4,), 'candidate box')
        u, v = nums(r['top_pixel'], (2,), 'observed top pixel')
        if not (0 < x <= u < x+width < identity[2][0] and 0 < y <= v < y+height < identity[2][1]):
            raise ValueError('Top feature is outside a complete image component')
        reg = r['registration']
        if number(reg['checks'], 'check count') < 7 or not 0 <= number(reg['max_error_grid'], 'registration error') <= .08:
            raise ValueError('Grid registration did not meet original check limits')
        ref = nums(r['reference_top_pixel'], (2,), 'registered feature pixel')
        paper = nums(r['paper_xy_mm'], (2,), 'paper observation')
        if r['within_fit_footprint'] is not True or not _inside(support, [ref]):
            raise ValueError('Top feature lies outside the original block calibration')
        homogeneous = homography @ [*ref, 1.]
        if abs(homogeneous[2]) < 1e-9 or not np.allclose(project([ref], homography)[0], paper, rtol=0, atol=.001):
            raise ValueError('Frame is inconsistent with supplied block calibration')
        points.append(paper / pitch)
    return np.array(points)


def survey_points(survey, name, minimum):
    rows = survey[name]
    if not isinstance(rows, list) or len(rows) < minimum:
        raise ValueError(f'Need at least {minimum} {name} survey points')
    grid = np.array([nums(x['grid_ij'], (2,), f'{name} grid') for x in rows])
    base = np.array([nums(x['base_xyz_mm'], (3,), f'{name} base point') for x in rows])
    return grid, base


def solve(vision, plane, block, survey, *, paper_sha256, block_sha256, cube_height_mm=None,
          clearance_mm=None, max_error_mm=3., max_spread_mm=3.):
    observed = observation(vision, plane, block)
    result = {'status': 'missing_survey', 'physical_validation': False, 'usable_for_motion': False,
              'frames': len(observed), 'median_grid_ij': np.median(observed, axis=0).tolist(),
              'paper_sha256': paper_sha256, 'block_sha256': block_sha256}
    if survey is None:
        return result
    if survey.get('paper_sha256') != paper_sha256 or survey.get('block_sha256') != block_sha256:
        raise ValueError('Survey does not identify the supplied paper and block calibrations')
    tolerance = nonnegative(max_error_mm, 'survey max residual (mm)')
    spread_limit = nonnegative(max_spread_mm, 'max observed spread (mm)')
    height = nonnegative(cube_height_mm, 'measured base-vertical cube height (mm)')
    clearance = nonnegative(clearance_mm, 'base-vertical tip clearance (mm)')
    if height == 0:
        raise ValueError('Measured cube height must be positive')
    fit, base = survey_points(survey, 'fit', 3)
    check, measured = survey_points(survey, 'check', 1)
    for values in (np.vstack([fit, check]), np.vstack([base, measured])):
        if len(np.unique(values, axis=0)) != len(values):
            raise ValueError('Duplicate survey point or fit/check overlap')
    center = fit.mean(axis=0)
    X, Y = fit - center, base - base.mean(axis=0)
    for axes in (X, Y):
        singular = np.linalg.svd(axes, compute_uv=False)
        if singular[0] <= 0 or singular[1] < .01 * singular[0]:
            raise ValueError('Collinear or ill-conditioned fit points')
    U, singular, Vt = np.linalg.svd(X.T @ Y, full_matrices=False)
    basis = U @ Vt
    scale = float(singular.sum() / np.square(X).sum())
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError('No positive metric scale')
    offset = base.mean(axis=0) - scale * center @ basis
    def transform(grid):
        return offset + scale * np.asarray(grid) @ basis
    fit_err = np.linalg.norm(transform(fit)-base, axis=1)
    check_err = np.linalg.norm(transform(check)-measured, axis=1)
    support = hull(fit)
    normal = np.cross(*basis)
    if normal[2] < 0:
        normal = -normal
    tilt = float(np.degrees(np.arccos(np.clip(normal[2], -1, 1))))
    result.update(pitch_mm_per_square=scale, unit_i_base=basis[0].tolist(), unit_j_base=basis[1].tolist(),
                  paper_origin_base_mm=offset.tolist(), upward_plane_normal_base=normal.tolist(), tilt_deg=tilt,
                  fit_residuals_mm=fit_err.tolist(), check_residuals_mm=check_err.tolist(),
                  max_residual_allowed_mm=tolerance, max_frame_spread_allowed_mm=spread_limit)
    criteria = []
    if not _inside(support, check):
        criteria.append('check outside surveyed fit hull')
    if not _inside(support, observed):
        criteria.append('observation outside surveyed fit hull')
    if max(fit_err.max(), check_err.max()) > tolerance:
        criteria.append('survey fit or independent check residual exceeds tolerance')
    spread = scale * float(np.max(np.linalg.norm(observed[:, None] - observed[None, :], axis=2)))
    result['max_observed_pair_distance_mm'] = spread
    if spread > spread_limit:
        criteria.append('target is unstable across frames')
    if normal[2] <= 1e-6:
        criteria.append('paper surface is vertical; base-vertical height is undefined')
    if criteria:
        result.update(status='rejected', reasons=criteria)
        return result
    foot = transform(result['median_grid_ij'])
    up = np.array([0., 0., 1.])
    result.update(status='geometry_computed', footprint_on_plane_base_xyz_mm=foot.tolist(),
                  cube_height_along_base_z_mm=height, clearance_along_base_z_mm=clearance,
                  cube_top_base_xyz_mm=(foot + height*up).tolist(),
                  tip_clearance_point_base_xyz_mm=(foot + (height+clearance)*up).tolist(),
                  interpretation='Footprint estimated from the existing same-cube top-feature calibration. '
                  'Height and clearance follow base +Z; camera, paper-to-base rigidity, TCP, reach and clearance are not verified.')
    return result


def read(path):
    payload = path.read_bytes()
    return json.loads(payload.decode('utf-8-sig')), hashlib.sha256(payload).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ('vision', 'plane', 'block'):
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--survey', type=Path)
    p.add_argument('--cube-height-mm', type=float)
    p.add_argument('--clearance-mm', type=float)
    p.add_argument('--max-error-mm', type=float, default=3.)
    p.add_argument('--max-spread-mm', type=float, default=3.)
    p.add_argument('--out', type=Path, help='Optional new JSON file')
    args = p.parse_args()
    try:
        vision, vh = read(args.vision)
        plane, ph = read(args.plane)
        block, bh = read(args.block)
        survey, sh = read(args.survey) if args.survey else (None, None)
        report = solve(vision, plane, block, survey, paper_sha256=ph, block_sha256=bh,
                       cube_height_mm=args.cube_height_mm, clearance_mm=args.clearance_mm,
                       max_error_mm=args.max_error_mm, max_spread_mm=args.max_spread_mm)
        report.update(vision_sha256=vh, survey_sha256=sh)
    except (ValueError, TypeError, KeyError, OSError, np.linalg.LinAlgError) as exc:
        report = {'status':'rejected', 'reason':str(exc), 'usable_for_motion':False}
    content = json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False)
    if args.out:
        with args.out.open('x', encoding='utf-8') as f:
            f.write(content+'\n')
    print(content)
    return 0 if report['status'] == 'geometry_computed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
