"""Image-only features of a blue cube with a visible, brighter upper face.

Not a general object recognizer, metric pose estimator, or movement interface.
Finger alignment, hands, contact, table clearance and camera mounting are not
verified by this detector. Ambiguous/missing features never generate a target.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .vision import COLOR_RANGES, validate_workspace_roi


def _clip_above(polygon, slope, offset):
    result = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        da, db = a[1]-slope*a[0]-offset, b[1]-slope*b[0]-offset
        if da <= 0:
            result.append(a)
        if (da <= 0) != (db <= 0):
            result.append(a+(b-a)*da/(da-db))
    return np.asarray(result, np.float32)


def _face_boundary(gray, mask, box):
    x, y, w, h = box
    observations = []
    # The boundary must be supported across the interior of the same component,
    # with blue on BOTH sides; the outer silhouette cannot serve as this edge.
    for u in range(x+max(4, int(.18*w)), x+int(.82*w)):
        column = np.flatnonzero(mask[:, u])
        if not len(column):
            continue
        top = column[0]
        rows = np.arange(max(top+5, y+int(.12*h)), min(y+int(.65*h), y+h-7))
        rows = rows[(mask[rows-4, u] > 0) & (mask[rows+4, u] > 0)]
        if not len(rows):
            continue
        contrast = np.array([np.mean(gray[v-5:v-1, u-1:u+2])-np.mean(gray[v+2:v+6, u-1:u+2]) for v in rows])
        best = int(np.argmax(contrast))
        if contrast[best] >= 3.:
            observations.append([u, rows[best], contrast[best]])
    obs = np.asarray(observations, float)
    if len(obs) < max(10, int(.3*w)):
        return None
    # Robustly fit a near-horizontal boundary. This explicitly restricts the
    # supported wrist pose; a strongly rotated or unlit top face is rejected.
    winner = None
    for i in range(0, len(obs), 2):
        for j in range(i+max(4, len(obs)//3), len(obs), 2):
            slope = (obs[j, 1]-obs[i, 1])/(obs[j, 0]-obs[i, 0])
            if abs(slope) > .65:
                continue
            offset = obs[i, 1]-slope*obs[i, 0]
            good = abs(obs[:, 1]-slope*obs[:, 0]-offset) <= 2.
            score = (int(good.sum()), float(np.median(obs[good, 2])))
            if winner is None or score > winner[0]:
                winner = (score, good)
    if winner is None or winner[1].sum() < .65*len(obs):
        return None
    chosen = obs[winner[1]]
    slope, offset = np.polyfit(chosen[:, 0], chosen[:, 1], 1)
    residual = chosen[:, 1]-slope*chosen[:, 0]-offset
    if abs(slope) > .65 or np.ptp(chosen[:, 0]) < .45*w:
        return None
    return {'slope': float(slope), 'offset': float(offset),
            'line_rmse_px': float(np.sqrt(np.mean(residual**2))),
            'support_fraction': float(len(chosen)/len(obs)),
            'support_span_fraction_of_width': float(np.ptp(chosen[:, 0])/w),
            'median_gray_drop': float(np.median(chosen[:, 2])),
            'support_columns': len(chosen)}


def _ordered_quad(p):
    p = np.asarray(p, float).reshape(4, 2)
    p = p[np.argsort(np.arctan2(p[:, 1]-p[:, 1].mean(), p[:, 0]-p[:, 0].mean()))]
    p = np.roll(p, -np.argmin(p.sum(axis=1)), axis=0)
    if p[1, 0] < p[3, 0]:
        p = p[[0, 3, 2, 1]]
    return p


def _top_quadrilateral(polygon, boundary, box):
    """Extend straight silhouette sections across blurred/rounded cube corners."""
    x, y, w, h = box
    back_points = []
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        delta = b-a
        if abs(delta[0]) < max(5., .1*w) or abs(delta[1]/delta[0]) > .65:
            continue
        midpoint = (a+b)/2
        if boundary['slope']*midpoint[0]+boundary['offset']-midpoint[1] < 6:
            continue
        back_points.extend((a, b))
    if len(back_points) < 2:
        return None
    back_points = np.unique(np.asarray(back_points, np.float32), axis=0)
    if np.ptp(back_points[:, 0]) < .35*w:
        return None
    vx, vy, px, py = cv2.fitLine(back_points, cv2.DIST_HUBER, 0, .01, .01).ravel()
    back_line = np.array([-vy, vx, vy*px-vx*py], float)
    if abs(back_line[1]) < 1e-8 or np.max(abs(back_points@back_line[:2]+back_line[2])) > 1.5:
        return None
    back_y = -(back_line[0]*polygon[:, 0]+back_line[2])/back_line[1]
    below = polygon[:, 1] > back_y+3
    side_lines = []
    for select in (polygon[:, 0] < x+.18*w, polygon[:, 0] > x+.82*w):
        side = polygon[below & select]
        if len(side) < 2 or np.ptp(side[:, 1]) < 7:
            return None
        vx, vy, px, py = cv2.fitLine(side, cv2.DIST_HUBER, 0, .01, .01).ravel()
        side_lines.append(np.array([-vy, vx, vy*px-vx*py], float))
    front = np.array([-boundary['slope'], 1., -boundary['offset']])
    intersections = []
    for first, second in ((back_line, side_lines[0]), (back_line, side_lines[1]),
                          (front, side_lines[1]), (front, side_lines[0])):
        p = np.cross(first, second)
        if abs(p[2]) < 1e-8:
            return None
        intersections.append(p[:2]/p[2])
    quad = np.asarray(intersections, np.float32)
    if not cv2.isContourConvex(quad) or not np.isfinite(quad).all():
        return None
    if np.any(quad[:, 0] < x-4) or np.any(quad[:, 0] > x+w+3) or np.any(quad[:, 1] < y-4):
        return None
    intersection, _ = cv2.intersectConvexConvex(quad, cv2.convexHull(polygon))
    if intersection/max(abs(cv2.contourArea(quad)), 1.) < .85:
        return None
    return quad.astype(float)


def measure_wrist_cube(bgr, *, workspace_roi=None):
    if not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError('Expected uint8 BGR image')
    height, width = bgr.shape[:2]
    roi = validate_workspace_roi(workspace_roi, (width, height))
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros((height, width), np.uint8)
    for low, high in COLOR_RANGES['blue']:
        mask |= cv2.inRange(hsv, low, high)
    count, labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    candidates, rejected = [], []
    for index in range(1, count):
        x, y, w, h, area = map(int, stats[index])
        if area < 250:
            continue
        reason = None
        if x <= 1 or y <= 1 or x+w >= width-1 or y+h >= height-1:
            reason = 'clipped_component'
        elif roi is not None and not (roi[0] <= x and roi[1] <= y and x+w-1 <= roi[2] and y+h-1 <= roi[3]):
            reason = 'outside_workspace_roi'
        elif min(w, h) < 20 or not .55 <= w/h <= 1.75 or area/(w*h) < .6 or area > .2*width*height:
            reason = 'unsupported_component_shape'
        component = np.uint8(labels == index)*255
        contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contour = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(contour)
        hull_area = cv2.contourArea(hull)
        solidity = cv2.contourArea(contour)/hull_area if hull_area else 0.
        if solidity < .90:
            reason = 'irregular_or_occluded_component'
        summary = {'box_px': [x, y, w, h], 'whole_blue_centroid_px': centers[index].tolist(),
                   'component_area_px': area, 'solidity': float(solidity)}
        if reason:
            rejected.append({**summary, 'reason': reason})
        else:
            candidates.append((summary, component, hull))
    result = {'schema_version': 1, 'purpose': 'wrist_image_features_only',
              'image_size': [width, height], 'workspace_roi': list(roi) if roi is not None else None,
              'candidate_count': len(candidates), 'rejected_components': rejected,
              'status': 'absent' if not candidates else 'ambiguous' if len(candidates) > 1 else 'top_face_unresolved',
              'feature': None, 'usable_for_motion': False, 'metric_pose_available': False,
              'finger_pose_verified': False, 'camera_mount_verified': False,
              'hands_clear_verified': False, 'table_clearance_verified': False,
              'physical_grasp_verified': False,
              'limitations': ['Assumes one complete blue cube, visible brighter top and a near-horizontal top/front boundary.',
                              'Color/shape can match other objects; absent means no supported complete candidate, not proof that no cube exists.',
                              'No segmentation or pose estimate of fingers/hands; no table distance, contact, grasp or camera-mount verification.',
                              'Reference comparison requires comparable camera mounting, wrist pose, jaw opening, object and lighting.',
                              'Pixel center/area changes are not robot coordinates, millimetres, clearance or instructions to descend.']}
    if len(candidates) != 1:
        return result
    summary, component, hull = candidates[0]
    result['candidate'] = summary
    gray = cv2.GaussianBlur(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32), (3, 3), .8)
    boundary = _face_boundary(gray, component, summary['box_px'])
    if boundary is None:
        result['reason'] = 'No sufficiently supported internal top/front brightness boundary'
        return result
    polygon = _clip_above(hull.reshape(-1, 2), boundary['slope'], boundary['offset'])
    quad = _top_quadrilateral(polygon, boundary, summary['box_px']) if len(polygon) >= 4 else None
    if quad is None and len(polygon) >= 4:
        for epsilon in (1., 1.5, 2., 2.5, 3., 4.):
            approx = cv2.approxPolyDP(polygon, epsilon, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                quad = _ordered_quad(approx)
                break
    if quad is None:
        result['reason'] = 'Top polygon is not a supported quadrilateral'
        return result
    area = abs(cv2.contourArea(quad.astype(np.float32)))
    if not .10 <= area/summary['component_area_px'] <= .65 or np.ptp(quad[:, 1]) < 8:
        result['reason'] = 'Top-face area/height outside supported view range'
        return result
    q = np.column_stack([quad, np.ones(4)])
    intersection = np.cross(np.cross(q[0], q[2]), np.cross(q[1], q[3]))
    if abs(intersection[2]) < 1e-8:
        result['reason'] = 'Degenerate top-face quadrilateral'
        return result
    center = intersection[:2]/intersection[2]
    result['status'] = 'features_detected'
    result['feature'] = {'top_face_corners_px_TL_TR_BR_BL': quad.tolist(),
                         'top_face_center_px': center.tolist(), 'top_face_area_px2': float(area),
                         'back_edge_angle_deg': math.degrees(math.atan2(*(quad[1]-quad[0])[::-1])),
                         'boundary': boundary, 'pixel_uncertainty_allowance_px': 4.,
                         'uncertainty_kind': 'engineering allowance, not a calibrated confidence interval'}
    return result


def compare_wrist_images(current_bgr, reference_bgr, *, workspace_roi=None):
    current = measure_wrist_cube(current_bgr, workspace_roi=workspace_roi)
    reference = measure_wrist_cube(reference_bgr, workspace_roi=workspace_roi)
    comparison = {'available': False, 'usable_for_motion': False,
                  'finger_pose_verified': False, 'camera_mount_verified': False,
                  'meaning': 'Raw visual differences only, not a safe-alignment or descend decision'}
    if current['image_size'] != reference['image_size']:
        comparison['reason'] = 'image_size_changed'
    elif current['status'] != 'features_detected' or reference['status'] != 'features_detected':
        comparison['reason'] = 'current_or_reference_features_unavailable'
    else:
        a, b = current['feature'], reference['feature']
        delta = np.array(a['top_face_center_px'])-b['top_face_center_px']
        angle = (a['back_edge_angle_deg']-b['back_edge_angle_deg']+180) % 360-180
        comparison.update(available=True, center_delta_px=delta.tolist(),
                          center_distance_px=float(np.linalg.norm(delta)),
                          area_ratio=a['top_face_area_px2']/b['top_face_area_px2'],
                          back_edge_angle_delta_deg=float(angle))
    return {'schema_version': 1, 'current': current, 'reference': reference,
            'comparison': comparison, 'usable_for_motion': False}
