"""RGB color candidates, with optional explicit colors and a full-frame workspace ROI."""
import cv2
import numpy as np

from .scene import WIDTH, HEIGHT, HALF_ZONE, STATIONS, TABLE_Z, HALF_BLOCK


COLOR_RANGES = {
    "red": (((0, 95, 50), (8, 255, 255)), ((171, 95, 50), (179, 255, 255))),
    "blue": (((95, 95, 50), (130, 255, 255)),),
    "yellow": (((20, 95, 50), (35, 255, 255)),),
}


def validate_colors(colors):
    """Return explicit supported colors; None preserves the legacy red-only mode."""
    if colors is None:
        return ("red",)
    if isinstance(colors, str):
        colors = (colors,)
    if not isinstance(colors, (list, tuple)) or not colors:
        raise ValueError("colors must select red, blue, or yellow")
    if any(not isinstance(color, str) or color not in COLOR_RANGES for color in colors):
        raise ValueError("Unsupported color; choose red, blue, or yellow")
    if len(set(colors)) != len(colors):
        raise ValueError("colors must not contain duplicates")
    return tuple(colors)


def validate_workspace_roi(roi, image_size=None):
    """Inclusive (left, top, right, bottom) in the original image; never crop or clip."""
    if roi is None:
        return None
    if not isinstance(roi, (list, tuple)) or len(roi) != 4 or any(
            isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) for value in roi):
        raise ValueError("workspace_roi must contain four integer pixel coordinates")
    left, top, right, bottom = map(int, roi)
    if left < 0 or top < 0 or right < left or bottom < top:
        raise ValueError("workspace_roi must be a non-negative, ordered pixel rectangle")
    if image_size is not None and (right >= image_size[0] or bottom >= image_size[1]):
        raise ValueError("workspace_roi lies outside the current image")
    return left, top, right, bottom


def station_rois(model, data):
    cid = model.camera("overhead").id
    eye = data.cam_xpos[cid]
    rot = data.cam_xmat[cid].reshape(3, 3)
    focal = HEIGHT / (2*np.tan(np.deg2rad(model.cam_fovy[cid])/2))

    def pixel(point):
        x, y, z = rot.T @ (np.asarray(point)-eye)
        return (round(WIDTH/2 + focal*x/-z), round(HEIGHT/2 - focal*y/-z))

    rois = {}
    for name, (x, y) in STATIONS.items():
        pixels = np.array([pixel((x+i*HALF_ZONE, y+j*HALF_ZONE, TABLE_Z+2*HALF_BLOCK))
                           for i in (-1, 1) for j in (-1, 1)])
        rois[name] = (*pixels.min(axis=0).tolist(), *pixels.max(axis=0).tolist())
    return rois


def detect(rgb, rois, *, colors=None, workspace_roi=None):
    """Detect full-image components; retain only boxes fully inside workspace_roi.

    Default output is unchanged. Explicit colors add a color field to each
    candidate; color is not an object identity or evidence of a graspable block.
    """
    selected = validate_colors(colors)
    workspace = validate_workspace_roi(workspace_roi, rgb.shape[1::-1])
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    objects = []
    for color in selected:
        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lower, upper in COLOR_RANGES[color]:
            mask |= cv2.inRange(hsv, lower, upper)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
        for (x, y, width, height, area), center in zip(stats[1:], centers[1:]):
            if area < 35:
                continue
            if workspace is not None:
                left, top, right, bottom = workspace
                if not (left <= x and x+width-1 <= right and top <= y and y+height-1 <= bottom):
                    continue
            slot = next((name for name, (l,t,r,b) in rois.items()
                         if l <= x and x+width-1 <= r and t <= y and y+height-1 <= b), None)
            obj = {"slot": slot, "pixel": np.rint(center).astype(int).tolist(),
                   "box": [int(x), int(y), int(width), int(height)]}
            if colors is not None:
                obj["color"] = color
            objects.append(obj)
    return {"objects": objects}


def tabletop_xy_mm(model, data, pixel):
    """Intersect the observed pixel ray with the calibrated top plane of a resting block."""
    camera = model.camera("overhead").id
    eye = data.cam_xpos[camera]
    rotation = data.cam_xmat[camera].reshape(3,3)
    focal = HEIGHT / (2*np.tan(np.deg2rad(model.cam_fovy[camera])/2))
    u, v = pixel
    ray = rotation @ np.array([(u-WIDTH/2)/focal, (HEIGHT/2-v)/focal, -1.0])
    distance = (TABLE_Z+2*HALF_BLOCK-eye[2])/ray[2]
    return ((eye+distance*ray)[:2]*1000).round(1).tolist()


def annotate(rgb, rois, scene):
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    for name, (l,t,r,b) in rois.items():
        cv2.rectangle(frame, (l,t), (r,b), (207,224,215), 1)
        cv2.putText(frame, name, (l,t-5), cv2.FONT_HERSHEY_SIMPLEX, .55, (246,246,246), 1, cv2.LINE_AA)
    for obj in scene["objects"]:
        x,y,w,h = obj["box"]
        cv2.rectangle(frame, (x,y), (x+w-1,y+h-1), (58,252,250), 2)
    cv2.putText(frame, "SO-101  |  SIM    +X forward = up", (12,24),
                cv2.FONT_HERSHEY_SIMPLEX, .54, (245,245,245), 1, cv2.LINE_AA)
    return frame
