"""Local fixed-camera view for hand-guided grid touches. No robot interface."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
import threading
import time

import cv2
import httpx
import numpy as np

from arm_lab.real_vision import CameraSource
from arm_lab.vision import COLOR_RANGES
from scripts.evaluate_grid_block import register_paper, top_center
from scripts.evaluate_grid_plane import project


POINTS = {"A": (-1, -1), "B": (-2, 0), "P": (0, 1), "E": (-1, 0)}
MAX_AGE = 1.2


@dataclass(frozen=True)
class Frame:
    target: str
    valid: bool = False
    message: str = "正在定位网格"
    png: bytes | None = None
    sequence: int = 0
    captured: float = 0.
    target_uv: tuple[float, float] | None = None
    reference_only: bool = False


def marker(image, center, label, radius):
    p = tuple(np.rint(center).astype(int))
    yellow = (0, 242, 255)
    for color, width in (((18, 18, 18), 4), (yellow, 2)):
        cv2.circle(image, p, radius, color, width, cv2.LINE_AA)
    cv2.drawMarker(image, p, yellow, cv2.MARKER_CROSS, 6, 1, cv2.LINE_AA)
    x, y = p[0] + radius + 2, p[1] - radius
    for color, width in (((0, 0, 0), 4), (yellow, 1)):
        cv2.putText(image, label, (x,y), cv2.FONT_HERSHEY_SIMPLEX, .65, color, width, cv2.LINE_AA)


def scene(image, point=None, label=""):
    """Same fresh frame in the overview and its detail, with the tip area unobscured."""
    overview = cv2.resize(image, (352,264), interpolation=cv2.INTER_AREA)
    if point is None:
        return overview
    width, height = image.shape[1::-1]
    xy = np.asarray(point)
    marker(overview, xy*[352/width,264/height], label, 8)
    half = 55
    left, top = np.clip(np.rint(xy).astype(int)-half, [0,0], [width-2*half,height-2*half])
    detail = cv2.resize(image[top:top+2*half, left:left+2*half], (264,264))
    marker(detail, (xy-[left,top])*264/(2*half), label, 17)
    return np.hstack([overview, detail])


def png(image):
    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
    if not ok:
        raise OSError("画面编码失败")
    return data.tobytes()


def fixed_paper(reference, current, transform, plane):
    # The checked reference picture includes a unique hand-drawn square on the
    # right. The ruled intersections by themselves can match one whole grid cell off.
    current_to_ref = np.linalg.inv(np.asarray(plane["pixel_to_grid"])) @ transform
    aligned = cv2.warpPerspective(cv2.cvtColor(current,cv2.COLOR_BGR2GRAY), current_to_ref,
                                  reference.shape[::-1])
    region = np.s_[102:171, 439:509]
    correlation = cv2.matchTemplate(aligned[region], reference[region], cv2.TM_CCOEFF_NORMED)
    return float(correlation[0,0]) >= .45


def shifted_patch(reference, current, uv, radius, seed, search):
    """Limited displacement keeps periodic grid crossings from trading identities."""
    u, v = np.rint(uv).astype(int)
    x, y = np.array([u, v]) + seed
    patch = reference[v-radius:v+radius+1, u-radius:u+radius+1]
    area = current[y-radius-search:y+radius+search+1, x-radius-search:x+radius+search+1]
    if (patch.shape != (2*radius+1, 2*radius+1)
            or area.shape != (2*(radius+search)+1, 2*(radius+search)+1) or patch.std() < 3):
        return None, 0.
    score = cv2.matchTemplate(area, patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, offset = cv2.minMaxLoc(score)
    return np.asarray(uv) + seed + np.asarray(offset) - search, best


def visible_grid(reference, plane, image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    anchor = np.array([474,136])
    match, score = shifted_patch(reference, gray, anchor, 34, np.zeros(2, dtype=int), 16)
    if score < .53:
        raise ValueError("手绘方框无法定位")
    shift = np.rint(match-anchor).astype(int)

    def observations(rows):
        found = []
        for row in rows:
            point, confidence = shifted_patch(reference, gray, row["pixel"], 8, shift, 4)
            if confidence >= .67:
                found.append([row["pixel"], point])
        return np.asarray(found, dtype=np.float32).reshape(-1, 2, 2)

    fit = observations(plane["fit_crossings_frame0"])
    check = observations(plane["frames"][0]["checks"])
    if len(fit) < 5 or len(check) < 4:
        raise ValueError("可见网格不足")
    affine, inliers = cv2.estimateAffine2D(fit[:,0].copy(), fit[:,1].copy(), ransacReprojThreshold=1.5)
    if affine is None or inliers is None:
        raise ValueError("可见网格几何退化")
    good = fit[inliers.ravel().astype(bool),0]
    if len(good) < 5 or cv2.contourArea(cv2.convexHull(good)) < 2300:
        raise ValueError("可见网格集中在过小区域")
    predicted = check[:,0] @ affine[:,:2].T + affine[:,2]
    errors = np.linalg.norm(predicted-check[:,1], axis=1)
    scale = np.linalg.svd(affine[:,:2], compute_uv=False)
    if (np.min(scale)<.94 or np.max(scale)>1.06 or np.linalg.det(affine[:,:2])<=0
            or np.max(errors)>2.5 or np.median(errors)>1.25
            or np.linalg.norm(affine[:,:2] @ anchor + affine[:,2]-match)>2.5):
        raise ValueError("局部几何与独立检验不一致")
    transform = np.asarray(plane["pixel_to_grid"]) @ np.linalg.inv(np.vstack([affine,[0,0,1.]]))
    if not fixed_paper(reference, image, transform, plane):
        raise ValueError("手绘方框纹理核验失败")
    return transform, {"checks":len(check), "method":"可见网格", "max_check_px":float(errors.max())}


def locate(reference, plane, image, target, points, details=None):
    if image.shape[:2] != reference.shape or reference.shape != (480,640):
        raise ValueError("相机分辨率与标定不符")
    try:
        transform, quality = register_paper(reference, image, plane, (0,0,0,0))
        if not fixed_paper(reference, image, transform, plane):
            raise ValueError("右侧手绘方框被遮挡或纸张已移动")
    except (ValueError, cv2.error, np.linalg.LinAlgError):
        transform, quality = visible_grid(reference, plane, image)
    grid_to_image = np.linalg.inv(transform)
    if target == "TOP":
        foot = np.asarray(points.get("TOP", np.asarray(points["E"])+[.25,0]))
        xy = project([foot], grid_to_image)[0]
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        lower, upper = COLOR_RANGES["blue"][0]
        mask = cv2.inRange(hsv, lower, upper)
        components, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        centers = []
        for component in components:
            box = cv2.boundingRect(component)
            x,y,w,h = box
            if 8 <= w <= 40 and 8 <= h <= 45 and np.linalg.norm([x+w/2-xy[0],y+h/2-xy[1]]) <= 23:
                try:
                    centers.append(top_center(image, box)[0])
                except ValueError:
                    continue
        if len(centers) != 1:
            return False, "请把蓝块放在圈内，露出蓝色顶面中心", scene(image, xy, "E+")
        xy = centers[0]
    else:
        xy = project([points[target]], grid_to_image)[0]
    if details is not None:
        details.update(quality, target_uv=tuple(map(float, xy)))
    return True, f"固定相机实时画面 · 网格已核对（{quality['checks']} 个检验点）", scene(image, xy, target)


def reference_view(image):
    marked = image.copy()
    cv2.rectangle(marked, (0, 0), (marked.shape[1], 31), (35, 35, 35), -1)
    cv2.putText(marked, "REFERENCE / NOT LIVE", (10,22), cv2.FONT_HERSHEY_SIMPLEX,
                .65, (245,245,245), 2, cv2.LINE_AA)
    return png(marked)


class ContactView:
    def __init__(self, plane_path, grid_points=None):
        path = Path(plane_path)
        self.plane = json.loads(path.read_text(encoding="utf-8-sig"))
        self.reference = cv2.imread(str(path.parent/"fixed-00.jpg"), cv2.IMREAD_GRAYSCALE)
        if self.reference is None:
            raise ValueError("缺少固定相机标定参考画面")
        self.points = dict(POINTS if grid_points is None else grid_points)
        self.frame = Frame("A")
        self.last_reference = None
        self.target = "A"
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def set_target(self, point):
        with self.lock:
            if point != self.target:
                self.target = point
                self.frame = Frame(point, sequence=self.frame.sequence+1)
                self.last_reference = None

    def snapshot(self):
        with self.lock:
            if self.frame.png and not self.frame.reference_only and time.monotonic()-self.frame.captured > MAX_AGE:
                if self.last_reference is not None:
                    return replace(self.last_reference, sequence=-self.frame.sequence)
                return Frame(self.target, message="实时画面已过期，等待下一帧", sequence=-self.frame.sequence)
            return self.frame

    def close(self):
        self.stop.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2)

    def _run(self):
        url = "http://127.0.0.1:8782"
        source = CameraSource(mjpeg_url=url+"/stream.mjpg", timeout_s=.85)
        previous_count = -1
        with httpx.Client(trust_env=False, timeout=.85) as client:
            while not self.stop.is_set():
                with self.lock:
                    point = self.target
                start = time.monotonic()
                try:
                    details = {}
                    response = client.get(url+"/status")
                    response.raise_for_status()
                    health = response.json()
                    if (health["error"] or health["device"] != 2 or health["backend"] != "dshow"
                            or health["size"] != [640,480] or health["age_s"] is None
                            or not 0 <= health["age_s"] < .55 or health["count"] == previous_count):
                        raise ValueError("固定相机没有新的有效画面")
                    previous_count = health["count"]
                    img = source.read().bgr
                    start -= health["age_s"]
                    if point in self.points or point == "TOP":
                        try:
                            valid, message, view = locate(self.reference, self.plane, img, point, self.points, details)
                        except (cv2.error, ValueError, IndexError, np.linalg.LinAlgError):
                            valid, message, view = False, "纸面暂未定位", scene(img)
                    else:
                        valid, message, view = False, "采集完毕", scene(img)
                    candidate = Frame(point, valid, message, png(view), captured=start, target_uv=details.get("target_uv"))
                except (OSError, httpx.HTTPError, ValueError, KeyError, cv2.error):
                    candidate = Frame(point, message="等待固定相机的实时画面")
                with self.lock:
                    if self.target == point:
                        if candidate.valid:
                            self.last_reference = Frame(point, False, "上一次已定位的参考图 · 当前帧未确认",
                                                        reference_view(view), captured=start, reference_only=True)
                        elif self.last_reference is not None and point != "TOP":
                            candidate = replace(self.last_reference, message=candidate.message+" · 显示上次定位参考图")
                        self.frame = replace(candidate, sequence=self.frame.sequence+1)
                self.stop.wait(.10)
        source.close()
