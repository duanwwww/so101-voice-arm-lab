"""Record a hand-guided grid survey. The only device interface is a read-only reader."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import threading
import time
import tkinter as tk
from tkinter import ttk

import numpy as np

from arm_lab.contact_survey import NEAR_GRID, TOLERANCE_MM, build_survey, three_pose_pivot
from scripts.contact_journal import load_previous
from scripts.contact_sample import ContactReader, build_stable_sample
from scripts.contact_view import ContactView


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def next_contact(records):
    poses = [r["pose"] for r in records if r["point"] == "A"]
    if len(poses) < 3:
        return "A", ""
    try:
        three_pose_pivot(poses)
    except ValueError as exc:
        return "A", str(exc)
    collected = {r["point"] for r in records}
    return next((p for p in ("B", "P", "E", "TOP") if p not in collected), "done"), ""


def derive(records, **hashes):
    a = [r["pose"] for r in records if r["point"] == "A"]
    rest = {r["point"]: r["pose"] for r in records if r["point"] != "A"}
    return build_survey(a, rest, grid_points=NEAR_GRID, three_pose=True, **hashes)


def assessment(records, **hashes):
    if not any(row["point"] == "E" for row in records):
        return None
    try:
        result = derive(records, **hashes)
    except ValueError as exc:
        return {"status": "model_review_required", "reason": str(exc), "motion_authorized": False}
    result["motion_authorized"] = False
    result["status"] = ("additional_A_disagreement" if result["pivot"]["additional_A_within_tolerance"] is False
                        else "independent_grid_check_passed")
    return result


def touch_disagreement(records, pose):
    """Smallest possible physical separation over all fixed tool offsets."""
    center = np.asarray(pose["origin_base_mm"])
    rotation = np.asarray(pose["rotation_base_from_tool"])
    for i, record in enumerate(records, 1):
        other = record["pose"]
        delta = center - other["origin_base_mm"]
        difference = rotation - other["rotation_base_from_tool"]
        offset = np.linalg.lstsq(difference, -delta, rcond=1.e-6)[0]
        distance = np.linalg.norm(delta + difference @ offset)
        if distance > 2 * TOLERANCE_MM:
            return f"在当前运动学模型下，两次 A（包括第 {i} 次）的最小差值为 {distance:.1f} mm。"
    return ""


class Monitor:
    def __init__(self, args):
        self.args = args
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.latest = None
        self.ok_at = 0.
        self.message = "正在核对设备校准并连接串口"
        self.thread = threading.Thread(target=self.run, daemon=True)

    def publish(self, row, message, acquired=0.):
        with self.lock:
            self.latest, self.message, self.ok_at = row, message, acquired

    def snapshot(self):
        with self.lock:
            fresh = time.monotonic() - self.ok_at < .25
            if self.latest is not None and not fresh:
                return None, "等待最新的连续稳定读数"
            return self.latest, self.message

    def run(self):
        while not self.stop.is_set():
            try:
                with ContactReader(self.args.course, self.args.port, self.args.robot_id) as reader:
                    frames = deque(maxlen=35)
                    while not self.stop.is_set():
                        try:
                            row = reader.read_state()
                        except (ValueError, RuntimeError) as exc:
                            frames.clear()
                            self.publish(None, f"等待有效读数：{exc}")
                            self.stop.wait(.12)
                            continue
                        now = time.monotonic()
                        frames.append(row)
                        while len(frames) > 1 and now - frames[0]["monotonic_s"] > .68:
                            frames.popleft()
                        try:
                            pose = build_stable_sample(list(frames), now=now)
                            if "origin_base_mm" not in pose:
                                pose["origin_base_mm"] = pose["origin_mm"]
                                pose["rotation_base_from_tool"] = pose["rotation"]
                            self.publish(pose, "六轴已卸力，读数稳定，可记录当前触点", now)
                        except ValueError as exc:
                            self.publish(None, f"等候指尖停稳：{exc}")
                        self.stop.wait(.035)
            except Exception as exc:
                self.publish(None, f"读数中断，正在重连：{exc}")
                self.stop.wait(1.5)


class Window:
    def __init__(self, root, args):
        self.root, self.args = root, args
        root.title("SO-101 近侧网格采集")
        self.hashes = {"paper_sha256": fingerprint(args.plane), "block_sha256": fingerprint(args.block)}
        self.records = []
        self.source = None
        if args.resume_from:
            hardware = json.loads((args.out / "start-registers.json").read_bytes())
            if (hardware["status"] != "read_complete" or not hardware["calibration_comparison"]["matches_device_registers"]
                    or hardware["port"] != args.port or hardware["robot_id"] != args.robot_id):
                raise ValueError("续采前的只读设备核对未通过")
            calibration_file = Path(hardware["local_calibration_path"])
            if json.loads(calibration_file.read_bytes()) != hardware["local_calibration"]:
                raise ValueError("校准文件在核对后发生改变")
            self.records, self.source = load_previous(args.resume_from, port=args.port, robot_id=args.robot_id,
                calibration_sha256=fingerprint(calibration_file), layout=NEAR_GRID, **self.hashes)
        self.point, self.problem = "A", ""
        self.log = args.out / "contacts.jsonl"
        # Each invocation owns a new journal. Existing measurements remain intact.
        self.events = self.log.open("x", encoding="utf-8")
        if self.source:
            self.journal({"event":"resume", "records":self.records, "source":self.source})
        self.monitor = Monitor(args)
        self.view = ContactView(args.plane, grid_points=NEAR_GRID)
        self.frame_seq = None
        self.picture = None
        self.last_action = 0.
        self.last_status = 0.
        self.feedback = tk.StringVar(value="A 用三个不同朝向估计指尖；B、P、E 和蓝块顶面各记录一次。")
        self.live = tk.StringVar()
        self.camera_status = tk.StringVar()
        self.instruction = tk.StringVar()
        box = ttk.Frame(root, padding=12)
        box.pack(fill="both", expand=True)
        ttk.Label(box, textvariable=self.instruction, font=("Microsoft YaHei UI", 13, "bold"), wraplength=650).pack(anchor="w")
        self.image_label = ttk.Label(box)
        self.image_label.pack(anchor="w", pady=3)
        ttk.Label(box, textvariable=self.camera_status, wraplength=640).pack(anchor="w")
        ttk.Label(box, textvariable=self.live, wraplength=640).pack(anchor="w", pady=3)
        ttk.Label(box, textvariable=self.feedback, wraplength=640).pack(anchor="w", pady=3)
        buttons = ttk.Frame(box)
        buttons.pack(anchor="w", pady=4)
        self.capture = ttk.Button(buttons, text="记录当前触点（空格）", command=self.mark, takefocus=False)
        self.capture.pack(side="left")
        ttk.Button(buttons, text="撤回上一个触点", command=self.undo, takefocus=False).pack(side="left", padx=10)
        root.bind("<KeyRelease-space>", lambda ev: (self.mark(), "break")[1])
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.progress()
        if self.source:
            self.persist(assessment(self.records, **self.hashes))
            if self.point != "A":
                poses = [r["pose"] for r in self.records if r["point"] == "A"]
                save(args.out / "pivot-review.json", three_pose_pivot(poses))
                self.feedback.set(f"已恢复 {len(poses)} 个 A 姿态，三姿态估计已完成，等待独立测点。")
        self.monitor.thread.start()
        self.view.start()
        self.tick()

    def journal(self, item):
        self.events.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
        self.events.flush()
        os.fsync(self.events.fileno())

    def progress(self):
        self.point, self.problem = next_contact(self.records)
        n = sum(r["point"] == "A" for r in self.records)
        tips = {"A": f"A 已存 {n} 次 ｜ 仍在同一个 A，轻触黄圈中心，停稳后按空格。" +
                ("抬起后改变腕部俯仰或滚转，再点回 A。" if n else "用固定侧夹指的同一硬角。"),
                "B": "A 的三个姿态已用于估计。碰一次近侧 B（A 左一格、下一格），按空格。",
                "P": "碰一次 P。用同一个指角轻触屏幕黄圈，停稳后按空格。",
                "E": "碰一次 E 的空纸面。E 在 A 正下方一格，停稳后按空格。",
                "TOP": "将蓝块中心放到新 E 右边约四分之一格，轻触蓝块顶面一次，按空格。",
                "done": "各次触点已保存，可以将机械臂放稳。"}
        self.instruction.set(tips[self.point])
        self.view.set_target(self.point)
        if self.problem:
            if "orientations" in self.problem:
                self.feedback.set("现有姿态无法区分指尖偏移的一个方向。可撤回并替换一个姿态。")
            else:
                self.feedback.set("现有模型无法解释这组 A 读数。数据已保存供排查。")

    def mark(self):
        now = time.monotonic()
        if now - self.last_action < .75 or self.point == "done":
            return
        self.last_action = now
        pose, message = self.monitor.snapshot()
        if pose is None:
            self.feedback.set(message)
            return
        frame = self.view.snapshot()
        if frame.target != self.point:
            self.feedback.set("正在切换到新的测量点。")
            return
        if self.records:
            prev = self.records[-1]["pose"]
            origin = np.linalg.norm(np.subtract(pose["origin_base_mm"], prev["origin_base_mm"]))
            cosine = (np.trace(np.asarray(prev["rotation_base_from_tool"]).T @ pose["rotation_base_from_tool"]) - 1) / 2
            if origin < 1.0 and np.degrees(np.arccos(np.clip(cosine, -1, 1))) < 3.:
                self.feedback.set("与上一次触点姿态相同，请按窗口提示移动后再记录。")
                return
        item = {"point": self.point, "pose": pose, "recorded_at": time.time(),
                "live_camera_registered": frame.valid, "view_message": frame.message,
                "reference_image_only": getattr(frame, "reference_only", False),
                "registered_target_pixel": getattr(frame, "target_uv", None) if frame.valid else None,
                "view_captured_monotonic_s": frame.captured,
                "contact_source": "human_mark", "camera_sequence": frame.sequence}
        if frame.png:
            filename = f"touch-{time.time_ns()}.png"
            (self.args.out / filename).write_bytes(frame.png)
            item["displayed_image"] = filename
        if self.point == "A":
            reason = touch_disagreement(self.records, pose)
            if reason:
                item["kinematic_disagreement"] = reason
        records = self.records + [item]
        result = assessment(records, **self.hashes)
        self.journal({"event": "mark", **item})
        self.records = records
        self.feedback.set(f"已保存 {self.point}。累计记录 {len(records)} 个姿态。")
        self.progress()
        self.persist(result)
        if result and result["status"] == "model_review_required":
            self.feedback.set("触点已保存，模型与实测不一致，已转入复核。")

    def undo(self):
        if not self.records:
            return
        removed = self.records[-1]["point"]
        self.journal({"event": "undo", "point": removed, "recorded_at": time.time()})
        self.records.pop()
        self.feedback.set(f"已撤回 {removed}。")
        self.progress()
        self.persist(assessment(self.records, **self.hashes))

    def persist(self, result):
        save(self.args.out / "survey-progress.json", {"stage":self.point, "records":self.records,
             "result":result, "layout":NEAR_GRID, "port":self.args.port, "robot_id": self.args.robot_id, **self.hashes})

    def tick(self):
        pose, message = self.monitor.snapshot()
        frame = self.view.snapshot()
        if frame.sequence != self.frame_seq:
            self.picture = tk.PhotoImage(data=frame.png, format="png") if frame.png else None
            self.image_label.configure(image=self.picture if self.picture else "")
            self.frame_seq = frame.sequence
        self.camera_status.set(frame.message)
        self.live.set(message)
        ready = pose is not None and frame.target == self.point and self.point != "done"
        self.capture.configure(text="记录当前触点（空格）" if frame.valid else "手动确认触点（相机未定位）")
        self.capture.configure(state="normal" if ready else "disabled")
        if time.monotonic() - self.last_status > 1.5:
            self.last_status = time.monotonic()
            try:
                save(self.args.out / "status.json", {"stage":self.point, "markers":len(self.records),
                     "stable":pose is not None, "view_registered":frame.valid, "ready":ready,
                     "layout":NEAR_GRID,"message":message, "updated":time.time()})
            except OSError:
                pass
        self.root.after(100, self.tick)

    def close(self):
        self.monitor.stop.set()
        self.view.close()
        self.monitor.thread.join(timeout=3)
        self.events.close()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("course", "plane", "block", "out"):
        parser.add_argument("--" + key, required=True, type=Path)
    parser.add_argument("--port", required=True)
    parser.add_argument("--robot-id", required=True)
    parser.add_argument("--resume-from", type=Path, help="Continue a stopped run with the same verified workstation")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    root = tk.Tk()
    Window(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
