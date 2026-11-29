"""Read-only SO-101 hand-guided teaching, using the existing course pose checks.

Run in a real Windows terminal with the course environment. No motor write is
permitted: ReadOnlyPortGuard remains installed through disconnect. Recording is
not motion commissioning or permission to replay the resulting joint path.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading
import time

import cv2
import httpx

from arm_lab.real_vision import CameraSource, RealVision
from arm_lab.teaching import JOINTS, TeachingTrace
from scripts.so101_readonly import ReadOnlyPortGuard, calibration_dict, compare_calibration
from scripts.teaching_reader import TeachingReader, SampleReadError


def load_course(path):
    path = Path(path).resolve()
    sys.path.insert(0, str(path))
    try:
        spec = importlib.util.spec_from_file_location("teaching_course_control", path / "control.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(path))


def save_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


class CameraEvidence:
    """Existing MJPEG previews and blue detector; no USB capture or robot access."""

    def __init__(self, streams):
        self.streams = streams
        self.latest = {}
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.threads = []

    def start(self):
        for name, url in self.streams.items():
            thread = threading.Thread(target=self.run, args=(name, url), daemon=True)
            thread.start()
            self.threads.append(thread)

    def run(self, name, url):
        source = CameraSource(mjpeg_url=url, timeout_s=1.5)
        vision = RealVision(source, colors=["blue"])
        while not self.stop.is_set():
            try:
                status = httpx.get(url.rsplit("/", 1)[0] + "/status", timeout=1.5,
                                   trust_env=False).json()
                if status.get("error") or status.get("age_s") is None or status["age_s"] > 1:
                    raise OSError(f"相机源画面异常：{status.get('error') or status.get('age_s')}")
                frame = source.read()
                scene, annotated = vision.analyze(frame)
                with self.lock:
                    self.latest[name] = (time.monotonic(), scene, frame.bgr, annotated)
            except Exception as exc:
                with self.lock:
                    self.latest[name] = (time.monotonic(), {"error": str(exc)}, None, None)
            self.stop.wait(0.3)
        source.close()

    def snapshot(self):
        with self.lock:
            current = dict(self.latest)
        for name in self.streams:
            if name not in current:
                raise ValueError(f"{name} 相机正在准备，请稍后再按标记键")
            captured, scene, frame, _ = current[name]
            if frame is None or time.monotonic() - captured > 1.5:
                raise ValueError(f"{name} 相机无新鲜画面：{scene.get('error', '过期')}")
        return current

    def save_marker(self, folder, name, snapshot):
        evidence = {}
        for camera, (captured, scene, raw, annotated) in snapshot.items():
            filename = f"{name}-{camera}.jpg"
            if not cv2.imwrite(str(folder / filename), raw):
                raise OSError(f"Cannot save {filename}")
            if not cv2.imwrite(str(folder / f"{name}-{camera}-blue.jpg"), annotated):
                raise OSError("Cannot save annotated frame")
            evidence[camera] = {"image": filename, "scene": scene,
                                "age_at_save_s": time.monotonic() - captured,
                                "timing": "asynchronous host receipts, not exposure-synchronized"}
        return evidence

    def close(self):
        self.stop.set()
        for thread in self.threads:
            thread.join(timeout=2)


def prepare(config, course_path):
    if importlib.metadata.version("lerobot") != "0.6.1":
        raise RuntimeError("请使用已配置的课程 LeRobot 0.6.1 环境")
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    course = load_course(course_path)
    robot = SO101Follower(SO101FollowerConfig(
        port=config["serial_port"], id=config["calibration_id"], use_degrees=True,
        cameras={}, disable_torque_on_disconnect=False,
    ))
    if not robot.calibration:
        raise ValueError("缺少本台机械臂的校准文件")
    arm = course.ArmModel()
    for i, name in enumerate(JOINTS[:5]):
        cal = robot.calibration[name]
        span = (cal.range_max - cal.range_min) * 2 * course.np.pi / 4095
        arm.limits[i, 0] = max(arm.limits[i, 0], -span / 2)
        arm.limits[i, 1] = min(arm.limits[i, 1], span / 2)
    return course, robot, arm


def record(config, course_path, folder):
    course, robot, arm = prepare(config, course_path)
    if robot.bus.protocol_version != 0 or {m.id for m in robot.bus.motors.values()} != set(range(1, 7)):
        raise ValueError("仅支持已核验的六轴 SO-101 / Feetech protocol 0")
    folder.mkdir(parents=True, exist_ok=False)
    guard = ReadOnlyPortGuard(robot.bus.port_handler)
    cameras = CameraEvidence({"tabletop": config["camera_url"], "wrist": config["wrist_camera_url"]})
    metadata = {"robot_id": robot.id, "serial_port": config["serial_port"], "target_color": "blue",
                "started_at_utc": datetime.now(timezone.utc).isoformat(),
                "calibration_sha256": hashlib.sha256(robot.calibration_fpath.read_bytes()).hexdigest(),
                "calibration": calibration_dict(robot.calibration), "camera_streams": cameras.streams,
                "course_control_sha256": hashlib.sha256((course_path / "control.py").read_bytes()).hexdigest(),
                "marker_images": {}, "image_directory": "attempt-01", "replay_authorized_by_this_file": False,
                "sample_timing": "host cycle start; sequential SDK register reads"}
    trace = TeachingTrace(metadata, record_status_warnings=True)
    reader = TeachingReader(robot.bus)
    result = {"status": "starting", "motor_writes": "forbidden_by_packet_guard"}
    paused = None
    attempt = 1
    image_folder = folder / metadata["image_directory"]
    image_folder.mkdir()
    previous_notice = None
    started = time.monotonic()

    def document():
        value = trace.as_dict()
        value.update(first_invalid_sample=result.get("first_invalid_sample"), replay_ready=False,
                     recording_status=result["status"],
                     recording_valid=trace.phase == "complete" and paused is None,
                     communication_events=deepcopy(reader.events))
        value["motor_status_clean"] = value["motor_status_clean"] and not bool(result.get("first_invalid_sample"))
        if paused:
            value.update(recording_valid=False, interruption=paused)
        return value

    def persist():
        result["reader_stats"] = dict(reader.stats)
        save_json(folder / "recording.json", document())
        save_json(folder / "status.json", result)

    def notice(message):
        nonlocal previous_notice
        if previous_notice != message:
            print("\n" + message, flush=True)
            previous_notice = message

    def suspend(exc):
        nonlocal paused, trace
        reason = f"{type(exc).__name__}: {exc}"
        if trace.phase == "waiting_home":
            # Only the preparatory stability window is discarded.
            trace = TeachingTrace(metadata, record_status_warnings=True)
            result.update(status="waiting_read_recovery", error=reason)
            notice("读取暂不可用，窗口继续检测；恢复后停稳并按 1。" + reason)
        elif trace.phase == "complete":
            result["monitor_warning"] = reason
            notice("已保存的示教保持不变；当前检测异常：" + reason)
        else:
            paused = reason
            result.update(status="paused_readonly", error=reason)
            notice("本段已保留，窗口继续只读检测。R 重新记录，X 退出；不会拼接缺失路径。" + reason)
        try:
            persist()
        except OSError as storage_error:
            result["storage_error"] = str(storage_error)
            notice("保存失败，继续只读检测：" + str(storage_error))

    try:
        robot.bus.connect()
        comparison = compare_calibration(calibration_dict(robot.calibration), calibration_dict(robot.bus.read_calibration()))
        if not comparison["matches_device_registers"]:
            raise ValueError("本地校准与电机不匹配")
        cameras.start()
        print("\n蓝色木块 · 卸力手动示教 · 持续只读检测")
        print("六轴卸力并读数正常后：1 中位开始，2 离桌位，3 抓取位保存。每次停稳约 1 秒。")
        print("保存后窗口继续检测。X 或 Ctrl+C 关闭；中断轨迹可按 R 另存旧段并重录。")
        print("张开夹爪，缓慢手动移动，指尖不碰桌面；软件不使能或卸力。\n", flush=True)
        result["status"] = "waiting_home"
        persist()
        shown = 0
        with (folder / "samples.jsonl").open("x", encoding="utf-8") as log, course.terminal_keys() as read_key:
            def read_sample():
                t = time.monotonic()-started
                try:
                    row = reader.read(t)
                except (ConnectionError, OSError, ValueError) as exc:
                    event = {"kind": "read_error", "t": t, "error": str(exc), "events": getattr(exc, "events", [])}
                    result.setdefault("first_read_error", event)
                    log.write(json.dumps(event) + "\n")
                    log.flush()
                    raise
                # Raw samples and failed-attempt evidence are written before validation.
                log.write(json.dumps(row) + "\n")
                log.flush()
                if any(row["status"].values()) or any(row["torque"].values()):
                    result.setdefault("first_invalid_sample", deepcopy(row))
                result["latest_sample_t"] = row["t"]
                return row

            while True:
                tick = time.monotonic()
                keys = course.read_key_batch(read_key)
                if "x" in keys or "\x03" in keys:
                    if trace.phase != "complete":
                        result["status"] = "cancelled_incomplete"
                    break
                try:
                    sample = read_sample()
                except (ConnectionError, OSError, ValueError) as exc:
                    suspend(exc)
                    time.sleep(0.1)
                    continue
                positions, torque, status = (sample[k] for k in ("positions", "torque", "status"))
                if "initial_registers" not in result:
                    result["initial_registers"] = {"Torque_Enable": torque, "Status": status}
                if any(status.values()):
                    notice(f"状态警告已记录，继续检测；恢复并停稳后才可标记：{status}")
                if "r" in keys and (paused is not None or trace.phase == "complete"):
                    try:
                        save_json(folder / f"attempt-{attempt:02}-incomplete.json", document())
                        attempt += 1
                        metadata = deepcopy(metadata)
                        metadata.update(marker_images={}, image_directory=f"attempt-{attempt:02}")
                        image_folder = folder / metadata["image_directory"]
                        image_folder.mkdir()
                        trace = TeachingTrace(metadata, record_status_warnings=True)
                        paused = None
                        result.update(status="waiting_home", attempt=attempt)
                        result.pop("last_marker", None)
                        notice("旧记录已单独保留；重新停稳在中位后按 1。")
                        persist()
                    except OSError as exc:
                        suspend(exc)
                if tick-shown >= 1:
                    text = " ".join(f"{positions[n]:+.1f}" for n in JOINTS[:5])
                    print(f"\r{result['status']} | 五轴° {text} | 爪 {positions['gripper']:.1f}%       ", end="", flush=True)
                    shown = tick
                if paused is not None or trace.phase == "complete":
                    time.sleep(max(0, 0.05-(time.monotonic()-tick)))
                    continue
                try:
                    trace.add_sample(sample["t"], positions, torque, status)
                    q = arm.from_observation({f"{n}.pos": positions[n] for n in JOINTS})
                    if trace.phase != "waiting_home":
                        course.validate_calibrated_positions(positions, robot.calibration)
                        course.check_real_posture(arm, q)
                    if result["status"] == "waiting_read_recovery":
                        result["status"] = trace.phase
                        notice("完整读取已恢复；需停稳并手动按键，窗口不会自动开始。")
                        persist()
                except (ValueError, course.ControlError) as exc:
                    suspend(exc)
                    time.sleep(0.05)
                    continue
                for key in keys:
                    if key not in ("1", "2", "3"):
                        continue
                    name = {"1": "home", "2": "hover", "3": "grasp"}[key]
                    try:
                        course.validate_calibrated_positions(positions, robot.calibration)
                        course.check_real_posture(arm, q)
                        if name == "home":
                            course.check_middle_position(arm, q, 10.0)
                        snapshots = cameras.snapshot()
                        trace.preview_marker(name)
                    except (ValueError, course.ControlError) as exc:
                        notice(f"尚未标记 {name}：{exc}；窗口继续检测。")
                        continue
                    try:
                        pictures = cameras.save_marker(image_folder, name, snapshots)
                        fresh = read_sample()
                        trace.add_sample(fresh["t"], fresh["positions"], fresh["torque"], fresh["status"])
                    except (ConnectionError, OSError, ValueError) as exc:
                        suspend(exc)
                        break
                    try:
                        fresh_q = arm.from_observation({f"{n}.pos": fresh["positions"][n] for n in JOINTS})
                        course.validate_calibrated_positions(fresh["positions"], robot.calibration)
                        course.check_real_posture(arm, fresh_q)
                        if name == "home":
                            course.check_middle_position(arm, fresh_q, 10.0)
                        trace.mark(name)
                    except (ValueError, course.ControlError) as exc:
                        notice(f"复读尚不能提交 {name}：{exc}；停稳后重新按键。")
                        continue
                    metadata["marker_images"][name] = pictures
                    result.update(status=trace.phase, last_marker=name)
                    if trace.phase == "complete":
                        warned = bool(trace.status_warnings or result.get("first_invalid_sample") or reader.events)
                        result["status"] = ("recorded_with_device_warnings_pending_review" if warned
                                            else "recorded_pending_path_review")
                    try:
                        persist()
                    except OSError as exc:
                        suspend(exc)
                        break
                    notice({"home": "中位已记录。缓慢移动到蓝块上方，停稳后按 2。",
                            "hover": "离桌位已记录。张开夹爪，缓慢下降对准蓝块，停稳后按 3。",
                            "grasp": "示教已保存，继续只读检测。可放到支撑处；X 关闭窗口中的程序。"}[name])
                time.sleep(max(0, 0.05-(time.monotonic()-tick)))
    except KeyboardInterrupt:
        if trace.phase != "complete":
            result["status"] = "cancelled_incomplete"
    except Exception as exc:
        # Configuration/initialization failures cannot be presented as a connected monitor.
        result.update(status="incomplete", error=f"{type(exc).__name__}: {exc}")
        print("\n初始化失败，未进入监测：", exc, flush=True)
    finally:
        if robot.bus.is_connected:
            try:
                ending = {name: robot.bus.sync_read(name, normalize=False, num_retry=2)
                          for name in ("Torque_Enable", "Status")}
                result["final_registers"] = ending
                if any(set(v) != set(JOINTS) for v in ending.values()) or any(ending["Torque_Enable"].values()):
                    result["final_read_warning"] = "结束读数不完整或存在非零扭矩"
            except Exception as exc:
                result["final_read_error"] = str(exc)
            try:
                robot.bus.disconnect(disable_torque=False)
            except Exception as exc:
                result.update(status="incomplete", disconnect_error=str(exc))
                try:
                    robot.bus.port_handler.closePort()
                except Exception as close_exc:
                    result["port_close_error"] = str(close_exc)
        try:
            cameras.close()
        except Exception as exc:
            result["camera_close_error"] = str(exc)
        result["transmit_guard"] = guard.summary()
        try:
            persist()
        except OSError as exc:
            print("无法保存最终文件：", exc, flush=True)
    print("\n结果：", result["status"], "\n目录：", folder, flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--course", type=Path, default=Path(__file__).resolve().parents[2] / "so101_lab_new")
    parser.add_argument("--check", action="store_true", help="Validate imports and local files without connecting")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8-sig"))
    if args.check:
        prepare(config, args.course.resolve())
        for name in ("camera_url", "wrist_camera_url"):
            CameraSource(mjpeg_url=config[name])
        print("离线检查通过：课程组件、校准文件与相机地址可加载；未连接设备。")
        return
    if os.name != "nt" or not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("请在真实 Windows 终端运行，勿通过管道或重定向输出进行示教")
    result = record(config, args.course.resolve(), args.out.resolve())
    return 0 if result["status"] in {"recorded_pending_path_review", "recorded_with_device_warnings_pending_review"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
