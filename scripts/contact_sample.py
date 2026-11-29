"""Read passive SO-101 tool poses for a hand-guided contact survey."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
import time

import numpy as np

from scripts.so101_readonly import ReadOnlyPortGuard, calibration_dict, compare_calibration
from scripts.teach_so101 import prepare
from scripts.teaching_reader import JOINTS, TeachingReader


def build_stable_sample(frames, now=None):
    """Choose a representative measured pose from a contiguous stationary suffix."""
    now = time.monotonic() if now is None else now
    frames = list(frames)
    if len(frames) < 4:
        raise ValueError("等待读数停稳")
    times = np.asarray([row["monotonic_s"] for row in frames], dtype=float)
    gaps = np.diff(times)
    if (not np.isfinite(times).all() or not 0 <= now - times[-1] <= 0.2
            or np.min(gaps) <= 0 or np.max(gaps) > 0.25):
        raise ValueError("读数过期或不连续，等待新样本")
    if not 0.3 <= times[-1] - times[0] <= 0.85:
        raise ValueError("等待连续稳定的短时读数")
    for row in frames:
        for register in ("torque", "status"):
            if set(row[register]) != set(JOINTS) or any(row[register].values()):
                raise ValueError("电机报警、仍在保持或寄存器读数不完整")
    positions = np.asarray([[row["positions"][j] for j in JOINTS] for row in frames], dtype=float)
    origins = np.asarray([row["origin_base_mm"] for row in frames], dtype=float)
    rotations = np.asarray([row["rotation_base_from_tool"] for row in frames], dtype=float)
    if (origins.shape != (len(frames), 3) or rotations.shape != (len(frames), 3, 3)
            or not all(np.isfinite(values).all() for values in (positions, origins, rotations))):
        raise ValueError("位姿包含非有限值")
    # Keep the recorder's limits: body joints (degrees), jaw
    # (opening percentage) and FK origin (mm). An excursion starts a new window.
    joint_deltas = np.abs(positions[:, None] - positions[None, :]) / [1., 1., 1., 1., 1., 1.5]
    distances = np.linalg.norm(origins[:, None] - origins[None, :], axis=-1)
    disagreement = np.maximum(joint_deltas.max(axis=-1), distances / 2.)
    earlier, _ = np.nonzero(np.triu(disagreement > 1., k=1))
    start = int(earlier.max()) + 1 if earlier.size else 0
    if len(frames) - start < 4 or times[-1] - times[start] < .3:
        raise ValueError("当前读数尚未形成连续 0.3 秒的稳定区间")
    # The medoid is one complete measured frame, so R, position and joint angles
    # remain consistent. Prefer the latest of several identical central poses.
    cost = disagreement[start:, start:].sum(axis=1)
    selected = len(frames) - 1 - int(np.argmin(cost[::-1]))
    span = np.ptp(positions[start:], axis=0)
    xyz_span = float(distances[start:, start:].max())
    return dict(frames[selected], window_frames=frames, quality={
        "samples": len(frames) - start, "window_s": float(times[-1]-times[start]),
        "stable_start_index": start, "selected_frame_index": selected,
        "latest_monotonic_s": float(times[-1]), "origin_spread_mm": xyz_span,
        "max_joint_spread_deg": float(span[:5].max()), "gripper_spread_pct": float(span[5]),
    })


class ContactReader:
    def __init__(self, course_path: Path, port: str, robot_id: str):
        self.course_path = Path(course_path).resolve()
        self.port = port
        self.robot_id = robot_id
        self.bus = None
        self.guard = None
        self.reader = None
        self.metadata = {}

    def __enter__(self):
        config = {"serial_port": self.port, "calibration_id": self.robot_id}
        self.course, self.robot, self.arm = prepare(config, self.course_path)
        self.bus = self.robot.bus
        if self.bus.protocol_version != 0 or set(self.bus.motors) != set(JOINTS) or {
            motor.id for motor in self.bus.motors.values()
        } != set(range(1, 7)):
            raise ValueError("需要已核对的六轴 SO-101 从臂")
        self.guard = ReadOnlyPortGuard(self.bus.port_handler)
        try:
            self.bus.connect()
            local = calibration_dict(self.robot.calibration)
            comparison = compare_calibration(local, calibration_dict(self.bus.read_calibration()))
            if not comparison["matches_device_registers"] or set(local) != set(JOINTS):
                raise ValueError("本机校准文件与从臂寄存器不匹配")
            self.metadata = {
                "robot_id": self.robot_id, "port": self.port, "model_site": "gripperframe",
                "calibration_sha256": hashlib.sha256(self.robot.calibration_fpath.read_bytes()).hexdigest(),
                "calibration": local, "degree_normalization": True,
            }
            self.reader = TeachingReader(self.bus, attempts=1, budget_s=.22)
        except BaseException:
            self.close()
            raise
        return self

    def read_state(self):
        if self.reader is None:
            raise RuntimeError("采集器尚未连接")
        started = time.monotonic()
        timer = time.perf_counter()
        sample = self.reader.read(started)
        elapsed = time.perf_counter() - timer
        observed = time.monotonic()
        captured_at = datetime.now(timezone.utc).isoformat()
        for name in ("torque", "status"):
            nonzero = {j: v for j, v in sample[name].items() if v != 0}
            if nonzero:
                raise ValueError(f"{name} 有非零读数 {nonzero}")
        positions = sample["positions"]
        self.course.validate_calibrated_positions(positions, self.robot.calibration)
        q = self.arm.from_observation({f"{j}.pos": positions[j] for j in JOINTS})
        origin = (1000. * self.arm.fk(q)).tolist()
        rotation = self.arm.kin_data.site_xmat[self.arm.site].reshape(3, 3).tolist()
        return {
            "origin_base_mm": origin, "rotation_base_from_tool": rotation,
            "positions": positions, "status": sample["status"], "torque": sample["torque"],
            "monotonic_s": observed, "acquisition_start_monotonic_s": started,
            "host_register_read_duration_s": elapsed,
            "captured_at": captured_at,
        }

    def capture(self):
        frames = [self.read_state()]
        while frames[-1]["monotonic_s"] - frames[0]["monotonic_s"] < .35:
            time.sleep(.035)
            frames.append(self.read_state())
        return build_stable_sample(frames)

    def __exit__(self, exc_type, exc, tb):
        self.close()

    def close(self):
        self.reader = None
        if self.bus is not None and self.guard is not None and self.bus.port_handler.is_open:
            try:
                self.bus.disconnect(disable_torque=False)
            finally:
                if self.bus.port_handler.is_open:
                    self.bus.port_handler.closePort()
