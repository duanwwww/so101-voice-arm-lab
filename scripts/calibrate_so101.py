"""SO-101 手动校准：请在真实 Windows PowerShell / Windows Terminal 内运行。

运行期间需托住卸力的机械臂，并在本终端按 Enter。范围记录使用 LeRobot
原有 msvcrt 控制台按键检测；不要使用管道、输出重定向或聊天工具代按 Enter。
仅 bus.connect()，不调用会使能扭矩的 robot.connect()/configure()。
原始设备数据先保存为 <out>.before.json；校准失败/中断不自动写回旧值。
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sys
from typing import Any, Callable

try:  # Support both `python -m scripts.calibrate_so101` and direct file execution.
    from scripts.so101_readonly import (
        ReadOnlyViolation, calibration_dict, compare_calibration, make_robot,
        validate_read_packet,
    )
except ModuleNotFoundError as exc:
    if exc.name != "scripts":
        raise
    from so101_readonly import (
        ReadOnlyViolation, calibration_dict, compare_calibration, make_robot,
        validate_read_packet,
    )


MOTOR_IDS = frozenset(range(1, 7))


def validate_calibration_write(address: int, data: bytes) -> int:
    """Only one calibration register, never a contiguous range of registers."""
    value = int.from_bytes(data, "little")
    if address in (9, 11, 31) and len(data) == 2 and 0 <= value <= 4095:
        # Offset (31) uses signed magnitude with sign bit 11 in this SDK.
        return value
    if address in (33, 40, 55) and len(data) == 1 and value == 0:
        # Position mode; torque OFF; EEPROM unlock. All other values are forbidden.
        return value
    raise ReadOnlyViolation(f"禁止写入地址 {address}，长度 {len(data)}，值 {value}")


def validate_calibration_packet(packet: Any) -> tuple[bytes, str, list[dict[str, int]]]:
    try:
        raw = bytes(packet)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ReadOnlyViolation("数据包不是合法字节序列") from exc
    if len(raw) < 6 or raw[:2] != b"\xff\xff":
        raise ReadOnlyViolation("无效帧头或长度")
    if raw[2] > 254 or raw[3] < 2 or len(raw) != raw[3] + 4:
        raise ReadOnlyViolation("不允许拼接包、残包或无效长度")
    if sum(raw[2:]) & 255 != 255:
        raise ReadOnlyViolation("校验和错误")
    instruction, params = raw[4], raw[5:-1]
    if instruction in (1, 2, 0x82):
        raw, operation = validate_read_packet(raw)
        ids = params[2:] if instruction == 0x82 else [raw[2]]
        if not set(ids) <= MOTOR_IDS:
            raise ReadOnlyViolation("只允许访问电机 ID 1 至 6")
        return raw, operation, []
    if instruction == 3:
        if raw[2] not in MOTOR_IDS or len(params) < 2:
            raise ReadOnlyViolation("无效 WRITE 目标或参数")
        value = validate_calibration_write(params[0], params[1:])
        return raw, "WRITE", [{"id": raw[2], "address": params[0], "value": value}]
    if instruction == 0x83:
        if raw[2] != 254 or len(params) < 4 or params[1] not in (1, 2):
            raise ReadOnlyViolation("无效 SYNC_WRITE 参数")
        address, width = params[:2]
        records = params[2:]
        if len(records) % (width + 1):
            raise ReadOnlyViolation("SYNC_WRITE 数据长度不完整")
        writes = []
        seen = set()
        for offset in range(0, len(records), width + 1):
            motor_id = records[offset]
            if motor_id not in MOTOR_IDS or motor_id in seen:
                raise ReadOnlyViolation("SYNC_WRITE 电机 ID 无效或重复")
            seen.add(motor_id)
            value = validate_calibration_write(address, records[offset + 1:offset + 1 + width])
            writes.append({"id": motor_id, "address": address, "value": value})
        return raw, "SYNC_WRITE", writes
    raise ReadOnlyViolation(f"禁止指令 0x{instruction:02x}")


class CalibrationPortGuard:
    def __init__(self, port_handler: Any):
        if port_handler.is_open:
            raise ReadOnlyViolation("必须在串口打开前安装守卫")
        self._write = port_handler.writePort
        self.calibration_writes_enabled = False
        self.sent: Counter[str] = Counter()
        self.writes: list[dict[str, int]] = []
        self.blocked: list[str] = []
        port_handler.writePort = self.write_port

    def write_port(self, packet: Any) -> int:
        try:
            raw, operation, writes = validate_calibration_packet(packet)
            if writes and not self.calibration_writes_enabled:
                raise ReadOnlyViolation("原始设备备份未落盘，禁止任何寄存器写入")
        except ReadOnlyViolation as exc:
            self.blocked.append(str(exc))
            raise
        # Record an attempted write even if the transport raises after a partial send.
        self.writes.extend(writes)
        count = self._write(raw)
        self.sent[operation] += 1
        return count

    def summary(self) -> dict[str, Any]:
        return {"packets_sent": dict(self.sent), "register_writes_attempted": self.writes,
                "blocked_packets": self.blocked, "calibration_writes_enabled": self.calibration_writes_enabled}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def persist_json(stream: Any, value: Any) -> None:
    stream.seek(0)
    json.dump(value, stream, ensure_ascii=False, indent=2)
    stream.write("\n")
    stream.truncate()
    stream.flush()
    os.fsync(stream.fileno())


def run_calibration(port: str, robot_id: str, output: Path,
                    robot_factory: Callable[[str, str], Any] = make_robot,
                    ask: Callable[[str], str] = input) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", robot_id):
        raise ValueError("--id 需为新的英文字母/数字/下划线/连字符名称（1 至 64 字符）")
    output = output.expanduser().resolve()
    backup_path = output.with_name(output.name + ".before.json")
    if output.exists() or backup_path.exists():
        raise FileExistsError("日志或原始备份已存在，请使用新的 --out 路径")
    output.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "started_at_utc": utc_now(), "port": port, "robot_id": robot_id,
        "status": "not_started", "backup_path": str(backup_path),
        "errors": [], "automatic_restore": False,
    }
    bus = guard = None
    with output.open("x+", encoding="utf-8") as log:
        try:
            robot = robot_factory(port, robot_id)
            calibration_path = Path(robot.calibration_fpath)
            report["new_calibration_path"] = str(calibration_path)
            if calibration_path.exists() or robot.calibration:
                raise FileExistsError("该 ID 已有标定，拒绝覆盖；请使用这台臂的新 ID")
            bus = robot.bus
            if bus.protocol_version != 0 or {m.id for m in bus.motors.values()} != MOTOR_IDS:
                raise RuntimeError("仅支持已审核的 SO-101、Feetech protocol 0、六电机 ID 1 至 6")
            guard = CalibrationPortGuard(bus.port_handler)
            if ask("请确认已清场、固定底座、托稳机械臂并接好电源。仅人工校准，不使能扭矩；中断不回滚。输入 开始校准 再 Enter，随后按 SDK 提示操作：").strip() != "开始校准":
                report["status"] = "cancelled_before_connect"
                return report
            report["status"] = "reading_original_state"
            persist_json(log, report)
            bus.connect()
            original = {
                "captured_at_utc": utc_now(), "port": port, "robot_id": robot_id,
                "device_calibration": calibration_dict(bus.read_calibration()),
                "motor_registers": {}, "raw_sdk_register_units": True,
            }
            for joint in bus.motors:
                original["motor_registers"][joint] = {
                    key: bus.read(key, joint, normalize=False)
                    for key in ("Torque_Enable", "Operating_Mode", "Lock", "Present_Position")
                }
            with backup_path.open("x+", encoding="utf-8") as backup:
                persist_json(backup, original)
            report["original_state_backup_persisted"] = True
            if any(values["Torque_Enable"] != 0 for values in original["motor_registers"].values()):
                raise RuntimeError("检测到仍有电机使能扭矩；停止于写入前，请先由现场人员处理")
            # Persist this state BEFORE enabling the narrow calibration write allowlist.
            report["status"] = "calibration_incomplete"
            persist_json(log, report)
            guard.calibration_writes_enabled = True
            robot.calibrate()
            # Freeze writes again before verification and disconnect.
            guard.calibration_writes_enabled = False
            report["device_calibration_after"] = calibration_dict(bus.read_calibration())
            with calibration_path.open(encoding="utf-8") as stored:
                saved = json.load(stored)
            report["calibration_comparison"] = compare_calibration(saved, report["device_calibration_after"])
            report["torque_after"] = {
                joint: bus.read("Torque_Enable", joint, normalize=False) for joint in bus.motors
            }
            if not report["calibration_comparison"]["matches_device_registers"]:
                raise RuntimeError("新标定文件与设备寄存器不一致，校准未通过核对")
            if any(report["torque_after"].values()):
                raise RuntimeError("结束检查发现扭矩未全部关闭；保持支撑并联系现场人员")
            report["status"] = "calibration_complete_verified"
            print("校准已完成并核对一致，六轴扭矩仍关闭。请继续托稳放置；本程序不会启动运动。")
        except (Exception, KeyboardInterrupt) as exc:
            report["status"] = "calibration_incomplete" if guard and guard.writes else "failed_before_calibration_writes"
            report["errors"].append(f"{type(exc).__name__}: {exc}")
            print(f"校准未完成：{exc}。未自动恢复旧标定；请保留日志，继续托稳机械臂。")
        finally:
            if guard is not None:
                guard.calibration_writes_enabled = False
            if bus is not None and bus.port_handler.is_open:
                try:
                    bus.disconnect(disable_torque=False)
                except (Exception, KeyboardInterrupt) as exc:
                    report["status"] = "calibration_incomplete"
                    report["errors"].append(f"Disconnect: {type(exc).__name__}: {exc}")
                    try:
                        bus.port_handler.closePort()
                    except Exception as close_exc:
                        report["errors"].append(f"Close: {type(close_exc).__name__}: {close_exc}")
            if guard is not None:
                report["transmit_guard"] = guard.summary()
            report["finished_at_utc"] = utc_now()
            persist_json(log, report)
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--id", required=True, help="本台设备的新校准标识；不覆盖任何已有 ID")
    parser.add_argument("--out", required=True, type=Path, help="新的 JSON 日志路径")
    args = parser.parse_args()
    if os.name != "nt" or not sys.stdin.isatty() or not sys.stdout.isatty():
        parser.error("请在真实 Windows PowerShell / Windows Terminal 中执行，不要使用管道或输出重定向")
    try:
        result = run_calibration(args.port, args.id, args.out)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(f"结果：{result['status']}；日志：{args.out.resolve()}")
    return 0 if result["status"] == "calibration_complete_verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())
