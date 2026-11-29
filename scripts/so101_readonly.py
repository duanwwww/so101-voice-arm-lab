"""Read SO-101 state without configuring motors or changing torque.

Run with the course environment's Python (LeRobot 0.6.1). This program never
calls robot.connect/configure/calibrate. Its SDK transmit guard accepts only
well-formed PING, READ and SYNC_READ packets, and stays installed until close.
This is a diagnostic snapshot, not a control or calibration command.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
import importlib.metadata
import json
from pathlib import Path
from typing import Any, Callable


ALLOWED_INSTRUCTIONS = {0x01: "PING", 0x02: "READ", 0x82: "SYNC_READ"}
REGISTERS = (
    "Present_Position", "Torque_Enable", "Present_Load", "Present_Current",
    "Status", "Present_Voltage", "Present_Temperature", "Moving",
)
CALIBRATION_FIELDS = ("id", "homing_offset", "range_min", "range_max")


class ReadOnlyViolation(RuntimeError):
    """Raised before the SDK can transmit a non-read command."""


def validate_read_packet(packet: Any) -> tuple[bytes, str]:
    """Validate one complete Feetech protocol 0/1 frame, failing closed."""
    try:
        raw = bytes(packet)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ReadOnlyViolation("Packet is not a byte sequence") from exc
    if len(raw) < 6 or raw[:2] != b"\xff\xff":
        raise ReadOnlyViolation("Invalid Feetech frame header/size")
    if raw[2] > 0xFE or raw[3] < 2 or len(raw) != raw[3] + 4:
        raise ReadOnlyViolation("Invalid motor ID or frame length")
    if (sum(raw[2:]) & 0xFF) != 0xFF:
        raise ReadOnlyViolation("Invalid frame checksum")
    instruction = raw[4]
    if instruction not in ALLOWED_INSTRUCTIONS:
        raise ReadOnlyViolation(f"Blocked instruction 0x{instruction:02x}")
    params = raw[5:-1]
    if instruction == 0x01 and (params or raw[2] == 0xFE):
        raise ReadOnlyViolation("PING must target one motor with no parameters")
    if instruction == 0x02:
        if len(params) != 2 or params[1] == 0 or raw[2] == 0xFE:
            raise ReadOnlyViolation("READ must have one address and a nonzero length")
        if params[0] + params[1] > 256:
            raise ReadOnlyViolation("READ exceeds register address range")
    if instruction == 0x82:
        if len(params) < 3 or raw[2] != 0xFE or params[1] == 0:
            raise ReadOnlyViolation("Invalid SYNC_READ parameters")
        ids = params[2:]
        if any(motor_id >= 0xFE for motor_id in ids) or len(set(ids)) != len(ids):
            raise ReadOnlyViolation("Invalid SYNC_READ motor IDs")
        if params[0] + params[1] > 256:
            raise ReadOnlyViolation("SYNC_READ exceeds register address range")
    return raw, ALLOWED_INSTRUCTIONS[instruction]


class ReadOnlyPortGuard:
    """Wrap the SDK's lowest transmit hook before any port is opened."""

    def __init__(self, port_handler: Any):
        if port_handler.is_open:
            raise ReadOnlyViolation("Install guard before opening the serial port")
        self._write = port_handler.writePort
        self.sent: Counter[str] = Counter()
        self.blocked: list[str] = []
        port_handler.writePort = self.write_port

    def write_port(self, packet: Any) -> int:
        try:
            raw, operation = validate_read_packet(packet)
        except ReadOnlyViolation as exc:
            self.blocked.append(str(exc))
            raise
        written = self._write(raw)
        self.sent[operation] += 1
        return written

    def summary(self) -> dict[str, Any]:
        return {"allowed_packets_sent": dict(self.sent), "blocked_packets": self.blocked}


def calibration_dict(calibration: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {name: asdict(value) if is_dataclass(value) else dict(value)
            for name, value in calibration.items()}


def compare_calibration(local: dict[str, Any], device: dict[str, Any]) -> dict[str, Any]:
    """Compare only fields represented in hardware, not software drive_mode."""
    differences = []
    for joint in sorted(set(local) | set(device)):
        for field in CALIBRATION_FIELDS:
            expected = local.get(joint, {}).get(field)
            actual = device.get(joint, {}).get(field)
            if expected != actual:
                differences.append({"joint": joint, "field": field,
                                    "local": expected, "device": actual})
    return {
        "local_file_loaded": bool(local),
        "matches_device_registers": bool(local) and bool(device) and not differences,
        "differences": differences,
        "note": "Matching registers alone do not establish the physical arm's identity or accuracy.",
    }


def make_robot(port: str, robot_id: str) -> Any:
    version = importlib.metadata.version("lerobot")
    if version != "0.6.1":
        raise RuntimeError(f"Audited LeRobot version is 0.6.1; found {version}")
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    return SO101Follower(SO101FollowerConfig(
        port=port, id=robot_id, cameras={}, disable_torque_on_disconnect=False,
    ))


def capture_report(port: str, robot_id: str, output: Path,
                   robot_factory: Callable[[str, str], Any] = make_robot) -> dict[str, Any]:
    """Reserve an exclusive log first; persist partial results on failure."""
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    # 'x' rejects old log paths BEFORE constructing a robot or opening a COM port.
    with output.open("x", encoding="utf-8") as stream:
        report: dict[str, Any] = {
            "started_at_utc": datetime.now(timezone.utc).isoformat(),
            "port": port, "robot_id": robot_id, "status": "started",
            "lerobot_version_required": "0.6.1", "raw_register_units": True,
            "register_units_note": "Raw SDK register values; no mm, degrees, ampere or volt conversion.",
            "motor_registers": {}, "errors": [],
        }
        bus = guard = None
        try:
            robot = robot_factory(port, robot_id)
            bus = robot.bus
            if bus.protocol_version != 0:
                raise RuntimeError("This SO-101 probe is audited for Feetech protocol 0 only")
            guard = ReadOnlyPortGuard(bus.port_handler)
            local = calibration_dict(robot.calibration)
            report["local_calibration_path"] = str(robot.calibration_fpath)
            report["local_calibration"] = local
            # Do not replace this with robot.connect(): it writes modes and torque.
            bus.connect()
            device = calibration_dict(bus.read_calibration())
            report["device_calibration"] = device
            report["calibration_comparison"] = compare_calibration(local, device)
            for joint in bus.motors:
                readings: dict[str, Any] = {}
                report["motor_registers"][joint] = readings
                for register in REGISTERS:
                    readings[register] = bus.read(register, joint, normalize=False)
            report["status"] = "read_complete"
        except (Exception, KeyboardInterrupt) as exc:
            report["status"] = "error"
            report["errors"].append(f"{type(exc).__name__}: {exc}")
        finally:
            if bus is not None and bus.port_handler.is_open:
                try:
                    # Default disconnect disables torque, so the explicit False is essential.
                    bus.disconnect(disable_torque=False)
                except (Exception, KeyboardInterrupt) as exc:
                    report["status"] = "error"
                    report["errors"].append(f"Disconnect: {type(exc).__name__}: {exc}")
                    try:
                        bus.port_handler.closePort()
                    except Exception as close_exc:
                        report["errors"].append(f"Close: {type(close_exc).__name__}: {close_exc}")
            if guard is not None:
                report["transmit_guard"] = guard.summary()
            report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Confirmed Windows COM port")
    parser.add_argument("--id", required=True, help="Existing calibration ID for this arm")
    parser.add_argument("--out", type=Path, required=True, help="New JSON log path; never overwritten")
    args = parser.parse_args()
    try:
        report = capture_report(args.port, args.id, args.out)
    except FileExistsError:
        parser.error("Output already exists; choose a new log filename. No port was opened.")
    print(json.dumps({"status": report["status"], "out": str(args.out.resolve()),
                      "calibration_comparison": report.get("calibration_comparison"),
                      "errors": report["errors"]}, ensure_ascii=False, indent=2))
    return 0 if report["status"] == "read_complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
