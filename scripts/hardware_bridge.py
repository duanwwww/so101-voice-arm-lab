"""Exclusive SO-101 JSON-lines driver; run with the audited course Python.

Opening the process does not open a port. Send connect, then state. Movement
requires a separate {"op":"arm","confirm":true}. Body joints may hold their
pose; this entry point permits movement only of wrist_flex. The gripper is never
enabled or commanded. stdout is protocol JSON only. Every move must include the
control_generation read before planning as expected_generation.
Send heartbeat/state at least every second while armed. EOF or close attempts
a fresh-position hold, closes the port, and deliberately leaves torque enabled.
This bridge does not claim collision avoidance or Cartesian calibration.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
import importlib.metadata
import json
import math
import queue
import sys
import threading
import time
from typing import Any, Callable

try:
    from scripts.so101_readonly import make_robot, calibration_dict, compare_calibration, ReadOnlyViolation
    from scripts.calibrate_so101 import validate_calibration_packet
except ModuleNotFoundError as exc:
    if exc.name != "scripts":
        raise
    from so101_readonly import make_robot, calibration_dict, compare_calibration, ReadOnlyViolation
    from calibrate_so101 import validate_calibration_packet


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TICKS_PER_DEGREE = 4095 / 360


def prepare_driver_imports() -> None:
    """Initialize native driver dependencies before a thread blocks on stdin.

    On this Windows build the first NumPy native-extension import can wait until
    EOF if another thread is already blocked reading the persistent stdin pipe.
    Importing the audited driver first avoids that initialization deadlock. No
    robot is constructed and no serial port is opened here.
    """
    if importlib.metadata.version("lerobot") != "0.6.1":
        raise RuntimeError("Hardware bridge requires audited LeRobot 0.6.1")
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig  # noqa: F401


class BridgeError(RuntimeError):
    pass


class MotorStatusFault(BridgeError):
    """A hardware protection flag; sending a new goal may clear this protection."""


def decode_motor_status(value: int) -> dict[str, Any]:
    # STS register 65, not the protocol packet's transport/error return code.
    # https://docs.waveshare.com/Memory_Map_Explanation/ST_Servo_Memory_Map_Explanation
    flags = {1: "voltage", 2: "magnetic_encoder", 4: "temperature",
             8: "current", 32: "overload"}
    raw = int(value)
    return {"raw": raw, "flags": [label for bit, label in flags.items() if raw & bit],
            "unknown_bits": raw & ~sum(flags)}


class MotionPortGuard:
    """Read-only except for exact goals staged by the controller and explicit arm."""

    def __init__(self, port: Any, limits: dict[int, tuple[int, int]]):
        if port.is_open:
            raise BridgeError("Install guard before connect")
        self.transport = port.writePort
        self.limits = limits
        self.goals: dict[int, int] = {}
        self.enable_ids: set[int] = set()
        self.disable_ids: set[int] = set()
        self.goal_writes_blocked = False
        self.counts: Counter[str] = Counter()
        self.blocked: list[str] = []
        port.writePort = self.write

    def write(self, packet: Any) -> int:
        try:
            raw = bytes(packet)
            if len(raw) < 6 or raw[:2] != b"\xff\xff" or len(raw) != raw[3] + 4:
                raise ReadOnlyViolation("Malformed or multiple frames")
            if raw[3] < 2 or sum(raw[2:]) & 255 != 255:
                raise ReadOnlyViolation("Invalid length/checksum")
            opcode, params = raw[4], raw[5:-1]
            if opcode in (1, 2, 0x82):
                _, operation, _ = validate_calibration_packet(raw)
            else:
                if opcode == 3 and raw[2] in self.limits and len(params) >= 2:
                    address, writes = params[0], [(raw[2], params[1:])]
                elif opcode == 0x83 and raw[2] == 254 and len(params) >= 4 and params[1] in (1, 2):
                    address, width = params[:2]
                    values = params[2:]
                    if len(values) % (width + 1):
                        raise ReadOnlyViolation("Malformed sync write")
                    writes = [(values[i], values[i + 1:i + 1 + width])
                              for i in range(0, len(values), width + 1)]
                else:
                    raise ReadOnlyViolation(f"Forbidden opcode {opcode}")
                if len({motor for motor, _ in writes}) != len(writes):
                    raise ReadOnlyViolation("Duplicate target motor")
                for motor, data in writes:
                    if motor not in self.limits:
                        raise ReadOnlyViolation("Gripper and unknown motors are forbidden")
                    value = int.from_bytes(data, "little")
                    if address == 42 and len(data) == 2:
                        if self.goal_writes_blocked:
                            raise ReadOnlyViolation("Motor protection latched: all goal writes blocked")
                        if self.goals.get(motor) != value or not self.limits[motor][0] <= value <= self.limits[motor][1]:
                            raise ReadOnlyViolation("Goal is not the exact staged, calibrated target")
                    elif address in (40, 55) and len(data) == 1 and value == 1 and motor in self.enable_ids:
                        pass
                    elif address == 40 and len(data) == 1 and value == 0 and motor in self.disable_ids:
                        pass
                    else:
                        raise ReadOnlyViolation(f"Forbidden register/value {address}/{value}")
                operation = "WRITE" if opcode == 3 else "SYNC_WRITE"
            count = self.transport(raw)
            self.counts[operation] += 1
            return count
        except (ValueError, TypeError, IndexError, ReadOnlyViolation) as exc:
            self.blocked.append(str(exc))
            raise ReadOnlyViolation(str(exc)) from exc


class HardwareBridge:
    def __init__(self, port: str, robot_id: str, factory: Callable = make_robot,
                 clock: Callable[[], float] = time.monotonic, *,
                 movable_joints: tuple[str, ...] = ("wrist_flex",)):
        self.port, self.robot_id, self.factory, self.clock = port, robot_id, factory, clock
        self.robot = self.bus = self.guard = None
        self.armed = False
        self.calibrated = False
        self.enabled_joints: tuple[str, ...] = ()
        self.arm_baseline: dict[str, int] = {}
        self.hold_targets: dict[str, int] = {}
        self.movable_joints = tuple(movable_joints)
        if not self.movable_joints or any(joint not in JOINTS for joint in self.movable_joints):
            raise BridgeError("Invalid movement joint allowlist")
        self.control_generation = 0
        self.watchdog_latched = False
        self.snapshot: dict[str, Any] | None = None
        self.motion: dict[str, Any] | None = None
        self.fault: str | None = None
        self.fault_snapshot: dict[str, Any] | None = None
        self.protection_latched = False
        self.protection_snapshot: dict[str, Any] | None = None
        self.last_request = self.clock()
        self.last_tick = self.clock()
        self.speed_deg_s, self.max_delta_deg = 3.0, 3.0
        self.arm_middle_tolerance_deg = 20.0
        self.watchdog_s = 3.0
        self.stable_frames = 0
        self.closed = False
        self.release_receipt: dict[str, Any] | None = None

    def connected(self) -> bool:
        return self.bus is not None and self.bus.port_handler.is_open

    def refresh(self) -> dict[str, Any]:
        if not self.connected():
            raise BridgeError("Not connected")
        sampling_started = self.clock()
        raw = self.bus.sync_read("Present_Position", normalize=False)
        degrees = {}
        for joint in JOINTS:
            cal = self.calibration[joint]
            value = float(raw[joint])
            if not math.isfinite(value) or not cal["range_min"] <= value <= cal["range_max"]:
                raise BridgeError(f"Measured {joint} outside calibrated range")
            degrees[joint] = (value - (cal["range_min"] + cal["range_max"]) / 2) / TICKS_PER_DEGREE
        torque = self.bus.sync_read("Torque_Enable", normalize=False)
        voltage = self.bus.sync_read("Present_Voltage", normalize=False)
        load = self.bus.sync_read("Present_Load", normalize=False)
        current = self.bus.sync_read("Present_Current", normalize=False)
        temperature = self.bus.sync_read("Present_Temperature", normalize=False)
        # Status is read last so every successfully received nonzero value is
        # latched immediately, even in a state/heartbeat poll rather than tick().
        status = self.bus.sync_read("Status", normalize=False)
        self.snapshot = {"sampled_monotonic_s": self.clock(), "raw_position": raw,
                         "position_deg": degrees, "torque_enabled": torque, "device_status": status,
                         "voltage_raw": voltage, "load_raw": load, "current_raw": current,
                         "temperature_raw": temperature, "sampling_started_monotonic_s": sampling_started,
                         "sampling_note": "Sequential register reads, not one simultaneous physical measurement; status read last."}
        self.check_motor_protection("refresh", raise_on_fault=False)
        return self.snapshot

    def fault_record(self, message: str, stage: str) -> dict[str, Any]:
        return {"reason": message, "stage": stage, "recorded_monotonic_s": self.clock(),
                "control_generation": self.control_generation,
                "armed_joints": list(self.enabled_joints),
                "hold_targets_raw": deepcopy(self.hold_targets), "motion": deepcopy(self.motion),
                "actual": deepcopy(self.snapshot), "state_is_last_completed_poll": True,
                "decoded_status": {joint: decode_motor_status(value)
                                   for joint, value in (self.snapshot or {}).get("device_status", {}).items()}}

    def latch_fault(self, message: str, stage: str) -> None:
        # Retain the FIRST trigger state even if later polling/holding changes registers.
        if self.fault_snapshot is None:
            self.fault_snapshot = self.fault_record(message, stage)
        self.fault = message

    def check_motor_protection(self, stage: str, *, raise_on_fault: bool = True) -> None:
        nonzero = {joint: int(value) for joint, value in self.snapshot["device_status"].items() if value}
        if nonzero:
            message = f"Nonzero motor fault status: {nonzero}; protection latched, no goal rewrite"
            if self.protection_snapshot is None:
                self.protection_snapshot = self.fault_record(message, stage)
            self.latch_fault(message, stage)
            if not self.protection_latched:
                self.cancel_trajectory("failed_protection_latched")
            self.protection_latched = True
            self.guard.goal_writes_blocked = True
            self.guard.goals = {}
        if self.protection_latched and raise_on_fault:
            raise MotorStatusFault(self.fault or "Motor protection remains latched")

    def health_check(self) -> None:
        self.check_motor_protection("health_check")
        if self.snapshot["torque_enabled"].get("gripper") != 0:
            raise BridgeError("Gripper torque must remain disabled for this initial integration")
        if self.armed and any(self.snapshot["torque_enabled"][joint] != 0
                              for joint in JOINTS if joint not in self.enabled_joints):
            raise BridgeError("A joint outside the explicit arm selection has torque enabled")
        if self.armed:
            for joint in self.enabled_joints:
                if joint not in self.hold_targets:
                    raise BridgeError(f"No staged holding target for {joint}")
                error = abs(self.snapshot["raw_position"][joint] - self.hold_targets[joint])
                if error > 2 * TICKS_PER_DEGREE:
                    raise BridgeError(f"{joint} holding/tracking error exceeds 2 degrees")

    def write_goals(self, targets: dict[str, int]) -> None:
        if self.protection_latched:
            raise MotorStatusFault("Motor protection latched: cannot rewrite Goal_Position")
        self.guard.goals = {self.calibration[name]["id"]: int(value) for name, value in targets.items()}
        try:
            self.bus.sync_write("Goal_Position", targets, normalize=False)
            self.hold_targets.update({joint: int(value) for joint, value in targets.items()})
        finally:
            self.guard.goals = {}

    def cancel_trajectory(self, status: str) -> None:
        # Invalidate pending plans and cancel motion BEFORE any fallible serial I/O.
        self.control_generation += 1
        if self.motion:
            if self.motion["status"] == "running" or status == "failed":
                self.motion["status"] = status
            self.motion["hold_registers_verified"] = False

    def update_encoder_delta(self) -> None:
        if self.motion and self.snapshot:
            for joint in self.motion["joints"]:
                delta = (self.snapshot["raw_position"][joint] - self.motion["start_raw"][joint]) / TICKS_PER_DEGREE
                self.motion["actual_delta_deg"][joint] = delta
                self.motion["encoder_delta_deg"][joint] = delta

    def hold(self, status: str = "paused") -> dict[str, Any]:
        self.cancel_trajectory(status)
        if self.protection_latched:
            if self.motion:
                self.motion["status"] = "failed_protection_latched"
            raise MotorStatusFault("Motor protection latched: hold cancelled without rewriting Goal_Position")
        try:
            self.refresh()
            self.update_encoder_delta()
            self.check_motor_protection("hold")
            if self.armed:
                targets = {joint: int(self.snapshot["raw_position"][joint]) for joint in self.enabled_joints}
                self.write_goals(targets)
                actual_goals = self.bus.sync_read("Goal_Position", list(self.enabled_joints), normalize=False)
                if any(actual_goals[joint] != target for joint, target in targets.items()):
                    raise BridgeError("Hold register readback mismatch")
            if self.motion:
                self.motion["hold_registers_verified"] = self.armed
        except MotorStatusFault:
            if self.motion:
                self.motion["status"] = "failed_protection_latched"
            raise
        except Exception as exc:
            self.latch_fault(f"{self.fault + '; ' if self.fault else ''}hold unconfirmed: {type(exc).__name__}: {exc}", "hold")
            if self.motion:
                self.motion["status"] = "failed_hold_unconfirmed"
            raise
        return self.public_state()

    def public_state(self) -> dict[str, Any]:
        return {"connected": self.connected(), "armed": self.armed,
                "calibrated": self.calibrated,
                "armed_joints": list(self.enabled_joints),
                "movable_joints": list(self.movable_joints),
                "control_generation": self.control_generation,
                "hold_targets_raw": dict(self.hold_targets),
                "joint_angles_deg": self.snapshot["position_deg"] if self.snapshot else {},
                "raw_positions": self.snapshot["raw_position"] if self.snapshot else {},
                "torques": self.snapshot["torque_enabled"] if self.snapshot else {},
                "voltage_raw": self.snapshot["voltage_raw"] if self.snapshot else {},
                "measurement_source": "servo encoders and stored calibration; not independent physical metrology",
                "enabled_joints": list(self.enabled_joints), "arm_baseline_raw": self.arm_baseline,
                "calibration_id": self.robot_id, "actual": self.snapshot,
                "motion": self.motion, "fault": self.fault,
                "fault_snapshot": deepcopy(self.fault_snapshot),
                "protection_latched": self.protection_latched,
                "protection_snapshot": deepcopy(self.protection_snapshot),
                "release_receipt": deepcopy(self.release_receipt),
                "limits": {"max_single_joint_delta_deg": self.max_delta_deg,
                           "max_total_deviation_from_arm_pose_deg": self.max_delta_deg,
                           "command_speed_deg_s": self.speed_deg_s,
                           "arm_middle_tolerance_deg": self.arm_middle_tolerance_deg,
                           "gripper_commands_allowed": False,
                           "collision_avoidance": False}}

    def handle(self, request: dict[str, Any]) -> dict[str, Any]:
        op = request.get("op")
        if op not in ("release", "pause", "hold", "stop", "close") and self.armed and self.connected() and not self.watchdog_latched and self.clock() - self.last_request > self.watchdog_s:
            self.watchdog_latched = True
            self.hold("watchdog_paused")
        self.last_request = self.clock()
        self.watchdog_latched = False
        if op == "connect":
            if self.closed:
                raise BridgeError("Bridge already closed; torque may remain enabled, inspect before a new session")
            if self.connected():
                return self.public_state()
            self.robot = self.factory(self.port, self.robot_id)
            self.bus = self.robot.bus
            self.calibration = calibration_dict(self.robot.calibration)
            if not self.calibration or self.bus.protocol_version != 0:
                raise BridgeError("Verified local calibration and Feetech protocol 0 required")
            if any(joint not in self.calibration for joint in JOINTS):
                raise BridgeError("Calibration lacks required body joints")
            for expected_id, joint in enumerate((*JOINTS, "gripper"), 1):
                cal = self.calibration.get(joint, {})
                if cal.get("id") != expected_id or not 0 <= cal.get("range_min", -1) < cal.get("range_max", -1) <= 4095:
                    raise BridgeError("Calibration motor IDs or raw ranges are invalid")
            limits = {self.calibration[joint]["id"]:
                      (self.calibration[joint]["range_min"], self.calibration[joint]["range_max"])
                      for joint in JOINTS}
            self.guard = MotionPortGuard(self.bus.port_handler, limits)
            try:
                self.bus.connect()
                device = calibration_dict(self.bus.read_calibration())
                if not compare_calibration(self.calibration, device)["matches_device_registers"]:
                    raise BridgeError("Calibration file differs from this device")
                self.calibrated = True
                self.refresh()
                return self.public_state()
            except BaseException:
                if self.connected():
                    self.bus.disconnect(disable_torque=False)
                raise
        if op == "close":
            return self.close()
        if not self.connected():
            raise BridgeError("Send connect first")
        if op == "release":
            if request.get("confirm_supported") is not True:
                raise BridgeError("Explicit confirm_supported=true is required before torque release")
            self.cancel_trajectory("released")
            self.release_receipt = {"confirmed": False, "body_torque_zero": False,
                                    "requested_monotonic_s": self.clock(), "torques": None}
            self.guard.disable_ids = {self.calibration[joint]["id"] for joint in JOINTS}
            try:
                # Do not call disable_torque(): it also writes Lock. Never touch gripper.
                for joint in JOINTS:
                    self.bus.write("Torque_Enable", joint, 0, normalize=False)
                torques = self.bus.sync_read("Torque_Enable", normalize=False)
                self.release_receipt["torques"] = dict(torques)
                self.release_receipt["verified_monotonic_s"] = self.clock()
                if self.snapshot is not None:
                    self.snapshot["torque_enabled"] = dict(torques)
                    self.snapshot["torque_readback_monotonic_s"] = self.clock()
                if any(torques.get(joint) != 0 for joint in JOINTS):
                    raise BridgeError("Body torque release not confirmed by motor readback")
                self.armed = False
                self.enabled_joints = ()
                self.release_receipt["body_torque_zero"] = True
                self.release_receipt["confirmed"] = all(torques.get(joint) == 0 for joint in (*JOINTS, "gripper"))
                # Preserve fault/protection and the original arm baseline. Gripper
                # nonzero is reported honestly; this operation never commands it.
                return self.public_state()
            except Exception as exc:
                self.latch_fault(f"{self.fault + '; ' if self.fault else ''}release unconfirmed: {type(exc).__name__}: {exc}", "release")
                raise
            finally:
                self.guard.disable_ids = set()
        if op in ("state", "heartbeat"):
            self.refresh()
            return self.public_state()
        if op == "arm":
            if request.get("confirm") is not True:
                raise BridgeError("Explicit arm confirm=true required")
            if self.fault:
                raise BridgeError("Latched fault requires physical inspection; arm cannot clear it")
            if self.armed:
                return self.public_state()
            selected = request.get("joints", ["wrist_flex"])
            if not isinstance(selected, list) or not selected or any(joint not in JOINTS for joint in selected) or len(set(selected)) != len(selected):
                raise BridgeError("arm joints must be a nonempty unique list of body joint names")
            self.refresh()
            self.health_check()
            outside_middle = {joint: self.snapshot["position_deg"][joint] for joint in JOINTS
                              if abs(self.snapshot["position_deg"][joint]) > self.arm_middle_tolerance_deg}
            if outside_middle:
                raise BridgeError(f"Initial arm requires all five body joints within +/-{self.arm_middle_tolerance_deg:g} degrees of calibrated middle: {outside_middle}")
            if any(self.snapshot["torque_enabled"].values()):
                raise BridgeError("Initial arm requires all motor torques already OFF")
            modes = self.bus.sync_read("Operating_Mode", selected, normalize=False)
            if any(modes.values()):
                raise BridgeError("Body motor mode is not position; bridge will not reconfigure it")
            targets = {joint: int(self.snapshot["raw_position"][joint]) for joint in selected}
            self.write_goals(targets)
            readback = self.bus.sync_read("Goal_Position", selected, normalize=False)
            self.refresh()
            if any(readback[joint] != targets[joint] or
                   abs(self.snapshot["raw_position"][joint] - targets[joint]) > 5 for joint in selected):
                raise BridgeError("Pose moved during hold staging; support arm and retry")
            # From this point an interrupted enable may leave some joints active.
            self.armed = True
            self.enabled_joints = tuple(selected)
            if not self.arm_baseline:
                self.arm_baseline = {joint: targets.get(joint, int(self.snapshot["raw_position"][joint])) for joint in JOINTS}
            self.guard.enable_ids = {self.calibration[joint]["id"] for joint in selected}
            try:
                self.bus.enable_torque(selected)
                self.refresh()
                self.health_check()
                if any(self.snapshot["torque_enabled"][joint] != 1 for joint in selected):
                    raise BridgeError("Torque enable readback failed; keep physical support")
            except Exception as exc:
                self.latch_fault(f"Arm failed: {type(exc).__name__}: {exc}", "arm")
                self.cancel_trajectory("failed")
                raise
            finally:
                self.guard.enable_ids = set()
            self.last_tick = self.clock()
            return self.public_state()
        if op in ("pause", "hold", "stop"):
            return self.hold()
        if op in ("move_joint", "move_joints"):
            expected = request.get("expected_generation")
            if isinstance(expected, bool) or not isinstance(expected, int) or expected != self.control_generation:
                raise BridgeError("Missing/stale expected_generation; read state and plan again")
            if not self.armed or self.fault:
                raise BridgeError("Arm must be explicitly enabled and free of faults")
            if self.motion and self.motion["status"] == "running":
                raise BridgeError("Motion active; pause or wait before sending another move")
            deltas = {request.get("joint"): request.get("delta_deg")} if op == "move_joint" else request.get("delta_deg")
            if not isinstance(deltas, dict) or not deltas:
                raise BridgeError("move_joints delta_deg must be a nonempty joint-to-degrees object")
            for joint, delta in deltas.items():
                if joint not in self.enabled_joints:
                    raise BridgeError("Only explicitly armed body joints may move; gripper is refused")
                if joint not in self.movable_joints:
                    raise BridgeError("This joint is enabled only for holding; motion is not permitted")
                if isinstance(delta, bool) or not isinstance(delta, (int, float)) or not math.isfinite(delta) or not 0 < abs(delta) <= self.max_delta_deg:
                    raise BridgeError("Each delta_deg must be finite, nonzero, and within +/-3 degrees")
            self.refresh()
            self.health_check()
            if any(self.snapshot["torque_enabled"][name] != 1 for name in self.enabled_joints):
                raise BridgeError("Body motor torque changed; stop and inspect")
            starts, targets = {}, {}
            for joint, delta in deltas.items():
                starts[joint] = int(self.snapshot["raw_position"][joint])
                targets[joint] = starts[joint] + round(delta * TICKS_PER_DEGREE)
                cal = self.calibration[joint]
                if not cal["range_min"] + 10 <= targets[joint] <= cal["range_max"] - 10:
                    raise BridgeError("Target violates calibration bounds with margin")
                if abs(targets[joint] - self.arm_baseline[joint]) > round(self.max_delta_deg * TICKS_PER_DEGREE):
                    raise BridgeError("Cumulative target exceeds +/-3 degrees from the original armed pose")
            now = self.clock()
            self.motion = {"status": "running", "joints": list(deltas), "requested_delta_deg": deltas,
                           "start_raw": starts, "target_raw": targets,
                           "command_raw": {joint: float(value) for joint, value in starts.items()},
                           "started_monotonic_s": now, "last_progress_s": {joint: now for joint in deltas},
                           "progress_raw": starts.copy(), "actual_delta_deg": {joint: 0.0 for joint in deltas}}
            self.motion["encoder_delta_deg"] = self.motion["actual_delta_deg"]
            self.stable_frames = 0
            self.last_tick = now
            return {"accepted": True, **self.public_state()}
        raise BridgeError(f"Unsupported operation {op!r}")

    def tick(self) -> None:
        if not self.armed or not self.connected() or self.fault:
            return
        now = self.clock()
        try:
            self.refresh()
            self.health_check()
            if any(self.snapshot["torque_enabled"][joint] != 1 for joint in self.enabled_joints):
                raise BridgeError("Body motor torque lost")
            if now - self.last_request > self.watchdog_s:
                if not self.watchdog_latched:
                    self.watchdog_latched = True
                    self.hold("watchdog_paused")
                return
            motion = self.motion
            if not motion or motion["status"] != "running":
                return
            elapsed = max(0.0, min(now - self.last_tick, 0.05))
            maximum = self.speed_deg_s * TICKS_PER_DEGREE * elapsed
            if now - motion["started_monotonic_s"] > 8:
                raise BridgeError("Motion timed out before measured arrival")
            proposed, commands = {}, {}
            arrived = True
            for joint in motion["joints"]:
                actual = self.snapshot["raw_position"][joint]
                motion["actual_delta_deg"][joint] = (actual - motion["start_raw"][joint]) / TICKS_PER_DEGREE
                gap = motion["target_raw"][joint] - motion["command_raw"][joint]
                proposed[joint] = motion["command_raw"][joint] + max(-maximum, min(maximum, gap))
                if abs(proposed[joint] - actual) > 2 * TICKS_PER_DEGREE:
                    raise BridgeError(f"{joint} tracking error exceeds 2 degrees")
                if abs(actual - motion["progress_raw"][joint]) >= 2:
                    motion["last_progress_s"][joint], motion["progress_raw"][joint] = now, actual
                if abs(proposed[joint] - actual) > 5 and now - motion["last_progress_s"][joint] > 1.5:
                    raise BridgeError(f"{joint} stalled without measured progress")
                commands[joint] = round(proposed[joint])
                arrived = arrived and abs(actual - motion["target_raw"][joint]) <= 3 and abs(proposed[joint] - motion["target_raw"][joint]) < 0.5
            self.write_goals(commands)
            motion["command_raw"] = proposed
            self.stable_frames = self.stable_frames + 1 if arrived else 0
            if self.stable_frames >= 3:
                motion["status"] = "completed"
                motion["completed_monotonic_s"] = now
                motion["arrival_tolerance_deg"] = 3 / TICKS_PER_DEGREE
        except Exception as exc:
            self.latch_fault(f"{type(exc).__name__}: {exc}", "tick")
            if self.protection_latched:
                if self.motion:
                    self.motion["status"] = "failed_protection_latched"
                return
            try:
                self.hold("failed")
            except MotorStatusFault:
                if self.motion:
                    self.motion["status"] = "failed_protection_latched"
            except Exception as hold_error:
                if self.motion:
                    self.motion["status"] = "failed_hold_unconfirmed"
        finally:
            self.last_tick = now

    def close(self) -> dict[str, Any]:
        if not self.closed:
            self.cancel_trajectory("closed")
        self.closed = True
        errors = []
        if self.connected():
            if self.armed:
                try:
                    self.hold("closed")
                except Exception as exc:
                    errors.append(f"Hold unconfirmed: {exc}")
            try:
                self.bus.disconnect(disable_torque=False)
            except Exception as exc:
                errors.append(f"Disconnect failed: {exc}")
        return {**self.public_state(), "errors": errors,
                "torque_released": False, "operator_note": "Keep support; no automatic torque release or home."}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--id", required=True)
    args = parser.parse_args()
    with redirect_stdout(sys.stderr):
        prepare_driver_imports()
    engine = HardwareBridge(args.port, args.id)
    requests: queue.Queue[Any] = queue.Queue(maxsize=32)
    def read_requests():
        for line in sys.stdin:
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("Request must be an object")
            except Exception as exc:
                item = {"_parse_error": str(exc)}
            requests.put(item)
        requests.put(None)
    threading.Thread(target=read_requests, daemon=True).start()
    print(json.dumps({"type": "event", "event": "ready", "connected": False}), flush=True)
    try:
        while True:
            try:
                request = requests.get(timeout=0.05)
            except queue.Empty:
                request = {}
            if request is None:
                break
            if request:
                try:
                    if "_parse_error" in request:
                        raise BridgeError(request["_parse_error"])
                    with redirect_stdout(sys.stderr):
                        result = engine.handle(request)
                    response = {"id": request.get("id"), "ok": True, "result": result}
                except Exception as exc:
                    response = {"id": request.get("id"), "ok": False, "error": f"{type(exc).__name__}: {exc}",
                                "result": engine.public_state()}
                print(json.dumps(response, ensure_ascii=False), flush=True)
                if request.get("op") == "close":
                    break
            with redirect_stdout(sys.stderr):
                engine.tick()
    finally:
        with redirect_stdout(sys.stderr):
            engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
