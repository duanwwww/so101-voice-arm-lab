"""Explicit supported-arm torque release; never sends a position or enable command."""
import argparse
import json
from pathlib import Path

from scripts.so101_readonly import make_robot, ReadOnlyViolation
from scripts.calibrate_so101 import validate_calibration_packet


class ReleaseOnlyGuard:
    def __init__(self, port):
        if port.is_open:
            raise RuntimeError("Install guard before opening port")
        self.transport = port.writePort
        self.writes = []
        port.writePort = self.write

    def write(self, packet):
        raw = bytes(packet)
        if len(raw) < 6 or raw[:2] != b"\xff\xff" or len(raw) != raw[3] + 4 or sum(raw[2:]) & 255 != 255:
            raise ReadOnlyViolation("Malformed packet")
        if raw[4] in (1, 2, 0x82):
            validate_calibration_packet(raw)
        elif raw[4] == 3 and raw[2] in range(1, 6) and raw[5:-1] == bytes([40, 0]):
            self.writes.append({"motor_id": raw[2], "register": 40, "value": 0})
        else:
            raise ReadOnlyViolation("Only body Torque_Enable=0 is permitted")
        return self.transport(raw)


def release(port, robot_id, output, *, supported, factory=make_robot):
    if supported is not True:
        raise RuntimeError("Current physical support must be confirmed before release")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Reserve evidence before any driver is constructed or serial port opened.
    with output.open("x", encoding="utf-8") as stream:
        return _release(port, robot_id, stream, factory)


def _release(port, robot_id, stream, factory):
    robot = factory(port, robot_id)
    bus = robot.bus
    guard = ReleaseOnlyGuard(bus.port_handler)
    result = {"user_confirmed_supported": True, "writes": guard.writes}
    try:
        if bus.protocol_version != 0:
            raise RuntimeError("Audited Feetech protocol 0 required")
        bus.connect()
        result["before_torque"] = bus.sync_read("Torque_Enable", normalize=False)
        for joint in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"):
            bus.write("Torque_Enable", joint, 0, normalize=False)
        result["after_torque"] = bus.sync_read("Torque_Enable", normalize=False)
        result["verified"] = all(value == 0 for value in result["after_torque"].values())
        if not result["verified"]:
            raise RuntimeError("Not all motor torques read back OFF")
    except Exception as exc:
        result["error"] = str(exc)
        raise
    finally:
        try:
            if bus.port_handler.is_open:
                bus.disconnect(disable_torque=False)
        finally:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.flush()
            print(json.dumps(result, ensure_ascii=False))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True)
    parser.add_argument("--id", required=True)
    parser.add_argument("--supported", action="store_true", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    release(args.port, args.id, args.output, supported=args.supported)


if __name__ == "__main__":
    main()
