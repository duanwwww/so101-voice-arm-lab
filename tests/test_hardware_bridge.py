"""Offline bridge tests with an explicit fake motor bus, never real hardware."""

from types import SimpleNamespace
import unittest

from scripts.hardware_bridge import HardwareBridge, MotionPortGuard, BridgeError, JOINTS, decode_motor_status
from scripts.so101_readonly import ReadOnlyViolation
from tests.test_so101_readonly import FakePort, frame


class Clock:
    value = 0.0

    def __call__(self):
        return self.value

    def advance(self, seconds=0.05):
        self.value += seconds


class FakeBus:
    protocol_version = 0

    def __init__(self, calibration):
        self.port_handler = FakePort()
        self.calibration = calibration
        self.motors = {name: SimpleNamespace(id=value["id"]) for name, value in calibration.items()}
        self.position = {name: 2047 for name in calibration}
        self.goal = self.position.copy()
        self.torque = {name: 0 for name in calibration}
        self.faults = self.torque.copy()
        self.follow = True
        self.disconnect_flags = []

    def connect(self):
        self.port_handler.is_open = True

    def disconnect(self, disable_torque=True):
        self.disconnect_flags.append(disable_torque)
        self.port_handler.closePort()

    def read_calibration(self):
        return self.calibration

    def sync_read(self, register, motors=None, normalize=False):
        names = list(motors or self.motors)
        mapping = {"Present_Position": self.position, "Goal_Position": self.goal,
                   "Torque_Enable": self.torque, "Status": self.faults,
                   "Present_Voltage": {name: 49 for name in self.motors},
                   "Present_Load": {name: 0 for name in self.motors},
                   "Present_Current": {name: 0 for name in self.motors},
                   "Present_Temperature": {name: 25 for name in self.motors},
                   "Operating_Mode": {name: 0 for name in self.motors}}[register]
        return {name: mapping[name] for name in names}

    def sync_write(self, register, values, normalize=False):
        if register != "Goal_Position":
            raise AssertionError("Only goals expected")
        params = [42, 2]
        for name, value in values.items():
            params += [self.motors[name].id, value & 255, value >> 8]
        self.port_handler.writePort(frame(0x83, params, 254))
        self.goal.update(values)
        if self.follow:
            for name, value in values.items():
                if self.torque[name]:
                    self.position[name] = value

    def enable_torque(self, motors):
        for name in motors:
            for address in (40, 55):
                self.port_handler.writePort(frame(3, [address, 1], self.motors[name].id))
            self.torque[name] = 1

    def write(self, register, motor, value, normalize=False):
        if register != "Torque_Enable":
            raise AssertionError("Release may only write Torque_Enable")
        self.port_handler.writePort(frame(3, [40, value], self.motors[motor].id))
        self.torque[motor] = value


def make_engine(movable_joints=("wrist_flex",)):
    calibration = {name: {"id": i, "drive_mode": 0, "homing_offset": 0,
                          "range_min": 100, "range_max": 3995}
                   for i, name in enumerate((*JOINTS, "gripper"), 1)}
    bus, clock = FakeBus(calibration), Clock()
    robot = SimpleNamespace(bus=bus, calibration=calibration)
    engine = HardwareBridge("FAKE", "fake_arm", lambda *args: robot, clock,
                            movable_joints=movable_joints)
    engine.handle({"op": "connect"})
    return engine, bus, clock


class BridgeTests(unittest.TestCase):
    def arm(self, engine, joints=None):
        return engine.handle({"op": "arm", "confirm": True, "joints": joints or ["wrist_flex"]})

    def finish(self, engine, clock, steps=80):
        for _ in range(steps):
            clock.advance()
            engine.handle({"op": "heartbeat"})
            engine.tick()
            if engine.motion["status"] != "running":
                break

    def test_connect_is_read_only_and_arm_defaults_to_selected_joint(self):
        engine, bus, _ = make_engine()
        self.assertEqual(bus.port_handler.sent, [])
        with self.assertRaises(BridgeError):
            engine.handle({"op": "arm"})
        self.arm(engine)
        self.assertEqual(bus.torque["wrist_flex"], 1)
        self.assertTrue(all(value == 0 for name, value in bus.torque.items() if name != "wrist_flex"))
        self.assertEqual(bus.port_handler.sent[0][4], 0x83)  # hold precedes torque
        self.assertEqual(bus.port_handler.sent[0][5], 42)

    def test_gripper_unarmed_joint_nan_and_large_steps_refused(self):
        engine, bus, _ = make_engine()
        self.arm(engine)
        baseline = len(bus.port_handler.sent)
        for joint, delta in [("gripper", 1), ("shoulder_pan", 1), ("wrist_flex", 4),
                             ("wrist_flex", float("nan")), ("wrist_flex", True)]:
            with self.subTest(joint=joint, delta=delta), self.assertRaises(BridgeError):
                engine.handle({"op": "move_joint", "joint": joint, "delta_deg": delta,
                               "expected_generation": engine.control_generation})
        self.assertEqual(len(bus.port_handler.sent), baseline)

    def test_actual_arrival_and_accumulated_budget(self):
        engine, bus, clock = make_engine()
        self.arm(engine)
        engine.handle({"op": "move_joint", "joint": "wrist_flex", "delta_deg": 2.5,
                       "expected_generation": engine.control_generation})
        self.finish(engine, clock)
        self.assertEqual(engine.motion["status"], "completed")
        self.assertAlmostEqual(engine.motion["actual_delta_deg"]["wrist_flex"], 2.5, delta=0.1)
        with self.assertRaises(BridgeError):
            engine.handle({"op": "move_joint", "joint": "wrist_flex", "delta_deg": 1,
                           "expected_generation": engine.control_generation})
        # Repeating arm does not reset the cumulative budget.
        self.arm(engine)
        with self.assertRaises(BridgeError):
            engine.handle({"op": "move_joint", "joint": "wrist_flex", "delta_deg": 1,
                           "expected_generation": engine.control_generation})

    def test_multi_joint_actual_motion(self):
        engine, _, clock = make_engine(("wrist_flex", "wrist_roll"))
        self.arm(engine, ["wrist_flex", "wrist_roll"])
        engine.handle({"op": "move_joints", "delta_deg": {"wrist_flex": 2, "wrist_roll": -1},
                       "expected_generation": engine.control_generation})
        self.finish(engine, clock)
        self.assertEqual(engine.motion["status"], "completed")
        self.assertLess(engine.motion["actual_delta_deg"]["wrist_roll"], 0)

    def test_stuck_motor_never_reports_success(self):
        engine, bus, clock = make_engine()
        self.arm(engine)
        bus.follow = False
        engine.handle({"op": "move_joint", "joint": "wrist_flex", "delta_deg": 2.5,
                       "expected_generation": engine.control_generation})
        self.finish(engine, clock)
        self.assertEqual(engine.motion["status"], "failed")
        self.assertTrue(engine.fault)
        self.assertEqual(engine.motion["actual_delta_deg"]["wrist_flex"], 0)
        self.assertEqual(bus.torque["wrist_flex"], 1)

    def test_pause_watchdog_and_close_hold_without_release(self):
        engine, bus, clock = make_engine()
        self.arm(engine)
        engine.handle({"op": "move_joint", "joint": "wrist_flex", "delta_deg": 2,
                       "expected_generation": engine.control_generation})
        clock.advance()
        engine.tick()
        engine.handle({"op": "pause"})
        self.assertEqual(engine.motion["status"], "paused")
        engine.handle({"op": "move_joint", "joint": "wrist_flex", "delta_deg": 1,
                       "expected_generation": engine.control_generation})
        clock.advance(3.1)
        engine.tick()
        self.assertEqual(engine.motion["status"], "watchdog_paused")
        result = engine.close()
        self.assertFalse(result["torque_released"])
        self.assertEqual(bus.disconnect_flags, [False])
        self.assertEqual(bus.torque["wrist_flex"], 1)

    def test_packet_guard_requires_exact_staged_goal_and_selected_torque(self):
        port = FakePort()
        guard = MotionPortGuard(port, {4: (100, 3995)})
        for packet in [frame(3, [42, 0, 8], 4), frame(3, [40, 1], 4),
                       frame(3, [40, 0], 4), frame(3, [42, 0, 8], 6),
                       frame(3, [33, 0], 4), frame(1) + frame(1)]:
            with self.assertRaises(ReadOnlyViolation):
                port.writePort(packet)
        self.assertEqual(port.sent, [])
        guard.goals = {4: 2048}
        port.writePort(frame(3, [42, 0, 8], 4))
        guard.enable_ids = {4}
        port.writePort(frame(3, [40, 1], 4))
        self.assertEqual(len(port.sent), 2)

    def test_generation_invalidates_old_plan_even_when_idle(self):
        engine, bus, clock = make_engine()
        self.arm(engine)
        original_generation = engine.control_generation
        engine.handle({"op": "pause"})
        self.assertGreater(engine.control_generation, original_generation)
        for expected in (None, original_generation, True):
            with self.assertRaises(BridgeError):
                engine.handle({"op": "move_joint", "joint": "wrist_flex", "delta_deg": 1,
                               "expected_generation": expected})
        generation = engine.control_generation
        clock.advance(3.1)
        engine.tick()
        self.assertGreater(engine.control_generation, generation)
        self.assertEqual(bus.torque["wrist_flex"], 1)

    def test_body_holding_failure_faults_even_without_wrist_motion(self):
        engine, bus, clock = make_engine()
        self.arm(engine, list(JOINTS))
        baseline_generation = engine.control_generation
        bus.position["shoulder_lift"] += 30  # >2 degrees measured sag
        clock.advance()
        engine.tick()
        self.assertIn("shoulder_lift", engine.fault)
        self.assertGreater(engine.control_generation, baseline_generation)
        self.assertEqual(engine.hold_targets["shoulder_lift"], bus.position["shoulder_lift"])
        with self.assertRaises(BridgeError):
            self.arm(engine, list(JOINTS))
        self.assertTrue(engine.fault)

    def test_five_joints_may_hold_but_only_wrist_may_move(self):
        engine, bus, _ = make_engine()
        self.arm(engine, list(JOINTS))
        self.assertTrue(all(bus.torque[joint] for joint in JOINTS))
        with self.assertRaises(BridgeError):
            engine.handle({"op": "move_joint", "joint": "shoulder_lift", "delta_deg": 1,
                           "expected_generation": engine.control_generation})
        self.assertEqual(engine.public_state()["movable_joints"], ["wrist_flex"])

    def test_pause_reports_latest_encoder_displacement(self):
        engine, bus, clock = make_engine()
        self.arm(engine)
        engine.handle({"op": "move_joint", "joint": "wrist_flex", "delta_deg": 2.5,
                       "expected_generation": engine.control_generation})
        clock.advance()
        engine.tick()
        actual = (bus.position["wrist_flex"] - engine.motion["start_raw"]["wrist_flex"]) / (4095 / 360)
        reply = engine.handle({"op": "pause"})
        self.assertAlmostEqual(reply["motion"]["encoder_delta_deg"]["wrist_flex"], actual)

    def test_protection_snapshot_survives_clear_and_no_goal_rewrites(self):
        engine, bus, clock = make_engine()
        self.arm(engine, list(JOINTS))
        packets_before_fault = len(bus.port_handler.sent)
        bus.faults["elbow_flex"] = 32
        clock.advance()
        engine.tick()
        self.assertTrue(engine.protection_latched)
        self.assertEqual(len(bus.port_handler.sent), packets_before_fault,
                         "A fault must not send a new Goal_Position that clears protection")
        self.assertEqual(engine.fault_snapshot["actual"]["device_status"]["elbow_flex"], 32)
        self.assertEqual(engine.protection_snapshot["decoded_status"]["elbow_flex"]["flags"], ["overload"])
        bus.faults["elbow_flex"] = 0
        latest = engine.handle({"op": "state"})
        self.assertEqual(latest["actual"]["device_status"]["elbow_flex"], 0)
        self.assertEqual(latest["fault_snapshot"]["actual"]["device_status"]["elbow_flex"], 32)
        latest["fault_snapshot"]["actual"]["device_status"]["elbow_flex"] = 0
        self.assertEqual(engine.fault_snapshot["actual"]["device_status"]["elbow_flex"], 32)
        with self.assertRaises(BridgeError):
            engine.handle({"op": "pause"})
        engine.close()
        self.assertEqual(len(bus.port_handler.sent), packets_before_fault)
        self.assertEqual(bus.disconnect_flags, [False])

    def test_protection_first_seen_during_pause_blocks_hold_write(self):
        engine, bus, _ = make_engine()
        self.arm(engine)
        engine.handle({"op": "move_joint", "joint": "wrist_flex", "delta_deg": 1,
                       "expected_generation": engine.control_generation})
        count = len(bus.port_handler.sent)
        bus.faults["wrist_flex"] = 8
        with self.assertRaises(BridgeError):
            engine.handle({"op": "pause"})
        self.assertEqual(engine.motion["status"], "failed_protection_latched")
        self.assertEqual(len(bus.port_handler.sent), count)
        self.assertEqual(engine.protection_snapshot["actual"]["device_status"]["wrist_flex"], 8)

    def test_status_decoder_preserves_unknown_bits(self):
        self.assertEqual(decode_motor_status(37)["flags"], ["voltage", "temperature", "overload"])
        self.assertEqual(decode_motor_status(16)["unknown_bits"], 16)

    def test_state_poll_latches_transient_status_before_tick(self):
        engine, bus, clock = make_engine()
        self.arm(engine, list(JOINTS))
        sent = len(bus.port_handler.sent)
        bus.faults["shoulder_lift"] = 8
        result = engine.handle({"op": "state"})
        self.assertTrue(result["protection_latched"])
        self.assertEqual(result["protection_snapshot"]["actual"]["device_status"]["shoulder_lift"], 8)
        self.assertEqual(result["protection_snapshot"]["actual"]["temperature_raw"]["shoulder_lift"], 25)
        bus.faults["shoulder_lift"] = 0
        engine.handle({"op": "heartbeat"})
        clock.advance()
        engine.tick()
        with self.assertRaises(BridgeError):
            engine.health_check()
        self.assertEqual(len(bus.port_handler.sent), sent)
        self.assertEqual(engine.protection_snapshot["actual"]["device_status"]["shoulder_lift"], 8)

    def test_arm_middle_gate_checks_all_five_joints_before_any_write(self):
        engine, bus, _ = make_engine()
        bus.position["shoulder_lift"] += 240
        with self.assertRaises(BridgeError):
            self.arm(engine, ["wrist_flex"])
        self.assertEqual(bus.port_handler.sent, [])
        self.assertFalse(any(bus.torque.values()))

    def test_supported_release_after_protection_only_writes_body_torque_zero(self):
        engine, bus, clock = make_engine()
        self.arm(engine, list(JOINTS))
        baseline = dict(engine.arm_baseline)
        bus.faults["elbow_flex"] = 32
        clock.advance()
        engine.tick()
        fault = engine.fault
        count = len(bus.port_handler.sent)
        with self.assertRaises(BridgeError):
            engine.handle({"op": "release"})
        self.assertEqual(len(bus.port_handler.sent), count)
        generation = engine.control_generation
        state = engine.handle({"op": "release", "confirm_supported": True})
        self.assertFalse(state["armed"])
        self.assertEqual(state["armed_joints"], [])
        self.assertTrue(state["release_receipt"]["confirmed"])
        self.assertEqual(len(state["torques"]), 6)
        self.assertFalse(any(state["torques"].values()))
        self.assertEqual(engine.fault, fault)
        self.assertTrue(engine.protection_latched)
        self.assertEqual(engine.arm_baseline, baseline)
        self.assertGreater(engine.control_generation, generation)
        self.assertEqual(bus.port_handler.sent[count:], [frame(3, [40, 0], i) for i in range(1, 6)])
        self.assertEqual(engine.guard.disable_ids, set())

    def test_release_never_disables_gripper_and_does_not_claim_all_released(self):
        engine, bus, _ = make_engine()
        self.arm(engine, list(JOINTS))
        bus.torque["gripper"] = 1
        state = engine.handle({"op": "release", "confirm_supported": True})
        self.assertFalse(state["release_receipt"]["confirmed"])
        self.assertTrue(state["release_receipt"]["body_torque_zero"])
        self.assertEqual(state["torques"]["gripper"], 1)


if __name__ == "__main__":
    unittest.main()
