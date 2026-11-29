"""Exercise the hardware-facing teaching lifecycle with a fake bus and cameras."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from scripts import teach_so101 as teaching


def frame(instruction, parameters):
    body = [1, len(parameters) + 2, instruction, *parameters]
    return bytes([255, 255, *body, (~sum(body)) & 255])


class Port:
    def __init__(self):
        self.is_open = False
        self.transmitted = []

    def writePort(self, packet):
        self.transmitted.append(packet)
        return len(packet)

    def closePort(self):
        self.is_open = False


class Bus:
    protocol_version = 0

    def __init__(self, calibration, positions):
        self.port_handler = Port()
        self.calibration = calibration
        self.motors = {name: SimpleNamespace(id=values["id"]) for name, values in calibration.items()}
        self.positions = positions
        self.torque = {joint: 0 for joint in positions}
        self.status = self.torque.copy()
        self.disconnect_flags = []
        self.write_on_connect = False
        self.break_on_disconnect = False
        self.unavailable = set()
        self.failed_reads = []

    @property
    def is_connected(self):
        return self.port_handler.is_open

    def connect(self):
        self.port_handler.is_open = True
        if self.write_on_connect:
            self.port_handler.writePort(frame(3, [40, 1]))

    def disconnect(self, *, disable_torque):
        self.disconnect_flags.append(disable_torque)
        if self.break_on_disconnect:
            raise OSError("injected disconnect failure")
        self.port_handler.closePort()

    def read_calibration(self):
        self.port_handler.writePort(frame(2, [31, 2]))
        return self.calibration

    def sync_read(self, name, **kwargs):
        self.port_handler.writePort(frame(2, [56, 2]))
        if name == "Present_Position" and kwargs.get("normalize", True) is False:
            raise AssertionError("The teaching path requires calibrated degrees and gripper opening percent")
        if name in self.unavailable:
            self.failed_reads.append((name, kwargs.get("num_retry")))
            raise ConnectionError(f"{name}: no status packet (test fixture)")
        return {"Present_Position": self.positions, "Torque_Enable": self.torque,
                "Status": self.status}[name].copy()


class TeachingLifecycleTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = self.root / "run"
        (self.root / "control.py").touch()
        calibration_file = self.root / "arm.json"
        self.calibration = {
            name: {"id": i, "homing_offset": 0, "range_min": 10, "range_max": 4085}
            for i, name in enumerate(teaching.JOINTS, start=1)
        }
        calibration_file.write_text(json.dumps(self.calibration), encoding="utf-8")
        positions = dict.fromkeys(teaching.JOINTS, 0.0)
        positions["gripper"] = 70.0
        self.bus = Bus(self.calibration, positions)
        self.robot = SimpleNamespace(id="fixture", bus=self.bus, calibration=self.calibration,
                                     calibration_fpath=calibration_file)
        self.config = {"serial_port": "FAKE", "calibration_id": "fixture",
                       "camera_url": "fake-tabletop", "wrist_camera_url": "fake-wrist"}
        self.cameras = Mock(streams={"tabletop": "fake-tabletop", "wrist": "fake-wrist"})
        self.cameras.snapshot.return_value = {}
        self.cameras.save_marker.return_value = {}

    def record(self, keys=("x",)):
        sequence = iter(keys)
        course = Mock(ControlError=ValueError)
        course.terminal_keys.side_effect = lambda: nullcontext(lambda: next(sequence, "x"))
        course.read_key_batch.side_effect = lambda read: [read()]
        simulated_time = [30.0]

        def advance(seconds):
            simulated_time[0] += seconds

        def next_tick():
            # The recorder timestamps a fresh serial read immediately after marker I/O.
            advance(0.0002)
            return simulated_time[0]

        clock = SimpleNamespace(monotonic=next_tick, sleep=advance)
        with (patch.object(teaching, "prepare", return_value=(course, self.robot, Mock())),
              patch.object(teaching, "CameraEvidence", return_value=self.cameras),
              patch.object(teaching, "time", clock),
              redirect_stdout(StringIO())):
            result = teaching.record(self.config, self.root, self.output)
        self.assertEqual(self.bus.disconnect_flags, [False])
        self.assertFalse(self.bus.port_handler.is_open)
        self.cameras.close.assert_called_once()
        self.assertEqual(result, json.loads((self.output / "status.json").read_text(encoding="utf-8")))
        return result

    def demonstrated_keys(self):
        # Each teacher pose is held for more than the 0.4 s stability window.
        for angle, marker in ((0, "1"), (2, "2"), (4, "3")):
            self.bus.positions["shoulder_pan"] = angle
            for _ in range(12):
                yield ""
            yield marker

    def test_three_markers_finish_as_record_only_without_writing_motor(self):
        samples_after_save = []

        def operator():
            yield from self.demonstrated_keys()
            first = json.loads((self.output / "recording.json").read_text(encoding="utf-8"))
            samples_after_save.append(first["samples"])
            self.bus.unavailable.add("Present_Position")
            yield ""
            self.bus.unavailable.clear()
            yield ""
            yield "x"

        result = self.record(operator())
        self.assertEqual(result["status"], "recorded_pending_path_review")
        document = json.loads((self.output / "recording.json").read_text(encoding="utf-8"))
        self.assertEqual(samples_after_save, [document["samples"]])
        self.assertTrue(self.bus.failed_reads)
        self.assertIn("monitor_warning", result)
        self.assertEqual(list(document["markers"]), ["home", "hover", "grasp"])
        self.assertTrue(document["recording_valid"])
        self.assertFalse(document["metadata"]["replay_authorized_by_this_file"])
        self.assertEqual(self.cameras.save_marker.call_count, 3)
        self.assertEqual({packet[4] for packet in self.bus.port_handler.transmitted}, {2})

    def test_final_image_write_failure_never_publishes_complete_recording(self):
        self.cameras.save_marker.side_effect = [{}, {}, OSError("injected image write failure")]
        result = self.record(self.demonstrated_keys())
        self.assertEqual(result["status"], "cancelled_incomplete")
        document = json.loads((self.output / "recording.json").read_text(encoding="utf-8"))
        self.assertFalse(document["recording_valid"])
        self.assertNotEqual(document["phase"], "complete")
        self.assertNotIn("grasp", document["markers"])

    def test_cancel_keeps_read_guard_and_disconnects_without_torque_write(self):
        result = self.record(("", "x"))
        self.assertEqual(result["status"], "cancelled_incomplete")
        self.assertTrue(self.bus.port_handler.transmitted)
        self.assertEqual({packet[4] for packet in self.bus.port_handler.transmitted}, {2})
        self.assertEqual(result["transmit_guard"]["blocked_packets"], [])

    def test_prestart_transient_fault_waits_for_operator_and_retains_raw_evidence(self):
        def operator():
            # Allow enough healthy time that a premature '1' would otherwise be valid.
            for _ in range(12):
                yield ""
            self.bus.status["elbow_flex"] = 32
            yield "1"
            self.bus.status["elbow_flex"] = 0
            self.bus.status["wrist_roll"] = 4
            yield ""
            self.bus.status["wrist_roll"] = 0
            yield "1"  # Just one healthy frame after the fault, not a stable window.
            for _ in range(12):
                yield ""
            yield "x"

        result = self.record(operator())
        self.assertEqual(result["status"], "cancelled_incomplete")
        expected = dict.fromkeys(teaching.JOINTS, 0)
        expected["elbow_flex"] = 32
        self.assertEqual(result["first_invalid_sample"]["status"], expected)
        samples = [json.loads(line) for line in
                   (self.output / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
        affected = [row for row in samples if any(row["status"].values())]
        self.assertEqual(len(affected), 2)
        self.assertEqual(affected[0]["status"], expected)
        self.assertEqual(affected[1]["status"]["wrist_roll"], 4)
        self.assertTrue(all(value == 0 for value in samples[-1]["status"].values()))
        self.assertEqual(json.loads((self.output / "recording.json").read_text(encoding="utf-8"))["markers"], {})
        self.cameras.save_marker.assert_not_called()
        self.assertEqual({packet[4] for packet in self.bus.port_handler.transmitted}, {2})
        self.assertEqual(result["transmit_guard"]["blocked_packets"], [])

    def test_explicit_recovered_home_then_active_torque_invalidates_recording(self):
        still_read_only = []

        def operator():
            self.bus.status["elbow_flex"] = 32
            yield "1"
            self.bus.status["elbow_flex"] = 0
            for _ in range(12):
                yield ""
            yield "1"
            self.bus.torque["gripper"] = 1
            yield ""
            self.bus.torque["gripper"] = 0
            for _ in range(12):
                yield ""
            yield "2"
            still_read_only.append(True)
            yield "x"

        result = self.record(operator())
        self.assertIn(result["status"], {"incomplete", "cancelled_incomplete"})
        self.assertTrue(still_read_only)
        document = json.loads((self.output / "recording.json").read_text(encoding="utf-8"))
        self.assertFalse(document["recording_valid"])
        self.assertEqual(list(document["markers"]), ["home"])
        samples = [json.loads(line) for line in
                   (self.output / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertTrue(any(row.get("torque", {}).get("gripper") == 1 for row in samples))

    def test_transient_status_on_descent_preserves_raw_path_and_requires_healthy_grasp(self):
        def operator():
            for heading, marker in ((0, "1"), (2, "2")):
                self.bus.positions["shoulder_pan"] = heading
                for _ in range(12):
                    yield ""
                yield marker
            self.bus.positions["shoulder_pan"] = 4
            for _ in range(12):
                yield ""
            self.bus.status["gripper"] = 1
            yield "3"
            self.bus.status["gripper"] = 0
            yield "3"  # Raw changes alone cannot constitute a fresh stable window.
            for _ in range(12):
                yield ""
            yield "3"

        result = self.record(operator())
        self.assertEqual(result["status"], "recorded_with_device_warnings_pending_review")
        document = json.loads((self.output / "recording.json").read_text(encoding="utf-8"))
        self.assertEqual(list(document["markers"]), ["home", "hover", "grasp"])
        self.assertTrue(document["recording_valid"])
        self.assertFalse(document["motor_status_clean"])
        self.assertFalse(document["replay_ready"])
        self.assertFalse(document["metadata"]["replay_authorized_by_this_file"])
        raw = [json.loads(line) for line in
               (self.output / "samples.jsonl").read_text(encoding="utf-8").splitlines()]
        flagged = [sample for sample in raw if sample["status"]["gripper"]]
        self.assertEqual(len(flagged), 1)
        self.assertEqual(flagged[0]["status"]["gripper"], 1)
        self.assertTrue(any(sample["status"]["gripper"] == 1 for sample in document["samples"]))
        self.assertGreaterEqual(document["markers"]["grasp"]["t"] - flagged[0]["t"], 0.3)
        self.assertEqual(self.cameras.save_marker.call_count, 3)
        self.assertEqual({packet[4] for packet in self.bus.port_handler.transmitted}, {2})
        self.assertEqual(result["transmit_guard"]["blocked_packets"], [])

    def test_fault_on_home_marker_second_read_rejects_marker_but_stays_open(self):
        def camera_io(*unused):
            self.bus.status["gripper"] = 16
            return {"fixture": {"image": "uncommitted.jpg"}}

        def operator():
            for _ in range(12):
                yield ""
            yield "1"
            self.bus.status["gripper"] = 0
            for _ in range(12):
                yield ""
            yield "x"

        self.cameras.save_marker.side_effect = camera_io
        result = self.record(operator())
        self.assertEqual(result["status"], "cancelled_incomplete")
        self.assertEqual(result["first_invalid_sample"]["status"]["gripper"], 16)
        self.cameras.save_marker.assert_called_once()
        document = json.loads((self.output / "recording.json").read_text(encoding="utf-8"))
        self.assertEqual(document["markers"], {})
        self.assertEqual(document["metadata"]["marker_images"], {})

    def test_warning_during_grasp_marker_io_requires_fresh_operator_marker(self):
        attempted_grasps = []

        def save_frame(folder, name, snapshot):
            if name == "grasp":
                attempted_grasps.append(name)
                if len(attempted_grasps) == 1:
                    self.bus.status["gripper"] = 1
            return {"fixture": {"image": f"{name}-generation-{len(attempted_grasps)}.jpg"}}

        def operator():
            yield from self.demonstrated_keys()
            self.bus.status["gripper"] = 0
            for _ in range(12):
                yield ""
            yield "3"

        self.cameras.save_marker.side_effect = save_frame
        result = self.record(operator())
        self.assertEqual(result["status"], "recorded_with_device_warnings_pending_review")
        self.assertEqual(len(attempted_grasps), 2)
        document = json.loads((self.output / "recording.json").read_text(encoding="utf-8"))
        image = document["metadata"]["marker_images"]["grasp"]["fixture"]["image"]
        self.assertEqual(image, "grasp-generation-2.jpg")
        self.assertFalse(document["replay_ready"])

    def test_unexpected_enable_from_sdk_never_reaches_port(self):
        self.bus.write_on_connect = True
        result = self.record()
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(len(result["transmit_guard"]["blocked_packets"]), 1)
        self.assertTrue(all(packet[4] == 2 for packet in self.bus.port_handler.transmitted))

    def test_mismatched_device_calibration_cannot_enter_teaching(self):
        self.bus.calibration = {name: dict(value) for name, value in self.calibration.items()}
        self.bus.calibration["gripper"]["range_min"] += 1
        result = self.record()
        self.assertEqual(result["status"], "incomplete")
        self.cameras.start.assert_not_called()

    def test_enabled_joint_and_hardware_status_cannot_be_marked(self):
        for register in (self.bus.torque, self.bus.status):
            with self.subTest(register=register):
                register["gripper"] = 1
                self.output = self.root / ("enabled" if register is self.bus.torque else "fault")
                self.cameras.reset_mock()
                self.bus.disconnect_flags.clear()

                def operator():
                    yield "1"
                    register["gripper"] = 0
                    for _ in range(12):
                        yield ""
                    yield "x"

                result = self.record(operator())
                self.assertEqual(result["status"], "cancelled_incomplete")
                first = result["first_invalid_sample"]
                self.assertGreaterEqual(first["t"], 0)
                self.assertEqual(set(first["positions"]), set(teaching.JOINTS))
                raw_field = "torque" if register is self.bus.torque else "status"
                self.assertEqual(first[raw_field]["gripper"], 1)
                self.assertTrue(all(value == 0 for value in
                                    result["final_registers"]["Torque_Enable"].values()))
                self.cameras.save_marker.assert_not_called()

    def test_disconnect_failure_still_closes_and_writes_incomplete_status(self):
        self.bus.break_on_disconnect = True
        result = self.record()
        self.assertEqual(result["status"], "incomplete")
        self.assertIn("disconnect", str(result).lower())

    def test_packet_loss_before_home_preserves_error_and_requires_an_explicit_new_marker(self):
        def operator():
            for _ in range(12):
                yield ""
            self.bus.unavailable.add("Present_Position")
            yield "1"
            self.bus.unavailable.clear()
            yield "1"  # First fresh frame still has no new stability window.
            for _ in range(12):
                yield ""
            self.assertEqual(self.cameras.save_marker.call_count, 0)
            yield from self.demonstrated_keys()

        self.record(operator())
        document = json.loads((self.output / "recording.json").read_text(encoding="utf-8"))
        self.assertTrue(document["recording_valid"])
        self.assertFalse(document["replay_ready"])
        self.assertEqual(list(document["markers"]), ["home", "hover", "grasp"])
        # Three bounded complete-sample attempts, without stacking SDK retries.
        self.assertEqual(self.bus.failed_reads, [("Present_Position", 0)] * 3)
        evidence = (self.output / "samples.jsonl").read_text(encoding="utf-8")
        self.assertIn("no status packet", evidence)
        self.assertEqual({packet[4] for packet in self.bus.port_handler.transmitted}, {2})

    def test_persistent_loss_keeps_keyboard_responsive_to_cancel(self):
        reached_cancel = []

        def operator():
            self.bus.unavailable.update(("Present_Position", "Torque_Enable", "Status"))
            for key in ("1", "", "2", "", "3", ""):
                yield key
            reached_cancel.append(True)
            yield "x"

        result = self.record(operator())
        self.assertTrue(reached_cancel)
        self.assertGreater(len(self.bus.failed_reads), 1)
        self.assertIn(result["status"], {"cancelled_incomplete", "incomplete"})
        self.cameras.save_marker.assert_not_called()
        document = json.loads((self.output / "recording.json").read_text(encoding="utf-8"))
        self.assertFalse(document["recording_valid"])
        self.assertEqual({packet[4] for packet in self.bus.port_handler.transmitted}, {2})

    def test_long_active_gap_stays_read_only_and_cannot_silently_splice_a_descent(self):
        reached_cancel = []

        def operator():
            for _ in range(12):
                yield ""
            yield "1"
            self.bus.unavailable.add("Present_Position")
            for _ in range(18):
                yield ""
            self.bus.unavailable.clear()
            for angle, marker in ((2, "2"), (4, "3")):
                self.bus.positions["shoulder_pan"] = angle
                for _ in range(12):
                    yield ""
                yield marker
            reached_cancel.append(True)
            yield "x"

        self.record(operator())
        self.assertTrue(reached_cancel)
        self.assertTrue(self.bus.failed_reads)
        self.assertEqual(self.cameras.save_marker.call_count, 1)
        document = json.loads((self.output / "recording.json").read_text(encoding="utf-8"))
        self.assertFalse(document["recording_valid"])
        self.assertNotIn("grasp", document["markers"])
        self.assertEqual(list(document["markers"]), ["home"])
        self.assertIn("interruption", document)
        self.assertEqual({packet[4] for packet in self.bus.port_handler.transmitted}, {2})

    def test_restart_requires_r_and_an_independent_new_home_path(self):
        def operator():
            for _ in range(12):
                yield ""
            yield "1"
            self.bus.unavailable.add("Present_Position")
            for _ in range(18):
                yield ""
            self.bus.unavailable.clear()
            for _ in range(12):
                yield ""
            yield "r"
            yield from self.demonstrated_keys()

        result = self.record(operator())
        self.assertIn(result["status"], {"recorded_pending_path_review",
                                        "recorded_with_device_warnings_pending_review"})
        previous = json.loads((self.output / "attempt-01-incomplete.json").read_text(encoding="utf-8"))
        self.assertEqual(list(previous["markers"]), ["home"])
        document = json.loads((self.output / "recording.json").read_text(encoding="utf-8"))
        self.assertTrue(document["recording_valid"])
        self.assertFalse(document["replay_ready"])
        self.assertEqual(list(document["markers"]), ["home", "hover", "grasp"])
        self.assertGreater(document["markers"]["home"]["t"], previous["markers"]["home"]["t"])
        self.assertEqual({packet[4] for packet in self.bus.port_handler.transmitted}, {2})
