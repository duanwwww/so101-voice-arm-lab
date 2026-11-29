"""First-enable pose gate, using only an in-memory bridge and synthetic camera state."""
import copy
import tempfile
import time
import unittest

from arm_lab.real_bridge import HardwareError
from tests.test_real_web_api import FakeSession


BODY_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")


class RealArmPoseGateTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.session = FakeSession(folder.name)
        self.set_pose(dict.fromkeys(BODY_JOINTS, 0.0))

    def set_pose(self, angles, *, armed=False):
        hardware = self.session.fake_bridge.feedback
        hardware["joint_angles_deg"] = copy.deepcopy(angles)
        hardware["armed_joints"] = list(BODY_JOINTS) if armed else []
        hardware["torques"] = {name: int(armed) for name in BODY_JOINTS}
        hardware["armed"] = armed
        self.session.hardware = copy.deepcopy(hardware)
        self.session.camera_at = self.session.last_heartbeat = time.monotonic()

    def assert_blocked_without_enable(self):
        state = self.session.state()
        self.assertFalse(state["arm_pose_ready"])
        self.assertFalse(state["ready_to_arm"])
        with self.assertRaises(HardwareError):
            self.session.arm()
        self.assertFalse(any(op == "arm" for op, _ in self.session.fake_bridge.calls))

    def test_known_middle_pose_allows_explicit_first_enable(self):
        state = self.session.state()
        self.assertTrue(state["arm_pose_ready"])
        self.assertTrue(state["ready_to_arm"])
        self.session.arm()
        calls = [(op, data) for op, data in self.session.fake_bridge.calls if op == "arm"]
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1]["joints"], list(BODY_JOINTS))

    def test_twenty_degree_boundaries_are_inclusive(self):
        for value in (-20, 20, -19.999, 19.999):
            with self.subTest(value=value):
                self.set_pose(dict.fromkeys(BODY_JOINTS, value))
                self.assertTrue(self.session.state()["arm_pose_ready"])
                self.assertTrue(self.session.state()["ready_to_arm"])

    def test_every_joint_is_checked_in_both_directions(self):
        for joint in BODY_JOINTS:
            for value in (-20.0001, 20.0001):
                with self.subTest(joint=joint, value=value):
                    self.set_pose({**dict.fromkeys(BODY_JOINTS, 0.0), joint: value})
                    self.assert_blocked_without_enable()

    def test_each_missing_joint_fails_closed(self):
        for joint in BODY_JOINTS:
            with self.subTest(joint=joint):
                angles = dict.fromkeys(BODY_JOINTS, 0.0)
                del angles[joint]
                self.set_pose(angles)
                self.assert_blocked_without_enable()

    def test_nonfinite_and_non_numeric_angles_fail_closed(self):
        for joint in BODY_JOINTS:
            for value in (float("nan"), float("inf"), -float("inf"), None, True, "0"):
                with self.subTest(joint=joint, value=value):
                    self.set_pose({**dict.fromkeys(BODY_JOINTS, 0.0), joint: value})
                    self.assert_blocked_without_enable()

    def test_reported_folded_pose_cannot_enable(self):
        self.set_pose({"shoulder_pan": 0.0, "shoulder_lift": -96.6,
                       "elbow_flex": 96.3, "wrist_flex": 79.9, "wrist_roll": 0.0})
        self.assert_blocked_without_enable()

    def test_already_armed_session_does_not_require_returning_to_middle(self):
        self.set_pose(dict.fromkeys(BODY_JOINTS, 25.0), armed=True)
        self.assertTrue(self.session.state()["arm_pose_ready"])
        self.assertTrue(self.session.state()["ready_to_arm"])

    def test_armed_pose_exemption_does_not_bypass_other_interlocks(self):
        self.set_pose(dict.fromkeys(BODY_JOINTS, 25.0), armed=True)
        self.session.config["commissioning_ready"] = False
        self.assertFalse(self.session.state()["ready_to_arm"])
        self.session.config["commissioning_ready"] = True
        self.session.hardware["fault"] = "injected motor fault"
        self.assertFalse(self.session.state()["ready_to_arm"])
        self.session.hardware["fault"] = None
        self.session.camera_at -= 10
        self.assertFalse(self.session.state()["ready_to_arm"])

    def test_enable_refreshes_feedback_before_using_cached_middle_pose(self):
        self.assertTrue(self.session.state()["ready_to_arm"])
        self.session.fake_bridge.feedback["joint_angles_deg"]["shoulder_lift"] = -96.6
        with self.assertRaises(HardwareError):
            self.session.arm()
        self.assertEqual([op for op, _ in self.session.fake_bridge.calls], ["state"])
        self.assertFalse(self.session.state()["arm_pose_ready"])

    def test_fresh_middle_pose_can_replace_stale_folded_cache(self):
        self.session.hardware["joint_angles_deg"]["elbow_flex"] = 96.3
        self.assertFalse(self.session.state()["ready_to_arm"])
        self.session.arm()
        self.assertEqual([op for op, _ in self.session.fake_bridge.calls], ["state", "arm"])

    def test_failed_fresh_read_never_enables(self):
        def failed_read(op, **kwargs):
            self.assertEqual(op, "state")
            raise HardwareError("injected fresh-state read failure")
        self.session.fake_bridge.request = failed_read
        with self.assertRaisesRegex(HardwareError, "fresh-state"):
            self.session.arm()
        self.assertEqual(self.session.fake_bridge.calls, [])

    def test_fresh_driver_fault_locks_control_without_enable_or_hold(self):
        self.session.fake_bridge.feedback["fault"] = "injected motor protection"
        with self.assertRaises(HardwareError):
            self.session.arm()
        self.assertEqual([op for op, _ in self.session.fake_bridge.calls], ["state"])
        self.assertTrue(self.session.paused)
        self.assertTrue(self.session.state()["hardware"]["hold_inhibited"])


if __name__ == "__main__":
    unittest.main()
