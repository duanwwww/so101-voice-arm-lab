"""Offline state-machine tests.  These tests never open cameras or serial ports."""
from pathlib import Path
import tempfile
import unittest

from arm_lab.closed_loop_pick import (ClosedLoopPick, MotionReceipt, OutcomeUnknown,
                                      PickLiftTask, PickPolicy, VisionObservation)


class FakeVision:
    def __init__(self, clock, *, correction=False, failed_first_grasp=False,
                 missing_lift=False):
        self.clock = clock
        self.correction = correction
        self.failed_first_grasp = failed_first_grasp
        self.missing_lift = missing_lift
        self.n = 0
        self.phase_counts = {}

    def observe(self, phase):
        self.n += 1
        self.phase_counts[phase] = self.phase_counts.get(phase, 0) + 1
        target = (100.0, 50.0)
        tool = (94.0, 50.0) if self.correction and phase == "verify_hover" else target
        if phase == "verify_hover" and self.phase_counts[phase] > 3:
            tool = target
        between = None
        lift = None
        moves = None
        if "closed" in phase:
            between = not (self.failed_first_grasp and "grasp-1" in phase)
        if "trial-lift-check" in phase:
            failed = self.failed_first_grasp and "grasp-1" in phase
            lift, moves = (0.0, False) if failed else (2.0, True)
        if phase == "full-lift-check":
            lift, moves = ((None, True) if self.missing_lift else (5.0, True))
        return VisionObservation(f"f{self.n}", self.clock(), target, tool, 0.2,
                                 target_on_table=not bool(lift),
                                 target_between_jaws=between,
                                 target_lift_mm=lift, target_moves_with_tool=moves)


class FakeMotion:
    def __init__(self):
        self.receipts = {}
        self.commands = []
        self.unknown_kind = None
        self.soft_once_kind = None
        self._soft_used = False

    def lookup(self, command_id):
        return self.receipts.get(command_id)

    def dispatch(self, command):
        self.commands.append(command)
        if command.kind == self.unknown_kind:
            raise OutcomeUnknown("lost response")
        if command.kind == self.soft_once_kind and not self._soft_used:
            self._soft_used = True
            row = MotionReceipt(command.command_id, command.request_fingerprint,
                                "soft_error", True, True,
                                retryable=True, message="held tracking lag")
        else:
            row = MotionReceipt(command.command_id, command.request_fingerprint,
                                "completed", True, True)
        self.receipts[command.command_id] = row
        return row


class ClosedLoopPickTests(unittest.TestCase):
    def setUp(self):
        self.now = 100.0
        self.clock = lambda: self.now
        self.task = PickLiftTask("case", "blue", hover_z_mm=35,
                                 descent_mm=12, trial_lift_mm=2,
                                 final_lift_mm=5, minimum_verified_lift_mm=3)
        self.policy = PickPolicy(stable_frames=2, observation_attempts=4,
                                 correction_attempts=3, soft_motion_retries=2)

    def test_complete_flow_corrects_xy_and_verifies_lift(self):
        motion = FakeMotion()
        flow = ClosedLoopPick(self.task, FakeVision(self.clock, correction=True), motion,
                              policy=self.policy, clock=self.clock)
        result = flow.run()
        self.assertEqual((result.status, result.phase), ("success", "complete"))
        kinds = [row.kind for row in motion.commands]
        self.assertIn("close_gripper", kinds)
        self.assertGreaterEqual(kinds.count("move_relative"), 4)
        self.assertEqual(kinds.count("lift"), 2)
        self.assertTrue(any(event["kind"] == "alignment" for event in result.events))

    def test_known_soft_error_reobserves_and_replans(self):
        motion = FakeMotion()
        motion.soft_once_kind = "move_absolute"
        result = ClosedLoopPick(self.task, FakeVision(self.clock), motion,
                                policy=self.policy, clock=self.clock).run()
        self.assertEqual(result.status, "success")
        self.assertTrue(any(event["kind"] == "replan" for event in result.events))
        self.assertEqual([c.kind for c in motion.commands].count("move_absolute"), 2)

    def test_unknown_outcome_is_not_resent(self):
        motion = FakeMotion()
        motion.unknown_kind = "move_absolute"
        result = ClosedLoopPick(self.task, FakeVision(self.clock), motion,
                                policy=self.policy, clock=self.clock).run()
        self.assertEqual(result.status, "stopped")
        self.assertIn("outcome unknown", result.message)
        self.assertEqual(len(motion.commands), 1)

    def test_failed_first_grasp_is_lowered_opened_realigned_and_retried(self):
        motion = FakeMotion()
        result = ClosedLoopPick(self.task,
                                FakeVision(self.clock, failed_first_grasp=True), motion,
                                policy=self.policy, clock=self.clock).run()
        self.assertEqual(result.status, "success")
        kinds = [row.kind for row in motion.commands]
        self.assertEqual(kinds.count("close_gripper"), 2)
        self.assertEqual(kinds.count("open_gripper"), 1)
        self.assertTrue(any("recover" in event["phase"] for event in result.events))

    def test_missing_height_measurement_cannot_claim_success(self):
        motion = FakeMotion()
        result = ClosedLoopPick(self.task, FakeVision(self.clock, missing_lift=True), motion,
                                policy=self.policy, clock=self.clock).run()
        self.assertEqual(result.status, "stopped")
        self.assertIn("lift height", result.message)

    def test_journal_records_terminal_result(self):
        with tempfile.TemporaryDirectory() as folder:
            journal = Path(folder) / "flow.json"
            result = ClosedLoopPick(self.task, FakeVision(self.clock), FakeMotion(),
                                    policy=self.policy, journal=journal,
                                    clock=self.clock).run()
            self.assertEqual(result.status, "success")
            text = journal.read_text(encoding="utf-8")
            self.assertIn('"status": "success"', text)
            self.assertIn('"phase": "complete"', text)

    def test_verified_hover_start_does_not_reissue_coarse_absolute_move(self):
        task = PickLiftTask("held", "blue", hover_z_mm=35, descent_mm=4,
                            trial_lift_mm=2, final_lift_mm=5,
                            minimum_verified_lift_mm=3, start_at_hover=True)
        motion = FakeMotion()
        result = ClosedLoopPick(task, FakeVision(self.clock), motion,
                                policy=self.policy, clock=self.clock).run()
        self.assertEqual(result.status, "success")
        self.assertNotIn("move_absolute", [row.kind for row in motion.commands])
        self.assertTrue(any(row["kind"] == "coarse_hover_skipped"
                            for row in result.events))


if __name__ == "__main__":
    unittest.main()
