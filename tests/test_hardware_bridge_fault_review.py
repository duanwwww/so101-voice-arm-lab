"""Independent pause fault regressions; fake bus only, no physical device access."""
import unittest

from tests.test_hardware_bridge import make_engine


class PauseFailureReviewTests(unittest.TestCase):
    def running_engine(self):
        engine, bus, clock = make_engine()
        engine.handle({"op": "arm", "confirm": True})
        engine.handle({"op": "move_joint", "joint": "wrist_flex", "delta_deg": 2.5,
                       "expected_generation": engine.control_generation})
        clock.advance()
        engine.tick()
        return engine, bus, clock

    def assert_cancelled_despite_io_failure(self, method_name):
        engine, bus, clock = self.running_engine()
        original = getattr(bus, method_name)
        failed = False

        def fail_once(*args, **kwargs):
            nonlocal failed
            if not failed:
                failed = True
                raise OSError("injected transient pause I/O failure")
            return original(*args, **kwargs)

        setattr(bus, method_name, fail_once)
        try:
            engine.handle({"op": "pause"})
        except Exception:
            pass  # Returning a failure is acceptable; continuing motion is not.
        self.assertTrue(failed)
        paused_position = bus.position["wrist_flex"]
        self.assertNotEqual(engine.motion["status"], "running")
        self.assertTrue(engine.fault, "An unconfirmed hold must latch a visible fault")
        for _ in range(5):
            clock.advance()
            engine.tick()
        self.assertEqual(bus.position["wrist_flex"], paused_position,
                         "Recovered communication must not revive the cancelled trajectory")
        self.assertNotEqual(engine.motion["status"], "completed")

    def test_transient_read_failure_during_pause_cannot_resume_motion(self):
        self.assert_cancelled_despite_io_failure("sync_read")

    def test_transient_write_failure_during_pause_cannot_resume_motion(self):
        self.assert_cancelled_despite_io_failure("sync_write")


if __name__ == "__main__":
    unittest.main()
