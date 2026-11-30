"""Offline replay of retry-04 holds through the real bridge and course IK.

Only the existing fake bus is opened. Fixtures are copied from the first and
last command_result of bridge-019-refined-hover-1.json and
bridge-021-refined-hover-2.json under:
outputs/hardware/20261130/original-pipeline-retry-04/
1b7826df-6a2b-4a34-a77b-dc3937cd3a56/pipeline/

Keeping the small samples here makes the regression independent of ignored
hardware logs. The constant-bias plant tests a command-coordinate invariant,
not the real servo's friction, contact or load dynamics.
"""
from contextlib import contextmanager
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from tests.test_hold_session_local import Bus, Clock, hold


JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex",
          "wrist_roll", "gripper")
LIMITS = ((820, 3445), (792, 3206), (904, 3102), (919, 3204),
          (0, 4095), (2043, 3506))
CASES = (
    {
        "label": "refined-hover-1",
        "raw": (2136, 1434, 3004, 2029, 2157, 2321),
        "goals": (2140, 1440, 2953, 2006, 2155, 2328),
        "delta_mm": (-.2845243600024503, -4.239226400967657, 0.),
        "physical_goal_raw": (2150, 1431, 3006, 2030, 2158),
        "after_raw": (2142, 1434, 3019, 2029, 2157, 2321),
        "actual_delta_mm": (-4.1964193914718635, -1.7516415785289796,
                            -5.342134562244389),
    },
    {
        "label": "refined-hover-2",
        "raw": (2142, 1434, 3019, 2029, 2157, 2321),
        "goals": (2150, 1431, 3006, 2030, 2158, 2328),
        "delta_mm": (3.911895031469413, -2.487584822438677, 0.),
        "physical_goal_raw": (2150, 1490, 2990, 2006, 2157),
        "after_raw": (2142, 1482, 3019, 2029, 2157, 2321),
        "actual_delta_mm": (-7.024596134169627, .10240040816381413,
                            -11.701581466322942),
    },
)


@contextmanager
def recorded_session(case, *, constant_bias_plant=False):
    calibration = {
        name: SimpleNamespace(id=i, homing_offset=0, range_min=low, range_max=high)
        for i, (name, (low, high)) in enumerate(zip(JOINTS, LIMITS), 1)
    }
    bus, clock = Bus(calibration), Clock()
    bus.raw, bus.goals = dict(zip(JOINTS, case["raw"])), dict(zip(JOINTS, case["goals"]))
    bus.torques = dict.fromkeys(JOINTS, 1)
    if constant_bias_plant:
        offsets = {name: bus.raw[name] - bus.goals[name] for name in JOINTS}
        write = bus.sync_write

        def loaded_write(register, values, normalize=False):
            write(register, values, normalize=normalize)
            for name in values:
                bus.raw[name] = bus.goals[name] + offsets[name]

        bus.sync_write = loaded_write
    robot = SimpleNamespace(bus=bus, calibration=calibration,
                            id="retry04-replay", config=SimpleNamespace(port="FAKE"))
    with tempfile.TemporaryDirectory() as folder:
        session = hold.HoldSession(robot, hold.ArmModel(), Path(folder) / "replay.json", clock)
        try:
            session.command({"id": "adopt", "op": "adopt_hold",
                             "expected_goals": dict(bus.goals), "open_raw": 2328})
            yield session, bus, clock
        finally:
            session.finish()


def start_recorded_move(session, case, *, compensate):
    dx, dy, dz = case["delta_mm"]
    # This invokes the production plan_relative and start_body code, including
    # model/calibration bounds and the existing controller's slew limits.
    return session.command({
        "id": "move", "op": "move_relative", "path_reviewed": True,
        "dx_mm": dx, "dy_mm": dy, "dz_mm": dz,
        "compensate_static_error": compensate,
        "strict_endpoint_mm": 5., "strict_horizontal_z_mm": 3.,
    })


@unittest.skipIf(hold is None, "Adjacent course controller unavailable")
class TabletopMotionReplayTests(unittest.TestCase):
    def test_actual_course_ik_and_fk_reproduce_both_recordings(self):
        for case in CASES:
            with self.subTest(case=case["label"]), recorded_session(case) as (session, _, _):
                start_recorded_move(session, case, compensate=True)
                physical_q = np.array(session.active["physical_points"][-1])
                self.assertEqual(tuple(session.raw_from_q(physical_q).values()),
                                 case["physical_goal_raw"])
                before_q = session.q_from_raw(dict(zip(JOINTS, case["raw"])))
                after_q = session.q_from_raw(dict(zip(JOINTS, case["after_raw"])))
                measured = (session.arm.fk(after_q) - session.arm.fk(before_q)) * 1000
                np.testing.assert_allclose(measured, case["actual_delta_mm"], atol=1e-7)
                desired = (session.arm.fk(physical_q) - session.arm.fk(before_q)) * 1000
                self.assertLess(np.linalg.norm(desired - case["delta_mm"]), .2)

    def test_compensation_preserves_hold_offset_instead_of_rebasing_to_feedback(self):
        for case in CASES:
            for compensate in (False, True):
                with (self.subTest(case=case["label"], compensate=compensate),
                      recorded_session(case) as (session, bus, _)):
                    start_recorded_move(session, case, compensate=compensate)
                    physical = session.raw_from_q(np.array(session.active["physical_points"][-1]))
                    commanded = session.raw_from_q(np.array(session.active["points"][-1]))
                    # The ramp starts at the existing goals in either version.
                    self.assertEqual(session.raw_from_q(session.controller.command),
                                     {name: bus.goals[name] for name in JOINTS[:5]})
                    for name in JOINTS[:5]:
                        intended_step = physical[name] - bus.raw[name]
                        written_step = commanded[name] - bus.goals[name]
                        old_bias = bus.raw[name] - bus.goals[name]
                        self.assertEqual(written_step - intended_step,
                                         0 if compensate else old_bias)
                    self.assertEqual(bus.goals["gripper"], 2328)
                    self.assertEqual(bus.port_handler.sent, [])

    def test_existing_controller_tracks_with_constant_load_bias(self):
        for case in CASES:
            with (self.subTest(case=case["label"]),
                  recorded_session(case, constant_bias_plant=True) as (session, bus, clock)):
                before = session.arm.fk(session.q_from_raw(bus.raw)) * 1000
                start_recorded_move(session, case, compensate=True)
                for _ in range(400):
                    clock.advance(.05)
                    session.tick()
                    if session.active is None:
                        break
                self.assertIsNone(session.active)
                self.assertIsNone(session.fault)
                self.assertEqual(session.state, "ENGAGED_HOLD")
                measured_delta = session.arm.fk(session.q_from_raw(bus.raw)) * 1000 - before
                self.assertLess(np.linalg.norm(measured_delta - case["delta_mm"]), .6)
                self.assertLess(abs(measured_delta[2]), .6)
                self.assertEqual(bus.goals["gripper"], 2328)
                self.assertTrue(all(bus.torques.values()))


if __name__ == "__main__":
    unittest.main()
