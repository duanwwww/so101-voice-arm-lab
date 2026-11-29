"""Pure/fake checks for the one-turn voice-to-successful-executor entry."""
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import tempfile
from pathlib import Path
import unittest

import numpy as np

from scripts.run_real_voice_turn_once import (PROMPT_SHA256, SCHEMA,
    execute_segments, finalize_prepared, motion_payload, validate_normalized_real_plan,
    validate_prepared)


def plan(*moves):
    return {"operation": "pick_transfer_place", "object": "blue", "frame": "robot_base",
            "moves": [{"dx_mm": x, "dy_mm": y} for x, y in moves], "place": "table"}


class Journal:
    def __init__(self): self.events = []
    def event(self, kind, **data): self.events.append((kind, deepcopy(data)))


class Bridge:
    def __init__(self, states):
        self.states = list(states)
        self.requests = []
        self.waits = 0

    def request(self, op, **payload):
        self.requests.append((op, deepcopy(payload)))

    def wait_idle(self, expected, timeout_s):
        self.waits += 1
        value = self.states.pop(0)
        if isinstance(value, Exception):
            raise value
        return value


class VoiceTurnTests(unittest.TestCase):
    def test_plan_limits_keep_order_and_reject_expansion(self):
        value = validate_normalized_real_plan(plan((-10, 0), (0, 15)))
        self.assertEqual(value["moves"], [{"dx_mm": -10., "dy_mm": 0.},
                                         {"dx_mm": 0., "dy_mm": 15.}])
        for bad in (plan((0, 0)), plan((26, 0)), plan((20, 0), (0, 10)),
                    plan((5, 0), (0, 5), (-5, 0))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_normalized_real_plan(bad)

    def test_successful_motion_payload_has_no_strict_waypoint_gate(self):
        value = motion_payload(0, 10, 0)
        self.assertEqual(value, {"dx_mm": 0., "dy_mm": 10., "dz_mm": 0.,
                                 "path_reviewed": True, "compensate_static_error": True})
        self.assertNotIn("strict_endpoint_mm", value)
        self.assertTrue(motion_payload(0, 0, -5, downward=True)["visual_clearance_verified"])

    def test_prepared_integrity_age_prompt_and_audio_are_bound(self):
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / "voice.wav"
            audio.write_bytes(b"test-audio")
            now = datetime.now(timezone.utc)
            base = {"schema_version": SCHEMA, "status": "ready_for_execute",
                    "created_utc": now.isoformat(), "audio_path": str(audio),
                    "audio_sha256": __import__("hashlib").sha256(b"test-audio").hexdigest(),
                    "prompt_sha256": PROMPT_SHA256, "transcript": "向左移动十毫米",
                    "raw_plan": {}, "normalized_plan": plan((0, 10)),
                    "fixed_url": "fixed", "wrist_url": "wrist",
                    "fixed_reference": {}, "wrist_reference": {}}
            prepared = finalize_prepared(base)
            self.assertEqual(validate_prepared(prepared, now=now)["normalized_plan"], plan((0., 10.)))
            changed = deepcopy(prepared); changed["transcript"] = "tampered"
            with self.assertRaisesRegex(ValueError, "integrity"):
                validate_prepared(changed, now=now)
            with self.assertRaisesRegex(ValueError, "stale"):
                validate_prepared(prepared, now=now + timedelta(seconds=901))
            with self.assertRaisesRegex(ValueError, "maximum_age"):
                validate_prepared(prepared, now=now, maximum_age_s=float("nan"))
            audio.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "audio"):
                validate_prepared(prepared, now=now)

    def test_segment_uses_whole_request_and_no_residual_inside_tolerance(self):
        bridge = Bridge([{"xyz": [0, 8, 10]}])
        journal = Journal()
        result = execute_segments(bridge, {"xyz": [0, 0, 10]}, plan((0, 10)),
                                  lambda state: np.array(state["xyz"], float), journal)
        self.assertEqual(bridge.waits, 1)
        self.assertEqual(bridge.requests[0], ("move_relative", motion_payload(0, 10, 0)))
        self.assertFalse(result["segments"][0]["residual_used"])
        self.assertEqual(result["segments"][0]["final_xy_error_norm_mm"], 2)

    def test_one_complete_residual_must_improve_and_converge(self):
        bridge = Bridge([{"xyz": [0, 4, 10]}, {"xyz": [0, 9, 10]}])
        result = execute_segments(bridge, {"xyz": [0, 0, 10]}, plan((0, 10)),
                                  lambda state: np.array(state["xyz"], float), Journal())
        self.assertEqual(bridge.waits, 2)
        self.assertEqual(bridge.requests[1], ("move_relative", motion_payload(0, 6, 0)))
        self.assertTrue(result["segments"][0]["residual_used"])
        self.assertEqual(result["segments"][0]["final_xy_error_norm_mm"], 1)

    def test_failed_residual_and_paused_wait_never_repeat(self):
        bridge = Bridge([{"xyz": [0, 2, 10]}, {"xyz": [0, 3, 10]}])
        with self.assertRaisesRegex(RuntimeError, "did not converge"):
            execute_segments(bridge, {"xyz": [0, 0, 10]}, plan((0, 10)),
                             lambda state: np.array(state["xyz"], float), Journal())
        self.assertEqual(len(bridge.requests), 2)
        paused = Bridge([RuntimeError("Unexpected held state: PAUSED_HOLD")])
        with self.assertRaisesRegex(RuntimeError, "PAUSED_HOLD"):
            execute_segments(paused, {"xyz": [0, 0, 10]}, plan((0, 10)),
                             lambda state: np.array(state["xyz"], float), Journal())
        self.assertEqual(len(paused.requests), 1)


if __name__ == "__main__":
    unittest.main()
