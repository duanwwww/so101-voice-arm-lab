"""Replay stored wrist photographs through the live observation code, offline.

No runtime constructor, camera, bridge, serial connection or model is called.
The output reports visual-gate acceptance, not physical grasp success.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from arm_lab.tabletop_evidence import assess_wrist_evidence
from arm_lab.tabletop_outcome import (
    evaluate_tabletop_outcome, tool_targets_from_locked_objects,
)
from arm_lab.tabletop_turn_runtime import (
    GRIPPED_WRIST, SUCCESS_TOOL_FROM_BLOCK_XY_MM, TabletopTurnRuntime,
)


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "results/real_voice_e2e_20261130"
RETRY04 = ROOT / "results/offline_tabletop_repair_20261130/fixtures/retry04"
TURN_LOG = ROOT / "results/offline_tabletop_repair_20261130/fixtures/v03-turn.json"
LIFT_SUMMARY = HISTORY / "summary.json"


def report_path(path: Path) -> str:
    """Keep repository evidence portable while identifying external inputs."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return str(resolved)


def default_cases() -> list[tuple[str, list[Path]]]:
    return [
        ("historical_verified_grip", [
            HISTORY / f"left10-run-02/frames/grip-verified-{i}.jpg" for i in (1, 2, 3)]),
        ("before_alignment", [
            HISTORY / f"left10-run-01/alignment-01/before-wrist-{i}.jpg" for i in (1, 2, 3)]),
        ("post_failed_close", [
            HISTORY / f"left10-run-01/post-close-readonly/initial-wrist-{i}.jpg"
            for i in (0, 1, 2)]),
        ("tilted_high_hover", [
            RETRY04 / f"002-approach-working-height-clearance-1-{i}.jpg"
            for i in (1, 2, 3)]),
        ("misaligned_hover", [
            RETRY04 / f"003-wrist-roll-align-0-{i}.jpg" for i in (1, 2, 3)]),
        ("after_release", [HISTORY / "left10-run-02/final-readonly/wrist.jpg"]),
    ]


def replay_case(name: str, sources: list[Path], reference: Path) -> dict[str, Any]:
    row: dict[str, Any] = {
        "name": name,
        "source_images": [report_path(path) for path in sources],
        "reference_image": report_path(reference),
        "offline": True, "hardware_access": False, "model_calls": False,
    }
    try:
        row["reference_sha256"] = hashlib.sha256(reference.read_bytes()).hexdigest()
        frames = []
        hashes = []
        for path in sources:
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError(f"Cannot read stored frame: {report_path(path)}")
            frames.append(image)
            hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
        row["source_sha256"] = hashes
        # Deliberately bypass __init__: that requires mapping configuration
        # and constructs the kinematic model, neither of which is used here.
        runtime = TabletopTurnRuntime.__new__(TabletopTurnRuntime)
        runtime.hardware = SimpleNamespace(wrist_url="offline://stored-images")
        runtime._capture = lambda *_args, **_kwargs: frames
        runtime.event = lambda *_args, **_kwargs: None
        observation = runtime.wrist_observe(name, reference=reference)
        row.update(
            status="replayed", observation=observation,
            grasp=assess_wrist_evidence(observation),
            preclose=assess_wrist_evidence(observation, require_roll=True),
        )
    except Exception as exc:
        row.update(status="unavailable", error=f"{type(exc).__name__}: {exc}")
    return row


def replay_turn_log(source: Path) -> dict[str, Any]:
    """Reassess recorded outcomes without upgrading FK events to lift proof."""
    row: dict[str, Any] = {
        "source": report_path(source),
        "offline": True, "hardware_access": False, "model_calls": False,
    }
    try:
        content = source.read_bytes()
        row["source_sha256"] = hashlib.sha256(content).hexdigest()
        log = json.loads(content)
        row["old_status"] = log.get("status")
        events = log["events"]
        initial = next(event for event in events if event["kind"] == "fixed_localization"
                       and event.get("label") == "turn-start")
        final = next(event for event in reversed(events)
                     if event["kind"] == "fixed_localization"
                     and event.get("label") == "turn-final")
        target = np.asarray(initial["object_xy_mm"]) + log["expected_delta_mm"]
        row["outcome"] = evaluate_tabletop_outcome(
            initial["object_xy_mm"], final["object_xy_mm"], target.tolist(),
            initial["uncertainty_mm"], final["uncertainty_mm"],
            grip_visual_confirmed=log.get("grip_visual_confirmed") is True,
            independent_lift_verified=False,
            release_verified=any(event["kind"] == "object_released" for event in events),
            returned_to_standby=any(event["kind"] == "standby_verified" for event in events),
        )
        locked_objects = next(event for event in events
                              if event["kind"] == "locked_object_waypoints")
        old_tools = next(event for event in events
                         if event["kind"] == "locked_tool_waypoints")
        object_waypoints = [point["base_xy_mm"] for point in locked_objects["waypoints"]]
        recalculated = tool_targets_from_locked_objects(
            object_waypoints, SUCCESS_TOOL_FROM_BLOCK_XY_MM)
        if len(old_tools["waypoints"]) != len(recalculated):
            raise ValueError("Object and historical tool waypoint counts differ")
        row.update(
            status="replayed",
            source_localizations={"initial": initial, "final": final},
            evidence_policy={
                "grip": "only the historical explicit grip_visual_confirmed field; missing means false",
                "lift": "false: encoder FK lift events do not independently prove physical lift",
                "release": "presence of the historical object_released event",
                "standby": "presence of the historical standby_verified event",
            },
            tool_target_comparison={
                "locked_object_waypoints_mm": object_waypoints,
                "old_locked_tool_waypoints": old_tools,
                "current_tool_from_object_xy_mm": SUCCESS_TOOL_FROM_BLOCK_XY_MM.tolist(),
                "recomputed_tool_waypoints_mm": recalculated,
                "old_minus_recomputed_mm": (
                    np.asarray(old_tools["waypoints"]) - np.asarray(recalculated)).tolist(),
                "meaning": ("Recomputed using the current fixed grasp offset and original object targets; "
                            "not historical physical ground truth and not proof that the current offset "
                            "was valid for this recorded grasp orientation"),
            },
        )
    except Exception as exc:
        row.update(status="unavailable", error=f"{type(exc).__name__}: {exc}")
    return row


def replay_lift_baseline(source: Path) -> dict[str, Any]:
    """Show only the target-origin shift induced by a recorded lift's XY drift."""
    row: dict[str, Any] = {
        "source": report_path(source),
        "offline": True, "hardware_access": False, "model_calls": False,
    }
    try:
        content = source.read_bytes()
        row["source_sha256"] = hashlib.sha256(content).hexdigest()
        summary = json.loads(content)
        before = np.asarray(summary["alignment"]["grasp_baseline_fk_mm"][:2], dtype=float)
        lift_xy = np.asarray(summary["motion"]["lift_encoder_fk_delta_mm"][:2], dtype=float)
        requested = np.asarray(summary["motion"]["requested_base_delta_mm"], dtype=float)
        # The summary has no measured object-base origin. Construct an algebraic
        # object origin solely to compare the two target rules on equal terms.
        assumed_object_origin = before - SUCCESS_TOOL_FROM_BLOCK_XY_MM
        object_target = assumed_object_origin + requested
        locked_tool_target = tool_targets_from_locked_objects(
            [object_target.tolist()], SUCCESS_TOOL_FROM_BLOCK_XY_MM)[0]
        old_target = before + lift_xy + requested
        row.update(
            status="replayed", old_status=summary.get("status"),
            recorded_pre_lift_tool_xy_mm=before.tolist(),
            recorded_lift_xy_delta_mm=lift_xy.tolist(),
            requested_delta_mm=requested.tolist(),
            assumed_object_origin_for_comparison_mm=assumed_object_origin.tolist(),
            current_tool_from_object_xy_mm=SUCCESS_TOOL_FROM_BLOCK_XY_MM.tolist(),
            old_post_lift_origin_tool_target_mm=old_target.tolist(),
            locked_pre_lift_origin_tool_target_mm=locked_tool_target,
            old_minus_locked_target_mm=(old_target - locked_tool_target).tolist(),
            induced_target_shift_norm_mm=float(np.linalg.norm(lift_xy)),
            meaning=("Counterfactual target-rule comparison using recorded FK lift drift. "
                     "The object origin is algebraically constructed from pre-lift FK and the current "
                     "fixed offset, not measured. This is not a reconstruction of the historical "
                     "object path or a claim about historical physical placement accuracy."),
        )
    except Exception as exc:
        row.update(status="unavailable", error=f"{type(exc).__name__}: {exc}")
    return row


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True,
                        help="New JSON report path; existing files are never overwritten")
    parser.add_argument("--reference", type=Path, default=GRIPPED_WRIST)
    parser.add_argument("--frames", type=Path, nargs="+",
                        help="Optional stored images instead of the historical groups")
    parser.add_argument("--turn-log", type=Path, default=TURN_LOG)
    parser.add_argument("--lift-summary", type=Path, default=LIFT_SUMMARY)
    args = parser.parse_args(argv)
    cases = [("specified_frames", args.frames)] if args.frames else default_cases()
    report = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "offline": True, "hardware_access": False, "model_calls": False,
        "meaning": "Visual gates on stored frames; not proof of physical grasp or current layout validity",
        "cases": [replay_case(name, sources, args.reference) for name, sources in cases],
        "log_replay": replay_turn_log(args.turn_log),
        "lift_baseline_replay": replay_lift_baseline(args.lift_summary),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"out": report_path(args.out), "cases": [
        {"name": row["name"], "status": row["status"],
         "grasp": row.get("grasp"), "preclose": row.get("preclose")}
        for row in report["cases"]],
        "log_replay": {"status": report["log_replay"]["status"],
                       "old_status": report["log_replay"].get("old_status"),
                       "outcome": report["log_replay"].get("outcome")},
        "lift_baseline_replay": report["lift_baseline_replay"],
    }, ensure_ascii=False))
    return int(any(row["status"] != "replayed" for row in [
        *report["cases"], report["log_replay"], report["lift_baseline_replay"]]))


if __name__ == "__main__":
    raise SystemExit(main())
