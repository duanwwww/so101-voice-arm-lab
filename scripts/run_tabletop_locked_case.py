"""Run one reviewed tabletop executor case without ASR or an online planner.

This is deliberately a *single-case* hardware entry point.  It reads the
reviewed semantic oracle from ``configs/real_voice_e2e.json``, validates it
through the same deterministic plan normalizer used after DeepSeek, then runs
the normal fixed-camera and SO-101 executor.  It must not be presented as an
ASR or model result.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from arm_lab.tabletop_turn_runtime import RuntimeHardware, TabletopTurnRuntime
from arm_lab.turn_task import normalize_plan


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "configs/real_voice_e2e.json"
DEFAULT_MAPPING = (
    ROOT / "outputs/hardware/20261130/tabletop-map-anchor-02/tabletop-map.json")
RUN_ORDER = ("V01", "V02", "V05", "V06", "V07", "V08",
             "V03", "V04", "V09", "V10", "C02")


def load_locked_case(case_id: str, manifest_path: str | Path = DEFAULT_MANIFEST
                     ) -> dict[str, Any]:
    """Return one normalized, reviewed plan without touching any hardware."""
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if case_id not in RUN_ORDER:
        raise ValueError(f"case must be one of {', '.join(RUN_ORDER)}")
    if case_id == "C02":
        raw = {
            "operation": "pick_transfer_place", "object": "blue",
            "frame": "robot_base",
            "moves": [{"direction": "forward", "value": 5, "unit": "mm"}],
            "place": "table",
        }
        return {
            "id": "C02",
            "reference": "把蓝色木块向前移动五。→追问单位→毫米。",
            "raw_plan": raw,
            "normalized_plan": normalize_plan(
                raw, grid_pitch_mm=50.0, max_step_mm=50.0,
                max_path_mm=100.0),
            "clarification_replayed": False,
            "note": "Only the reviewed final +X 5 mm plan is physically run; "
                    "the ask turn has no motion and is not replayed here.",
        }
    cases = manifest.get("core_cases")
    if not isinstance(cases, list):
        raise ValueError("manifest core_cases must be a list")
    selected = next((row for row in cases
                     if isinstance(row, dict) and row.get("id") == case_id), None)
    if selected is None or not isinstance(selected.get("expected"), dict):
        raise ValueError(f"manifest has no reviewed expected plan for {case_id}")
    raw = deepcopy(selected["expected"])
    return {
        "id": case_id,
        "reference": str(selected.get("reference", "")),
        "raw_plan": raw,
        "normalized_plan": normalize_plan(
            raw, grid_pitch_mm=50.0, max_step_mm=50.0,
            max_path_mm=100.0),
        "clarification_replayed": None,
    }


def run(args: argparse.Namespace) -> int:
    locked = load_locked_case(args.case, args.manifest)
    hardware = RuntimeHardware(
        port=args.port,
        robot_id=args.robot_id,
        course_root=args.course_root,
        course_python=args.course_python,
        fixed_url=args.fixed_url,
        wrist_url=args.wrist_url,
    )
    runtime = TabletopTurnRuntime(
        args.mapping, args.out, hardware=hardware,
        progress=(lambda event: print(json.dumps(
            {"progress": event}, ensure_ascii=False), flush=True)
                  if args.progress else None),
    )

    def planner():
        before = runtime.locate("turn-start")
        runtime.event(
            "locked_reviewed_test_plan",
            planner_source="locked_reviewed_test_plan",
            case_id=locked["id"], reference=locked["reference"],
            raw_plan=locked["raw_plan"],
            normalized_plan=locked["normalized_plan"],
            clarification_replayed=locked["clarification_replayed"],
        )
        return (locked["reference"], deepcopy(locked["raw_plan"]),
                deepcopy(locked["normalized_plan"]), before)

    receipt = runtime._run_planned(planner)
    result = {
        "planner_source": "locked_reviewed_test_plan",
        "asr_used": False,
        "online_model_used": False,
        "case_id": locked["id"],
        "clarification_replayed": locked["clarification_replayed"],
        "receipt": receipt,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return 0 if receipt.get("status") == "completed" else 2


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", required=True, choices=RUN_ORDER)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    cli.add_argument("--mapping", type=Path, default=DEFAULT_MAPPING)
    cli.add_argument("--port", default="COM11")
    cli.add_argument("--robot-id", default="voice_arm_so101_20261129_b")
    cli.add_argument("--course-root", type=Path,
                     default=ROOT.parent / "so101_lab_new")
    cli.add_argument("--course-python", type=Path,
                     default=ROOT.parent / "so101_lab_new/.venv/Scripts/python.exe")
    cli.add_argument("--fixed-url", default="http://127.0.0.1:8782/stream.mjpg")
    cli.add_argument("--wrist-url", default="http://127.0.0.1:8780/stream.mjpg")
    cli.add_argument("--progress", action="store_true")
    cli.set_defaults(function=run)
    return cli


def main() -> int:
    args = parser().parse_args()
    return args.function(args)


if __name__ == "__main__":
    raise SystemExit(main())
