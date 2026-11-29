"""Read a stopped contact recording to seed a new journal without changing the original."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from arm_lab.contact_survey import _pose
from scripts.teaching_reader import JOINTS


LEGACY_LAYOUT = {"A": [-1, -1], "B": [1, -1], "P": [0, 1], "E": [0, 0]}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _contact(row):
    point, pose, recorded_at = row["point"], row["pose"], row["recorded_at"]
    if point not in ("A", "B", "P", "E", "TOP") or not math.isfinite(recorded_at):
        raise ValueError("触点名或采样时间无效")
    _pose(pose)
    for field in ("status", "torque", "positions"):
        values = pose[field]
        if set(values) != set(JOINTS) or not np.isfinite(list(values.values())).all():
            raise ValueError("缺少六轴读数")
        if field != "positions" and any(values.values()):
            raise ValueError("触点采样时六轴未卸力或有报警")
    return {"point": point, "pose": pose, "recorded_at": recorded_at}


def _legacy_identity(folder, progress):
    register_path = folder / "start-registers.json"
    report = json.loads(register_path.read_bytes())
    if (report["status"] != "read_complete" or
            report["calibration_comparison"]["matches_device_registers"] is not True):
        raise ValueError("原采集未完成设备校准核对")
    cal = Path(report["local_calibration_path"]).read_bytes()
    if json.loads(cal) != report["local_calibration"]:
        raise ValueError("校准文件与当时记录的设备身份不匹配")
    return {"port": report["port"], "robot_id": report["robot_id"],
            "calibration_sha256": _digest(cal), "paper_sha256": progress["paper_sha256"],
            "block_sha256": progress["block_sha256"], "layout": progress.get("layout", LEGACY_LAYOUT)}


def load_previous(source, *, port, robot_id, paper_sha256, block_sha256, calibration_sha256, layout):
    """Return (active_records, provenance) for a fresh output directory.

    Record the pair as the first event in the new journal:
    {"event": "resume", "records": active_records, "source": provenance}.
    A verified current hardware calibration digest must be supplied by the caller.
    """
    source = Path(source).resolve(strict=True)
    journal = source / "contacts.jsonl"
    before = journal.stat()
    raw = journal.read_bytes()
    expected = {"port": port, "robot_id": robot_id, "paper_sha256": paper_sha256,
                "block_sha256": block_sha256, "calibration_sha256": calibration_sha256, "layout": layout}
    progress_path = source / "survey-progress.json"
    progress = json.loads(progress_path.read_bytes()) if progress_path.exists() else {}
    records = []
    inherited_identity = None
    complete, _, tail = raw.rpartition(b"\n")
    events = complete.splitlines()
    for number, line in enumerate(events, 1):
        try:
            event = json.loads(line)
            kind = event["event"]
            if kind == "resume" and number == 1:
                inherited_identity = event["source"]["identity"]
                records = [_contact(r) for r in event["records"]]
            elif kind == "mark":
                records.append(_contact(event))
            elif kind == "undo":
                if not records or records[-1]["point"] != event["point"]:
                    raise ValueError("撤回事件与已有触点不符")
                records.pop()
            elif kind != "rejected":
                raise ValueError("未知触点事件")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"第 {number} 行触点记录无效：{exc}") from exc
    identity = inherited_identity or _legacy_identity(source, progress)
    for key, value in expected.items():
        if not value or identity.get(key) != value or (key in progress and progress[key] != value):
            raise ValueError(f"不能沿用此次采集，{key} 不匹配")
    after = journal.stat()
    if before.st_size != len(raw) or (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError("原记录仍在写入，请先关闭原采集窗口")
    return records, {"directory": str(source), "journal_sha256": _digest(raw),
                     "identity": expected, "complete_events": len(events),
                     "uncommitted_tail_bytes": len(tail)}
