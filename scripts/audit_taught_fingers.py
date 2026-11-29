"""Offline endpoint interpolation audit using the course model's full two finger meshes."""
import argparse
import hashlib
import itertools
import json
from pathlib import Path
import sys

import mujoco
import numpy as np


def _extremes(limit):
    cases = []
    for axis in range(5):
        for sign in (-limit, limit):
            value = [0.0] * 5
            value[axis] = sign
            cases.append(value)
    return cases + list(itertools.product((-limit, limit), repeat=5))


def _geometry(arm):
    parts = ("wrist_roll_follower_so101_v1", "moving_jaw_so101_v1")
    result = {}
    for part in parts:
        mesh_id = arm.model.mesh(part).id
        idx = np.flatnonzero((arm.model.geom_dataid == mesh_id) & (arm.model.geom_group == 2))
        if len(idx) != 1:
            raise ValueError(f"Expected one visual mesh for {part}")
        start, size = arm.model.mesh_vertadr[mesh_id], arm.model.mesh_vertnum[mesh_id]
        result[part] = (int(idx[0]), np.ascontiguousarray(arm.model.mesh_vert[start:start + size], dtype=float))
    return result


def _update(row, key, value, *, maximum=False):
    if key not in row or (value > row[key] if maximum else value < row[key]):
        row[key] = float(value)


def _scan(arm, geom, start, end, offset, opening, stats):
    # Working in mm. Per-vertex displacement uses differences of rigid transforms.
    # Visual mesh vertices are in MuJoCo's recentered mesh frame; geom_xmat/xpos
    # include the compiler's mesh-frame correction.
    delta = end - start
    q = arm.from_observation({f"{n}.pos": v for n, v in zip(
        ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"),
        [*start, opening])})
    first, last = {}, {}
    for index in range(26):
        q[:5] = np.deg2rad(start + offset + delta * (index / 25))
        arm.kin_data.qpos[arm.qids] = q
        mujoco.mj_kinematics(arm.model, arm.kin_data)
        for name, (geom_id, v) in geom.items():
            rot = arm.kin_data.geom_xmat[geom_id].reshape(3, 3).copy()
            trans = arm.kin_data.geom_xpos[geom_id].copy()
            if index == 0:
                first[name] = (rot, trans)
                last[name] = (rot, trans)
                continue
            old_rot, old_pos = last[name]
            step_z = (v @ (rot[2] - old_rot[2]) + (trans[2] - old_pos[2])) * 1000
            origin_rot, origin = first[name]
            travel = (v @ (rot - origin_rot).T + (trans - origin)) * 1000
            radial = float(np.sqrt(np.max(travel[:, 0]**2 + travel[:, 1]**2)))
            cosangle = (np.trace(rot @ origin_rot.T) - 1) / 2
            angle = float(np.rad2deg(np.arccos(np.clip(cosangle, -1, 1))))
            intervals = ["full"] + (["trial_20_percent"] if index <= 5 else [])
            for section in intervals:
                row = stats.setdefault(section, {}).setdefault(name, {})
                _update(row, "min_vertex_step_dz_mm", step_z.min())
                _update(row, "max_vertex_xy_from_start_mm", radial, maximum=True)
                _update(row, "max_orientation_change_deg", angle, maximum=True)
                if index == (25 if section == "full" else 5):
                    _update(row, "endpoint_min_vertex_dz_mm", travel[:, 2].min())
                    _update(row, "endpoint_max_vertex_dz_mm", travel[:, 2].max(), maximum=True)
            last[name] = (rot, trans)


def audit(course, recording):
    sys.path.insert(0, str(course.resolve()))
    from so101_core import ArmModel
    from arm_lab.teaching import BODY
    arm = ArmModel()
    geom = _geometry(arm)
    capture = json.loads(recording.read_text(encoding="utf-8-sig"))
    markers = capture["markers"]
    start = np.array([markers["grasp"]["positions"][n] for n in BODY])
    end = np.array([markers["hover"]["positions"][n] for n in BODY])
    openings = [markers[m]["positions"]["gripper"] for m in ("grasp", "hover")]
    cases = {"nominal": [[0.0] * 5], "offset_5_deg": _extremes(5), "offset_10_deg": _extremes(10)}
    out = {"schema_version": 1, "recording_sha256": hashlib.sha256(recording.read_bytes()).hexdigest(),
           "method": "Every compiled mesh vertex of fixed and moving jaw. 25 equal body-angle intervals from grasp to hover. First 5 intervals form the 20% trial. Same constant degree offsets throughout each individual path. Aggregated across both recorded marker jaw openings.",
           "zero_offset_sampling": "Each magnitude uses ten single-axis cases and all 32 independent five-axis signed corners. These discrete points do not bound a continuum of unknown errors.",
           "limitations": "Finite path samples, nominal geometry and two constant jaw settings only. No real table, cube, contact, fixtures, load, wrist camera or absolute registration validation.",
           "units": {"length": "mm", "orientation": "degrees"}, "jaw_openings_percent": openings,
           "body_joints": list(BODY), "grasp_deg": start.tolist(), "hover_deg": end.tolist(),
           "vertex_counts": {name: len(v) for name, (_, v) in geom.items()}, "groups": {},
           "physical_validation": False}
    for label, offsets in cases.items():
        stats = {"offset_cases": len(offsets)}
        for offset in offsets:
            for opening in openings:
                _scan(arm, geom, start, end, np.asarray(offset), opening, stats)
        out["groups"][label] = stats
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--course", type=Path, required=True)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    value = audit(args.course, args.recording)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(value, out, indent=2)
    print(json.dumps(value["groups"]))
