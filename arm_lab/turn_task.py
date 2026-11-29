"""Pure task contract for turn-based, multi-segment object transfer.

The model chooses semantic directions and distances.  Unit conversion, path
budgets and cumulative destinations are deterministic.  This module performs
no model calls, device access or motion, and never loads test reference answers.
"""
from __future__ import annotations

import math
from typing import Any


TURN_TASK_PROMPT = """把本回合口令转成严格JSON，不解释、不输出代码块。
允许搬运蓝色木块并放回桌面。运动格式只有以下字段：operation="pick_transfer_place"，
object="blue"，frame="robot_base"，moves为按口述顺序排列的1至4段动作，place="table"。
每段只有direction、value、unit：direction为forward/backward/left/right；value为正数；
unit为mm/cm/grid。前后左右对应固定底座+X/-X/+Y/-Y，与相机画面左右无关。
一次任务只抓一次，全部moves完成后才放下；“各”把同一个数值分配给所述各段。
保持原始方向、数值、单位和顺序，不合并斜线、不生成关节角、夹爪刻度、重试或控制代码。
仅按scene.grid_pitch_mm换算格长；缺少格长、方向、距离、单位，或不支持的对象/坐标系/
动作时，返回{"operation":"ask","question":"简短的具体追问"}，不要猜测。
超过capabilities中的单段或累计路程范围时也返回ask；往返路程不能抵消。
纯禁止口令返回{"operation":"ignore"}。禁止与动作混合且含义不清时追问。
若有dialogue，只用它补全同一个未完成的澄清任务，不重放已经完成的任务。
输入不含标准答案；只依据command、真实scene、dialogue和capabilities决定结果。"""

DIRECTIONS = {
    "forward": (1.0, 0.0),
    "backward": (-1.0, 0.0),
    "left": (0.0, 1.0),
    "right": (0.0, -1.0),
}
_PLAN_KEYS = {"operation", "object", "frame", "moves", "place"}


def _number(value: Any, label: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{label} must be a finite number, not a boolean or string")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{label} must be finite") from exc
    if not math.isfinite(result) or (positive and result <= 0):
        raise ValueError(f"{label} must be {'positive and ' if positive else ''}finite")
    return result


def _keys(value: Any, keys: set[str], label: str) -> dict:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{label} must contain exactly {sorted(keys)}")
    return value


def _text(value: Any, label: str, *, maximum: int) -> str:
    if not isinstance(value, str) or not value.strip() or len(value) > maximum:
        raise ValueError(f"{label} must be nonempty text of at most {maximum} characters")
    return value


def _xy(value: Any, label: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{label} must contain two coordinates")
    return [_number(v, label) for v in value]


def normalize_plan(raw: Any, *, grid_pitch_mm: float | None = None,
                   max_step_mm: float = 50.0, max_path_mm: float = 100.0) -> dict:
    """Validate a semantic model reply and return ordered Cartesian XY steps.

    A large semantic step is rejected, never silently split to bypass the
    single-step budget.  Cumulative travel is the sum of step magnitudes, not
    net displacement.  Empty, extra or coercible fields are not accepted.
    """
    step_limit = _number(max_step_mm, "max_step_mm", positive=True)
    path_limit = _number(max_path_mm, "max_path_mm", positive=True)
    if grid_pitch_mm is not None:
        _number(grid_pitch_mm, "grid_pitch_mm", positive=True)
    if not isinstance(raw, dict):
        raise ValueError("Model reply must be a JSON object")
    operation = raw.get("operation")
    if operation == "ask":
        _keys(raw, {"operation", "question"}, "ask reply")
        return {"operation": "ask", "question": _text(raw["question"], "question", maximum=240).strip()}
    if operation == "ignore":
        _keys(raw, {"operation"}, "ignore reply")
        return {"operation": "ignore"}
    _keys(raw, _PLAN_KEYS, "transfer plan")
    if (operation != "pick_transfer_place" or raw["object"] != "blue" or
            raw["frame"] != "robot_base" or raw["place"] != "table"):
        raise ValueError("Only blue-object transfer in robot_base followed by table placement is supported")
    moves = raw["moves"]
    if not isinstance(moves, list) or not 1 <= len(moves) <= 4:
        raise ValueError("A transfer needs 1 to 4 ordered moves")
    normalized = []
    path = 0.0
    for index, move in enumerate(moves, 1):
        _keys(move, {"direction", "value", "unit"}, f"move {index}")
        direction, unit = move["direction"], move["unit"]
        if not isinstance(direction, str) or direction not in DIRECTIONS:
            raise ValueError(f"move {index} has an unsupported direction")
        if not isinstance(unit, str) or unit not in {"mm", "cm", "grid"}:
            raise ValueError(f"move {index} has no supported explicit unit")
        value = _number(move["value"], f"move {index} value", positive=True)
        if unit == "grid" and grid_pitch_mm is None:
            raise ValueError("Grid length is missing; ask for the scene's grid unit")
        scale = {"mm": 1.0, "cm": 10.0, "grid": grid_pitch_mm}[unit]
        distance = _number(value * scale, f"move {index} distance", positive=True)
        if distance > step_limit:
            raise ValueError(f"move {index} exceeds the {step_limit:g} mm single-step budget")
        path += distance
        if not math.isfinite(path) or path > path_limit:
            raise ValueError(f"Task exceeds the {path_limit:g} mm cumulative path budget")
        dx, dy = DIRECTIONS[direction]
        normalized.append({"dx_mm": dx * distance, "dy_mm": dy * distance})
    return {"operation": operation, "object": "blue", "frame": "robot_base",
            "moves": normalized, "place": "table"}


def normalized_waypoints(plan: dict, origin_xy: Any) -> list[list[float]]:
    """Build absolute segment destinations once from the observed object origin.

    This takes a plan returned by :func:`normalize_plan`, not a raw model
    response.  Recovery reuses these destinations rather than adding the
    requested displacement to whichever pose happens to be current.
    """
    _keys(plan, _PLAN_KEYS, "normalized transfer plan")
    if (plan["operation"] != "pick_transfer_place" or plan["object"] != "blue" or
            plan["frame"] != "robot_base" or plan["place"] != "table"):
        raise ValueError("Expected a normalized blue-object transfer plan")
    if not isinstance(plan["moves"], list) or not 1 <= len(plan["moves"]) <= 4:
        raise ValueError("Expected 1 to 4 normalized moves")
    x, y = _xy(origin_xy, "origin_xy")
    targets = []
    for move in plan["moves"]:
        _keys(move, {"dx_mm", "dy_mm"}, "normalized move")
        dx = _number(move["dx_mm"], "dx_mm")
        dy = _number(move["dy_mm"], "dy_mm")
        if (dx == 0) == (dy == 0):
            raise ValueError("Each normalized semantic segment must move along exactly one axis")
        x, y = _number(x + dx, "target x"), _number(y + dy, "target y")
        targets.append([x, y])
    return targets


def planning_payload(text: str, scene: dict, dialogue: dict | None = None, *,
                     max_step_mm: float = 50.0, max_path_mm: float = 100.0) -> dict:
    """Copy only runtime facts into a planner request; never include test oracles.

    Scene and object fields are selected individually so a fixture's
    ``expected``, ``reference``, ``allowed_recipe`` or nested evaluator data
    cannot accidentally become model input.  The original ASR text is retained.
    """
    command = _text(text, "command", maximum=2000)
    if not isinstance(scene, dict):
        raise ValueError("scene must be an object")
    if scene.get("frame", "robot_base") != "robot_base":
        raise ValueError("The runtime scene must use robot_base coordinates")
    facts: dict[str, Any] = {"frame": "robot_base"}
    for key in ("object_color",):
        if key in scene:
            facts[key] = _text(scene[key], key, maximum=32)
    if "object_count" in scene:
        count = scene["object_count"]
        if type(count) is not int or not 0 <= count <= 20:
            raise ValueError("object_count must be an integer in 0..20")
        facts["object_count"] = count
    if "holding" in scene:
        if type(scene["holding"]) is not bool:
            raise ValueError("holding must be a boolean")
        facts["holding"] = scene["holding"]
    if scene.get("grid_pitch_mm") is not None:
        facts["grid_pitch_mm"] = _number(scene["grid_pitch_mm"], "grid_pitch_mm", positive=True)
    if "objects" in scene:
        objects = scene["objects"]
        if not isinstance(objects, list) or len(objects) > 20:
            raise ValueError("objects must be a list with at most 20 candidates")
        if "object_count" in facts and facts["object_count"] != len(objects):
            raise ValueError("object_count conflicts with observed objects")
        selected = []
        for obj in objects:
            if not isinstance(obj, dict):
                raise ValueError("Each observed object must be an object")
            row = {}
            for key in ("id", "color"):
                if key in obj:
                    row[key] = _text(obj[key], key, maximum=64)
            if "xy_mm" in obj:
                row["xy_mm"] = _xy(obj["xy_mm"], "object xy_mm")
            if "uncertainty_mm" in obj:
                uncertainty = _number(obj["uncertainty_mm"], "uncertainty_mm")
                if uncertainty < 0:
                    raise ValueError("uncertainty_mm cannot be negative")
                row["uncertainty_mm"] = uncertainty
            if "on_table" in obj:
                if type(obj["on_table"]) is not bool:
                    raise ValueError("on_table must be a boolean")
                row["on_table"] = obj["on_table"]
            selected.append(row)
        facts["objects"] = selected
        facts["object_count"] = len(selected)
    payload = {
        "command": command,
        "scene": facts,
        "capabilities": {
            "operation": "pick_transfer_place", "object": "blue", "frame": "robot_base",
            "max_segments": 4,
            "max_step_mm": _number(max_step_mm, "max_step_mm", positive=True),
            "max_path_mm": _number(max_path_mm, "max_path_mm", positive=True),
        },
    }
    if dialogue is not None:
        if not isinstance(dialogue, dict):
            raise ValueError("dialogue must be an object")
        context = {}
        for key in ("command", "question", "answer"):
            if key in dialogue:
                context[key] = _text(dialogue[key], f"dialogue {key}", maximum=2000)
        if context:
            payload["dialogue"] = context
    return payload
