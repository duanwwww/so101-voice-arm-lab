"""User-triggered, turn-based ASR/planning/flow orchestration.

No background listening or task queue. Calling run_audio/run_text authorizes
the corresponding single ASR/planning call, matching the existing web entry.
Inject planner(prompt, payload) for offline tests; no reference answers enter
the production payload. Motion and image processing remain in their adapters.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
import math
from threading import Lock

from .model_access import ModelFailure, campus_api_key
from .turn_task import TURN_TASK_PROMPT, normalize_plan, planning_payload


class TurnSession:
    def __init__(self, access, vision, flow, grid_pitch_mm=50, *, planner=None):
        if grid_pitch_mm is not None and (
                type(grid_pitch_mm) not in (int, float) or
                not math.isfinite(grid_pitch_mm) or grid_pitch_mm <= 0):
            raise ValueError('grid_pitch_mm must be positive and finite, or None')
        self.access, self.vision, self.flow = access, vision, flow
        self.grid_pitch_mm, self.planner = grid_pitch_mm, planner
        self.dialogue = None
        self._receipts = {}
        self._lock = Lock()

    def run_text(self, text, task_id):
        if not isinstance(text, str) or not text.strip() or len(text) > 2000:
            raise ValueError('A nonempty command of at most 2000 characters is required')
        return self._run('text', text, task_id)

    def run_audio(self, audio, task_id):
        if not isinstance(audio, bytes) or not 0 < len(audio) <= 4 * 1024 * 1024:
            raise ValueError('Audio must contain 1 byte to 4 MiB')
        return self._run('audio', audio, task_id)

    def _scene(self, observation):
        if not isinstance(observation, dict):
            raise ValueError('Vision must return an observation object')
        scene = {'frame': 'robot_base', 'object_color': observation.get('color', 'blue'),
                 'object_count': observation.get('object_count', 1),
                 'grid_pitch_mm': self.grid_pitch_mm}
        if scene['object_count'] == 1:
            obj = {'color': scene['object_color']}
            # Pixel-only observations remain useful for semantic planning.
            # Missing robot-base calibration never becomes a guessed (0, 0).
            if observation.get('object_xy_mm') is not None:
                obj['xy_mm'] = observation['object_xy_mm']
                if observation.get('uncertainty_mm') is not None:
                    obj['uncertainty_mm'] = observation['uncertainty_mm']
            if 'target_on_table' in observation:
                obj['on_table'] = observation['target_on_table']
            scene['objects'] = [obj]
        return scene

    def _plan(self, payload):
        if self.planner is not None:
            return self.planner(TURN_TASK_PROMPT, payload)
        key = campus_api_key()
        if not key:
            raise ModelFailure('未找到交大 DeepSeek 凭据，未执行动作。')
        return self.access.chat_json(TURN_TASK_PROMPT, payload, key, approved_once=True)

    def _run(self, kind, value, task_id):
        if not isinstance(task_id, str) or not task_id.strip() or len(task_id) > 80:
            raise ValueError('A nonempty task_id of at most 80 characters is required')
        content = value.encode('utf-8') if kind == 'text' else value
        signature = hashlib.sha256(kind.encode() + b'\0' + content).hexdigest()
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('BUSY: a turn is running; new tasks are not queued')
        try:
            if task_id in self._receipts:
                original, result = self._receipts[task_id]
                if signature != original:
                    raise ValueError('task_id already identifies a different input')
                return deepcopy(result)
            result = {'task_id': task_id, 'status': 'running', 'input_kind': kind}
            try:
                text = value if kind == 'text' else self.access.transcribe(value, approved_once=True)
                if not isinstance(text, str) or not text.strip() or len(text) > 2000:
                    raise ValueError('ASR did not return a valid command')
                result['text'] = text
                observation = self.vision.locate()
                result['observation'] = deepcopy(observation)
                context = None if self.dialogue is None else {**self.dialogue, 'answer': text}
                payload = planning_payload(text, self._scene(observation), context)
                raw = self._plan(payload)
                result['raw_plan'] = deepcopy(raw)
                plan = normalize_plan(raw, grid_pitch_mm=self.grid_pitch_mm)
                result['plan'] = deepcopy(plan)
                if plan['operation'] == 'ask':
                    command = text if self.dialogue is None else f"{self.dialogue['command']}\n补充：{text}"
                    self.dialogue = {'command': command, 'question': plan['question']}
                    result.update(status='ask', question=plan['question'])
                elif plan['operation'] == 'ignore':
                    self.dialogue = None
                    result['status'] = 'ignored'
                else:
                    # A completed semantic task must not survive as a pending
                    # clarification if execution subsequently stops.
                    self.dialogue = None
                    execution = self.flow.run(task_id, plan)
                    result.update(status=execution['status'], execution=deepcopy(execution))
            except Exception as exc:
                result.update(status='stopped', message=f'{type(exc).__name__}: {exc}')
            # Cache failures as well: an uncertain model/motion receipt must
            # never cause implicit retry of the same user submission.
            self._receipts[task_id] = (signature, deepcopy(result))
            return deepcopy(result)
        finally:
            self._lock.release()
