"""Offline ASR-to-turn composition: fake access/sensors, real task and flow code."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from arm_lab.turn_flow import TurnConfig, TurnFlow
from arm_lab.turn_session import TurnSession
from arm_lab.turn_task import TURN_TASK_PROMPT
from tests.test_turn_flow import FakeMotion, FakeVision


def semantic(*moves):
    return {'operation': 'pick_transfer_place', 'object': 'blue', 'frame': 'robot_base',
            'moves': [{'direction': direction, 'value': amount, 'unit': unit}
                      for direction, amount, unit in moves], 'place': 'table'}


class FakeAccess:
    def __init__(self, transcript='把蓝块先向后再向左各二十五毫米'):
        self.transcript = transcript
        self.asr_calls = []
        self.chat_calls = []
        self.reply = semantic(('forward', 10, 'mm'))

    def transcribe(self, audio, *, approved_once=False):
        self.asr_calls.append((audio, approved_once))
        return self.transcript

    def chat_json(self, prompt, task, key, approved_once):
        self.chat_calls.append((prompt, deepcopy(task), key, approved_once))
        return deepcopy(self.reply)


class ScriptedPlanner:
    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def __call__(self, prompt, payload):
        self.calls.append((prompt, deepcopy(payload)))
        return deepcopy(self.replies.pop(0))


class TurnSessionTests(unittest.TestCase):
    def setUp(self):
        self.access = FakeAccess()
        self.motion = FakeMotion()
        self.vision = FakeVision(self.motion)
        self.flow = TurnFlow(self.motion, self.vision, TurnConfig(
            grasp_z_mm=0, grasp_height_provenance="fake calibrated table fixture"))

    def session(self, planner):
        return TurnSession(self.access, self.vision, self.flow, planner=planner)

    def test_audio_to_planner_to_real_flow_keeps_compound_order_and_one_grasp(self):
        planner = ScriptedPlanner(semantic(('backward', 25, 'mm'), ('left', 2.5, 'cm')))
        session = self.session(planner)

        result = session.run_audio(b'offline-test-audio', 'voice-1')

        self.assertEqual(result['status'], 'success', result.get('message'))
        self.assertEqual(self.access.asr_calls, [(b'offline-test-audio', True)])
        self.assertEqual(planner.calls[0][0], TURN_TASK_PROMPT)
        self.assertEqual(planner.calls[0][1]['command'], self.access.transcript)
        self.assertEqual(result['execution']['object_waypoints_xy_mm'], [[-25., 0.], [-25., 25.]])
        kinds = [command['kind'] for command in self.motion.commands]
        self.assertEqual(kinds.count('close'), 1)
        self.assertEqual(kinds.count('open'), 1)
        self.assertEqual(self.access.chat_calls, [])

    def test_ask_then_unit_answer_keeps_scene_and_clarification_not_old_actions(self):
        planner = ScriptedPlanner({'operation': 'ask', 'question': '五的单位是毫米还是厘米？'},
                                  semantic(('forward', 5, 'mm')))
        session = self.session(planner)
        self.motion.block = [20., 5.]
        first = session.run_text('把蓝块向前移动五', 'ask-1')
        self.assertEqual(first['status'], 'ask')
        self.assertEqual(self.motion.commands, [])
        self.assertEqual(self.motion.block, [20., 5.])
        locations = len(self.vision.locations)

        second = session.run_text('毫米', 'answer-1')

        self.assertEqual(second['status'], 'success', second.get('message'))
        self.assertGreater(len(self.vision.locations), locations)
        self.assertEqual(planner.calls[1][1]['dialogue'], {
            'command': '把蓝块向前移动五', 'question': '五的单位是毫米还是厘米？', 'answer': '毫米'})
        self.assertEqual(second['execution']['object_start_xy_mm'], [20., 5.])
        self.assertEqual(second['execution']['expected_object_final_xy_mm'], [25., 5.])
        self.assertIsNone(session.dialogue)
        self.assertEqual(session.run_text('把蓝块向前移动五', 'ask-1'), first)
        self.assertIsNone(session.dialogue)
        self.assertEqual(len(planner.calls), 2)

    def test_ignore_never_calls_flow_or_motion(self):
        session = self.session(ScriptedPlanner({'operation': 'ignore'}))
        result = session.run_text('不要移动蓝块', 'ignore-1')
        self.assertEqual(result['status'], 'ignored')
        self.assertEqual(result['plan'], {'operation': 'ignore'})
        self.assertNotIn('execution', result)
        self.assertEqual(self.motion.commands, [])

    def test_same_id_caches_audio_and_motion_and_is_bound_to_original_input(self):
        planner = ScriptedPlanner(semantic(('forward', 10, 'mm')))
        session = self.session(planner)
        first = session.run_audio(b'once', 'same')
        count = len(self.motion.commands)
        first['plan']['moves'][0]['dx_mm'] = 999
        second = session.run_audio(b'once', 'same')
        self.assertEqual(second['plan']['moves'][0]['dx_mm'], 10.)
        self.assertEqual(len(self.access.asr_calls), 1)
        self.assertEqual(len(planner.calls), 1)
        self.assertEqual(len(self.motion.commands), count)
        with self.assertRaises(ValueError):
            session.run_audio(b'different', 'same')
        with self.assertRaises(ValueError):
            session.run_text(self.access.transcript, 'same')

    def test_busy_submission_is_rejected_without_queueing_or_reading_again(self):
        attempts = []

        def planner(_prompt, _payload):
            with self.assertRaisesRegex(RuntimeError, 'BUSY'):
                session.run_text('把蓝块向后移动十毫米', 'nested')
            attempts.append(len(self.vision.locations))
            return {'operation': 'ignore'}

        session = self.session(planner)
        result = session.run_text('不要移动', 'outer')
        self.assertEqual(result['status'], 'ignored')
        self.assertEqual(attempts, [1])
        self.assertEqual(len(self.vision.locations), 1)
        self.assertEqual(self.motion.commands, [])

    def test_fresh_observation_enters_planning_and_oracles_do_not(self):
        original_locate = self.vision.locate

        def locate():
            return {**original_locate(), 'expected': {'dx_mm': 999},
                    'allowed_recipe': 'move 999', 'raw_image': 'secret-image'}

        self.vision.locate = locate
        planner = ScriptedPlanner(semantic(('forward', 10, 'mm')),
                                  semantic(('right', 10, 'mm')))
        session = self.session(planner)
        self.assertEqual(session.run_text('向前十毫米', 'one')['status'], 'success')
        self.motion.block = [21., 8.]
        second = session.run_text('向右十毫米', 'two')
        self.assertEqual(second['status'], 'success', second.get('message'))
        payload = planner.calls[1][1]
        self.assertEqual(payload['scene']['objects'][0]['xy_mm'], [21., 8.])
        self.assertEqual(payload['scene']['grid_pitch_mm'], 50.)
        encoded = json.dumps(payload)
        for forbidden in ('expected', 'allowed_recipe', '999', 'secret-image'):
            self.assertNotIn(forbidden, encoded)
        self.assertEqual(second['execution']['object_start_xy_mm'], [21., 8.])

    def test_missing_base_mapping_allows_semantics_but_real_flow_stops_before_motion(self):
        self.vision.locate = lambda: {'object_xy_mm': None, 'uncertainty_mm': None,
                                     'object_pixel': [320, 240], 'usable_for_motion': False,
                                     'mapping_reason': 'robot base calibration missing'}
        planner = ScriptedPlanner(semantic(('forward', 10, 'mm')))
        result = self.session(planner).run_text('向前十毫米', 'no-mapping')
        self.assertEqual(len(planner.calls), 1)
        self.assertNotIn('xy_mm', planner.calls[0][1]['scene']['objects'][0])
        self.assertEqual(result['status'], 'stopped')
        self.assertIn('object position', result['execution']['message'])
        self.assertEqual(self.motion.commands, [])

    def test_invalid_reply_is_cached_and_never_reaches_flow(self):
        planner = ScriptedPlanner(semantic(('forward', True, 'mm')))
        session = self.session(planner)
        first = session.run_text('向前十毫米', 'bad-json')
        self.assertEqual(first['status'], 'stopped')
        self.assertNotIn('execution', first)
        self.assertEqual(session.run_text('向前十毫米', 'bad-json'), first)
        self.assertEqual(len(planner.calls), 1)
        self.assertEqual(self.motion.commands, [])

    def test_default_planner_uses_campus_access_once_without_leaking_key(self):
        session = TurnSession(self.access, self.vision, self.flow)
        with patch('arm_lab.turn_session.campus_api_key', return_value='fake-local-key'):
            result = session.run_text('把蓝块向前移动十毫米', 'campus-fake')
        self.assertEqual(result['status'], 'success', result.get('message'))
        prompt, payload, key, approved = self.access.chat_calls[0]
        self.assertEqual(prompt, TURN_TASK_PROMPT)
        self.assertEqual(payload['command'], '把蓝块向前移动十毫米')
        self.assertEqual(key, 'fake-local-key')
        self.assertTrue(approved)
        self.assertNotIn('fake-local-key', json.dumps(result, ensure_ascii=False))

    def test_missing_key_and_invalid_audio_do_not_call_models_or_move(self):
        session = TurnSession(self.access, self.vision, self.flow)
        with patch('arm_lab.turn_session.campus_api_key', return_value=''):
            result = session.run_text('向前十毫米', 'no-key')
        self.assertEqual(result['status'], 'stopped')
        self.assertEqual(self.access.chat_calls, [])
        for audio in (b'', 'not-bytes', b'0' * (4 * 1024 * 1024 + 1)):
            with self.assertRaises(ValueError):
                session.run_audio(audio, 'bad-audio')
        self.assertEqual(self.access.asr_calls, [])
        self.assertEqual(self.motion.commands, [])


if __name__ == '__main__':
    unittest.main()
