"""Sentence gate, whole-utterance, persistence and retry contracts; no model downloads."""
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf
import torch
from transformers import BatchEncoding

import server
from sentence_mode import SentenceJudges
from test_live_api import FakeEngine


class Head:
    def __init__(self, logits):
        self.logits = logits
        self.calls = 0

    def __call__(self, **batch):
        # KLUE's WordPiece tokenizer emits invalid segment-1 IDs for this base.
        assert 'token_type_ids' not in batch
        self.calls += 1
        return type('Prediction', (), {'logits': torch.tensor([self.logits])})()


class Tokenizer:
    def __init__(self):
        self.calls = []
        self.length = 8

    def __call__(self, *texts, **kwargs):
        self.calls.append(texts)
        return BatchEncoding({key: torch.ones((1, self.length), dtype=torch.long)
                              for key in ('input_ids', 'attention_mask', 'token_type_ids')})


def fake_judges():
    judge = SentenceJudges()
    judge.ready = True
    judge.manifest = {'model_version': 'test-pilot', 'policy_id': 'test-policy', 'max_tokens': 128,
                      'labels': {'grammar': ['complete', 'incomplete', 'ill_formed'], 'meaning': ['nonmatch', 'match']},
                      'thresholds': {'grammar': {'pass': .95, 'reject': .8},
                                     'meaning': {'pass': .95, 'reject': .8}}}
    judge.tokenizer = Tokenizer()
    judge.models = {'grammar': Head([10., 0., 0.]), 'meaning': Head([0., 10.])}
    judge.start_loading = lambda: None
    return judge


class SentenceGateTests(unittest.TestCase):
    def setUp(self):
        self.judge = fake_judges()

    def test_both_independent_gates_required(self):
        self.judge.models['grammar'].logits = [0., 10., 0.]
        answer = self.judge.judge('정답', '입력')
        self.assertEqual(answer['decision'], 'retry')
        self.assertEqual(answer['meaning']['decision'], 'match')
        self.judge.models['grammar'].logits = [10., 0., 0.]
        self.judge.models['meaning'].logits = [10., 0.]
        self.assertEqual(self.judge.judge('정답', '입력')['decision'], 'retry')
        self.judge.models['meaning'].logits = [0., 10.]
        self.assertEqual(self.judge.judge('정답', '입력')['decision'], 'correct')
        self.assertEqual(self.judge.tokenizer.calls[:2], [('입력',), ('정답', '입력')])

    def test_uncertainty_and_truncation_never_accept(self):
        self.assertEqual(self.judge.judge('정답', '입력', truncated=True)['decision'], 'uncertain')
        self.judge.models['meaning'].logits = [0., 1.]
        self.assertEqual(self.judge.judge('정답', '입력')['decision'], 'uncertain')

    def test_invalid_text_bypasses_models_and_does_not_leave_lock(self):
        for text, expected in [('', 'no_speech'), ('\u1100', 'uncertain')]:
            self.assertEqual(self.judge.judge('정답', text)['decision'], expected)
        self.judge.tokenizer.length = 129
        self.assertEqual(self.judge.judge('정답', '긴 문장')['input']['status'], 'too_long')
        self.assertEqual(self.judge.models['grammar'].calls, 0)
        self.judge.tokenizer.length = 8
        self.assertEqual(self.judge.judge('정답', '입력')['decision'], 'correct')

    def test_model_failure_releases_lock(self):
        self.judge.models['meaning'].logits = [float('nan'), 1.]
        with self.assertRaises(RuntimeError):
            self.judge.judge('정답', '입력')
        self.assertFalse(self.judge.busy)
        self.judge.models['meaning'].logits = [0., 10.]
        self.assertEqual(self.judge.judge('정답', '입력')['decision'], 'correct')


class SentenceApiTests(unittest.TestCase):
    def setUp(self):
        root = (server.ROOT / '04_Models_and_Experiments/sentence-mode-20261117/api-qa').resolve()
        assert root.is_relative_to(server.ROOT)
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='api-', dir=root)
        self.records = Path(self.temp.name).resolve()
        self.judge = fake_judges()
        with patch.object(server, 'Engine', FakeEngine):
            self.app = server.create_app(recordings=self.records, sentence_judges=self.judge)
        self.engine = self.app.state.engine
        self.engine.text = '실로폰채를 두 손으로 들어요'
        self.client = TestClient(self.app)
        self.client.__enter__()
        self.data = {'reference': '양손으로 실로폰채를 들어', 'session_id': 'b' * 32, 'ended_by': 'manual'}

    def tearDown(self):
        self.client.__exit__(None, None, None)
        assert self.records.is_relative_to(server.ROOT)
        self.temp.cleanup()

    def audio(self, seconds=4., silent=False):
        buffer = io.BytesIO()
        sf.write(buffer, np.zeros(round(16000 * seconds)) if silent else
                 .1 * np.sin(np.arange(round(16000 * seconds)) * .1), 16000,
                 format='WAV', subtype='PCM_16')
        return buffer.getvalue()

    def post(self, data=None, audio=None, **kwargs):
        return self.client.post('/api/sentence/audio', data=self.data if data is None else data,
                                files={'file': ('test.wav', self.audio() if audio is None else audio, 'audio/wav')}, **kwargs)

    def test_text_uses_no_audio_or_history(self):
        response = self.client.post('/api/sentence/text', json={'reference': self.data['reference'], 'utterance': '두 손으로 들어요'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['decision'], 'correct')
        self.assertEqual(self.engine.calls, [])
        self.assertEqual(list(self.records.iterdir()), [])

    def test_whole_audio_idempotency_history_and_no_false_cer(self):
        response = self.post()
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(len(self.engine.calls[0]), 4 * 16000)
        self.assertEqual(result['sentence']['utterance'], self.engine.text)
        self.assertEqual(result['sentence']['reference'], self.data['reference'])
        self.assertIsNone(result['score'])
        self.assertEqual(self.post().json(), result)
        self.assertEqual(len(self.engine.calls), 1)
        self.assertEqual(len(list(self.records.glob('*.json'))), 1)
        self.assertEqual(self.client.get('/api/history?mode=multi').json()['total'], 1)
        self.assertEqual(self.client.get('/api/history?mode=single').json()['total'], 0)
        self.assertEqual(self.client.get('/api/history?mode=double').json()['total'], 0)
        self.assertEqual(self.client.get(result['audio_url']).content, self.audio())
        for changed in [{'reference': '다른 정답'}, {'ended_by': 'limit'}]:
            self.assertEqual(self.post({**self.data, **changed}).status_code, 409)
        self.assertEqual(self.post(audio=self.audio(3)).status_code, 409)

    def test_silence_is_not_hallucinated_by_asr(self):
        result = self.post(audio=self.audio(silent=True)).json()
        self.assertEqual(result['sentence']['decision'], 'no_speech')
        self.assertEqual(self.engine.calls, [])

    def test_truncated_audio_is_not_accepted(self):
        for index, reason in enumerate(['limit', 'device']):
            result = self.post({**self.data, 'session_id': str(index) * 32, 'ended_by': reason}).json()
            self.assertEqual(result['sentence']['decision'], 'uncertain')
            self.assertEqual(result['sentence']['input']['status'], 'truncated')

    def test_pause_completion_still_requires_both_judges(self):
        result = self.post({**self.data, 'ended_by': 'silence'}).json()
        self.assertEqual(result['sentence']['decision'], 'correct')
        self.assertFalse(result['sentence']['input']['truncated'])
        self.judge.models['meaning'].logits = [10., 0.]
        wrong = self.post({**self.data, 'ended_by': 'silence', 'session_id': 'c' * 32}).json()
        self.assertEqual(wrong['sentence']['decision'], 'retry')

    def test_bad_inputs_and_unready_models_do_not_write(self):
        for data in [{**self.data, 'reference': ' '}, {**self.data, 'session_id': '../bad'}]:
            self.assertEqual(self.post(data).status_code, 400)
        self.assertEqual(self.post(audio=b'invalid').status_code, 400)
        self.assertEqual(self.post(audio=self.audio(15.1)).status_code, 400)
        self.assertEqual(self.post(headers={'Origin': 'https://example.com'}).status_code, 403)
        self.assertEqual(self.client.post('/api/sentence/text', json={'reference': ' ', 'utterance': '입력'}).status_code, 400)
        self.assertEqual(self.client.post('/api/sentence/text', json={'reference': '정답', 'utterance': '가' * 301}).status_code, 422)
        self.judge.ready = False
        self.assertEqual(self.post().status_code, 503)
        self.assertEqual(list(self.records.iterdir()), [])

    def test_busy_recovery_does_not_save_partial_result(self):
        self.judge.lock.acquire()
        try:
            self.assertEqual(self.post().status_code, 409)
        finally:
            self.judge.lock.release()
        self.assertEqual(list(self.records.iterdir()), [])
        self.assertEqual(self.post().status_code, 200)


if __name__ == '__main__':
    unittest.main(verbosity=2)
