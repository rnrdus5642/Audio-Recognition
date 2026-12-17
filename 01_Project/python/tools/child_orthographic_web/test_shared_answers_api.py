"""Cross-mode reuse, saved settings, validation, and immutable trial context."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

import server
from test_live_api import FakeEngine
from test_sentence_api import fake_judges


class SharedAnswersTests(unittest.TestCase):
    def setUp(self):
        root = (server.ROOT / '04_Models_and_Experiments/sentence-mode-20261117/shared-answer-qa').resolve()
        assert root.is_relative_to(server.ROOT)
        root.mkdir(parents=True, exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix='api-', dir=root)
        self.records = Path(self.temp.name).resolve()
        self.app = self.make_app()
        self.client = TestClient(self.app)
        self.client.__enter__()
        buffer = io.BytesIO()
        sf.write(buffer, np.full(40000, .03, dtype=np.float32), 16000, format='WAV', subtype='PCM_16')
        self.audio = buffer.getvalue()

    def make_app(self):
        with patch.object(server, 'Engine', FakeEngine):
            return server.create_app(recordings=self.records, sentence_judges=fake_judges())

    def tearDown(self):
        self.client.__exit__(None, None, None)
        assert self.records.is_relative_to(server.ROOT)
        self.temp.cleanup()

    def save(self, **changes):
        value = self.client.get('/api/answers').json()
        value.update(changes)
        response = self.client.put('/api/answers', json=value)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def start(self, answers, mode='single'):
        response = self.client.post('/api/game/start', json={'mode': mode, 'answers': answers})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def frame(self, session, index):
        response = self.client.post(f'/api/game/{session}/frame',
                                    files={'file': ('audio.wav', self.audio, 'audio/wav')},
                                    data={'frame_index': index, 'elapsed_seconds': index * .5})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()

    def sentence_audio(self, answers, session='a' * 32):
        return self.client.post('/api/sentence/audio', files={'file': ('audio.wav', self.audio, 'audio/wav')},
                                data={'answers': json.dumps(answers, ensure_ascii=False),
                                      'session_id': session, 'ended_by': 'manual'})

    def test_saved_answer_set_survives_app_restart_and_does_not_become_history(self):
        self.client.get('/api/answers')
        self.assertEqual(list(self.records.iterdir()), [])
        answers = self.save(words=[' 책? ', '사과'], reference='  책을  들어 ', double_targets=['책', '사과'])
        self.assertEqual(answers['words'], ['책', '사과'])
        self.assertEqual(answers['reference'], '책을 들어')
        with TestClient(self.make_app()) as restarted:
            self.assertEqual(restarted.get('/api/answers').json(), answers)
            self.assertEqual(restarted.get('/api/history').json()['total'], 0)

    def test_all_modes_resolve_same_shared_words_and_reference(self):
        answers = self.save(words=['책', '사과', '들어'], reference='책을 들어', double_targets=['책', '들어'])
        self.assertEqual(self.start(answers)['settings']['targets'], answers['words'])
        double = self.start(answers, 'double')
        self.assertEqual(double['settings']['targets'], ['책', '들어'])
        self.assertEqual(double['settings']['answers'], answers)
        response = self.client.post('/api/sentence/text', json={'answers': answers, 'utterance': '책을 들어'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['reference'], answers['reference'])
        self.assertEqual(response.json()['answers'], answers)
        # Registered words outside the current pair cannot complete that pair.
        self.app.state.engine.text = '사과'
        self.frame(double['session_id'], 1)
        self.assertEqual(self.frame(double['session_id'], 2)['confirmed_targets'], [])
        self.app.state.engine.text = '책 들어'
        self.frame(double['session_id'], 3)
        self.assertEqual(self.frame(double['session_id'], 4)['state'], 'accepted')

    def test_validation_and_stale_save_never_replace_saved_set(self):
        answers = self.save(words=['책', '사과'], reference='책을 들어', double_targets=['책', '사과'])
        for changes in [{'words': ['책', '책?']}, {'words': ['two words']},
                        {'double_targets': ['책', '공']}, {'double_targets': ['책', '책']},
                        {'reference': '가' * 301}, {'words': ['책'] * 21}]:
            with self.subTest(changes=changes):
                response = self.client.put('/api/answers', json={**answers, **changes})
                self.assertEqual(response.status_code, 422)
                self.assertEqual(self.client.get('/api/answers').json(), answers)
        stale = self.client.put('/api/answers', json={**answers, 'revision': 0})
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(self.client.get('/api/answers').json(), answers)
        self.assertEqual(list((self.records / '.settings').glob('*.tmp')), [])

    def test_trial_snapshot_is_stable_after_edit_and_audio_retry_checks_context(self):
        original = self.save(words=['책', '사과'], reference='책을 들어', double_targets=['책', '사과'])
        game = self.start(original)
        changed = self.save(words=['자동차', '공'], reference='공을 들어', double_targets=['자동차', '공'])
        self.app.state.engine.text = '책'
        self.frame(game['session_id'], 1)
        result = self.frame(game['session_id'], 2)
        self.assertEqual(result['state'], 'accepted')
        self.assertEqual(result['record']['game']['settings']['answers'], original)
        first = self.sentence_audio(original)
        self.assertEqual(first.status_code, 200, first.text)
        self.assertEqual(first.json()['answers'], original)
        self.assertEqual(first.json()['reference'], '책을 들어')
        self.assertEqual(self.sentence_audio(original).json(), first.json())
        self.assertEqual(self.sentence_audio(changed).status_code, 409)
        self.assertEqual(self.client.get('/api/answers').json(), changed)

    def test_missing_mode_answers_and_conflicting_sources_are_rejected(self):
        answers = self.save(words=['책'], reference='', double_targets=['책'])
        self.assertEqual(self.client.post('/api/game/start', json={'answers': answers, 'mode': 'double'}).status_code, 400)
        self.assertEqual(self.client.post('/api/sentence/text', json={'answers': answers, 'utterance': '책'}).status_code, 400)
        self.assertEqual(self.client.post('/api/game/start', json={'answers': answers, 'targets': ['책']}).status_code, 400)
        self.assertEqual(self.client.post('/api/sentence/text', json={'answers': answers, 'reference': '책', 'utterance': '책'}).status_code, 400)
        malformed = self.client.post('/api/sentence/audio', files={'file': ('audio.wav', self.audio, 'audio/wav')},
                                     data={'answers': '{bad json', 'session_id': 'b' * 32})
        self.assertEqual(malformed.status_code, 400)


if __name__ == '__main__':
    unittest.main()
