"""Shared word matching, preserved sentence content, and API provenance."""
import json
import threading
import unicodedata
import unittest

import numpy as np
import torch

import server
from sentence_correction import AcousticScorer, SentenceCorrector
import test_sentence_api
from word_game import WordGames


def acoustic_evidence(text, *, supported=True, ambiguous=False):
    """Deterministic CTC frame fixture; not real speech accuracy evidence."""
    jamo = unicodedata.normalize('NFD', text)
    chars = sorted(set(jamo + unicodedata.normalize('NFD', '실로폰채 실로폰재')) - {' '})
    tokens = {0: '<blank>', 1: ' ', **{i + 2: char for i, char in enumerate(chars)}}
    vocab = {value: key for key, value in tokens.items()}
    frames = []
    for char in jamo:
        blank = torch.full((len(tokens),), -20.); blank[0] = 20.; frames.append(blank)
        frame = torch.full((len(tokens),), -20.); frame[vocab[char]] = 20.
        if supported and char == '\u1166':  # 에 / 애 spelling ambiguity.
            frame[vocab['\u1162']] = 19.8
        if ambiguous and char == '\u110e':
            frame[vocab['\u110c']] = 19.8
        frames.append(frame)
    return {'tokens': tokens, 'log_probs': torch.stack(frames).log_softmax(-1)}


class CorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        games = WordGames(None, None, None)
        cls.games = games
        cls.corrector = SentenceCorrector(games.word_matcher)

    def fix(self, text, words=None, **kwargs):
        return self.corrector.correct(text, words or ['실로폰채', '들어'], acoustic_evidence(text, **kwargs))

    def test_reported_spelling_and_spacing_use_audio_without_changing_two_hands(self):
        raw = '두 손으로 실로폰 체를 들어'
        result = self.fix(raw)
        self.assertEqual(result['raw_text'], raw)
        self.assertEqual(result['text'], '두 손으로 실로폰채를 들어')
        self.assertEqual(len(result['changes']), 1)
        self.assertEqual(result['changes'][0]['target'], '실로폰채')
        self.assertLess(result['changes'][0]['ctc_loss_increase'], 1.)
        scorer = AcousticScorer(acoustic_evidence(raw))
        self.assertAlmostEqual(scorer.loss(raw), scorer.loss(raw.replace('실로폰 체', '실로폰체')))

    def test_word_matching_decides_and_audio_score_is_diagnostic(self):
        raw = '두 손으로 실로폰 체를 들어'
        result = self.fix(raw, supported=False)
        self.assertEqual(result['text'], '두 손으로 실로폰채를 들어')
        self.assertEqual(result['acoustic_role'], 'diagnostic_only')
        self.assertGreater(result['changes'][0]['ctc_loss_increase'], 1.)

    def test_two_spelling_errors_match_the_same_root_as_word_modes(self):
        raw = '양쪽 손으로 실로펀 체를 들어'
        result = self.fix(raw)
        self.assertEqual(result['text'], '양쪽 손으로 실로폰채를 들어')
        scores = self.games.score_candidates(raw, self.games.word_matcher.candidates(['실로폰채', '들어']), 1.)
        word = next(item for item in scores if item['target'] == '실로폰채')
        self.assertEqual(word['matched_text'], '실로펀 체를')
        self.assertEqual(word['comparison_text'], '실로펀체')
        self.assertAlmostEqual(word['similarity'], .95)
        self.assertEqual(result['changes'][0]['phonetic_similarity'], word['similarity'])

    def test_partial_jamo_uses_the_word_score_and_preserves_the_sentence(self):
        for raw, expected in [('ᅵᆯ로폰채를 두 손으로 들어', '실로폰채를 두 손으로 들어'),
                              ('두 손으로 ᄉᆯ로폰채를 들어', '두 손으로 실로폰채를 들어'),
                              ('한손으로 ᅵᆯ로폰채를 안 들어', '한손으로 실로폰채를 안 들어')]:
            with self.subTest(raw=raw):
                result = self.fix(raw)
                self.assertEqual(result['raw_text'], raw)
                self.assertEqual(result['text'], expected)
                self.assertEqual(result['changes'][0]['kind'], 'vocabulary_jamo')
                word = self.games.score_candidates(raw, self.games.word_matcher.candidates(['실로폰채']), 1.)[0]
                self.assertAlmostEqual(word['similarity'], .94)
                self.assertEqual(result['changes'][0]['phonetic_similarity'], word['similarity'])
        # Low information and missing entire syllables cannot be filled in.
        for raw in ['ᄉ를 두 손으로 들어', '로폰채를 두 손으로 들어', 'ㅅ를 두 손으로 들어']:
            self.assertEqual(self.fix(raw)['text'], raw)
        ambiguous = self.fix('ᅵᆯ로폰낟', words=['실로폰낫', '실로폰낮'])
        self.assertFalse(ambiguous['changed'])
        self.assertTrue(any(item['reason'] == 'ambiguous_vocabulary' for item in ambiguous['skipped']))

    def test_existing_different_word_and_ambiguous_candidates_are_preserved(self):
        raw = '두 손으로 실로폰 체를 들어'
        known = self.fix(raw, words=['실로폰체', '실로폰채'])
        self.assertEqual(known['text'], '두 손으로 실로폰체를 들어')
        stronger = self.fix(raw, words=['실로폰채', '실로폰재'], ambiguous=True)
        self.assertEqual(stronger['text'], '두 손으로 실로폰채를 들어')
        ambiguous = self.fix('실로폰낟', words=['실로폰낫', '실로폰낮'])
        self.assertFalse(ambiguous['changed'])
        self.assertTrue(any(item['reason'] == 'ambiguous_vocabulary' for item in ambiguous['skipped']))

    def test_negation_wrong_action_and_one_hand_are_not_rewritten(self):
        for raw, expected in [
            ('한 손으로 실로폰 체를 들어', '한 손으로 실로폰채를 들어'),
            ('두 손으로 실로폰 체를 들지 마', '두 손으로 실로폰채를 들지 마'),
            ('두 손으로 실로폰 체를 내려', '두 손으로 실로폰채를 내려'),
            ('두 손으로 실로폰 체를 안 들어', '두 손으로 실로폰채를 안 들어'),
        ]:
            with self.subTest(raw=raw):
                self.assertEqual(self.fix(raw, words=['실로폰채', '양손', '들어'])['text'], expected)

    def test_missing_words_particles_boundaries_and_large_errors_are_not_repaired(self):
        for raw in ['두 손으로 들어', '양손으로 실로폰을 들어', '두 손으로 슬리펀체를 들어',
                    '두 손으로 새실로폰체를 들어',
                    '두 손으로 실로폰채들을 들어', '두 손으로 실로폰체\u1100를 들어']:
            with self.subTest(raw=raw):
                self.assertEqual(self.fix(raw)['text'], raw)

    def test_bare_word_and_punctuation_keep_sentence_parts(self):
        self.assertEqual(self.fix('양손 실로폰 체')['text'], '양손 실로폰채')
        self.assertEqual(self.fix('한 손으로 "실로펀 체를" 들어!')['text'], '한 손으로 "실로폰채를" 들어!')
        self.assertEqual(self.fix('한 손으로 실로펀, 체를 들어')['text'], '한 손으로 실로펀, 체를 들어')

    def test_no_audio_vocabulary_or_complete_utterance_means_no_correction(self):
        raw = '두 손으로 실로폰 체를 들어'
        for words, evidence, options in [(['실로폰채'], None, {}), ([], acoustic_evidence(raw), {}),
                                        (['실로폰채'], acoustic_evidence(raw), {'truncated': True})]:
            result = self.corrector.correct(raw, words, evidence, **options)
            self.assertFalse(result['changed'])
            self.assertEqual(result['text'], raw)
        self.assertFalse(self.corrector.correct('', ['실로폰채'], None)['changed'])


class CorrectionApiTests(unittest.TestCase):
    setUp = test_sentence_api.SentenceApiTests.setUp
    tearDown = test_sentence_api.SentenceApiTests.tearDown
    audio = test_sentence_api.SentenceApiTests.audio
    post = test_sentence_api.SentenceApiTests.post

    def test_audio_preserves_raw_prediction_and_judges_corrected_text_once(self):
        raw = '두 손으로 실로폰 체를 들어'
        self.engine.text = raw
        self.engine.transcribe_with_evidence = lambda wave: (self.engine.transcribe(wave), acoustic_evidence(raw))
        answers = {'revision': 0, 'words': ['실로폰채', '들어'], 'double_targets': ['실로폰채', '들어'],
                   'reference': self.data['reference']}
        data = {'session_id': 'd' * 32, 'ended_by': 'silence', 'answers': json.dumps(answers, ensure_ascii=False)}
        first = self.post(data).json()
        self.assertEqual(first['prediction']['text'], raw)
        self.assertEqual(first['sentence']['utterance'], '두 손으로 실로폰채를 들어')
        self.assertTrue(first['correction']['changed'])
        self.assertEqual(self.judge.tokenizer.calls[0], ('두 손으로 실로폰채를 들어',))
        self.assertEqual(self.post(data).json(), first)
        self.assertEqual(len(self.engine.calls), 1)
        self.judge.models['meaning'].logits = [10., 0.]
        self.assertEqual(self.post({**data, 'session_id': 'e' * 32}).json()['sentence']['decision'], 'retry')

    def test_recovered_jamo_runs_both_judges_but_unresolved_jamo_stays_uncertain(self):
        answers = {'revision': 0, 'words': ['실로폰채', '들어'], 'double_targets': ['실로폰채', '들어'],
                   'reference': self.data['reference']}
        for index, prefix in enumerate(['', '스ᅵ ']):
            raw = prefix + 'ᅵᆯ로폰채를 두 손으로 들어'
            self.engine.text = raw
            self.engine.transcribe_with_evidence = lambda wave: (self.engine.transcribe(wave), acoustic_evidence(raw))
            self.judge.tokenizer.calls.clear()
            data = {'session_id': str(index) * 32, 'ended_by': 'silence', 'answers': json.dumps(answers, ensure_ascii=False)}
            result = self.post(data).json()
            self.assertEqual(result['prediction']['text'], raw)
            self.assertEqual(result['correction']['text'], prefix + '실로폰채를 두 손으로 들어')
            if not prefix:
                self.assertEqual(result['sentence']['decision'], 'correct')
                self.assertEqual(len(self.judge.tokenizer.calls), 2)
            else:
                self.assertEqual(result['sentence']['decision'], 'uncertain')
                self.assertEqual(result['sentence']['input']['status'], 'uncomposed_text')
                self.assertEqual(self.judge.tokenizer.calls, [])


class InferenceEvidenceTests(unittest.TestCase):
    def test_evidence_and_plain_asr_share_one_forward_and_keep_raw_decoder(self):
        evidence = acoustic_evidence('실로폰 체를 들어')
        # Exercise the real engine wrapper with a tiny deterministic model.
        class Model:
            calls = 0
            def __call__(self, **kwargs):
                self.calls += 1
                return type('Output', (), {'last_hidden_state': evidence['log_probs'][None, :, :]})()
            def _get_feat_extract_output_lengths(self, lengths):
                return torch.tensor([len(evidence['log_probs'])])
        engine = server.Engine.__new__(server.Engine)
        engine.ready, engine.busy, engine.device = True, False, 'cpu'
        engine.lock, engine.tokens = threading.Lock(), evidence['tokens']
        engine.model, engine.head = Model(), torch.nn.Identity()
        waveform = np.zeros(16000, dtype=np.float32)
        raw = engine.transcribe(waveform)
        self.assertEqual(engine.model.calls, 1)
        predicted, proof = engine.transcribe_with_evidence(waveform)
        self.assertEqual(engine.model.calls, 2)
        self.assertEqual(raw['text'], predicted['text'])
        self.assertNotIn('log_probs', predicted)
        self.assertEqual(proof['log_probs'].shape, evidence['log_probs'].shape)
        self.assertFalse(engine.lock.locked())


if __name__ == '__main__':
    unittest.main()
