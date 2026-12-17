"""Target-independent ASR followed by phoneme matching and session confirmation."""
import hashlib
import math
from pathlib import Path
import re
import sys
import threading
import time
import unicodedata
import uuid

import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, Field
from typing import Literal
from answer_policy import ActionGuard, confirm
from shared_answers import SharedAnswers
from word_matching import WordMatcher, DEFAULT_WORD_THRESHOLD, overlapping_matches

PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))
from python.build.g2p.ko import KoreanG2P
from python.runtime.matching.confusion_matrix import ConfusionMatrix
from python.runtime.matching.matcher import Matcher

WINDOW_SECONDS = 2.5
HOP_SECONDS = 0.5
RATE = 16000
POLICY = 'orthographic-word-context-v7'
TRACE_LIMIT = 240  # Recent two minutes at the normal 0.5-second cadence.


class StartWordGame(BaseModel):
    mode: Literal['single', 'double'] = 'single'
    reference: str | None = Field(default=None, min_length=1, max_length=80)
    targets: list[str] | None = Field(default=None, min_length=1, max_length=20)
    answers: SharedAnswers | None = None
    age: Literal['unknown', '3', '4', '5', '6', 'adult'] = 'unknown'
    threshold: float = Field(default=DEFAULT_WORD_THRESHOLD, ge=0.7, le=1)
    consecutive: int = Field(default=2, ge=2, le=4)
    timeout_seconds: int | None = Field(default=None, ge=5, le=15)


class FinishWordGame(BaseModel):
    reason: Literal['stopped', 'timeout']


class WordGames:
    def __init__(self, engine, infer, save):
        self.engine, self.infer, self.save = engine, infer, save
        self.g2p = KoreanG2P()
        self.action_guard = ActionGuard()
        # Compare bounded words throughout the sentence and explicit affixes;
        # "이건 책인 거 같아" can match "책", while "책상" cannot be cut.
        self.matcher = Matcher(ConfusionMatrix.from_json(
            PROJECT / 'shared/confusion_matrices/ko_child_v2.json'), mode='exact')
        self.word_matcher = WordMatcher(self.g2p, self.matcher, self.action_guard)
        self.sessions = {}
        self.lock = threading.Lock()

    def start(self, params):
        if not self.engine.ready:
            raise HTTPException(503, '모델 준비가 끝난 뒤 시작해 주세요.')
        if params.answers is not None:
            if params.reference is not None or params.targets is not None:
                raise HTTPException(400, '공통 정답 설정과 개별 정답을 동시에 지정할 수 없습니다.')
            params = params.model_copy(update={'targets': params.answers.targets_for(params.mode)})
        if (params.reference is None) == (params.targets is None):
            raise HTTPException(400, '정답 단어 또는 후보 목록 중 하나를 입력해 주세요.')
        targets = list(dict.fromkeys(re.sub(r'[?？]+$', '', unicodedata.normalize('NFC', word.strip())).strip()
                                    for word in (params.targets if params.targets is not None else [params.reference])))
        if any(not re.fullmatch('[가-힣]{1,20}', word) for word in targets):
            raise HTTPException(400, '후보마다 띄어쓰기 없이 한글 1~20글자로 입력해 주세요. 끝의 물음표는 생략해 비교합니다.')
        if params.mode == 'double' and (params.targets is None or len(params.targets) != 2 or len(targets) != 2):
            raise HTTPException(400, '두단어 모드에서는 서로 다른 정답 단어 두 개를 입력해 주세요.')
        settings = params.model_dump()
        settings.update(reference=targets[0] if len(targets) == 1 else '', targets=targets,
                        window_seconds=WINDOW_SECONDS, hop_seconds=HOP_SECONDS,
                        policy=POLICY, threshold_calibrated=False,
                        ambiguity_policy='homophones_rejected_distinct_exact_words_choose_latest',
                        context_policy='bounded_words_anywhere_with_listed_affixes',
                        short_context_policy='one_syllable_interior_requires_identical_phonemes',
                        affix_policy='listed_affixes_and_phonetic_noun_roots_with_particles',
                        negation_policy='immediate_following_ani_or_malgo',
                        repetition_policy='complete_listed_word_only_min_2_syllables',
                        confirmation_policy='same_candidate_with_one_uncertain_check',
                        confirmation_window_checks=params.consecutive + 1,
                        action_guard='known_different_action',
                        trace_limit=TRACE_LIMIT,
                        similarity='weighted_IPA_from_recognized_spelling')
        settings['uncomposed_jamo_policy'] = 'preserve_phonemes_and_score_with_confusion_matrix'
        if params.mode == 'double':
            settings.update(completion_policy='all_words_any_order',
                            ambiguity_policy='overlapping_spans_choose_stronger_or_reject_tie',
                            confirmation_policy='per_word_confirmation_retained_until_session_end')
        session_id = uuid.uuid4().hex
        state = {'id': session_id, 'settings': settings,
                 'candidates': self.word_matcher.candidates(targets),
                 'lock': threading.Lock(), 'touched': time.monotonic(), 'index': 0,
                 'elapsed': 0.0, 'streak': 0, 'streak_target': None, 'outcome': 'listening', 'trace': [],
                 'trace_dropped_frames': 0,
                 'evidence': [], 'uncertain_checks': 0, 'confirmation_waiting': False,
                 'last': None, 'best': None, 'record': None, 'request_hash': None}
        state['words'] = {word: {'settings': settings, 'elapsed': 0.0, 'streak': 0,
                                'confirmed': False, 'confirmed_at': None, 'confirmed_text': None,
                                'confirmation_waiting': False}
                          for word in targets} if params.mode == 'double' else {}
        with self.lock:
            for key in list(self.sessions):
                if time.monotonic() - self.sessions[key]['touched'] > 600:
                    del self.sessions[key]
            if len(self.sessions) >= 128:
                finished = [key for key, value in self.sessions.items() if value['outcome'] != 'listening']
                if finished:
                    del self.sessions[finished[0]]
                else:
                    raise HTTPException(503, '진행 중인 테스트를 마친 뒤 다시 시작해 주세요.')
            self.sessions[session_id] = state
        return self.response(state)

    def get(self, session_id):
        with self.lock:
            state = self.sessions.get(session_id)
            if state is None or time.monotonic() - state['touched'] > 600:
                raise HTTPException(410, '테스트 세션이 만료되었습니다. 다시 시작해 주세요.')
            state['touched'] = time.monotonic()
            return state

    @staticmethod
    def voice_fraction(waveform):
        # Energy gate only; this is not a speech/noise classifier.
        frames = waveform[:len(waveform) // 320 * 320].reshape(-1, 320)
        return float(np.mean(np.sqrt(np.mean(frames * frames, axis=1)) >= 0.006)) if len(frames) else 0.0

    def score_candidates(self, text, candidates, fraction):
        return self.word_matcher.score_candidates(text, candidates, fraction)

    @staticmethod
    def word_progress(state):
        return [{'target': word, 'confirmed': progress['confirmed'], 'streak': progress['streak'],
                 'required': state['settings']['consecutive'],
                 'confirmed_at': progress['confirmed_at'], 'confirmed_text': progress['confirmed_text']}
                for word, progress in state['words'].items()]

    def confirm_double(self, state, scores, text, elapsed):
        """Confirm each word independently; a shared text span cannot count twice."""
        threshold = state['settings']['threshold']
        eligible = [item for item in scores if item['similarity'] >= threshold and not item['blocked_by']]
        # Keep already-confirmed words in this comparison: repeating the first
        # word must not confirm a similar-sounding second word.
        excluded_indices, tied_indices = overlapping_matches(eligible)
        excluded = {eligible[index]['target'] for index in excluded_indices}
        tied = {eligible[index]['target'] for index in tied_indices}
        passes, newly_confirmed = False, False
        for item in scores:
            word = item['target']
            progress = state['words'][word]
            if progress['confirmed']:
                continue
            passed = item in eligible and word not in excluded
            passes = passes or passed
            confirmed = confirm(progress, word if item['similarity'] > 0 else None, passed,
                                item['similarity'], text, elapsed,
                                blocked=bool(item['blocked_by']) or word in excluded,
                                ambiguous=word in tied)
            progress['elapsed'] = elapsed
            if confirmed:
                progress.update(confirmed=True, confirmed_at=elapsed, confirmed_text=text)
                newly_confirmed = True
        accepted = all(progress['confirmed'] for progress in state['words'].values())
        state['streak'] = max(progress['streak'] for progress in state['words'].values())
        state['confirmation_waiting'] = any(progress['confirmation_waiting'] and not progress['confirmed']
                                            for progress in state['words'].values())
        reason = ('all_words_confirmed' if accepted else 'word_confirmed' if newly_confirmed else
                  'ambiguous' if tied else 'confirming' if passes else
                  'uncertain_check' if state['confirmation_waiting'] else 'waiting_for_words')
        return accepted, passes, sorted(tied), reason

    def frame(self, session_id, index, elapsed, waveform, canonical, original_rate):
        state = self.get(session_id)
        timeout = state['settings']['timeout_seconds']
        if (not math.isfinite(elapsed) or elapsed < HOP_SECONDS - 0.02 or
                (timeout is not None and elapsed > timeout + 0.05)):
            raise HTTPException(400, '녹음 시각이 올바르지 않습니다.')
        if abs(len(waveform) / RATE - WINDOW_SECONDS) > 0.02:
            raise HTTPException(400, '판정 음성은 최근 2.5초여야 합니다.')
        digest = hashlib.sha256(canonical + repr(elapsed).encode()).hexdigest()
        with state['lock']:
            if index == state['index']:
                if digest != state['request_hash']:
                    raise HTTPException(409, '이미 처리한 검사와 음성 내용이 다릅니다.')
                return self.response(state)
            if state['outcome'] != 'listening':
                return self.response(state)
            if index != state['index'] + 1 or elapsed - state['elapsed'] < HOP_SECONDS - 0.05:
                raise HTTPException(409, '새로운 음성을 순서대로 보내 주세요.')
            fraction = self.voice_fraction(waveform)
            # The recognizer never receives the target, age or scoring settings.
            prediction = self.infer(waveform)
            text = prediction['text']
            scores = self.score_candidates(text, state['candidates'], fraction)
            similarity = scores[0]['similarity']
            leaders = [item['target'] for item in scores
                       if math.isclose(item['similarity'], similarity, rel_tol=0, abs_tol=1e-9)]
            selection_reason = None
            if len(leaders) > 1 and math.isclose(similarity, 1.0, rel_tol=0, abs_tol=1e-9):
                tied = [item for item in scores if item['target'] in leaders]
                # "먹이를 주자" explicitly contains two permitted answers. This
                # differs from one sound matching two candidates (낫/낮).
                distinct_exact = all(item.get('exact_spelling') and not item['blocked_by'] for item in tied)
                separate = distinct_exact and all(
                    left['match_end'] <= right['match_start'] or right['match_end'] <= left['match_start']
                    for i, left in enumerate(tied) for right in tied[i + 1:])
                if separate:
                    chosen = max(tied, key=lambda item: item['match_end'])
                    scores = [chosen] + [item for item in scores if item is not chosen]
                    leaders = [chosen['target']]
                    selection_reason = 'latest_distinct_exact_word'
            ambiguous = similarity >= state['settings']['threshold'] and len(leaders) > 1
            candidate = leaders[0] if similarity > 0 and len(leaders) == 1 else None
            matched_text = scores[0]['matched_text'] if candidate else None
            blocked_by = scores[0]['blocked_by'] if candidate else None
            passes = bool(candidate and not blocked_by and similarity >= state['settings']['threshold'])
            if state['settings']['mode'] == 'double':
                accepted, passes, tied_targets, reason = self.confirm_double(state, scores, text, elapsed)
                ambiguous = bool(tied_targets)
                selection_reason = 'all_required_words_any_order'
            else:
                accepted = confirm(state, candidate, passes, similarity, text, elapsed,
                                   blocked=bool(blocked_by), ambiguous=ambiguous)
                reason = ('different_action' if blocked_by else 'ambiguous' if ambiguous else
                          'uncertain_check' if state['confirmation_waiting'] else
                          'confirming' if passes else 'no_voice' if fraction < .04 else 'below_threshold')
                tied_targets = leaders if ambiguous else []
            frame = {'prediction': prediction, 'similarity': similarity, 'passed': passes,
                     'candidate': candidate, 'candidate_scores': scores, 'ambiguous': ambiguous,
                     'matched_text': matched_text,
                     'comparison_text': scores[0]['comparison_text'] if candidate else None,
                     'normalization': scores[0]['normalization'] if candidate else None,
                     'blocked_by': blocked_by, 'decision_reason': reason,
                     'selection_reason': selection_reason,
                     'confirmation_waiting': state['confirmation_waiting'],
                     'tied_targets': tied_targets, 'word_progress': self.word_progress(state),
                     'voice_fraction': fraction, 'elapsed_seconds': elapsed, 'frame_index': index,
                     'streak': state['streak'], 'canonical': canonical, 'source_sample_rate': original_rate}
            state['last'] = frame
            if state['best'] is None or (fraction >= 0.04 and
                    (state['best']['voice_fraction'] < 0.04 or similarity >= state['best']['similarity'])):
                state['best'] = frame
            state['trace'].append({'frame_index': index, 'elapsed_seconds': elapsed,
                                   'text': text, 'similarity': similarity, 'passed': passes,
                                   'candidate': candidate, 'ambiguous': ambiguous,
                                   'matched_text': matched_text,
                                   'comparison_text': frame['comparison_text'],
                                   'normalization': frame['normalization'],
                                   'blocked_by': blocked_by, 'decision_reason': reason,
                                   'selection_reason': selection_reason,
                                   'confirmation_waiting': state['confirmation_waiting'],
                                   'candidate_scores': scores,
                                   'streak': state['streak'], 'voice_fraction': fraction,
                                   'word_progress': frame['word_progress']})
            if len(state['trace']) > TRACE_LIMIT:
                state['trace'].pop(0)
                state['trace_dropped_frames'] += 1
            state['index'], state['elapsed'], state['request_hash'] = index, elapsed, digest
            if accepted:
                state['outcome'] = 'accepted'
            return self.response(state)

    def finish(self, session_id, reason):
        state = self.get(session_id)
        with state['lock']:
            if state['outcome'] == 'listening':
                state['outcome'] = 'retry' if reason == 'timeout' else 'stopped'
            return self.response(state)

    def response(self, state):
        if state['outcome'] != 'listening' and state['record'] is None:
            frame = state['last'] if state['outcome'] == 'accepted' else state['best']
            if frame is not None:
                # Save the exact inference window and prediction that drove the
                # decision, never a different post-confirmation re-transcription.
                state['record'] = self.save(state, frame)
        last = state['last']
        return {'session_id': state['id'], 'state': state['outcome'],
                'settings': state['settings'], 'streak': state['streak'],
                'frames': state['index'], 'elapsed_seconds': state['elapsed'],
                'similarity': last['similarity'] if last else 0.0,
                'candidate': last['candidate'] if last else None,
                'matched_text': last['matched_text'] if last else None,
                'comparison_text': last['comparison_text'] if last else None,
                'normalization': last['normalization'] if last else None,
                'blocked_by': last['blocked_by'] if last else None,
                'decision_reason': last['decision_reason'] if last else 'waiting',
                'selection_reason': last.get('selection_reason') if last else None,
                'confirmation_waiting': state['confirmation_waiting'],
                'candidate_scores': last['candidate_scores'] if last else [],
                'ambiguous': last['ambiguous'] if last else False,
                'tied_targets': last['tied_targets'] if last else [],
                'matched_target': state['streak_target'] if state['outcome'] == 'accepted' else None,
                'confirmed_targets': [word for word, progress in state['words'].items() if progress['confirmed']],
                'word_progress': self.word_progress(state),
                'passed': last['passed'] if last else False,
                'prediction': last['prediction'] if last else None,
                'record': state['record']}
