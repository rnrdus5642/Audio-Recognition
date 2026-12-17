"""Sentence noun spelling repair using the shared word-mode matcher.

Only a heard noun span is replaced. Missing words, particles, verb endings,
negation and sentence order are never generated. The reference sentence and
judge scores are not inputs to candidate selection. CTC scores are retained
for diagnosis; word-mode phoneme matching determines the correction.
"""
import math
import re
import time
import unicodedata

import torch

from answer_policy import _EDGE_PUNCTUATION, compact, spelling_key
from word_matching import DEFAULT_WORD_THRESHOLD, overlapping_matches
from hangul_input import is_hangul_token, syllable_units, has_uncomposed_jamo

POLICY = 'shared-word-matcher-v3'
MAX_CHANGES = 3


class AcousticScorer:
    """Score full transcripts on the same audio, marginalizing word spacing."""
    def __init__(self, evidence):
        self.logp = torch.as_tensor(evidence['log_probs'], dtype=torch.float32, device='cpu').clone()
        if self.logp.ndim != 2 or not torch.isfinite(self.logp).all():
            raise ValueError('Invalid acoustic evidence')
        self.vocab = {char: int(index) for index, char in evidence['tokens'].items()}
        # A decoded space is spelling layout. Combine its frame probability with
        # blank rather than penalizing 실로폰 채 vs 실로폰채 in acoustic scoring.
        self.logp[:, 0] = torch.logaddexp(self.logp[:, 0], self.logp[:, 1])
        self.logp[:, 1] = -torch.inf
        self.cache = {}

    def loss(self, text):
        key = unicodedata.normalize('NFD', compact(text))
        if key not in self.cache:
            try:
                ids = [self.vocab[ch] for ch in key]
            except KeyError:
                return math.inf
            self.cache[key] = float(torch.nn.functional.ctc_loss(
                self.logp[:, None, :], torch.tensor(ids, dtype=torch.long),
                torch.tensor([len(self.logp)]), torch.tensor([len(ids)]),
                blank=0, reduction='sum', zero_infinity=False))
        return self.cache[key]


class SentenceCorrector:
    def __init__(self, word_matcher):
        self.word_matcher = word_matcher

    def proposals(self, text, words):
        tokens = list(re.finditer(r'\S+', text))
        proposals, seen = [], set()
        candidates = self.word_matcher.candidates(words)
        for match in self.word_matcher.span_scores(text, candidates, 1.):
            target, heard = match['target'], match['comparison_text']
            # Sentence rewriting must preserve short conditions, verb endings,
            # repetition and missing word parts. Word confirmation itself does
            # not need these replacement-boundary checks.
            if (len(target) < 3 or spelling_key(target) in self.word_matcher.action_guard.families
                    or len(syllable_units(heard)) != len(target) or match['normalization'] == 'repeated_word'
                    or match['blocked_by'] or match['similarity'] < DEFAULT_WORD_THRESHOLD
                    or (heard in words and heard != target)):
                continue
            first, last = tokens[match['match_start']], tokens[match['match_end'] - 1]
            left = first.start() + len(first.group()) - len(first.group().lstrip(_EDGE_PUNCTUATION))
            right = last.end() - len(last.group()) + len(last.group().rstrip(_EDGE_PUNCTUATION))
            raw = text[left:right]
            suffix = match['match_suffix']
            if not is_hangul_token(compact(raw)) or compact(raw) != heard + suffix:
                continue
            replacement = target + suffix
            key = (left, right, replacement)
            if raw == replacement or key in seen:
                continue
            seen.add(key)
            proposals.append({'start': left, 'end': right, 'heard': raw, 'replacement': replacement,
                              'target': target, 'phonetic_similarity': match['similarity'],
                              'comparison_text': heard, 'normalization': match['normalization'],
                              'kind': ('vocabulary_jamo' if has_uncomposed_jamo(heard) else
                                       'vocabulary_spacing' if heard == target else 'vocabulary_spelling')})
        return proposals

    def correct(self, text, words, evidence, *, truncated=False):
        started = time.perf_counter()
        result = {'policy_id': POLICY, 'raw_text': text, 'text': text, 'changed': False,
                  'changes': [], 'skipped': [], 'status': 'unchanged',
                  'acoustic_role': 'diagnostic_only',
                  'limits': {'min_phonetic_similarity': DEFAULT_WORD_THRESHOLD, 'max_changes': MAX_CHANGES}}
        try:
            if not text.strip() or truncated:
                result['status'] = 'input_not_complete'
                return result
            if not words:
                result['status'] = 'no_vocabulary'
                return result
            if evidence is None:
                result['status'] = 'no_acoustic_evidence'
                return result
            proposals = self.proposals(text, words)
            if not proposals:
                return result
            excluded, tied = overlapping_matches(proposals, 'start', 'end', 'phonetic_similarity')
            unique = [item for index, item in enumerate(proposals) if index not in excluded]
            result['skipped'] = [{**proposals[index], 'reason': 'ambiguous_vocabulary' if index in tied else 'stronger_word_match'}
                                 for index in sorted(excluded)]
            accepted = sorted(unique, key=lambda item: item['start'])[:MAX_CHANGES]
            if accepted:
                parts, offset = [], 0
                for item in accepted:
                    parts.extend([text[offset:item['start']], item['replacement']])
                    offset = item['end']
                parts.append(text[offset:])
                corrected = ''.join(parts)
                result.update(text=corrected, changes=accepted, changed=True, status='corrected')
                # Keep original-audio evidence inspectable without introducing
                # a second pass threshold that the word modes do not use.
                scorer = AcousticScorer(evidence)
                baseline = scorer.loss(text)
                for item in accepted:
                    candidate = text[:item['start']] + item['replacement'] + text[item['end']:]
                    delta = scorer.loss(candidate) - baseline
                    item['ctc_loss_increase'] = delta if math.isfinite(delta) else None
                delta = scorer.loss(corrected) - baseline
                result['ctc_loss_increase'] = delta if math.isfinite(delta) else None
            return result
        finally:
            result['inference_seconds'] = time.perf_counter() - started
