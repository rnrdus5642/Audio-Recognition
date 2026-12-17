"""Word spans and phoneme scores shared by all three modes."""
from answer_policy import context_spans, spelling_key
from hangul_input import has_uncomposed_jamo

DEFAULT_WORD_THRESHOLD = .85


def overlapping_matches(items, start='match_start', end='match_end', score='similarity'):
    """Return weaker and tied indices; a shared span cannot count twice."""
    import math
    excluded, tied = set(), set()
    for i, left in enumerate(items):
        for j in range(i + 1, len(items)):
            right = items[j]
            if left[end] <= right[start] or right[end] <= left[start]:
                continue
            if math.isclose(left[score], right[score], rel_tol=0, abs_tol=1e-9):
                excluded.update((i, j)); tied.update((i, j))
            else:
                excluded.add(i if left[score] < right[score] else j)
    return excluded, tied


class WordMatcher:
    def __init__(self, g2p, matcher, action_guard):
        self.g2p, self.matcher, self.action_guard = g2p, matcher, action_guard

    def candidates(self, words):
        return [(word, self.g2p.to_ipa(word)) for word in words]

    def span_scores(self, text, candidates, fraction):
        if fraction < .04:
            return
        phonemes_by_text = {}
        for span in context_spans(text, {word for word, _ in candidates}, self.action_guard):
            if span.normalized not in phonemes_by_text:
                phonemes_by_text[span.normalized] = self.g2p.to_ipa(span.normalized)
            user = phonemes_by_text[span.normalized]
            for target, phonemes in candidates:
                if span.owner and span.owner != target and user != phonemes:
                    continue
                if not span.at_end and len(target) == 1 and user != phonemes:
                    continue
                yield {'target': target, 'similarity': self.matcher.score_against(user, phonemes)[1],
                       'matched_text': span.raw, 'comparison_text': span.normalized,
                       'normalization': span.reason,
                       'blocked_by': self.action_guard.conflict(span.normalized, target),
                       'match_start': span.start, 'match_end': span.end,
                       'match_suffix': span.suffix,
                       'uncomposed_jamo': has_uncomposed_jamo(span.normalized),
                       'exact_spelling': spelling_key(span.normalized) == spelling_key(target)}

    def score_candidates(self, text, candidates, fraction):
        best = {word: {'target': word, 'similarity': 0., 'matched_text': None,
                       'comparison_text': None, 'normalization': None, 'blocked_by': None,
                       'match_start': None, 'match_end': None, 'match_suffix': '',
                       'uncomposed_jamo': False, 'exact_spelling': False}
                for word, _ in candidates}
        # Strictly greater retains the previous tail-first tie ordering.
        for item in self.span_scores(text, candidates, fraction):
            if item['similarity'] > best[item['target']]['similarity']:
                best[item['target']] = item
        return sorted(best.values(), key=lambda item: item['similarity'], reverse=True)
