import unittest
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
from comparison_watch import (matching_baseline, comparison_lines, history_key,
                              previous_best_lines, make_discover)


def score(manifest='monitor', weights='final', per=.08, records=1797):
    return {'status': 'complete', 'metric': 'atomic_IPA_phone_error_rate',
            'identity': {'manifest_sha256': manifest, 'weights_sha256': weights, 'device': 'cpu'},
            'macro_per': per, 'groups': {'all': {'records': records},
                **{f'age:{age}': {'per': per} for age in range(3, 7)}}}


class BaselineReportingTests(unittest.TestCase):
    def test_same_split_final_model_and_delta_direction(self):
        current, baseline = score(weights='training', per=.06), score(per=.08)
        selected = matching_baseline(current, [baseline], 'final')
        self.assertIs(selected, baseline)
        self.assertIn('-2.00%p', '\n'.join(comparison_lines(current, selected)))
        self.assertIn('8.00%', '\n'.join(comparison_lines(current, selected)))

    def test_rejects_other_split_weights_record_count_and_unfinished_results(self):
        current = score(weights='training')
        candidates = [score(manifest='test'), score(weights='base'), score(records=10)]
        partial = score()
        partial['status'] = 'partial'
        candidates.append(partial)
        self.assertIsNone(matching_baseline(current, candidates, 'final'))

    def test_cer_is_never_used_as_per(self):
        current, baseline = score(), score()
        baseline['metric'] = 'character_error_rate'
        self.assertIsNone(matching_baseline(current, [baseline], 'final'))
        current['metric'] = 'character_error_rate'
        self.assertIsNone(matching_baseline(current, [score()], 'final'))

    def test_missing_baseline_does_not_show_a_numeric_comparison(self):
        text = '\n'.join(comparison_lines(score(), None))
        self.assertNotIn('%', text)

    def test_nonfinite_baseline_is_rejected(self):
        self.assertIsNone(matching_baseline(score(), [score(per=float('nan'))], 'final'))


class PreviousBestReportingTests(unittest.TestCase):
    def test_only_completed_matching_per_results_are_comparable(self):
        current = score(per=.06)
        for changes in ({'status': 'partial'}, {'metric': 'character_error_rate'},
                        {'macro_per': float('nan')}, {'macro_per': -.1}):
            invalid = {**score(), **changes}
            self.assertIsNone(history_key(invalid))
        for other in (score(manifest='full-dev'), score(records=10)):
            self.assertIn('첫 평가', '\n'.join(previous_best_lines(current, other)))

    def test_history_uses_prior_minimum_excludes_current_future_and_other_split(self):
        with tempfile.TemporaryDirectory() as temp:
            run = Path(temp) / 'main'
            evaluations = run / 'evaluations'
            evaluations.mkdir(parents=True)
            history = [score(per=.06), score(per=.07), score(manifest='dev', per=.01),
                       score(per=.065), score(per=.055), score(per=.055)]
            items = []
            for number, evaluation in enumerate(history):
                path = evaluations / f'{number}.json'
                path.write_text(json.dumps(evaluation), encoding='utf-8')
                items.append({'kind': 'evaluation', 'id': str(number),
                              'source': str(path), 'body': 'current result'})
            def read_json(path):
                return json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
            original = SimpleNamespace(discover=lambda *_: [dict(item) for item in items])
            watch = SimpleNamespace(read_json=read_json)
            found = make_discover(original, watch)(run, {'best_monitor_macro': .001})
            self.assertEqual([item['id'] for item in found], [item['id'] for item in items])
            self.assertIn('첫 평가', found[0]['body'])
            self.assertIn('첫 평가', found[2]['body'])
            # The latest prior result was 7%, but the earlier minimum was 6%.
            self.assertIn('이번 평가 제외): 6.00%', found[3]['body'])
            self.assertIn('+0.50%p', found[3]['body'])
            # A new record must compare against the previous 6%, not itself.
            self.assertIn('이번 평가 제외): 6.00%', found[4]['body'])
            self.assertIn('-0.50%p', found[4]['body'])
            self.assertIn('새 최고 기록', found[4]['body'])
            self.assertIn('이번 평가 제외): 5.50%', found[5]['body'])
            self.assertIn('이전 최고 기록과 같습니다', found[5]['body'])


if __name__ == '__main__':
    unittest.main()
