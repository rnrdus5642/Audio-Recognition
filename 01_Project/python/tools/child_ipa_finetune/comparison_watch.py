"""Attach prior best PER and final-Huge baselines without editing frozen run code."""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import sys


def matching_baseline(evaluation, candidates, expected_weights):
    manifest = evaluation.get('identity', {}).get('manifest_sha256')
    if evaluation.get('metric') != 'atomic_IPA_phone_error_rate' or not manifest:
        return None
    for candidate in candidates:
        identity = (candidate or {}).get('identity', {})
        if (candidate and candidate.get('status') == 'complete'
                and candidate.get('metric') == 'atomic_IPA_phone_error_rate'
                and identity.get('manifest_sha256') == manifest
                and identity.get('weights_sha256') == expected_weights
                and candidate.get('groups', {}).get('all', {}).get('records')
                    == evaluation.get('groups', {}).get('all', {}).get('records')
                and isinstance(candidate.get('macro_per'), (int, float))
                and math.isfinite(candidate['macro_per'])):
            return candidate
    return None


def comparison_lines(evaluation, baseline):
    if baseline is None:
        return ['기존 최종 Huge 자모→IPA: 동일 검증셋 기준값 계산 대기 중']
    groups = baseline['groups']
    lines = [f"기존 최종 Huge 자모→IPA PER: {100*baseline['macro_per']:.2f}%"]
    lines.append('기존 모델 연령별 PER: ' + ' / '.join(
        f"{age}세 {100*groups[f'age:{age}']['per']:.2f}%" for age in range(3, 7)))
    lines.append(f"현재 직접 IPA - 기존 최종 Huge: {100*(evaluation['macro_per']-baseline['macro_per']):+.2f}%p (음수면 현재 모델이 낮음)")
    lines.append('동일 검증 음성·IPA 변환 규칙·연령 동일 비중 기준입니다.')
    if baseline.get('identity', {}).get('device') == 'cpu':
        lines.append('기존 모델 기준값은 CPU FP32로 1회 계산해 재사용합니다.')
    return lines


def history_key(evaluation):
    manifest = evaluation.get('identity', {}).get('manifest_sha256')
    records = evaluation.get('groups', {}).get('all', {}).get('records')
    per = evaluation.get('macro_per')
    if (evaluation.get('status') != 'complete'
            or evaluation.get('metric') != 'atomic_IPA_phone_error_rate'
            or not manifest or not isinstance(records, int) or records <= 0
            or not isinstance(per, (int, float)) or not math.isfinite(per) or per < 0):
        return None
    return evaluation['metric'], manifest, records


def previous_best_lines(evaluation, previous):
    key = history_key(evaluation)
    if key is None:
        return []
    if previous is None or history_key(previous) != key:
        return ['이전 최고 PER: 없음 (동일 검증셋의 첫 평가)']
    delta = evaluation['macro_per'] - previous['macro_per']
    lines = [f"이전 최고 PER(이번 평가 제외): {100*previous['macro_per']:.2f}%",
             f"이전 최고 대비 PER 변화: {100*delta:+.2f}%p (음수면 개선)"]
    if delta < 0:
        lines.append('이번 평가에서 새 최고 기록을 갱신했습니다.')
    elif delta == 0:
        lines.append('이번 평가 결과는 이전 최고 기록과 같습니다.')
    return lines


def make_discover(original, watch):
    def discover(run, progress):
        recipe = watch.read_json(run.parent / 'recipe.json') or {}
        expected = recipe.get('baseline', {}).get('sha256')
        monitor_path = run / 'reporting/baselines/monitor.json'
        baseline_paths = [monitor_path, run / 'baseline/evaluations/dev.json',
                          run / 'baseline/evaluations/test.json']
        baselines = [watch.read_json(path) for path in baseline_paths]
        found = original.discover(run, progress)
        # The frozen discoverer returns evaluations in completion order. Keep a
        # separate minimum per split, adding the current result only afterwards.
        # Do not use progress.best_monitor_macro: it can already include this
        # result or a later one when old reports are discovered again.
        best_by_set = {}
        for item in found:
            if item['kind'] == 'evaluation':
                evaluation = watch.read_json(Path(item['source'])) or {}
                key = history_key(evaluation)
                previous = best_by_set.get(key)
                history = previous_best_lines(evaluation, previous)
                baseline = matching_baseline(evaluation, baselines, expected)
                item['body'] += '\n' + '\n'.join(history + comparison_lines(evaluation, baseline))
                if key is not None and (previous is None
                                        or evaluation['macro_per'] < previous['macro_per']):
                    best_by_set[key] = evaluation
            elif item['kind'] == 'selection':
                selection = watch.read_json(Path(item['source'])) or {}
                key = selection.get('selected', {}).get('evaluation_key')
                if key:
                    evaluation = watch.read_json(run / 'evaluations' / f'{key}.json') or {}
                    baseline = matching_baseline(evaluation, baselines, expected)
                    item['body'] += '\n' + '\n'.join(comparison_lines(evaluation, baseline))
        monitor = baselines[0]
        if (monitor and matching_baseline(monitor, [monitor], expected)
                and monitor.get('scope') == 'same fixed development monitor; not full dev or test'):
            body = f"기존 최종 Huge 자모→IPA PER: {100*monitor['macro_per']:.2f}%\n"
            body += ' / '.join(f"{age}세 {100*monitor['groups'][f'age:{age}']['per']:.2f}%" for age in range(3, 7))
            body += '\n현재 IPA 실험과 동일한 중간 검증셋의 기준값입니다. CPU FP32로 계산했으며 학습 설정과 배포 모델은 변경하지 않았습니다.'
            found.append(watch.report('baseline_evaluation', monitor_path,
                '기존 최종 Huge 모델 · 동일 검증셋 IPA 기준값 계산 완료', body, monitor['identity']))
        return found
    return discover


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--config', type=Path, required=True)
    args, _ = parser.parse_known_args()
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    run = Path(config['run_dir']).resolve()
    root = Path(config['project_root']).resolve()
    if root.drive.upper() != 'C:' or not run.is_relative_to(root):
        raise ValueError('Expected a C-drive project and run directory')
    frozen = run.parent / 'code'
    sys.path.insert(0, str(frozen))
    # Import the existing reporter under a separate name, preserving its stable report IDs.
    spec = importlib.util.spec_from_file_location('frozen_ipa_watch', frozen / 'ipa_watch.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    watch = original.watch
    watch.discover = make_discover(original, watch)
    watch.main()


if __name__ == '__main__':
    main()
