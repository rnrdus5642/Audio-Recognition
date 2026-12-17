"""Use the authorized existing report delivery, with accurate paired-pilot labels."""
import base_watch as watch

NAMES = {'ctc_control': '기존 CTC 추가 학습 대조군', 'distilled': '지식 증류군'}
original_discover = watch.discover


def discover(run, progress):
    found = []
    previous = {}
    for path in sorted((run / 'evaluations').glob('*.json'), key=lambda p: (p.stat().st_mtime_ns, p.name)):
        data = watch.read_json(path)
        if not data or data.get('status') != 'complete' or path.name.endswith('.partial.json'):
            continue
        arm = data['arm']; split = data['split']
        title = f"{NAMES[arm]} · {'중간 검증' if split == 'monitor' else '전체 개발 검증'} 완료"
        body = f"추가 학습: {data['update']}/1000업데이트\n"
        body += watch.evaluation_text(data, previous.get(arm) if split == 'monitor' else None)
        body += '\n최종 테스트가 아닌 개발 검증 결과입니다. 실제 게임 정답률과는 다릅니다.'
        found.append(watch.report('evaluation', path, title, body, data['identity']))
        if split == 'monitor':
            previous[arm] = data
    path = run / 'result.json'
    data = watch.read_json(path)
    if data and data.get('status') == 'complete':
        baseline = data['baseline_full_dev']['macro_cer']
        control = data['arms']['ctc_control']['dev']['macro_cer']
        distilled = data['arms']['distilled']['dev']['macro_cer']
        body = (f'동일 전체 개발 검증 CER: 기존 Base {watch.percent(baseline)}, '
                f'CTC 추가 학습 {watch.percent(control)}, 지식 증류 {watch.percent(distilled)}\n'
                f"증류 - 대조군: {data['distilled_minus_control_pp']:+.2f}%p\n"
                f"증류 - 기존 Base: {data['distilled_minus_initial_pp']:+.2f}%p\n"
                '두 군 각각 최대 1,000업데이트의 사전 비교 실험입니다. 낮을수록 좋습니다.\n'
                '최종 테스트셋과 실제 게임 판정은 평가하지 않았으며 배포 모델은 교체하지 않았습니다.\n'
                '사용자가 요청한 2번(실제 입력 구간에 맞춘 학습)은 이 결과를 보고한 뒤 설명하세요. '
                '2번 구현·학습 변경은 요청받지 않았습니다.')
        found.append(watch.report('complete', path, '지식 증류 사전 비교 실험 완료', body, data['contract_id']))
    # Preserve interruption/failure detection; avoid the old final-test wording.
    for item in original_discover(run, progress):
        if item['kind'] in ('failure', 'diagnosis'):
            found.append(item)
    return found


if __name__ == '__main__':
    watch.discover = discover
    watch.main()
