"""Summarize paired accuracy, timing, memory, and original-clock decisions."""
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import soundfile as sf
from common import OUT, PREVIOUS, MODES, RATE, read, write, sha, transform, stats
from evaluate import Inputs, group_summary


LABELS = {'original':'원본', 'mute':'음소거', 'concat':'삭제·연결'}


def percentages(item):
    return ' / '.join(f"{LABELS[m]} {item['variants'][m]['accepted']}/{item['trials']} ({item['variants'][m]['rate']*100:.1f}%)" for m in MODES)


def main():
    plan, summary = read(OUT/'plan.json'), read(OUT/'summary.json')
    asr, decisions = read(OUT/'asr-comparison.json'), read(OUT/'decisions.json')
    benchmarks = {device:{mode:read(OUT/'benchmark'/f'{device}-{mode}.json') for mode in MODES}
                  for device in ('cuda','cpu')}
    previous = {r['id']:r for r in read(PREVIOUS/'decisions.json')}
    checked = 0
    for row in decisions:
        if row['id'] in previous:
            old = previous[row['id']]['base']
            for key in ('accepted','premature','valid_accept','seconds','text'):
                assert row['original'][key] == old[key], (row['id'],key)
            checked += 1
    assert checked == 2446
    local_asr = [r for r in asr if r.get('group') in ('local_child','music')]
    extra = {'baseline_reproduced_trials':checked, 'local_asr':{}, 'internal_gap_retention':{},
             'mute_vs_concat':{}, 'short_words':{}, 'steady_device_telemetry':{}}
    for device in ('cuda','cpu'):
        extra['steady_device_telemetry'][device] = {}
        for mode in MODES:
            samples = [r for r in benchmarks[device][mode]['cadence_device_telemetry']['samples'] if r['seconds'] >= 2.]
            extra['steady_device_telemetry'][device][mode] = {
                key:stats([r[key] for r in samples]) for key in ('gpu_percent','device_vram_mib','power_w')}
    for mode in MODES:
        extra['local_asr'][mode] = {
            'clips':len(local_asr), 'exact':sum(r['variants'][mode]['exact'] for r in local_asr),
            'cer':sum(r['variants'][mode]['errors'] for r in local_asr)/sum(r['variants'][mode]['reference_characters'] for r in local_asr)}
    for group in ('interword/silence','interword/white_noise','interword/clicks'):
        rows = [r for r in asr if r.get('group') == group]
        fractions = []
        for row in rows:
            a,b = round(row['gap_start']*RATE),round(row['gap_end']*RATE)
            keep = sum(max(0,min(b,s['end'])-max(a,s['start'])) for s in row['vad_intervals'])
            fractions.append(keep/(b-a))
        extra['internal_gap_retention'][group] = stats(fractions)
        extra['mute_vs_concat'][group] = {
            'clips':len(rows),
            'concat_more_char_errors':sum(r['variants']['concat']['errors']>r['variants']['mute']['errors'] for r in rows),
            'concat_fewer_char_errors':sum(r['variants']['concat']['errors']<r['variants']['mute']['errors'] for r in rows),
            'equal_char_errors':sum(r['variants']['concat']['errors']==r['variants']['mute']['errors'] for r in rows)}
    for size in (1,2,3):
        rows = [r for r in decisions if r['group'] in ('local_child','music') and min(len(r['targets'][0]),3)==size]
        if rows:
            extra['short_words'][str(size)] = group_summary(rows)
    # Playable inspection samples: deterministic severe regressions, then improvements.
    data = Inputs(plan)
    chosen = sorted([r for r in asr if r.get('group') in ('local_child','music','dev_context')],
                    key=lambda r: (-(r['variants']['concat']['errors']-r['variants']['original']['errors']),r['record_id']))[:5]
    chosen += sorted([r for r in asr if r.get('group','').startswith('interword/')],
                     key=lambda r: (-(r['variants']['concat']['errors']-r['variants']['mute']['errors']),r['record_id']))[:3]
    samples = []
    for index,row in enumerate(chosen,1):
        wave = data[row['input_key']]
        item = {'id':row['record_id'],'reference':row['text'],'predictions':row['variants'],
                'intervals':row['vad_intervals'],'files':{}}
        for mode in MODES:
            output = transform(wave,row['vad_intervals'],mode)
            if output is None:
                output = np.zeros(1600,dtype=np.float32)
            path = OUT/'samples'/f'{index:02d}-{mode}.wav'
            path.parent.mkdir(exist_ok=True)
            sf.write(path,output,RATE,subtype='PCM_16')
            item['files'][mode] = str(path)
        samples.append(item)
    write(OUT/'samples/index.json',samples)
    write(OUT/'analysis.json',extra)
    import torch
    import onnxruntime
    write(OUT/'environment.json', {'python':platform.python_version(), 'platform':platform.platform(),
        'torch':torch.__version__, 'onnxruntime':onnxruntime.__version__, 'numpy':np.__version__,
        'logical_cpus':benchmarks['cpu']['original']['logical_cpus'],
        'gpu':subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],
                                     text=True,creationflags=subprocess.CREATE_NO_WINDOW).strip(),
        'benchmark_runtime':'Python/PyTorch; not a Unity scene or HMD benchmark'})
    lines = ['HuBERT Base: VAD 음소거 / 삭제·연결 비교',
             '작성: '+datetime.now().astimezone().isoformat(), '',
             '1. 비교 조건',
             '- 모델: 기존에 선택된 HuBERT Base 6.23에포크 저장본, 약 9,442만 파라미터. 증류 전 모델.',
             '- Silero VAD 6.3 ONNX CPU 1스레드. STT FP32, 배치 1, PyTorch eager, CPU 추론은 2스레드.',
             '- 동일 VAD 결과 사용: threshold .5, 최소 음성 64ms, 최소 무음 128ms, 음성 앞뒤 여유 128ms.',
             '- 원본: 모든 입력을 그대로 추론. 음소거: 비음성을 0으로 바꾸고 길이 유지.',
             '- 삭제·연결: 같은 음성 구간을 순서대로 연결. 2.5초로 다시 패딩하지 않아 길이가 줄어든다.',
             '- VAD가 음성을 전혀 찾지 못하면 두 처리군 모두 추론을 생략한다.',
             '- VAD는 현재 들어온 구간만 사용한다. 이후 오디오를 미리 보지 않는다.',
             '- 확인 간격 .5초 / 창 2.5초 / 유사도 .85 / 2회 확인은 동일하다.',
             '- 오디오를 줄여도 판정·시간 초과 시계는 원래 녹음 시각을 사용한다.',
             '- 두 VAD군의 후처리 음량 비율은 원래 길이를 기준으로 동일하게 계산한다.', '',
             '2. 자료와 검증',
             f"- 기존 녹음 333개, 추가 합성 {plan['synthetic_records']}개(같은 화자 단어 {plan['synthetic_pairs']}쌍 재사용).",
             f"- {len(plan['streams'])}개 타임라인, {len(plan['trials'])}회 정답 목록별 판정, 고유 입력 {len(plan['inputs'])}개.",
             '- 합성 조건: 두 단어 사이 .25초/.6초 무음, 백색잡음, 충격음. 모든 입력은 정상 PCM 범위.',
             f'- 이전 Base의 정답 판정 {checked}회가 원본 조건에서 모두 재현됨.',
             '- 모델 기준 로그잇 6개 검사 및 기존 원본 20개 출력 재현. 오디오 길이/위치/경계 테스트 4개 통과.', '',
             '3. 정답을 말했을 때 통과율 (높을수록 좋음)',
             '자체 녹음 129개: '+percentages(summary['aggregates']['local_129']),
             '그중 한 글자 단어 22개: '+percentages(extra['short_words']['1']),
             '자연 문장 속 정답: '+percentages(summary['groups']['natural_context_single']),
             '단어 사이 조건 / 뒤 단어 정답: '+percentages(summary['aggregates']['interword_single']),
             '단어 사이 조건 / 두 단어 모두 정답: '+percentages(summary['aggregates']['interword_double'])]
    for group in ('interword_single/silence','interword_single/white_noise','interword_single/clicks',
                  'paired_single/speech_before','paired_single/speech_after','paired_single/noise_before','paired_single/noise_20db'):
        lines.append(group+': '+percentages(summary['groups'][group]))
    lines += ['', '4. 정답이 없을 때 오통과 (낮을수록 좋음)']
    for group in ('unrelated_speech_negative','long_negative/silence_60s','long_negative/white_noise_60s',
                  'long_negative/hum_clicks_60s','long_negative/unrelated_speech_60s'):
        lines.append(group+': '+percentages(summary['groups'][group]))
    lines += ['', '5. 원음 전체를 받아쓴 문자 오류율(CER), 공백 제외 (낮을수록 좋음)',
              '자체 129개: '+' / '.join(f"{LABELS[m]} {extra['local_asr'][m]['cer']*100:.2f}%" for m in MODES)]
    for group in ('dev_context','interword/silence','interword/white_noise','interword/clicks'):
        item = summary['asr_groups'][group]
        lines.append(f"{group} ({item['clips']}개): "+' / '.join(f"{LABELS[m]} {item['variants'][m]['cer']*100:.2f}%" for m in MODES))
    lines += ['', '6. 처리 시간·자원: 동일한 2.5초 입력 96개를 2회, 매 방식 새 프로세스',
              '- VAD 음성 포함 64개 + 미포함 32개로 고정. 전체 무음 비중에 따라 실제 절약량은 달라진다.',
              '- 모든 구간에서 VAD를 다시 계산하는 방식. 입력 스트림에서 한 번씩 계산·캐시하는 최적화는 하지 않았다.',
              '- 평균 처리 시간은 VAD + 변환 + STT + 디코딩. 준비/다운로드, 네트워크, 마이크, 후처리 점수 계산 제외.',
              '- CPU 점유율은 0.5초 간격 20회 실행 중 프로세스 CPU 사용 시간 / 전체 16논리코어 / 경과 시간.',
              '- CPU 점유율용 20회는 같은 고정 순서에서 음성 포함 11개 / 미포함 9개다. 처리 시간 표의 96개 전체와 구성비가 다르다.',
              '- GPU 사용률·전력은 전체 장치 값. 직전 연속 측정 영향을 줄이기 위해 초기 2초를 제외한다.',
              '- VRAM tensor 수치는 이 추론 프로세스의 할당량이며 CUDA 실행 환경과 다른 앱의 메모리는 포함하지 않는다.']
    for device in ('cuda','cpu'):
        lines.append('')
        for mode in MODES:
            b = benchmarks[device][mode]
            t = b['timing']['total_ms']
            gpu = b['gpu_tensor_memory_mib']
            vram = f"최대 tensor {gpu['peak_allocated_mib']:.1f}MiB / allocator예약 {gpu['peak_reserved_mib']:.1f}MiB" if gpu else '모델 GPU 사용 없음'
            lines.append(f"{device} {LABELS[mode]}: 평균 {t['mean']:.2f}ms / p95 {t['p95']:.2f}ms / "
                         f"CPU {b['cadence_2hz']['cpu_percent_all_logical_cores']:.2f}% / "
                         f"RAM {b['process_memory_mib']['final']['rss_mib']:.1f}MiB / {vram}")
            lines.append(f"  음성 포함 평균 {b['active_timing']['total_ms']['mean']:.2f}ms / "
                         f"음성 없음 평균 {b['inactive_timing']['total_ms']['mean']:.2f}ms / "
                         f"VAD 평균 {b['timing']['vad_ms']['mean']:.2f}ms / "
                         f"입력 평균 {b['mean_input_seconds']:.3f}초 / 건너뜀 {b['skipped']}/{b['checks']}")
            telemetry = extra['steady_device_telemetry'][device][mode]
            lines.append(f"  GPU 전체 평균 사용률(2Hz,초기2초제외) {telemetry['gpu_percent'].get('mean',float('nan')):.1f}% / "
                         f"GPU 전체 전력 {telemetry['power_w'].get('mean',float('nan')):.1f}W / "
                         f"GPU 전체 VRAM {telemetry['device_vram_mib'].get('mean',float('nan')):.1f}MiB / "
                         f"정확도 실행과 토큰 일치 {b['agreement']['exact_token_matches']}/{b['agreement']['checks']}")
    lines += ['', '7. 원래 녹음 시간 기준 정답 확정 시점 (세 방식 모두 성공한 같은 사례만)',
              '자체 녹음: '+' / '.join(f"{LABELS[m]} 평균 {summary['aggregates']['local_129']['variants'][m]['common_accepted_seconds']['mean']:.3f}초" for m in MODES),
              '단어 사이 뒤 단어: '+' / '.join(f"{LABELS[m]} 평균 {summary['aggregates']['interword_single']['variants'][m]['common_accepted_seconds']['mean']:.3f}초" for m in MODES),
              '- 실패가 늘어 어려운 사례가 제외되면 성공 사례 평균만 빨라질 수 있어 공통 성공 사례를 비교했다.', '',
              '8. 해석 및 한계',
              '- 이번 고정 설정에서는 VAD 내부 음소거·삭제가 정답 판정 개선으로 이어지지 않았다.',
              '- 삭제·연결은 일부 입력을 개선하고 일부를 악화했다. 무음 간격을 없애면 항상 틀린다고 볼 수는 없다.',
              '- VAD가 분류한 비음성에는 실제 잡음·무음뿐 아니라 놓친 약한 발음이 포함될 수 있다. 잘못 자른 위치는 청취 검수가 필요하다.',
              '- 128ms 여유를 두었으므로 경계 주변 소음도 일부 남는다. 겹친 소음이나 다른 사람 말소리를 분리한 실험이 아니다.',
              '- 모델 가중치 메모리는 처리 방식에 따라 줄어들지 않는다. 삭제는 입력·중간 활성값의 비용만 줄일 수 있다.',
              '- 현재 Base 변환본 입력은 [1,40000] 고정이다. 이 실험의 가변 길이 삭제 속도를 기존 고정 입력 실행기에 그대로 적용할 수 없다.',
              '- 이 컴퓨터의 Python 단독 비교이며 Unity/VR/HMD 프레임을 측정한 결과는 아니다.',
              '- 기존 개발 녹음과 합성 조건을 재사용했다. 독립된 실사용 정답률이나 아동 연령별 확정 성능으로 해석하지 않는다.',
              '- 원본 녹음, 배포 모델, 웹사이트 및 Unity 프로젝트는 변경하지 않았다.', '',
              '검토용 오디오: samples/index.json (원본/음소거/삭제·연결 각 8개)',
              '원자료: plan.json, vad-provenance.json, predictions.jsonl, trials.jsonl, asr-comparison.json, benchmark/*.json']
    (OUT/'REPORT.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    write(OUT/'complete.json', {'completed_at':datetime.now().astimezone().isoformat(),
          'report_sha256':sha(OUT/'REPORT.txt'),'accuracy_trials':len(decisions),'original_baseline_reproduced':checked,
          'benchmark_jobs':6,'production_changed':False,'models_retrained':False})
    print('\n'.join(lines[:48]),flush=True)


if __name__ == '__main__':
    main()
