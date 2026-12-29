"""Copy aggregate metrics over the established SSH alias and queue this study's results."""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE=Path(__file__).resolve().parent
MAIN=HERE.parent/'main'
REPORTING=MAIN/'reporting'
RESULTS=MAIN/'results'
sys.path.insert(0,str(REPORTING))
import watch

ARM={'natural':'기본','speaker':'3세 내 화자 편중 완화','age':'3세 비중 10%','both':'화자 보정과 3세 비중 확대 동시 적용'}
PHASE={'monitor':'중간 검증','dev':'전체 개발 검증','test':'최종 테스트'}
ROOT='/home/crc_unity/jw_studio/audio_recognition'
EXP='huge-jamo-age3-balance-20261224'
VALID=re.compile(r'(?:(?:speaker|age|both)-(?:monitor|dev|test)-\d{6}|comparison)')


def discover(run,progress):
    found=[]
    best={}
    files=sorted(RESULTS.glob('*.json'),key=lambda p:(p.stat().st_mtime_ns,p.name))
    for path in files:
        d=watch.read_json(path)
        if path.stem=='comparison':
            continue
        score=d['score']
        control=d['control']
        arm=d['arm']
        split=d['split']
        identity=d['identity']
        signature=arm,split,identity['manifest_sha256'],identity['metric'],score['records']
        heading=f"{ARM[arm]} · {PHASE[split]} {score['records']:,}건 · {d['epoch']:.3f}에포크"
        lines=[f"3세 CER {score['age3']:.2%} / 같은 시점 기본 {control['age3']:.2%} / {(score['age3']-control['age3'])*100:+.2f}%p",
               f"3세 화자 {score['age3_count']}명 동일 비중 CER {score['age3_equal']:.2%} / 기본 {control['age3_equal']:.2%}",
               f"연령 동일 비중 CER {score['macro']:.2%} / 기본 {control['macro']:.2%}",
               ' / '.join(f"{age}세 {score['ages'][age]:.2%}" for age in ('4','5','6'))]
        if signature in best:
            prev=best[signature]
            lines.append(f"이 조건의 이전 최저 3세 CER {prev:.2%} / 이번 차이 {(score['age3']-prev)*100:+.2f}%p"
                         +(' (새 최저)' if score['age3']<prev else ''))
        else:
            lines.append('이 조건에서 해당 목록의 첫 평가입니다.')
        best[signature]=min(score['age3'],best.get(signature,1e9))
        lines.append('기본은 직전 v2 학습의 동일 업데이트입니다. CER은 낮을수록 좋습니다.')
        found.append(watch.report('evaluation',path,heading,'\n'.join(lines),[arm,split,d['step'],identity]))
    path=MAIN/'failure.json'
    if path.exists():
        info=watch.read_json(path)
        found.append(watch.report('failure',path,'3세 학습 가중치 실험 상태 확인 필요',info['reason'],info))
    path=RESULTS/'comparison.json'
    if path.exists():
        d=watch.read_json(path)
        lines=[]
        for split,title in [('dev','개발 검증'),('test','최종 테스트')]:
            v=d['splits'][split]
            lines.append(title+' 결과')
            for k,label in ARM.items():
                s=v['scores'][k]
                lines.append(f"{label} · 3세 CER {s['age3']:.2%}, 화자 평균 {s['age3_equal']:.2%}, 연령 평균 {s['macro']:.2%}")
        lines.append('같은 3에포크 저장본과 같은 분할입니다. 3세 테스트 화자는 6명으로 해석에 주의가 필요합니다.')
        found.append(watch.report('complete',path,'3세 학습 가중치 네 조건 비교 완료','\n'.join(lines),d['recipe_sha256']))
    return found


def poll():
    seen=[f.stem for f in RESULTS.glob('*.json')]
    assert all(VALID.fullmatch(k) for k in seen)
    cmd=(f'set -eu; umask 077; cd {ROOT}; test "$(pwd -P)" = {ROOT}; . ./env.sh; '
         f'cd runs/{EXP}; test "$(pwd -P)" = {ROOT}/runs/{EXP}; python -B tools/status.py '+' '.join(seen))
    res=subprocess.check_output(['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
        '-o','ConnectTimeout=15','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=3','crc_unity',cmd],
        timeout=80)
    return json.loads(res)


def main():
    import msvcrt
    assert MAIN.drive.upper()=='C:' and MAIN.parent.name==EXP
    cfg=watch.read_json(REPORTING/'config.json')
    assert Path(cfg['run_dir']).resolve()==MAIN and Path(cfg['codex_exe']).drive.upper()=='C:'
    assert Path(cfg['codex_home']).drive.upper()=='C:'
    RESULTS.mkdir(exist_ok=True)
    watch.discover=discover
    with (REPORTING/'watch.lock').open('a+b') as guard:
        if not guard.tell():
            guard.write(b'0')
            guard.flush()
        guard.seek(0)
        msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        watcher=watch.Watcher(cfg)
        missing=0
        while not (REPORTING/'stop.request').exists():
            try:
                d=poll()
                stamp,state,phase,arm=d['phase']
                for key,item in d['results'].items():
                    assert VALID.fullmatch(key)
                    watch.atomic_json(RESULTS/(key+'.json'),item)
                p=d['progress']
                p.update(server_time=stamp,arm=arm,server_state=state,stage=phase+'-'+arm,
                         status='complete' if state=='complete' else 'running',
                         total_updates=p.get('joint_updates',0))
                missing=missing+1 if state=='running' and not d['alive'] else 0
                if state not in ('running','complete') or missing>=3:
                    p['status']='stopped'
                    message=f"{phase} {arm} 단계에서 서버 상태 {state}. 실행 기록을 확인해야 합니다."
                    if not (MAIN/'failure.json').exists():
                        watch.atomic_json(MAIN/'failure.json',dict(reason=message,detected=watch.now()))
                watch.atomic_json(MAIN/'progress.json',p)
                done=watcher.scan()
                print(watch.now(),phase,arm,p['total_updates'],len(d['results']),state,flush=True)
                if done:
                    break
            except Exception as exc:
                print(watch.now(),'retry',repr(exc),flush=True)
            time.sleep(cfg['poll_seconds'])


if __name__=='__main__':
    main()
