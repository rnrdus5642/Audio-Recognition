"""Server-side publication and a local read-only mirror for the established training PC."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

from report import ROOT, KST, NAMES, NEW, build, write_json, digest, read, validate

REMOTE = '/home/crc_unity/jw_studio/audio_recognition'
PUBLIC = ROOT/'published.json'
STEPS = 25690
VALID = re.compile(r'(speed|speed10|zero3)-(monitor|dev|test)-(\d{6})')


def now():
    return datetime.now(KST).isoformat(timespec='seconds')


def server_data():
    sys.path.insert(0, str(ROOT/'engine'))
    from status import snapshot
    folder = ROOT/'aggregate'
    folder.mkdir(exist_ok=True)
    old = {p.stem for p in folder.glob('*.json') if VALID.fullmatch(p.stem)}
    snap = snapshot(old)
    for key, value in snap['results'].items():
        if key == 'comparison':
            continue
        assert VALID.fullmatch(key)
        write_json(folder/(key+'.json'),value)
    latest = {}
    for file in sorted(folder.glob('*.json')):
        m = VALID.fullmatch(file.stem)
        if m:
            latest[m[1]+'-'+m[2]] = read(file)
    phase = snap['phase']
    p = snap['progress']
    state, stage, arm = phase[1:]
    if state=='complete':
        status = '최종 비교 완료'
    elif state=='running' and snap['alive']:
        prefix = {'train':'학습', 'test':'테스트', 'compare':'최종 집계'}.get(stage,stage)
        description = {'dev':'개발 검증','trained':'학습 완료'}.get(p.get('stage'),prefix)
        status = NAMES.get(arm,'전체')+' · '+description
        if stage=='train':
            status += f" · 공동 학습 {p.get('joint_updates',0):,} / {STEPS:,}회"
    else:
        status = '실행 상태 확인 필요 · '+state+' · '+stage
    paired = read(ROOT/'paired.json') if (ROOT/'paired.json').exists() else {}
    return dict(experiment=ROOT.name, recipe_sha256=digest(ROOT/'recipe.json'), paired=paired,
                at=now(), phase=phase, progress=p, description=status, alive=snap['alive'],
                latest=latest, completed=state=='complete',count=len(list(folder.glob('*.json'))),
                comparison=read(ROOT/'comparison.json') if state=='complete' else None)


def fetch():
    assert re.fullmatch('[a-z0-9-]+', ROOT.name)
    folder = REMOTE+'/runs/'+ROOT.name
    cmd = ('set -eu; cd '+folder+'; test "$(pwd -P)" = '+folder+'; cat published.json')
    raw = subprocess.check_output(['ssh','-T','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes',
           '-o','ConnectTimeout=12','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=2',
           'crc_unity',cmd],timeout=60,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    data = json.loads(raw)
    if not data['completed'] and time.time()-datetime.fromisoformat(data['at']).timestamp()>900:
        raise RuntimeError('Server publication is stale')
    return data


def accept(data, server):
    assert data['experiment']==ROOT.name and data['recipe_sha256']==digest(ROOT/'recipe.json')
    controls = read(ROOT/'controls.json')
    assert data['completed']==(data['comparison'] is not None)
    for item in data['latest'].values():
        arm, key, step = item['arm'], item['split'], item['step']
        assert key in ('monitor','dev','test') and arm in NEW
        assert item['identity']['metric']==item['reference_identity']['metric']==controls['metric']
        assert item['identity']['manifest_sha256']==item['reference_identity']['manifest_sha256']
        assert item['score']['records']==item['control']['records']
        assert item['score']['age3_utterances']==item['control']['age3_utterances']
        if key in ('dev','test'):
            assert step==STEPS and item['identity']['manifest_sha256']==controls['splits'][key]['manifest_sha256']
        else:
            assert item['score']['records']==1792 and item['score']['age3_utterances']==533
    if data['completed']:
        validate(data['comparison'],controls)
        if not server:
            write_json(ROOT/'comparison.json',data['comparison'])
    state = {k:v for k,v in data.items() if k!='comparison'}
    if not server and data.get('paired'):
        write_json(ROOT/'paired.json',data['paired'])
    write_json(ROOT/'status.json',state)
    if not (ROOT/'comparison.json').exists() or data['completed']:
        build(ROOT,state)
    if server:
        write_json(PUBLIC,data)
    print(now(),data['description'],data['count'],flush=True)


def notice(key):
    """Notify only the original thread at completion or when the run needs attention."""
    marker = ROOT/('notice-'+key+'.json')
    if marker.exists():
        return
    cfg = read(ROOT/'mirror-config.json')
    exe = Path(cfg['codex_exe'])
    assert exe.drive.upper()=='C:' and exe.name=='codex.exe'
    assert re.fullmatch(r'[0-9a-f-]{36}',cfg['thread_id'])
    body = {'complete':'새 세 조건의 최종 평가와 연구 보고서 생성 완료',
            'attention':'실험 또는 결과 수집 상태 확인 필요'}[key]
    message = ('[3세 음성 인식 연구 자동 상태 알림] '+body+
               '\n실험 폴더 '+str(ROOT)+
               '\n현재 대화에서 요청했던 연구의 REPORT.md, status.json 및 관련 집계 파일을 확인해 사용자에게 한국어로 간단히 보고하세요. '
               '이 알림 자체는 새 학습이나 배포 요청이 아닙니다.')
    env = os.environ.copy()
    env['CODEX_HOME']=cfg['codex_home']
    rc = subprocess.run([str(exe),'queue','--thread',cfg['thread_id'],'--message',message,'--resume'],
                        env=env,cwd=ROOT.parents[1],timeout=50,check=True,capture_output=True,
                        creationflags=subprocess.CREATE_NO_WINDOW)
    write_json(marker,{'time':now(),'status':'queued','stderr':rc.stderr.decode('utf8','replace')[:400]})


def loop(server, once, notify):
    start_bad = None
    since_success = time.monotonic()
    while not (ROOT/('stop-server.request' if server else 'stop-client.request')).exists():
        try:
            data = server_data() if server else fetch()
            accept(data,server)
            since_success = time.monotonic()
            if data['completed']:
                if notify:
                    notice('complete')
                return
            if data['phase'][1]!='running' or not data['alive']:
                if start_bad is None:
                    start_bad = time.monotonic()
                if notify and time.monotonic()-start_bad>240:
                    notice('attention')
            else:
                start_bad = None
            if time.time()>int((ROOT/'deadline.txt').read_text())+7200:
                if notify:
                    notice('attention')
                return
        except Exception as exc:
            traceback.print_exc()
            write_json(ROOT/'last-sync-error.json',dict(at=now(),error=repr(exc)[:500]))
            if once:
                raise
            if notify and time.monotonic()-since_success>1200:
                try:
                    notice('attention')
                except Exception:
                    traceback.print_exc()
            if time.time()>int((ROOT/'deadline.txt').read_text())+86400:
                return
        if once:
            return
        time.sleep(90 if server else 150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--server',action='store_true')
    parser.add_argument('--once',action='store_true')
    parser.add_argument('--notify',action='store_true')
    args = parser.parse_args()
    assert __debug__ and not (args.server and args.notify)
    if args.server:
        assert str(ROOT.parent)==REMOTE+'/runs'
    else:
        assert ROOT.drive.upper()=='C:'
    if args.once:
        loop(args.server,True,False)
        return
    with (ROOT/'mirror.lock').open('a+b') as guard:
        if args.server:
            import fcntl
            fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        else:
            import msvcrt
            if not guard.tell():
                guard.write(b'0')
                guard.flush()
            guard.seek(0)
            msvcrt.locking(guard.fileno(),msvcrt.LK_NBLCK,1)
        write_json(ROOT/'mirror-owner.json',dict(pid=os.getpid(),started=now()))
        loop(args.server,False,args.notify)


if __name__ == '__main__':
    main()
