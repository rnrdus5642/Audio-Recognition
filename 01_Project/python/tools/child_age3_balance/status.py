"""Read only aggregate snapshots. The PC keeps its own reporting cursor."""
import json
from pathlib import Path
import sys
from analysis import ARMS, STUDY, control_path, profile, read, verified


def result(arm,split,step,path):
    ref=verified(control_path(split,step),split)
    current=verified(path,split,ref)
    design=read(STUDY/'design.json')
    schedule=read(STUDY/'schedule.json')
    return dict(arm=arm,split=split,step=step,epoch=schedule[step-1][1]/design['train_sample_count'],
                source=str(path.relative_to(STUDY)),identity=current['identity'],score=profile(current),
                control=profile(ref),reference_identity=ref['identity'])


def snapshot(skip,study=STUDY):
    phase=(study/'pipeline.state').read_text().strip().split()
    pid=int((study/'pipeline.pid').read_text())
    live=Path('/proc',str(pid),'cmdline')
    alive=live.exists() and b'tools/run.sh' in live.read_bytes()
    progress={}
    if phase[3] in ARMS:
        folder=study/phase[3]
        if (folder/'progress.json').exists():
            p=read(folder/'progress.json')
            progress={k:p.get(k) for k in ('updated','stage','status','activity','joint_updates',
                        'completed_equivalents','train_hours','wall_seconds_by_stage','spent_audio','cuda_reserved_gib')}
    found={}
    for split in ('monitor','dev','test'):
        for arm in ARMS[1:]:
            ev=study/arm/'evaluations'
            if split=='monitor':
                paths=sorted(f for f in ev.glob('monitor-*.json') if not f.name.endswith('.partial.json'))
            else:
                paths=[ev/('full-dev.json' if split=='dev' else 'final-test.json')]
            for path in paths:
                if not path.is_file():
                    continue
                step=int(path.stem.split('-')[-1]) if split=='monitor' else read(study/'design.json')['steps']
                key=f'{arm}-{split}-{step:06d}'
                if key not in skip:
                    found[key]=result(arm,split,step,path)
    if phase[1]=='complete' and 'comparison' not in skip:
        found['comparison']=read(study/'comparison.json')
    return dict(phase=phase,alive=alive,progress=progress,results=found)


if __name__=='__main__':
    print(json.dumps(snapshot(set(sys.argv[1:])),allow_nan=False,separators=(',',':')))
