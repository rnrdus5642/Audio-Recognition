"""Build coefficients from TRAIN only. The sample order and optimizer clock stay fixed."""
import collections
import hashlib
import json
import math
from pathlib import Path
import sys

STUDY = Path(__file__).resolve().parent.parent
REFERENCE = STUDY.parent / 'huge-jamo-v2-20261224'
sys.path.insert(0, str(STUDY / 'code'))
ARMS = ('natural', 'speaker', 'age', 'both')
TARGET = 0.10
CAP = 4.0
HEAD_SHA = 'ead9100b84147fc5606b4a2e2c5c0f40dcfc5d5936b3cf709011c72dc4bc1b6b'
SELECTION_SHA = '07aa9420017aaa799003b802c352ade36c6ca95ec0c9098dee985c7b20b55c27'
POLICY_SHA = '3f006b677c1635209a73d35d85c2025d1cde8dabbd8dbdd5d2104d6a4f973379'


def coefficients(mass, total, arm):
    """Mass = sum of 1/group_size, before gradient clipping. Preserve its total."""
    assert arm in ARMS and 0 < sum(mass.values()) < total and min(mass.values()) > 0
    original = math.fsum(mass.values())
    target = total * TARGET if arm in ('age', 'both') else original
    factor = {s: 1.0 for s in mass}
    if arm in ('speaker', 'both'):
        # Temper the exposure of frequent speakers. Do not give a single
        # recording the weight of an entire high-volume speaker.
        lo, hi = 0.0, CAP * math.sqrt(max(mass.values()))
        for _ in range(72):
            c = (lo + hi) / 2
            if math.fsum(w * min(CAP, c / math.sqrt(w)) for w in mass.values()) < original:
                lo = c
            else:
                hi = c
        factor = {s: min(CAP, hi / math.sqrt(w)) for s, w in mass.items()}
    weights = {s: v * target / original for s, v in factor.items()}
    other = (total-target)/(total-original)
    weighted = {s: mass[s]*weights[s] for s in mass}
    assert math.isclose(math.fsum(weighted.values()), target, rel_tol=1e-11)
    assert math.isclose(other*(total-original) + sum(weighted.values()), total, rel_tol=1e-11)
    return dict(age3=weights, other=other, share=target/total,
                max_speaker_share=max(weighted.values())/target,
                top4_share=sum(sorted(weighted.values(), reverse=True)[:4])/target,
                effective_speakers=target**2/math.fsum(x*x for x in weighted.values()))


def prepare():
    from common import read, dump, sha, rows, WORK
    from data import Sampler
    assert STUDY == WORK and STUDY.parent.name == 'runs'
    assert not (STUDY/'design.json').exists()
    ref = REFERENCE/'main'
    folder = STUDY/'input'
    previous = read(ref/'contract.json')
    assert read(REFERENCE/'transfer/complete.json')['status']=='complete'
    assert read(REFERENCE/'comparison.json')['status']=='complete'
    for name, digest in previous['manifest_hashes'].items():
        assert sha(folder/'manifests'/name) == digest
    for name, digest in previous['frozen_inputs'].items():
        assert sha(folder/name)==digest
    sel = read(folder/'selection.json')
    assert sha(folder/'selection.json') == SELECTION_SHA
    assert sel['policy_sha256']==POLICY_SHA and sel['exclusions']==20
    assert sel['source_sha256']==read(REFERENCE/'recipe.json')['source_splits_sha256']
    pins = read(ref/'checkpoints/pins.json')
    head = pins['head_adapted']
    assert head['update']==1000 and head['sha256']==HEAD_SHA
    progress = read(ref/'progress.json')
    assert progress['status']=='complete' and progress['joint_updates']==25690
    assert progress['selection']['receipt']['update']==progress['total_updates']
    cfg=previous['configuration']
    assert (cfg['seed'],cfg['batch_budget'],cfg['accumulate'])==(917,320000,16)
    source=rows('train')
    assert all(r['split']=='train' for r in source)
    kids=collections.Counter(r['speaker_key'] for r in source if r['age']==3)
    assert (len(source),len(kids),sum(kids.values()))==(637093,58,16736)
    for split in ('dev','monitor','test'):
        evaluation=rows(split)
        assert not {r['speaker_key'] for r in source}.intersection(r['speaker_key'] for r in evaluation)
        assert not {r['audio_sha256'] for r in source}.intersection(r['audio_sha256'] for r in evaluation)
        del evaluation
    # Verify every logged update and compute training weights across the precise
    # sequence of batches, including the short group at epoch boundaries.
    logged={}
    monitors={}
    for line in (ref/'events.jsonl').read_text().splitlines():
        e=json.loads(line)
        if e['event']=='train_update' and e['stage']=='joint':
            logged[e['joint_updates']]=e
        if e['event']=='evaluation' and e['split']=='monitor':
            monitors[str(max(logged,default=0))]=e['key']
    assert set(map(int,monitors))==set(range(0,25001,1000))|{25690}
    sampler=Sampler(source)
    mass=collections.Counter()
    total=0
    rows_digest=hashlib.sha256()
    schedule=[]
    for step in range(1, progress['joint_updates']+1):
        group=sampler.next_group()
        flat=[i for micro in group for i in micro]
        size=len(flat)
        samples=sum(source[i]['samples'] for i in flat)
        total+=samples
        for i in flat:
            row=source[i]
            if row['age']==3:
                mass[row['speaker_key']]+=1/size
        digest=hashlib.sha256(json.dumps(group,separators=(',',':')).encode()).hexdigest()
        rows_digest.update(bytes.fromhex(digest))
        schedule.append([digest,total])
        if step in logged:
            event=logged[step]
            assert size==event['records'] and samples/16000==event['audio_seconds']
            assert math.isclose(event['equivalents'],total/sel['splits']['train']['samples'],rel_tol=1e-9)
    assert math.isclose(total/16000,progress['joint_audio_seconds'],abs_tol=0.0001)
    weights={k:coefficients(mass,len(schedule),k) for k in ARMS}
    for x,y in [('natural','age'),('speaker','both')]:
        assert math.isclose(weights[x]['top4_share'],weights[y]['top4_share'])
    assert weights['speaker']['top4_share']<weights['natural']['top4_share']
    assert all(math.isclose(w,1.) for w in weights['natural']['age3'].values())
    dump(STUDY/'schedule.json',schedule)
    proof=dict(parent=REFERENCE.name,reference_contract_sha256=sha(ref/'contract.json'),
               head=head,steps=len(schedule),decay_start=progress['decay_start'],
               monitor_baselines=monitors,schedule_sha256=sha(STUDY/'schedule.json'),
               batch_digest=rows_digest.hexdigest(),sampling_seed=917,utterances=len(source),
               train_sample_count=sel['splits']['train']['samples'],weight_cap=CAP,
               target_share=TARGET,weights=weights,age3_records=sum(kids.values()),
               age3_speakers=len(kids),top4_records=sum(n for _,n in kids.most_common(4)),
               speaker_record_counts=kids,training_coefficients=mass)
    dump(STUDY/'design.json',proof)
    for arm,w in weights.items():
        print(arm, {k:round(v,6) for k,v in w.items() if k!='age3'}, 'max', max(w['age3'].values()))
    print('Verified batches',len(schedule),'sha',rows_digest.hexdigest())


if __name__=='__main__':
    prepare()
