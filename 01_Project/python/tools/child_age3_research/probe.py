"""Additional dev-only analysis. Models and evaluation snapshots are read-only."""
from collections import defaultdict
import fcntl
import gc
import gzip
import json
from pathlib import Path
import random
import re
from statistics import mean
import sys
import time

from report import ROOT, NEW, OLD, write_json, digest, read
sys.path.insert(0, str(ROOT/'code'))
import torch
from rapidfuzz.distance import Levenshtein
from common import sha, decode, rows
import runtime
import data

OUT = ROOT/'paired'
PARENT = ROOT.parent/'huge-jamo-v2-20261224'/'main'
BAL = ROOT.parent/'huge-jamo-age3-balance-20261224'
JAMO = re.compile('[\u1100-\u11ff\u3130-\u318f]')


def source(arm):
    return (ROOT if arm in NEW else BAL)/arm


def norm(s):
    return s.replace(' ','')


def origin(arm):
    if arm=='natural':
        r = read(PARENT/'result.json')
        identity = r['selection']['receipt']['weights_id']
        score = read(PARENT/'evaluations'/(r['selection']['evaluation_key']+'.json'))
        file, h = PARENT/'selected-model.pt',r['model_sha256']
    else:
        folder = source(arm)
        ep = read(folder/'endpoint.json')
        assert ep['steps']==25690 and ep['arm']==arm
        score = read(folder/'evaluations/full-dev.json')
        ck = ep['checkpoint']
        file, h = folder/'checkpoints'/ck['file'],ck['sha256']
        assert file.resolve().parent==folder/'checkpoints'
        identity = ck['weights_id']
        assert ep['identity']==score['identity']
    assert score['status']=='complete' and score['identity']['weights_id']==identity
    assert score['identity']['manifest_sha256']==read(ROOT/'controls.json')['splits']['dev']['manifest_sha256']
    assert score['identity']['metric']=='NFC_no_space_CER_equal_age_v1'
    if arm in OLD:
        assert identity==read(ROOT/'controls.json')['splits']['dev']['weights'][arm]
    return file,h,score


def load(arm):
    file,h,score = origin(arm)
    assert sha(file)==h
    c = read(PARENT/'contract.json')
    for name,v in c['code'].items():
        assert sha(ROOT/'code'/name)==v
    model,head,opt = runtime.build({**c['configuration'],'cpu_threads':3})
    del opt
    torch.serialization.add_safe_globals([torch.torch_version.TorchVersion])
    payload = torch.load(file,map_location='cpu',weights_only=arm=='natural',mmap=True)
    if arm=='natural':
        assert payload['contract']==c
    else:
        assert payload['state']['weights_id']==score['identity']['weights_id']
        assert payload['contract']==read(source(arm)/'contract.json')
    model.load_state_dict(payload['model'])
    head.load_state_dict(payload['head'])
    return model.eval(),head.eval(),score


@torch.inference_mode()
def infer(arm, dataset, text_set):
    model,head,score = load(arm)
    start = time.monotonic()
    selected = [r for r in dataset if r['age']==3 or (arm=='natural' and norm(r['text']) in text_set)]
    # Try compact batches first, falling back to the original batches if even one
    # speaker's aggregate edit counts differ at FP32 precision.
    for exact in (False, True):
        out = {}
        peers = defaultdict(lambda: defaultdict(list))
        counts = defaultdict(runtime.empty_score)
        ref = selected if not exact else dataset
        for ids in data.plan(ref,320000,32,917,'evaluation'):
            if exact and not any(r['age']==3 or (arm=='natural' and norm(r['text']) in text_set)
                                 for r in (ref[i] for i in ids)):
                continue
            if (OUT/'pause.request').exists():
                raise RuntimeError('Supplement paused')
            batch = data.collate(ref,ids)
            logits,lens = runtime.forward(model,head,batch,grad=False,amp=False)
            for i,token,n in zip(ids,logits.argmax(-1).cpu().tolist(),lens.tolist()):
                r = ref[i]
                txt = norm(r['text'])
                hyp = decode(token[:n])
                errors = Levenshtein.distance(txt,norm(hyp))
                if r['age']==3:
                    key = r['audio_sha256']
                    assert key not in out
                    out[key] = dict(err=errors,h=hyp)
                    runtime.add_score(counts[r['speaker_key']],r['text'],hyp,r['seconds'])
                elif arm=='natural' and txt in text_set:
                    peers[r['age']][txt].append(errors)
            del batch,logits,lens
        expected = {k:v for k,v in score['speakers'].items() if v['age']==3}
        if set(counts)==set(expected) and all(
            all(v[k]==expected[s][k] for k in v if k!='seconds') for s,v in counts.items()):
            break
        if exact:
            raise ValueError('Dev speaker results cannot be reproduced')
    assert len(out)==2878
    if arm=='natural':
        path = ROOT.parent/'huge-jamo-v2-speaker07-audit-20261226/v2-dev.jsonl.gz'
        assert sha(path)==read(path.parent/'reproduction.json')['outputs'][path.name]
        with gzip.open(path,'rb') as stream:
            base = {v['audio_sha256']:v['h'] for v in map(json.loads,stream) if v['age']==3}
        assert {k:v['h'] for k,v in out.items()}==base
        common = sorted(text_set.intersection(*(set(peers[k]) for k in (4,5,6))))
        ages = {k:dict(n=sum(len(peers[k][t]) for t in common),
                       cer=mean(mean(peers[k][t])/len(t) for t in common)) for k in (4,5,6)}
        write_json(OUT/'shared.json',dict(ages=ages, texts=common))
    write_json(OUT/(arm+'.json'),dict(arm=arm,identity=score['identity'],exact_batches=exact,
                                      predictions=out,code=digest(Path(__file__))))
    print(arm,len(out),'verified',round(time.monotonic()-start,1),'seconds',flush=True)


def summarize(dev, train3, trainall):
    shared = read(OUT/'shared.json')
    all_terms = set(shared['texts'])
    groups = defaultdict(list)
    for k,r in dev.items():
        groups[norm(r['text'])].append(k)
    preds = {}
    identities = {}
    for arm in OLD+NEW:
        f = OUT/(arm+'.json')
        if not f.exists():
            continue
        saved = read(f)
        assert saved['identity']==origin(arm)[2]['identity']
        preds[arm] = saved['predictions']
        identities[arm] = saved['identity']['weights_id']
        assert preds[arm].keys()==dev.keys()
    base = preds['natural']
    seed = sorted(k for k in dev if base[k]['err']>0)
    assert len(seed)==1082
    blind = random.Random(20261226).sample(seed,30)
    cohorts = {'age3':[k for k,r in dev.items() if norm(r['text']) in train3],
               'older':[k for k,r in dev.items() if norm(r['text']) in trainall and norm(r['text']) not in train3],
               'novel':[k for k,r in dev.items() if norm(r['text']) not in trainall]}
    metrics = {}
    for arm,p in preds.items():
        delta = [p[k]['err']-base[k]['err'] for k in dev]
        same = mean(mean(p[k]['err'] for k in groups[t])/len(t) for t in all_terms)
        cer = {name:sum(p[k]['err'] for k in keys)/sum(len(norm(dev[k]['text'])) for k in keys)
               for name,keys in cohorts.items()}
        metrics[arm] = dict(better=sum(x<0 for x in delta), worse=sum(x>0 for x in delta),
                            fixed=sum(base[k]['err']>0 and p[k]['err']==0 for k in dev),
                            broken=sum(base[k]['err']==0 and p[k]['err']>0 for k in dev),
                            unchanged=sum(p[k]['err']==base[k]['err'] for k in dev),
                            net=sum(delta), matched=same, by_exposure=cer,
                            incomplete=sum(bool(JAMO.search(p[k]['h'])) for k in dev),
                            audit_fixed=[j for j,k in enumerate(blind,1) if p[k]['err']==0])
    assert len(set(dev))==2878
    assert [len(v) for v in cohorts.values()]==[1967,574,337]
    write_json(ROOT/'paired.json',dict(models=metrics,shared=len(all_terms),ages=shared['ages'],
              counts={n:len(v) for n,v in cohorts.items()},weights=identities,
              shared3=sum(len(groups[t]) for t in all_terms),code=digest(Path(__file__))))
    print('Published',list(metrics),'common labels',len(all_terms),flush=True)


def main():
    OUT.mkdir(exist_ok=True)
    guard = (OUT/'lock').open('a+b')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert __debug__
    torch.cuda.set_per_process_memory_fraction(.15)
    c = read(PARENT/'contract.json')
    for name in ('dev','train'):
        f = name+'.jsonl.gz'
        assert sha(ROOT/'input/manifests'/f)==c['manifest_hashes'][f]
    dataset = rows('dev')
    dev = {r['audio_sha256']:r for r in dataset if r['age']==3}
    assert len(dev)==2878
    texts = {norm(r['text']) for r in dev.values()}
    train3,trainall = set(),set()
    with gzip.open(ROOT/'input/manifests/train.jsonl.gz','rb') as stream:
        for r in map(json.loads,stream):
            t = norm(r['text'])
            if t in texts:
                trainall.add(t)
                if r['age']==3:
                    train3.add(t)
    for arm in OLD+NEW:
        if arm in NEW:
            while not (source(arm)/'endpoint.json').exists():
                if (OUT/'pause.request').exists() or time.time()>int((ROOT/'deadline.txt').read_text())+3600:
                    return
                time.sleep(120)
        if not (OUT/(arm+'.json')).exists():
            while torch.cuda.mem_get_info()[0] < 32*2**30:
                if time.time()>int((ROOT/'deadline.txt').read_text())+3600:
                    return
                time.sleep(120)
            infer(arm,dataset,texts)
            gc.collect()
            torch.cuda.empty_cache()
        summarize(dev,train3,trainall)


if __name__=='__main__':
    main()
