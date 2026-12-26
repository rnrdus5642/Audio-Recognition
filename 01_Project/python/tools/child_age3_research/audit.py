"""Analyze the existing v2 predictions locally. Never modifies the references."""
import collections
import gzip
import hashlib
from html import escape
from itertools import combinations
import json
from pathlib import Path
import random
import re
from urllib.parse import quote

OUT = Path(__file__).resolve().parent.parent
ROOT = OUT.parents[1]
CASE = OUT.parent/'huge-jamo-v2-speaker07-audit-20261226'
JAMO = re.compile('[\u1100-\u11ff\u3130-\u318f]')


def read(f):
    return json.loads(f.read_text(encoding='utf-8-sig'))


def sha(f):
    h = hashlib.sha256()
    with f.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            h.update(block)
    return h.hexdigest()


def local(rel):
    rel = Path(rel)
    assert not rel.drive and '..' not in rel.parts and rel.parts[0] == '02_Datasets'
    f = (ROOT/rel).resolve()
    assert f.is_relative_to(ROOT/'02_Datasets') and f.drive.upper() == 'C:'
    return f


def records(f):
    with gzip.open(f, 'rb') as stream:
        for line in stream:
            yield json.loads(line)


def distance(a, b):
    prev = list(range(len(b)+1))
    for i, char in enumerate(a, 1):
        nxt = [i]
        for j, other in enumerate(b, 1):
            nxt.append(min(prev[j]+1, nxt[j-1]+1, prev[j-1]+(char != other)))
        prev = nxt
    return prev[-1]


def norm(text):
    return text.replace(' ', '')


def ref(row):
    return norm(row['text'])


def stats(rows):
    chars = sum(r['chars'] for r in rows)
    errors = sum(r['err'] for r in rows)
    return dict(n=len(rows), speakers=len({r['speaker_key'] for r in rows}), chars=chars,
                errors=errors, cer=errors/chars if chars else None, mismatches=sum(r['err']>0 for r in rows))


def paired(dev):
    by_sp = collections.defaultdict(lambda: collections.defaultdict(list))
    for row in dev:
        by_sp[row['speaker_key']][ref(row)].append(row)
    speakers = sorted(by_sp, key=lambda s: (-sum(map(len, by_sp[s].values())),s))
    results = []
    for i,j in combinations(range(len(speakers)), 2):
        a,b = by_sp[speakers[i]],by_sp[speakers[j]]
        keys = sorted(k for k in a.keys() & b.keys() if len(a[k])==len(b[k])==1)
        if not keys:
            continue
        first, second = [stats([d[k][0] for k in keys]) for d in (a,b)]
        assert first['chars'] == second['chars']
        results.append(dict(ranks=[i+1,j+1], first=first, second=second,
                            first_better=sum(a[k][0]['err']<b[k][0]['err'] for k in keys),
                            second_better=sum(a[k][0]['err']>b[k][0]['err'] for k in keys)))
    return sorted(results, key=lambda r: -r['first']['n'])


def listening(sample, lookup, blind, notes):
    assert len(blind) == len(sample) == len(notes) == 30
    lines = ['''<!doctype html><html lang="ko"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>3세 검증 음성 30건 대조</title><style>
body{max-width:860px;margin:auto;background:#f5f5ef;color:#142f39;font:16px/1.65 "Malgun Gothic",sans-serif;padding:22px}
article{background:white;padding:20px 24px;border-radius:12px;margin-top:16px;border:1px solid #d8e2dc}
h1{line-height:1.3}h2{font-size:20px;margin:0 0 8px}audio{width:min(100%,420px)}summary{cursor:pointer;color:#006f63;font-weight:bold}
strong{color:#096253}small{color:#47676b}p{margin:8px 0}nav{position:sticky;top:0;background:#f5f5ef;padding:12px 0}
button{font:inherit;background:#0a5c56;color:#fff;border:0;border-radius:6px;padding:6px 14px;cursor:pointer}
</style><h1>3세 검증 음성 30건 대조</h1>
<p>기본 모델과 정답이 다른 1,082건에서 무작위로 뽑았다. 먼저 들리는 대로 적은 뒤 아래에서 표기를 비교할 수 있다.
AI의 1차 청취는 재검토할 구절을 고르는 용도다. 원본 녹음은 이 PC의 데이터셋에서만 불러온다.</p>
<nav><button id="hide">모두 가리기</button> <button id="show">모두 펼치기</button></nav>''']
    rows = []
    for i,(r,entry,note) in enumerate(zip(sample,blind,notes),1):
        assert i == entry[0]
        key = r['audio_sha256']
        s = lookup[key]
        p = local(s['audio_path'])
        assert sha(p) == key and s['text']==r['text'] and s['age']==3
        url = '../../'+quote(p.relative_to(ROOT).as_posix())
        status, why = note
        report = dict(index=i, audio_sha256=key, heard=entry[1], guess=entry[2], note=entry[3],
                      label=s['text'], hypothesis=r['h'], focus=status, rationale=why, err=r['err'])
        rows.append(report)
        lines.append(f'''<article><h2>녹음 {i:02d} <small> · {s["samples"]/16000:.1f}초</small></h2>
<audio controls preload="none" src="{url}"></audio><details><summary>라벨과 전사 비교</summary>
<p>먼저 들린 소리　{escape(entry[1])}<br>문맥으로 추정한 말　{escape(entry[2])}<br>메모　{escape(entry[3])}</p>
<p>정답 라벨　{escape(s["text"])}<br>모델 출력　{escape(r["h"])}</p>
<p><strong>{escape(status)}</strong>　{escape(why)}</p></details></article>''')
    lines.append('''<script>
for (let id of ["show","hide"]) document.getElementById(id).onclick=()=>document.querySelectorAll("details").forEach(d=>d.open=id==="show")
document.addEventListener("play",e=>document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()}),true)
</script></html>''')
    (OUT/'listen.html').write_text('\n'.join(lines),encoding='utf8')
    (OUT/'review.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
    return dict(counts=collections.Counter(r['focus'] for r in rows),
                full_guess_matches=sum(norm(r['guess'])==norm(r['label']) for r in rows),
                n_speakers=len({r['speaker_key'] for r in sample}),
                residual=sum(bool(JAMO.search(r['hypothesis'])) for r in rows))


def main():
    assert __debug__ and ROOT.drive.upper()=='C:'
    sel = read(ROOT/'02_Datasets/학습준비/current-selection.json')
    policy = local(sel['selection_policy'])
    proof = read(OUT/'policy-check.json')
    assert proof['status']=='verified' and proof['policy']==sha(policy)
    ban = {r['speaker_key'] for r in read(policy)['excluded_speakers']}
    assert len(ban)==20
    def selected(split):
        f = local(sel['manifests'][split])
        assert sha(f)==proof['splits'][split]['sha256']
        for row in records(f):
            assert row['speaker_key'] not in ban
            yield row
    orig = read(CASE/'reproduction.json')
    check = read(OUT/'controls.json')
    ds = {}
    result = dict(source_sha256=orig['outputs'], splits={})
    for split in ('dev','test'):
        f = CASE/('v2-'+split+'.jsonl.gz')
        assert sha(f)==orig['outputs'][f.name]
        rows = [r for r in records(f) if r['age']==3]
        for r in rows:
            assert r['split']==split and len(ref(r))==r['chars']
            assert distance(ref(r), norm(r['h']))==r['err']
        ds[split] = rows
        group = stats(rows)
        assert check['splits'][split]['scores']['natural']['age3']==group['cer']
        residual = [r for r in rows if JAMO.search(r['h'])]
        filtered = sum(distance(ref(r), JAMO.sub('',norm(r['h']))) for r in rows)
        result['splits'][split] = dict(overall=group,residual=stats(residual),
                  strip_errors=filtered,strip_cer=filtered/group['chars'],
                  strip_matches=sum(ref(r)==JAMO.sub('',norm(r['h'])) for r in residual))
    dev = ds['dev']
    result['dev_pairs'] = paired(dev)
    need = {ref(r) for r in dev}
    exposure = collections.defaultdict(set)
    older = set()
    for r in selected('train'):
        k = ref(r)
        if k in need:
            if r['age']==3:
                exposure[k].add(r['speaker_key'])
            else:
                older.add(k)
    def exposure_groups(group):
        return {key:stats([r for r in group if pred(ref(r))]) for key,pred in (
            ('age3',lambda k:bool(exposure[k])),('older_only',lambda k:not exposure[k] and k in older),
            ('none',lambda k:not exposure[k] and k not in older))}
    result['exposure'] = exposure_groups(dev)
    counts = collections.Counter(r['speaker_key'] for r in dev)
    result['within'] = [exposure_groups([r for r in dev if r['speaker_key']==s])
                        for s,_ in counts.most_common()]
    mismatches = sorted([r for r in dev if r['err']>0], key=lambda r:r['audio_sha256'])
    assert len(mismatches)==1082
    sample = random.Random(20261226).sample(mismatches,30)
    notes = read(OUT/'review-notes.json')
    assert notes['first_sha256']==sha(OUT/'blind-first.json')
    lookup = {r['audio_sha256']:r for r in selected('dev') if r['age']==3}
    result['review'] = listening(sample,lookup,read(OUT/'blind-first.json')['list'],notes['notes'])
    (OUT/'observations.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(result['review'],ensure_ascii=False),result['exposure'],result['dev_pairs'][0])


if __name__ == '__main__':
    main()
