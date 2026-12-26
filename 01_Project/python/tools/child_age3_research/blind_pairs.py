"""Dev-only comparison using the two locked sets of 24 recordings."""
from collections import Counter
from html import escape
import json
from pathlib import Path
import random
from urllib.parse import quote

from audit import OUT, CASE, ROOT, local, read, records, norm, ref, sha, distance
from report import write_json


def choose():
    policy_check = read(OUT/'policy-check.json')
    sel = read(ROOT/'02_Datasets/학습준비/current-selection.json')
    policy = local(sel['selection_policy'])
    assert sha(policy)==policy_check['policy']
    banned = {s['speaker_key'] for s in read(policy)['excluded_speakers']}
    assert len(banned)==20
    path = local(sel['manifests']['dev'])
    assert sha(path)==policy_check['splits']['dev']['sha256']
    prior = {norm(row['label']) for row in read(OUT/'review.json')}
    d = {}
    for r in records(path):
        if r['age'] not in (3,4):
            continue
        assert r['speaker_key'] not in banned
        text = ref(r)
        if text in prior or not (2<=len(text)<=16) or not 16000<=r['samples']<=96000:
            continue
        d.setdefault(text,{}).setdefault(r['age'],[]).append(r)
    keys = sorted(k for k in d if set(d[k])=={3,4})
    rand = random.Random(12262026)
    prompts = rand.sample(keys,24)
    order = [3]*12+[4]*12
    rand.shuffle(order)
    first,second = [],[]
    for txt,a in zip(prompts,order):
        for group,age in [(first,a),(second,7-a)]:
            group.append(rand.choice(sorted(d[txt][age],key=lambda x:x['audio_sha256'])))
    rand.shuffle(first)
    rand.shuffle(second)
    return len(keys),first+second


def main():
    pool,selected = choose()
    locked = read(OUT/'paired-blind-key.json')
    assert pool==locked['pool']==950
    ids = [r['audio_sha256'] for r in selected]
    assert ids==[r['audio_sha256'] for r in locked['ids']]==read(OUT/'paired-request.json')
    first = OUT/'paired-blind-first.json'
    responses = read(first)['responses']
    model = read(OUT/'sample-model.json')
    controls = read(OUT/'controls.json')['splits']['dev']
    assert model['identity']['weights_id']==controls['weights']['natural']
    assert model['identity']['manifest_sha256']==controls['manifest_sha256']
    assert len(set(ids))==len(responses)==len(model['outputs'])==48
    base = {r['audio_sha256']:r['h'] for r in records(CASE/'v2-dev.jsonl.gz') if r['age']==3}
    block = []
    pairs = {}
    for i,(r,(guess,confidence)) in enumerate(zip(selected,responses),1):
        pred = model['outputs'][r['audio_sha256']]
        if r['age']==3:
            assert pred==base[r['audio_sha256']]
        audio = local(r['audio_path'])
        assert sha(audio)==r['audio_sha256']
        path = '../../'+quote(audio.relative_to(ROOT).as_posix())
        row = dict(heard=int(norm(guess)==ref(r)),model=int(norm(pred)==ref(r)),
                   both_differ=int(norm(guess)==norm(pred)!=ref(r)),
                   errors=distance(norm(pred),ref(r)),chars=len(ref(r)),age=r['age'],
                   speaker=r['speaker_key'],position=i)
        block.append(row)
        pairs.setdefault(ref(r),[]).append(
            f'<div><p>녹음 {i:02d} · {"첫" if i<=24 else "두 번째"} 묶음</p>'
            f'<audio controls preload="none" src="{path}"></audio>'
            f'<details><summary>나이와 표기 보기</summary><p>{r["age"]}세<br>첫 청취　{escape(guess)}'
            f'　<small>확신 {"높음" if confidence else "낮음"}</small><br>기본 모델　{escape(pred)}'
            f'<br>라벨　{escape(r["text"])}</p></details></div>')
    def summary(s):
        return dict(n=len(s),speakers=len({v['speaker'] for v in s}),top=Counter(v['speaker'] for v in s).most_common(1)[0][1],
                    **{k:sum(v[k] for v in s) for k in ['heard','model','both_differ','errors','chars']})
    results = {}
    for age in (3,4):
        rows = [r for r in block if r['age']==age]
        results[str(age)] = dict(all=summary(rows),first=summary(rows[:12]),second=summary(rows[12:]))
        assert rows[11]['position']<=24<rows[12]['position']
    assert len(pairs)==24 and all(len(r)==2 for r in pairs.values())
    result = dict(ages=results,pool=pool,method_sha256=sha(Path(__file__)),
                  model_source=model['source'],weights=model['identity']['weights_id'],
                  transcript_sha256=sha(first),selection_sha256=sha(OUT/'paired-blind-key.json'))
    write_json(OUT/'blind-summary.json', result)
    header = '''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>3세와 4세의 같은 문장 듣기</title><style>
body{background:#f3f5f4;color:#183441;font:16px/1.7 "Malgun Gothic",sans-serif;max-width:960px;margin:30px auto;padding:0 16px}
article{background:#fff;border-radius:8px;border:1px solid #dbdfde;margin:12px 0;padding:18px}section{display:grid;grid-template-columns:1fr 1fr;gap:18px}
summary,a{cursor:pointer;color:#05605a;font-weight:bold}h2{font-size:18px;margin:0}h1{line-height:1.4}
audio{width:100%}small{color:#476771}@media(max-width:700px){section{grid-template-columns:1fr}}
</style><a href="research.html">연구 보고서로</a><h1>같은 문장을 말한 두 아동 비교</h1>
<p>같은 라벨의 검증 녹음 24쌍이다. 두 녹음을 모두 들은 다음 나이와 표기를 확인할 수 있다.
첫 청취는 AI가 나이, 라벨, 모델 출력을 보지 않고 문맥을 고려해 적은 추정이다. 문장별 정답을 확정한 기록은 아니다.</p>'''
    content = ''.join(f'<article><h2>문장 {i:02d}</h2><section>{"".join(v)}</section></article>'
                      for i,v in enumerate(pairs.values(),1))
    (OUT/'pairs.html').write_text(header+content+'''
<script>document.addEventListener("play",e=>document.querySelectorAll("audio").forEach(a=>{if(a!==e.target)a.pause()}),true)</script></html>''',encoding='utf8')
    print(json.dumps(results,ensure_ascii=False))


if __name__ == '__main__':
    main()
