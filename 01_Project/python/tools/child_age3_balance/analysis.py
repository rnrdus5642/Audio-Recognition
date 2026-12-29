"""Compare fixed endpoints and show how the six age-three test speakers affect CER."""
from pathlib import Path
from statistics import mean, median
import math
import time
from design import ARMS, REFERENCE, STUDY
from common import read, dump, sha

METRIC='NFC_no_space_CER_equal_age_v1'
SPLITS=('dev','test')


def control_path(split, step=None):
    ref=REFERENCE/'main'
    if split=='monitor':
        key=read(STUDY/'design.json')['monitor_baselines'][str(step)]
    elif split=='dev':
        key=read(ref/'selection.json')['selected']['evaluation_key']
    else:
        assert split=='test'
        key='final-test'
    return ref/'evaluations'/(key+'.json')


def verified(path, split, control=None):
    result=read(path)
    master=read(REFERENCE/'main/contract.json')
    expected=read(STUDY/'input/selection.json')['splits'][split]
    assert result['status']=='complete'
    assert result['identity']['metric']==METRIC
    assert result['identity']['manifest_sha256']==master['manifest_hashes'][split+'.jsonl.gz']
    assert result['groups']['all']['records']==expected['records']
    assert len(result['speakers'])==expected['speakers']
    def refs(d):
        return {s:(v['age'],v['records'],v['reference'],v['jamo_reference'])
                for s,v in d['speakers'].items()}
    if control is not None:
        assert refs(result)==refs(control)
    for age in range(3,7):
        a=result['groups'][f'age:{age}']
        assert a['records']==expected['ages'][str(age)] and a['reference']>0
        assert math.isclose(a['cer'],a['errors']/a['reference'])
    assert math.isclose(result['macro_cer'],mean(result['groups'][f'age:{i}']['cer'] for i in range(3,7)))
    return result


def age3_table(e):
    return sorted(((k,v) for k,v in e['speakers'].items() if v['age']==3),
                  key=lambda item:(-item[1]['records'],item[0]))


def profile(e):
    data=age3_table(e)
    a=e['groups']['age:3']
    assert all(sum(s[k] for _,s in data)==a[k] for k in ('errors','reference','records'))
    top=data[0][1]
    denom=a['reference']-top['reference']
    assert denom>0
    ages={str(i):e['groups'][f'age:{i}']['cer'] for i in range(3,7)}
    return dict(records=e['groups']['all']['records'],macro=e['macro_cer'],ages=ages,
                age3=a['cer'],age3_equal=mean(s['cer'] for _,s in data),age3_jamo=a['jamo_er'],
                age3_without_largest=(a['errors']-top['errors'])/denom,
                age3_largest=top['cer'],age3_median=median(s['cer'] for _,s in data),
                age3_count=len(data),age3_utterances=a['records'],largest_records=top['records'],
                age3_largest_weight=top['reference']/a['reference'],nonblank=e['nonblank_fraction'],
                older=mean(ages[str(i)] for i in (4,5,6)))


def contrasts(scores):
    n,s,a,b=[scores[k] for k in ARMS]
    return dict(speaker_only=(s-n)*100,age_only=(a-n)*100,both_vs_natural=(b-n)*100,
                speaker_at_high_age=(b-a)*100,age_within_balanced=(b-s)*100,
                speaker_main=((s-n)+(b-a))*50,age_main=((a-n)+(b-s))*50,
                interaction=((b-a)-(s-n))*100)


def summarize(results):
    metrics={k:profile(e) for k,e in results.items()}
    tables={k:age3_table(e) for k,e in results.items()}
    ids=[s for s,v in tables['natural']]
    assert all([s for s,v in rows]==ids for rows in tables.values())
    fields=('age3','age3_equal','age3_without_largest','age3_largest','age3_jamo','older','macro')
    deltas={field:contrasts({arm:d[field] for arm,d in metrics.items()}) for field in fields}
    # Matched speakers, no resampling or filtering of the official evaluation.
    speakers=[]
    for i in range(len(ids)):
        orig=tables['natural'][i][1]
        cer={k:t[i][1]['cer'] for k,t in tables.items()}
        speakers.append(dict(rank=i+1,utterances=orig['records'],characters=orig['reference'],
                             cer=cer,delta_pp=contrasts(cer)))
    influence={}
    for excluded in ids:
        pooled={}
        for k,t in tables.items():
            keep=[v for key,v in t if key!=excluded]
            pooled[k]=sum(v['errors'] for v in keep)/sum(v['reference'] for v in keep)
        for term,x in contrasts(pooled).items():
            influence.setdefault(term,[]).append(x)
    return dict(scores=metrics,effects_pp=deltas,age3_speakers=speakers,
                improved_speakers={arm:sum(s['cer'][arm]<s['cer']['natural'] for s in speakers) for arm in ARMS[1:]},
                leave_one_out_pp={k:[min(a),max(a)] for k,a in influence.items()})


def endpoints(split):
    natural=verified(control_path(split),split)
    assert natural['identity']['weights_id']==read(REFERENCE/'main/selection.json')['selected']['receipt']['weights_id']
    data={'natural':natural}
    for arm in ARMS[1:]:
        folder=STUDY/arm
        proof=read(folder/'endpoint.json')
        assert proof['steps']==read(STUDY/'design.json')['steps']
        assert proof['arm']==arm and read(folder/'contract.json')['study']==read(STUDY/'recipe.json')
        path=folder/'evaluations'/('full-dev.json' if split=='dev' else 'final-test.json')
        score=verified(path,split,natural)
        assert score['identity']['weights_id']==proof['checkpoint']['weights_id']
        if split=='dev':
            assert score['identity']==proof['identity']
        else:
            assert score['identity']==read(folder/'result.json')['test_identity']
        data[arm]=score
    result=summarize(data)
    result.update(manifest_sha256=natural['identity']['manifest_sha256'],
                  weights={k:v['identity']['weights_id'] for k,v in data.items()})
    return result


def main():
    results={k:endpoints(k) for k in SPLITS}
    out=dict(status='complete',created_at=time.time(),metric=METRIC,reference=REFERENCE.name,
             recipe_sha256=sha(STUDY/'recipe.json'),analysis_sha256=sha(Path(__file__)),
             splits=results,units='fractions except for contrasts in percentage points')
    lines=['# Huge 자모 모델 3세 학습 비중 비교','',
           '3에포크 종료 시점을 고정했다. 오류율이 낮을수록 좋다. 화자 평균은 화자마다 동일한 비중을 적용했다.',
           '최다 화자 제외 값은 한 화자에 대한 민감도를 보기 위한 참고값이며 공식 평가에서는 모든 화자를 유지했다.','']
    labels=['기본','화자 보정','3세 비중 확대','동시 적용']
    for split in SPLITS:
        s=results[split]
        lines+=['## '+('개발 검증' if split=='dev' else '테스트'),'',
                '| 조건 | 3세 CER | 3세 화자 평균 | 최다 화자 제외 | 3세 자모 오류율 | 4세 | 5세 | 6세 | 연령 평균 |',
                '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
        for k,title in zip(ARMS,labels):
            row=s['scores'][k]
            vals=[row['age3'],row['age3_equal'],row['age3_without_largest'],row['age3_jamo'],
                  *[row['ages'][age] for age in ('4','5','6')],row['macro']]
            lines+=['| '+title+' | '+' | '.join(f'{x:.3%}' for x in vals)+' |']
        lines+=['','| 3세 지표 | 화자 보정 평균 효과 | 3세 확대 평균 효과 | 상호작용 |',
                '|---|---:|---:|---:|']
        for field,title in [('age3','문자 오류율'),('age3_equal','화자 평균'),('age3_without_largest','최다 화자 제외')]:
            v=s['effects_pp'][field]
            lines+=[f"| {title} | {v['speaker_main']:+.3f}%p | {v['age_main']:+.3f}%p | {v['interaction']:+.3f}%p |"]
        lines+=['','| 3세 화자 순위 | 건수 | 기본 | 화자 보정 | 3세 확대 | 동시 적용 |','|---|---:|---:|---:|---:|---:|']
        for row in s['age3_speakers']:
            lines+=[f"| {row['rank']} | {row['utterances']} | "+' | '.join(f"{row['cer'][a]:.2%}" for a in ARMS)+' |']
        lines+=['']
    lines+=['순위는 각 분할 내 녹음 건수 순이다. 개발 검증의 3세 화자는 7명이고 테스트는 6명이다.',
            '직전 실험과 같은 시드와 이미 확인한 평가 목록을 사용했다. 이 결과는 특정 가중치의 영향에 대한 탐색적 비교다.',
            '새 화자를 추가했을 때의 효과나 실제 게임 정답 판정 성능은 별도 검증이 필요하다.']
    (STUDY/'comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    dump(STUDY/'comparison.json',out)
    print('\n'.join(lines))


if __name__=='__main__':
    main()
