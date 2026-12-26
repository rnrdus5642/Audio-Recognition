"""Build a private Korean decision report from validated aggregate metrics (stdlib only)."""
from collections import Counter
from datetime import datetime, timezone, timedelta
from functools import lru_cache
from html import escape
from itertools import combinations_with_replacement
from math import factorial, isclose, prod
from pathlib import Path
from statistics import mean
import hashlib
import json
import os
import re

ROOT = Path(__file__).resolve().parent.parent
KST = timezone(timedelta(hours=9))
NAMES = {'natural':'기본', 'speaker':'화자 가중치 보정', 'age':'3세 가중치 10%', 'both':'두 보정 동시 적용',
         'speed':'속도 증강', 'speed10':'속도 증강 + 10%', 'zero3':'공동 학습의 3세 기여 제거'}
NEW = ('speed','speed10','zero3')
SPLITS = {'dev':'개발 검증','test':'테스트'}
OLD = ('natural','speaker','age','both')


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, text):
    tmp = path.with_name(path.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(text, encoding='utf8')
    os.replace(tmp, path)


def write_json(path, obj):
    write(path, json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n')


def validate(result, controls):
    assert result['metric']==controls['metric']=='NFC_no_space_CER_equal_age_v1'
    assert result['recipe_sha256']==controls['recipe_sha256']
    assert result['experiment']==controls['experiment']
    assert result['status'] in ('controls','complete')
    arms = OLD + NEW if result['status']=='complete' else OLD
    for split, (n, count, chars) in {'dev':(7,2878,21930), 'test':(6,912,7573)}.items():
        d = result['splits'][split]
        base = controls['splits'][split]
        assert d['manifest_sha256'] == base['manifest_sha256']
        assert set(d['scores']) == set(d['weights']) == set(arms)
        rows = d['speakers']
        assert len(rows)==n and sum(r['characters'] for r in rows)==chars
        assert sum(r['utterances'] for r in rows)==count
        for arm, s in d['scores'].items():
            if arm in OLD:
                assert s==base['scores'][arm] and d['weights'][arm]==base['weights'][arm]
            assert s['age3_count']==n and s['age3_utterances']==count
            assert s['records']==base['scores']['natural']['records']
            assert isclose(s['age3'],s['ages']['3']) and isclose(s['macro'],mean(s['ages'].values()))
            err = [r['errors'][arm] for r in rows]
            assert all(isinstance(e,int) and e>=0 for e in err)
            assert isclose(s['age3'],sum(err)/chars)
            assert isclose(s['age3_equal'],mean(e/r['characters'] for e,r in zip(err,rows)))
            assert isclose(s['age3_without_largest'],sum(err[1:])/(chars-rows[0]['characters']))
        for a,b in zip(rows,base['speakers']):
            assert (a['rank'],a['characters'],a['utterances'])==(b['rank'],b['characters'],b['utterances'])
            assert all(a['errors'][arm]==b['errors'][arm] for arm in OLD)
    for arm in arms:
        assert result['splits']['dev']['weights'][arm]==result['splits']['test']['weights'][arm]


@lru_cache(None)
def draws(n):
    """Enumerate all equally likely speaker draws, grouped by multiplicity."""
    combos = []
    for ids in combinations_with_replacement(range(n), n):
        mult = factorial(n)//prod(factorial(c) for c in Counter(ids).values())
        combos.append((ids, mult))
    assert sum(mult for _,mult in combos)==n**n
    return combos


def contrast(d, arm, ref):
    rows = d['speakers']
    n = len(rows)
    den = [r['characters'] for r in rows]
    num = [r['errors'][arm]-r['errors'][ref] for r in rows]
    a,b = d['scores'][arm],d['scores'][ref]

    def pooled(ids):
        return 100*sum(num[i] for i in ids)/sum(den[i] for i in ids)

    dist = sorted((pooled(ids),w) for ids,w in draws(n))
    def quantile(q):
        acc = 0
        for value,mass in dist:
            acc += mass
            if acc >= q*n**n:
                return value
        raise AssertionError(q)
    loo = [pooled([i for i in range(n) if i!=j]) for j in range(n)]
    return dict(arm=arm,ref=ref,pooled=pooled(range(n)),equal=100*(a['age3_equal']-b['age3_equal']),
                improved=sum(e<0 for e in num),worse=sum(e>0 for e in num),net=sum(num),
                without_top=loo[0],leave_out=[min(loo),max(loo)],interval=[quantile(.025),quantile(.975)],
                older={k:100*(a['ages'][k]-b['ages'][k]) for k in '456'})


def qualifies(diff, p):
    return (diff['pooled']<=-p['min_pooled_gain_pp'] and diff['equal']<0 and
            diff['improved']>=p['min_speakers_improved'] and diff['without_top']<0 and
            max(diff['older'].values())<=p['max_regression_pp_each_older'])


def pp(x):
    return f'{x:+.3f}%p'


def span(xs):
    return ' ~ '.join(map(pp,xs))


def table(columns, rows):
    def row(items):
        return '| '+' | '.join(map(str,items))+' |'
    return '\n'.join([row(columns),row(['---']+['---:']*(len(columns)-1))]+[row(j) for j in rows])


def decision(diffs, plan):
    bypair = {(d['arm'],d['ref']):d for d in diffs}
    choices = [NAMES[k] for k in NEW[:2] if qualifies(bypair[k,'natural'],plan)]
    if choices:
        intro = '독립 화자와 다른 시드에서 재검증할 후보는 '+', '.join(choices)+'이다. 배포 결정은 별도 검증 뒤에 한다.'
    else:
        intro = '현재 기본 모델을 비교 기준으로 유지한다. 두 증강 조건 모두 사전에 정한 재검증 기준을 충족하지 못했다.'
    s = bypair['speed','natural']
    h = bypair['speed10','age']
    z = bypair['zero3','natural']
    if z['pooled']>0 and z['equal']>0:
        verdict = '현재 3세 녹음이 공동 학습에 도움이 됐다는 방향의 결과다. 더 모으면 얼마나 개선될지는 별개다.'
    elif z['pooled']<0 and z['equal']<0:
        verdict = '현재 3세 손실을 뺐을 때 두 지표가 낮아졌다. 라벨 일관성과 화자별 차이를 재검토할 근거다. 이 결과만으로 연령 전체를 제외하지 않는다.'
    else:
        verdict = '두 기준 모두에서 일관된 효과를 확인하지 못했다. 화자별 차이를 먼저 점검한다.'
    return [intro,
            '같은 가중치에서 속도 변형만 추가한 3세 검증 CER 차이는 기본 비중에서 '+pp(s['pooled'])+
            ', 10% 비중에서 '+pp(h['pooled'])+'다. 두 비교가 각각 증강에 대한 직접 근거다.',
            '공동 학습에서 3세 손실을 뺀 경우 전체 문자 기준 '+pp(z['pooled'])+', 화자 평균 '+pp(z['equal'])+'였다. '+verdict]


def paired_tables(extra, dev):
    eligible = {k:v for k,v in extra['models'].items() if k in dev['scores']}
    assert extra['shared']>0 and 'natural' in eligible
    for arm,v in eligible.items():
        assert extra['weights'][arm]==dev['weights'][arm]
        assert v['better']+v['worse']+v['unchanged']==2878
        assert v['net']==sum(r['errors'][arm]-r['errors']['natural'] for r in dev['speakers'])
    ages = extra['ages']
    lines = ['### 네 연령이 모두 말한 문장',
             '검증 목록에서 3~6세가 모두 녹음한 문장 '+str(extra['shared'])+'개만 비교했다. 각 문장 안에서 녹음별 오류율을 평균한 뒤 문장마다 같은 비중을 줬다. '
             '아래는 기본 모델 결과다. 문장 난이도 차이는 줄지만 화자, 녹음 조건과 라벨 기준의 차이는 남는다.',
             table(['연령','녹음 수','같은 문장 기준 CER'],
                   [['3세',extra['shared3'],f"{eligible['natural']['matched']:.2%}"]]+
                   [[a+'세',ages[a]['n'],f"{ages[a]['cer']:.2%}"] for a in '456'])]
    if len(eligible)>1:
        lines += ['### 모델을 바꾸면 같은 녹음의 결과가 어떻게 달라지는가',
                  '3세 검증 2,878건을 녹음별로 기본 모델과 대조했다. 완전 일치는 공백을 무시했다. '
                  '고친 건수와 새로 틀린 건수는 문장 수이고, 일부만 개선되거나 악화된 경우까지 합한 열은 오류가 달라진 녹음 수다.',
                  table(['조건','완전 일치로 전환','완전 일치에서 이탈','오류 감소','오류 증가','문자 오류 수 차이'],
                        [[NAMES[k],s['fixed'],s['broken'],s['better'],s['worse'],f"{s['net']:+d}"]
                         for k,s in eligible.items() if k!='natural']),
                  table(['조건','3세 학습에 등장','4~6세 학습에만 등장','학습에 없는 문장','미완성 자모 포함 녹음'],
                        [[NAMES[k]]+[f"{v['by_exposure'][x]:.2%}" for x in ('age3','older','novel')]+[v['incomplete']]
                         for k,v in eligible.items()]),
                  '동일한 정답과 녹음으로 비교했다. 정답 라벨에 가까워진 것이 실제 의도를 더 잘 복원했다는 뜻인지는 독립 청취로 확인해야 한다.']
    return lines


def interim(state):
    records = state.get('latest',{})
    preview = [records[k+'-monitor'] for k in NEW if k+'-monitor' in records]
    if not preview:
        return []
    return ['## 진행 중인 학습의 중간 검증',
            '별도 중간 검증 1,792건 중 3세 533건을 집계했다. 차이는 같은 학습 횟수의 기본 모델과 비교한 값이다. 전체 검증·테스트 결과와 직접 비교하지 않는다.',
            table(['조건','학습 횟수','3세 CER','같은 시점 기본','차이','화자 평균'],
                  [[NAMES[m['arm']],m['step'],f"{m['score']['age3']:.3%}",f"{m['control']['age3']:.3%}",
                    pp(100*(m['score']['age3']-m['control']['age3'])),f"{m['score']['age3_equal']:.3%}"]
                   for m in preview])]


def build(root, state):
    controls = read(root/'controls.json')
    done = (root/'comparison.json').exists()
    result = read(root/'comparison.json') if done else controls
    validate(result,controls)
    assert result['recipe_sha256']==digest(root/'recipe.json')
    assert (result['status']=='complete')==done
    obs = read(root/'observations.json')
    plan = read(root/'decision.json')
    recipe = read(root/'recipe.json')
    stamp = datetime.now(KST).strftime('%Y-%m-%d %H:%M')
    status = '최종 비교 완료' if done else state.get('description','검증 결과 수집 중')
    pairs = [('speaker','natural'),('age','natural'),('both','natural')]
    if done:
        pairs += [tuple(x) for x in plan['comparisons']]
    diffs = {s:[contrast(d,*pair) for pair in pairs] for s,d in result['splits'].items()}
    lines = ['# 3세 음성 인식 연구',f'{stamp} 한국 시간 기준 · {status}',
             'HuBERT Huge 자모 v2 · 3세 아동이 의도한 말을 복원하는 모델 · 2026년 12월 26일 시작',
             '## 지금 내릴 수 있는 결정']
    if done:
        lines += decision(diffs['dev'],plan)
    else:
        lines += ['기본 모델을 유지하면서 속도 증강과 3세 학습 기여도를 검증한다. 새 세 조건은 전체 평가를 마친 뒤 한꺼번에 비교한다.',
                  '아직 증강의 효과를 판정할 수 없다. 아래 가중치 비교는 이전에 완료한 네 조건의 결과이다.']
    lines += ['기존 녹음의 3세 학습 가중치를 2.61%에서 10%로 늘렸을 때 3세 테스트 문자 오류는 1,479개에서 1,478개로 한 개 줄었다. '
              '화자 편중을 낮추면 16개 줄지만, 가장 많이 녹음한 아동 한 명에서 20개 줄고 나머지 다섯 명의 합은 4개 늘었다.',
              '청취한 불일치 30건에는 라벨을 다시 확인할 구절과 모델이 놓친 구절이 모두 있었다. 18건은 판정을 보류했다. '
              '라벨이 주된 원인이라고 단정하거나 라벨을 일괄 변경할 근거는 부족하다.']
    if not done:
        lines += interim(state)
    lines += [
              '## 실험별 비교',
              'CER은 공백을 제외한 정답 글자 수에 대한 삽입·삭제·대체 오류 수의 비율이다. 낮을수록 좋다. '
              '화자 평균은 아동 한 명당 같은 비중으로 계산한다. 3세 테스트는 6명 중 한 명이 912개 중 722개, 정답 글자의 80.1%를 차지한다. '
              '그 아동을 뺀 값은 결과가 얼마나 달라지는지 보기 위한 참고치다. 공식 평가는 모든 화자를 포함한다.']
    for key,title in SPLITS.items():
        d = result['splits'][key]
        scores = d['scores']
        lines += [f'### {title} · 3세 {len(d["speakers"])}명 · {scores["natural"]["age3_utterances"]:,}건',
                  table(['조건','3세 CER','화자 평균','최다 화자 제외','4세','5세','6세','연령 평균'],
                        [[NAMES[k]]+[f'{v:.3%}' for v in (s['age3'],s['age3_equal'],s['age3_without_largest'],
                                                          *[s['ages'][a] for a in '456'],s['macro'])]
                         for k,s in scores.items()]),
                  '왼쪽 조건에서 오른쪽 조건을 뺀 차이다. 음수이면 오류가 감소했다. 개선·악화 인원에 동률은 포함하지 않았다.',
                  table(['비교','전체 문자','화자 평균','개선 / 악화','오류 수 차이','화자 재추출 95% 범위'],
                        [[NAMES[x['arm']]+' − '+NAMES[x['ref']],pp(x['pooled']),pp(x['equal']),
                          f"{x['improved']} / {x['worse']}",f"{x['net']:+d}",span(x['interval'])] for x in diffs[key]])]
    lines += ['화자 재추출은 같은 아동의 두 모델 점수를 한 쌍으로 묶고, 화자를 중복 허용해 원래 인원수만큼 뽑는 모든 경우를 집계했다. '
              '전체 문자 기준 CER 차이의 2.5~97.5백분위다. 소수 화자와 한 번의 학습에 한정한 민감도이며 일반 아동 집단에 대한 확정적 범위로 볼 수 없다.',
              '## 라벨과 모델 중 어느 쪽을 재검토할까',
              '기본 모델의 3세 검증 2,878건 중 정답과 다른 1,082건에서 30건을 무작위로 뽑았다. 6명이 포함됐다. '
              'AI가 먼저 들리는 소리와 문맥상 단어를 따로 적은 뒤 정답·출력을 공개했다. 판단은 차이가 난 구절에만 해당한다.',
              table(['1차 청취와의 관계','건수','사례'],[
                   ['모델 출력에 더 가까움',obs['review']['counts']['출력 쪽'],'23번은 따뜻해요로 들렸고 라벨은 딱딱해요'],
                   ['라벨에 더 가까움',obs['review']['counts']['라벨 쪽'],'5번은 싶어요로 들렸고 출력은 싶어 뒤에 ㅇ만 남음'],
                   ['판정 보류',obs['review']['counts']['보류'],'짧은 발화, 약한 어말, 모호한 발음 등']]),
              '한 번의 AI 청취이며 독립적인 사람의 정답 판정은 없다. 실제 발음과 의도한 단어는 다를 수 있다. '
              '3세 검증·테스트 3,790건에는 발음이 별도로 병기된 사례가 없어 표기만으로 그 차이를 계산할 수 없다. '
              '불일치 사례에 한정한 표본이므로 5건을 전체 라벨 오류율로 환산하지 않는다.']
    if (root/'listen.html').is_file():
        lines += ['[30건 원음과 첫 청취 기록 대조](listen.html)']
    if (root/'blind-summary.json').is_file():
        pilot = read(root/'blind-summary.json')
        assert pilot['weights']==controls['splits']['dev']['weights']['natural']
        lines += ['### 정답 여부와 관계없이 뽑은 3세·4세 녹음 24쌍',
                  '앞의 30건과 겹치는 문장을 빼고 검증 녹음 중 1~6초, 공백 제외 2~16글자인 3·4세 공통 문장 950개에서 24개를 무작위로 뽑았다. '
                  '같은 문장을 연령마다 한 건씩 골랐다. 나이, 정답, 모델 출력을 가리고 AI가 문맥을 고려해 적은 뒤 공백을 빼고 비교했다.',
                  table(['연령','아동 수','최다 아동 비중','첫 묶음 AI 일치','두 번째 AI 일치','AI 전체 일치','기본 모델 일치','기본 모델 CER'],
                        [[age+'세',s['all']['speakers'],str(s['all']['top'])+'/24',str(s['first']['heard'])+'/12',
                          str(s['second']['heard'])+'/12',str(s['all']['heard'])+'/24',str(s['all']['model'])+'/24',
                          f"{s['all']['errors']/s['all']['chars']:.2%}"] for age,s in pilot['ages'].items()]),
                  '이 소표본에서 3세 음성과 라벨의 불일치가 더 잦다는 증거는 없었다. 기본 모델의 3세 완전 일치 건수는 더 많아도 문자 오류 수는 22개로 4세 18개보다 많았다. '
                  '각 연령의 정답은 166글자였다. 같은 문장을 두 번째 들을 때 앞의 추정이 영향을 줄 수 있어 먼저 들은 연령은 절반씩 맞췄다. '
                  '양쪽 모두 한 아동이 절반 넘게 차지해 연령 차이나 라벨 오류율 추정에 사용하지 않는다.']
        if (root/'pairs.html').exists():
            lines += ['[같은 문장의 3세·4세 녹음 24쌍 비교](pairs.html)']
    lines += ['## 다른 원인 점검', '### 학습 때 같은 문장이 있었는가',
              '공백을 제외한 문장 전체가 학습 라벨과 같은지에 따라 3세 검증 녹음을 구분했다.',
              table(['같은 문장의 학습 이력','녹음 수','화자 수','CER'],
                    [[name,f"{s['n']:,}",s['speakers'],f"{s['cer']:.2%}"] for name,s in zip(
                        ['3세에 있음','4~6세에만 있음','어느 연령에도 없음'],
                        [obs['exposure'][k] for k in ('age3','older_only','none')])]),
              '처음 본 문장은 더 어려웠다. 화자와 단어 난이도도 달라 문장 수를 늘리면 이 차이만큼 개선된다고 해석할 수 없다. '
              '검증 화자 중 같은 문장이 가장 많이 겹친 2명이 각각 한 번씩 말한 132개 문장에서는 동일한 991글자 기준으로 228개와 132개 오류가 났다. '
              '문장 구성이 같아도 발음, 녹음 환경 등 다른 차이가 남았다.']
    if state.get('paired'):
        lines += paired_tables(state['paired'],result['splits']['dev'])
    lines += [
              '### 조합되지 않은 한글 자모의 영향',
              '출력에 홀로 남은 자모만 가상으로 지우고 오류를 다시 계산했다. 실제 출력은 유지했다.',
              table(['분할','자모가 남은 녹음','기본 CER','가상 삭제 CER','완전 일치로 바뀐 수'],
                    [[SPLITS[k],s['residual']['n'],f"{s['overall']['cer']:.3%}",f"{s['strip_cer']:.3%}",s['strip_matches']]
                     for k,s in obs['splits'].items()]),
              '자모를 지우면 일부 평가 오류는 줄어도 빠진 음절과 의미가 복원되지는 않는다. 이 수치는 후처리의 영향을 가늠하기 위한 보조 분석이다.',
              '## 실험 설계와 다음 결정',
              '학습 637,093건 중 3세는 58명 16,736건이다. 그중 4명이 42.02%를 차지한다. '
              '사용 확정한 v2 목록과 기존 분할을 유지했고 제외 화자 20명과 태그 제외 목록을 네 분할에서 확인했다.',
              '기본 모델에도 학습 중 음성 특징의 시간축을 일부 가리는 처리가 적용된다. 새 증강은 여기에 3세 학습 원음의 재생 속도와 음높이를 함께 바꾸는 방식이다. '
              '각 녹음을 3회 동안 0.94배·원속도·1.06배로 한 번씩 노출한다. 고정 종료 시점 때문에 마지막에 3세 녹음 2개를 더 처리한다. '
              '검증과 테스트는 원음만 사용한다. 속도 변화가 발음 대치나 새로운 아동의 다양성을 재현하지는 않는다.',
              '3세 기여 제거 조건은 출력층 준비 1,000회 이후 공동 학습에서 3세의 손실 계수를 0으로 둔다. '
              '나머지 연령 계수는 합을 보존하도록 조정한다. 사전학습과 출력층 준비에서는 3세 노출을 제거하지 않았다.',
              '기존 모델과 세 조건은 같은 초기 저장본, 난수 시드 917, 입력 순서, 원본 길이 기준 학습률, 공동 학습 25,690회로 비교한다. '
              '3세 10%는 손실 계수 합의 비율이다. 모든 조건의 종료 시점을 고정하고, 이전에 확인한 테스트셋은 참고 자료로만 본다.',
              '재검증 후보 기준은 이번 연구를 위해 정한 잠정 기준이다. 첫 중간 평가 전에 정했으며 배포 기준과 다르다. '
              '기본 대비 개발 검증 3세 CER 0.50%p 이상 감소, 화자 평균 및 최다 화자 제외 CER 감소, 7명 중 4명 이상 개선, '
              '4~6세 각각의 악화가 0.10%p 이하인 조건을 찾는다. 10% 증강은 별도로 같은 가중치의 미증강 모델과 비교한다.',
              '다음 자료 수집은 발음과 의도한 단어를 별도로 기록하는 것부터 시작한다. 서로 다른 평가자가 원음을 먼저 전사하고 불일치만 재검토한다. '
              '새 화자의 익숙한 문장과 처음 보는 문장을 분리해 비교하고, 테스트 화자의 녹음을 학습에 넣지 않는다.',
              '## 아동별 상세 결과',
              '행 번호는 각 분할의 녹음 건수 순서다. 두 표에서 번호가 같아도 서로 다른 아동이다.']
    for k,title in SPLITS.items():
        d = result['splits'][k]
        lines += ['### '+title,table(['순위','녹음 수']+[NAMES[x] for x in d['scores']],
                  [[r['rank'],r['utterances']]+[f"{r['errors'][x]/r['characters']:.2%}" for x in d['scores']]
                   for r in d['speakers']])]
    lines += ['## 재현 자료',
              '학습 소스 '+recipe['source_commit'][:12]+' · '+recipe['dataset_version']+
              ' · [실험 설정](recipe.json) · [사전 검사](preflight.json) · [비교 기준](decision.json) · [보조 분석](observations.json) · [화자별 계산](contrasts.json)',
              '[최종 집계](comparison.json)' if done else '[기존 조건 집계](controls.json)']
    write_json(root/'contrasts.json',diffs)
    write(root/'REPORT.md','\n\n'.join(lines)+'\n')
    write(root/'research.html',html(lines))
    return done


def html(lines):
    body = []
    for block in lines:
        if block.startswith('|'):
            result = ['<div class="wrap"><table>']
            for i,row in enumerate(block.splitlines()):
                if i==1:
                    continue
                tag = 'th' if i==0 else 'td'
                result.append('<tr>'+''.join(f'<{tag}>{escape(t.strip())}</{tag}>' for t in row.strip('|').split('|'))+'</tr>')
            body.append(''.join(result)+'</table></div>')
        elif block.startswith('#'):
            prefix,text = block.split(' ',1)
            tag = 'h'+str(len(prefix))
            body.append(f'<{tag}>{escape(text)}</{tag}>')
        else:
            content = re.sub(r'\[([^\]]+)\]\(([\w.-]+)\)',r'<a href="\2">\1</a>',escape(block))
            body.append('<p>'+content+'</p>')
    return '''<!doctype html><html lang="ko"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>3세 음성 인식 연구</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#142d3e;background:#f3f6f5;font:16px/1.78 "Malgun Gothic",sans-serif}
main{width:min(1080px,100%);margin:auto;padding:44px clamp(15px,4vw,58px);background:white}
h1,h2,h3{line-height:1.35;letter-spacing:-.035em}h1{font-size:clamp(29px,4vw,42px);margin:0 0 8px}
h1+p{margin:0;font-weight:bold;color:#006c5f}h2{margin:40px 0 12px;border-top:2px solid #15565b;padding-top:16px}
h3{margin:25px 0 10px}h2:first-of-type+p{padding:15px 19px;background:#e3f4ed;font-weight:bold}
p{max-width:88ch;overflow-wrap:anywhere}a{color:#006c5f;text-underline-offset:3px}
.wrap{overflow:auto;margin:12px 0 22px}table{border-collapse:collapse;width:100%;font-size:14px;white-space:nowrap;font-variant-numeric:tabular-nums}
td,th{padding:9px 11px;text-align:right;border-bottom:1px solid #d9e3e4}th{background:#123e4c;color:white}td:first-child,th:first-child{text-align:left}
tr:nth-child(odd) td{background:#f1f6f6}tr:hover td{background:#e2f1eb}
@media print{main{padding:0}body{font-size:10pt}td,th{font-size:8pt;white-space:normal;padding:4px;color:black}h1,h2,h3{break-after:avoid}.wrap{overflow:visible;break-inside:avoid}}
</style></head><body><main>'''+'\n'.join(body)+'</main></body></html>'


if __name__ == '__main__':
    build(ROOT,read(ROOT/'status.json') if (ROOT/'status.json').exists() else {})
