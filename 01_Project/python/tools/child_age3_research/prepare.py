"""Materialize a private study from verified immutable v2/balance snapshots."""
import collections
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
BASE = STUDY.parent / 'huge-jamo-age3-balance-20261224'
REF = STUDY.parent / 'huge-jamo-v2-20261224'
ENGINE = STUDY / 'engine'
ARMS = ('natural', 'speed', 'speed10', 'zero3')
DIGESTS = {
    'tools/trial.py': 'da319c826041b38de9bf2f1c90baa334dd69c8c269ffea3377de77d482b67db3',
    'tools/verify.py': 'fec4f567a204b4ceeaf12145d0d4bd36c3229261c61828c3f9c80d4ea4ca2d7c',
    'tools/analysis.py': 'c16c8dbb0372089758bf5c3703c5e1dc68793e6fcb2c139c900ce0dc6a4d4864',
    'tools/design.py': '14f63c669dcb91f7f60959189839c1c7743a0be1514da9ba4bbecb5e41d593e4',
    'tools/status.py': '2b5af5768e24602b50fc2e2aee9fbdf81c4f46135949c15b1130bbc20f7428af',
    'schedule.json': '98b76d7885a2b6d7023d15444120e959eaf6ab6feda3be30b9925efa3944fa88',
    'design.json': '1b19e1c40bd20268244f0cb4da6fed91577a5760c611629c37e0282f28feac5e',
}


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def put(p, obj):
    with p.open('x', encoding='utf8') as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, allow_nan=False)


def once(s, before, after):
    assert s.count(before) == 1, before
    return s.replace(before, after)


def derive():
    """Change only isolated copies. No edits to the input loader or evaluation code."""
    sources = {n: (BASE/'tools'/n).read_text() for n in
               ('design.py', 'trial.py', 'verify.py', 'analysis.py', 'status.py')}
    # Only path constants and the frozen checkpoint identity are needed.
    d = sources['design.py'].split('def coefficients(')[0]
    sources['design.py'] = once(d, "('natural', 'speaker', 'age', 'both')", repr(ARMS))
    t = sources['trial.py']
    t = t[:t.index('def recipe():')] + 'from protocol import recipe\nfrom perturb import train_batch\n\n' + t[t.index('def assert_environment():'):]
    t = once(t, 'group = self.sampler.next_group()',
             'epoch = self.sampler.state["epoch"]\n        group = self.sampler.next_group()')
    t = once(t, "if (WORK/'pause.request').exists() or",
             "if time.time() >= int((WORK/'deadline.txt').read_text()) or (WORK/'pause.request').exists() or")
    sources['trial.py'] = once(t, 'batch=collate(self.train,idx)',
                              'batch=train_batch(self.train,idx,epoch,self.arm)')
    v = once(sources['verify.py'], "trainer.design['weights']['both']",
             "trainer.design['weights']['speed10']")
    sources['verify.py'] = once(v, 'update=trainer.update()',
                               "trainer.arm='speed10'\n        update=trainer.update()")
    # The former 2x2 analysis must never label a new condition with an old name.
    sources['analysis.py'] = sources['analysis.py'].split('def contrasts(')[0]
    for name in ('protocol.py', 'perturb.py'):
        sources[name] = (HERE/name).read_text()
    return sources


def new_weights(weights):
    n = weights['natural']
    assert math.isclose(n['other'], 1) and all(math.isclose(v, 1) for v in n['age3'].values())
    assert math.isclose(weights['age']['share'], .10)
    return dict(natural=n, speed=n, speed10=weights['age'],
                zero3=dict(age3={k: 0. for k in n['age3']}, share=0.,
                           other=1. / (1. - n['share'])))


def main():
    assert __debug__ and STUDY.parent.name == 'runs'
    assert STUDY not in (BASE, REF) and not (STUDY/'recipe.json').exists()
    assert re.fullmatch('[a-f0-9]{40}', (STUDY/'source-commit.txt').read_text().strip())
    assert read(BASE/'comparison.json')['status'] == 'complete'
    for file, digest in DIGESTS.items():
        assert sha(BASE/file) == digest, file
    design = read(BASE/'design.json')
    assert design['reference_contract_sha256'] == sha(REF/'main/contract.json')
    assert design['head']['sha256'] == read(REF/'main/checkpoints/pins.json')['head_adapted']['sha256']
    for directory in ('input', 'code'):
        shutil.copytree(BASE/directory, STUDY/directory)
    shutil.copyfile(BASE/'schedule.json', STUDY/'schedule.json')
    ENGINE.mkdir()
    for name, text in derive().items():
        compile(text, name, 'exec')
        (ENGINE/name).write_text(text)
    sys.path.insert(0, str(STUDY/'code'))
    from common import rows, frames, ctc_width
    from data import Sampler
    from perturb import output_size, rate
    selection = read(STUDY/'input/selection.json')
    policy_check = read(STUDY/'policy-check.json')
    assert policy_check['status'] == 'verified' and policy_check['tag_matches'] == 0
    assert policy_check['excluded_speakers_present'] == 0 and policy_check['excluded_speakers'] == 20
    assert {s: v['sha256'] for s,v in policy_check['splits'].items()} == selection['source_sha256']
    assert selection['source_sha256'] == read(REF/'recipe.json')['source_splits_sha256']
    assert selection['exclusions'] == 20
    assert selection['policy_sha256'] == '3f006b677c1635209a73d35d85c2025d1cde8dabbd8dbdd5d2104d6a4f973379'
    source = rows('train')
    assert len(source) == 637093 and all(r['split'] == 'train' for r in source)
    sp = {r['speaker_key'] for r in source}
    audio = {r['audio_sha256'] for r in source}
    for split in ('dev', 'test', 'monitor'):
        for row in rows(split):
            assert row['speaker_key'] not in sp and row['audio_sha256'] not in audio
    design['weights'] = new_weights(design['weights'])
    sampler = Sampler(source)
    counter, epoch_counts = collections.Counter(), collections.Counter()
    coverage = collections.defaultdict(set)
    position = 0
    schedule = read(STUDY/'schedule.json')
    assert len(schedule) == design['steps'] == 25690
    for digest, expected in schedule:
        epoch = sampler.state['epoch']
        group = sampler.next_group()
        assert hashlib.sha256(json.dumps(group, separators=(',', ':')).encode()).hexdigest() == digest
        for idx in group:
            for i in idx:
                row = source[i]
                position += row['samples']
                if row['age'] == 3:
                    speed = rate(row, epoch, 'speed')
                    assert speed == rate(row, epoch, 'speed10')
                    assert frames(output_size(row['samples'], speed)) >= ctc_width(row['label_ids'])
                    counter[speed] += 1
                    epoch_counts[epoch] += 1
                    coverage[i].add(speed)
        assert position == expected
    assert len(coverage) == 16736 and all(v == {94, 100, 106} for v in coverage.values())
    design.update(rate_counts=counter, epoch_counts=epoch_counts, schedule_verified=True,
                  original_files=DIGESTS)
    put(STUDY/'design.json', design)
    print('Verified all updates, speaker and audio isolation, CTC widths and coverage', counter, epoch_counts)


if __name__ == '__main__':
    main()
