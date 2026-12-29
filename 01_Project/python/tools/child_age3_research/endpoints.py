"""Verify every frozen endpoint, including both controls, and publish aggregate results."""
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT/'engine'))
from analysis import (control_path, verified, profile, age3_table, METRIC, STUDY, REFERENCE,
                      ARMS, sha, read, dump)

BAL = ROOT.parent/'huge-jamo-age3-balance-20261224'


def summary(split, include_new=True):
    natural = verified(control_path(split), split)
    selected = read(REFERENCE/'main/selection.json')['selected']['receipt']
    assert selected['weights_id'] == natural['identity']['weights_id']
    old = read(BAL/'comparison.json')['splits'][split]
    assert old['manifest_sha256'] == natural['identity']['manifest_sha256']
    evaluations = {'natural': natural}
    for arm in ('speaker','age','both') + (ARMS[1:] if include_new else ()):
        experiment = STUDY if arm in ARMS else BAL
        folder = experiment/arm
        endpoint = read(folder/'endpoint.json')
        assert endpoint['arm'] == arm and endpoint['steps'] == 25690
        assert read(folder/'contract.json')['study'] == read(experiment/'recipe.json')
        file = 'full-dev.json' if split == 'dev' else 'final-test.json'
        score = verified(folder/'evaluations'/file, split, natural)
        assert score['identity']['weights_id'] == endpoint['checkpoint']['weights_id']
        if split == 'dev':
            assert endpoint['identity'] == score['identity']
        else:
            assert read(folder/'result.json')['test_identity'] == score['identity']
        evaluations[arm] = score
    profiles = {k:profile(v) for k,v in evaluations.items()}
    for key, values in old['scores'].items():
        assert profiles[key] == values
    speakers = []
    for rank, (sid,v) in enumerate(age3_table(natural), start=1):
        errors = {k:score['speakers'][sid]['errors'] for k,score in evaluations.items()}
        speakers.append(dict(rank=rank, utterances=v['records'], characters=v['reference'], errors=errors))
    return dict(scores=profiles, speakers=speakers, manifest_sha256=old['manifest_sha256'],
                weights={k:v['identity']['weights_id'] for k,v in evaluations.items()})


def main():
    preview = '--controls' in sys.argv
    data = {s:summary(s, not preview) for s in ('dev', 'test')}
    out = dict(status='controls' if preview else 'complete', metric=METRIC, splits=data,
               experiment=ROOT.name, recipe_sha256=sha(ROOT/'recipe.json'),
               created_at=time.time(), analysis_sha256=sha(Path(__file__)))
    dump(ROOT/('controls.json' if preview else 'comparison.json'), out)
    print('Verified', list(data['dev']['scores']), list(data['test']['scores']))


if __name__ == '__main__':
    main()
