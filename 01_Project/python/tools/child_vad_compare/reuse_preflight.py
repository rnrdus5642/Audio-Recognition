"""Reuse only byte-identical audio evaluated with identical inference/VAD code."""
import json
from pathlib import Path
from common import OUT, read, sha, source_hashes, write


def main():
    archive = OUT/'preflight-unclipped-clicks'
    original_plan, plan = read(archive/'plan.json'), read(OUT/'plan.json')
    assert original_plan['vad'] == plan['vad']
    assert original_plan['comparison'] == plan['comparison']
    assert sha(archive/'extra-inputs.f32') == original_plan['extra_inputs_sha256']
    old_sources = read(archive/'run-identity.json')['sources']
    current = source_hashes()
    assert set(current) == set(old_sources)
    changed = [p for p in current if current[p] != old_sources[p]]
    assert len(changed) == 1 and Path(changed[0]).name == 'prepare.py', changed
    destination = OUT/'predictions.jsonl'
    assert not destination.exists()
    reused = 0
    with destination.open('w',encoding='utf-8') as output:
        for line in (archive/'predictions.jsonl').read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            key = row['input_key']
            if key in plan['inputs']:
                assert plan['inputs'][key]['samples'] == row['original_samples']
                output.write(line+'\n')
                reused += 1
    write(OUT/'preflight-reuse.json', {'reused_identical_inputs':reused,
          'recomputed_changed_inputs':len(plan['inputs'])-reused,
          'source_predictions_sha256':sha(archive/'predictions.jsonl'),
          'changed_source_files':changed,
          'reason':'Clip only synthetic impulse samples to the normalized PCM range; VAD/STT code and parameters unchanged.',
          'identity':'Inputs keyed by SHA256 of float32 samples. No cached prediction reused for changed audio.'})
    print('Reused',reused,'Recompute',len(plan['inputs'])-reused,flush=True)


if __name__ == '__main__':
    main()
