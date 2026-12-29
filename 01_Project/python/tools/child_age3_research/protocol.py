"""The identifiers in the run contract are rechecked at every process start."""
from design import STUDY, REFERENCE, ARMS, HEAD_SHA, SELECTION_SHA, POLICY_SHA
from common import read, sha


def recipe():
    path = STUDY/'design.json'
    design = read(path)
    contract = REFERENCE/'main/contract.json'
    assert design['reference_contract_sha256'] == sha(contract)
    assert design['schedule_sha256'] == sha(STUDY/'schedule.json')
    assert sha(STUDY/'input/selection.json') == SELECTION_SHA
    assert read(STUDY/'input/selection.json')['policy_sha256'] == POLICY_SHA
    parent = read(REFERENCE/'recipe.json')
    files = sorted((STUDY/'engine').glob('*.py'))
    files.extend([STUDY/'deadline.txt', STUDY/'policy-check.json'])
    files.extend(STUDY/'tools'/f for f in ('prepare.py','perturb.py','protocol.py','run.sh'))
    return dict(experiment=STUDY.name, source_commit=(STUDY/'source-commit.txt').read_text().strip(),
                branch='experiment/age3-research', parent_run=REFERENCE.name,
                parent_commit=parent['source_commit'], parent_contract=sha(contract),
                dataset_version=parent['dataset_version'], model=parent['model'],
                training_source={str(f.relative_to(STUDY)): sha(f) for f in files},
                training_steps=design['steps'], initial_checkpoint=HEAD_SHA,
                schedule_sha256=design['schedule_sha256'], design_sha256=sha(path),
                order=list(ARMS), seed=917, control_fixed_end=True, cuda_cap_fraction=.5,
                software=read(contract)['software'],
                exposure='All arms replay the original sampler, learning rate and original sample clock.',
                baseline='Existing time masking retained in all arms. Adapted head has seen all ages.',
                speed='Train age 3 only. One 0.94, one 1.00 and one 1.06 rate per three passes. No crop.',
                speed10='Same transformations, same weights as previous age arm (10% of coefficient mass).',
                zero3='No age 3 joint gradient. Other weights preserve total mass over the schedule.',
                contrasts=['speed-natural','speed10-age','speed10-speed','zero3-natural'],
                primary='Dev age 3 pooled and equal-speaker CER. Compare all ages, speakers and leave-one-out.',
                test='Fixed endpoint at 25690 for each arm before test. Reused test is exploratory.',
                performance='Original NFC_no_space_CER_equal_age_v1 metric. No selection by test or deployment.')
