"""Freeze an explicitly authorized continuation without editing the parent run."""
import json
from pathlib import Path

from prepare_run import ROOT, dump, sha, replace

NAME = 'hubert-base-jamo-extended-20261126'
PARENT = ROOT / '04_Models_and_Experiments/hubert-base-jamo-20261125'
WORK = ROOT / '04_Models_and_Experiments' / NAME
SOURCE = Path(__file__).parent


def main():
    assert WORK.drive.upper() == 'C:' and WORK.is_relative_to(ROOT)
    if WORK.exists():
        raise SystemExit('Extension already exists; never overwrite frozen experiment code.')
    parent_contract = json.loads((PARENT / 'main/contract.json').read_text(encoding='utf-8'))
    result = json.loads((PARENT / 'main/result.json').read_text(encoding='utf-8'))
    progress = json.loads((PARENT / 'main/progress.json').read_text(encoding='utf-8'))
    assert result['status'] == progress['status'] == 'complete'
    receipt = result['selection']['receipt']
    assert receipt['stage'] == 'joint' and receipt['update'] == 25184
    assert receipt['sha256'] == '1b642f55df18ad5e5d02d83261455eff973ce9ee267a79779b15efd36417538f'
    assert sha(PARENT / 'main/checkpoints' / receipt['file']) == receipt['sha256']
    for name, digest in parent_contract['code'].items():
        assert sha(PARENT / 'code' / name) == digest, name
    config = dict(parent_contract['configuration'])
    config.update(version=NAME + '-v1', maximum_equivalents=8., encoder_lr=1e-5, head_lr=5e-5,
                  encoder_lr_floor=1e-6, head_lr_floor=5e-6, extension_warmup_updates=200,
                  early_stop_patience=6, early_stop_min_delta=.001, early_stop_min_equivalents=4.,
                  lr_reduce_patience=3, lr_reduce_factor=.5,
                  parent_experiment=PARENT.name, parent_checkpoint_sha256=receipt['sha256'],
                  long_training_authorized='User requested continuation to a total maximum of 8 epochs with early stopping.')
    plan = json.loads((PARENT / 'recipe.json').read_text(encoding='utf-8'))
    plan['version'] = NAME + '-v1'
    plan['training_configuration'] = config
    plan['parent'] = {'experiment': PARENT.name, 'run': 'main', 'receipt': receipt,
                      'contract_sha256': sha(PARENT / 'main/contract.json'),
                      'completed_equivalents': progress['completed_equivalents']}
    plan['experiment'].update(maximum_joint_epochs=8, minimum_joint_epochs_before_early_stop=4,
        continuation='Model, optimizer, RNG and sampler from the verified 3-epoch joint checkpoint',
        early_stop='6 consecutive monitor evaluations without >=0.10 percentage-point absolute macro CER improvement; halve LR after 3.',
        selection='Full dev compares baseline_3epoch plus best macro/age3/reduced-LR candidates; held-out test after selection only.',
        test_caveat='The same test was previously evaluated for the 3-epoch baseline; never used by the stopping policy.')
    names = ['common.py', 'data.py', 'runtime.py', 'checkpoints.py', 'train.py', 'preflight.py',
             'test_core.py', 'base_forward.py', 'optim.py']
    texts = {name: (PARENT / 'code' / name).read_text(encoding='utf-8') for name in names}
    texts['common.py'] = replace(texts['common.py'], PARENT.name, NAME)
    text = texts['train.py']
    start, end = text.index('def configuration():'), text.index('\n\ndef contract(config):')
    text = text[:start] + "def configuration():\n    return read(PLAN)['training_configuration']\n" + text[end:]
    text = replace(text, "'base_forward.py','optim.py')", "'base_forward.py','optim.py','extension_policy.py','extend_train.py','fork_extension.py')")
    before = """            scale=min(1.,(self.state['joint_updates']+1)/self.config['joint_warmup'])
            if self.state['decay_start'] is not None:
                progress=(self.state['joint_audio_seconds']-self.state['decay_start'])/(.6*self.train_seconds)
                scale*=max(.05,1-.95*progress)
            enc=self.config['encoder_lr']*scale; lr=self.config['head_lr']*scale"""
    text = replace(text, before, "            from extension_policy import learning_rates\n            enc,lr=learning_rates(self.state,self.config)")
    texts['train.py'] = text
    texts['preflight.py'] = replace(texts['preflight.py'], 'import test_core', 'import test_core\nimport test_extension')
    texts['preflight.py'] = replace(texts['preflight.py'],
        'unittest.defaultTestLoader.loadTestsFromModule(test_core)',
        'unittest.TestSuite([unittest.defaultTestLoader.loadTestsFromModule(module) for module in (test_core,test_extension)])')
    extra = ['extension_policy.py', 'extend_train.py', 'fork_extension.py', 'test_extension.py']
    texts.update({name: (SOURCE / name).read_text(encoding='utf-8') for name in extra})
    code = WORK / 'code'
    code.mkdir(parents=True)
    for name, text in texts.items():
        if name in ('data.py', 'runtime.py', 'checkpoints.py', 'test_core.py', 'base_forward.py', 'optim.py'):
            (code / name).write_bytes((PARENT / 'code' / name).read_bytes())
        else:
            (code / name).write_text(text, encoding='utf-8')
    dump(WORK / 'recipe.json', plan)
    dump(WORK / 'source-provenance.json', {
        'parent_sources': {name: sha(PARENT / 'code' / name) for name in names},
        'extension_sources': {name: sha(SOURCE / name) for name in extra},
        'prepared_sources': {name: sha(code / name) for name in texts},
        'preparation_script': sha(Path(__file__)), 'parent': plan['parent']})
    print(str(WORK))


if __name__ == '__main__':
    main()
