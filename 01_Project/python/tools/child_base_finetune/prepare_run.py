"""Freeze the proven orthographic trainer for an isolated Korean HuBERT Base run.

Copies, rather than modifies, the previous run's source. The resulting contract
hashes all frozen code, original manifests, tokenizer, model and software.
"""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SOURCE = ROOT / '01_Project/python/tools/child_orthographic_finetune'
WORK = ROOT / '04_Models_and_Experiments/hubert-base-jamo-20261125'
CODE = WORK / 'code'
ENCODER = ROOT / '04_Models_and_Experiments/hubert-base-cost-20261125/hf-base'
EXPECTED_MODEL_SHA = 'c5d06d622517330533d156ce6798b937e0545ad8bf83eb91d1692ff50536e7d0'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def replace(text, before, after, count=1):
    assert text.count(before) == count, (before, text.count(before), count)
    return text.replace(before, after)


def main():
    if CODE.exists():
        raise SystemExit('Frozen source already exists; do not overwrite a running/resumable experiment.')
    assert ROOT.drive.upper() == 'C:' and WORK.is_relative_to(ROOT)
    assert sha(ENCODER/'model.safetensors') == EXPECTED_MODEL_SHA
    CODE.mkdir(parents=True)
    names = ['common.py','data.py','runtime.py','checkpoints.py','train.py','preflight.py','test_core.py']
    texts = {name:(SOURCE/name).read_text(encoding='utf-8') for name in names}
    provenance = {str(SOURCE/name):sha(SOURCE/name) for name in names}
    texts['common.py'] = replace(texts['common.py'], 'parents[4]', 'parents[3]')
    texts['common.py'] = replace(texts['common.py'], "WORK = ROOT / '04_Models_and_Experiments/orthographic-jamo-20261027'", "WORK = ROOT / '04_Models_and_Experiments/hubert-base-jamo-20261125'")
    texts['common.py'] = replace(texts['common.py'], "PLAN = ROOT / '01_Project/docs/data/orthographic-jamo-finetune-plan-20261027.json'", "PLAN = WORK / 'recipe.json'")
    texts['common.py'] = replace(texts['common.py'], "ENCODER = ROOT / '01_Project/.venv/encoder-screen-0914/models/hubertko1b'", "ENCODER = ROOT / '04_Models_and_Experiments/hubert-base-cost-20261125/hf-base'")
    runtime = texts['runtime.py']
    runtime = replace(runtime, "sys.path.append(str(CODE.parent/'child_jamo_finetune'))\n", '')
    runtime = replace(runtime, 'torch.nn.Linear(1280,69)', 'torch.nn.Linear(model.config.hidden_size,69)')
    runtime = replace(runtime, "config.get('offload_layers',40)", "config.get('offload_layers',0)")
    runtime = replace(runtime, "hidden=model(input_values=batch['input_values'],attention_mask=batch['attention_mask']).last_hidden_state", "from base_forward import unpadded_hidden\n        hidden=unpadded_hidden(model,batch)")
    texts['runtime.py'] = runtime
    train = texts['train.py']
    train = replace(train, "'version':'orthographic-jamo-run-20261027-v1'", "'version':'hubert-base-jamo-20261125-v1'")
    train = replace(train, "'offload_layers':40,'batch_budget':320000,'accumulate':16,'eval_budget':320000", "'offload_layers':0,'batch_budget':640000,'accumulate':8,'eval_budget':640000")
    train = replace(train, "'branch_audio_seconds':200*3600", "'branch_audio_seconds':0,'age_comparison':False,'feature_padding':'after_unpadded_frozen_cnn'")
    train = replace(train, "('common.py','data.py','runtime.py','checkpoints.py','train.py')", "('common.py','data.py','runtime.py','checkpoints.py','train.py','base_forward.py','optim.py')")
    train = replace(train, "sha(CODE.parent/'child_jamo_finetune/optim.py')", "sha(CODE/'optim.py')")
    train = replace(train, "'branch_done':False", "'branch_done':True")
    train = replace(train, "self.sampler=Sampler(self.train,seed=917)", "self.sampler=Sampler(self.train,self.config['batch_budget'],self.config['accumulate'],self.config['seed'])")
    # Honor the written configuration rather than duplicating constants in the loop.
    train = replace(train, "lr=.001*min(1.,(self.state['head_updates']+1)/100)", "lr=self.config['head_adaptation_lr']*min(1.,(self.state['head_updates']+1)/self.config['head_warmup'])")
    train = replace(train, "scale=min(1.,(self.state['joint_updates']+1)/500)", "scale=min(1.,(self.state['joint_updates']+1)/self.config['joint_warmup'])")
    train = replace(train, "enc=2e-5*scale; lr=1e-4*scale", "enc=self.config['encoder_lr']*scale; lr=self.config['head_lr']*scale")
    train = replace(train, "self.state['head_updates']>=1000", "self.state['head_updates']>=self.config['head_updates']")
    train = replace(train, "end=3*self.train_seconds", "end=self.config['maximum_equivalents']*self.train_seconds")
    train = replace(train, "self.state['joint_updates']-self.state['last_monitor_joint_update']>=1000", "self.state['joint_updates']-self.state['last_monitor_joint_update']>=self.config['monitor_every']")
    train = replace(train, "self.state['total_updates']%100==0 or time.monotonic()-self.last_save>=600", "self.state['total_updates']%self.config['checkpoint_every_updates']==0 or time.monotonic()-self.last_save>=self.config['checkpoint_every_seconds']")
    texts['train.py'] = train
    # Verify the padded batch path against the original singleton HF model.
    preflight = texts['preflight.py']
    preflight = replace(preflight, "only,only_lengths=runtime.forward(model,head,alone,grad=False,amp=False)", "only,only_lengths=runtime.forward(model,head,alone,grad=False,amp=False)\n        reference=head(model(input_values=alone['input_values'],attention_mask=alone['attention_mask']).last_hidden_state)\n        assert torch.allclose(only,reference,atol=2e-5,rtol=1e-4), 'Singleton HF equivalence failed'")
    texts['preflight.py'] = preflight
    for name,text in texts.items():
        (CODE/name).write_text(text,encoding='utf-8')
    optimizer = ROOT/'01_Project/python/tools/child_jamo_finetune/optim.py'
    (CODE/'optim.py').write_bytes(optimizer.read_bytes())
    provenance[str(optimizer)] = sha(optimizer)
    forward = Path(__file__).with_name('base_forward.py')
    (CODE/'base_forward.py').write_bytes(forward.read_bytes())
    plan = json.loads((ROOT/'01_Project/docs/data/orthographic-jamo-finetune-plan-20261027.json').read_text(encoding='utf-8'))
    plan = {key:plan[key] for key in ('purpose','data','labels')}
    plan.update(version='hubert-base-jamo-20261125-v1', model={
        'repo':'team-lucid/hubert-base-korean','revision':'e4d80ff0b7ae7701be69f2f3375316b1c10c4294',
        'local_path':str(ENCODER.relative_to(ROOT)), 'model_sha256':EXPECTED_MODEL_SHA,
        'transformer_layers':12,'hidden_size':768,'parameters':94424773,
        'initialization':'Original pretrained encoder + fresh 69-output positional jamo head; seed 917',
        'input':'16kHz PCM/32768, no gain normalization; unpadded frozen CNN, then feature padding and true-length mask'},
        experiment={'maximum_joint_epochs':3,'head_adaptation_updates':1000,
                    'age_distribution':'natural; no sampling comparison arms',
                    'selection':'same monitor/dev splits; final held-out test only after dev selection',
                    'early_stop':'inherited plateau decay and three consecutive regressions gate',
                    'baseline':'orthographic-jamo-20261027/main',
                    'deployment':'evaluation only; no replacement of deployed model'})
    dump(WORK/'recipe.json',plan)
    dump(WORK/'source-provenance.json',{'original_sources':provenance,'prepared_sources':{name:sha(CODE/name) for name in texts},'preparation_script':sha(Path(__file__))})
    print(str(WORK))


if __name__ == '__main__':
    main()
