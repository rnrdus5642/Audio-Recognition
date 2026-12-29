"""Matched joint training from the frozen v2 head checkpoint, one condition at a time."""
import argparse
import gc
import hashlib
import json
import math
import shutil
import time
from pathlib import Path

from design import STUDY, REFERENCE, ARMS, HEAD_SHA, SELECTION_SHA, POLICY_SHA
from common import WORK, PREP, rows, read, sha, dump, log
from checkpoints import Checkpoints, durable_json
from data import Sampler, collate
import runtime
import train
import torch


def recipe():
    assert STUDY == WORK
    ref = REFERENCE/'main'
    d = read(STUDY/'design.json')
    origin = read(ref/'contract.json')
    assert d['reference_contract_sha256'] == sha(ref/'contract.json')
    assert d['schedule_sha256'] == sha(STUDY/'schedule.json')
    assert SELECTION_SHA == sha(PREP/'selection.json')
    assert read(PREP/'selection.json')['policy_sha256'] == POLICY_SHA
    parent = read(REFERENCE/'recipe.json')
    return dict(experiment=STUDY.name, source_commit='931467a6ab3303fdedce5e51b5a9578ce4ca9aa3',
                branch='experiment/age3-balance', uncommitted_source_snapshot='tools',
                parent_run=REFERENCE.name, parent_commit=parent['source_commit'],
                parent_contract=d['reference_contract_sha256'], dataset_version=parent['dataset_version'],
                model=parent['model'], design_sha256=sha(STUDY/'design.json'),
                schedule_sha256=d['schedule_sha256'], training_source={name:sha(STUDY/'tools'/name)
                    for name in ('design.py','trial.py','verify.py')},
                training_steps=d['steps'], initial_checkpoint=HEAD_SHA,
                sampling='Original natural sample stream. Per-utterance normalized CTC coefficients.',
                loss_coefficients='Speaker inverse square root of effective exposure capped at 4 before age multiplier. Global 3y target 10% in age and both.',
                order=list(ARMS), control_fixed_end=True, decay_start=d['decay_start'],
                primary='Age 3 CER and speaker-equal CER. Matched final step, one seed.',
                secondary='Other ages, jamo error rate, age-equal CER, sensitivity to individual speakers.',
                test_policy='All endpoints fixed before test. No test-based selection. Previously inspected test set.',
                software=origin['software'], cuda_cap_fraction=0.5)


def assert_environment():
    assert __debug__
    assert read(STUDY/'recipe.json') == recipe()
    c = train.contract(train.configuration())
    old = read(REFERENCE/'main/contract.json')
    assert {k:v for k,v in c.items() if k!='recipe_sha256'} == {k:v for k,v in old.items() if k!='recipe_sha256'}
    assert read(REFERENCE/'transfer/complete.json')['status']=='complete'
    assert shutil.disk_usage(WORK).free > 80 * 2**30
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(.5)
    assert torch.cuda.mem_get_info()[0] > 32*2**30
    return old


def weighted_ctc(logits, lengths, batch, weights):
    # Preserve the baseline's FP32 native CPU CTC and its per-utterance denominator.
    losses = torch.nn.functional.ctc_loss(logits.float().log_softmax(-1).transpose(0,1).cpu(),
        batch['targets'].cpu(), lengths.cpu(), batch['target_lengths'].cpu(),
        blank=0, reduction='none', zero_infinity=False)
    return ((losses/batch['target_lengths'].cpu())*weights).sum()


class Trial(train.Trainer):
    def __init__(self, folder, arm, origin, resume=False):
        assert arm in ARMS and folder.parent==WORK
        self.run = folder
        self.manager = Checkpoints(folder)
        self.config = origin['configuration'].copy()
        self.design = read(WORK/'design.json')
        self.schedule = read(WORK/'schedule.json')
        self.arm = arm
        self.contract = dict(parent_contract=origin, study=read(WORK/'recipe.json'),
                             manifest_hashes=origin['manifest_hashes'], arm=arm)
        self.contract_id = train.fingerprint(self.contract)
        self.train = rows('train')
        self.train_seconds = sum(row['seconds'] for row in self.train)
        self.monitor = rows('monitor')
        self.dev = self.test = None
        self.model,self.head,self.opt = runtime.build(self.config)
        self.elapsed_before = 0.
        w = self.design['weights'][arm]
        self.weights = torch.tensor([w['age3'][r['speaker_key']] if r['age']==3 else w['other']
                                     for r in self.train], dtype=torch.float32)
        if resume:
            payload,receipt,failed = self.manager.load()
            self.restore(payload)
            self.elapsed_before = self.state['elapsed_seconds']
            log(folder,'resumed',checkpoint=receipt,failed_newer_generations=failed)
        else:
            if self.manager.committed():
                raise FileExistsError('Checkpoints exist. Inspect the run and use --resume.')
            checkpoint = REFERENCE/'main/checkpoints'/self.design['head']['file']
            assert checkpoint.resolve().parent==REFERENCE/'main/checkpoints'
            assert sha(checkpoint)==HEAD_SHA==self.design['head']['sha256']
            payload = torch.load(checkpoint,map_location='cpu',weights_only=False)
            assert payload['contract']==origin
            assert payload['state']['stage']=='joint' and payload['state']['joint_updates']==0
            assert payload['state']['head_updates']==1000 and payload['sampler']['draws']==0
            self.model.load_state_dict(payload['model'])
            self.head.load_state_dict(payload['head'])
            self.opt.load_state_dict(payload['optimizer'])
            self.opt.zero_grad()
            self.sampler = Sampler(self.train,self.config['batch_budget'],self.config['accumulate'],
                                   self.config['seed'],state=payload['sampler'])
            self.state = train.initial_state()
            self.state.update(stage='joint',lineage=arm,head_updates=1000,total_updates=1000,
                              weights_id=payload['state']['weights_id'])
            runtime.restore_rng(payload['rng'])
            durable_json(folder/'contract.json',self.contract)
            durable_json(folder/'recipe.json',self.contract['study'])
        del payload
        gc.collect()
        self.started = self.last_save = time.monotonic()
        self.progress()

    def update(self):
        state = self.state
        j = state['joint_updates']
        sample = state['joint_audio_seconds']
        if sample>=self.design['decay_start'] and state['decay_start'] is None:
            state['decay_start']=sample
            assert abs(state['decay_start']-self.design['decay_start'])<1e-5
        scale = min(1.,(j+1)/500)
        if state['decay_start'] is not None:
            scale *= max(.05,1-.95*(sample-state['decay_start'])/(.6*self.train_seconds))
        lr,head_lr=2e-5*scale,1e-4*scale
        group = self.sampler.next_group()
        digest,expected = self.schedule[j]
        assert hashlib.sha256(json.dumps(group,separators=(',',':')).encode()).hexdigest()==digest
        count = sum(map(len,group))
        self.model.train()
        self.head.train()
        self.opt.zero_grad()
        self.opt.set_lr(lr,head_lr)
        start=time.perf_counter()
        loss_sum=0.
        samples=0
        for idx in group:
            batch=collate(self.train,idx)
            logits,lengths=runtime.forward(self.model,self.head,batch)
            loss=weighted_ctc(logits,lengths,batch,self.weights[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite weighted CTC')
            (loss/count).backward()
            loss_sum+=float(loss.detach())
            samples+=sum(batch['samples'])
            del batch,logits,lengths,loss
        assert round(sample*16000)+samples==expected
        params=[p for p in self.model.parameters() if p.requires_grad]+list(self.head.parameters())
        norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        self.opt.step()
        self.opt.zero_grad()
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        state['joint_updates']+=1
        state['total_updates']+=1
        state['joint_audio_seconds']+=samples/16000
        state['spent_audio']['joint']=state['joint_audio_seconds']
        clock=state['wall_seconds_by_stage']
        clock['joint']=clock.get('joint',0.)+elapsed
        state['weights_id']=train.fingerprint([self.contract_id,self.arm,j+1,expected])
        info=dict(joint_updates=j+1,equivalents=self.equivalents(),loss=loss_sum/count,
                  gradient_norm=float(norm),records=count,audio_seconds=samples/16000,
                  encoder_lr=lr,head_lr=head_lr,wall_seconds=elapsed)
        if (j+1)%10==0 or j==0:
            log(self.run,'train_update',arm=self.arm,**info)
            self.progress(last_update=info)
        return info

    def measure(self, split, key):
        score = self.evaluate(split,key)
        assert score['status']=='complete' and score['identity']==self.identity(split)
        assert score['groups']['all']['records']==read(PREP/'selection.json')['splits'][split]['records']
        return score

    def run_fixed(self):
        s=self.state
        s['status']='running'
        while s['joint_updates']<self.design['steps']:
            if (WORK/'pause.request').exists() or (self.run/'pause.request').exists():
                s['status']='paused'
                self.persist()
                raise runtime.PauseRequested()
            j=self.update()['joint_updates']
            if j%1000==0 or j==self.design['steps']:
                score=self.measure('monitor','monitor-%06d'%j)
                s['last_monitor_joint_update']=j
                s['best_monitor_macro']=min(score['macro_cer'],s['best_monitor_macro'] or math.inf)
                s['best_monitor_age3']=min(score['groups']['age:3']['cer'],s['best_monitor_age3'] or math.inf)
                if score['nonblank_fraction']<.50 or score['macro_cer']>=1.:
                    s['status']='needs_diagnosis'
                    self.persist()
                    raise RuntimeError('Severe monitor failure; review required.')
            if j==self.design['steps']:
                assert abs(s['joint_audio_seconds']-read(REFERENCE/'main/progress.json')['joint_audio_seconds'])<1e-5
                assert s['decay_start']==self.design['decay_start']
                s['stage']='dev'
                self.persist()
            elif j%1000==0 or j%200==0 or time.monotonic()-self.last_save>600:
                self.persist()
        assert s['stage']=='dev'
        score=self.measure('dev','full-dev')
        durable_json(self.run/'endpoint.json',dict(arm=self.arm,steps=s['joint_updates'],
            identity=self.identity('dev'),checkpoint=self.manager.committed()[0],macro_cer=score['macro_cer']))
        self.progress(status='trained',stage='trained')

    def evaluate_final(self):
        for name in ARMS[1:]:
            ep=read(WORK/name/'endpoint.json')
            assert ep['arm']==name and ep['steps']==self.design['steps']
        ep=read(self.run/'endpoint.json')
        assert self.state['stage']=='dev' and self.identity('dev')==ep['identity']
        assert self.manager.committed()[0]==ep['checkpoint']
        self.state.update(stage='test',status='running')
        score=self.measure('test','final-test')
        durable_json(self.run/'result.json',dict(status='complete',arm=self.arm,
            endpoint=ep,test_identity=self.identity('test'),macro_cer=score['macro_cer']))
        self.progress(status='complete',stage='complete')


def main():
    p=argparse.ArgumentParser()
    p.add_argument('arm',choices=ARMS[1:])
    p.add_argument('phase',choices=['train','test'])
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    origin=assert_environment()
    proof=read(WORK/'preflight.json')
    assert proof['status']=='passed' and proof['recipe_sha256']==sha(WORK/'recipe.json')
    run=WORK/args.arm
    trainer=Trial(run,args.arm,origin,args.resume or args.phase=='test')
    try:
        if args.phase=='train':
            trainer.run_fixed()
        else:
            trainer.evaluate_final()
    finally:
        trainer.manager.close()


if __name__=='__main__':
    main()
