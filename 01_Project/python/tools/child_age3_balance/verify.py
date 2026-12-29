"""Prove reproduction, CTC weighting, current hardware and recovery before launch."""
import gc
import json
import math
import time
import sys
import torch
from trial import (Trial, recipe, assert_environment, weighted_ctc, STUDY, REFERENCE,
                   sha, read, durable_json, runtime, train)


def main():
    assert __debug__
    r=recipe()
    if not (STUDY/'recipe.json').exists():
        durable_json(STUDY/'recipe.json',r)
    assert read(STUDY/'recipe.json')==r
    origin=assert_environment()
    print('Verified source, manifests, environment and model')
    logits=torch.randn(2,8,6,requires_grad=True)
    lengths=torch.tensor([8,7])
    batch={'targets':torch.tensor([1,2,3,2,2]),'target_lengths':torch.tensor([2,3])}
    a=runtime.ctc_sum(logits,lengths,batch)
    b=weighted_ctc(logits,lengths,batch,torch.ones(2))
    assert a.item()==b.item()
    ga=torch.autograd.grad(a,logits)[0]
    weights=torch.tensor([.55,3.2])
    gb=torch.autograd.grad(weighted_ctc(logits,lengths,batch,weights),logits)[0]
    torch.testing.assert_close(gb,ga*weights[:,None,None])
    print('Verified identity and weighted gradients')
    ref=next(d for d in map(json.loads, (REFERENCE/'main/events.jsonl').read_text().splitlines())
             if d['event']=='train_update' and d['stage']=='joint' and d['joint_updates']==10)
    run=STUDY/('reproduction-'+str(int(time.time())))
    t=Trial(run,'natural',origin)
    print('Head restored. Checking first 10 updates')
    for _ in range(10):
        obs=t.update()
    print('actual',obs)
    print('v2',{k:ref[k] for k in obs if k!='wall_seconds'})
    same=[k for k in obs if k!='wall_seconds']
    assert all(obs[k]==ref[k] for k in same)
    print('Exact v2 loss, norm, rates and stream matched at step 10')
    t.persist()
    def next_weighted(trainer):
        w=trainer.design['weights']['both']
        trainer.weights=torch.tensor([w['age3'][v['speaker_key']] if v['age']==3 else w['other']
                                      for v in trainer.train],dtype=torch.float32)
        update=trainer.update()
        del update['wall_seconds']
        return update,trainer.head[1].weight.detach().clone().cpu(),trainer.model.encoder.layers[0].attention.k_proj.weight.detach().clone().cpu()
    expected=next_weighted(t)
    t.manager.close()
    del t
    gc.collect()
    torch.cuda.empty_cache()
    t=Trial(run,'natural',origin,resume=True)
    actual=next_weighted(t)
    assert expected[0]==actual[0] and all(torch.equal(a,b) for a,b in zip(expected[1:],actual[1:]))
    t.manager.close()
    peak=torch.cuda.max_memory_reserved()/2**30
    print('Verified next weighted update replay. Peak reserved GiB',peak)
    assert peak<47
    durable_json(STUDY/'preflight.json',dict(status='passed',recipe_sha256=sha(STUDY/'recipe.json'),
        matched_metrics=same,identity_and_weighted_gradient=True,initial_reproduction=obs,
        weighted_resume_equal_metrics_and_head_and_first_key=True,verify_run=run.name,peak_reserved_GiB=peak))
    print('PASS')


if __name__=='__main__':
    main()
