"""Compare both output paths on the same frozen reference phone sequences."""
import gc
import hashlib
import unicodedata

import numpy as np
import torch

from common import ROOT, WORK, PREP, MANIFESTS, read, dump, sha, rows, decode, phonemize
import runtime


def jamo_decoder(vocabulary):
    tokens={value:token for token,value in vocabulary.items()}
    assert len(tokens)==69 and set(tokens)==set(range(69))
    def convert(ids):
        pieces=[]; previous=None
        for value in ids:
            value=int(value)
            if value!=previous and value!=0:
                pieces.append(' ' if value==1 else tokens[value])
            previous=value
        return phonemize(unicodedata.normalize('NFC',''.join(pieces)))
    return convert


@torch.inference_mode()
def local_outputs(model,head,decoder,run,key,identity):
    destination=run/(key+'-local.json')
    if destination.exists():
        saved=read(destination)
        assert saved['identity']==identity
        return saved
    recipe=read(WORK/'recipe.json')
    assert sha(PREP/'local-selection.json')==recipe['local_inputs']['selection_sha256']
    selection=read(PREP/'local-selection.json')
    waveform_path=(ROOT/recipe['local_inputs']['path']).resolve()
    assert waveform_path.drive.upper()=='C:' and waveform_path.is_relative_to(ROOT)
    storage=np.memmap(waveform_path,dtype='<f4',mode='r')
    predictions={};records=[];score=runtime.empty_score()
    cases=[item for item in selection['cases'] if item['kind']=='whole_recording']
    assert len(cases)==129
    model.eval();head.eval()
    old_rng=runtime.rng_state()
    try:
        for case in cases:
            if (run/'pause.request').exists():
                raise runtime.PauseRequested('Local evaluation interrupted; no training update is affected.')
            input_key=case['input_key'];item=selection['inputs'][input_key]
            if input_key not in predictions:
                wave=np.array(storage[item['offset']:item['offset']+item['samples']],copy=True)
                assert len(wave)==item['samples'] and hashlib.sha256(wave.tobytes()).hexdigest()==input_key
                tensor=torch.from_numpy(wave).unsqueeze(0).to(next(model.parameters()).device)
                batch={'input_values':tensor,'attention_mask':torch.ones_like(tensor,dtype=torch.long)}
                logits,lengths=runtime.forward(model,head,batch,grad=False,amp=False)
                predictions[input_key]=decoder(logits[0,:int(lengths[0])].argmax(-1).cpu().tolist())
                del tensor,batch,logits,lengths
            reference=phonemize(case['label']);prediction=predictions[input_key]
            runtime.add_score(score,reference,prediction,item['samples']/16000)
            records.append({**case,'reference_ipa':reference,'prediction_ipa':prediction})
        score['per']=score['errors']/score['reference']
        score['exact_fraction']=score['exact']/score['records']
        result={'status':'complete','identity':identity,'metric':'atomic_IPA_phone_error_rate',
                'scope':'129 whole recordings; intended-word references, no game matcher.',
                'score':score,'records':records}
        dump(destination,result)
        return result
    finally:
        runtime.restore_rng(old_rng)
        del storage


def finish_comparison(model,head,run,config):
    recipe=read(WORK/'recipe.json')
    trained=read(run/'trained-result.json')
    direct_identity={'weights_sha256':trained['model_sha256'],
                     'selection_sha256':recipe['local_inputs']['selection_sha256'],'precision':'fp32'}
    direct_local=local_outputs(model,head,decode,run,'direct-ipa',direct_identity)
    baseline=recipe['baseline'];weights=(ROOT/baseline['weights']).resolve()
    assert weights.drive.upper()=='C:' and weights.is_relative_to(ROOT)
    assert sha(weights)==baseline['sha256']
    assert sha(PREP/'baseline-vocab.json')==baseline['vocab_sha256']
    decoder=jamo_decoder(read(PREP/'baseline-vocab.json'))
    baseline_run=run/'baseline';baseline_run.mkdir(exist_ok=True)
    baseline_head=torch.nn.Sequential(torch.nn.Dropout(.1),torch.nn.Linear(1280,69)).to(next(head.parameters()).device)
    # Reuse the same encoder allocation. Two simultaneous Huge encoders plus Adam
    # state would exceed the intended GPU budget. Always restore before returning.
    try:
        saved=torch.load(weights,map_location='cpu',weights_only=True,mmap=True)
        model.load_state_dict(saved['model']);baseline_head.load_state_dict(saved['head'])
        del saved;gc.collect()
        evaluations={}
        for split in ('dev','test'):
            identity={'weights_sha256':baseline['sha256'],'manifest_sha256':sha(MANIFESTS/(split+'.jsonl.gz')),
                      'metric':'IPA_atomic_phone_PER_equal_age_v1','precision':'fp32'}
            evaluations[split]=runtime.evaluate(model,baseline_head,rows(split),baseline_run,split,identity,
                                                 config['eval_budget'],decoder=decoder)
        baseline_local=local_outputs(model,baseline_head,decoder,run,'existing-jamo',
                                      {**direct_identity,'weights_sha256':baseline['sha256']})
    finally:
        saved=torch.load(run/'selected-model.pt',map_location='cpu',weights_only=False,mmap=True)
        model.load_state_dict(saved['model']);head.load_state_dict(saved['head'])
        del saved,baseline_head;gc.collect();torch.cuda.empty_cache()
    selected_dev=read(run/'evaluations'/(trained['selection']['evaluation_key']+'.json'))
    comparison={'baseline_dev':evaluations['dev'],'baseline_test':evaluations['test'],
                'dev_macro_delta_pp':100*(selected_dev['macro_per']-evaluations['dev']['macro_per']),
                'test_macro_delta_pp':100*(trained['test']['macro_per']-evaluations['test']['macro_per']),
                'local':{'direct_ipa':direct_local['score'],'existing_jamo_to_ipa':baseline_local['score']},
                'interpretation':'Negative PER difference favors direct IPA. Labels remain spelling-derived intended pronunciations.',
                'deployment_changed':False}
    dump(run/'comparison.json',comparison)
    dump(run/'result.json',{**trained,'comparison':comparison})
