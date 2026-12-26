"""Replay the frozen original model on a fixed dev-only blind sample."""
import gzip
import json
from probe import ROOT, load, sha, read, torch, decode, data, runtime, write_json


@torch.inference_mode()
def main():
    keys = read(ROOT/'paired-request.json')
    assert len(keys)==len(set(keys))==48
    model,head,score = load('natural')
    file = ROOT/'input/manifests/dev.jsonl.gz'
    assert sha(file)==score['identity']['manifest_sha256']
    with gzip.open(file,'rb') as f:
        rows = [r for r in map(json.loads,f) if r['audio_sha256'] in keys]
    assert len(rows)==48
    assert set(r['age'] for r in rows)=={3,4}
    assert all(r['split']=='dev' for r in rows)
    predictions = {}
    for ids in data.plan(rows,320000,32,917,'evaluation'):
        batch = data.collate(rows,ids)
        logits,lengths = runtime.forward(model,head,batch,grad=False,amp=False)
        for i,seq,n in zip(ids,logits.argmax(-1).cpu().tolist(),lengths.tolist()):
            r = rows[i]
            predictions[r['audio_sha256']] = decode(seq[:n])
    assert set(predictions)==set(keys)
    write_json(ROOT/'sample-model.json',dict(identity=score['identity'],outputs=predictions,
                                               source=sha(__file__)))
    print('Evaluated',len(rows),'dev recordings.')


if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.15)
    assert torch.cuda.mem_get_info()[0]>32*2**30
    main()
