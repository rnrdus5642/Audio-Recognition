"""One-time CPU evaluation of the final jamo model on the IPA monitor set.

Uses the active experiment's frozen input, phonemizer and metric without editing
its code or touching the training CUDA device. Results resume by evaluation batch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time


def run(args):
    os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['OMP_NUM_THREADS'] = str(args.threads)
    os.environ['MKL_NUM_THREADS'] = str(args.threads)
    config = json.loads(args.config.read_text(encoding='utf-8-sig'))
    root = Path(config['project_root']).resolve()
    active = Path(config['run_dir']).resolve()
    if root.drive.upper() != 'C:' or not active.is_relative_to(root):
        raise ValueError('Expected a C-drive project and run directory')
    frozen = active.parent / 'code'
    sys.path.insert(0, str(root / '01_Project/python/tools/child_orthographic_release'))
    sys.path.insert(0, str(frozen))
    import common
    import data
    import runtime
    from inference import Engine, decode
    import torch
    from rapidfuzz.distance import Levenshtein

    assert not torch.cuda.is_available(), 'The comparison must not use CUDA'
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    recipe = common.read(active.parent / 'recipe.json')
    contract = common.read(active / 'contract.json')
    for name, expected in contract['frozen_code'].items():
        assert common.sha(frozen / name) == expected, name
    monitor_path = common.MANIFESTS / 'monitor.jsonl.gz'
    manifest_sha = common.sha(monitor_path)
    assert manifest_sha == contract['manifest_hashes']['monitor.jsonl.gz']
    baseline = recipe['baseline']
    weights = (root / baseline['weights']).resolve()
    if not weights.is_relative_to(root):
        raise ValueError('Baseline weights outside the project')
    rows = common.rows('monitor')
    assert len(rows) == recipe['data']['counts']['monitor']
    for row in rows:
        assert common.phonemize(row['text']) == row['ipa'], row['record_id']
    identity = {
        'weights_sha256': baseline['sha256'], 'manifest_sha256': manifest_sha,
        'metric': 'IPA_atomic_phone_PER_equal_age_v1', 'precision': 'fp32',
        'device': 'cpu', 'cpu_threads': args.threads,
        'phonetics_sha256': {name: value for name, value in contract['frozen_code'].items()
                            if name.startswith('phonetics/') or name == 'common.py'},
        'eval_budget': recipe['training_configuration']['eval_budget'],
        'evaluator_sha256': common.sha(Path(__file__)),
        'inference_source_sha256': common.sha(root / '01_Project/python/tools/child_orthographic_release/inference.py'),
        'frozen_contract_sha256': common.sha(active / 'contract.json'),
    }
    directory = active / 'reporting/baselines'
    directory.mkdir(parents=True, exist_ok=True)
    result_path = directory / 'monitor.json'
    partial_path = directory / 'monitor.partial.json'
    progress_path = directory / 'progress.json'
    if result_path.exists():
        saved = common.read(result_path)
        assert saved['identity'] == identity and saved['status'] == 'complete'
        print(json.dumps({'status': 'cached', 'macro_per': saved['macro_per']}), flush=True)
        return
    import msvcrt
    with (directory / 'baseline.lock').open('a+b') as lock:
        if lock.tell() == 0:
            lock.write(b'0')
            lock.flush()
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        state = common.read(partial_path) if partial_path.exists() else {
            'identity': identity, 'cursor': 0, 'groups': {}, 'speakers': {},
            'predictions': [], 'elapsed_seconds': 0., 'cer_by_age': {},
        }
        assert state['identity'] == identity
        batches = data.plan(rows, identity['eval_budget'], 32, 917, 'evaluation')
        started = time.perf_counter()
        previous = state['elapsed_seconds']
        initial_cursor = state['cursor']

        def progress(status, **extra):
            done = state['groups'].get('all', {}).get('records', 0)
            elapsed = time.perf_counter() - started
            new_batches = state['cursor'] - initial_cursor
            common.dump(progress_path, {
                'status': status, 'pid': os.getpid(), 'updated': time.strftime('%Y-%m-%d %H:%M:%S'),
                'device': 'cpu', 'cpu_threads': args.threads, 'cuda_visible': False,
                'records': done, 'total_records': len(rows), 'batches': state['cursor'],
                'total_batches': len(batches), 'elapsed_seconds': previous + elapsed,
                'eta_seconds': ((len(batches)-state['cursor']) * elapsed / new_batches) if new_batches else None,
                **extra,
            })

        def save():
            state['elapsed_seconds'] = previous + time.perf_counter() - started
            common.dump(partial_path, state)

        try:
            progress('loading')
            engine = Engine(weights.parent, device='cpu', threads=args.threads)
            assert engine.release['files']['model.pt']['sha256'] == baseline['sha256']
            assert engine.release['files']['vocab.json']['sha256'] == baseline['vocab_sha256']
            engine.load()  # Verifies the complete final-model bundle, including weights.
            with torch.inference_mode():
                for b in range(state['cursor'], len(batches)):
                    if (directory / 'stop.request').exists():
                        save()
                        progress('stopped')
                        return
                    indices = batches[b]
                    batch = data.collate(rows, indices, device='cpu')
                    logits, lengths = runtime.forward(engine.model, engine.head, batch, grad=False, amp=False)
                    assert torch.isfinite(logits).all()
                    predictions = logits.argmax(-1).tolist()
                    for i, ids, width in zip(indices, predictions, lengths.tolist()):
                        row = rows[i]
                        text, _, _ = decode(ids[:width], engine.tokens)
                        phones = common.phonemize(text)
                        keys = ['all', f'age:{row["age"]}', f'dataset:{row["dataset_id"]}',
                                f'age:{row["age"]}/dataset:{row["dataset_id"]}']
                        if row['seconds'] <= 2.5:
                            keys.append('duration:<=2.5')
                        for key in keys:
                            runtime.add_score(state['groups'].setdefault(key, runtime.empty_score()),
                                              row['ipa'], phones, row['seconds'])
                        speaker = state['speakers'].setdefault(row['speaker_key'],
                                                              {**runtime.empty_score(), 'age': row['age']})
                        runtime.add_score(speaker, row['ipa'], phones, row['seconds'])
                        state['predictions'].append({'record_id': row['record_id'], 'age': row['age'],
                            'text': row['text'], 'prediction_text': text,
                            'reference_ipa': row['ipa'], 'prediction_ipa': phones})
                        cer = state['cer_by_age'].setdefault(str(row['age']), {'errors': 0, 'reference': 0})
                        ref, hyp = row['text'].replace(' ', ''), text.replace(' ', '')
                        cer['errors'] += Levenshtein.distance(ref, hyp)
                        cer['reference'] += len(ref)
                    state['cursor'] = b + 1
                    del batch, logits, lengths, predictions
                    progress('running')
                    if (b + 1) % 10 == 0:
                        save()
            state['elapsed_seconds'] = previous + time.perf_counter() - started
            result = runtime.finish_score(state)
            result.update(status='complete', label='Final Huge jamo to frozen IPA rules',
                          scope='same fixed development monitor; not full dev or test',
                          source_receipt=engine.release['source_receipt'])
            old_key = engine.release['source_receipt']['weights_id'][:20]
            old_path = weights.parent.parent.parent / 'main/evaluations' / f'monitor-{old_key}.json'
            if old_path.exists():
                old = common.read(old_path)
                current_cer = sum(v['errors']/v['reference'] for v in state['cer_by_age'].values())/4
                result['original_gpu_cer_check'] = {
                    'source': str(old_path), 'cpu_cer': current_cer, 'original_gpu_cer': old['macro_cer'],
                    'delta_pp': 100*(current_cer-old['macro_cer']),
                    'same_source_manifest': old['identity']['manifest_sha256'] == recipe['data']['source_manifest_hashes']['monitor.jsonl.gz'],
                }
            common.dump(result_path, result)
            progress('complete', macro_per=result['macro_per'], result=str(result_path))
            print(json.dumps({'status': 'complete', 'macro_per': result['macro_per'],
                              'records': len(rows), 'result': str(result_path)}), flush=True)
        except Exception as error:
            # An independent evaluation failure never writes the trainer's failure or pause files.
            progress('failed', error=f'{type(error).__name__}: {error}')
            raise


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--threads', type=int, choices=(1, 2, 3, 4), default=2)
    run(parser.parse_args())
