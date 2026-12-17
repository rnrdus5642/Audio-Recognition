"""Target-independent VAD+STT comparison with the same audio clock in all arms."""
from collections import defaultdict
from datetime import datetime
import argparse
import hashlib
import json
import time
from types import SimpleNamespace

import numpy as np
from rapidfuzz.distance import Levenshtein
from common import (OUT, PREVIOUS, MODES, RATE, Vad, old_module, read, sha, write, transform,
                    empty_prediction, source_hashes, stats)


class Inputs:
    def __init__(self, plan):
        self.plan = plan
        self.maps = {'previous': np.memmap(PREVIOUS/'inputs.f32', dtype='<f4', mode='r'),
                     'extra': np.memmap(OUT/'extra-inputs.f32', dtype='<f4', mode='r')}

    def __getitem__(self, key):
        row = self.plan['inputs'][key]
        return self.maps[row['storage']][row['offset']:row['offset']+row['samples']]


def inference():
    plan = read(OUT/'plan.json')
    qa = old_module()
    assert sha(PREVIOUS/'inputs.f32') == plan['inputs_sha256']
    assert sha(OUT/'extra-inputs.f32') == plan['extra_inputs_sha256']
    provenance = {'sources': source_hashes(), 'plan_sha256': sha(OUT/'plan.json'),
                  'vad_provenance_sha256': sha(OUT/'vad-provenance.json')}
    provenance_path = OUT/'run-identity.json'
    if provenance_path.exists():
        assert read(provenance_path) == provenance, 'Experiment source drift'
    else:
        write(provenance_path, provenance)
    model = qa.Recognizer('base')
    checks = model.check_references()
    vad = Vad()
    assert model.torch.get_num_threads() == 2
    write(OUT/'model-identity.json', {'weights_id': model.weights_id, 'checkpoint_sha256': model.checkpoint_sha,
                                   'reference_checks': checks, 'precision': plan['precision']})
    data = Inputs(plan)
    cache = {r['input_key']: r for r in map(json.loads, (PREVIOUS/'base-predictions.jsonl').read_text(encoding='utf-8').splitlines())}
    old_identity = read(PREVIOUS/'base-identity.json')['identity']
    assert old_identity['weights_id'] == model.weights_id and old_identity['checkpoint_sha256'] == model.checkpoint_sha
    # Freshly reproduce cached baseline tokens before reusing the immutable original run.
    for key in list(cache)[::max(1,len(cache)//20)][:20]:
        assert model.predict(data[key])['token_ids'] == cache[key]['token_ids'], key
    done = set()
    destination = OUT/'predictions.jsonl'
    if destination.exists():
        done = {json.loads(line)['input_key'] for line in destination.read_text(encoding='utf-8').splitlines()}
    started = time.perf_counter()
    with destination.open('a', encoding='utf-8') as stream:
        for count, (key, item) in enumerate(plan['inputs'].items(), 1):
            if key in done:
                continue
            wave = data[key]
            intervals, vad_ms = vad.detect(wave)
            row = {'input_key': key, 'original_samples': len(wave), 'intervals': intervals,
                   'kept_samples': sum(s['end']-s['start'] for s in intervals), 'vad_ms': vad_ms, 'variants': {}}
            muted = transform(wave, intervals, 'mute')
            gate_fraction = qa.WordGames.voice_fraction(muted) if muted is not None else 0.
            for mode in MODES:
                t0 = time.perf_counter()
                transformed = transform(wave, intervals, mode)
                transform_ms = (time.perf_counter()-t0)*1000
                key2 = hashlib.sha256(transformed.tobytes()).hexdigest() if transformed is not None else None
                inferred = False
                inference_ms = 0.
                if transformed is None:
                    prediction = empty_prediction()
                elif key2 in cache:
                    prediction = {k:v for k,v in cache[key2].items() if k != 'input_key'}
                else:
                    t0 = time.perf_counter()
                    prediction = model.predict(transformed)
                    inference_ms = (time.perf_counter()-t0)*1000
                    cache[key2] = prediction
                    inferred = True
                row['variants'][mode] = {'prediction': prediction, 'samples': 0 if transformed is None else len(transformed),
                    'input_sha256': key2, 'skipped': transformed is None, 'fresh_inference': inferred,
                    'fresh_inference_ms': inference_ms, 'transform_ms': transform_ms,
                    'voice_fraction': qa.WordGames.voice_fraction(wave) if mode == 'original' else gate_fraction}
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
            if count % 200 == 0:
                stream.flush()
                progress = {'phase': 'VAD and ASR', 'done': count, 'total': len(plan['inputs']),
                            'elapsed_seconds': round(time.perf_counter()-started, 1)}
                write(OUT/'progress.json', progress)
                print(json.dumps(progress), flush=True)
    assert read(provenance_path)['sources'] == source_hashes()
    write(OUT/'inference-complete.json', {'inputs': len(plan['inputs']), 'elapsed_seconds': time.perf_counter()-started})
    print('INFERENCE_COMPLETE', flush=True)


class Replay:
    def __init__(self, qa):
        self.qa = qa
        self.games = qa.WordGames(SimpleNamespace(ready=True), lambda _wave:self.prediction, lambda _state,_frame:{})
        self.games.voice_fraction = lambda _wave:self.fraction
        self.wave = np.zeros(40000, dtype=np.float32)
        original = self.games.score_candidates
        self.cache = {}
        def score(text, candidates, fraction):
            key = (text, tuple(word for word, _ in candidates), fraction >= .04)
            if key not in self.cache:
                self.cache[key] = original(text, candidates, fraction)
            return self.cache[key]
        self.games.score_candidates = score

    def run(self, trial, frames, predictions, mode):
        session = self.games.start(self.qa.StartWordGame(mode=trial['mode'], targets=trial['targets'],
                                                       threshold=.85, consecutive=2))['session_id']
        trace = []
        for index, frame in enumerate(frames, 1):
            value = predictions[frame['input_key']]['variants'][mode]
            self.prediction, self.fraction = value['prediction'], value['voice_fraction']
            result = self.games.frame(session, index, frame['seconds'], self.wave, b'vad-paired-replay', RATE)
            trace.append({'seconds': frame['seconds'], 'text': self.prediction['text'],
                          'voice_fraction': self.fraction, 'skipped': value['skipped'],
                          'state': result['state']})
            if result['state'] == 'accepted':
                break
        else:
            result = self.games.finish(session, 'stopped')
        accepted = result['state'] == 'accepted'
        premature = accepted and result['elapsed_seconds'] <= trial.get('target_start', 0)
        state = self.games.get(session)
        best = state['best']
        outcome = {'accepted': accepted, 'premature': premature, 'valid_accept': accepted and not premature,
                   'matched_target': result['matched_target'], 'seconds': result['elapsed_seconds'],
                   'text': result['prediction']['text'], 'best_text': best['prediction']['text'],
                   'best_similarity': best['similarity'], 'trace': trace}
        self.games.sessions.pop(session)
        return outcome


def summarize(rows):
    result = {}
    for group in sorted({r['group'] for r in rows}):
        selected = [r for r in rows if r['group'] == group]
        result[group] = group_summary(selected)
    return result


def group_summary(selected):
    item = {'trials': len(selected), 'streams': len({r['stream_id'] for r in selected}), 'variants': {}}
    common = [r for r in selected if all(r[m]['valid_accept'] for m in MODES)]
    for mode in MODES:
        accepted = sum(r[mode]['valid_accept'] for r in selected)
        item['variants'][mode] = {'accepted': accepted, 'rate': accepted/len(selected),
            'premature': sum(r[mode]['premature'] for r in selected),
            'accepted_seconds': stats([r[mode]['seconds'] for r in selected if r[mode]['valid_accept']]),
            'common_accepted_seconds': stats([r[mode]['seconds'] for r in common]),
            'gained_vs_original': sum(r[mode]['valid_accept'] and not r['original']['valid_accept'] for r in selected),
            'lost_vs_original': sum(not r[mode]['valid_accept'] and r['original']['valid_accept'] for r in selected)}
    return item


def score():
    plan = read(OUT/'plan.json')
    assert read(OUT/'run-identity.json')['sources'] == source_hashes()
    assert read(OUT/'inference-complete.json')['inputs'] == len(plan['inputs'])
    predictions = {r['input_key']:r for r in map(json.loads,(OUT/'predictions.jsonl').read_text(encoding='utf-8').splitlines())}
    assert set(predictions) == set(plan['inputs'])
    qa = old_module()
    asr = []
    for record in plan['asr_records']:
        row = dict(record)
        ref = qa.norm(row['text'])
        source = predictions[row['input_key']]
        row['vad_intervals'] = source['intervals']
        row['kept_fraction'] = source['kept_samples'] / source['original_samples']
        row['variants'] = {}
        for mode in MODES:
            value = source['variants'][mode]
            prediction = value['prediction']
            hyp = qa.norm(prediction['text'])
            row['variants'][mode] = {'text': prediction['text'], 'exact': ref == hyp,
                'errors': Levenshtein.distance(ref, hyp), 'reference_characters': len(ref),
                'uncomposed_jamo': prediction['uncomposed_jamo'], 'skipped': value['skipped']}
        asr.append(row)
    write(OUT/'asr-comparison.json', asr)
    replay = Replay(qa)
    decisions = []
    with (OUT/'trials.jsonl').open('w', encoding='utf-8') as stream:
        for trial in plan['trials']:
            frames = plan['streams'][trial['stream_id']]['frames']
            row = {**trial, **{mode:replay.run(trial, frames, predictions, mode) for mode in MODES}}
            stream.write(json.dumps(row, ensure_ascii=False)+'\n')
            decisions.append({**trial, **{mode:{k:v for k,v in row[mode].items() if k != 'trace'} for mode in MODES}})
            if len(decisions) % 300 == 0:
                stream.flush()
                print(json.dumps({'phase': 'score', 'done': len(decisions), 'total': len(plan['trials'])}), flush=True)
    aggregates = {'local_129': group_summary([r for r in decisions if r['group'] in ('local_child','music')]),
                  'interword_single': group_summary([r for r in decisions if r['group'].startswith('interword_single/')]),
                  'interword_double': group_summary([r for r in decisions if r['group'].startswith('interword_double/')])}
    summary = {'groups': summarize(decisions), 'aggregates': aggregates, 'asr_groups': {}, 'limits': plan['limits']}
    for group in sorted({r.get('group','distractor') for r in asr}):
        selected = [r for r in asr if r.get('group','distractor') == group]
        summary['asr_groups'][group] = {'clips': len(selected), 'variants': {mode:{
            'exact': sum(r['variants'][mode]['exact'] for r in selected),
            'cer': sum(r['variants'][mode]['errors'] for r in selected)/sum(r['variants'][mode]['reference_characters'] for r in selected),
            'no_speech': sum(r['variants'][mode]['skipped'] for r in selected)} for mode in MODES}}
    window_uses = [predictions[f['input_key']] for stream in plan['streams'].values() for f in stream['frames']]
    summary['windows'] = {'count': len(window_uses), 'no_speech': sum(not r['intervals'] for r in window_uses),
        'original_seconds': sum(r['original_samples']/RATE for r in window_uses),
        'kept_seconds': sum(r['kept_samples']/RATE for r in window_uses),
        'vad_ms_unique': stats([r['vad_ms'] for r in predictions.values()]),
        'note': 'All scheduled windows including after game acceptance; benchmark samples separately stratified.'}
    write(OUT/'summary.json', summary)
    write(OUT/'decisions.json', decisions)
    write(OUT/'review-cases.json', {
        'recognition_regressions': [r for r in asr if r['variants']['original']['exact'] and any(not r['variants'][m]['exact'] for m in ('mute','concat'))],
        'recognition_improvements': [r for r in asr if not r['variants']['original']['exact'] and any(r['variants'][m]['exact'] for m in ('mute','concat'))],
        'no_speech_on_labelled_audio': [r for r in asr if not r['vad_intervals']],
        'decision_regressions': [r for r in decisions if r['positive'] and r['original']['valid_accept'] and any(not r[m]['valid_accept'] for m in ('mute','concat'))],
        'false_accepts': [r for r in decisions if not r['positive'] and any(r[m]['accepted'] for m in MODES)]})
    print(json.dumps({'phase':'SCORE_COMPLETE', 'aggregates': aggregates}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('phase', choices=['infer','score'])
    args = parser.parse_args()
    (inference if args.phase == 'infer' else score)()
