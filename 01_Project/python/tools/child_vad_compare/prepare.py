"""Reuse the frozen paired corpus and add labelled, controlled inter-word gaps."""
from collections import defaultdict, Counter
from datetime import datetime
import hashlib
import json
import re

import numpy as np
from common import OUT, PREVIOUS, ROOT, RATE, VAD_SETTINGS, old_module, read, sha, write


def main():
    assert not (OUT / 'plan.json').exists(), 'Existing plan is immutable.'
    previous = read(PREVIOUS / 'plan.json')
    assert sha(PREVIOUS / 'inputs.f32') == previous['inputs_sha256']
    qa = old_module()
    entries = {key: dict(value, storage='previous') for key, value in previous['inputs'].items()}
    streams = dict(previous['streams'])
    trials = [dict(row, mode='single') for row in previous['trials']]
    records = list(previous['asr_records'])
    data = np.memmap(PREVIOUS / 'inputs.f32', dtype='<f4', mode='r')
    offset = 0
    synthetic_sources = []

    def wave(row):
        item = entries[row['input_key']]
        return np.array(data[item['offset']:item['offset']+item['samples']], copy=True)

    pairs = []
    for group in ('local_child', 'music'):
        speakers = defaultdict(list)
        for row in sorted(records, key=lambda r: r['record_id']):
            if row.get('group') == group and .15 <= row['seconds'] <= 3.5 and re.fullmatch('[가-힣]{1,6}', row['text']):
                speakers[row['speaker_key']].append(row)
        candidates = []
        for speaker, rows in speakers.items():
            for a, b in zip(rows[::2], rows[1::2]):
                if a['text'] != b['text']:
                    candidates.append((a, b))
        pairs += candidates[:16]
    assert len(pairs) >= 20, len(pairs)
    with (OUT / 'extra-inputs.f32').open('wb') as target:
        def add_input(value):
            nonlocal offset
            blob = np.asarray(value, dtype='<f4').tobytes()
            key = hashlib.sha256(blob).hexdigest()
            if key not in entries:
                entries[key] = {'offset': offset, 'samples': len(value), 'storage': 'extra'}
                target.write(blob)
                offset += len(value)
            return key

        for number, (first, second) in enumerate(pairs):
            a, b = wave(first), wave(second)
            for gap_seconds in (.25, .6):
                count = int(gap_seconds * RATE)
                for kind in ('silence', 'white_noise', 'clicks'):
                    rng = np.random.default_rng(2811 + number * 100 + count)
                    gap = np.zeros(count, dtype=np.float32)
                    if kind == 'white_noise':
                        gap = rng.normal(0, .025, count).astype(np.float32)
                    elif kind == 'clicks':
                        for pos in (count // 4, count // 2, count * 3 // 4):
                            burst = (.35 * np.exp(-np.arange(600)/75) * rng.normal(size=600)).astype(np.float32)
                            end = min(count, pos+600)
                            gap[pos:end] += burst[:end-pos]
                    # Match a real PCM microphone's finite range, including saturated impulses.
                    np.clip(gap, -1., 32767/32768, out=gap)
                    full = np.concatenate([np.zeros(3200, dtype=np.float32), a, gap, b,
                                           np.zeros(3200, dtype=np.float32)])
                    assert len(full) < 10 * RATE
                    assert np.isfinite(full).all() and float(np.abs(full).max()) <= 1.
                    identity = f'interword-{number:02d}-{kind}-{int(gap_seconds*1000)}'
                    record = {'record_id': identity, 'text': first['text']+' '+second['text'],
                              'group': 'interword/' + kind, 'age': 'unknown',
                              'speaker_key': first['speaker_key'], 'input_key': add_input(full),
                              'seconds': len(full)/RATE, 'components': [first['record_id'], second['record_id']],
                              'gap_seconds': gap_seconds, 'gap_start': (3200+len(a))/RATE,
                              'gap_end': (3200+len(a)+count)/RATE, 'targets': [first['text'], second['text']]}
                    assert first['speaker_key'] == second['speaker_key']
                    records.append(record)
                    synthetic_sources.append(record)
                    padded = np.pad(full, (0, 10*RATE-len(full)))
                    frames = []
                    for index in range(1, 21):
                        end = index * 8000
                        chunk = padded[max(0, end-40000):end]
                        chunk = np.pad(chunk, (40000-len(chunk), 0))
                        frames.append({'seconds': index*.5, 'input_key': add_input(chunk),
                                       'voice_fraction': qa.WordGames.voice_fraction(chunk)})
                    streams[identity] = {'metadata': record, 'frames': frames, 'duration': 10, 'synthetic': True}
                    for mode, targets, start in (
                            ('single', [second['text']], record['gap_end']),
                            ('double', record['targets'], record['gap_end'])):
                        trials.append({'id': identity+'/'+mode, 'stream_id': identity,
                                       'mode': mode, 'group': 'interword_'+mode+'/'+kind,
                                       'positive': True, 'targets': targets, 'reference': record['text'],
                                       'record_id': identity, 'target_start': start, 'gap_seconds': gap_seconds})
    plan = dict(previous)
    plan.update(created_at=datetime.now().astimezone().isoformat(), inputs=entries, streams=streams,
                trials=trials, asr_records=records, parent_plan_sha256=sha(PREVIOUS / 'plan.json'),
                extra_inputs_sha256=sha(OUT / 'extra-inputs.f32'), source_hashes_at_parent=previous['source_hashes'],
                vad={'implementation': 'silero-vad 6.3 ONNX CPU, one thread', 'settings': VAD_SETTINGS,
                     'state': 'Reset for each original input window; no audio after this check is consulted.'},
                comparison={'original': 'unchanged audio, always infer',
                            'mute': 'same sample count, zero samples outside padded VAD speech intervals',
                            'concat': 'concatenate identical padded speech intervals, no padding back to 2.5s',
                            'no_speech': 'Both VAD arms skip inference and return empty text',
                            'clock': 'All confirmation/timeout clocks use original recording time',
                            'energy_gate': 'Both VAD arms use energy fraction on the same muted original-length window; concat does not inflate it',
                            'thresholds': 'Web score .85, two confirmations, no threshold tuning'},
                synthetic_pairs=len(pairs), synthetic_records=len(synthetic_sources),
                limits=previous['limits'] + ['VAD is not source separation or denoising of simultaneous speech/noise.',
                    'One predeclared VAD configuration, not a tuned optimum.',
                    'Synthetic inter-word cases reuse same-speaker whole clips; not natural conversations.',
                    'Fixed-window VAD is recomputed; a continuous cached VAD implementation would have different latency.',
                    'Padded speech intervals retain up to 128ms on each side, including some adjacent noise.'])
    plan.pop('source_hashes', None)
    write(OUT / 'plan.json', plan)
    write(OUT / 'synthetic-sources.json', synthetic_sources)
    print(json.dumps({'inputs': len(entries), 'streams': len(streams), 'trials': len(trials),
                      'source_clips': len(previous['asr_records']), 'synthetic_pairs': len(pairs),
                      'synthetic_records': len(synthetic_sources), 'extra_bytes': offset*4}), flush=True)


if __name__ == '__main__':
    main()
