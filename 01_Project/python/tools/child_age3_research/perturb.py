"""Deterministic in-memory rate perturbation. Only train/age 3 can change."""
from functools import lru_cache

import numpy as np


RATES = (100, 94, 106)
AUGMENTED = ('speed', 'speed10')


def rate(row, epoch, arm):
    if arm not in AUGMENTED or row['age'] != 3 or row['split'] != 'train':
        return 100
    offset = int(row['audio_sha256'][:8], 16) % len(RATES)
    return RATES[(offset + epoch) % len(RATES)]


def output_size(samples, speed):
    return (samples * 100 + speed - 1) // speed


@lru_cache(maxsize=2)
def filters(speed):
    """32-tap windowed sinc, reduced cutoff for downsampling, 100 fractional phases."""
    assert speed in (94, 106)
    delta = np.arange(-15, 17)[None, :] - np.arange(100)[:, None] / 100
    cutoff = .97 * min(1., 100 / speed)
    kernel = np.sinc(delta * cutoff) * (.5 + .5 * np.cos(np.pi * delta / 16))
    return (kernel / kernel.sum(1, keepdims=True)).astype(np.float32)


def resample(samples, speed):
    if speed == 100:
        return samples
    assert samples.ndim == 1 and samples.dtype == np.float32
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(samples, (15, 16)), 32)
    result = np.empty(output_size(len(samples), speed), np.float32)
    bank = filters(speed)
    for start in range(0, len(result), 8192):
        block = result[start:start + 8192]
        base, phase = np.divmod(np.arange(start, start + len(block)) * speed, 100)
        np.einsum('ij,ij->i', windows[base], bank[phase], out=block)
    if not np.isfinite(result).all():
        raise ValueError('Non-finite audio')
    return result


def train_batch(rows, indices, epoch, arm):
    import torch
    from data import collate
    from common import frames, ctc_width

    speeds = [rate(rows[i], epoch, arm) for i in indices]
    if all(s == 100 for s in speeds):
        return collate(rows, indices)
    batch = collate(rows, indices, device='cpu')
    # Keep the source lengths for the inherited learning rate / sample clock.
    # Only the actual, possibly longer mask is used by the encoder and CTC.
    sizes = [output_size(n, s) for n, s in zip(batch['samples'], speeds)]
    values = np.zeros((len(sizes), max(sizes)), dtype=np.float32)
    mask = np.zeros_like(values, dtype=np.int64)
    for b, (i, speed, n) in enumerate(zip(indices, speeds, sizes)):
        assert frames(n) >= ctc_width(rows[i]['label_ids'])
        original = batch['input_values'][b, :batch['samples'][b]].numpy()
        values[b, :n] = resample(original, speed)
        mask[b, :n] = 1
    batch.update(input_values=torch.from_numpy(values).cuda(),
                 attention_mask=torch.from_numpy(mask).cuda(), targets=batch['targets'].cuda())
    return batch
