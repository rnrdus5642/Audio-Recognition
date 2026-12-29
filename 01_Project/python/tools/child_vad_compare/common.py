"""Isolated VAD comparison; never edits production, training, or source audio."""
from pathlib import Path
import ctypes
from ctypes import wintypes
import hashlib
import importlib.util
import json
import os
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
OUT = ROOT / '04_Models_and_Experiments/hubert-base-vad-compare-20261128'
PREVIOUS = ROOT / '04_Models_and_Experiments/hubert-base-word-qa-20261127'
MODES = ('original', 'mute', 'concat')
RATE = 16000
VAD_SETTINGS = dict(threshold=.5, sampling_rate=RATE, min_speech_duration_ms=64,
                    min_silence_duration_ms=128, speech_pad_ms=128,
                    neg_threshold=.35, return_seconds=False)


def safe(path):
    path = (ROOT / path).resolve()
    if path.drive.upper() != 'C:' or not path.is_relative_to(ROOT):
        raise ValueError(f'Outside C-drive workspace: {path}')
    return path


def read(path):
    return json.loads(safe(path).read_text(encoding='utf-8-sig'))


def sha(path):
    with safe(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = safe(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    tmp.replace(path)


def old_module():
    spec = importlib.util.spec_from_file_location('previous_word_qa', PREVIOUS / 'evaluate.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_hashes():
    files = [Path(__file__).parent / name for name in ('common.py', 'prepare.py', 'evaluate.py')]
    web = ROOT / '01_Project/python/tools/child_orthographic_web'
    files += [web / name for name in ('word_game.py', 'word_matching.py', 'answer_policy.py',
                                     'answer_families.json', 'hangul_input.py', 'shared_answers.py')]
    files += list((ROOT / '01_Project/python/build/g2p/ko').glob('*.py'))
    files += list((ROOT / '01_Project/python/runtime/matching').glob('*.py'))
    files += [ROOT / '01_Project/shared/confusion_matrices/ko_child_v2.json', PREVIOUS / 'evaluate.py']
    return {str(p.relative_to(ROOT)): sha(p) for p in files}


def memory():
    class Counters(ctypes.Structure):
        _fields_ = [('cb', wintypes.DWORD), ('PageFaultCount', wintypes.DWORD)] + [
            (name, ctypes.c_size_t) for name in ('PeakWorkingSetSize', 'WorkingSetSize',
                'QuotaPeakPagedPoolUsage', 'QuotaPagedPoolUsage', 'QuotaPeakNonPagedPoolUsage',
                'QuotaNonPagedPoolUsage', 'PagefileUsage', 'PeakPagefileUsage', 'PrivateUsage')]
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    psapi = ctypes.WinDLL('psapi', use_last_error=True)
    psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
        raise ctypes.WinError(ctypes.get_last_error())
    return {'rss_mib': counters.WorkingSetSize / 2**20,
            'peak_rss_mib': counters.PeakWorkingSetSize / 2**20,
            'private_mib': counters.PrivateUsage / 2**20}


class Vad:
    def __init__(self):
        import torch
        previous_threads = torch.get_num_threads()
        sys.path.insert(0, str(OUT / 'vendor'))
        from silero_vad import load_silero_vad, get_speech_timestamps
        self.timestamps = get_speech_timestamps
        self.model = load_silero_vad(onnx=True)
        # Silero's module import sets torch threads globally; restore the STT setting.
        torch.set_num_threads(previous_threads)
        assert self.model.session.get_providers() == ['CPUExecutionProvider']

    def detect(self, waveform):
        import torch
        started = time.perf_counter()
        intervals = self.timestamps(torch.from_numpy(np.array(waveform, dtype=np.float32, copy=True)),
                                    self.model, **VAD_SETTINGS)
        return intervals, (time.perf_counter() - started) * 1000


def transform(waveform, intervals, mode):
    """Identical retained samples in both arms; only their time coordinates differ."""
    if mode == 'original':
        return np.ascontiguousarray(waveform, dtype=np.float32)
    if not intervals:
        return None
    spans = [(int(span['start']), int(span['end'])) for span in intervals]
    assert all(0 <= a < b <= len(waveform) for a, b in spans)
    assert all(spans[i][1] <= spans[i+1][0] for i in range(len(spans)-1))
    if mode == 'mute':
        result = np.zeros_like(waveform, dtype=np.float32)
        for a, b in spans:
            result[a:b] = waveform[a:b]
    elif mode == 'concat':
        result = np.concatenate([waveform[a:b] for a, b in spans]).astype(np.float32)
    else:
        raise ValueError(mode)
    # HuBERT convolution has a 400-sample receptive field. Do not pad back to 2.5 s.
    if len(result) < 400:
        result = np.pad(result, (0, 400-len(result)))
    return np.ascontiguousarray(result)


def empty_prediction():
    return dict(text='', jamo='', token_ids=[], frames=0, uncomposed_jamo=0, skipped=True)


def stats(values):
    if not values:
        return {'n': 0}
    values = np.asarray(values, dtype=np.float64)
    return {'n': len(values), 'mean': float(values.mean()), 'median': float(np.median(values)),
            'p95': float(np.percentile(values, 95)), 'max': float(values.max()), 'sum': float(values.sum())}
