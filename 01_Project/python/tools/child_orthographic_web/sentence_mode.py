"""Independent local sentence and reference/utterance judges.

Weights must be explicitly prepared by child_sentence/train_pilot.py. No online
model download, remote inference, synonym lexicon, or heuristic pass fallback.
"""
import hashlib
import json
import logging
from pathlib import Path
import threading
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_SENTENCE_BUNDLE = ROOT / '04_Models_and_Experiments/sentence-mode-20261117/pilot-v1'


def normalize(text):
    return ' '.join(unicodedata.normalize('NFC', text).split())


class SentenceJudges:
    def __init__(self, bundle=DEFAULT_SENTENCE_BUNDLE, device='cpu'):
        self.bundle = Path(bundle).resolve()
        self.device = device
        self.ready = self.loading = self.busy = False
        self.error = None
        self.manifest = None
        self.lock = threading.Lock()
        self.load_lock = threading.Lock()

    def start_loading(self):
        with self.load_lock:
            if self.ready or self.loading or self.error or not (self.bundle / 'manifest.json').is_file():
                return
            self.loading = True
            threading.Thread(target=self._load_background, daemon=True).start()

    def _load_background(self):
        try:
            self.load()
        except Exception:
            logging.exception('Sentence model load failed')
        finally:
            self.loading = False

    def load(self):
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
            manifest = json.loads((self.bundle / 'manifest.json').read_text(encoding='utf-8'))
            if manifest['format'] != 'local-sentence-judges-v1':
                raise ValueError('Unsupported sentence bundle')
            if manifest['labels'] != {'grammar': ['complete', 'incomplete', 'ill_formed'],
                                      'meaning': ['nonmatch', 'match']}:
                raise ValueError('Unsupported sentence label contract')
            for name, expected in manifest['files'].items():
                path = (self.bundle / name).resolve()
                if not path.is_relative_to(self.bundle) or not path.is_file() or path.stat().st_size != expected['bytes']:
                    raise ValueError('Sentence bundle integrity failure')
                with path.open('rb') as stream:
                    if hashlib.file_digest(stream, 'sha256').hexdigest() != expected['sha256']:
                        raise ValueError('Sentence bundle checksum failure')
            self.tokenizer = AutoTokenizer.from_pretrained(self.bundle / 'tokenizer', local_files_only=True)
            self.models = {task: AutoModelForSequenceClassification.from_pretrained(
                self.bundle / task, local_files_only=True).to(self.device).eval().requires_grad_(False)
                for task in ('grammar', 'meaning')}
            self.manifest = manifest
            self.ready = True
        except Exception:
            self.error = '문장 판정 모델을 불러오지 못했습니다. 서버 기록을 확인해 주세요.'
            raise

    def status(self):
        return {'ready': self.ready, 'loading': self.loading, 'busy': self.busy, 'error': self.error,
                'available': (self.bundle / 'manifest.json').is_file(), 'device': self.device,
                'max_seconds': 15, 'max_characters': 300,
                'model_version': self.manifest['model_version'] if self.manifest else None,
                'provisional': True,
                'note': '짧은 동작 문장용 초기 시험 모델입니다. 실제 아동 발화 정확도는 아직 검증하지 않았습니다.'}

    def judge(self, reference, utterance, truncated=False):
        import torch
        if not self.ready:
            raise RuntimeError('문장 판정 모델을 준비하고 있습니다.')
        reference, utterance = normalize(reference), normalize(utterance)
        if not reference or len(reference) > 300 or len(utterance) > 300:
            raise ValueError('정답 문장과 인식 문장은 300자 이내로 입력해 주세요.')
        if not self.lock.acquire(blocking=False):
            raise BlockingIOError('다른 문장을 판정 중입니다. 잠시 후 다시 시도해 주세요.')
        self.busy = True
        started = time.perf_counter()
        result = {'reference': reference, 'utterance': utterance, 'provisional': True,
                  'model_version': self.manifest['model_version'], 'policy_id': self.manifest['policy_id'],
                  'threshold_set_id': self.manifest['model_version'] + ':dev',
                  'input': {'status': 'valid', 'truncated': truncated},
                  'grammar': {'label': None, 'decision': 'not_evaluated', 'score': None},
                  'meaning': {'label': None, 'decision': 'not_evaluated', 'score': None},
                  'reason_codes': []}
        try:
            if not utterance:
                result.update(decision='no_speech', feedback='말소리를 확인하지 못했습니다. 다시 말해 주세요.')
                result['input']['status'] = 'empty'
                result['reason_codes'] = ['no_speech']
                return result
            if any(0x1100 <= ord(ch) <= 0x11ff for ch in utterance):
                result.update(decision='uncertain', feedback='인식된 글자가 불완전합니다. 다시 말해 주세요.')
                result['input']['status'] = 'uncomposed_text'
                result['reason_codes'] = ['uncomposed_text']
                return result
            encoded = {
                'grammar': self.tokenizer(utterance, return_tensors='pt', truncation=False),
                'meaning': self.tokenizer(reference, utterance, return_tensors='pt', truncation=False)}
            for batch in encoded.values():
                batch.pop('token_type_ids', None)
            lengths = {task: batch['input_ids'].shape[1] for task, batch in encoded.items()}
            result['input']['token_length'] = lengths
            if max(lengths.values()) > self.manifest['max_tokens']:
                result.update(decision='uncertain', feedback='문장이 너무 깁니다. 짧은 문장으로 나누어 말해 주세요.')
                result['input']['status'] = 'too_long'
                result['reason_codes'] = ['token_limit']
                return result
            with torch.inference_mode():
                for task, batch in encoded.items():
                    with torch.autocast('cuda', dtype=torch.bfloat16, enabled=self.device == 'cuda'):
                        logits = self.models[task](**batch.to(self.device)).logits.float()
                    if not torch.isfinite(logits).all():
                        raise RuntimeError('Non-finite sentence model output')
                    probabilities = logits.softmax(-1)[0].cpu().tolist()
                    labels = self.manifest['labels'][task]
                    selected = max(range(len(probabilities)), key=probabilities.__getitem__)
                    pass_id = 0 if task == 'grammar' else 1
                    threshold = self.manifest['thresholds'][task]
                    if probabilities[pass_id] >= threshold['pass']:
                        decision = 'pass' if task == 'grammar' else 'match'
                    elif selected != pass_id and probabilities[selected] >= threshold['reject']:
                        decision = 'fail' if task == 'grammar' else 'nonmatch'
                    else:
                        decision = 'uncertain'
                    result[task] = {'label': labels[selected], 'decision': decision,
                                    'score': probabilities[pass_id], 'scores': dict(zip(labels, probabilities)),
                                    'threshold': threshold['pass']}
            grammar, meaning = result['grammar'], result['meaning']
            if truncated:
                result.update(decision='uncertain', feedback='녹음이 끝까지 완료되지 않았습니다. 다시 녹음해 주세요.')
                result['input']['status'] = 'truncated'
                result['reason_codes'] = ['truncated_audio']
            elif grammar['decision'] == 'pass' and meaning['decision'] == 'match':
                result.update(decision='correct', feedback='문장이 완성되었고 정답의 의미와 맞습니다.')
            elif 'uncertain' in (grammar['decision'], meaning['decision']):
                result.update(decision='uncertain', feedback='판정이 확실하지 않습니다. 인식 문장을 확인하고 다시 말해 주세요.')
                result['reason_codes'] = ['model_uncertain']
            else:
                result['decision'] = 'retry'
                if grammar['decision'] == 'fail':
                    result['reason_codes'].append('sentence_incomplete' if grammar['label'] == 'incomplete' else 'sentence_structure')
                if meaning['decision'] == 'nonmatch':
                    result['reason_codes'].append('meaning_difference')
                result['feedback'] = ('인식된 문장이 완성되지 않은 것으로 보입니다. 끝까지 다시 말해 주세요.'
                                      if grammar['label'] == 'incomplete' and grammar['decision'] == 'fail'
                                      else '인식 문장과 정답을 확인하고 다시 말해 주세요.')
            return result
        finally:
            result['inference_seconds'] = time.perf_counter() - started
            self.busy = False
            self.lock.release()
