"""Run two resumable, bounded arms; select on dev and stop without deployment."""
import argparse
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

import torch

import common
import data
import runtime
import distill_runtime as kd
from checkpoints import Checkpoints, durable_json


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def contract():
    recipe = common.read(common.PLAN)
    report = common.read(common.MANIFESTS / 'report.json')
    assert report['status'] == 'passed'
    for name, expected in report['manifest_hashes'].items():
        assert common.sha(common.MANIFESTS / name) == expected
    for name, expected in report['frozen_input_hashes'].items():
        assert common.sha(common.PREP / name) == expected
    assert common.sha(common.ROOT / recipe['source_model']['path']) == recipe['source_model']['sha256']
    for name, expected in recipe['teacher']['files'].items():
        assert common.sha(common.ROOT / recipe['teacher']['bundle'] / name) == expected
    baseline = recipe['baseline_full_dev']
    assert common.sha(common.ROOT / baseline['path']) == baseline['sha256']
    baseline_score = common.read(common.ROOT / baseline['path'])
    assert baseline_score['identity']['manifest_sha256'] == report['manifest_hashes']['dev.jsonl.gz']
    assert common.read(common.ROOT / recipe['teacher']['bundle'] / 'vocab.json') == common.VOCAB
    import transformers
    import numpy
    return {'recipe': recipe, 'manifest_hashes': report['manifest_hashes'], 'frozen_inputs': report['frozen_input_hashes'],
            'code': {p.name: common.sha(p) for p in sorted(common.CODE.glob('*.py'))},
            'base_config': common.sha(common.ENCODER / 'config.json'),
            'pretrained_base': common.sha(common.ENCODER / 'model.safetensors'),
            'software': {'torch': str(torch.__version__), 'transformers': transformers.__version__, 'numpy': numpy.__version__}}


def save_model(path, model, head, identity, selection):
    temporary = path.with_suffix('.pt.tmp')
    with temporary.open('wb') as stream:
        torch.save({'model': model.state_dict(), 'head': head.state_dict(), 'contract': identity, 'selection': selection}, stream)
        stream.flush(); os.fsync(stream.fileno())
    os.replace(temporary, path)


class Arm:
    def __init__(self, name, identity, train_rows, monitor_rows):
        self.name = name
        self.run = common.WORK / 'main' / name
        self.manager = Checkpoints(self.run)
        self.identity = identity
        self.contract_id = fingerprint(identity)
        self.recipe = identity['recipe']
        self.config = self.recipe['training_configuration']
        self.train, self.monitor = train_rows, monitor_rows
        self.train_seconds = sum(r['seconds'] for r in train_rows)
        self.model, self.head, self.optimizer = kd.load_student(self.config, self.recipe)
        self.teacher = kd.Teacher(self.recipe) if name == 'distilled' else None
        self.sampler = data.Sampler(train_rows, self.config['batch_budget'], self.config['accumulate'], self.config['seed'])
        self.state = {'stage': 'train', 'status': 'running', 'arm': name, 'total_updates': 0,
                      'audio_seconds': 0., 'training_wall_seconds': 0., 'weights_id': self.recipe['source_model']['weights_id'],
                      'pending_monitor': True, 'best_monitor': None, 'initial_monitor': None,
                      'last_monitor_update': -1, 'regressions': 0, 'pending_pins': [], 'elapsed_seconds': 0.}
        self.last_save = time.monotonic()
        self.started = time.monotonic()
        self.elapsed_before = 0.
        if self.manager.committed():
            payload, receipt, failures = self.manager.load()
            if payload['contract'] != identity or payload['state']['arm'] != name:
                raise ValueError('Code, recipe, data or arm changed; resume refused')
            self.model.load_state_dict(payload['model']); self.head.load_state_dict(payload['head'])
            self.optimizer.load_state_dict(payload['optimizer'])
            self.state = copy.deepcopy(payload['state'])
            self.sampler = data.Sampler(train_rows, self.config['batch_budget'], self.config['accumulate'],
                                        self.config['seed'], state=payload['sampler'])
            runtime.restore_rng(payload['rng'])
            self.elapsed_before = self.state['elapsed_seconds']
            for label in self.state.pop('pending_pins', []):
                self.manager.pin(label, receipt)
            del payload; gc.collect()
            common.log(self.run, 'resumed', checkpoint=receipt, failures=failures)
            self.state['status'] = 'running'
        else:
            durable_json(self.run / 'contract.json', identity)
            self.persist(('initial',))

    def payload(self):
        return {'model': self.model.state_dict(), 'head': self.head.state_dict(), 'optimizer': self.optimizer.state_dict(),
                'state': copy.deepcopy(self.state), 'sampler': self.sampler.snapshot(), 'rng': runtime.rng_state(),
                'contract': self.identity}

    def progress(self, **extra):
        progress = {**self.state, 'pid': os.getpid(), 'updated': time.strftime('%Y-%m-%d %H:%M:%S'),
                    'completed_equivalents': self.state['audio_seconds'] / self.train_seconds,
                    'maximum_updates': self.config['max_updates_per_arm'],
                    'elapsed_seconds': self.elapsed_before + time.monotonic() - self.started,
                    'cuda_allocated_gib': torch.cuda.memory_allocated() / 2**30,
                    'cuda_reserved_gib': torch.cuda.memory_reserved() / 2**30, **extra}
        common.dump(self.run / 'progress.json', progress)
        common.dump(common.WORK / 'main/progress.json', {**progress, 'active_arm': self.name,
                    'status': 'running' if progress['status'] == 'complete' else progress['status']})

    def persist(self, pins=()):
        self.state['pending_pins'] = list(pins)
        self.state['elapsed_seconds'] = self.elapsed_before + time.monotonic() - self.started
        start = time.monotonic()
        receipt = self.manager.save(self.payload())
        for label in pins:
            self.manager.pin(label, receipt)
        self.state['pending_pins'] = []
        self.last_save = time.monotonic()
        common.log(self.run, 'checkpoint_committed', update=receipt['update'], file=receipt['file'],
                   seconds=time.monotonic() - start, pins=list(pins))
        self.progress()
        return receipt

    def evaluation_identity(self, split, weights_id):
        return {'weights_id': weights_id, 'manifest_sha256': self.identity['manifest_hashes'][split + '.jsonl.gz'],
                'metric': 'NFC_no_space_CER_equal_age_v1', 'contract': self.contract_id, 'arm': self.name}

    def evaluate(self, rows, split, key, weights_id):
        self.progress(activity='evaluating_' + split)
        score = runtime.evaluate(self.model, self.head, rows, self.run, key,
                                 self.evaluation_identity(split, weights_id), self.config['eval_budget'])
        # Preserve evaluation identity and distinguish arms/monitor from full dev
        # in the shared notification directory. Original result remains intact.
        published = {**score, 'arm': self.name, 'split': split, 'update': self.state['total_updates']}
        common.dump(common.WORK / 'main/evaluations' / (key + '.json'), published)
        common.log(self.run, 'evaluation', split=split, update=self.state['total_updates'], macro_cer=score['macro_cer'])
        return score

    def monitor_now(self):
        step = self.state['total_updates']
        score = self.evaluate(self.monitor, 'monitor', f'monitor-{self.name}-{step:06d}', self.state['weights_id'])
        brief = {'macro_cer': score['macro_cer'], 'age3_cer': score['groups']['age:3']['cer'], 'update': step}
        best = self.state['best_monitor']
        pins = ()
        if best is None or (brief['macro_cer'], brief['age3_cer']) < (best['macro_cer'], best['age3_cer']):
            self.state['best_monitor'] = brief
            pins = ('best_monitor',)
        if step == 0:
            self.state['initial_monitor'] = brief
        baseline = self.state['initial_monitor']['macro_cer']
        regressed = score['macro_cer'] > baseline + self.config['regression_stop_delta']
        self.state['regressions'] = self.state['regressions'] + 1 if regressed else 0
        self.state.update(pending_monitor=False, last_monitor_update=step)
        if score['nonblank_fraction'] < .95 or self.state['regressions'] >= self.config['regression_patience']:
            self.state.update(stage='selection', stop_reason='development_regression')
        elif step >= self.config['max_updates_per_arm']:
            self.state.update(stage='selection', stop_reason='bounded_pilot_complete')
        self.persist(pins)

    def finish(self):
        receipt = self.manager.pins()['best_monitor']
        payload, _, _ = self.manager.load(receipt)
        self.model.load_state_dict(payload['model']); self.head.load_state_dict(payload['head'])
        chosen = {'arm': self.name, 'update': payload['state']['total_updates'],
                  'additional_equivalents': payload['state']['audio_seconds'] / self.train_seconds,
                  'weights_id': payload['state']['weights_id'], 'receipt': receipt}
        del payload; gc.collect()
        # Release the teacher before the large full-dev pass. No teacher or
        # distillation operation is part of evaluation/inference.
        self.teacher = None
        gc.collect(); torch.cuda.empty_cache()
        dev = common.rows('dev')
        score = self.evaluate(dev, 'dev', f'full-dev-{self.name}', chosen['weights_id'])
        chosen.update(macro_cer=score['macro_cer'], age3_cer=score['groups']['age:3']['cer'])
        save_model(self.run / 'selected-model.pt', self.model, self.head, self.identity, chosen)
        common.dump(self.run / 'arm-result.json', {'status': 'complete', 'selected': chosen, 'dev': score,
                    'training': copy.deepcopy(self.state), 'model_sha256': common.sha(self.run / 'selected-model.pt'),
                    'test_evaluated': False, 'deployed': False})
        # Do not persist the selected model with the final optimizer: these may
        # be different updates. The prior selection-stage checkpoint is resumable.
        self.state.update(stage='complete', status='complete')
        self.progress(activity='complete')

    def run_loop(self, stop_after=None):
        while True:
            if (common.WORK / 'main/pause.request').exists():
                self.state['status'] = 'paused'
                self.persist()
                return False
            if self.state['stage'] == 'selection':
                self.finish()
                return True
            if self.state['pending_monitor']:
                self.monitor_now()
                continue
            if stop_after is not None and self.state['total_updates'] >= stop_after:
                self.state['status'] = 'paused_for_bounded_test'
                self.persist()
                return False
            measured = kd.update(self.model, self.head, self.optimizer, self.train,
                                 self.sampler.next_group(), self.config, self.state['total_updates'], self.teacher)
            self.state['total_updates'] += 1
            self.state['audio_seconds'] += measured['audio_seconds']
            self.state['training_wall_seconds'] += measured['wall_seconds']
            self.state['weights_id'] = fingerprint([self.contract_id, self.name, self.state['total_updates'], self.state['audio_seconds']])
            self.state['last_update'] = measured
            step = self.state['total_updates']
            if step % 10 == 0:
                common.log(self.run, 'train_update', update=step, **measured)
                self.progress(activity='training')
            if step % self.config['monitor_every'] == 0 or step >= self.config['max_updates_per_arm']:
                self.state['pending_monitor'] = True
                self.persist()
            elif step % self.config['checkpoint_every_updates'] == 0 or time.monotonic() - self.last_save >= self.config['checkpoint_every_seconds']:
                self.persist()

    def close(self):
        self.manager.close()
        self.teacher = self.model = self.head = self.optimizer = None
        gc.collect(); torch.cuda.empty_cache()


def summarize(identity):
    main = common.WORK / 'main'
    scores = {name: common.read(main / name / 'arm-result.json') for name in ('ctc_control', 'distilled')}
    assert scores['ctc_control']['training']['initial_monitor'] == scores['distilled']['training']['initial_monitor'], 'The two arms did not start from the same evaluated model'
    baseline = common.read(common.ROOT / identity['recipe']['baseline_full_dev']['path'])
    control, distilled = scores['ctc_control']['dev'], scores['distilled']['dev']
    delta_control = (distilled['macro_cer'] - control['macro_cer']) * 100
    delta_initial = (distilled['macro_cer'] - baseline['macro_cer']) * 100
    checks = {'improves_initial_by_0_10pp': delta_initial <= -.10,
              'improves_control_by_0_10pp': delta_control <= -.10,
              'age3_no_more_than_0_50pp_regression': distilled['groups']['age:3']['cer'] <= baseline['groups']['age:3']['cer'] + .005}
    result = {'status': 'complete', 'kind': 'paired_distillation_pilot',
              'contract_id': fingerprint(identity), 'baseline_full_dev': baseline,
              'arms': scores, 'distilled_minus_control_pp': delta_control,
              'distilled_minus_initial_pp': delta_initial, 'exploratory_continuation_checks': checks,
              'supports_larger_experiment': all(checks.values()),
              'test_evaluated': False, 'production_model_changed': False,
              'interpretation': 'One seed and a bounded amount of extra training; no proof of runtime game accuracy or parity with xlarge.'}
    common.dump(main / 'result.json', result)
    common.dump(main / 'progress.json', {'status': 'complete', 'stage': 'complete', 'pid': os.getpid(),
                'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'result': str(main / 'result.json')})
    lines = ['HuBERT Base 지식 증류 비교 실험', '',
             f"기존 Base 전체 개발 검증 CER: {baseline['macro_cer']*100:.4f}%",
             f"CTC 추가 학습 대조군 CER: {control['macro_cer']*100:.4f}%",
             f"지식 증류군 CER: {distilled['macro_cer']*100:.4f}%",
             f'증류군 - 대조군: {delta_control:+.4f}%p', f'증류군 - 기존 Base: {delta_initial:+.4f}%p', '',
             '낮을수록 좋음. 동일 개발 검증 120,653발화. 최종 테스트/게임 정답률은 이번 실험에서 측정하지 않음.',
             '두 군 모두 동일 Base 저장본, 새 AdamW, 같은 샘플 순서/학습률/최대 1,000업데이트.',
             '정답 라벨과 전체 발화 입력을 유지. 증류군만 고정된 대형 모델의 확률 분포를 추가 학습.',
             '모델 구조, 후처리, Unity/웹 배포는 변경하지 않음. 실험 종료 후 자동 추가 학습 없음.']
    (main / 'REPORT.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--stop-after-updates', type=int)
    args = parser.parse_args()
    main_run = common.WORK / 'main'
    owner = Checkpoints(main_run)
    arm = None
    try:
        if (main_run / 'result.json').exists():
            print('The bounded pilot is already complete.', flush=True)
            return
        identity = contract()
        proof = common.read(common.WORK / 'preflight.json')
        if proof.get('status') != 'passed' or proof.get('contract_id') != fingerprint(identity):
            raise RuntimeError('Exact-code, exact-data GPU preflight is required')
        existing = any((main_run / name / 'checkpoints/committed.json').exists()
                       for name in identity['recipe']['training_configuration']['arms'])
        if existing and not args.resume:
            raise RuntimeError('Existing checkpoints: use --resume')
        if (main_run / 'pause.request').exists():
            raise RuntimeError('Remove the pause request explicitly before resuming')
        durable_json(main_run / 'contract.json', identity)
        common.dump(main_run / 'progress.json', {'status': 'running', 'activity': 'loading_manifests', 'pid': os.getpid()})
        config = identity['recipe']['training_configuration']
        torch.cuda.init(); torch.cuda.set_per_process_memory_fraction(config['cuda_allocator_fraction'])
        train_rows, monitor_rows = common.rows('train'), common.rows('monitor')
        for name in config['arms']:
            result_path = main_run / name / 'arm-result.json'
            if result_path.exists():
                saved = common.read(result_path)
                assert saved['status'] == 'complete'
                assert common.read(main_run / name / 'contract.json') == identity
                continue
            arm = Arm(name, identity, train_rows, monitor_rows)
            completed = arm.run_loop(args.stop_after_updates)
            arm.close(); arm = None
            if not completed:
                return
        summarize(identity)
    except runtime.PauseRequested:
        if arm:
            arm.progress(status='paused', activity='evaluation_cursor_saved')
    except BaseException as exc:
        common.dump(main_run / 'failure.json', {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'error': str(exc),
                    'traceback': traceback.format_exc(), 'recovery': 'Resume unchanged code from the last verified checkpoint after diagnosing the error.'})
        common.dump(main_run / 'progress.json', {'status': 'failed', 'pid': os.getpid(), 'error': str(exc)})
        raise
    finally:
        if arm:
            arm.close()
        owner.close()


if __name__ == '__main__':
    main()
