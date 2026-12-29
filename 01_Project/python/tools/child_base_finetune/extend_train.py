"""Continue the verified 3-epoch checkpoint, with a total cap of eight epochs."""
import argparse
import copy
import gc
import os
from pathlib import Path
import time
import traceback

import torch

from common import WORK, dump, log, sha
import runtime
import train
import extension_policy as policy


class ExtensionTrainer(train.Trainer):
    def monitor_now(self):
        score = self.evaluate('monitor', 'monitor-' + self.state['weights_id'][:20])
        macro = score['macro_cer']
        age3 = score['groups']['age:3']['cer']
        pins = []
        if macro < self.state['best_monitor_macro']:
            self.state['best_monitor_macro'] = macro
            pins.append('candidate_macro')
        if age3 < self.state['best_monitor_age3']:
            self.state['best_monitor_age3'] = age3
            pins.append('candidate_age3')
        if (self.state['early_stopping']['lr_reductions']
                and (self.state['best_late_macro'] is None or macro < self.state['best_late_macro'])):
            self.state['best_late_macro'] = macro
            pins.append('candidate_late')
        action = policy.observe(self.state['early_stopping'], macro, self.equivalents(), self.config)
        self.state.update(pending_monitor=False, last_monitor_joint_update=self.state['joint_updates'])
        if self.equivalents() >= self.config['maximum_equivalents']:
            self.state.update(stage='selection', stop_reason='maximum_epochs')
        elif action['stop']:
            self.state.update(stage='selection', stop_reason=action['reason'])
        log(self.run, 'extension_validation_control', equivalents=self.equivalents(),
            macro_cer=macro, **action, control=copy.deepcopy(self.state['early_stopping']))
        # Pin these weights with the matching optimizer, sampler and RNG.
        self.persist(pins)

    def selection(self):
        control = copy.deepcopy(self.state)
        evaluated, seen = [], set()
        pins = self.manager.pins()
        for label in ('baseline_3epoch', 'candidate_macro', 'candidate_age3', 'candidate_late'):
            if label not in pins or pins[label]['weights_id'] in seen:
                continue
            receipt = pins[label]
            seen.add(receipt['weights_id'])
            payload, _, _ = self.manager.load(receipt)
            self.model.load_state_dict(payload['model'])
            self.head.load_state_dict(payload['head'])
            candidate_epoch = payload['state']['joint_audio_seconds'] / self.train_seconds
            self.state['weights_id'] = receipt['weights_id']
            del payload
            gc.collect()
            key = 'candidate-' + receipt['weights_id'][:20]
            score = self.evaluate('dev', key)
            evaluated.append({'label': label, 'receipt': receipt, 'macro_cer': score['macro_cer'],
                              'age3_cer': score['groups']['age:3']['cer'], 'evaluation_key': key,
                              'model_equivalents': candidate_epoch})
        chosen = min(evaluated, key=lambda item: (item['macro_cer'], item['age3_cer'], item['receipt']['update']))
        dump(self.run / 'selection.json', {'candidates': evaluated, 'selected': chosen,
                                          'stop_reason': control['stop_reason'],
                                          'trained_equivalents': control['joint_audio_seconds'] / self.train_seconds})
        payload, _, _ = self.manager.load(chosen['receipt'])
        self.restore(payload, preserve=control)
        del payload
        gc.collect()
        # Keep completed-training counters even when an older candidate wins.
        self.state.update(stage='test', status='running', selection=chosen, pending_monitor=False,
                          weights_id=chosen['receipt']['weights_id'], selected_model_equivalents=chosen['model_equivalents'])
        self.persist(pins=('final_selected',))

    def final_test(self):
        # Test is evaluated only after all validation-based decisions are frozen.
        score = self.evaluate('test', 'final-test')
        summary = {'maximum_equivalents': self.config['maximum_equivalents'],
                   'trained_equivalents': self.equivalents(),
                   'selected_model_equivalents': self.state['selected_model_equivalents'],
                   'stop_reason': self.state['stop_reason'],
                   'early_stopping': self.state['early_stopping'],
                   'parent_experiment': self.config['parent_experiment'],
                   'test_previously_evaluated_for_3epoch_baseline': True}
        temp = self.run / 'selected-model.pt.tmp'
        with temp.open('wb') as stream:
            torch.save({'model': self.model.state_dict(), 'head': self.head.state_dict(),
                        'contract': self.contract, 'selection': self.state['selection'],
                        'test': score, 'training_summary': summary}, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, self.run / 'selected-model.pt')
        dump(self.run / 'result.json', {'status': 'complete', 'selection': self.state['selection'],
                                       'test': score, 'training_summary': summary,
                                       'model_sha256': sha(self.run / 'selected-model.pt'),
                                       'product_word_acceptance_validated': False})
        self.state.update(stage='complete', status='complete')
        self.persist(pins=('completed',))

    def run_loop(self, stop_after=None):
        if self.state['stage'] not in ('joint', 'selection', 'test', 'complete'):
            raise RuntimeError('The extension must start from the explicit verified fork, not a fresh head')
        while self.state['stage'] != 'complete':
            if (self.run / 'pause.request').exists():
                self.state['status'] = 'paused'
                self.persist()
                return
            self.state['status'] = 'running'
            if self.state['stage'] == 'selection':
                self.selection()
                continue
            if self.state['stage'] == 'test':
                self.final_test()
                continue
            if self.state['pending_monitor'] or self.equivalents() >= self.config['maximum_equivalents']:
                self.monitor_now()
                continue
            self.train_update()
            if (self.equivalents() >= self.config['maximum_equivalents']
                    or self.state['joint_updates'] - self.state['last_monitor_joint_update'] >= self.config['monitor_every']):
                self.state['pending_monitor'] = True
                self.persist()
            elif (self.state['total_updates'] % self.config['checkpoint_every_updates'] == 0
                  or time.monotonic() - self.last_save >= self.config['checkpoint_every_seconds']):
                self.persist()
            if stop_after and self.state['total_updates'] >= stop_after:
                self.state['status'] = 'paused_for_bounded_test'
                self.persist()
                return
        self.progress()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--name', default='main')
    parser.add_argument('--stop-after-updates', type=int)
    args = parser.parse_args()
    if Path(args.name).name != args.name:
        raise ValueError('Run name must be a simple directory name')
    if not args.resume:
        raise ValueError('Create the verified parent fork first, then use --resume')
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(train.configuration()['cuda_allocator_fraction'])
    trainer, run = None, WORK / args.name
    try:
        trainer = ExtensionTrainer(run, resume=True)
        trainer.run_loop(args.stop_after_updates)
    except runtime.PauseRequested:
        if trainer:
            trainer.progress(status='paused', activity='evaluation_cursor_saved')
    except BaseException as exc:
        run.mkdir(parents=True, exist_ok=True)
        dump(run / 'failure.json', {'at': time.strftime('%Y-%m-%d %H:%M:%S'), 'error': str(exc),
                                   'traceback': traceback.format_exc(),
                                   'recovery': 'Resume this unchanged extension from the latest verified checkpoint.'})
        if trainer:
            trainer.progress(status='interrupted_or_failed', error=str(exc))
        raise
    finally:
        if trainer:
            trainer.manager.close()


if __name__ == '__main__':
    main()
