"""Boundary/recovery tests for long-run stopping and learning-rate control."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import extension_policy as policy
from extend_train import ExtensionTrainer
from train import configuration


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.config = configuration()

    def test_plateau_reduces_lr_before_sixth_evaluation_stops(self):
        control = policy.initial_control(.125)
        actions = [policy.observe(control, .125, 4.2, self.config) for _ in range(6)]
        self.assertFalse(any(action['stop'] for action in actions[:5]))
        self.assertTrue(actions[2]['learning_rate_reduced'])
        self.assertTrue(actions[5]['stop'])
        self.assertEqual(control['lr_factor'], .25)

    def test_small_improvements_accumulate_and_reset_patience(self):
        control = policy.initial_control(.125)
        for score in (.1247, .1244, .1241):
            self.assertFalse(policy.observe(control, score, 4.1, self.config)['significant_improvement'])
        action = policy.observe(control, .124, 4.2, self.config)
        self.assertTrue(action['significant_improvement'])
        self.assertEqual(control['bad_monitors'], 0)
        self.assertEqual(control['since_lr_reduction'], 0)

    def test_at_least_four_total_epochs_before_plateau_stop(self):
        control = policy.initial_control(.125)
        for _ in range(9):
            self.assertFalse(policy.observe(control, .14, 3.99, self.config)['stop'])
        self.assertTrue(policy.observe(control, .14, 4., self.config)['stop'])

    def test_learning_rate_rewarms_from_final_floor_and_is_bounded(self):
        state = {'joint_updates': 24184, 'extension_start_joint_update': 24184,
                 'early_stopping': policy.initial_control(.125)}
        self.assertEqual(policy.learning_rates(state, self.config), (1e-6, 5e-6))
        state['joint_updates'] += 200
        rates = policy.learning_rates(state, self.config)
        self.assertAlmostEqual(rates[0], 1e-5)
        self.assertAlmostEqual(rates[1], 5e-5)
        state['early_stopping']['lr_factor'] = .5
        self.assertAlmostEqual(policy.learning_rates(state, self.config)[0], 5e-6)
        state['early_stopping']['lr_factor'] = .0001
        self.assertEqual(policy.learning_rates(state, self.config), (1e-6, 5e-6))

    def test_resume_retains_patience_lr_and_subthreshold_reference(self):
        first = policy.initial_control(.125)
        for score in (.1249, .1248, .1247):
            policy.observe(first, score, 4.1, self.config)
        resumed = json.loads(json.dumps(first))
        for score in (.1246, .1245, .1244):
            self.assertEqual(policy.observe(first, score, 4.2, self.config),
                             policy.observe(resumed, score, 4.2, self.config))
        self.assertEqual(first, resumed)
        self.assertEqual(resumed['bad_monitors'], 6)

    def test_invalid_score_cannot_advance_controller(self):
        control = policy.initial_control(.125)
        before = copy.deepcopy(control)
        for score in (float('nan'), float('inf'), -.01):
            with self.assertRaises(ValueError):
                policy.observe(control, score, 4.1, self.config)
        self.assertEqual(control, before)


class LoopProbe(ExtensionTrainer):
    """Exercise the real loop and monitor controller without a GPU or dataset."""
    def __init__(self, run, epochs, score=.125):
        self.run = Path(run)
        self.config = configuration()
        self.train_seconds = 100.
        self.state = {'stage': 'joint', 'status': 'running', 'joint_audio_seconds': epochs * 100,
                      'joint_updates': 50000, 'total_updates': 51000, 'pending_monitor': False,
                      'last_monitor_joint_update': 50000, 'weights_id': 'test',
                      'early_stopping': policy.initial_control(.125),
                      'best_monitor_macro': .125, 'best_monitor_age3': .2,
                      'best_late_macro': None, 'stop_reason': None}
        self.last_save = float('inf')
        self.score, self.updates, self.evaluations, self.selected = score, 0, 0, 0

    def train_update(self):
        self.updates += 1
        self.state['total_updates'] += 1
        self.state['joint_updates'] += 1
        self.state['joint_audio_seconds'] += .02

    def evaluate(self, split, key):
        self.evaluations += 1
        return {'macro_cer': self.score, 'groups': {'age:3': {'cer': .2}}}

    def persist(self, pins=()):
        self.saved = copy.deepcopy(self.state)

    def progress(self, **extra):
        pass

    def selection(self):
        self.selected += 1
        self.state['stage'] = 'complete'


class LoopTests(unittest.TestCase):
    def test_eight_epoch_cap_finishes_current_update_then_selects(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = LoopProbe(directory, 7.9999)
            trainer.run_loop()
            self.assertEqual(trainer.updates, 1)
            self.assertEqual(trainer.evaluations, 1)
            self.assertEqual(trainer.selected, 1)
            self.assertEqual(trainer.state['stop_reason'], 'maximum_epochs')

    def test_pending_sixth_plateau_stops_without_extra_update(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = LoopProbe(directory, 4.1)
            trainer.state['pending_monitor'] = True
            trainer.state['early_stopping']['bad_monitors'] = 5
            trainer.run_loop()
            self.assertEqual(trainer.updates, 0)
            self.assertEqual(trainer.selected, 1)
            self.assertEqual(trainer.state['stop_reason'], 'validation_plateau')

    def test_pause_saves_controller_without_training(self):
        with tempfile.TemporaryDirectory() as directory:
            trainer = LoopProbe(directory, 3.8)
            trainer.state['early_stopping'].update(bad_monitors=3, lr_factor=.5)
            (Path(directory) / 'pause.request').touch()
            trainer.run_loop()
            self.assertEqual(trainer.updates, 0)
            self.assertEqual(trainer.saved['status'], 'paused')
            self.assertEqual(trainer.saved['early_stopping']['bad_monitors'], 3)
            self.assertEqual(trainer.saved['early_stopping']['lr_factor'], .5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
