"""Validation-only learning-rate and stopping policy for the continued Base run."""
import math


def initial_control(baseline_cer):
    return {'reference_cer': baseline_cer, 'bad_monitors': 0,
            'since_lr_reduction': 0, 'lr_factor': 1., 'monitor_count': 0,
            'lr_reductions': 0}


def learning_rates(state, config):
    updates = state['joint_updates'] - state['extension_start_joint_update']
    warm = min(1., max(0., updates) / config['extension_warmup_updates'])
    factor = state['early_stopping']['lr_factor']
    rates = []
    for name in ('encoder', 'head'):
        floor = config[name + '_lr_floor']
        peak = config[name + '_lr']
        rates.append(max(floor, (floor + (peak - floor) * warm) * factor))
    return tuple(rates)


def observe(control, macro_cer, equivalents, config):
    """Mutate only checkpointed control state. CER values are fractions, not %.

    Small improvements accumulate against the last significant reference; the
    best checkpoint itself is retained on ANY improvement by the trainer.
    """
    if not math.isfinite(macro_cer) or macro_cer < 0:
        raise ValueError('Non-finite or negative development CER')
    control['monitor_count'] += 1
    improved = macro_cer <= control['reference_cer'] - config['early_stop_min_delta'] + 1e-12
    reduced = False
    if improved:
        control.update(reference_cer=macro_cer, bad_monitors=0, since_lr_reduction=0)
    else:
        control['bad_monitors'] += 1
        control['since_lr_reduction'] += 1
        if control['since_lr_reduction'] >= config['lr_reduce_patience']:
            floor_factor = config['encoder_lr_floor'] / config['encoder_lr']
            factor = max(floor_factor, control['lr_factor'] * config['lr_reduce_factor'])
            reduced = factor < control['lr_factor']
            control['lr_factor'] = factor
            control['lr_reductions'] += int(reduced)
            control['since_lr_reduction'] = 0
    stop = (equivalents >= config['early_stop_min_equivalents']
            and control['bad_monitors'] >= config['early_stop_patience'])
    return {'significant_improvement': improved, 'learning_rate_reduced': reduced,
            'stop': stop, 'reason': 'validation_plateau' if stop else None}
