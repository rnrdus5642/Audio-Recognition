"""Verified one-time migration, with actual next-update replay before commit."""
import copy
import gc
import json
import time
import uuid

import torch

import common
import data
import runtime
import train
from checkpoints import Checkpoints, durable_json
from extension_policy import initial_control, learning_rates
from preflight import digest


def main():
    started = time.monotonic()
    config = train.configuration()
    contract = train.contract(config)
    proof = common.read(common.WORK / 'preflight.json')
    assert proof['status'] == 'passed' and proof['contract_id'] == train.fingerprint(contract)
    run = common.WORK / 'main'
    if run.exists():
        raise RuntimeError('Main fork already exists; inspect/resume it instead of overwriting.')
    parent_spec = common.read(common.PLAN)['parent']
    parent = common.ROOT / '04_Models_and_Experiments' / parent_spec['experiment'] / 'main'
    assert parent.resolve().is_relative_to(common.ROOT) and parent.drive.upper() == 'C:'
    assert common.sha(parent / 'contract.json') == parent_spec['contract_sha256']
    parent_contract = common.read(parent / 'contract.json')
    for key in ('manifest_hashes', 'frozen_inputs', 'model_sha256', 'model_config_sha256',
                'preprocessor_sha256', 'optimizer_source', 'software'):
        assert contract[key] == parent_contract[key], key
    for name in ('data.py', 'runtime.py', 'checkpoints.py', 'optim.py', 'base_forward.py'):
        assert contract['code'][name] == parent_contract['code'][name], name
    receipt = parent_spec['receipt']
    path = parent / 'checkpoints' / receipt['file']
    assert path.resolve().parent == (parent / 'checkpoints').resolve()
    assert path.stat().st_size == receipt['bytes'] and common.sha(path) == receipt['sha256']
    payload = torch.load(path, map_location='cpu', weights_only=False)
    assert payload['contract'] == parent_contract
    assert payload['state']['stage'] == 'joint' and payload['state']['head_updates'] == 1000
    assert payload['state']['total_updates'] == receipt['update']
    assert payload['state']['weights_id'] == receipt['weights_id']
    unchanged_keys = ('model', 'head', 'optimizer', 'sampler', 'rng')
    original_digest = digest({key: payload[key] for key in unchanged_keys})
    state = copy.deepcopy(payload['state'])
    state.update(stage='joint', status='ready', lineage='natural-extended', pending_monitor=False,
                 pending_pins=[], decay_start=None, significant_reference=None, plateau=0, regression=0,
                 best_late_macro=None, last_monitor_joint_update=state['joint_updates'],
                 extension_start_joint_update=state['joint_updates'],
                 extension_start_equivalents=parent_spec['completed_equivalents'],
                 early_stopping=initial_control(state['best_monitor_macro']), stop_reason=None,
                 parent_elapsed_seconds=state.get('elapsed_seconds', 0.), elapsed_seconds=0.)
    payload['state'], payload['contract'] = state, contract
    assert original_digest == digest({key: payload[key] for key in unchanged_keys})
    verification = common.WORK / 'verification' / ('fork-' + uuid.uuid4().hex[:10])
    manager = Checkpoints(verification)
    snapshot = manager.save(payload, pin='verified_parent_snapshot')
    del payload
    gc.collect()
    dataset = common.rows('train')
    replay = []
    rates = learning_rates(state, config)
    torch.cuda.init()
    torch.cuda.set_per_process_memory_fraction(config['cuda_allocator_fraction'])
    # Load independently twice: CPU Adam step tensors can alias loaded payloads.
    for attempt in range(2):
        model, head, opt = runtime.build(config)
        saved, _, failures = manager.load(snapshot)
        assert not failures and saved['contract'] == contract
        assert original_digest == digest({key: saved[key] for key in unchanged_keys})
        model.load_state_dict(saved['model'])
        head.load_state_dict(saved['head'])
        opt.load_state_dict(saved['optimizer'])
        sampler = data.Sampler(dataset, config['batch_budget'], config['accumulate'], config['seed'], state=saved['sampler'])
        runtime.restore_rng(saved['rng'])
        del saved
        gc.collect()
        group = sampler.next_group()
        measured = runtime.update(model, head, opt, dataset, group, encoder_lr=rates[0], head_lr=rates[1])
        replay.append({'loss': measured['loss'], 'next_group': group, 'sampler': sampler.snapshot(),
                       'model_optimizer': digest({'model': model.state_dict(), 'head': head.state_dict(), 'optimizer': opt.state_dict()}),
                       'rng': digest(runtime.rng_state())})
        del model, head, opt, sampler
        gc.collect()
        torch.cuda.empty_cache()
    assert replay[0] == replay[1], 'Parent-checkpoint continuation is not deterministic'
    saved, _, failures = manager.load(snapshot)
    assert not failures and original_digest == digest({key: saved[key] for key in unchanged_keys})
    manager.close()
    fork_proof = {'status': 'passed', 'contract_id': train.fingerprint(contract),
                  'parent_checkpoint': receipt, 'original_model_optimizer_sampler_rng_unchanged': True,
                  'next_update_bitwise_equal_after_reload': True, 'replayed_loss': replay[0]['loss'],
                  'first_encoder_lr': rates[0], 'first_head_lr': rates[1],
                  'elapsed_seconds': time.monotonic() - started, 'verification_run': str(verification)}
    common.dump(common.WORK / 'fork-verification.json', fork_proof)
    # Only now create the real run. No training update from verification is used.
    main_manager = Checkpoints(run)
    committed = main_manager.save(saved, pin='baseline_3epoch')
    for label in ('candidate_macro', 'candidate_age3'):
        main_manager.pin(label, committed)
    durable_json(run / 'contract.json', contract)
    durable_json(run / 'recipe.json', common.read(common.PLAN))
    common.dump(run / 'progress.json', {**state, 'completed_equivalents': parent_spec['completed_equivalents'],
        'maximum_equivalents': config['maximum_equivalents'], 'latest_committed': [committed],
        'train_records': len(dataset), 'train_hours': sum(r['seconds'] for r in dataset) / 3600,
        'updated': time.strftime('%Y-%m-%d %H:%M:%S'), 'pid': None})
    common.log(run, 'fork_verified', parent_checkpoint=receipt, committed=committed,
               maximum_equivalents=config['maximum_equivalents'])
    main_manager.close()
    report = json.loads((parent / 'reporting/config.json').read_text(encoding='utf-8-sig'))
    report.update(run_dir=str(run), experiment_name=common.WORK.name, created=time.strftime('%Y-%m-%d %H:%M:%S'))
    common.dump(run / 'reporting/config.json', report)
    print('Parent fork verified and ready for --resume.', flush=True)


if __name__ == '__main__':
    main()
