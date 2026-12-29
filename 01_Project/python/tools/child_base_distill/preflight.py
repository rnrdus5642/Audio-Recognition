"""Exercise actual xlarge/Base, FP32 teacher, gradients and durable replay."""
import gc
import gzip
import hashlib
import json
import random
import time
import unittest
import uuid

import torch

import common
import data
import runtime
import distill_runtime as kd
from kd_loss import posterior_loss
from checkpoints import Checkpoints
import test_core
import test_distill
import trial


def digest(value):
    output = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            output.update(str((item.dtype, tuple(item.shape))).encode())
            output.update(item.detach().cpu().contiguous().numpy().tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                output.update(repr(key).encode()); visit(item[key])
        elif isinstance(item, (list, tuple)):
            for child in item:
                visit(child)
        else:
            output.update(repr(item).encode())
    visit(value)
    return output.hexdigest()


def verify():
    started = time.monotonic()
    identity = trial.contract()
    recipe = identity['recipe']; config = recipe['training_configuration']
    run = common.WORK / 'verification' / ('gpu-' + uuid.uuid4().hex[:10])
    manager = Checkpoints(run)
    checks = {}
    def record(event, **details):
        common.log(run, event, **details)
        common.dump(common.WORK / 'preflight-progress.json', {'status': 'running', 'event': event, **details})
    record('unit_and_checkpoint_tests')
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromModule(module) for module in (test_core, test_distill))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    assert result.wasSuccessful()
    checks['unit_tests'] = result.testsRun
    dataset = []
    rng = random.Random(1917)
    with gzip.open(common.MANIFESTS / 'train.jsonl.gz', 'rt', encoding='utf-8') as stream:
        for i, line in enumerate(stream):
            row = json.loads(line)
            if len(dataset) < 256:
                dataset.append(row)
            else:
                index = rng.randrange(i + 1)
                if index < 256:
                    dataset[index] = row
    dataset.append(common.read(common.MANIFESTS / 'report.json')['longest']['train'])
    torch.cuda.init(); torch.cuda.set_per_process_memory_fraction(config['cuda_allocator_fraction'])
    record('load_teacher_and_student')
    model, head, optimizer = kd.load_student(config, recipe)
    before_teacher_load = digest(runtime.rng_state())
    teacher = kd.Teacher(recipe)
    assert before_teacher_load == digest(runtime.rng_state())
    checks['teacher_loading_preserves_rng'] = True
    assert sum(p.numel() for p in model.parameters()) + sum(p.numel() for p in head.parameters()) == 94424773
    short = min(range(len(dataset)), key=lambda i: dataset[i]['samples'])
    long = max(range(len(dataset)), key=lambda i: dataset[i]['samples'])
    record('teacher_singleton_and_padding_equivalence')
    pair = data.collate(dataset, [short, long]); alone = data.collate(dataset, [short])
    model.eval(); head.eval()
    with torch.no_grad():
        t_pair, widths = teacher.forward(pair)
        t_alone, _ = teacher.forward(alone)
        t_ref = teacher.head(teacher.model(input_values=alone['input_values'], attention_mask=alone['attention_mask']).last_hidden_state)
        s_pair, s_widths = runtime.forward(model, head, pair, grad=False, amp=False)
    assert torch.equal(widths, s_widths)
    difference = float((t_alone - t_ref).abs().max())
    padded_difference = float((t_pair[0, :widths[0]] - t_alone[0]).abs().max())
    assert torch.allclose(t_alone, t_ref, atol=2e-4, rtol=1e-4), difference
    assert padded_difference < .002, padded_difference
    checks['teacher_reference_max_abs'] = difference
    checks['teacher_padding_max_abs'] = padded_difference
    assert torch.equal(t_alone.argmax(-1), t_ref.argmax(-1))
    # Examine scale and gradient without updating; temperature is not selected on test.
    s_pair = s_pair.detach().requires_grad_()
    loss = posterior_loss(s_pair, t_pair, s_widths, temperature=config['temperature'], pool_frames=config['pool_frames'])
    loss.backward()
    checks['initial_kd_per_utterance'] = float(loss.detach()) / 2
    assert bool(torch.isfinite(s_pair.grad).all()) and bool(s_pair.grad.abs().sum() > 0)
    del pair, alone, t_pair, t_alone, t_ref, s_pair, s_widths, widths, loss
    cnn_hash = digest(model.feature_extractor.state_dict())
    teacher_hash = digest(teacher.model.state_dict())
    original_model_hash = digest(model.state_dict())
    record('longest_training_distillation_backward', seconds=dataset[long]['seconds'])
    checks['longest_training_update'] = kd.update(model, head, optimizer, dataset, [[long]], config, 249, teacher)
    sampler = data.Sampler(dataset, config['batch_budget'], config['accumulate'], config['seed'])
    record('accumulated_distillation_update')
    checks['accumulated_update'] = kd.update(model, head, optimizer, dataset, sampler.next_group(), config, 250, teacher)
    assert cnn_hash == digest(model.feature_extractor.state_dict())
    assert teacher_hash == digest(teacher.model.state_dict())
    assert original_model_hash != digest(model.state_dict())
    assert all(p.grad is None and not p.requires_grad for p in teacher.model.parameters())
    checks['teacher_and_cnn_unchanged'] = True
    receipt = manager.save({'model': model.state_dict(), 'head': head.state_dict(), 'optimizer': optimizer.state_dict(),
        'state': {'stage': 'train', 'total_updates': 2, 'weights_id': 'preflight'},
        'sampler': sampler.snapshot(), 'rng': runtime.rng_state(), 'contract': identity})
    before = digest({'model': model.state_dict(), 'head': head.state_dict(), 'optimizer': optimizer.state_dict()})
    next_group = sampler.next_group()
    record('expected_next_update')
    expected = kd.update(model, head, optimizer, dataset, next_group, config, 251, teacher)
    expected_hash = digest({'model': model.state_dict(), 'head': head.state_dict(), 'optimizer': optimizer.state_dict()})
    expected_rng = digest(runtime.rng_state())
    expected_sampler = sampler.snapshot()
    del model, head, optimizer, teacher, sampler
    gc.collect(); torch.cuda.empty_cache()
    record('fresh_model_resume_replay')
    model, head, optimizer = kd.load_student(config, recipe)
    teacher = kd.Teacher(recipe)
    payload, loaded_receipt, failures = manager.load()
    assert loaded_receipt == receipt and not failures
    model.load_state_dict(payload['model']); head.load_state_dict(payload['head'])
    optimizer.load_state_dict(payload['optimizer'])
    sampler = data.Sampler(dataset, config['batch_budget'], config['accumulate'], config['seed'], state=payload['sampler'])
    runtime.restore_rng(payload['rng'])
    del payload; gc.collect()
    assert before == digest({'model': model.state_dict(), 'head': head.state_dict(), 'optimizer': optimizer.state_dict()})
    replay_group = sampler.next_group()
    assert replay_group == next_group
    actual = kd.update(model, head, optimizer, dataset, replay_group, config, 251, teacher)
    actual_hash = digest({'model': model.state_dict(), 'head': head.state_dict(), 'optimizer': optimizer.state_dict()})
    assert expected_hash == actual_hash, 'Weights/Adam replay must match exactly'
    assert expected['loss'] == actual['loss']
    assert expected_rng == digest(runtime.rng_state())
    assert sampler.snapshot() == expected_sampler
    checks['checkpoint_bytes'] = receipt['bytes']
    checks['resume_next_update_bitwise_equal'] = True
    checks['peak_allocated_gib'] = torch.cuda.max_memory_allocated() / 2**30
    checks['peak_reserved_gib'] = torch.cuda.max_memory_reserved() / 2**30
    checks['replayed_update'] = actual
    proof = {'status': 'passed', 'contract_id': trial.fingerprint(identity), 'checks': checks,
             'run': str(run.relative_to(common.ROOT)), 'elapsed_seconds': time.monotonic() - started}
    common.dump(run / 'result.json', proof)
    common.dump(common.WORK / 'preflight.json', proof)
    common.dump(common.WORK / 'preflight-progress.json', proof)
    manager.close()
    print(json.dumps(proof, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    try:
        verify()
    except BaseException as exc:
        common.dump(common.WORK / 'preflight-progress.json', {'status': 'failed', 'error': str(exc)})
        raise
