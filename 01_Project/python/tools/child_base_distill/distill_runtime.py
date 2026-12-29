"""Frozen FP32 teacher and the paired student's unchanged CTC learning path."""
from collections import defaultdict
import time

import torch
from transformers import HubertConfig, HubertModel

import common
import data
import runtime
from kd_loss import posterior_loss


class Teacher:
    def __init__(self, recipe, device='cuda'):
        saved_rng = runtime.rng_state()
        bundle = common.ROOT / recipe['teacher']['bundle']
        if common.read(bundle / 'vocab.json') != common.VOCAB:
            raise ValueError('Teacher/student token ID mapping mismatch')
        config = HubertConfig.from_dict(common.read(bundle / 'config.json'))
        config._attn_implementation = 'sdpa'
        config.apply_spec_augment = False
        config.layerdrop = 0
        assert config.feat_extract_norm == 'layer'
        payload = torch.load(bundle / 'model.pt', map_location='cpu', weights_only=True, mmap=True)
        with torch.device('meta'):
            self.model = HubertModel(config)
            self.head = torch.nn.Sequential(torch.nn.Dropout(.1), torch.nn.Linear(config.hidden_size, 69))
        self.model.load_state_dict(payload['model'], strict=True, assign=True)
        self.head.load_state_dict(payload['head'], strict=True, assign=True)
        self.model = self.model.to(device).eval().requires_grad_(False)
        self.head = self.head.to(device).eval().requires_grad_(False)
        runtime.restore_rng(saved_rng)

    @torch.no_grad()
    def forward(self, batch):
        # Extract each waveform without artificial raw-audio padding, including
        # on this layer-normalized teacher. Pad features only, at true boundaries.
        lengths = batch['samples']
        if len(set(lengths)) == 1:
            features = self.model.feature_extractor(batch['input_values'][:, :lengths[0]]).transpose(1, 2)
        else:
            individual = [self.model.feature_extractor(batch['input_values'][i:i+1, :n]).transpose(1, 2)[0]
                          for i, n in enumerate(lengths)]
            features = torch.nn.utils.rnn.pad_sequence(individual, batch_first=True)
        widths = self.model._get_feat_extract_output_lengths(torch.tensor(lengths, device=features.device)).long()
        mask = torch.arange(features.shape[1], device=features.device)[None] < widths[:, None]
        hidden = self.model.feature_projection(features)
        hidden = self.model.encoder(hidden, attention_mask=mask, return_dict=True).last_hidden_state
        logits = self.head(hidden.float())
        if not bool(torch.isfinite(logits).all()):
            raise FloatingPointError('Nonfinite teacher output')
        return logits, widths


def load_student(config, recipe):
    model, head, optimizer = runtime.build(config)
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        payload = torch.load(common.ROOT / recipe['source_model']['path'], map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(payload['model'], strict=True)
    head.load_state_dict(payload['head'], strict=True)
    runtime.seed(config['seed'])
    return model, head, optimizer


def update(model, head, optimizer, rows, group, config, step, teacher=None):
    model.train(); head.train()
    optimizer.zero_grad()
    warm = min(1., (step + 1) / config['warmup_updates'])
    encoder_lr, head_lr = config['encoder_lr'] * warm, config['head_lr'] * warm
    optimizer.set_lr(encoder_lr, head_lr)
    kd_weight = config['kd_weight'] * min(1., (step + 1) / config['kd_warmup_updates']) if teacher is not None else 0.
    count = sum(map(len, group))
    totals = {'ctc': 0., 'kd': 0., 'teacher_seconds': 0.}
    samples = 0
    ages = defaultdict(lambda: {'records': 0, 'seconds': 0.})
    started = time.perf_counter()
    for indices in group:
        batch = data.collate(rows, indices)
        teacher_logits = teacher_lengths = None
        if teacher is not None:
            before = time.perf_counter()
            teacher_logits, teacher_lengths = teacher.forward(batch)
            torch.cuda.synchronize()
            totals['teacher_seconds'] += time.perf_counter() - before
        logits, lengths = runtime.forward(model, head, batch)
        ctc = runtime.ctc_sum(logits, lengths, batch)
        kd = logits.new_zeros(())
        if teacher is not None:
            if not torch.equal(lengths, teacher_lengths):
                raise ValueError('Different teacher/student feature time grids')
            kd = posterior_loss(logits, teacher_logits, lengths, temperature=config['temperature'],
                                pool_frames=config['pool_frames'], foreground_weight=config['foreground_weight'])
        # CTC is computed on CPU for deterministic backward; its gradient is
        # copied to GPU automatically, exactly as in the original Base trainer.
        loss = ctc + kd_weight * kd.cpu()
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite CTC/distillation loss')
        (loss / count).backward()
        totals['ctc'] += float(ctc.detach())
        totals['kd'] += float(kd.detach())
        samples += sum(batch['samples'])
        for i in indices:
            ages[str(rows[i]['age'])]['records'] += 1
            ages[str(rows[i]['age'])]['seconds'] += rows[i]['seconds']
        del batch, logits, lengths, ctc, kd, loss, teacher_logits, teacher_lengths
    parameters = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
    optimizer.step(); optimizer.zero_grad()
    torch.cuda.synchronize()
    return {'loss': (totals['ctc'] + kd_weight * totals['kd']) / count,
            'ctc_loss': totals['ctc'] / count, 'kd_loss': totals['kd'] / count, 'kd_weight': kd_weight,
            'teacher_seconds': totals['teacher_seconds'], 'gradient_norm': float(norm),
            'encoder_lr': encoder_lr, 'head_lr': head_lr, 'records': count,
            'audio_seconds': samples / 16000, 'wall_seconds': time.perf_counter() - started,
            'by_age': dict(ages)}
