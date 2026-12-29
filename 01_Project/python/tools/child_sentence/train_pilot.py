"""Train two local, explicitly synthetic pilot judges. No runtime network calls.

Run from the repository root with the existing GPU Python environment.
Models/evaluation receipts are stored under ignored 04_Models_and_Experiments.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from pilot_data import make_data

ROOT = Path(__file__).resolve().parents[4]
DEFAULT = ROOT / '04_Models_and_Experiments/sentence-mode-20261117'
LABELS = {'grammar': ['complete', 'incomplete', 'ill_formed'], 'meaning': ['nonmatch', 'match']}


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def file_receipt(path):
    with path.open('rb') as stream:
        return {'sha256': hashlib.file_digest(stream, 'sha256').hexdigest(), 'bytes': path.stat().st_size}


def encode(tokenizer, rows, task):
    if task == 'meaning':
        batch = tokenizer([r['reference'] for r in rows], [r['text'] for r in rows],
                          padding=True, truncation=False, return_tensors='pt')
    else:
        batch = tokenizer([r['text'] for r in rows], padding=True, truncation=False, return_tensors='pt')
    # KLUE uses a BERT WordPiece tokenizer but RoBERTa has one segment embedding.
    # Pair boundaries are carried by SEP; BERT's segment-1 IDs are invalid here.
    batch.pop('token_type_ids', None)
    return batch


def evaluate(model, tokenizer, rows, task, batch_size, device):
    model.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = encode(tokenizer, rows[start:start + batch_size], task).to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                logits = model(**batch).logits.float()
            probabilities.extend(logits.softmax(-1).cpu().tolist())
    expected = np.array([r['label'] for r in rows])
    probs = np.array(probabilities)
    selected = probs.argmax(-1)
    confusion = [[int(np.sum((expected == i) & (selected == j))) for j in range(len(LABELS[task]))]
                 for i in range(len(LABELS[task]))]
    return {'accuracy': float(np.mean(selected == expected)), 'count': len(rows),
            'confusion': confusion, 'probabilities': probabilities}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch-size', type=int, default=48)
    parser.add_argument('--task', choices=['grammar', 'meaning', 'both'], default='both')
    args = parser.parse_args()
    output = args.root / 'pilot-v1'
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    random.seed(714); np.random.seed(714); torch.manual_seed(714)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = AutoTokenizer.from_pretrained(args.root / 'base', local_files_only=True)
    tokenizer.save_pretrained(output / 'tokenizer')
    datasets = {split: make_data(split) for split in ('train', 'dev', 'test')}
    for split, data in datasets.items():
        save_json(args.root / f'{split}.json', data)
    save_json(args.root / 'data_receipt.json', {
        'source': 'synthetic templates, authored pilot labels; no real child validation',
        'split': 'disjoint object families before paraphrase generation; action templates shared',
        'counts': {split: {t: len(rows) for t, rows in data.items()} for split, data in datasets.items()},
        'seed': 714})
    print(json.dumps({'device': device, 'counts': {k: {t: len(v) for t,v in d.items()} for k,d in datasets.items()}}), flush=True)
    receipt = json.loads((output / 'training.json').read_text(encoding='utf-8')) if (output / 'training.json').exists() else {}
    tasks = LABELS if args.task == 'both' else [args.task]
    for task in tasks:
        started = time.perf_counter()
        model = AutoModelForSequenceClassification.from_pretrained(
            args.root / 'base', local_files_only=True, num_labels=len(LABELS[task]),
            id2label=dict(enumerate(LABELS[task])), label2id={s:i for i,s in enumerate(LABELS[task])},
            attn_implementation='sdpa').to(device)
        # Eagerly tokenize in the main process; no Windows worker subprocesses.
        def collate(rows):
            batch = encode(tokenizer, rows, task)
            if batch['input_ids'].shape[1] > 128:
                raise ValueError('Pilot sample exceeds token contract')
            batch['labels'] = torch.tensor([r['label'] for r in rows])
            return batch
        loader = DataLoader(datasets['train'][task], batch_size=args.batch_size, shuffle=True, collate_fn=collate)
        optim = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=.01)
        total_steps = len(loader) * args.epochs
        warmup = max(1, int(total_steps * .06))
        schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda step:
            min((step + 1) / warmup, max(0, (total_steps - step) / max(1, total_steps - warmup))))
        best_accuracy, epochs = -1., []
        for epoch in range(args.epochs):
            model.train()
            total_loss = 0.
            for step, batch in enumerate(loader):
                optim.zero_grad(set_to_none=True)
                batch = batch.to(device)
                with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device == 'cuda'):
                    loss = model(**batch).loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optim.step(); schedule.step()
                total_loss += float(loss.detach())
                if step % 75 == 0:
                    print(json.dumps({'task': task, 'epoch': epoch + 1, 'step': step,
                                      'steps': len(loader), 'loss': round(total_loss / (step + 1), 4)}), flush=True)
            dev = evaluate(model, tokenizer, datasets['dev'][task], task, args.batch_size, device)
            dev.pop('probabilities')
            epochs.append({'epoch': epoch + 1, 'train_loss': total_loss / len(loader), 'dev': dev})
            print(json.dumps({'task': task, **epochs[-1]}), flush=True)
            if dev['accuracy'] > best_accuracy:
                best_accuracy = dev['accuracy']
                model.save_pretrained(output / task, safe_serialization=True)
        del optim, schedule, model
        if device == 'cuda': torch.cuda.empty_cache()
        model = AutoModelForSequenceClassification.from_pretrained(output / task, local_files_only=True).to(device)
        dev = evaluate(model, tokenizer, datasets['dev'][task], task, args.batch_size, device)
        # Select a pass threshold on dev only; uncertain is a separate, explicit output.
        pass_id = 0 if task == 'grammar' else 1
        expected = np.array([r['label'] for r in datasets['dev'][task]]) == pass_id
        pass_scores = np.array(dev['probabilities'])[:, pass_id]
        thresholds = []
        for threshold in [.6, .65, .7, .75, .8, .85, .9, .93, .95, .97, .99]:
            accepted = pass_scores >= threshold
            far = float(np.mean(accepted[~expected]))
            coverage = float(np.mean(accepted[expected]))
            thresholds.append({'threshold': threshold, 'false_accept_rate': far, 'positive_coverage': coverage})
        eligible = [r for r in thresholds if r['false_accept_rate'] <= .01 and r['positive_coverage'] >= .5]
        chosen = max(eligible, key=lambda r: (r['positive_coverage'], r['threshold'])) if eligible else min(
            thresholds, key=lambda r: (r['false_accept_rate'], -r['positive_coverage']))
        test = evaluate(model, tokenizer, datasets['test'][task], task, args.batch_size, device)
        save_json(args.root / f'{task}-test-predictions.json', [
            {**row, 'probabilities': probs} for row, probs in zip(datasets['test'][task], test.pop('probabilities'))])
        dev.pop('probabilities')
        receipt[task] = {'epochs': epochs, 'dev': dev, 'test': test, 'thresholds': thresholds,
                         'selected': chosen, 'seconds': time.perf_counter() - started}
        save_json(output / 'training.json', receipt)
        print(json.dumps({'task': task, 'test': test, 'selected': chosen, 'seconds': receipt[task]['seconds']}), flush=True)
        del model
        if device == 'cuda': torch.cuda.empty_cache()
    if all((output / task / 'model.safetensors').exists() for task in LABELS):
        manifest = {
            'format': 'local-sentence-judges-v1', 'model_version': 'synthetic-pilot-20261117-v1',
            'policy_id': 'action_instructions_v1', 'provisional': True,
            'validation_scope': 'synthetic held-out object families; real child utterances not validated',
            'base_model': 'klue/roberta-small', 'max_tokens': 128, 'max_characters': 300,
            'labels': LABELS,
            'thresholds': {t: {'pass': receipt[t]['selected']['threshold'], 'reject': .8} for t in LABELS},
            'files': {str(p.relative_to(output)).replace('\\','/'): file_receipt(p)
                for p in output.rglob('*') if p.is_file() and p.name not in ('manifest.json', 'training.json')},
        }
        save_json(output / 'manifest.json', manifest)
        print('Local sentence pilot bundle ready: ' + str(output), flush=True)


if __name__ == '__main__':
    main()
