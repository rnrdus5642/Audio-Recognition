"""Freeze a bounded, paired CTC/knowledge-distillation experiment on C:."""
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[4]
SOURCE = Path(__file__).resolve().parent
PARENT = ROOT / '04_Models_and_Experiments/hubert-base-jamo-extended-20261126'
WORK = ROOT / '04_Models_and_Experiments/hubert-base-distill-20261127'
TEACHER = ROOT / '04_Models_and_Experiments/orthographic-jamo-20261027/releases/epoch3-final-web-20261031'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def main():
    if ROOT.drive.upper() != 'C:' or not WORK.is_relative_to(ROOT):
        raise ValueError('C-drive project only')
    code = WORK / 'code'
    if code.exists():
        raise RuntimeError('Frozen code exists; never overwrite a running/resumable trial')
    student = PARENT / 'main/selected-model.pt'
    assert sha(student) == 'a4e2f9f81c4bbd3d7de4525acd768f2587c42a48538eae9c433b169289d3a7a4'
    assert sha(TEACHER / 'model.pt') == 'dfb082b533bd93bcd64913cf41e953fa0657a7b05cbb13118964fa0efde12982'
    code.mkdir(parents=True)
    provenance = {}
    for name in ('common.py', 'data.py', 'runtime.py', 'base_forward.py', 'optim.py', 'checkpoints.py', 'test_core.py'):
        original = PARENT / 'code' / name
        shutil.copyfile(original, code / name)
        provenance[str(original.relative_to(ROOT))] = sha(original)
    path = code / 'common.py'
    text = path.read_text(encoding='utf-8')
    text = text.replace('hubert-base-jamo-extended-20261126', WORK.name)
    path.write_text(text, encoding='utf-8', newline='\n')
    # The original evaluator already supports durable evaluation cursors. Also
    # observe the orchestration-level pause marker during either experiment arm.
    path = code / 'runtime.py'
    text = path.read_text(encoding='utf-8')
    text = text.replace('from common import CODE, ENCODER,', 'from common import CODE, WORK, ENCODER,')
    needle = "if (run/'pause.request').exists():"
    assert text.count(needle) == 1
    text = text.replace(needle, "if (run/'pause.request').exists() or (WORK/'main/pause.request').exists():")
    path.write_text(text, encoding='utf-8', newline='\n')
    watch_source = ROOT / '01_Project/python/tools/child_training_watch/watch.py'
    shutil.copyfile(watch_source, code / 'base_watch.py')
    provenance[str(watch_source.relative_to(ROOT))] = sha(watch_source)
    for path in SOURCE.glob('*.py'):
        if path.name == 'prepare.py':
            continue
        shutil.copyfile(path, code / path.name)
        provenance[str(path.relative_to(ROOT))] = sha(path)
    baseline_selection = read(PARENT / 'main/selection.json')['selected']
    baseline_eval = PARENT / 'main/evaluations' / (baseline_selection['evaluation_key'] + '.json')
    recipe = {
        'version': 'hubert-base-distill-pilot-20261127-v1',
        'purpose': 'Paired pilot: does a frozen child HuBERT xlarge teacher improve the already trained Base?',
        'source_model': {'path': str(student.relative_to(ROOT)), 'sha256': sha(student),
                         'weights_id': baseline_selection['receipt']['weights_id'],
                         'trained_epochs': baseline_selection['model_equivalents'],
                         'parameters': 94424773},
        'teacher': {'bundle': str(TEACHER.relative_to(ROOT)), 'parameters': 962585797,
                    'files': {name: sha(TEACHER / name) for name in ('model.pt', 'config.json', 'vocab.json', 'release.json')},
                    'precision': 'FP32', 'trainable': False, 'runtime_required': False},
        'baseline_full_dev': {'path': str(baseline_eval.relative_to(ROOT)), 'sha256': sha(baseline_eval)},
        'data': read(PARENT / 'recipe.json')['data'],
        'training_configuration': {
            'seed': 1917, 'cpu_threads': 8, 'offload_layers': 0,
            'batch_budget': 640000, 'accumulate': 8, 'eval_budget': 640000,
            'max_updates_per_arm': 1000, 'monitor_every': 250,
            'checkpoint_every_updates': 100, 'checkpoint_every_seconds': 600,
            'encoder_lr': 3e-6, 'head_lr': 1.5e-5, 'warmup_updates': 100,
            'cuda_allocator_fraction': .85,
            'kd_weight': .3, 'kd_warmup_updates': 250,
            'temperature': 2., 'pool_frames': 5, 'foreground_weight': .8,
            'regression_stop_delta': .01, 'regression_patience': 2,
            'arms': ['ctc_control', 'distilled'],
        },
        'method': {
            'objective': 'original target-normalized CTC + ramped 0.3 * T^2 * pooled teacher-to-student KL',
            'pool': '5 frames (~100ms), centered moving mean of softened probabilities; valid frames only',
            'blank_balance': '80% mean over teacher token neighborhoods, 20% mean over remaining blank frames; use available group when one is empty',
            'scope': 'Practical output-distillation baseline, not a reproduction of CARL or DistilHuBERT',
            'alignment_limit': 'Pooling softens small CTC spike offsets; it does not solve arbitrary teacher/student alignment differences',
            'same_in_both_arms': ['selected Base weights', 'fresh AdamW', 'data order', 'dropout/SpecAugment seed', 'learning rates', 'CTC labels', 'maximum updates'],
            'input': 'Original full utterances, 16kHz PCM/32768. No cropping, no new waveform augmentation.',
            'student': 'Original frozen CNN and trainable transformer/head; architecture and 69 tokens unchanged',
        },
        'evaluation': {
            'monitor': 'Unchanged fixed 1797-utterance development subset every 250 updates; initial baseline also evaluated',
            'selection': 'Lowest monitor macro CER, then age3 CER; include initial Base. Each arm best evaluated on unchanged full dev.',
            'test': 'No held-out test in this bounded pilot; never use it for tuning.',
            'deployment': 'None. Preserve all original models and all current Unity/web behavior.',
            'continuation': 'Stop after the pilot and report; no automatic long training or model replacement.',
        },
    }
    dump(WORK / 'recipe.json', recipe)
    dump(WORK / 'source-provenance.json', {'sources': provenance, 'frozen': {p.name: sha(p) for p in code.glob('*.py')}})
    reporting = read(PARENT / 'main/reporting/config.json')
    reporting.update(run_dir=str(WORK / 'main'), experiment_name=WORK.name)
    dump(WORK / 'main/reporting/config.json', reporting)
    print(str(WORK))


if __name__ == '__main__':
    main()
