"""One-time developer download of a pinned public base. Runtime stays offline."""
import argparse
import json
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[4]
REVISION = 'b6b4c36d827e0293ae2fcf04d527072f10a23064'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT / '04_Models_and_Experiments/sentence-mode-20261117')
    args = parser.parse_args()
    destination = args.root / 'base'
    snapshot_download(repo_id='klue/roberta-small', revision=REVISION, local_dir=destination,
                      allow_patterns=['config.json', 'tokenizer*', 'special_tokens_map.json',
                                      'vocab.txt', 'model.safetensors', 'README.md'])
    (args.root / 'base_receipt.json').write_text(json.dumps({
        'repo_id': 'klue/roberta-small', 'revision': REVISION,
        'purpose': 'one-time development setup, not runtime inference'}, indent=2), encoding='utf-8')
    print(destination)


if __name__ == '__main__':
    main()
