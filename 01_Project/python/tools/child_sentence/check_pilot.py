"""Manual development challenge. These cases are NOT an independent test set."""
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'child_orthographic_web'))
from sentence_mode import SentenceJudges, DEFAULT_SENTENCE_BUNDLE

CASES = [
    ('exact', '양손으로 실로폰채를 들어', 'complete', True),
    ('paraphrase', '실로폰채를 두 손으로 들어요', 'complete', True),
    ('polite', '두 손으로 실로폰채를 들어 주세요', 'complete', True),
    ('spacing', '두손으로 실로폰 채를 들어', 'complete', True),
    ('synonym', '양손으로 실로폰채를 들어 올려', 'complete', True),
    ('missing_manner', '실로폰채를 들어', 'complete', False),
    ('wrong_hand', '한 손으로 실로폰채를 들어', 'complete', False),
    ('wrong_action', '양손으로 실로폰채를 내려', 'complete', False),
    ('negation', '양손으로 실로폰채를 들지 마', 'complete', False),
    ('wrong_object', '양손으로 탬버린을 들어', 'complete', False),
    ('incomplete', '양손으로 실로폰채를', 'incomplete', False),
    ('word_list', '양손 실로폰채 들기', 'incomplete', None),
    ('dangling', '양손으로 실로폰채를 들고', 'incomplete', False),
    ('missing_object', '양손으로 들어', 'complete', False),
    ('role_swap', '실로폰채로 양손을 들어', 'complete', False),
    ('extra_action', '양손으로 실로폰채를 들고 던져', 'complete', False),
    ('completed_action', '양손으로 실로폰채를 들었어', 'complete', False),
    ('unrelated', '오늘 날씨가 참 좋네', 'complete', False),
    ('doubled_particle', '양손으로를 실로폰채를 들어', 'ill_formed', None),
]


def main():
    torch.set_num_threads(2)
    judges = SentenceJudges(device='cuda' if torch.cuda.is_available() else 'cpu')
    judges.load()
    results = []
    for name, utterance, grammar, meaning in CASES:
        result = judges.judge('양손으로 실로폰채를 들어', utterance)
        result.update(case=name, expected_grammar=grammar, expected_meaning=meaning)
        result['agrees'] = (result['grammar']['label'] == grammar and
                            (meaning is None or (result['meaning']['decision'] == 'match') == meaning) and
                            (result['decision'] == 'correct') == (grammar == 'complete' and meaning is True))
        results.append(result)
        print(json.dumps({'case': name, 'text': utterance, 'decision': result['decision'],
                          'grammar': result['grammar']['label'], 'meaning': result['meaning']['decision'],
                          'scores': [round(result[t]['score'] or 0, 4) for t in ('grammar', 'meaning')],
                          'agrees': result['agrees']}, ensure_ascii=False), flush=True)
    path = DEFAULT_SENTENCE_BUNDLE.parent / 'manual-development-check.json'
    path.write_text(json.dumps({'scope': 'manual development regression, not independent child-speech validation',
                                'results': results}, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Agreement {sum(r["agrees"] for r in results)}/{len(results)}; report: {path}')


if __name__ == '__main__':
    main()
