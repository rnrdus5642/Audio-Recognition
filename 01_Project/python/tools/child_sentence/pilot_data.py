"""Reproducible, synthetic action-instruction pilot data; NOT child validation data.

The lexicon below generates supervised examples offline. It is never loaded by
the runtime judges. Split by object family, before generating paraphrases.
"""
import random
import unicodedata

OBJECTS = {
    'train': ['책', '공', '장난감', '상자', '인형', '블록', '나무 막대', '숟가락', '종이',
              '가방', '연필', '컵', '수건', '풍선', '바구니', '작은 북', '색연필', '리본',
              '악기', '접시', '딸랑이', '막대기', '물병', '베개', '큰 공', '모자', '방울',
              '깃발', '붓', '우산', '쟁반', '돌멩이', '플라스틱 통', '손수건', '종이컵', '공책'],
    'dev': ['드럼채', '작은 인형', '빨간 상자', '실로폰', '고무공', '크레파스'],
    'test': ['실로폰채', '탬버린', '마라카스', '나무 블록', '노란 풍선', '색종이'],
}

# Forms explicitly labelled as equivalent for the pilot's action policy.
ACTIONS = [
    {'id': 'lift', 'forms': ['들어', '들어요', '드세요', '들어 주세요', '들어 올려', '위로 들어 올려'],
     'negative': ['들지 마', '들지 마세요', '안 들어', '들지 말아 줘'], 'link': '들고',
     'past': '들었어요', 'wish': '들고 싶어요', 'extra': '들어서 흔들어'},
    {'id': 'lower', 'forms': ['내려놔', '내려놓아', '내려놓아요', '내려놓으세요', '내려놔 주세요', '아래로 내려놓아'],
     'negative': ['내려놓지 마', '내려놓지 마세요', '안 내려놔'], 'link': '내려놓고',
     'past': '내려놓았어요', 'wish': '내려놓고 싶어요', 'extra': '내려놓고 다시 들어'},
    {'id': 'hold', 'forms': ['잡아', '잡아요', '잡으세요', '잡아 주세요', '쥐어', '쥐어 주세요'],
     'negative': ['잡지 마', '쥐지 마', '안 잡아'], 'link': '잡고',
     'past': '잡았어요', 'wish': '잡고 싶어요', 'extra': '잡아서 흔들어'},
    {'id': 'shake', 'forms': ['흔들어', '흔들어요', '흔드세요', '흔들어 주세요'],
     'negative': ['흔들지 마', '흔들지 마세요', '안 흔들어'], 'link': '흔들고',
     'past': '흔들었어요', 'wish': '흔들고 싶어요', 'extra': '흔들고 내려놔'},
    {'id': 'push', 'forms': ['밀어', '밀어요', '미세요', '밀어 주세요'],
     'negative': ['밀지 마', '밀지 마세요', '안 밀어'], 'link': '밀고',
     'past': '밀었어요', 'wish': '밀고 싶어요', 'extra': '밀고 다시 당겨'},
    {'id': 'pull', 'forms': ['당겨', '당겨요', '당기세요', '당겨 주세요', '끌어당겨'],
     'negative': ['당기지 마', '당기지 마세요', '안 당겨'], 'link': '당기고',
     'past': '당겼어요', 'wish': '당기고 싶어요', 'extra': '당기고 밀어'},
    {'id': 'turn', 'forms': ['돌려', '돌려요', '돌리세요', '돌려 주세요'],
     'negative': ['돌리지 마', '돌리지 마세요', '안 돌려'], 'link': '돌리고',
     'past': '돌렸어요', 'wish': '돌리고 싶어요', 'extra': '돌리고 내려놔'},
    {'id': 'tap', 'forms': ['두드려', '두드려요', '두드리세요', '두드려 주세요'],
     'negative': ['두드리지 마', '두드리지 마세요', '안 두드려'], 'link': '두드리고',
     'past': '두드렸어요', 'wish': '두드리고 싶어요', 'extra': '두드리고 돌려'},
    {'id': 'touch', 'forms': ['만져', '만져요', '만지세요', '만져 주세요'],
     'negative': ['만지지 마', '만지지 마세요', '안 만져'], 'link': '만지고',
     'past': '만졌어요', 'wish': '만지고 싶어요', 'extra': '만지고 밀어'},
    {'id': 'wipe', 'forms': ['닦아', '닦아요', '닦으세요', '닦아 주세요'],
     'negative': ['닦지 마', '닦지 마세요', '안 닦아'], 'link': '닦고',
     'past': '닦았어요', 'wish': '닦고 싶어요', 'extra': '닦고 흔들어'},
    {'id': 'roll', 'forms': ['굴려', '굴려요', '굴리세요', '굴려 주세요'],
     'negative': ['굴리지 마', '굴리지 마세요', '안 굴려'], 'link': '굴리고',
     'past': '굴렸어요', 'wish': '굴리고 싶어요', 'extra': '굴리고 잡아'},
    {'id': 'throw', 'forms': ['던져', '던져요', '던지세요', '던져 주세요'],
     'negative': ['던지지 마', '던지지 마세요', '안 던져'], 'link': '던지고',
     'past': '던졌어요', 'wish': '던지고 싶어요', 'extra': '던지고 다시 잡아'},
]
MANNERS = [
    ['양손으로', '두 손으로', '두손으로'],
    ['한 손으로', '한손으로'],
    ['왼손으로', '왼쪽 손으로'],
    ['오른손으로', '오른쪽 손으로'],
    ['천천히', '느리게'], ['빠르게', '빨리'], ['가볍게', '살짝'], ['세게', '힘껏'],
    ['두 번', '두번'], ['한 번', '한번'], ['세 번', '세번'],
]
NOMINALS = dict(zip([a['id'] for a in ACTIONS],
                    ['들기', '내려놓기', '잡기', '흔들기', '밀기', '당기기',
                     '돌리기', '두드리기', '만지기', '닦기', '굴리기', '던지기']))


def particle(word, final, vowel):
    last = ord(word[-1]) - 0xAC00
    return word + (final if 0 <= last < 11172 and last % 28 else vowel)


def sentence(obj, manner, verb, order=0, drop=False):
    target = obj if drop else particle(obj, '을', '를')
    parts = [manner, target, verb] if order == 0 else [target, manner, verb]
    return ' '.join(part for part in parts if part)


def make_data(split, seed=714):
    rng = random.Random(seed + ['train', 'dev', 'test'].index(split))
    grammar, meaning = [], []
    seen_g, seen_m = set(), set()
    objects = OBJECTS[split]

    def gram(text, label, group):
        text = unicodedata.normalize('NFC', text.strip())
        if text not in seen_g:
            grammar.append({'text': text, 'label': label, 'group': group, 'source': 'synthetic_v1'})
            seen_g.add(text)

    def pair(ref, text, label, reason, group):
        key = (ref, text)
        if key not in seen_m:
            meaning.append({'reference': ref, 'text': text, 'label': label, 'reason': reason,
                            'group': group, 'source': 'synthetic_v1'})
            seen_m.add(key)

    for obj in objects:
        for action in ACTIONS:
            group = f'{obj}:{action["id"]}'
            for _ in range(7 if split == 'train' else 4):
                mi = rng.randrange(len(MANNERS))
                manner = rng.choice(MANNERS[mi])
                ref = sentence(obj, manner, rng.choice(action['forms']), rng.randrange(2))
                positive = sentence(obj, rng.choice(MANNERS[mi]), rng.choice(action['forms']),
                                    rng.randrange(2), drop=rng.random() < .15)
                for pos in [ref, positive]:
                    pair(ref, pos, 1, 'match', group)
                    gram(pos, 0, group)
                extended = '조심해서 ' + positive if mi < 4 else positive
                pair(ref, extended, 1, 'match', group)
                gram(extended, 0, group)
                oi = rng.choice([i for i in range(len(MANNERS)) if i != mi])
                wrong_manner = sentence(obj, rng.choice(MANNERS[oi]), rng.choice(action['forms']))
                wrong_action = rng.choice([a for a in ACTIONS if a != action])
                variants = [
                    (sentence(obj, '', rng.choice(action['forms'])), 'missing_required'),
                    (wrong_manner, 'value_conflict'),
                    (sentence(obj, manner, rng.choice(wrong_action['forms'])), 'action_conflict'),
                    (sentence(obj, manner, rng.choice(action['negative'])), 'polarity_conflict'),
                    (sentence(rng.choice([o for o in objects if o != obj]), manner,
                              rng.choice(action['forms'])), 'object_conflict'),
                    (sentence(obj, manner, action['extra']), 'extra_action'),
                    (sentence(obj, manner, action['past']), 'modality_conflict'),
                    (sentence(obj, manner, action['wish']), 'modality_conflict'),
                ]
                # Balanced positives/nonmatches; all negative types remain represented.
                rng.shuffle(variants)
                for bad, reason in variants[:3]:
                    pair(ref, bad, 0, reason, group)
                    gram(bad, 0, group)
                for fragment in [sentence(obj, manner, ''), sentence(obj, manner, action['link']),
                                 f'{manner} {obj}', f'{manner} {obj} 그리고',
                                 sentence(obj, manner, NOMINALS[action['id']]),
                                 f'{manner.removesuffix("으로")} {obj} {NOMINALS[action["id"]]}']:
                    gram(fragment, 1, group)
                for malformed in [f'{manner} {obj}을를 {action["forms"][0]}',
                                  f'{manner} {particle(obj,"을","를")} {action["forms"][0]}를',
                                  f'{particle(obj,"을","를")} 때문에 {action["forms"][0]}도록']:
                    gram(malformed, 2, group)
                # Some references are negative: a negation token alone must not imply nonmatch.
                if rng.random() < .25:
                    negative_ref = sentence(obj, manner, action['negative'][0])
                    negative_pos = sentence(obj, rng.choice(MANNERS[mi]), action['negative'][1], 1)
                    pair(negative_ref, negative_pos, 1, 'match', group)
                    pair(negative_ref, positive, 0, 'polarity_conflict', group)
                # Keep the vocabulary identical while swapping instrument/object roles.
                # This teaches the pair model to attend to relations, not just word overlap.
                if mi < 4:
                    hand = manner.removesuffix('으로')
                    jong = (ord(obj[-1]) - 0xAC00) % 28
                    instrument = obj + ('로' if jong in (0, 8) else '으로')
                    swapped = f'{instrument} {particle(hand, "을", "를")} {rng.choice(action["forms"])}'
                    pair(ref, swapped, 0, 'role_conflict', group)
                    pair(swapped, positive, 0, 'role_conflict', group)
                    gram(swapped, 0, group)
            # A conditionless reference may be satisfied by an added harmless condition.
            bare = sentence(obj, '', action['forms'][0])
            pair(bare, sentence(obj, '양손으로', action['forms'][1]), 1, 'match', group)
            gram(bare, 0, group)

    # Balance grammar classes so a majority-complete classifier is not rewarded.
    by_label = [[row for row in grammar if row['label'] == i] for i in range(3)]
    cap = min(map(len, by_label))
    grammar = []
    for rows in by_label:
        rng.shuffle(rows)
        grammar.extend(rows[:cap])
    rng.shuffle(grammar)
    rng.shuffle(meaning)
    return {'grammar': grammar, 'meaning': meaning}
