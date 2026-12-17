"""One local answer set, shared by every mode and snapshotted for each trial."""
import json
from pathlib import Path
import re
import threading
import unicodedata
import uuid

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def clean_word(value):
    return re.sub(r'[?？]+$', '', unicodedata.normalize('NFC', value).strip()).strip()


class SharedAnswers(BaseModel):
    model_config = ConfigDict(extra='forbid')
    revision: int = Field(default=0, ge=0)
    words: list[str] = Field(default_factory=list, max_length=20)
    reference: str = Field(default='', max_length=300)
    double_targets: list[str] = Field(default_factory=list, max_length=2)

    @field_validator('words', 'double_targets')
    @classmethod
    def validate_words(cls, values):
        values = [clean_word(word) for word in values]
        if any(not re.fullmatch('[가-힣]{1,20}', word) for word in values):
            raise ValueError('공통 단어는 각각 띄어쓰기 없는 한글 1~20글자로 입력해 주세요.')
        if len(values) != len(set(values)):
            raise ValueError('공통 단어와 선택한 정답에 중복된 단어가 있습니다.')
        return values

    @field_validator('reference')
    @classmethod
    def normalize_reference(cls, value):
        return ' '.join(unicodedata.normalize('NFC', value).split())

    @model_validator(mode='after')
    def selected_words_exist(self):
        if not set(self.double_targets).issubset(self.words):
            raise ValueError('두단어 정답은 공통 단어 목록에서 선택해 주세요.')
        return self

    def targets_for(self, mode):
        targets = self.double_targets if mode == 'double' else self.words
        if not targets or (mode == 'double' and len(targets) != 2):
            raise HTTPException(400, '공통 정답 단어를 등록하고, 두단어 모드는 서로 다른 두 개를 선택해 주세요.')
        return list(targets)


DEFAULT_ANSWERS = SharedAnswers(words=['양손', '실로폰채', '들어'],
                                reference='양손으로 실로폰채를 들어',
                                double_targets=['양손', '실로폰채'])


class SharedAnswerStore:
    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()

    def _read(self):
        if not self.path.exists():
            return DEFAULT_ANSWERS.model_copy(deep=True)
        try:
            return SharedAnswers.model_validate_json(self.path.read_text(encoding='utf-8'))
        except (ValueError, OSError) as exc:
            raise HTTPException(503, '저장된 공통 정답을 읽지 못했습니다. 설정 파일을 확인해 주세요.') from exc

    def get(self):
        with self.lock:
            return self._read()

    def save(self, answers):
        with self.lock:
            current = self._read()
            if answers.revision != current.revision:
                raise HTTPException(409, '다른 창에서 공통 정답이 변경되었습니다. 저장된 설정을 다시 불러와 주세요.')
            saved = answers.model_copy(update={'revision': current.revision + 1}, deep=True)
            temporary = self.path.with_name(f'{self.path.name}.{uuid.uuid4().hex}.tmp')
            try:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                temporary.write_text(json.dumps(saved.model_dump(), ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
                temporary.replace(self.path)
            except OSError as exc:
                raise HTTPException(503, '공통 정답을 저장하지 못했습니다. 다시 시도해 주세요.') from exc
            finally:
                temporary.unlink(missing_ok=True)
            return saved
