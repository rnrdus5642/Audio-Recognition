# 다음 세션을 위한 개발 인계

2026년 12월 29일 · [전체 실험 이력](EXPERIMENT_HISTORY.md) · [브랜치 운영과 보존 위치](GIT_WORKFLOW.md)

## 어디서 시작할까

이 PC의 `Audio-Recognition` 루트가 작업 폴더다. 로컬 `main`에 기능과 연구 도구를 주제별로 병합했다. 대화 기능을 이어갈 때는 이 기준점에서 만든 `feature/scenario-dialogue`를 사용한다. 인계 당시 두 브랜치는 같은 커밋이며 새 대화 기능의 구현은 아직 시작하지 않았다.

```powershell
git status --short --branch
git log -1 --oneline
```

작업을 시작할 때 다른 세션이 이미 만든 변경이 있는지 먼저 확인한다. 두 세션에서 동시에 편집한다면 별도의 브랜치와 작업 폴더를 사용한다.

## GitHub에 반영한 범위

2026년 12월 29일 11시 58분(한국 시간)에 통합 커밋 [`baaf7e4`](https://github.com/rnrdus5642/Audio-Recognition/commit/baaf7e401446f8034110aeeb87b38c0f006a4a94)을 GitHub의 `main`과 `feature/scenario-dialogue`에 푸시했다. `cd1e123`은 푸시 직전의 원격 `main`이었다. 이전 브랜치의 보존 태그 11개와 백업 번들은 이 PC에 보관했다.

현재 원격 커밋은 아래 명령으로 GitHub에서 직접 확인한다. 각 브랜치의 첫 열을 해당 로컬 브랜치의 커밋과 비교한다.

```powershell
git ls-remote --heads origin refs/heads/main refs/heads/feature/scenario-dialogue
git rev-parse main
git rev-parse feature/scenario-dialogue
```

## 유지할 결정

- 게임은 기존 HuBERT Huge 한글 자모 3에포크 모델과 단어 판정 v7을 유지한다. Unity 소스는 메인 씬 모델 관리와 응답 분류가 있는 [패키지 0.9.4-preview.9](../unity-distribution/com.domicube.phoneme-matching/package.json)다. 이번 정리에서 모델을 교체하거나 게임을 다시 배포하지 않았다.
- [3세 연구](AGE3_RESEARCH_2026-12-29.md)는 일곱 조건의 비교를 마쳤다. 데이터 추가 다운로드, 라벨 전수 검증과 재학습은 보류했다. [Base](HUBERT_BASE_EXPERIMENT_SUMMARY_2026-12-04.md)와 [직접 IPA](HUBERT_HUGE_IPA_TRAINING_2026-12-14.md)는 비교용으로 보존한다.
- [데이터 선정 기록](DATASET_STATUS_2026-12-23.md)과 [현재 목록](../../02_Datasets/학습준비/current-selection.json)을 참조한다. 새 평가에는 제외 화자 20명과 태그 기준을 적용하고 이전 실험 원본과 수치는 보존한다.

## 대화 기능을 검토할 때

11월 5일 실험은 게임 시나리오와 대화 이력 없이, 전체 발화를 한 번씩 인식한 결과로 답변을 비교했다. 아래 수치는 같은 표본의 기존 판정을 다시 집계한 오해 건수다. 실제 게임의 오해율을 추정하기 위한 표본은 아니다.

| 비교 범위 | 원본 전사 | 전사 오류를 고려하고 모호하면 되묻기 | 정답 라벨 대조군 |
|---|---:|---:|---:|
| 기존 80건 | 29 | 23 | 2 |
| v2 테스트에 남은 72건 | 26 | 20 | 2 |

80건 중 8건은 현재 제외된 아동 2명의 녹음이다. 기존 80건은 당시 결과의 재현에만 쓰고, 새 방식은 같은 72건의 기준값과 비교할 수 있다. 시나리오 정보를 쓸 때에는 오해가 줄어드는지와 함께, 원래 맞았던 말을 바꾸거나 아이가 하지 않은 말을 만들어 내는지도 확인한다. 문맥으로 복원하는 방식의 효과는 아직 측정하지 않았다.

- [11월 5일 원래 분석](EXPERIMENT_HISTORY.md#대화-응답과-여러-단어-판정)과 [웹 문장 처리 코드](../python/tools/child_orthographic_web/)를 먼저 확인한다.
- 이 PC의 `04_Models_and_Experiments/orthographic-jamo-20261027/web-test/llm-dialogue-20261105/`에 `protocol.json`, `results-reviewed.json`, `summary-reviewed.json`, `report.html`이 있다. 녹음과 개별 전사, 실행 결과는 Git에 추가하지 않는다.
