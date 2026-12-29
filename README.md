# Audio-Recognition

[다음 세션을 위한 개발 인계](01_Project/docs/SESSION_HANDOFF_2026-12-29.md)에서 작업 브랜치, 현재 운영 결정, 대화 실험 기준과 자료 위치를 확인할 수 있습니다.

한국어 **3~6세 아동**의 발화를 인식하고, 현재 게임 단계의 정답 단어와 충분히 가까우면 통과시키는 프로젝트입니다.

**2026년 12월 29일 결정** · 현재 게임에서 쓰는 HuBERT Huge 한글 자모 3에포크 모델과 단어 판정 v7을 유지합니다. 새 데이터셋 다운로드와 추가 라벨 검증, 후속 학습은 보류합니다. [3세 연구 결과와 보류 근거](01_Project/docs/AGE3_RESEARCH_2026-12-29.md)에 일곱 가지 학습 조건과 평가 한계를 정리했습니다.

**[전체 실험 이력과 결정](01_Project/docs/EXPERIMENT_HISTORY.md)**에서 2026년 5월부터 12월 29일까지 모델 선택, 후처리, Unity 실행 비용, 대화 실험, 데이터 정리 결과를 확인할 수 있습니다.

- [직접 IPA와 기존 Huge 비교](01_Project/docs/HUBERT_HUGE_IPA_TRAINING_2026-12-14.md)에서 테스트 PER은 기존 5.95%, 직접 IPA 5.66%였습니다. 게임 판정 비교 전까지 기존 모델을 유지합니다.
- [12월 연구에 사용한 데이터 v2](01_Project/docs/DATASET_STATUS_2026-12-23.md)는 화자 ID 20개를 제외한 874,383건입니다. 아래 배포 모델의 성능은 정제 전 목록으로 측정했습니다.
- [패키지 버전과 적용 위치](01_Project/docs/EXPERIMENT_HISTORY.md#12월-23일에-확인한-버전)는 저장소와 콘텐츠마다 다릅니다. 공개 배포 기록의 `0.9.0-preview.1`은 v5를 포함합니다.

최근 경량화 실험은 [Base 학습·실행 비용·정답 판정·증류·VAD 결과 정리](01_Project/docs/HUBERT_BASE_EXPERIMENT_SUMMARY_2026-12-04.md)를 참고하세요. **2026-12-04 사용자 요청으로 후속 작업을 보류**했습니다. Base와 실험 결과는 보존하며, VAD 음소거·삭제 연결은 채택하지 않습니다. 이 실험으로 배포 모델을 교체하지 않았습니다.

후처리 적용 기록은 [웹 v7 통합·검증 기록](01_Project/docs/UNITY_WORD_POLICY_V7_2026-11-19.md)을 참고하세요. Unity 관련 검사 243개와 눈 깜빡임 검사 21개는 각 콘텐츠의 저장된 실행 결과입니다. 새 실녹음 정답률이나 HMD·전체 Player 검증 결과는 아닙니다.

## 전체 구조와 보고서

![학습·배포·실시간 정답 판정 파이프라인](01_Project/docs/reports/model-20261102/pipeline.png)

- [전체 기술 보고서](01_Project/docs/CHILD_ORTHOGRAPHIC_MODEL_2026-11-02.md): 기반 모델, 데이터셋, 연령·화자·시간, 학습, 성능, 후처리, Unity 적용.
- [편집 가능한 한글 보고서 · 9쪽](01_Project/docs/reports/model-20261102/model-report-ko.hwp).
- [최종 모델과 Unity 설치 패키지](https://github.com/rnrdus5642/Audio-Recognition/releases/tag/model-v4-child-jamo-epoch3-sentis1).

| 항목 | 현재 소스·콘텐츠 적용 기준 |
|---|---|
| 기반 모델 | `team-lucid/hubert-xlarge-korean`, 약 10억 파라미터 |
| 입력·출력 | 16kHz 모노 음성 → 69종 자모 CTC → 조합된 한글 |
| 학습 데이터 | AIHub 108 + 540, 3~6세, 640,268발화·678.06시간·화자 ID 1,136개 |
| 학습 방식 | 원래 철자 라벨을 NFD 자모로 분해, 출력층 적응 후 본학습 3에포크 |
| 최종 성능 | 개발 검증 평균 CER 6.05%, 별도 테스트 평균 CER 9.19% |
| 후처리 | `orthographic-word-context-v7`, 문장 속 후보 비교·불완전 자모 반영·명사 조사 분리 |
| 실시간 검사 | 최근 2.5초를 0.5초마다 검사, 기본 유사도 0.85·같은 정답 2회 확인 |
| 적용 콘텐츠 | Music 82개 / Dinosaurs 76개 / Flower 41개 표현, 각각 9절차 |
| 실행 | Unity 2022.3 + Sentis 1.2 GPUCompute, Windows PC·PC 연결 VR |

CER은 연령별 동일 비중 평균이며 게임 정답 통과율이 아닙니다. 3세의 최종 테스트 CER은 21.00%입니다.
실제 발음을 정밀하게 전사하거나 발음 오류를 진단하는 모델은 아닙니다. 정답 후보는 모델 입력이 아니라 후처리에 사용합니다.
데이터셋 간 같은 아동의 중복 여부는 확인할 수 없어, 화자 수는 데이터셋별 ID를 합산한 값입니다.

## Unity에서 사용

기존 콘텐츠는 각 프로젝트 `Packages/manifest.json`이 지정한 패키지를 사용합니다.
새 프로젝트에서는 [배포 원본 안내](01_Project/unity-distribution/README.md)에 따라 패키지를 만든 뒤
`Tools > 오디오 정답 처리 기능 > 초기 세팅`을 실행합니다.
같은 메뉴의 **음성 테스트**와 **정답 단어 설정**을 사용합니다. IPA용 추가 모델은 필요 없습니다.

모델은 현재 Windows 사용자의 **문서/오디오정답처리/Models**에 약 3.85GB 파일 한 개로 설치되며,
같은 버전을 쓰는 콘텐츠들이 공유합니다. Music은 메인 씬의 모델 관리 버튼으로 설치합니다.
별도 준비 씬을 쓰는 앱은 시작할 때 정상 파일을 재사용하고 없으면 설치합니다.
모델은 앱에 포함되지 않으며 기능 사용자에게 Unity·Python·별도 음성 서버 설치가 필요하지 않습니다.
후처리나 패키지를 바꾸면 앱을 다시 빌드해야 합니다.

## 로컬 실험과 폴더

이 PC의 최종 모델 웹 테스트는 로컬 `05_Run/start_orthographic_test.ps1`로 실행하며 주소는
<http://127.0.0.1:8782/>입니다. 웹 실험에는 로컬 Python 환경과 최종 모델 번들이 필요합니다.
기존 `start_microphone.ps1`의 7860 웹은 비교용 이전 글자 모델입니다.
[실행 안내](05_Run/README.md), [현재 모델과 보존 실험](04_Models_and_Experiments/README.md)을 참고하세요.

| 폴더 | 내용 |
|---|---|
| `01_Project` | 소스·배포 패키지 작업 공간·[현재 안내](01_Project/README.md)·보고서 |
| `02_Datasets` | [원본·추출 음성·실제 학습 목록과 연령별 집계](02_Datasets/README.md) |
| `03_Recordings` | [직접 녹음·청취 자료 안내](03_Recordings/README.md) |
| `04_Models_and_Experiments` | 최종 모델·학습 상태·평가 원본·과거 실험 |
| `05_Run` | 로컬 실행·재개·웹 페이지 안내 |
| `99_Organization` | [정리·집계·문서 작성 검증 기록](99_Organization/README.md) |

Git 기준은 이 `Audio-Recognition` 폴더입니다. 가중치·데이터셋·녹음·가상환경·PC별 상태는 로컬 자료이며
clone으로 복원되지 않습니다. 공개 추론 모델은 위 Release로 배포합니다.
[관리 범위](01_Project/docs/GIT_WORKSPACE_2026-10-03.md),
[이전 구현 문서](01_Project/README_LEGACY.md), [변경 기록](01_Project/CHANGELOG.md).

## Git 작업 방식

수정과 테스트는 `feature/…`, `fix/…`, `experiment/…` 브랜치에서 수행하고,
검증을 마친 변경을 `main`에 병합합니다. 같은 코드의 학습 설정만 바꾸는 실행은 실험 폴더로 구분합니다.
[브랜치 운영 규칙과 보존 기록](01_Project/docs/GIT_WORKFLOW.md)를 참고하세요.
