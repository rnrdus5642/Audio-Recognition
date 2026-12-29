# 현재 모델과 보존 실험

2026-12-29 기준. **현재 공개 배포 모델은 원문 철자 기반 HuBERT 69자모 모델의 최종 3에포크 선택본**입니다.
학습·최종 테스트는 완료됐으며, 과거 글자 모델이나 발음형 자모 모델과 구분합니다.
[전체 모델 보고서](../01_Project/docs/CHILD_ORTHOGRAPHIC_MODEL_2026-11-02.md)와 [공개 Release](https://github.com/rnrdus5642/Audio-Recognition/releases/tag/model-v4-child-jamo-epoch3-sentis1)를 참고하세요.

[전체 실험 이력과 결정](../01_Project/docs/EXPERIMENT_HISTORY.md)에서 시기별 비교 조건과 채택 여부를 확인할 수 있습니다. 아래 경로는 이 폴더를 기준으로 한 로컬 보관 위치입니다.

## 3세 연구와 운영 결정 · 2026년 12월 29일

[일곱 조건의 결과와 유지 결정](../01_Project/docs/AGE3_RESEARCH_2026-12-29.md)에 따라 Unity의 기존 HuBERT Huge 3에포크 모델과 단어 판정 v7을 유지합니다. 12월 28일에 최종 평가를 마쳤습니다. 데이터 추가 확보, 추가 라벨 검증과 후속 학습은 보류합니다.

| 로컬 실험 폴더 | 보관 내용 |
|---|---|
| `huge-jamo-v2-20261224/` | 기존 모델과 v2를 같은 평가 목록에서 비교한 `main/comparison.json` |
| `huge-jamo-age3-balance-20261224/` | 아동별·연령별 학습 가중치 비교 `comparison.md` |
| `huge-jamo-v2-speaker07-audit-20261226/` | 한 아동의 722건 분석 `report.md` |
| `huge-jamo-age3-research-20261226/` | 최종 집계 `REPORT.md`와 12월 29일 종합본 `age3-study-2026-12-29.html`, `output/pdf/age3-study-2026-12-29.pdf` |

위 경로는 실험을 수행한 PC의 보관 위치입니다. 개별 전사와 원음은 Git에 포함하지 않습니다.

## 직접 IPA와 화자 검토 · 2026년 12월

| 위치 | 완료 결과와 결정 |
|---|---|
| `hubert-output-comparison-20261214/REPORT.txt` | 129건의 한글 완전 일치가 Huge 82건, Base 62건이었습니다. |
| `hubert-huge-ipa-20261214/main/` | [직접 IPA 학습과 30회 평가](../01_Project/docs/HUBERT_HUGE_IPA_TRAINING_2026-12-14.md)를 완료했습니다. 같은 테스트의 기존 자모→IPA PER 5.95%, 직접 IPA 5.66%입니다. 배포 모델을 유지합니다. |
| `hubert-huge-ipa-age34-gap-20261217/`, `hubert-huge-ipa-speaker-audit-20261218/` | 연령별 차이와 특정 화자의 녹음량·오류 비중을 분석했습니다. |
| `audio-review-ages34-20261223/`, `audio-review-ages56-20261223/`, `speaker-patterns-20261223/` | 전체 점검 후 화자별 표본을 들었습니다. [12월 연구 목록 v2](../01_Project/docs/DATASET_STATUS_2026-12-23.md)에서 누적 20명을 제외했습니다. |

## 경량화 실험 — 2026-12-04 후속 작업 보류

[전체 실험 요약과 재개 위치](../01_Project/docs/HUBERT_BASE_EXPERIMENT_SUMMARY_2026-12-04.md)에 결과·채택 여부·측정 한계를 정리했습니다. 아래 완료 산출물은 보존하며 추가 학습·후처리 변경은 보류합니다. Base로 기존 배포 모델을 교체하지 않았습니다.

| 폴더 | 완료 결과와 결정 |
|---|---|
| `silence-skip-20261125/` | 무음 추론 생략 검증. 세 콘텐츠 미적용·보류 |
| `hubert-base-cost-20261125/` | 학습 전 실행 비용 비교 기록. 학습 완료 모델 비용은 아래 최종 비교를 기준으로 사용 |
| `hubert-base-jamo-20261125/` | 최초 3에포크 학습. 테스트 평균 CER 14.87% |
| `hubert-base-jamo-extended-20261126/` | 6.35/8에포크 조기 종료, 6.23에포크 선택본. 테스트 평균 CER 13.76% |
| `hubert-base-final-cost-20261127/` | 선택 Base와 XLarge의 동일 환경 실행 비용 비교 |
| `hubert-base-word-qa-20261127/` | 같은 웹 후처리의 정답 통과·오통과 비교 2,446회 |
| `hubert-base-distill-20261127/` | 각각 1,000업데이트의 CTC 대조군·증류군 비교. 증류군은 시작 모델 재선택, 개선 없음 |
| `hubert-base-vad-compare-20261128/` | VAD 음소거·삭제 연결 비교. 두 방식 폐기, 기록 보존 |

## 최종 모델

아래 경로는 이 폴더의 `orthographic-jamo-20261027/`를 기준으로 합니다. 파일과 가중치는 로컬 보관 자료입니다.

| 위치 | 내용 |
|---|---|
| `main/contract.json` | 확정 학습·평가 설정 |
| `main/progress.json` | 완료 상태 `complete`, 총 업데이트 29,430 |
| `main/selection.json` | `candidate_age3` 최종 선택과 개발 검증 비교 |
| `main/evaluations/final-test.json` | 최종 테스트 CER: 연령 동일 비중 평균 9.19% |
| `main/checkpoints/` | 재개 상태·선택 후보. 최종 파일 `ckpt-000029430-089b46152acd.pt` |
| `releases/epoch3-final-web-20261031/` | 최종 모델 웹 테스트 번들 |
| `releases/Unity-final-v5-20261031/` | Sentis 1.2 변환본·배포 패키지·동등성/설치 검증 |

학습 678.06시간·화자 ID 1,136개의 본학습 3에포크이며, 개발 검증 평균 CER은 6.05%입니다.
위 평균은 연령별 동일 비중입니다. CER은 게임 정답 통과율이나 빈 출력 비율과 다릅니다.
`candidate_age3`는 전체 3~6세에 공통으로 사용하는 모델입니다.

Unity 실행 파일은 문서/오디오정답처리/Models의
`hubert_ko_child_jamo_epoch3_sentis1.sentis`를 공유합니다. 모델 약 3.85GB는 Git clone이나 게임 빌드에
포함되지 않으며 공개 Release에서 설치합니다. 10월 설치 패키지는 v5였고 이후 세 콘텐츠의 [단어 판정은 v7](../01_Project/docs/UNITY_WORD_POLICY_V7_2026-11-19.md)으로 갱신했습니다.

## 과거 모델과 바로가기

아래 폴더 이름의 “현재”는 2026-10-26 정리 당시 이름입니다. 이름만 보고 최종 배포본으로 선택하지 마세요.

| 기존 폴더 | 보존 용도 |
|---|---|
| `01_현재_글자모델/` | 이전 글자 모델·학습 기록·목록 바로가기. 7860 웹의 비교용 |
| `02_보존_자모모델/` | 이전 발음형 HuBERT 자모 모델·기반 인코더·실험 기록 |
| `03_과거실험/` | 이전 후보 평가·인코더/Unity 실험·정리 문서 |

이전 글자 모델은 `01_Project/python/tools/child_finetune/runs/child/best/`,
이전 발음형 자모 모델은 `01_Project/.venv/hubert-child-20260914/main/`에 보관했습니다.
이 경로는 저장소 루트 기준입니다. 과거 글자 모델의 개발 CER 8.71%는 당시 별도 검증셋 결과입니다.

2026-10-26에는 필요한 WAV·라벨·기존 모델·결과를 보존하고 원본 음성 TAR 8개를 삭제했습니다.
해당 TAR을 직접 읽는 과거 재학습·재생 명령은 그대로 실행할 수 없습니다.
[데이터 보존 범위](../02_Datasets/README.md),
[이전 실험 정리](../01_Project/docs/EXPERIMENT_ARTIFACT_CLEANUP_2026-10-03.md),
[실행·재개 기록](../05_Run/README.md)을 참고하세요.
