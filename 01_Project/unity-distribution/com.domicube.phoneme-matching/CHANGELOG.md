# Changelog

## 0.9.4-preview.9 — 2026-12-05

- VAD의 프레임당 1개 chunk 제한으로 저프레임에서 판정이 밀리던 문제를 수정한다. 최대 4개 CPU 작업을 의존성으로 연결하고 완료 여부만 조회한다. 가중치·확률·마이크 입력은 변경하지 않는다.
- 4개 worker를 준비 단계에서 모두 워밍업한다. Pause 경계와 문항 취소가 batch 안에서도 문맥·결과를 분리하도록 검사한다. `preview.8`은 이 변경의 로컬 검증용 준비본이며 `preview.9`에 문서와 함께 정리했다.
- 이 PC에서 10초 PCM을 15회/초로 전달할 때 VAD 완료 지연이 약 10.92초에서 0.063초로 감소했다. 실제 GPU STT와 함께 검사했으며, 최종 시간은 STT 마감 처리와 실행 환경에 따라 더 걸릴 수 있다. 실마이크/HMD 성능 보장은 아니다.

## 0.9.4-preview.7 — 2026-12-05

- Silero VAD 6.3의 16kHz CPU 분석기와 `SpeechActivitySession`을 추가한다. 답변 전체 발화 근거를 누적하고 입력·분석 완료 후 오반응/무반응/판정 보류를 구분한다. 정답 확정, STT 입력과 단어 정책은 그대로다.
- CPU 작업 완료를 비동기 조회하며, Pause 구간의 문맥 초기화·문항 세대 분리·누락/잘못된 입력과 분석 오류를 처리한다. 초기 확률 0.5/0.35, 최소 연속 발화 96ms이며 실제 아동 환경의 추가 검증이 필요하다.
- 1.26MB Silero 모델과 MIT 고지를 패키지에 포함한다. 별도 다운로드는 없으며 호스트 연결·재빌드가 필요하다. 이번 호스트 적용은 Music에 한정한다. [구현·사용법](Documentation~/Silero-VAD.md).

## 0.9.4-preview.6 — 2026-12-05

- `installInMainScene: true`이면 초기 세팅에서 별도 시작 씬을 생성·추가하지 않고 게임 씬을 빌드의 첫 씬으로 유지합니다. 빌드 검사도 이 직접 시작 경로를 허용하며 잘못 포함된 준비 씬은 거부합니다.
- 옵션이 없는 기존 프로젝트는 준비 씬을 거치는 기존 설치 경로를 유지합니다. Music에만 새 버전을 적용하며, 메인 씬의 다운로드 버튼과 진행창에서 설치를 시작합니다.

## 0.9.4-preview.4 — 2026-12-05

- 모델 상태에 `UpdateCheckSucceeded`를 추가해 최신 버전 확인 성공과 통신 실패를 구분합니다. 설치된 모델의 오프라인 사용은 유지합니다.
- Music 시안의 단일 모델 버튼에서 확인·설치·업데이트·로딩 상태를 연결합니다. 음성 판정 사용 시 설치된 모델을 자동으로 준비하며 설치 진행률은 설치 중에만 표시합니다. 미설치 모델의 다운로드는 사용자 버튼 동작으로만 시작합니다.

## 0.9.4-preview.3 — 2026-12-05

- 메인 씬에서 사용자가 설치를 선택하는 `installInMainScene` 옵션을 추가합니다. 기존 자동 설치는 기본값으로 유지하며, 프로젝트 초기 세팅이 이 옵션을 보존합니다.
- `SpeechModelLibrary`로 로컬 설치 확인·호환 Release 조회와 명시적 설치를 분리합니다. 확인 시 모델을 내려받거나 GPU에 로드하지 않습니다.
- 버전별 파일과 검증 기록, 취소·실패 시 이전 모델 유지, 입력·출력 계약 및 어휘 해시 확인, 검증된 런타임 모델 선택을 추가합니다.
- Music 시작 전 설정 화면에서 먼저 사용합니다. 기존 모델·단어 판정·오디오 저장 구조는 유지합니다. 모델 관리 PlayMode 검사 13개 통과. 새 모델 다운로드 및 실제 HMD 검증은 포함하지 않습니다.

## 0.9.3-preview.2 — 2026-11-26

- 입력 마감과 판정 완료를 분리합니다. `TimeoutSeconds`는 음성 입력 구간의 길이이며, 마감 뒤에도 해당 샘플 범위의 늦은 장치 전달·진행 중인 추론·대기 창을 처리합니다. 완료된 결과를 수집한 뒤 정답이 없을 때만 `OnTimedOut`을 보냅니다.
- 샘플 상한으로 10초 뒤 입력을 배제합니다. 마지막 부분 창을 무음으로 채우고 기본 2개 무음 홉(1초 문맥)을 이동해 끝 음절과 기존 2회 확인을 처리합니다. 실제 입력 시간·WAV는 늘지 않으며 같은 창이나 결과를 복제하지 않습니다.
- `OnInputClosed`, `IsFinalizing`, `IsAcceptingAudio`, `SetFinalizationPaused`로 UI·Pause/Resume을 연결합니다. 판정 중에도 `IsListening`은 true입니다. 입력/추론이 15초 동안 진전하지 않으면 입력 오류로 종료하고 시간 초과 이벤트는 보내지 않습니다.
- `AudioWindowBuffer`의 입력 샘플 상한·마감 상태·`CapturedSamples`, `PronunciationSession`의 입력 완료·대기 상태를 공개합니다. 분석용 무음은 `AppendedSamples`에만 포함됩니다. 직접 외부 PCM을 공급할 때는 무음도 포함한 연속 샘플을 전달해야 합니다.
- 이전 준비본의 무음 창 추론 생략을 포함합니다. 모델·임계값·단어 후보 정책과 명시적 Stop/문항 이동의 취소 규칙을 유지합니다. 실제 게임·기기 검증 범위는 프로젝트별 작업 기록을 참조하세요.

## 0.9.3-preview.1 — 2026-11-25

- 정서법 단어 세션에서 기존 음량 기준 미달 창은 모델 호출 전에 생략합니다. 동기 `Push`/`TryPush`와 비동기 `TryAdvance`에 동일하게 적용하며, 20ms RMS 0.006·유효 구간 비율 4% 기준은 그대로입니다.
- 생략한 창도 빈 텍스트와 원래 오디오 시각으로 판정합니다. 정답 확인 횟수를 추가하지 않으며 기존 불확실한 검사 1회 허용·증거 만료·시간 초과를 유지합니다. 마이크·구간 저장·2.5초 창·0.5초 간격은 변경하지 않습니다.
- `FrameScore.InferenceSkipped`와 진단 JSON `inference_skipped`로 모델을 실행하지 않은 창을 구별합니다. 기존 비정서법 세션과 직접 인식기 호출, 모델 준비·워밍업·메모리 상주는 유지합니다.
- 격리 Unity 2022.3.62f2에서 관련 PlayMode 59개와 실제 최종 모델 검사 1개를 통과했습니다. 10초 무음의 20개 창에서 모델 호출 20→0, 저장된 3~6세 음성 4개의 출력 유지, 무음·약한 합성 잡음 2개 생략을 확인했습니다. 실제 게임/HMD·작은 목소리의 새 녹음 평가는 포함하지 않습니다.
- 이번 버전은 공통 패키지 준비본입니다. Music·Dinosaurs·Flower 프로젝트 적용과 공개 Release 게시는 하지 않았습니다.

## 0.9.2-preview.2 — 2026-11-19

- 웹 단어 후보 판정 v7을 이식했습니다. 불완전한 현대 초·중·종성을 IPA에 포함해 누락·추가 소리를 같은 거리 계산으로 평가합니다.
- 3음절 이상 비동작 명사는 같은 음절 수의 어근과 알려진 조사를 분리해 비교합니다. 정확히 등록된 긴 후보의 우선권, 동작어·부정·동음 후보 제한을 유지합니다.
- 후보별 `MatchSuffix`, `UncomposedJamo` 진단을 추가했습니다. 원문, 기본 0.85 임계값·2회 확인·2.5초/0.5초, 모델·비동기 추론·마이크 수명주기는 유지합니다.
- 기존 v4/v5 프로젝트 정답 JSON을 현재 정책으로 읽습니다. 새 모델 다운로드나 정답 목록 재생성이 필요하지 않습니다. 웹의 두 단어/문장 모드는 이번 범위가 아닙니다.
- 11,844개 사례·98,251회 판정 및 74개 자모 변환에 대한 웹 기준값을 갱신했습니다. 입력 재생의 일치 검사이며 새로운 실녹음 정확도 평가는 아닙니다.

## 0.9.1-preview.4 — 2026-11-18

- Sentis 1에 `CreatePreparedAsync`를 추가했습니다. 외부 모델 파일은 백그라운드에서 읽고, GPU 생성·워밍업은 Unity 스레드에서 진행합니다. 준비가 끝난 인식기를 재사용하세요.
- 추론 스케줄을 프레임당 최대 128개 레이어·CPU 스케줄 시간 약 2ms로 조정했습니다. 이전 64개 제한으로 30fps에서 0.5초 입력 간격보다 늦게 완료되는 문제를 줄입니다. 단일 레이어 실행 시간과 GPU 초기 업로드는 이 시간 상한으로 나눌 수 없습니다.
- 모델·정답 목록·후처리 v5·연속 확인 규칙·오디오 창의 순서는 변경하지 않았습니다. 이번 통합 대상은 Flower이며 Unity 6/Sentis 2에는 적용하지 않습니다.

## 0.9.1-preview.3 — 2026-11-17

- `PronunciationListener.ListenFrom(AudioWindowBuffer)`로 앱이 유지하는 마이크의 PCM을 받습니다. 질문마다 버퍼와 판정 상태를 초기화하며, 질문 종료가 외부 마이크를 끄지 않습니다.
- 기존 `Listen()`의 마이크 소유 방식과 모델·정답 정책·비동기 GPU 추론은 유지합니다. 외부 입력 경로는 화분 프로젝트에 먼저 연결합니다.

## 0.9.1-preview.2 — 2026-11-12

- Sentis 1.x의 실시간 추론을 프레임별 64개 레이어/예약 시간 1ms로 분산하고 GPU 결과를 비동기로 읽습니다. 기존 동기 API와 시작 시 Warmup은 유지합니다.
- `IAsyncPhonemeRecognizer`, `RecognitionResult`, `PronunciationSession.TryAdvance`를 추가합니다. 리스너는 대기 중에도 마이크·제한 시간을 확인하고 완료된 오디오 창을 순서대로 처리합니다.
- 문항 전환·정지 후 늦은 결과를 버리고 진행 중 GPU 작업의 해제를 완료 이후로 미룹니다. 읽기/추론 실패 시 청취를 중단해 게임의 기존 입력 오류·재시도 경로로 전환하고, 프로젝트 어댑터가 다음 준비에서 실패한 모델을 재생성할 수 있도록 `IsFaulted`를 제공합니다.
- 오디오 유효성·순서·취소·재진입·시간 초과·실패 시 종료에 대한 검사를 추가합니다. 모델, v5 점수·정답 임계값, 2.5초 창/0.5초 간격, PNG 저장 코드는 변경하지 않습니다.

## 0.9.0-preview.1 — 2026-10-31

- 최종 3에포크 모델로 갱신하고 새 Release·SHA-256을 고정합니다. 문서 공용 폴더에 버전별 파일을 설치해 기존 2에포크 앱과 공존합니다.
- 웹의 `orthographic-word-context-v5`를 C#에 이식합니다. 문장 중간의 단어와 명시한 조사·서술형·인용 표현을 개별 후보와 비교합니다.
- 문장 중간 한 음절의 발음 일치, 동작어 대비, 부정 표현, 동음 후보 동점을 제한하고 서로 떨어진 정확한 정답이 여러 개면 마지막 단어를 선택합니다.
- 원본 인식 문장·기본 0.85 기준·2회 확인·2.5초 창·0.5초 간격을 유지합니다. 새로운 선택 이유와 비교 토큰 위치를 진단 결과에 포함합니다.
- 기존 v4 프로젝트 정답 JSON을 그대로 읽습니다. 정답 목록과 장면은 패키지 갱신으로 변경하지 않습니다.
- 웹의 11,804개 사례·98,494회 검사에 대한 C# 비교 자료와 문맥·합성어·기존 설정 호환 테스트를 갱신합니다.

## 0.8.9-preview.5 — 2026-10-30

- Windows Player 시작 씬에서 문서 공용 모델을 자동 확인·다운로드·검증한 뒤 원래 게임 씬을 로드합니다.
- 정상 설치 기록은 파일 메타데이터만 확인해 재사용하며 전체 해시는 다시 계산하지 않습니다.
- 설치 진행률, 취소, 실패 재시도, 종료를 표시합니다. Editor와 Player는 동일 설치기를 사용합니다.
- 초기 세팅이 빌드 시작 씬과 게임 씬 설정을 구성하며, 시작 씬 누락/지원하지 않는 빌드 대상은 빌드 오류로 안내합니다.

## 0.8.8-preview.7 — 2026-10-30

- Show initial setup progress in a centered Unity progress dialog, including the current download/verification phase, percentage and cancellation. Close it on completion, failure, cancellation, Play entry or domain reload.
- Show inference-engine installation as an indeterminate phase; UPM does not provide a download percentage. Setup still starts immediately from the menu without a settings panel.

## 0.8.8-preview.5 ? 2026-10-30

- Use one verified HuBERT model in the current Windows user Documents folder across projects. Initial setup downloads the published model when needed; no manual registration or project-local lookup.
- Run initial setup immediately from the menu without a separate panel; report progress through Unity Progress.
- Provide three unified menus: initial setup, speech testing and project-owned stage answers.
- Stream and verify downloads before atomic install; serialize concurrent installers and cancel stalled response reads. Store a verification receipt so runtime avoids hashing 3.85 GB on the game thread.
- Preserve web v4 matching, GPUCompute and project-specific 82/76/41 expressions. Retain unsaved answer edits through reload with Undo and close confirmation.

## 0.8.6 — 2026-09-12 (local distribution)

- Lower the music profile's 북채 threshold from 0.78 to 0.74; retain its whole-utterance floor of 0.65 and two-frame confirmation.
- Adjust 잡아 acoustic recovery to a minimum target log probability of -14 and maximum raw-transcript log gap of 13. Retain the 작아 contrast guard, phoneme/length limits, ordinary thresholds and two fresh confirming frames.
- Bundle profile `music_demo_2026_09_12` for both fresh installations and existing music integrations. Recognition code, model files, the other ten word policies and pronunciation guidance retain their existing behavior.
- 들어, 놓아, 놔 and 내려놔 still have known recognition failures. This update does not resolve the model's missing 놔 output token or loosen their competing-action checks.

## 0.8.5 — 2026-09-10 (local distribution)

- Add opt-in acoustic evidence for 잡아 only. Reuse the same Sentis inference and CTC sequence likelihoods for the target, raw decoded text and 작아; keep raw text/phonemes and two-frame confirmation intact.
- Recover four of five supplied adult recordings at the original replay timing, while rejecting both supplied 작아 recordings. Across four onset offsets, recover 15/20 positive replays and accept 0/8 negative replays; these are seven recordings, not 28 independent samples. Recording 47 still fails.
- No additional accepts in the evaluated 4,995 reference negatives, 698 existing child negatives or 180 new near-word controls. Existing false accepts remain, including early acceptance inside longer 잡아먹어/잡아당겨 sentences. Results are tuning checks, not unseen-speaker accuracy.
- Keep the other eleven answer policies and child model unchanged. Export acoustic support in local diagnostics. Withhold pronunciation criticism when acceptance depends on acoustic recovery; preserve raw differences and the presentation message 발음에 문제 없어요.
- PronunciationSession/PronunciationListener connect the evidence automatically; custom StreamingMatcher callers must supply current-frame evidence explicitly. Legacy recognizers and phoneme-only calls retain their previous decisions.

## 0.8.4 — 2026-09-10 (local distribution)

- Accept configured object prefixes before 잡아, 쳐, 때려, 연주해 and 내려놔. Prefix and verb evidence must not overlap; compare the remaining action to prevent an object name from inflating its score.
- Reduce 잡아 confirmation from three frames to two. Add calibrated short-input policies for 잡아, 때려, 연주해 and 내려놔 while retaining the normal sentence policy and competing-action checks.
- Add `OnFrameScoredDetailed`, `LastFrameScored`, recent frame history and local JSON diagnostic export with raw recognition, input levels, effective threshold and rejection reason.
- Keep the child acoustic model and reviewed pronunciation guidance. Update the bundled profile to `music_demo_2026_09_10`; ordinary catalogs without the new fields retain their previous policy.

## 0.8.3 — 2026-09-09 (local distribution)

- Show `발음에 문제 없어요.` when model review leaves no pronunciation hints to display, as requested for the presentation.
- Show filtered syllables as green `문제 없음` in the web UI; keep remaining hints for other syllables.
- Keep the internal withheld reasons, raw comparisons, answer decisions and the 0.8.2 music policy unchanged.

## 0.8.2 — 2026-09-09 (local distribution)

- Apply the revised nine-stage answer table; add 잡아, 연주해 and 내려놔, and remove 실로폰, 탬버린 and 북 as answers.
- Accept 때려 in stages 2 and 5, and 쳐 in stage 9, as well as their existing stages.
- Calibrate the new expressions using complete child recordings, synthetic word recordings and existing negative controls.
- Keep 내려놔 explicitly registered; 놔 alone does not satisfy the whole-utterance check for that longer expression.
- Retain removed object names and confusing different actions as comparison-only entries.
- Preserve the nine retained words' thresholds and confirmation counts, and the schema 3 reviewed pronunciation guidance.

## 0.8.1 — 2026-09-09 (local distribution)

- Withhold pronunciation guidance for frequent ASR confusions, unmeasured differences, insufficient evidence, and missing/mismatched model profiles.
- Bundle the child model error observations and connect them to Listener, music sessions and the editor test window.
- Share the same guidance review in Python and C#. Schema 3 adds RawKoreanFeedback and FeedbackReview; KoreanFeedback is now reviewed for display.
- Keep raw phoneme comparisons, answer scores, thresholds and confirmation timing unchanged.
- Show reviewed guidance in MusicPresentationLesson and the microphone test window.

## 0.8.0 — 2026-09-08 (local distribution)

- Bundle the music presentation policy (12 words, 9 stages), child matrix and vocabulary in package Resources.
- Add music setup, a stage selector in the microphone test window, and a ready-to-use MusicPresentationLesson.
- Add MusicPresentation.ApplyTo and MusicPresentationProfile.CreateSession for existing games.
- Reuse an installed child model; package updates carry the music policy without overwriting project JSON files.
- Include the September 7 per-word confirmation, whole-utterance and competing-action controls.
- Fix LessonExample compilation before an inference engine is installed.
- Retain existing listener events and ordinary base/child profiles.

This local artifact does not create or update a remote Git tag.
