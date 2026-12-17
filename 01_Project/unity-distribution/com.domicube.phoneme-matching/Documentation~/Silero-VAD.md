# 답변 종료 시 발화 여부 판정 (Sentis 1)

`0.9.4-preview.9`은 Silero VAD 6.3을 이용하는 별도 CPU 분석기를 제공한다.
STT 정답 판정이나 원본 PCM을 자르거나 음소거하지 않는다. 자동으로 기존 Listener에 끼어들지도 않는다.
호스트 앱은 문항별 생명주기와 최종 결과 처리를 연결해야 한다. Unity 2022.3 / Sentis 1.2에서 검증한다.

## 연결

1. 콘텐츠 시작 전 `await SileroSpeechActivityBackend.CreatePreparedAsync(token)`으로 준비한다.
2. 새 답변마다 `SpeechActivitySession.Reset()`.
3. **동일한 답변 구간의 16 kHz mono float PCM**을 `Append(pcm)`으로 전달한다. 별도 마이크를 열지 않는다.
4. Unity 메인 스레드의 `Update`에서 `Tick()` 호출. CPU 작업을 예약하고 완료 여부를 조회하며 결과를 기다리며 메인 스레드를 막지 않는다.
5. Pause는 마지막 PCM을 전달한 뒤 `EndSegment()`. 재개 시 기존 세션을 유지하고 PCM을 이어서 전달한다. 새 구간은 Silero의 문맥·순환 상태만 초기화한다.
6. 제한 시간 종료 후 **마지막 STT 결과까지 처리**한다. 정답이면 기존대로 즉시 성공. 정답이 없고 캡처가 완전하면 `CompleteInput()` 후 `IsComplete`까지 Tick하고 `Snapshot()`을 판정에 사용한다.
7. 문항 이동/취소는 `Reset()`. 이미 실행된 이전 세대의 결과는 버린다. 콘텐츠 시스템 해제 때 `Dispose()`.

`incorrect`: 유효한 발화가 있지만 정답 미확정. `no_response`: 정상 캡처·전체 분석이 끝났으나 발화 미감지.
`uncertain`: 짧은 발화 후보 또는 심한 클리핑 — 연구자 확인 대상으로 남기고 무반응으로 확정하지 않는다.
`error`/`pending`는 아동의 오반응·무반응으로 기록하지 않는다.
기존 `PronunciationListener.OnTimedOut`은 호환성을 위해 그대로 제공한다. 호스트가 최종 VAD 완료를 기다린 뒤 결과를 분류한다.

기본값: 시작 확률 0.5, 유지 확률 0.35, 연속 발화 최소 96ms, 클리핑 샘플 비율 5% 초과 시 보류.
이 값은 초기 운영값이며 아동의 짧은 발화·실제 교실 소음에서 민감도/오분류율을 별도 검증해야 한다.
VAD는 **누가 말했는지** 구분하지 않으므로 선생님·NPC·배경 대화도 발화로 감지할 수 있다.
STT 인식 실패도 오반응으로 분류될 수 있어 임상적인 정오 판정과 동일하지 않다.

## 실행 및 배포

- 모델: `Runtime/Resources/DomiCube/SileroVad16k.bytes` (1,264,357 bytes).
- Sentis CPU backend, 512샘플(32ms)+64샘플 문맥, 상태 `[2,1,128]`.
- 낮은 프레임에서도 처리가 밀리지 않도록 Tick당 최대 4개 chunk(128ms)를 CPU 작업 의존성으로 연결한다. 결과를 기다리며 메인 스레드를 막지 않으며, 모델 가중치를 공유하는 작은 CPU worker 4개를 준비 때 한 번 생성·워밍업한다.
- 정상 60/90Hz에서는 필요한 chunk만 예약한다. 15Hz에서도 입력을 따라잡도록 구성했지만, 장시간 8Hz 미만이거나 CPU 자체가 과부하인 환경의 완료 시간을 보장하지는 않는다.
- Sentis 1.2의 공개 로더가 FileStream만 지원하므로 준비 시 임시 파일로 읽고 즉시 닫아 삭제한다. 매 답변마다 다시 로드하지 않는다.
- GPU STT 모델과 독립적이며 추가 3.85GB 모델 다운로드가 필요 없다.
- 기존 마이크/녹음 소유권과 저장 경로는 유지한다.
- 이 변경은 **패키지 코드와 앱 빌드 업데이트**이다. 기존의 음성 모델 다운로드/업데이트 버튼은 STT 가중치만 갱신하므로 이 코드를 설치하지 않는다.
- 본 버전의 실구현은 Sentis 1 전용. Sentis 2/Inference Engine에는 별도 backend가 필요하다.
- CPU `AsyncReadbackRequest()`와 `FlushSchedule(false)`는 Sentis 1.2에서 동기 대기하므로 사용하지 않는다. `IsAsyncReadbackRequestDone()`으로 두 출력의 완료를 확인한 뒤 읽는다.

## 출처 및 재생성

[Silero VAD](https://github.com/snakers4/silero-vad), PyPI `silero-vad==6.3`, MIT.
재배포 라이선스 전문은 [Silero-LICENSE.txt](Silero-LICENSE.txt)에 포함한다.

- wheel SHA256: `4ac390372ab796e13051684f3f61bb87e2ee49ed947626285f4d55a19e6a3b90`
- 원본 `silero_vad_16k_op15.onnx` SHA256: `59892301a48e373121ff29ef512598b4e5ff7ebba1a461e05d490fb3c21b354b`
- 배포 `.bytes` SHA256: `b889eba915039b6529643dec957abebe28fc81a54a92ef5e650ac01f1f1cd7f8`

소스 저장소의 `python/build/prepare_silero_sentis_input.py --source <원본.onnx> --output <고정shape.onnx>`를 실행한다.
`input=[1,576]`, `state=[2,1,128]`, `sr=16000` 상수만 고정하며 가중치는 변경하지 않는다.
Unity 2022.3 / Sentis 1.2 Editor에서 다음 변환을 실행하고 생성 파일을 위 `.bytes` 경로로 복사한다.

```csharp
var model = new Unity.Sentis.ONNX.ONNXModelConverter(true).Convert(onnxPath, System.IO.Path.GetDirectoryName(onnxPath));
Unity.Sentis.ModelWriter.Save(outputPath, model);
```

2026-12-05 로컬 변환 검증: 무음 10초, 난수 잡음 10초, 기존 오디오 3개(총 936 chunk)의
ONNX Runtime 대비 최대 확률 차이 0.000004 이하. CPU 동기 벤치마크 평균 0.33~0.52ms/chunk.
이는 이 PC의 변환 일치성·소규모 실행 측정이며 HMD 프레임 성능이나 아동 무반응 판정 정확도를 보장하는 수치가 아니다.
