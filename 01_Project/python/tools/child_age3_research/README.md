# 3세 자모 전사 실험 도구

학습 목록과 순서가 같은 상태에서 3세 음성의 속도 변형과 3세 손실 제거를 비교한다. 저장소 밖으로 원음을 배포하거나 현장 모델을 교체하지 않는다.

## 재현 조건

이 모듈은 프로젝트의 기존 Huge 자모 v2 학습과 가중치 실험을 사용한다. `prepare.py`에 명시된 선행 실험의 고정 소스와 입력 목록, 검증된 1,000회 준비 저장본이 필요하다. 기존 실험의 `code`, `tools`, `input`, 저장본을 고치지 않는다. 작업은 별도 실험 폴더에서만 수행한다.

- 새 실험의 `tools/`에 이 모듈을 스냅샷으로 복사한다. 실험별 입력인 `source-commit.txt`, `deadline.txt`, `policy-check.json`, `decision.json`은 실험 폴더에 보관한다. 시간 제한은 유닉스 초 단위다.
- `policy-check.json`은 현재 선택 파일, 버전 정책, 전체 화자 제외 목록과 태그 제외 ID를 네 분할에서 대조한 결과와 각 매니페스트 해시를 담는다. 학습 입력은 기존 변환 결과를 그대로 재사용한다.
- 서버의 프로젝트 환경에서 `python -B tools/prepare.py`로 새 실험 폴더에 파생 실행 코드를 만들고 `python -B engine/verify.py`로 준비 저장본과 결정적 학습 재개를 검사한다. `python -B tools/endpoints.py --controls`는 기존 네 조건과 두 평가 분할을 대조한다.
- `bash tools/run.sh`는 조건별 학습·개발 검증을 모두 끝낸 뒤 테스트를 진행하고 최종 집계를 생성한다. 각 실행은 중복 잠금을 사용한다. 중단 원인을 확인한 뒤 같은 명령으로 확정된 저장본부터 재개할 수 있다. 시간 제한을 넘으면 학습을 중단한다. 학습 중 `pause.request`가 있으면 다음 학습 단계에서 저장 후 중단한다.
- `python -B tools/probe.py`는 개발 검증에서 녹음별 차이를 재계산하고 화자별 공식 결과가 재현된 모델만 집계한다. 다른 모델 학습에 예측값을 제공하지 않는다.
- PC의 `python -B tools/audit.py`는 별도로 기록된 청취 자료를 읽어 대조 페이지와 보조 통계를 만든다. `observations.json`의 집계만 서버 보고서에 사용한다. 원음, 개별 청취 기록과 정답 문장 목록은 업로드하지 않는다.
- 추가 청취는 `blind_pairs.choose()`가 검증 목록에서 두 연령의 공통 문장을 뽑는다. 먼저 청취 결과를 기록하고, 서버의 `python -B tools/sample_model.py`로 지정한 해시 48개의 기존 모델 출력을 검증한다. PC에서 `python -B tools/blind_pairs.py`로 선정 순서를 재현하고 결과를 비교한다. `blind-summary.json`은 두 집단의 수치만 포함한다.
- 서버의 `python -B tools/sync.py --server`가 집계와 보고서를 갱신한다. PC의 `python -B tools/sync.py --once`는 기존 SSH 별칭을 사용해 최신 집계를 한 번 읽는다. `--notify`는 로컬 설정의 원래 대화에만 완료 또는 확인 요청을 한 번씩 등록한다. `stop-client.request`와 `stop-server.request`는 각 보고 프로세스에만 적용된다.

## 검사

이 도구 폴더에서 `python -B -m unittest discover -v`를 실행한다. 파형 길이와 주파수, 학습 데이터 한정 적용, 가중치 합, 화자 재추출 분포와 판단 조건을 확인한다. 전체 학습 검증은 별도 서버와 승인된 실험 입력이 필요하다. 학습 데이터나 실행 결과는 Git에 추가하지 않는다.
