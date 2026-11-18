# #5 + #3 통합 검증 결과와 남은 문제 (2026-11-18)

PR #5(`soundKind=AUTO` 자동 분기)와 PR #3(잡음·반주·화자 분리 전처리, 일반화 개선)을 이 순서로 `main`에 병합한 뒤 실서버로 검증한 결과다. 기능은 정상 동작하지만, 녹음 기본값을 AUTO로 바꾸면 허밍 품질이 떨어지는 문제가 확인됐다.

| 커밋 | 내용 |
|---|---|
| `2fe5f7c` | #5 병합 |
| `6f51db5` | #3 브랜치에 `main`(#4, #5) 반영 및 충돌 해결 |
| `273cb19` | #3 병합 |

## 1. 충돌 해결 내용

- `app/application/transcribe.py`: #4가 `execute()`를 `execute()` → `from_audio()`로 나눴고, #3은 옛 `execute()` 안에 전처리·보정 로직을 넣었다. 로직을 `from_audio()`로 옮겨 `/api/v1/audio-analysis`와 AUTO→HTI 경로에도 `enhance`·calibration이 적용되게 했다. 회귀 테스트 `test_from_audio_applies_enhancement_and_calibration_like_execute`를 추가했다.
- `app/api.py`: `soundKind`(#5)와 `enhance`(#3) 폼 파라미터를 모두 유지했다.

## 2. 검증 환경

- 유닛 테스트: 160개 통과, 4개 skip(RMVPE·SOME·HDemucs·Conv-TasNet 가중치 없음).
- 실서버: 통합본과 병합 전 `main`을 각각 uvicorn으로 띄워 같은 입력을 비교했다. 실제 `vocal-v4-final.pt` 체크포인트와 별도 venv의 Basic Pitch 0.4.0 ONNX 워커를 사용했다.
- 입력:
  - HumTrans dev-speakers `test` 분할 허밍 5곡(전부 남성 M04): 원본, 백색잡음 +10 dB, 합성 피아노 화음 반주 +5 dB
  - 합성 피아노 화음·선율, 무음, 음높이를 아는 합성 허밍(남성 48–55, 여성 60–67)
- 지표: 노트 F1(onset ±100 ms, 음높이 일치). 옥타브 무시 F1은 음높이 차이가 12의 배수이면 일치로 본다.
- 하지 않은 것: Docker 이미지 빌드, 여성·실사용 녹음 검증, Spring/프런트엔드 연동.

## 3. 기능 검증 (모두 통과)

- 기존 클라이언트(`soundKind`·`enhance` 생략): 200, HTI, `routing=HTI/USER_SELECTED`, `diagnostics.enhancement` 포함
- AUTO→HTI 경로에서도 `diagnostics.enhancement` 기록(충돌 해결 확인)
- `enhance`: `off`→`none`, `denoise`→`gtcrn`, `AUTO`(대문자)→정규화, `bogus`→422
- 피아노 화음 AUTO→`BASIC_PITCH/POLYPHONIC`(동시 onset 최대 5개), INSTRUMENT→Basic Pitch
- 무음 AUTO→422, `soundKind=BAD`→422
- `GET jsonUrl` 결과가 POST 응답(`routing` 포함)과 같음
- `/api/v1/audio-analysis` HUMMING·INSTRUMENT 정상

## 4. 문제

### 4.1 AUTO가 허밍을 Basic Pitch로 잘못 보낸다 (높음)

| 입력 | HTI로 간 수 | HUMMING F1(옥타브 무시) | AUTO F1(옥타브 무시) |
|---|---|---:|---:|
| 원본 | 3/5 | 0.491 | 0.430 |
| 백색잡음 +10 dB | **0/5** | 0.502 | **0.319** |
| 화음 반주 +5 dB | **0/5** | 0.472 | **0.193** |

- 잘못 보낸 경우 대부분이 `UNCERTAIN`이다. 원본 1곡(M04_0365)은 `POLYPHONIC`으로 판정됐다.
- Basic Pitch는 허밍에서 노트를 과하게 만든다. 화음 반주 입력에서는 정답 22–52개에 대해 77–186개를 냈다.
- `route_audio()`는 전처리 전 원본 신호로 판단한다. 그래서 잡음이나 반주가 섞인 허밍은 #3의 GTCRN/HDemucs 전처리를 받지 못하고 Basic Pitch로 간다. #3이 개선하려던 입력이 AUTO에서는 개선 경로를 타지 않는다.
- HTI-Server의 `soundKind` 기본값은 `HUMMING`이라 지금은 영향이 없다. backend #131은 녹음 API 기본값을 AUTO로 바꾸므로, backend #131과 frontend #114가 병합되면 실제 사용자 허밍에 적용된다.

권장:
1. backend #131·frontend #114 병합 전에 녹음 기본값을 `HUMMING`으로 두거나, AUTO 규칙을 보완한다.
2. 규칙 보완 후보: `UNCERTAIN`일 때 Basic Pitch 대신 HTI를 쓰기(음성 녹음 앱의 주 입력은 허밍), 전처리 후 신호로 판별하기, 주기성·배음 임계값을 잡음 섞인 허밍으로 다시 맞추기.
3. 잡음·반주 섞인 실제 허밍을 AUTO 회귀 테스트 세트에 넣는다.

### 4.2 남성 허밍 출력이 한 옥타브 내려갔다 (동작 변경, 의도된 수정)

| 입력 | 정답 | 병합 전 `main` | 통합본 |
|---|---|---|---|
| 합성 남성 허밍 | 48 50 52 53 55 … | 60 62 64 65 67 … (+12) | 48 50 52 53 55 … (정확) |
| 합성 여성 허밍 | 60 62 64 65 67 … | 72(유령 노트) 60 62 … | 60 62 64 65 67 … (정확) |
| HumTrans 남성 5곡 | 라벨 | 라벨과 같은 옥타브 | 라벨보다 −12 |

- #3은 실제로 낸 음높이를 출력한다. HumTrans는 남성 허밍을 한 옥타브 위로 라벨링했으므로, HumTrans 기준 정확한 음높이 F1은 0.525 → 0.004로 보인다. 옥타브를 무시하면 0.530 → 0.491이다.
- 사용자에게는 같은 허밍이 이전보다 한 옥타브 낮게 찍힌다. 프런트엔드 피아노롤 기본 스크롤 위치, 코드 추천 음역 가정을 확인해야 한다.
- HumTrans 라벨로 하는 평가는 남성 클립의 옥타브 규칙을 맞춘 뒤 비교해야 한다.

### 4.3 반주·화자 분리는 기본 배포에서 동작하지 않는다 (중간)

- `torchaudio`는 `benchmark` extras에만 있고 Dockerfile은 `.[train]`만 설치한다.
- `artifacts/checkpoints/hdemucs/hdemucs_high_trained.pt`, `artifacts/checkpoints/convtasnet/conv_tasnet_base_libri2mix.pt`는 저장소에 없다.
- 검증 서버에서 `enhance=vocal`, `enhance=speaker` 모두 `gtcrn`으로 대체됐다. `auto`도 HDemucs로 가지 않는다.
- `HTI_AUDIO_ENHANCEMENT.md`의 반주(22.73% → 82.93%)·화자(58.06% → 86.75%) 수치는 기본 이미지에서 재현되지 않는다. 해당 문서에 필요 조건을 명시하거나, 이미지에 의존성과 가중치를 포함해야 한다.

### 4.4 이번 표본에서는 잡음 제거 효과가 보이지 않았다 (참고)

옥타브 무시 F1, 병합 전 `main` → 통합본: 원본 0.530 → 0.491, 백색잡음 0.504 → 0.502, 화음 반주 0.466 → 0.472. 남성 5곡, 합성 잡음이라 일반화할 수 없다. 원본에서 2곡(M04_0132 0.211 → 0.179, M04_0469 0.791 → 0.653)은 떨어졌다.

### 4.5 기타 (낮음)

- `TranscribeAudio.from_audio()`의 `except TypeError` 재시도: 추출기 내부에서 난 TypeError도 인자를 줄여 다시 실행한다. 원래 에러가 가려지고 추론이 최대 3번 돈다.
- PR #3 본문의 `vocal-v4-multicorpus.pt` SHA-256이 틀렸다. 실제 값은 `bbe8f056bd38e91b9e25af5d9d3543416c98a92e81cd5b15b05304235902b066`이다. 저장소 문서와 리포트의 해시는 맞다.
- 합성 피아노 단선율은 AUTO에서 `BASIC_PITCH/PERCUSSIVE`로 가고, Basic Pitch가 배음을 별도 노트(74, 76, 79, 91)로 냈다.
- HTI-Server에는 CI 체크가 없어 이번 두 PR 모두 자동 테스트 없이 병합됐다.
