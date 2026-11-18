# HTI MIDI Service

허밍이나 단선율 노래 녹음을 분석해 `adlips-backend-v1`과
`narackrock_frontend_v1`에서 사용하는 MIDI 노트 JSON으로 변환하는 독립 FastAPI
AI 서버다. 제품 UI는 제공하지 않으며 HTTP API로만 사용한다. 기존 두 프로젝트는
수정하지 않는다.

기본 추론기는 현재 고정 테스트 성능이 가장 높은 v4 factorized 신경망이며, 모델을
불러올 수 없을 때만 YIN으로 자동 전환한다.

`training/`에는 보컬 모델을 먼저 학습하기 위한 데이터 검증, 전처리, 프레임 라벨 생성,
PyTorch 학습·평가, 체크포인트 및 PyTorch Export 내보내기 파이프라인이 포함되어 있다.
첫 버전은 반주 없는 한 명의 보컬을 대상으로 하며, 이후 한 번에 한 악기만 입력된다고
가정하고 악기별 모델을 추가한다.

## 실행

필수 조건:

- Python 3.11 이상
- FFmpeg

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,train]'
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

API 명세는 `http://localhost:8000/docs`, 상태와 실제 활성 엔진은 `GET /health`에서
볼 수 있다. 모델 로딩 실패는 기본적으로 서버 시작 실패로 처리한다. 강제로 YIN을
쓰려면 `HTI_PITCH_ENGINE=yin`, 장애 시 낮은 성능의 YIN fallback을 명시적으로
허용하려면 `HTI_ALLOW_YIN_FALLBACK=true`, 다른 체크포인트를 쓰려면
`HTI_MODEL_PATH`를 지정한다.

Docker로 실행할 수도 있다.

```bash
docker build -t hti-midi-service .
docker run --rm -p 8000:8000 -v "$PWD/data:/service/data" hti-midi-service
```

### 음향 보정 v4 연구용 가중치 사용

남성 허밍의 실제 발성 음높이에 맞춰 출력층을 학습한 후보를 별도로 보존한다.
기존 `vocal-v4-final.pt`와 서버 기본값은 교체하지 않았다.

- 가중치: `artifacts/checkpoints/humtrans-acoustic-v4/vocal-v4-acoustic.pt` (1,513,225 bytes)
- SHA-256: `bb49739ed3469cf7880a01ea8a8e5cd0d4dc2ac9dcff1e9084fca9210ec7af2e`
- 형식: PyTorch 체크포인트. `modelState`, `config`, `sequenceDecoder`를 포함하며
  별도 발성 보정기(`voicingRefiner`)는 사용하지 않는다.
- 원본: `artifacts/checkpoints/humtrans-max-v4-factorized/vocal-v4-final.pt`.
  SHA-256은 `5b2c27a2bd93833984cdd30a81de992f194a2a1fac6a9d6e471caf17845ee888`이다.
- HumTrans의 `CC BY-NC 4.0` 조건에 따라 비상업적 연구·평가용으로 사용한다.
  자동 라벨에 사용한 외부 모델의 이용 조건도 상업 사용 전에 확인해야 한다.

저장소 루트에서 위 실행 절차의 의존성을 설치한 뒤 체크섬을 확인하고 실행한다.
다음 환경변수는 **이 명령으로 시작하는 서버에만** 적용된다.

```bash
shasum -a 256 artifacts/checkpoints/humtrans-acoustic-v4/vocal-v4-acoustic.pt

HTI_PITCH_ENGINE=neural \
HTI_ALLOW_YIN_FALLBACK=false \
HTI_MODEL_PATH="$PWD/artifacts/checkpoints/humtrans-acoustic-v4/vocal-v4-acoustic.pt" \
HTI_HYBRID_REFINEMENT=false \
HTI_LOW_REGISTER_REFINEMENT=false \
HTI_NORMALIZE_QUIET_INPUT=false \
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

다른 터미널에서 상태와 WAV 변환을 확인한다. `sample.wav`는 실제 입력 파일로 바꾼다.

```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/api/v1/clips/42/hti-transform \
  -F audio=@sample.wav -F bpm=120 -F ppq=480
```

평가 조건을 유지하려면 하이브리드·저음 보정·작은 입력 증폭을 모두 꺼야 한다.
하이브리드를 켜면 PESTO/YIN 등이 학습본 출력을 추가로 바꾸므로 아래 지표와 다른 경로다.
`HTI_NORMALIZE_QUIET_INPUT`의 서버 기본값은 `true`이며, 연구용 실행에서만 `false`로
지정한다. 체크포인트 경로만 지정하는 것으로는 평가 조건이 재현되지 않는다.
`/health`의 엔진명은 원본과 동일한 `hti-vocal-neural-v4`이므로 가중치 구분에는
`HTI_MODEL_PATH`와 체크섬을 사용한다. 서버는 자동으로 장치를 선택한다.

동일한 옵션으로 CPU에서 직접 추론하려면 다음과 같이 로드한다.

```python
from app.domain.models import AudioBuffer
from app.infrastructure.neural_pitch_extractor import NeuralPitchExtractor
from training.audio import load_pcm16_wav

extractor = NeuralPitchExtractor(
    "artifacts/checkpoints/humtrans-acoustic-v4/vocal-v4-acoustic.pt",
    device="cpu",
    hybrid_refinement=False,
    low_register_refinement=False,
    normalize_quiet_input=False,
)
samples, sample_rate = load_pcm16_wav("prepared-mono-22050.wav")
track = extractor.extract(AudioBuffer(samples, sample_rate, len(samples) / sample_rate))
```

직접 입력은 **22,050 Hz·모노·16-bit PCM WAV**로 준비한다.
API를 사용하면 FFmpeg가 이 변환을 수행한다.

#### 평가 결과와 한계

아래는 동일한 테스트 50클립(남성 M05·여성 F05 각 25개)을 WAV에서 새로 추론한 결과다.
**pYIN/PESTO로 자동 음향 보정한 잠정 라벨 기준**이며, 사람이 청취 검수한 정확도나
일반적인 남녀 성능이 아니다. 불확실한 라벨도 포함해 전체 클립을 집계했다.

| 지표 | 기존 v4 | 음향 보정 학습본 |
|---|---:|---:|
| 남성 음높이 정확도 | 18.82% | 50.26% |
| 여성 음높이 정확도 | 81.13% | 79.36% |
| 전체 음높이 정확도 | 52.76% | 66.11% |
| 전체 무음 구간 오검출률 | 19.70% | 15.02% |
| 전체 발성 재현율 | 83.41% | 76.12% |
| 전체 발성 F1 | 86.21% | 82.82% |

남성 50% 이상·전체 무음 오검출 17.5% 이하 목표는 이 잠정 라벨에서만 달성했다.
기존 악보 라벨 기준으로는 남성 37.36%에서 10.25%로 하락한다. 발성 누락도 늘었으므로
자동으로 운영 모델을 교체하지 않는다. 별도 무음·백색잡음 12클립에서는 두 모델 모두
노트 오검출이 0개였다. 테스트는 이번 학습·검증에서 제외했지만, 원래 v4의 사전학습에서
평가 화자·곡이 겹쳤을 가능성은 배제하지 못했다.

보존한 평가 요약은
[`artifacts/reports/humtrans-acoustic-v4-summary.json`](artifacts/reports/humtrans-acoustic-v4-summary.json)이다.
로컬 학습·평가 상세는 `artifacts/exports/exp/acoustic-v4-training/`에 있지만,
이 실험 디렉터리와 입력 데이터는 Git 관리 대상이 아니므로 새 클론에는 포함되지 않는다.
가중치 파일은 `.gitignore` 예외로 보존 대상에 포함했다.

원본 v4로 돌아가려면 이 서버를 중지하고 추가 환경변수 없이 기존 실행 절차로 시작한다.
셸에서 별도로 `export`한 설정이 있다면 먼저 해제한다.

## API

### `POST /api/v1/clips/{clipId}/hti-transform`

양의 정수 `clipId`와 오디오를 받아 MIDI JSON으로 변환한다. 프론트엔드는
`FormData`, 백엔드는 multipart HTTP 요청으로 같은 API를 호출할 수 있다.

`multipart/form-data` 필드:

| 필드 | 기본값 | 설명 |
|---|---:|---|
| `audio` | 필수 | WAV, WebM, MP3, MP4/M4A, OGG, FLAC |
| `bpm` | 120 | 20–300 |
| `ppq` | 480 | 기존 프로젝트의 PPQ |
| `velocity` | 100 | 1–127 |
| `quantize` | 0 | 0, 4, 8, 16, 32 |
| `min_note_ms` | 80 | 30–1000ms |

```bash
curl -X POST http://localhost:8000/api/v1/clips/42/hti-transform \
  -F audio=@sample.wav \
  -F bpm=120 \
  -F ppq=480
```

응답의 `midiNotes`는 기존 백엔드의 `MidiNoteRequest`와 동일하다.

```json
{
  "clipId": 42,
  "status": "COMPLETED",
  "jsonUrl": "/api/v1/clips/42/hti-transform",
  "bpm": 120,
  "ppq": 480,
  "durationMs": 1250,
  "durationTick": 1200,
  "midiNotes": [
    {
      "pitch": 60,
      "startTick": 0,
      "durationTick": 480,
      "velocity": 100,
      "effectType": null,
      "effectParams": {}
    }
  ],
  "diagnostics": {
    "engine": "hti-vocal-neural-v4",
    "noteCount": 1
  }
}
```

각 결과는 `data/transcriptions/clip-{clipId}.json`에 원자적으로 저장된다. 같은
`clipId`를 다시 변환하면 최신 결과로 교체되며, `GET
/api/v1/clips/{clipId}/hti-transform`으로 결과 JSON을 다시 받을 수 있다. 존재하지
않는 결과는 404를 반환한다.

## 처리 흐름

1. 프론트 또는 백엔드가 오디오를 multipart 요청으로 전송한다.
2. FFmpeg가 22.05kHz mono PCM으로 정규화한다.
3. v4 신경망과 보정된 발성 판정기가 프레임별 pitch와 onset 후보를 추출한다.
4. segmenter가 무성 구간, pitch 변화, 재발음을 기준으로 note event를 만든다.
5. 초 단위를 프로젝트 BPM/PPQ 기준 tick으로 변환한다.
6. clip ID별 JSON을 저장하고 호출자에게 결과를 반환한다.

## 테스트

```bash
python -m unittest discover -s tests -v
```

테스트는 clip 기반 JSON 계약, tick 변환, 양자화, 신경망/YIN pitch 추적,
FFmpeg 디코딩, 원자적 파일 저장, HTTP 업로드 및 결과 조회를 검증한다.

## 모델 학습 파이프라인

학습 의존성을 설치하고 합성 데모 데이터로 전체 파이프라인을 점검할 수 있다.

```bash
python3 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -e '.[dev,train]'
python -m training.cli make-demo --output-dir data/training/demo
python -m training.cli validate --manifest data/training/demo/manifest.jsonl
python -m training.cli prepare \
  --manifest data/training/demo/manifest.jsonl \
  --output-dir data/training/cache/demo
python -m training.cli train \
  --index data/training/cache/demo/index.jsonl \
  --output-dir artifacts/checkpoints/demo \
  --epochs 1 --device cpu
```

실제 데이터 매니페스트 규격, 권리 정보, 가수 단위 split 정책과 전체 명령은
[`training/README.md`](training/README.md)에 정리되어 있다.

### 완료된 실제 데이터 학습

공식 HumTrans의 실제 허밍 400개(88.92분, 9,988노트)와 보정 onset/offset 라벨을
사용해 30 epoch 학습을 완료했다. 학습·검증·테스트 가수는 서로 겹치지 않는다.
50개 테스트 결과는 Raw Pitch Accuracy 0.460, Voicing F1 0.889, Onset F1 0.703이다.
동일 테스트셋에서 240개 모델보다 세 지표가 모두 개선됐다. 신경망 onset/voicing과
구간 중앙값 YIN pitch를 결합한 실험은 Raw Pitch Accuracy가 0.462에서 0.455로
낮아져 기본 경로에는 사용하지 않는다.

추가로 CREPE tiny, RMVPE, PESTO, FCPE를 같은 검증·테스트 분할에서 비교했다.
음높이 정확도와 CPU 속도는 FCPE가 45.55%, 실시간 대비 28.75배로 가장 좋았고,
Voicing F1과 전체 정확도는 PESTO가 각각 89.70%, 55.56%로 가장 좋았다. 직접 학습한
400개 모델의 같은 테스트셋 음높이 정확도 46.21%는 네 사전학습 모델보다 소폭 높았다.
세부 결과는
[`artifacts/benchmarks/f0-400/report.json`](artifacts/benchmarks/f0-400/report.json)에
기록되어 있다.
아직 제품 배포 수준은 아니며 모델과 데이터는 HumTrans의 `CC BY-NC 4.0` 조건에
따라 비상업적 연구·평가 용도로만 사용한다. 고정 결과와 체크섬은
[`artifacts/reports/humtrans-expanded-v4-400.json`](artifacts/reports/humtrans-expanded-v4-400.json)에
기록되어 있다. 이전 80개·240개 결과도 비교용으로 보존한다.

### 최대 데이터 v3 결과

수정 라벨이 있는 HumTrans 7,641개를 모두 준비했다. 고정 검증·테스트 녹음 각
50개를 제외한 7,541개, 약 28.58시간을 학습에 사용했다. v3 모델은
depthwise-separable 주파수 인코더와 dilated temporal residual block을 사용하며
361,595개 파라미터를 갖는다. 같은 화자의 다른 녹음은 학습에 포함되므로 이 평가는
화자 독립이 아니라 녹음 독립 평가다.

검증셋에서 발성 F1 0.80 이상을 유지하면서 RPA를 최대화해 3프레임 음높이 평활화,
3프레임 발성 평활화, 발성 임계값 0.05를 선택했다. 최종 고정 테스트 50개 결과는
Raw Pitch Accuracy **60.35%**, Voicing F1 **81.02%**다. 기존 400개 모델의
46.21%보다 14.13%p 개선되어 1차 목표 60%를 넘었다. 체크포인트와 배포용 모델은
각각 `artifacts/checkpoints/humtrans-max-v3/vocal-v3-final.pt`와
`artifacts/exports/humtrans-max-v3/vocal-v3.pt2`에 있다. 전체 조건, 비교 결과,
체크섬은
[`artifacts/reports/humtrans-max-v3.json`](artifacts/reports/humtrans-max-v3.json)에
기록했다.

### 무음·잡음 오검출 억제 결과

같은 고정 검증 50개에서 임계값을 선택한 뒤, 고정 테스트 50개로 발성 판정을 다시
비교했다. 기존 신경망의 음높이 출력을 바꾸지 않고 발성 임계값 재조정, 짧은 활성
구간 제거, YIN 주기성 신뢰도 게이트를 순서대로 적용했다.

| 방식 | 발성 F1 | 전체 정확도 | 무음 오검출률 | 발성 포함 음높이 정확도 |
| --- | ---: | ---: | ---: | ---: |
| 기존 | 81.02% | 44.80% | 83.34% | 60.35% |
| 임계값 재조정 | 86.29% | 55.54% | 51.69% | 59.54% |
| 시간축 후처리 | 86.54% | 56.03% | 50.29% | 59.53% |
| YIN 주기성 게이트 | **87.48%** | **58.12%** | **44.41%** | 59.52% |

선택된 설정은 발성 임계값 0.15, 꺼짐 임계값 0.1125, YIN 주기성 0.8,
신경망 확신도 우회 0.5, 최소 발성 길이 5프레임이다. 무음 오검출률은
**38.93%p**, 분당 오검출 프레임은 1,533.5에서 817.2로 **46.7%** 줄었다.
대신 발성 포함 음높이 정확도는 0.83%p, 발성 재현율은 2.62%p 낮아졌다. 음높이
분류기 자체의 정확도는 바뀌지 않으며, 차이는 일부 저확신 발성 프레임을 무음으로
거른 결과다. CPU 처리 속도는 기존 실시간 대비 225.9배에서 YIN 계산을 포함해
71.3배로 낮아졌지만 여전히 실시간보다 충분히 빠르다.

이후 음성 확률, YIN 주기성, 상대 음량, 음높이 확신도를 입력으로 받는 작은
utility refiner를 학습했다. 음높이를 이미 틀린 유성 프레임은 판정기 손실에서
제외하고, 정확한 음높이 프레임과 무음 프레임을 직접 구분하도록 전체 정확도 목적을
사용했다. 고정 테스트 결과는 전체 정확도 **66.08%**, Voicing F1 **89.56%**,
무음 오검출률 **15.44%**다. v3 원본과 이전 게이트 모델은 비교와 재보정을 위해
보존한다. 70% 목표 실험 전체는
[`artifacts/reports/humtrans-max-v3-target70.json`](artifacts/reports/humtrans-max-v3-target70.json),
이전 게이트의 상세 수치는
[`artifacts/reports/humtrans-max-v3-voicing-gate.json`](artifacts/reports/humtrans-max-v3-voicing-gate.json)에
기록했다.

### 음이름·옥타브 분리 v4 결과

같은 학습 7,541개를 사용해 음이름과 옥타브를 분리 예측하는 v4 모델을 재학습하고,
검증셋에서만 임계값과 후처리를 선택했다. 고정 테스트 50개 결과는 음높이 정확도
**55.80%**, 크로마 정확도 **64.77%**, Voicing F1 **89.38%**, 전체 정확도
**66.45%**, 무음 오검출률 **14.28%**다. CPU 기준 처리 속도는 실시간 대비
**82.12배**다. 전체 정확도는 v3의 66.08%보다 0.37%p 높지만 목표 70%에는
3.55%p 미달했다.

따라서 서버 기본 체크포인트는
`artifacts/checkpoints/humtrans-max-v4-factorized/vocal-v4-final.pt`다. 요약 결과는
[`artifacts/reports/humtrans-max-v4-factorized-summary.json`](artifacts/reports/humtrans-max-v4-factorized-summary.json),
검증 선택과 모든 비교 결과는
[`artifacts/reports/humtrans-max-v4-factorized-voicing.json`](artifacts/reports/humtrans-max-v4-factorized-voicing.json)에
기록했다.

이 체크포인트 역시 HumTrans 라이선스 때문에 현재는 비상업적 연구·평가에만 사용할
수 있다. 상업 배포 전에는 상업 이용 가능한 데이터로 재학습해야 한다.

### 실제 마이크 허밍·distillation v7 실험

노트북 내장 마이크로 자유롭게 녹음된 MTG-QBH 118개 중 음역과 교사/YIN 합의
조건을 통과한 117개를 준비했다. 녹음 92개(0.70시간)는 학습에 사용하고 25개
(0.18시간)는 학습에서 제외했다. 공개 메타데이터에 참가자 ID와 성별이 없으므로
이 분리는 녹음 단위이며 화자 단위라고 볼 수 없다. 또한 MTG 테스트 정답은 기존
모델과 고신뢰 YIN의 합의로 생성한 보조 정답이므로 독립적인 절대 정확도가 아니라
도메인 적응 전후 비교 지표로만 사용한다.

기존 HumTrans 모델을 고정 교사로 사용하고 pitch/chroma/octave head만 한 epoch
학습했다. 기존 검증셋 음높이는 81.756%에서 81.753%로 사실상 유지됐고, 학습에서
제외한 MTG 마이크 허밍은 43.554%에서 55.276%, 별도의 화자 분리 MIR-QBSH 저음
허밍은 29.038%에서 47.295%로 개선됐다. 반면 원래 고정 HumTrans 테스트에서는
전체 정확도가 66.448%에서 66.011%, 남성 음높이가 34.081%에서 32.430%로
낮아졌다. 따라서 v7은 저음·마이크 허밍 연구용 전문 모델로 보존하며 서버 기본값은
v4를 유지한다. 자세한 결과는
[`artifacts/reports/humtrans-mir-mtg-distilled-v7-summary.json`](artifacts/reports/humtrans-mir-mtg-distilled-v7-summary.json)에
기록했다. MTG-QBH는 내부 비상업 연구 용도만 허용되므로 이 모델도 상업 배포에
사용할 수 없다.

## 현재 범위와 한계

- 한 번에 한 명이 부르는 단선율 입력을 대상으로 한다.
- 반주가 섞인 노래는 먼저 보컬 분리가 필요하다.
- 같은 pitch의 부드러운 재발음이나 강한 비브라토는 baseline에서 오검출될 수 있다.
- 60초 및 25MB 제한이 있다.
- JSON 결과 파일에는 원본 오디오를 저장하지 않는다.

## 원본 오디오의 추천용 노트 분석

Spring에서 `POST /api/v1/audio-analysis`를 호출한다. multipart에 `audio`,
`soundKind` (`HUMMING` 또는 `INSTRUMENT`), `bpm`, `ppq`, `offsetMs`,
`durationMs`를 넣는다. 클립 구간을 디코딩한 뒤 선택한 추출기 하나만 실행한다.
단선율 허밍에는 기존 HTI, 악기에는 Basic Pitch ONNX가 사용된다. 음이 겹치는
악기 입력은 여러 노트 이벤트로 그대로 반환한다. 결과의 `midiNotes`와
`engineVersion`은 Spring에서 원본 클립에 연결해 저장한다. 이 엔드포인트는
변환 파일을 별도로 남기지 않는다.

기존 Python 환경과 별도로 Basic Pitch 실행 환경을 만든다.

```bash
python3.11 -m venv .venv-basic-pitch
sh workers/install-basic-pitch.sh .venv-basic-pitch/bin/python
HTI_BASIC_PITCH_PYTHON="$PWD/.venv-basic-pitch/bin/python" .venv/bin/uvicorn app.main:app --port 8000
```

컨테이너에서는 `docker build --build-arg HTI_INSTALL_BASIC_PITCH=1 -t hti-midi-service .`
로 워커를 포함한다. `HTI_INSTALL_BASIC_PITCH=0`으로 빌드하면 허밍 전용 이미지가 된다. 자동 변환에는 기본값 1을 사용한다.

기존 HTI 기본 가중치의 비상업 연구·평가 조건은 계속 적용된다. Basic Pitch는
[Spotify의 프로젝트](https://github.com/spotify/basic-pitch)이며, 화음이 포함된
악기 한 종류의 녹음에 적합하다. 이 API는 전체 곡에서 악기를 분리하지 않는다.

## 녹음 변환의 자동 분기

기존 MIDI 변환 API에 `soundKind=AUTO`를 보내면 신호 규칙으로 HTI 또는 Basic Pitch 하나를
선택한다. 별도 분류 모델은 사용하지 않는다. 불명확한 입력은 여러 음을 보존할 수 있는
Basic Pitch로 보내고 결과를 `UNCERTAIN`으로 표시한다. 배포 환경과 실제 샘플 검증의
한계는 [자동 분기 문서](AUTO_ROUTING.md)에 정리했다.
