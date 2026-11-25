# HTI MIDI Service

허밍이나 단선율 노래 녹음을 분석해 `adlips-backend-v1`과
`narackrock_frontend_v1`에서 사용하는 MIDI 노트 JSON으로 변환하는 독립 FastAPI
AI 서버다. 제품 UI는 제공하지 않으며 HTTP API로만 사용한다. 기존 두 프로젝트는
수정하지 않는다.

기본 추론기는 현재 고정 테스트 성능이 가장 높은 v4 factorized 신경망이며, 모델을
불러올 수 없을 때만 YIN으로 자동 전환한다.

이 저장소는 서버 운영(추론·API·배포)만 담는다. 모델 학습·평가 코드, 실험 설정,
평가 리포트와 연구용 체크포인트는
[`Team-Glitched/HTI-Training`](https://github.com/Team-Glitched/HTI-Training)에 있다.
학습 저장소는 이 서버 패키지의 모델 코드(`app/models/hti_vocal/`)와 추론 모듈을 그대로
가져다 쓰므로, 체크포인트 형식과 모델 구조는 이 저장소가 기준이다.

## 구조

모든 서버 코드와 가중치는 `app` 패키지 안에 있다.

| 경로 | 역할 |
|---|---|
| `app/main.py` | 진입점(`uvicorn app.main:app`). 환경변수 설정을 불러오고, 모델을 불러온 뒤 FastAPI 앱·CORS를 만들고 라우터를 등록한다 |
| `app/load_env.py` | 서비스가 읽는 모든 환경변수(`HTI_*`)를 한 번에 읽고 검증해 `Settings`로 돌려준다. 다른 모듈은 환경변수를 읽지 않는다 |
| `app/router.py` | 라우팅 정의: 요청 검증, 변환 호출, 응답 형식 |
| `app/model_manager.py` | `ModelManager`: 설정대로 tool을 불러와 파이프라인을 조립하고, 결과 저장소·동시 처리 수와 함께 라우터에 제공하며 종료 시 정리한다 |
| `app/pipeline/` | 변환 파이프라인 조립(`pipeline.py`)과 단계 사이에 오가는 타입·tool 계약(`types.py`). 처리는 하지 않고 tool을 순서대로 부른다 |
| `app/tool/` | 파이프라인이 조립하는 도구. 모델마다 하나씩 따로 쓸 수 있는 모듈: `decoder`(ffmpeg), `denoiser`(GTCRN·HDemucs·Conv-TasNet), `model_selector`(보컬/악기 판정), `hti_vocal`(v4 음높이 + `HtiVocal` 허밍 분기), `hti_refinement`(v4 보정), `pesto`·`rmvpe`·`some`·`yin`(음높이 측정기), `basic_pitch`(악기 워커 풀), `notes`(음높이 → MIDI 노트), `humming_input`, `device` |
| `app/models/` | 모델 코드와 그 가중치(`<모델>/weights/`): HTI v4 신경망(`hti_vocal/`, 운영 체크포인트 `weights/humtrans-max-v4-factorized/vocal-v4-final.pt` = `V4_CHECKPOINT`), GTCRN·PESTO, RMVPE·SOME(가중치는 선택), Basic Pitch 워커와 설치 스크립트(`basic_pitch/`) |
| `app/capacity.py`, `app/result_store.py` | 서버 운영: 시작 시 동시 처리 수 계산, 변환 결과 JSON 저장·조회 |
| `tests/`, `docs/` | 테스트, 설계·운영 문서 |

파이프라인은 다음 순서로 동작한다. 잡음 제거 이후의 모든 단계(모델 선택과 두 처리 분기)는 잡음을
제거한 오디오를 쓴다.

```
디코딩(tool.decoder) → 잡음 제거(tool.denoiser, enhance) → 모델 선택(tool.model_selector, soundKind)
  → 처리: HTI(tool.hti_vocal: v4 + 보정 → tool.notes) | 악기(tool.basic_pitch) → 결과 JSON
```

의존 방향은 `main` → `load_env`·`model_manager`·`router` → `pipeline` → `tool` → `models`다.
변환 결과 JSON은 실행 중 `data/transcriptions/`에 저장된다(저장소에는 없으며 시작 시 생성).

## 실행

필수 조건:

- Python 3.11 이상
- FFmpeg

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e '.[dev,neural]'
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

API 명세는 `http://localhost:8000/docs`, 상태와 실제 활성 엔진은 `GET /health`에서
볼 수 있다. 모델 로딩 실패는 기본적으로 서버 시작 실패로 처리한다. 강제로 YIN을
쓰려면 `HTI_PITCH_ENGINE=yin`, 장애 시 낮은 성능의 YIN fallback을 명시적으로
허용하려면 `HTI_ALLOW_YIN_FALLBACK=true`, 다른 체크포인트를 쓰려면
`HTI_MODEL_PATH`를 지정한다.

Docker로 실행할 수도 있다. 이미지는 UID 10001로 실행되므로 마운트한 `data/`에 그 사용자가
쓸 수 있어야 한다(Linux에서는 `--user "$(id -u):$(id -g)"`로 맞춘다). PyTorch는 CUDA 12.6 빌드
(2.14.1)를 설치한다. GPU가 없으면 CPU로 돈다. GPU를 쓰려면 NVIDIA Container Toolkit이 있는
호스트에서 `--gpus all`을 붙인다.

```bash
docker build -t hti-midi-service .
docker run --rm --gpus all -p 8000:8000 -v "$PWD/data:/service/data" hti-midi-service
```

### 장치, 모델 사전 적재, 동시 처리

- `HTI_DEVICE`(`auto`·`cuda`·`mps`·`cpu`)가 정한 한 장치에서 v4 신경망, GTCRN 잡음 제거, PESTO,
  (가중치가 있으면) RMVPE·SOME·HDemucs·Conv-TasNet이 모두 돈다. `auto`는 CUDA → MPS → CPU 순이고,
  명시한 장치가 없으면 시작에 실패한다. Basic Pitch는 별도 환경의 ONNX Runtime이 같은 장치를 쓴다
  (CUDA면 `CUDAExecutionProvider`, 그 외 CPU).
- 서버는 요청을 받기 전에 모든 모델을 적재하고 한 번씩 실행한다. Basic Pitch는 요청마다 프로세스를
  띄우지 않고, 동시 처리 칸마다 상주 워커 하나를 띄워 모델을 올리고 짧은 화음으로 예열한다(numba
  JIT 캐시도 이때 만들어진다). 그래서 `/health`가 응답하는 시점에는 첫 요청도 평소 속도로 처리된다.
- 동시 처리 수는 `HTI_CONCURRENCY_CANDIDATES`(기본 `1,2,3,4`) 중에서 시작 시 고른다. CUDA에서는
  60초 입력 한 건의 HTI 활성 메모리(VRAM·프로세스 메모리)를 측정하고, Basic Pitch 워커를 하나씩
  추가하며 실제 사용량을 잰다. 다음 후보가 `HTI_VRAM_BUDGET_FRACTION`(기본 0.85)×VRAM과
  `HTI_MEMORY_BUDGET_FRACTION`(기본 0.85)×컨테이너 메모리 한도 안에 들어갈 때만 늘린다. 한 칸도
  들어가지 않으면 시작에 실패한다. CPU·MPS에서는 가장 작은 후보를 쓴다. 넘치는 요청은 서비스
  안에서 대기한다.
- `GET /health`의 `runtime`에 고른 장치·동시 처리 수·측정값이 나온다.

### 운영 배포

운영 서버는 `k3s-for-service` 클러스터의 `narackrock` 네임스페이스에서
`narackrock-hti` Deployment로 돈다. 매니페스트는
[`parafara/narackrock-deploy`](https://github.com/parafara/narackrock-deploy)에만 있고 Argo CD가
동기화한다. 외부에 공개하지 않으며 같은 네임스페이스의 API Pod만 `http://narackrock-hti:8000`으로
호출한다(NetworkPolicy는 `parafara-k3s-for-service-iaac`).

`.github/workflows/deploy.yml`은 PR에서 테스트와 이미지 빌드만 하고, `main`에 push되면
`ghcr.io/team-glitched/hti-server:main`·`:sha-<commit>`(linux/amd64)을 게시한 뒤 deploy 저장소의
`narackrock-hti` 이미지 줄을 그 digest로 바꿔 커밋한다. 필요한 설정은 다음과 같다.

- Actions secret `NARACKROCK_DEPLOY_KEY`: deploy 저장소에 쓰기 권한이 있는 deploy key의 개인 키
  (백엔드·프론트엔드와 같은 키를 써도 된다).
- GHCR 패키지 `hti-server`를 **Public**으로 전환: 클러스터는 인증 없이 이미지를 받는다. 비공개
  저장소에서 처음 게시한 패키지는 비공개로 만들어지므로 첫 게시 후 Package settings에서 바꾼다.
  공개하면 서버 코드와 `CC BY-NC 4.0` 가중치가 누구에게나 공개된다.

롤백은 deploy 저장소의 digest 커밋을 되돌린다.

### 운영 체크포인트

이미지에 포함되는 기본 가중치는
`app/models/hti_vocal/weights/humtrans-max-v4-factorized/vocal-v4-final.pt` 하나다.

- SHA-256: `5b2c27a2bd93833984cdd30a81de992f194a2a1fac6a9d6e471caf17845ee888`
- 형식: PyTorch 체크포인트(`modelState`, `config`, `sequenceDecoder`, 선택 항목
  `voicingRefiner`·`octaveFusion`). `torch.load(weights_only=True)`로 읽는다.
- HumTrans의 `CC BY-NC 4.0` 조건에 따라 비상업적 연구·평가 용도로만 사용할 수 있다.
  상업 배포 전에는 상업 이용 가능한 데이터로 재학습해야 한다.

다른 체크포인트(연구용 v4-acoustic, v8 multicorpus 등)는 HTI-Training 저장소에서
받아 볼륨으로 마운트하고 `HTI_MODEL_PATH`로 지정한다. 선택 가중치 RMVPE
(`app/models/rmvpe/weights/rmvpe.pt`), SOME(`app/models/some/weights/model.ckpt`와 `config.yaml`),
HDemucs·Conv-TasNet(`app/models/hdemucs/weights/hdemucs_high_trained.pt`,
`app/models/convtasnet/weights/conv_tasnet_base_libri2mix.pt` 또는 `HTI_HDEMUCS_MODEL_PATH`,
`HTI_CONVTASNET_MODEL_PATH`, `.[separation]` 설치 필요)은 저장소와 이미지에 포함하지 않으며,
마운트했을 때만 활성화된다.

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

## 모델 학습과 평가

데이터 준비, 학습, 벤치마크, 평가 리포트와 실험 이력은
[`Team-Glitched/HTI-Training`](https://github.com/Team-Glitched/HTI-Training)에서 관리한다.
새 체크포인트를 운영에 반영할 때는 학습 저장소에서 평가 근거를 남긴 뒤, 이 저장소의
`app/models/hti_vocal/weights/`와 `.gitignore`·`.dockerignore` 예외, `pyproject.toml` package-data, `V4_CHECKPOINT`를 함께
바꾼다. 모델 구조나 후처리(`app/models/hti_vocal/`)를 바꾸면 학습 저장소가 고정한
서버 커밋도 갱신해야 한다.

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

기존 Python 환경과 별도로 Basic Pitch 실행 환경을 만든다. Linux x86_64에서는 ONNX Runtime GPU
1.26.0(CUDA 12용 마지막 PyPI 빌드, Pascal 지원)을, 그 외에서는 CPU 빌드를 설치한다. CUDA·cuDNN
라이브러리는 따로 설치하지 않고 메인 환경의 PyTorch가 설치한 `nvidia-*` 패키지를 `LD_LIBRARY_PATH`로
빌려 쓴다.

```bash
python3.11 -m venv .venv-basic-pitch
sh app/models/basic_pitch/install-basic-pitch.sh .venv-basic-pitch/bin/python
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
