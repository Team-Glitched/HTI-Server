# HTI 운영 성능 측정: 길이별 처리 시간, 동시 요청 대기, 재시작 후 첫 요청 (2026-11-22)

> **해결됨:** 아래는 CPU 운영 Pod의 측정값입니다. 이 문서에서 찾은 문제(직렬 대기열, 새 Pod의 Basic Pitch 첫 호출 지연)는 GPU 전환, VRAM·메모리 기반 동시 처리, 시작 시 모델 사전 적재로 고쳤습니다. 변경 내용과 전후 비교는 [HTI_GPU_INFERENCE_2026_11_22.md](HTI_GPU_INFERENCE_2026_11_22.md)에 있습니다. 예를 들어 20초 녹음 5명 동시 요청의 최장 대기는 12.0초에서 4.3~4.9초로 줄었습니다.

운영 k3s에 배포된 HTI(`narackrock-hti`)의 처리 시간을 측정한 기록이다. 세 가지를 확인했다.

1. 녹음 길이에 따라 처리 시간이 어떻게 늘어나는가
2. 여러 사용자가 동시에 변환하면 가장 늦은 사용자는 얼마나 기다리는가
3. Pod를 새로 띄운 직후 첫 요청은 얼마나 걸리는가

## 요약

| 항목 | 결과 |
|---|---|
| HTI 처리 시간 | 녹음 길이의 약 10~13%. 20초 2.3~2.4초, 60초 6.3~6.9초 |
| 20초 녹음 5명 동시 | 순서대로 처리됨. 가장 늦은 사용자 **12.0~12.1초** (혼자일 때 2.4초) |
| Pod 재시작 후 HTI(AUTO) 첫 요청 | 2.44초. 평소와 같음(모델은 시작할 때 이미 올라옴) |
| Pod 재시작 후 Basic Pitch(INSTRUMENT) 첫 요청 | **16.36초**. 이후 2.83초. 첫 호출에서 numba JIT 컴파일이 일어남 |
| Pod 시작부터 Ready까지 | 약 6.5초 (컨테이너 시작 → uvicorn 준비 약 3.9초) |

## 측정 환경

| 항목 | 값 |
|---|---|
| 클러스터 | k3s 단일 노드 (4코어, 12GiB) |
| 이미지 | `ghcr.io/team-glitched/hti-server@sha256:811030469c346f97becb2d584d231bde6bff09c8bd0b15cd7c839ec519244e64` (`main` `daebb2b`) |
| 엔진 | HTI `hti-vocal-neural-v4`, Basic Pitch `basic-pitch-onnx-0.4.0` |
| 리소스 | requests 500m / 1Gi, limits 2 CPU / 3Gi |
| 설정 | `HTI_MAX_CONCURRENT_TRANSFORMS=1`, `OMP_NUM_THREADS=2`, `HTI_ALLOW_YIN_FALLBACK=false` |
| 레플리카 | 1 |

### 방법

- 호출 위치: 운영 api Pod(`narackrock-api`) 안에서 `http://narackrock-hti:8000/api/v1/clips/999999/hti-transform`를 `curl`로 호출했다. 백엔드(`HtiMidiRestAdapter`)가 HTI를 부르는 경로와 같다. 시간은 `curl`의 `time_total`이다.
- 측정하지 않은 구간: 폰에서 백엔드로 올리는 업로드 시간과 백엔드 처리 시간. 사용자가 체감하는 시간은 여기에 이 둘이 더해진다.
- 입력: HumTrans `dev-speakers` 허밍 3개(`M05_0058_0001_1_DD`, `F05_0361_0001_2_D`, `M05_0065_0002_2_D`)를 이어 붙인 뒤 앞에서부터 잘랐다(44.1 kHz 모노 16-bit WAV). 길이만 다르고 내용은 같다.
- 공통 폼 값: `bpm=120`, `ppq=480`. `soundKind`는 항목마다 적었다. 앱 기본값은 `AUTO`다.
- 메모리는 HTI 컨테이너의 cgroup `memory.current`를 1~2초 간격으로 읽은 최대값이다. 파일 캐시가 포함되므로 실제 프로세스 메모리보다 크다.

## 1. 녹음 길이별 처리 시간

예열 1회 뒤 HUMMING과 AUTO를 길이마다 3회씩 측정한 중앙값이다. INSTRUMENT는 비교용으로 1회씩만 측정했다. 35개 요청 모두 200이었다.

| 길이 | HUMMING | AUTO | AUTO 추가분 | 길이 대비(HUMMING) | 노트 수 | INSTRUMENT (1회) |
|---|---|---|---|---|---|---|
| 5초 | 0.66초 | 0.69초 | +0.03초 | 13% | 13 | 4.49초 |
| 10초 | 1.12초 | 1.22초 | +0.09초 | 11% | 17 | 2.42초 |
| 20초 | 2.26초 | 2.41초 | +0.15초 | 11% | 34 | 2.65초 |
| 30초 | 3.12초 | 3.40초 | +0.28초 | 10% | 43 | 2.96초 |
| 60초 | 6.30초 | 6.89초 | +0.59초 | 10% | 93 | 3.73초 |

- HTI 처리 시간은 길이에 거의 비례한다. 3회 측정값 차이는 최대 0.1초였고, 같은 길이에서 노트 수는 매번 같았다.
- AUTO는 엔진을 고르는 신호 분석에 길이의 약 1%를 더 쓴다. 이 입력은 모두 `MONOPHONIC`으로 판별돼 HTI로 처리됐다.
- Basic Pitch는 길이가 늘어도 시간이 조금씩만 늘어서, 30초를 넘으면 HTI보다 빠르다. 요청마다 워커 프로세스를 새로 띄우는 고정 비용(약 2초)이 있다. 5초 값이 큰 것은 그 Pod에서 Basic Pitch를 처음 호출했기 때문이다. 컨테이너는 재시작됐지만 Pod가 그대로여서 numba 캐시가 남아 있던 상태였다(3절 참고).
- 측정 중 메모리 최대값은 1,709MiB였다(제한 3Gi).
- 60초를 넘는 녹음은 HTI가 받지 않는다(`FfmpegAudioDecoder.max_duration_seconds=60`).

## 2. 동시 요청: 20초 녹음 5명

20초 녹음을 AUTO로 5개 동시에 보냈다. 예열 1회와 단독 1회(2.38초)를 측정한 뒤 3라운드를 반복했다.

| 처리 순서 | 1라운드 | 2라운드 | 3라운드 |
|---|---|---|---|
| 1번째 | 2.37초 | 2.33초 | 2.40초 |
| 2번째 | 4.80초 | 4.71초 | 4.94초 |
| 3번째 | 7.19초 | 7.29초 | 7.29초 |
| 4번째 | 9.71초 | 9.65초 | 9.67초 |
| **5번째(최장)** | **12.09초** | **12.05초** | **12.04초** |

- `app/api.py`가 `HTI_MAX_CONCURRENT_TRANSFORMS` 크기의 `asyncio.Semaphore`로 변환을 제한한다. 운영 값이 1이라 요청은 거절되지 않고 대기열에서 한 개씩 처리된다. n번째 사용자의 대기 시간은 약 `단독 처리 시간 × n`이다. 처리 순서는 라운드마다 달랐다.
- 17개 요청이 모두 200이었고, 동시 요청 15개의 노트 수는 전부 34개로 같았다.
- 메모리 최대 1,896MiB(제한 3Gi), CPU 최대 1.48코어(제한 2, metrics-server 기준)였다.
- 백엔드의 HTI 응답 대기 한도(read timeout)는 130초다. 20초 녹음 기준으로 대기열에 약 50건(130 ÷ 2.4)이 쌓여야 시간 초과(`HTI_TRANSFORM_FAILED`)가 난다. 60초 녹음이면 약 19건(130 ÷ 6.9)이다.

## 3. Pod 재시작 후 첫 요청

`kubectl rollout restart deployment/narackrock-hti`로 Pod를 새로 띄우고, 기존 Pod가 사라진 직후 20초 녹음을 보냈다.

### Pod 기동

| 시점 | restart 명령부터 | 시각(KST) |
|---|---|---|
| 새 Pod 생성 | 0.3초 | 19:36:49 |
| 컨테이너 실행 | 1.7초 | 19:36:51 |
| uvicorn 준비 완료 로그 | – | 19:36:54.87 |
| Ready | 6.5초 | 19:36:55 |
| 기존 Pod 제거 | 7.9초 | – |

- `app/main.py`가 모듈을 불러올 때 신경망 피치 추출기(`_build_pitch_extractor`)를 만든다. 그래서 모델 로딩은 uvicorn이 요청을 받기 전에 끝난다. 컨테이너 시작부터 준비 완료까지 약 3.9초다.
- `maxSurge=1`, `maxUnavailable=0`이라 새 Pod가 Ready가 될 때까지 기존 Pod가 요청을 처리했다. 재시작 중 HTI가 끊기는 구간은 없었다.

### 첫 요청과 이후 요청 (20초 녹음)

| 요청 | 결과 | 시간 |
|---|---|---|
| AUTO 1번째 (재시작 직후) | 200, HTI, 노트 34 | **2.44초** |
| AUTO 2번째 | 200, HTI, 노트 34 | 2.30초 |
| AUTO 3번째 | 200, HTI, 노트 34 | 2.39초 |
| INSTRUMENT 1번째 | 200, Basic Pitch, 노트 60 | **16.36초** |
| INSTRUMENT 2번째 | 200, Basic Pitch, 노트 60 | 2.83초 |

- **HTI 경로에는 콜드 스타트 비용이 없다.** 첫 요청이 이후 요청과 같은 수준이다.
- **Basic Pitch 첫 호출은 약 13.5초 더 걸린다.** 원인은 numba JIT 컴파일 캐시(`/tmp/numba-cache`, Pod의 `emptyDir`)가 새 Pod마다 비어 있기 때문이다. 원인 근거와 예열로 해결되는지 검증한 결과는 [BASIC_PITCH_COLD_START_2026_11_22.md](BASIC_PITCH_COLD_START_2026_11_22.md)에 있다.
- 사용자 영향: 새 Pod에서 처음으로 Basic Pitch를 쓰는 요청이 약 16초를 기다린다. INSTRUMENT를 고른 경우와, AUTO가 반주나 화음 때문에 Basic Pitch로 보낸 경우가 모두 해당한다. 동시 처리 수가 1이라 그 뒤에 들어온 요청도 같은 시간만큼 더 기다린다.

## 해석과 대응 방안

| 문제 | 영향 | 대응 방안 |
|---|---|---|
| 동시 처리 1개, 대기열 직렬 처리 | 사용자 수에 비례해 대기. 20초 녹음 5명이면 마지막 사용자 12초 | `HTI_MAX_CONCURRENT_TRANSFORMS=2`로 다시 측정해 비교한다. 다만 이번 측정에서 이미 CPU를 1.48코어 썼으므로(제한 2), 동시에 처리해도 요청당 시간이 늘어 이득이 작을 수 있다. 근본적인 해결책은 CPU 제한 확대나 레플리카 추가인데, 노드가 4코어라 다른 서비스와 자원을 나눠야 한다. |
| 새 Pod에서 Basic Pitch 첫 호출 16초 | 배포 직후 첫 악기 변환과 그 뒤 대기열 | 시작할 때 1초 무음으로 Basic Pitch 워커를 한 번 실행해 캐시를 미리 만든다. 운영에서 검증한 결과 첫 요청이 2.79초로 줄었다([BASIC_PITCH_COLD_START_2026_11_22.md](BASIC_PITCH_COLD_START_2026_11_22.md)). |
| 녹음 길이 상한 60초 | 60초 넘는 녹음은 422 | 의도된 제한이다. 클라이언트도 같은 상한을 안내해야 한다. |

## 하지 않은 것

- 동시 처리 수 2 이상, 레플리카 2개 이상 비교
- 잡음 제거(`enhance`)가 적용되는 입력의 처리 시간. 이번 입력은 `enhancement=none`이었다.
- 폰 → 백엔드 업로드를 포함한 전체 체감 시간
- 여성 허밍, 실제 사용자 녹음, 반주가 섞인 입력

## 재현

로컬에서 입력을 만든 뒤 api Pod로 복사한다. `kubectl exec -i`로 넘긴 파일이 비어 있는 경우가 있으므로 크기를 반드시 확인한다.

```bash
A=data/training/humtrans/dev-speakers/audio   # 로컬에 내려받은 HumTrans(.gitignore 대상, 저장소에 없음)
ffmpeg -i $A/M05_0058_0001_1_DD.wav -i $A/F05_0361_0001_2_D.wav -i $A/M05_0065_0002_2_D.wav \
  -filter_complex '[0:a][1:a][2:a]concat=n=3:v=0:a=1,aformat=sample_rates=44100:channel_layouts=mono' \
  -t 20 -c:a pcm_s16le clip_20s.wav
kubectl -n narackrock exec -i deploy/narackrock-api -- sh -c 'cat > /tmp/clip_20s.wav; wc -c < /tmp/clip_20s.wav' < clip_20s.wav
```

동시 요청은 api Pod 안에서 실행한다.

```sh
URL=http://narackrock-hti:8000/api/v1/clips/999999/hti-transform
one() { curl -s -o /dev/null -w "$1 %{http_code} %{time_total}\n" --max-time 180 -X POST $URL \
  -F audio=@/tmp/clip_20s.wav -F bpm=120 -F ppq=480 -F soundKind=AUTO; }
for i in 1 2 3 4 5; do one $i > /tmp/t_$i.txt & done; wait; sort -k3 -n /tmp/t_*.txt
```

측정이 끝나면 api Pod의 `/tmp`에 복사한 파일을 지운다. HTI는 운영 요청과 같은 대기열을 쓴다. 측정하는 동안 실제 사용자의 변환이 측정 요청 뒤에서 기다리게 되므로, 사용자가 적은 시간에 실행한다.
