# 새 Pod에서 Basic Pitch 첫 변환이 16초 걸리는 문제 (2026-11-22)

> **해결됨:** 아래 "남은 작업"의 예열은 무음 한 번으로 끝내지 않고, 상주 Basic Pitch 워커 풀로 구현했습니다. 시작할 때 칸마다 워커를 띄워 모델 적재와 numba 캐시까지 마친 뒤 요청을 받으며, GPU로 계산합니다. 새 Pod의 첫 INSTRUMENT 20초 요청은 16.36초에서 0.56초가 됐습니다. 자세한 내용은 [HTI_GPU_INFERENCE_2026_11_22.md](HTI_GPU_INFERENCE_2026_11_22.md)에 있습니다.

## 증상

HTI Pod를 새로 띄운 뒤 처음 들어온 Basic Pitch 변환이 평소보다 약 13.5초 더 걸린다. 처음 Basic Pitch를 쓰는 요청은 `soundKind=INSTRUMENT`이거나, `AUTO`가 반주·화음을 감지해 Basic Pitch로 보낸 요청이다. 두 번째 요청부터는 정상이다. HTI(허밍) 경로에서는 이런 현상이 없다.

20초 녹음 기준 측정값(운영 k3s, `kubectl rollout restart deployment/narackrock-hti` 직후, api Pod에서 호출):

| 요청 | 시간 |
|---|---|
| AUTO → HTI 1번째 | 2.44초 |
| AUTO → HTI 2·3번째 | 2.30초 / 2.39초 |
| INSTRUMENT 1번째 | **16.36초** |
| INSTRUMENT 2번째 | 2.83초 |

측정 환경과 다른 측정 결과는 [HTI_PERFORMANCE_2026_11_22.md](HTI_PERFORMANCE_2026_11_22.md)에 있다.

## 원인: numba JIT 컴파일 결과가 Pod마다 사라진다

1. `BasicPitchTranscriber`(`app/infrastructure/basic_pitch.py`)는 요청마다 별도 venv(`HTI_BASIC_PITCH_PYTHON=/opt/basic-pitch/bin/python`)에서 `basic_pitch_worker.py` 프로세스를 새로 띄운다.
2. 워커가 쓰는 librosa 함수(`utils._localmax`, `utils._localmin`, `utils.__peak_pick`, `utils._phasor_angles`, `utils._cabs2` 등)는 numba로 JIT 컴파일된다. 컴파일 결과는 `NUMBA_CACHE_DIR=/tmp/numba-cache`에 캐시되고, 이후 워커 프로세스는 컴파일하지 않고 이 캐시를 읽는다.
3. 운영 Deployment에서 `/tmp`는 Pod의 `emptyDir`다. 루트 파일시스템이 읽기 전용이라 Dockerfile이 캐시 위치를 여기로 지정했다.
   - 컨테이너만 재시작되면 Pod가 그대로라 캐시가 남는다.
   - 배포, `rollout restart`, 노드 이동처럼 Pod가 바뀌면 캐시가 비어 있는 상태로 시작한다.
4. 그래서 새 Pod의 첫 Basic Pitch 호출만 numba 컴파일 비용(약 13.5초)을 낸다.

### 근거

재시작 직후 새 Pod에서 캐시 파일을 시각별로 셌다. 첫 INSTRUMENT 요청은 19:37:06~19:37:23 KST에 처리됐다.

| 구간 | `/tmp/numba-cache` 파일 수 |
|---|---|
| 첫 INSTRUMENT 요청 전 | 0 |
| 첫 INSTRUMENT 요청 중 | 46개 생성 (2.4MB) |
| 그 이후 | 새로 생긴 파일 0 |

같은 날 먼저 한 길이별 측정에서 5초 녹음의 첫 INSTRUMENT 요청은 4.49초였다. 그 Pod는 컨테이너만 재시작된 상태라 캐시가 남아 있었고, 그래서 16초까지 늘지 않았다.

## 영향

- 배포할 때마다 새 Pod에서 처음 Basic Pitch를 쓰는 사용자가 약 16초를 기다린다.
- `HTI_MAX_CONCURRENT_TRANSFORMS=1`이라 그동안 들어온 다른 변환 요청(HTI 포함)도 대기열에서 같은 시간만큼 더 기다린다.
- 백엔드 HTI 응답 대기 한도(130초) 안이라 실패하지는 않는다.

## 해결 방안: 시작할 때 Basic Pitch를 한 번 실행해 캐시를 미리 만든다

### 검증

운영에서 한 번 더 `rollout restart`를 한 뒤, 새 Pod에서 요청을 받기 전에 1초 무음으로 워커를 직접 실행했다.

```sh
python -c "import numpy as np; from scipy.io import wavfile; wavfile.write('/tmp/warm.wav', 22050, np.zeros(22050, dtype=np.int16))"
/opt/basic-pitch/bin/python -I /service/app/infrastructure/basic_pitch_worker.py /tmp/warm.wav /tmp/warm.json 80
```

| 항목 | 결과 |
|---|---|
| 예열 실행 시간 | 15.9초 (종료 코드 0, `events: []`) |
| 캐시 파일 | 0개 → 46개 (첫 요청 때 생기던 파일과 같은 수) |
| 예열 후 INSTRUMENT 1번째 | **2.79초** (노트 60) |
| INSTRUMENT 2번째 | 2.67초 |
| 이후 추가로 생긴 캐시 파일 | 없음 |

무음만으로도 첫 요청 때 컴파일되는 함수가 모두 컴파일됐고, 첫 요청 지연이 사라졌다.

### 적용할 때 정할 것

- **예열 시점**
  - **Ready 전에 예열한다(권장).** 앱 시작(lifespan)이나 엔트리포인트에서 예열이 끝난 뒤 요청을 받게 한다.
    - Ready까지 걸리는 시간이 약 6.5초에서 약 22초로 늘어난다.
    - 운영 Deployment는 `maxSurge=1`, `maxUnavailable=0`이라 그동안 기존 Pod가 요청을 처리하므로 사용자 영향이 없다.
    - startupProbe 허용 시간(5초 × 60회 = 300초) 안이다.
    - 컨테이너만 재시작되는 경우에는 캐시가 남아 있어 예열이 약 2.5초로 끝난다.
  - **Ready 후 백그라운드로 예열한다.** 기동은 빠르다. 하지만 예열 중에 실제 Basic Pitch 요청이 들어오면 두 프로세스가 동시에 컴파일하면서 CPU(제한 2코어)를 나눠 쓴다.
- **실패 처리**
  - 예열이 실패해도 서비스는 떠야 한다. 지금도 Basic Pitch가 없으면 503으로 응답하는 경로가 있다.
  - 예열 실패는 경고 로그만 남긴다.
- **이미지에 캐시를 넣는 방법은 검증하지 않았다.**
  - 빌드 중에 캐시를 만들어 넣으면 기동 시간이 늘지 않는다.
  - 하지만 numba가 읽기 전용 위치의 캐시를 그대로 쓰는지 확인하지 않았다.
  - 캐시 인덱스는 소스 파일 경로와 수정 시각에 묶여 있어, 이미지 계층이나 경로가 바뀌면 캐시가 무효가 될 수 있다.

## 남은 작업

- 예열 코드 추가: 앱 시작 시 Basic Pitch 워커를 1초 무음으로 한 번 실행하고, 실패는 경고 로그만 남긴다.
- 적용 후 같은 방법(`rollout restart` 직후 INSTRUMENT 20초 요청)으로 첫 요청이 약 2.8초인지 다시 측정한다.
