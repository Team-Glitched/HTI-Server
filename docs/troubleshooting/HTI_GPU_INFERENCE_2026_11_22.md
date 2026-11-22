# HTI·Basic Pitch GPU 전환, VRAM 기반 동시 처리, 시작 시 모델 사전 적재 (2026-11-22)

[HTI_PERFORMANCE_2026_11_22.md](HTI_PERFORMANCE_2026_11_22.md)와 [BASIC_PITCH_COLD_START_2026_11_22.md](BASIC_PITCH_COLD_START_2026_11_22.md)에서 찾은 문제를 다음 세 가지로 고쳤다.

1. **HTI와 Basic Pitch 모두 GPU로 계산한다.**
2. **동시 처리 수를 후보군 중에서 고른다.** 시작할 때 모델과 요청이 실제로 쓰는 VRAM·메모리를 재고, 여유 있게 들어가는 가장 큰 후보를 쓴다.
3. **서버를 시작할 때 모든 모델을 미리 적재한다.** Basic Pitch까지 예열을 끝낸 뒤에 요청을 받는다.

## 결과 요약

같은 녹음(HumTrans 허밍 3개를 이어 붙인 44.1 kHz WAV)과 같은 요청을 썼다. 이전 값은 운영 CPU Pod(2 CPU, 동시 처리 1)에서, 이후 값은 같은 노드의 GPU Pod(2 CPU, GeForce GT 1030, 동시 처리 4)에서 측정한 중앙값이다.

| 항목 | 이전 (CPU) | 이후 (GPU) |
|---|---|---|
| HUMMING 20초 | 2.26초 | **0.97초** |
| AUTO 20초 (앱 기본값) | 2.41초 | **1.13초** |
| AUTO 60초 | 6.89초 | **3.05초** |
| INSTRUMENT 20초 | 2.65초 | **0.30초** |
| INSTRUMENT 60초 | 3.73초 | **0.72초** |
| 20초 AUTO 5명 동시, 가장 늦은 사람 | 12.04~12.09초 | **4.34~4.92초** |
| 새 Pod의 첫 INSTRUMENT 20초 | 16.36초 | **0.56초** |
| 새 Pod의 첫 AUTO 20초 | 2.44초 | 1.58초 |
| Pod 시작 → 요청 가능 | 약 6.5초 | 약 36초 (모델 적재·예열 포함) |

- 모든 요청이 200이었고, 길이마다 노트 수가 이전과 같았다. 예: AUTO 20초 34개, INSTRUMENT 20초 60개, 60초 93개·156개.
- 20초 AUTO 10명이 동시에 요청하면 가장 늦은 사람이 8.29초였다.

## 1. GPU 계산

### 하드웨어와 버전 제약

| 항목 | 값 |
|---|---|
| GPU | NVIDIA GeForce GT 1030 (GP108, Pascal, compute capability 6.1, VRAM 2 GiB) |
| 드라이버 | 580.178.04 (Ubuntu `nvidia-*-580-server`). Pascal을 지원하는 마지막 계열이고, 590 이후는 지원하지 않는다 |
| PyTorch | `2.14.1+cu126`. CUDA 12.6 휠만 sm_60 SASS를 포함한다(sm_61에서 실행됨). cu128 이상과 CUDA 13은 sm_6x를 뺐다 |
| ONNX Runtime | `onnxruntime-gpu==1.26.0`. CUDA 12용 마지막 PyPI 빌드다. 1.27부터는 CUDA 13 빌드라 이 GPU에서 돌지 않는다 |

VM 패스스루, 드라이버, containerd `nvidia` 런타임은 `parafara-proxmox-ve-iaac`가 관리한다. `nvidia.com/gpu` device plugin은 `parafara-k3s-for-service-iaac`가 관리한다.

### 바꾼 것

- `app/infrastructure/torch_device.py`: `HTI_DEVICE`(`auto`·`cuda`·`mps`·`cpu`)로 장치 하나를 정하고, 모든 torch 모델이 그 장치를 쓴다.
  - 이전에는 v4 신경망만 `auto`였고, GTCRN과 PESTO는 CPU에 고정돼 있었다.
  - 운영은 `HTI_DEVICE=cuda`로 두어, GPU가 없으면 CPU로 넘어가지 않고 시작에 실패하게 했다.
- `audio_enhancer.py`: GTCRN, HDemucs, Conv-TasNet 모델을 그 장치에 올리고, 입력과 출력을 장치와 CPU 사이에서 옮긴다.
- `neural_pitch_extractor.py`: PESTO, RMVPE, SOME을 CPU 고정에서 같은 장치로 바꿨다.
- Basic Pitch는 별도 Python 3.11 환경에서 ONNX Runtime GPU로 돈다(`CUDAExecutionProvider`).
  - CUDA와 cuDNN 라이브러리는 따로 설치하지 않는다. 메인 환경의 PyTorch가 설치한 `nvidia-*` 패키지를 `LD_LIBRARY_PATH`로 넘겨 쓴다(`bundled_cuda_library_dirs`).
  - 같은 라이브러리를 두 번 설치하면 이미지가 수 GB 늘어나기 때문이다.
- 이미지: `torch==2.14.1` (cu126 인덱스), `NVIDIA_DRIVER_CAPABILITIES=compute,utility`. GPU가 없는 호스트에서는 같은 이미지가 CPU로 돈다.

## 2. 동시 처리 후보군과 VRAM·메모리 계산

`HTI_CONCURRENCY_CANDIDATES`(기본 `1,2,3,4`)에서 동시 처리 수를 고른다(`app/infrastructure/inference_capacity.py`). 기존 `HTI_MAX_CONCURRENT_TRANSFORMS` 고정값은 없앴다.

한 칸(동시 처리 1개)에는 다음 두 가지 비용이 든다.

- **상주 Basic Pitch 워커 하나:** CUDA 컨텍스트, ONNX 세션, 라이브러리
- **HTI 요청 하나의 활성 메모리:** 최장 입력(60초) 기준

GPU에서는 시작할 때 다음 순서로 동시 처리 수를 정한다.

1. 60초짜리 합성 허밍 한 건을 GTCRN을 켠 상태(`enhance=denoise`)로 처리한다. 이때 늘어난 VRAM 최대치(`torch.cuda.max_memory_allocated`)와 프로세스 최대 RSS를 **요청 비용**으로 기록한다.
2. Basic Pitch 워커를 하나 띄워 예열하고, 늘어난 VRAM(`cudaMemGetInfo`)과 컨테이너 메모리를 **워커 비용**으로 기록한다.
   - 메모리는 cgroup `memory.stat`의 `anon`으로 잰다.
   - CUDA 라이브러리의 페이지 캐시는 회수할 수 있어 OOM을 일으키지 않는데, 그대로 세면 실제보다 1 GiB 넘게 크게 잡히기 때문이다.
3. 후보를 작은 것부터 본다. **현재 사용량 + 아직 띄우지 않은 워커 수 × 워커 비용 + 칸 수 × 요청 비용**이 아래 두 예산 안에 모두 들어가면, 워커를 그 수만큼 늘린다.
   - `HTI_VRAM_BUDGET_FRACTION`(기본 0.85) × VRAM
   - `HTI_MEMORY_BUDGET_FRACTION`(기본 0.85) × 컨테이너 메모리 한도
4. 한 칸도 들어가지 않으면 시작에 실패한다. 고른 값과 측정값은 `GET /health`의 `runtime`과 로그 `Inference capacity`에 남는다.

CPU·MPS에서는 메모리보다 CPU 경합이 한계이므로 가장 작은 후보를 쓴다.

### GT 1030 실측 (메모리 한도 6Gi Pod)

| 항목 | 값 |
|---|---|
| VRAM 전체 / 예산 | 1993 / 1694 MiB |
| HTI 요청 1건(60초) | VRAM 163 MiB, RSS 160 MiB |
| Basic Pitch 워커 1개 | VRAM 80 MiB, 메모리 약 0.5 GiB(anon) |
| 워커 4개를 띄운 뒤 VRAM 사용량 | 400 MiB |
| 워커 4개를 띄운 뒤 anon 메모리 | 약 3.0 GiB (서버 약 1.1 GiB) |

**이 GPU에서는 VRAM이 아니라 컨테이너 메모리가 동시 처리 수를 정한다.** 워커마다 CUDA 컨텍스트와 라이브러리 때문에 약 0.5 GiB를 따로 쓴다.

- 처음 3Gi 한도로 워커 4개를 고정해 띄웠을 때 OOMKilled가 났다. 이 일로 메모리 예산을 계산에 넣었다.
- 운영 manifest는 requests 3Gi, limits 4Gi로 정했다. 위 측정값으로 계산하면 4Gi에서는 3칸이 된다. 실제 값은 배포 후 `/health`로 확인한다.

## 3. 시작 시 모델 사전 적재

- uvicorn이 요청을 받기 전(`app/main.py` 모듈 적재 시점)에 다음을 끝낸다.
  - v4 신경망, GTCRN, PESTO를 장치에 올리고 예열한다.
  - 위의 동시 처리 계산을 한다(60초 요청 한 건 실행).
  - 칸 수만큼 Basic Pitch 워커를 띄운다.
- Basic Pitch는 요청마다 프로세스를 띄우던 방식(요청당 약 2초 고정 비용, 새 Pod의 첫 호출 16초)을 상주 워커 풀로 바꿨다(`BasicPitchTranscriber`).
  - 각 워커는 모델을 한 번만 올린다.
  - 2초짜리 화음으로 예열하면서 numba JIT 캐시도 만든다. 첫 워커가 컴파일하고, 이후 워커는 같은 디스크 캐시를 읽는다.
  - 요청에 응답하지 않거나 죽은 워커는 버리고, 다음 요청 때 새로 띄운다.
  - 통신은 stdin/stdout의 줄 단위 JSON이다. 라이브러리가 출력하는 로그는 stderr로 보내 응답과 섞이지 않게 했다.
- `/health`는 이 작업이 모두 끝난 뒤에야 응답하므로, Ready가 된 Pod는 첫 요청도 평소 속도로 처리한다(첫 INSTRUMENT 20초 0.56초).
- 그 대신 Pod 시작부터 Ready까지 약 36초가 걸린다. 운영 startupProbe(5초 × 60회)는 충분하다.

## 운영 배포 시 달라지는 점 (narackrock-deploy)

- `runtimeClassName: nvidia`와 `nvidia.com/gpu: 1`을 지정한다.
- device plugin이 GPU를 나눠 주지 않으므로 롤링 업데이트의 surge Pod는 스케줄되지 않는다. 그래서 Deployment 전략을 `Recreate`로 바꿨다.
  - 배포할 때마다 새 Pod가 준비될 때까지(약 36초 + 이미지 받기) HTI를 쓸 수 없다.
  - 그동안 백엔드는 `HTI_TRANSFORM_FAILED`를 돌려준다.
- 이미지가 커졌다(PyTorch CUDA 휠과 `nvidia-*` 라이브러리 약 6.6 GB, Basic Pitch 환경 약 1 GB). VM 디스크는 64 GiB로 늘렸다.

## 같은 노드에서 측정하다 생긴 장애

측정용 Pod를 운영 노드(VM 메모리 10 GiB, swap 없음)에 띄웠다가 2026-11-22 20:39부터 약 8분 동안 서비스가 중단됐다.

1. 이 노드에서는 컨테이너 안의 프로세스가 같은 컨테이너의 프로세스에도 시그널을 보내지 못한다(`kill`이 `EPERM`).
   - 이전 측정 서버가 종료되지 않은 채로 새 측정 Pod가 겹쳤고, 노드 메모리가 가득 찼다.
   - 운영 HTI 종료 로그의 `signal.raise_signal` `PermissionError`도 같은 원인으로 보인다.
2. 복구 조치:
   - Guest Agent로 VM에서 측정 프로세스를 강제 종료했다.
   - 이후 Traefik이 ServiceLB Pod IP를 클라이언트로 보게 돼 `narackrock.com`이 허용 목록에서 403으로 막혔다. ServiceLB Pod를 재시작해 복구했다.
3. 코드 반영: 워커 종료는 stdin을 닫는 것을 기본으로 하고, 강제 종료가 실패하면 경고만 남긴다.
4. **운영 노드에서는 측정용 Pod를 띄우지 않는다.**

## 하지 않은 것

- 운영 manifest(4Gi)로 배포한 뒤의 측정. 이 문서의 GPU 값은 6Gi 측정 Pod(동시 처리 4)의 값이다.
- `enhance`가 실제로 적용되는 잡음 입력, 반주가 섞인 AUTO 입력의 처리 시간
- 폰에서 백엔드로 업로드하는 시간을 포함한 사용자 체감 시간
