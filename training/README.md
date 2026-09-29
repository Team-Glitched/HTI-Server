# HTI 학습 파이프라인

첫 번째 학습 대상은 반주 없는 단일 보컬·허밍이다. 이후 `sourceType=instrument`와
`instrument=piano|guitar|...` 데이터를 사용해 단일 악기별 모델을 추가한다. 서로 다른
악기나 보컬·악기를 한 모델에 섞는 것은 별도의 멀티태스크 단계로 남긴다.

## 데이터 계약

매니페스트는 JSON Lines 형식이다. 경로는 매니페스트 파일을 기준으로 해석된다.

```json
{"id":"voice-0001","audioPath":"audio/voice-0001.wav","annotationPath":"annotations/voice-0001.json","split":"train","sourceType":"vocal","performerId":"singer-001","license":"owned-with-training-consent"}
```

필수 정책:

- `train`, `validation`, `test`가 모두 존재해야 한다.
- 같은 `performerId`는 서로 다른 split에 들어갈 수 없다.
- 모든 데이터는 학습에 사용할 수 있는 `license` 또는 권리 정보를 가져야 한다.
- 보컬 v1 라벨에는 동시에 두 음이 존재할 수 없다.
- 실제 사람 목소리는 별도로 동의 기록을 관리해야 한다.

권장 라벨 형식은 초 단위 노트다.

```json
{
  "durationSeconds": 1.5,
  "notes": [
    {"pitch": 60, "startSeconds": 0.1, "endSeconds": 0.7, "velocity": 100}
  ]
}
```

기존 서비스의 `bpm`, `ppq`, `midiNotes` JSON도 입력 라벨로 사용할 수 있다.

## 실행 순서

```bash
python3 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install -e '.[dev,train,data]'

python -m training.cli validate \
  --manifest /path/to/dataset/manifest.jsonl

python -m training.cli prepare \
  --manifest /path/to/dataset/manifest.jsonl \
  --output-dir data/training/cache/vocal-v1

python -m training.cli train \
  --index data/training/cache/vocal-v1/index.jsonl \
  --output-dir artifacts/checkpoints/vocal-v1

python -m training.cli evaluate \
  --checkpoint artifacts/checkpoints/vocal-v1/vocal-v1-best.pt \
  --index data/training/cache/vocal-v1/index.jsonl

python -m training.cli calibrate \
  --checkpoint artifacts/checkpoints/vocal-v1/vocal-v1-best.pt \
  --index data/training/cache/vocal-v1/index.jsonl \
  --output artifacts/checkpoints/vocal-v1/vocal-v1-calibrated.pt

python -m training.cli export \
  --checkpoint artifacts/checkpoints/vocal-v1/vocal-v1-best.pt \
  --output artifacts/exports/vocal-v1.pt2
```

## 데이터 없이 파이프라인 점검

```bash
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

데모 데이터는 파이프라인이 끝까지 실행되는지 확인하기 위한 합성 정현파다. 모델 품질을
의미하지 않으며 실제 체크포인트로 배포하면 안 된다.

## 실제 HumTrans 파일럿 재현

HumTrans는 `CC BY-NC 4.0`이므로 아래 데이터와 체크포인트는 비상업적 연구·평가에만
사용한다. 전체 14.7GB ZIP을 내려받지 않고 선택한 파일만 원격 추출한다. 기본 설정은
가수 6명을 학습, 2명을 검증, 2명을 테스트에 배정해 가수 누출을 방지한다.

```bash
python -m training.cli import-humtrans \
  --output-dir data/training/humtrans/pilot \
  --train-per-performer 10 \
  --eval-per-performer 5

python -m training.cli prepare \
  --manifest data/training/humtrans/pilot/manifest.jsonl \
  --output-dir data/training/cache/humtrans-pilot \
  --config configs/vocal_humtrans_pilot.json

python -m training.cli train \
  --index data/training/cache/humtrans-pilot/index.jsonl \
  --output-dir artifacts/checkpoints/humtrans-pilot-v2 \
  --config configs/vocal_humtrans_pilot.json \
  --epochs 30 --device cpu

python -m training.cli calibrate \
  --checkpoint artifacts/checkpoints/humtrans-pilot-v2/vocal-v1-best.pt \
  --index data/training/cache/humtrans-pilot/index.jsonl \
  --output artifacts/checkpoints/humtrans-pilot-v2/vocal-v1-calibrated.pt

python -m training.cli evaluate \
  --checkpoint artifacts/checkpoints/humtrans-pilot-v2/vocal-v1-calibrated.pt \
  --index data/training/cache/humtrans-pilot/index.jsonl \
  --split test --device cpu
```

실행된 파일럿의 고정 결과는 `artifacts/reports/humtrans-pilot-v2.json`에 기록되어 있다.

전체 데이터 전처리는 녹음마다 원격 ZIP 범위 요청을 보내는 것보다 WAV ZIP을 한 번
로컬에 받은 뒤 병렬로 읽는 편이 빠르고 안정적이다. `--wav-archive`를 지정하면 원격
범위 요청을 사용하지 않는다. 이미 만들어진 NPZ는 그대로 재사용되므로 중단 후에도
같은 명령으로 이어갈 수 있다.

```bash
curl -L -C - -o data/training/cache/humtrans-max-v4/.work/all_wav.zip \
  https://huggingface.co/datasets/dadinghh2/HumTrans/resolve/main/all_wav.zip

python -m training.cli prepare-max-humtrans \
  --output-dir data/training/cache/humtrans-max-v4 \
  --corrected-label-dir /tmp/humming-transcription/heurestic_filtered_onsets_offsets \
  --reference-index /path/to/fixed-evaluation-index.jsonl \
  --config configs/vocal_humtrans_all_v4_factorized.json \
  --wav-archive data/training/cache/humtrans-max-v4/.work/all_wav.zip \
  --workers 8 --include-evaluation-speakers --discard-train-audio
```

최종 학습·평가와 체크포인트 적용이 끝난 뒤 `all_wav.zip`만 삭제해 공간을 회수한다.
전처리된 NPZ, 인덱스 및 모델 산출물은 보존한다.

## 보정 라벨을 사용한 확장 학습 재현

원본 HumTrans MIDI의 부정확한 onset/offset 대신 보정 저장소의 heuristic-filtered
라벨을 사용한다. 보정 라벨 ZIP은 이 프로젝트에 재배포하지 않으며, 저장소를 별도로
받은 뒤 디렉터리를 지정해야 한다. 현재 확인 시 해당 보정 저장소에는 명시적 라이선스
파일이 없으므로 연구용 로컬 실험 외의 사용·재배포 전에는 권리 확인이 필요하다.

```bash
git clone https://github.com/shubham-gupta-30/humming_transcription.git /tmp/humming-transcription

python -m training.cli import-humtrans \
  --output-dir data/training/humtrans/expanded-corrected \
  --train-per-performer 30 \
  --eval-per-performer 15 \
  --seed 20260927 \
  --corrected-label-dir /tmp/humming-transcription/heurestic_filtered_onsets_offsets \
  --correction-source-revision 55cddcbba13b22e6e979ce9f4f6e43100130e137

python -m training.cli validate \
  --manifest data/training/humtrans/expanded-corrected/manifest.jsonl

python -m training.cli prepare \
  --manifest data/training/humtrans/expanded-corrected/manifest.jsonl \
  --output-dir data/training/cache/humtrans-expanded-corrected \
  --config configs/vocal_humtrans_pilot.json

python -m training.cli train \
  --index data/training/cache/humtrans-expanded-corrected/index.jsonl \
  --output-dir artifacts/checkpoints/humtrans-expanded-v3 \
  --config configs/vocal_humtrans_pilot.json \
  --epochs 30 --device cpu
```

완료된 실험의 데이터 규모, 분할, 최종 지표와 체크섬은
`artifacts/reports/humtrans-expanded-v3.json`에 고정해 두었다.

## 400개 확장 및 YIN 결합 비교

기존 240개를 모두 유지하고 학습 화자당 50개, 검증·테스트 화자당 25개로 늘리면
총 400개가 된다. `compare-hybrid`는 검증 세트에서 YIN 신뢰도·옥타브 보정·구간
중앙값 방식을 선택한 뒤 테스트셋에서 신경망 단독과 비교한다.

```bash
python -m training.cli compare-hybrid \
  --checkpoint artifacts/checkpoints/humtrans-expanded-v4-400/vocal-v1-calibrated.pt \
  --index data/training/cache/humtrans-expanded-corrected-400/index.jsonl \
  --output artifacts/reports/humtrans-expanded-v4-400-hybrid.json \
  --device cpu
```

이번 실험에서는 YIN 결합이 Raw Pitch Accuracy를 0.4621에서 0.4555로 낮췄기 때문에
기본 추론 방식으로 채택하지 않았다. 전체 비교는
`artifacts/reports/humtrans-expanded-v4-400.json`에 기록했다.

## 사전학습 음높이 모델 4종 비교

CREPE tiny, RMVPE, PESTO, FCPE를 동일한 화자 분리 HumTrans 검증 50개와 테스트
50개에서 비교한다. 각 모델의 유성 판정 임계값은 검증셋에서만 선택하고 테스트에서는
고정한다. CREPE는 공식 TensorFlow tiny 모델과 local-average decoder를 사용한다.
RMVPE 공개 가중치는 별도로 받아야 한다.

```bash
pip install -e ".[train,benchmark]"
curl -L -o /tmp/rmvpe.pt \
  https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/rmvpe.pt

python -m training.cli benchmark-pitch \
  --index data/training/cache/humtrans-expanded-corrected-400/index.jsonl \
  --output-dir artifacts/benchmarks/f0-400 \
  --rmvpe-checkpoint /tmp/rmvpe.pt \
  --device cpu
```

고정 테스트 결과는 다음과 같다. `x realtime`은 높을수록 빠르다.

| 모델 | 음높이 정확도 | 크로마 정확도 | Voicing F1 | 전체 정확도 | 속도 |
| --- | ---: | ---: | ---: | ---: | ---: |
| FCPE | **45.55%** | **60.89%** | 88.91% | 54.05% | **28.75x** |
| PESTO | 45.28% | 60.07% | **89.70%** | **55.56%** | 8.70x |
| CREPE tiny | 44.71% | 58.71% | 87.31% | 54.01% | 8.84x |
| RMVPE | 44.50% | 59.72% | 88.85% | 54.03% | 13.84x |

현재 직접 학습한 400개 모델은 같은 테스트셋의 직접 추론 경로에서 음높이 정확도
46.21%, Voicing F1 88.97%였다. 따라서 단일 모델 교체보다는 FCPE를 빠른 보조
음높이 후보로 사용하고, PESTO의 voicing을 결합한 뒤 검증셋에서 융합 규칙을 다시
학습하는 방향이 적합하다. 전체 수치, 임계값, 체크섬과 지표 정의는
`artifacts/benchmarks/f0-400/report.json`에 있다.
# Male low-register expansion

The GTSinger adapter downloads only natural-singing control phrases from three
bass singers and one Korean tenor. It keeps phrases containing MIDI 55 or below,
extracts prepared features, records the pinned source revision and license, and
removes the temporary source WAV files after each example.

```bash
python -m training.cli prepare-gtsinger-low \
  --output-dir data/training/cache/gtsinger-male-low-v1 \
  --config configs/vocal_humtrans_all_v4_factorized.json \
  --max-per-performer 200 \
  --workers 8

python -m training.cli merge-indexes \
  --base-index data/training/cache/humtrans-max-v4/index.jsonl \
  --additional-index data/training/cache/gtsinger-male-low-v1/index.jsonl \
  --output data/training/cache/humtrans-gtsinger-male-low-v5/index.jsonl
```

The fixed HumTrans validation and test rows come only from the base index. New
GTSinger rows are train-only, so evaluation speakers and thresholds remain
isolated from the expansion data.

# In-domain low-register humming expansion

The MIR-QBSH adapter uses the corpus' manually corrected 32 ms pitch vectors,
selects real singing/humming recordings with median MIDI 55 or below, and makes
a deterministic performer-disjoint holdout. It keeps only prepared features and
opaque performer identifiers; names from the corpus metadata are never copied.

```bash
python -m training.cli prepare-mir-qbsh-low \
  --source-dir data/training/cache/mir-qbsh-v1/.work/source/MIR-QBSH-corpus \
  --output-dir data/training/cache/mir-qbsh-low-v1 \
  --config configs/vocal_mir_qbsh_low_v6.json \
  --workers 8

python -m training.cli merge-indexes \
  --base-index data/training/cache/humtrans-max-v4/index.jsonl \
  --additional-index data/training/cache/mir-qbsh-low-v1/index.jsonl \
  --output data/training/cache/humtrans-mir-qbsh-low-v6/index.jsonl
```

Only MIR-QBSH `train` rows enter the merged training index. Its held-out test
performers are evaluated separately, while the original HumTrans validation and
fixed test splits remain unchanged.
