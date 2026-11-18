# 나락락 HTI(Humming-to-MIDI) 변환 품질 진단 및 개선 리포트

- **작업 브랜치**: `fix/hti-transcription-quality` (기준 커밋: `09d7327`)
- **대상 저장소**: `hti-server` (`/Users/kimmingun/narackrock/hti-server`)
- **기본 엔진 / 체크포인트**: `hti-vocal-neural-v4` / `artifacts/checkpoints/humtrans-max-v4-factorized/vocal-v4-final.pt`
- **체크포인트 SHA-256**: `5b2c27a2bd93833984cdd30a81de992f194a2a1fac6a9d6e471caf17845ee888`
- **제약 준수**: 체크포인트 가중치·구조 변경/재학습 없음, 기존 API 경로·multipart 필드·MIDI JSON 응답 계약 유지, 외부 공개 음원 미포함.

---

## 1. End-to-End 녹음 → MIDI → 피아노롤 흐름 및 문서·코드 불일치

나락락 프론트엔드, Spring 백엔드, HTI FastAPI 서버를 코드 기준으로 대조한 결과, 기존 문서([README.md](../README.md), [docs/HTI_WORK_CONTEXT.md](HTI_WORK_CONTEXT.md), [docs/MODEL_INTEGRATION.md](MODEL_INTEGRATION.md))와 실제 구현 사이에 아래 차이가 존재한다.

1. **프론트엔드 호출 경로 차이 (`README.md:47-59` vs 실제 코드)**
   - [README.md](../README.md)는 프론트엔드가 `POST /api/v1/clips/{clipId}/hti-transform`을 직접 호출할 수 있는 예시(`bpm`, `ppq`, `velocity`, `quantize`, `min_note_ms`)를 적고 있다.
   - 실제로는 `frontend/src/features/composition/composition-actions.ts`의 `recordingToMidi`가 `prepareAudioFile`(`OfflineAudioContext(2, frames, 44_100)`)로 스테레오 44.1 kHz 16-bit PCM WAV를 생성한 뒤, `frontend/src/lib/api/composition.ts`의 `transformRecordingToMidi`를 통해 Spring 백엔드 `POST /api/v1/projects/{projectId}/hti-transform`에 `FormData("audio")`만 전송한다.
2. **Spring → HTI 전달 필드 및 `clipId` 매핑 (`HtiMidiTransformController`, `HtiMidiTransformUseCase`, `HtiMidiRestAdapter`)**
   - Spring `HtiMidiTransformController`는 `@RequestPart("audio")`만 받으며, `HtiMidiTransformUseCase`는 `request.projectId()`를 HTI의 `clipId`로 넘기고 `project.getBpm()`, `project.getPpq()`만 `HtiMidiRestAdapter`로 전달한다.
   - `velocity`, `quantize`, `min_note_ms`는 전달되지 않으므로 HTI 서버(`app/api.py:58-62`)의 기본값(`velocity=100`, `quantize=0`, `min_note_ms=80`)이 사용된다. (참고: `quantize`는 불리언이 아닌 그리드 틱 분주 정수 `{0, 4, 8, 16, 32}`이며 `0`이 비활성화다.)
3. **빈 `midiNotes` 응답 처리 차이 (`HtiMidiTransformUseCase` vs `hti-midi-flow.ts`)**
   - Spring `HtiMidiTransformUseCase`는 `durationTick <= 0` 또는 `midiNotes == null`일 때만 예외를 던지며 `midiNotes == []`는 허용한다.
   - 프론트엔드 `createHtiMidiLayerPlan`(`frontend/src/features/composition/hti-midi-flow.ts:23-25`)은 `midiNotes.length === 0`이면 트랙·드래프트를 생성하지 않고 오류 메시지로 차단한다. 따라서 완전 무음/잡음에서 `midiNotes: []`를 반환하면 피아노롤에 쓰레기 노트가 생기는 문제를 프론트엔드 단계까지 일관되게 막을 수 있다.
   - 부수적으로 `composition-actions.ts`는 `createTrack` 시 `createHtiMidiLayerPlan`이 만든 `plan.name`(`"HTI MIDI ${trackCount + 1}"`) 대신 `layerName(instrument, composition)`을 사용하고 있다.
4. **응답 JSON 내 `engine` 위치 (`app/api.py` vs `app/domain/models.py`)**
   - `GET /`와 `GET /health`는 최상위 키 `"engine": "hti-vocal-neural-v4"`를 반환한다.
   - `POST /api/v1/clips/{clipId}/hti-transform`은 최상위에 `clipId`, `status`, `jsonUrl`, `durationTick`, `bpm`, `ppq`, `durationMs`, `midiNotes`를 두고, `"engine"`은 `diagnostics.engine` 아래에 포함된다(`app/domain/models.py:95-105`).
5. **모델 문서 버전 차이 (`docs/MODEL_INTEGRATION.md:3, 45`)**
   - `docs/MODEL_INTEGRATION.md`는 이전 `humtrans-max-v3/vocal-v3-utility-refiner.pt`(`v3`) 기준이 남아 있으나, 실제 `app/main.py`는 `artifacts/checkpoints/humtrans-max-v4-factorized/vocal-v4-final.pt`(`hti-vocal-neural-v4`)를 로드한다.
6. **Spring → HTI `502` 연결 이슈 (`ProjectApplicationConfiguration.java:81`)**
   - 백엔드는 Java 기본 `HttpClient` 기반 `RestClient.builder().baseUrl(baseUrl).build()`를 사용해 Uvicorn(HTTP/1.1) 상대로 HTTP/2 `h2c` 업그레이드를 시도하며 `502`가 발생한다. 이는 백엔드 HTTP/1.1 클라이언트 설정 영역이므로 본 리포트에서는 범위 밖 연결 이슈로 분리하고 HTI 직접 추론·HTTP 계약을 기준으로 검증했다.

---

## 2. 오디오 디코딩 ~ 최종 MIDI 노트 생성 단계별 원인 진단 및 근거

| 단계 | 모듈 / 함수 | 발견된 원인 | 측정 근거 |
| --- | --- | --- | --- |
| **1. Log-Mel 특징 추출** | `training/features.py` `log_mel_spectrogram` | 완전 무음(`mel_power == 0`)에서도 `reference = max(mel_power.max(), 1e-10)`로 나누어 `1e-10 / 1e-10 = 1.0` (`0 dB`, 정규화 `+1.0`)이 모든 프레임·멜 빈에 채워졌다. 또한 클립 전역 최대 파워 기준 정규화로 인해 정적 백색/갈색 잡음도 가장 큰 프레임이 `0 dB`로 스케일 업되었다. | 수정 전 완전 무음 6클립에서 각 2개 노트, `/tmp/narackrock-qa.Kf8sSJ/silence.wav`에서 `[59, 55]` 2개 노트 생성. 반면 특징 행렬을 0으로 두면 `ext.model` 출력은 `base v_prob min=0.003786, max=0.034386, mean=0.009752`, `refined v_prob max=0.011200`으로 급락. |
| **2. Voicing Refiner 특징** | `training/voicing_refiner.py` `build_refiner_features` | `rms_db = 20*log10(max(rms, 1e-8))`에서 클립의 20% 이상이 디지털 무음(`rms=0` → `-160 dB`)이면 20퍼센타일 바닥이 `-160 dB`가 되어 `relative_rms_db`가 `+127..+148 dB`로 폭증했다(Refiner 스케일러 기준 `featureMean=9.18`, `featureScale=24.83`). | HumTrans-20 실데이터의 20퍼센타일 `rms_db` 범위는 `-67.30 dB ~ -16.44 dB`였으며 디지털 무음 `-160 dB`는 비현실적 이상치였다. `-65.0 dB` 하한 클램핑 후 다이나믹 레인지 테스트 `q_amp=0.05`에서 누락되던 `62`(옥타브 예측 `74`)를 복구. |
| **3. Sequence Decoder & Onset Peak** | `training/sequence_decoder.py` `decode_voicing`, `app/infrastructure/neural_pitch_extractor.py` `_onset_peaks` | 체크포인트 `decoder_config`에 `periodicity_threshold=0.9`, `periodicity_bypass_threshold=0.5`, `rms_db_margin=0.0`이 설정되어 있는데, `decode_voicing` 마지막에 `eligible |= probability >= periodicity_bypass_threshold`가 무조건 실행되어 주기성이 없는 잡음(`periodicity < 0.2`)까지 모두 유성음으로 통과했다. 또한 `_onset_peaks`에서 `onset &= voiced`가 발성 직전 피크를 지우고 `onset[1:] |= voiced[1:] & ~voiced[:-1]`가 1프레임(`11.6 ms`) 무성 드롭아웃 뒤에도 강제로 `onset=True`를 부여했다. | 백색 잡음(`per max=0.134..0.152`, `v_prob_mean=0.999`, `ref_prob_max=0.778..0.801`), 갈색 잡음(`per max=0.000`, `v_prob_mean=0.954`, `ref_prob_max=0.876`)이 모두 우회 통과되었다. 반대로 작은 허밍 `amp=0.001`은 `rms=0.00049, per p50=1.000, base v_prob mean=0.878, ref_prob max=0.946`였고, HumTrans-20 실제 유성 14,960프레임의 최소 `rms=0.007412`, `per < 0.40` 프레임은 `0 / 14,960 (0.00%)`였다. |
| **4. 세그멘테이션 & 노트 병합** | `app/application/transcribe.py` `TranscribeAudio._segment` | `finish()` 내부에서 개별 피치 구간이 `min_note_seconds`(`80 ms`) 미만이면 즉시 폐기되었다. 한 음 내부의 비브라토/호흡 흔들림(`gap < 0.07s`)으로 조각이 `< 80 ms`씩 나뉘면 전체 발성이 소멸되거나, 짧은 글리치 앞뒤가 같은 음 높이의 중복 노트로 분할되었다. | 수정 전 HumTrans-20에서 프레임 검출은 `14,960`프레임이었으나 최종 노트는 `14,469`프레임으로 **491프레임 소실**, `>= 80 ms` 유성 구간 **6회 통째 누락(`93~197 ms`)**, `not onset` 동일 피치 분할(glitch splits) **10건** 발생. `mid-register.wav`와 `low-register.wav`에서도 마지막 음이 `[79, 79]`, `[60, 60]`처럼 중복 분할됨. |
| **5. 평가 라벨 및 시간 정렬 영향** | `download_sample.py`, `all_midi.zip`, `corrected-test.zip` | `humtrans-eval` 20개 클립은 `download_sample.py:56-70`이 `corrected-*` 목록을 모두 제외한 결과, 시작 무음 정렬이 되지 않은 악보 기반 `all_midi.zip`만 평가에 사용되었다. 또한 `all_midi.zip`에서 `_D` 접미사 여부에 따라 남녀 음역/옥타브 라벨 규칙이 다르다. | `corrected-test.zip`과 `all_midi.zip` 440쌍 비교(44.1 kHz 샘플 인덱스 기준): raw MIDI 중 `381/440`개가 `t=0.0s`에서 시작하며 첫 노트 온셋 차이 평균 `+0.336s`(중앙값 `+0.264s`, P90 `+0.952s`, 범위 `-1.747s..+1.503s`), 전체 매칭 노트 온셋 오차 평균 `+0.312s`(절대 평균 `0.385s`), 총 유성 길이 비율 `0.7098`(3952.64s / 5568.83s). 정답 온셋/오프셋 오라클조차 raw MIDI 대비 `±120ms` 기준 **`2,526 / 11,098 (22.76%)`**만 일치. |

---

## 3. 적용한 수정 vs 보류한 후보 및 판단 근거

### 3.1 적용한 수정

1. **완전 무음 0dB 정규화 제거** (`training/features.py:52-58`)
   - `max_power <= 1e-10`일 때 `np.zeros_like(mel_power, dtype=np.float32)`를 반환하도록 수정했다.
   - **근거**: 무음이 `+1.0`(최대 에너지)로 CNN에 입력되는 명백한 버그이며 기대 출력(`[]`)이 명확하다.
2. **Voicing Refiner 디지털 무음 노이즈 바닥 클램핑** (`training/voicing_refiner.py:78-80`)
   - `noise_floor_db = max(float(np.percentile(rms_db, 20.0)), -65.0)`로 하한을 `-65.0 dB`로 제한했다.
   - **근거**: HumTrans-20 실음성의 20퍼센타일은 `-67.30 ~ -16.44 dB` 범위인 반면, 20% 이상 디지털 `0` 패딩이 들어간 입력에서만 `-160 dB`가 나와 `relative_rms` 특징 분포(`mean 9.18`)를 붕괴시키기 때문이다.
3. **고신뢰 바이패스 뒤 절대 물리 하한(`min_rms`, `min_periodicity`) 적용** (`training/sequence_decoder.py:19-48, 128-142`, `app/infrastructure/neural_pitch_extractor.py:73-81`)
   - `SequenceDecoderConfig`에 `min_rms`(기본 런타임 전달값 `1e-4`), `min_periodicity`(주기성 게이트 사용 시 기본 `0.35`)를 추가하고 `periodicity_bypass_threshold` **이후**에 적용했다.
   - **근거**:
     - 무음/백색/갈색/1-LSB 디더 잡음은 모두 `rms < 1e-4`이거나 `periodicity <= 0.15`이므로 **0개**로 완전 차단된다.
     - 작은 허밍(`amp=0.0005` 이상, `amp=0.001` 기준 `rms=0.00049, per=1.000`)과 HumTrans-20 전체 유성 프레임(`min_rms=0.007412`, `per < 0.40` 0%)은 여유 있게 하한 위에 존재하므로 작은 허밍이나 실제 발성을 자르지 않는다.
4. **단기 드롭아웃 재발성 억제 & 구간 단위 흡수/병합** (`app/infrastructure/neural_pitch_extractor.py:187-200`, `app/application/transcribe.py:18-150`)
   - `_onset_peaks`: 6프레임(`~70 ms`) 미만 무성 공백 뒤에 복귀할 때는 주변 윈도우(`probability.max() >= self.onset_threshold`)에 신경망 onset 피크가 있을 때만 새 onset으로 인정한다.
   - `_segment`: `< min_note_seconds` 조각을 즉시 버리지 않고, `max_unvoiced_gap (0.07s)` 이내로 인접한 발성들을 그룹핑한 뒤 (a) `not onset` 짧은 흔들림 조각을 인접 구간에 흡수(`_absorb_short_fragments`)하고 (b) 재발성 없는 동일 피치 분할 및 `0.25s` 미만의 `±12` 반음 옥타브 튐을 병합(`_merge_unarticulated_segments`)한 다음 최종 `min_note_seconds` 필터를 적용한다.
   - **근거**: 별도 튜닝 데이터 없이도 **재발성(`onset=True`) 또는 `>= 30ms` 이상 무음 간격을 가진 의도적 반복음은 분리 유지**하면서, 발성 중 잠깐의 음높이 흔들림/드롭아웃으로 인한 발성 통째 누락(`6 -> 0`)과 비의도적 중복 분할(`10 -> 0`)만 제거한다.

### 3.2 보류(실험 기록만 유지)한 후보

1. **YIN 기반 옥타브 융합 (`training/octave_fusion.py` `OctaveFusionConfig`) — 보류**
   - **관찰 결과**: 합성 저음역 4배음 신호(`A2~E3`)에서는 neural v4가 `+12` 반음 위로 예측하는 경우가 많아 `OctaveFusionConfig(0.9, 1.01, 0.5, 5, 24, 3)` 적용 시 합성 매칭이 **`88/144 → 142/144`**로 크게 상승한다.
   - **보류 이유**: HumTrans `TEST` 데이터는 퍼포머별로 `_D`(옥타브 이조 표기) 적용 비율이 달라(여성 `65.1%~98.7%`, 남성 `26.8%~100.0%`, 20클립 샘플 중 `10/20` `_D`), 샘플 내 여성 10개 + `M03` `_D`/`_DD` 2개는 YIN과 라벨이 일치(`-0.3~+0.3` 반음)하지만 **이조되지 않은 남성 8개(`M01, M02, M04, M05`)의 라벨이 실제 음향 F0(YIN)보다 `+12.0~+12.5` 반음 높은 악보 옥타브(트레블 기준)**로 기록되어 있다. 기본 v4 모델은 학습 분포를 따라 이 남성 음성을 악보 옥타브에 맞춰 예측하고 있어, YIN 옥타브 융합을 강제하면 오히려 HumTrans-20 실데이터 `all-frames RPA`가 **`0.38166 → 0.28687`**, `M-frames RPA`가 **`0.30895 → 0.12875`**, 시퀀스 순서 정확 피치 F1이 **`0.80267 → 0.63757`**로 하락한다. 체크포인트 재학습/별도 검증셋 없이 기본 inference에 강제 적용할 수 없어 보류했다.
2. **외부 사전학습 F0 모델 교체 (`artifacts/benchmarks/f0-400/report.json`) — 보류**
   - 기존 50개 테스트 분할 벤치마크에서 `vocal-v4` 참조 모델(`rawPitchAccuracy = 0.4621`)이 이미 `fcpe (0.4555)`, `pesto (0.4528)`, `crepe (0.4471)`, `rmvpe (0.4450)`보다 높고 옥타브 오차율(`0.1400~0.1535`)도 유사하며, 제약 조건상 기본 엔진·가중치 유지를 따라 배제했다.

---

## 4. 수정 전·후 정량 비교

### 4.1 합성 벤치마크 및 QA WAV 파일 검증 (`evaluate_hti_now.py` & `compare_before_after.py`)

| 항목 | 수정 전 (`BEFORE`) | 수정 후 (`AFTER`) | 비고 |
| --- | --- | --- | --- |
| **합성 36클립 매칭 (low/mid/high/all)** | `6 / 34 / 47 / 87` (144개 중, perfect `17`) | `6 / 34 / 48 / 88` (144개 중, perfect `19`) | high 48/48, chroma `139 → 142` |
| **합성 무음 6클립 노트 수** | `[2, 2, 2, 2, 2, 2]` (총 12) | **`[0, 0, 0, 0, 0, 0]` (총 0)** | 완전 무음 오검출 100% 제거 |
| **합성 백색 잡음 6클립 노트 수** | `[3, 4, 5, 6, 4, 11]` (총 33) | **`[0, 0, 0, 0, 0, 0]` (총 0)** | 백색 잡음 오검출 100% 제거 |
| **추가 부정 테스트 (`brown_noise` / `dither_1lsb`)** | `4` / `5` | **`0` / `0`** | 저주파 럼블·양자화 디더 차단 |
| **QA WAV (`silence.wav` / `noise.wav`)** | `[59, 55]` (2) / `[59,59,59,59,59,55]` (6) | **`[]` (0) / `[]` (0)** | FastAPI HTTP 응답 일치 |
| **QA WAV (`mid-register.wav` / `low-register.wav`)** | `[72, 76, 79, 79]` / `[57, 60, 60, 64]` | **`[72, 76, 79]` / `[57, 60, 64]`** | 끝단 중복 분할 노트 제거 |
| **합성 36클립 전체 실행 시간** (모델 로드 포함) | `4.1420s` | **`3.2692s`** | 동일 워크로드 하위 프로세스 실측 |

### 4.2 실제 허밍 20개 비교 (HumTrans `humtrans-eval`, 총 `302.7954s`, 정답 노트 `527`개)

| 지표 (`measure.py` / `compare_before_after.py`) | 수정 전 (`BEFORE`) | 수정 후 (`AFTER`) | 변화 |
| --- | --- | --- | --- |
| **프레임 레벨 `all-frames` RPA / RCA** | `0.38166` / `0.39433` | `0.38166` / `0.39433` | 동일 (모델 출력 보존) |
| **프레임 레벨 `all-frames` Voicing Recall / Precision / F1** | `0.59573` / `0.94906` / `0.73199` | **`0.59598` / `0.94908` / `0.73218`** | 소폭 개선 (`+0.00019`) |
| **최종 MIDI 노트 프레임 `all-notes` RPA / RCA / Overall** | `0.37444` / `0.38598` / `0.39976` | **`0.38103` / `0.39215` / `0.40463`** | 프레임 소실 복구 효과 (`+0.00659` RPA) |
| **최종 MIDI 노트 프레임 `all-notes` Detected / TP / Voicing Recall / F1** | `14,469` / `13,719` / `0.57563` / `0.71636` | **`14,963` / `14,183` / `0.59510` / `0.73116`** | **464 TP 회복, 노트 Voicing F1 `+0.01480`** |
| **최종 MIDI 노트 `F-notes` / `M-notes` RPA** | `0.45614` / `0.30081` | **`0.45879` / `0.31094`** | 남성·여성 모두 상승 (`+0.00265` / `+0.01013`) |
| **최종 MIDI 노트 `F-notes` / `M-notes` Voicing F1** | `0.78811` / `0.64537` | **`0.79289` / `0.67111`** | 특히 저음/불안정 구간 M-notes `+0.02574` |
| **최종 MIDI 노트 `-12` 반음 옥타브 오차 프레임 (`minus_octave`)** | `103` | **`91`** | `-12` 프레임 (`-11.7%`) |
| **세그멘테이션 유실된 `>= 80ms` 유성 구간 수 (`lost_runs`)** | `6` | **`0`** | 짧은 발성 통째 탈락 완전 해소 |
| **비발성 글리치 중복 분할 수 (`glitch_splits`)** | `10` | **`0`** | 피아노롤 중복 조각 제거 |
| **무정렬 Raw MIDI Note F1** (ref `527`, `±120ms`) | `0.17958` (match `95`, pred `531`) | `0.17922` (match `94`, pred `522`) | 2절 참조 (`t=0` 악보 오프셋 한계) |
| **클립별 최적 시프트 정렬 후 Note F1 / Aligned Frame RPA** | `0.71834` (match `380`) / `0.49985` | **`0.72831` (match `382`) / `0.50203`** | 시간 정렬 보정 시 **Note F1 `+0.00997`** |
| **시간 무관 시퀀스 LCS Exact / Chroma Note F1** | `0.79962` (`423`) / `0.81474` (`431`) | **`0.80267` (`421`) / `0.82364` (`432`)** | 중복 노트 감소(`531→522`)로 **Chroma F1 `+0.00890`** |
| **HumTrans-20 전체 추론·측정 시간** (`302.8s` 오디오) | `4.3284s` | **`3.9185s`** | 처리 오버헤드 증가 없음 |

### 4.3 보류 후보 (`OctaveFusionConfig`) 실험 비교

| 데이터셋 & 지표 | 기본값 (`AFTER`, Fusion Off) | 실험값 (`AFTER` + `OctaveFusion`) | 평가 |
| --- | --- | --- | --- |
| **합성 36클립 매칭 (low / mid / high / total)** | `6 / 34 / 48 / 88` (`octave_high=54`) | **`46 / 48 / 48 / 142` (`octave_high=0`)** | 순수 저음역·배음 합성에서는 압도적 |
| **HumTrans-20 `all-frames` RPA / `M-frames` RPA** | **`0.38166` / `0.30895`** | `0.28687` / `0.12875` (`m_oct 0.20429`) | `_D` 미적용 남성 악보 옥타브 라벨과 충돌 |
| **HumTrans-20 정렬 Note F1 / 시퀀스 Exact F1** | **`0.72831` / `0.80267`** | `0.57875` / `0.63757` | 기본 적용 보류, 향후 옵션화 후보 |

---

## 5. 작은 허밍·다이나믹 레인지·반복음 검증 및 남은 한계

### 5.1 작은 허밍 & 다이나믹 레인지 (`compare_before_after.py`)

- **작은 허밍 (`A4-G4-E4-A4 = [69, 67, 64, 69]`, 각 340ms + 70ms 무음)**:
  - 진폭 `amp = 0.0005, 0.001, 0.002, 0.01, 0.05, 0.20` 모두 수정 후 정확히 **`[69, 67, 64, 69]`** 출력 (수정 전 `amp=0.20`에서 발생했던 spurious split `[69, 67, 76, 64, 69]`도 `[69, 67, 64, 69]`로 정정됨. 단 `amp=0.005`는 `64`가 `76`으로 옥타브 점프한 `[69, 67, 76, 69]` 출력).
- **다이나믹 레인지 (한 클립 내 큰 음 `0.50`과 작은 음 `q_amp` 혼재, `[60, 62, 64, 65]`)**:
  - `q_amp = 0.05` (`-20.0 dB` 차이): 수정 전 `[60, 72, 76, 77]`(2번 음 `62/74` 누락 + `60`이 `60+72`로 분할) → 수정 후 **`[60, 74, 76, 77]`**(4개 노트 모두 검출, 분할 제거).
  - `q_amp = 0.02` (`-28.0 dB` 차이): 수정 전 `[60, 72, 64, 64]` → 수정 후 **`[60, 64]`**(중복 분할 제거되었으나 `-28 dB` 차이의 작은 음은 여전히 미검출). 프레임 확인 결과 `note 62/65` 위치에서 모델 신뢰도 자체가 `max_conf = 0.185 / 0.311` (`< voicing_threshold 0.4`)였다.

### 5.2 긴 지속음 vs 의도적 반복음 구분

| 입력 패턴 (`A4 = 69`, 320ms 음 4회 또는 단일 지속음) | 수정 전 (`BEFORE`) | 수정 후 (`AFTER`) | 판단 |
| --- | --- | --- | --- |
| 단일 지속음 (`0.6s`, `1.2s`, `2.0s`) | `[69]`, `[69]`, `[69]` | **`[69]`, `[69]`, `[69]`** | 길게 끄는 한 음 분할 없음 |
| 같은 음 4회 반복 (`gap = 80ms / 50ms / 30ms`) | 4개씩 분리 `[69, 69, 69, 69]` | **`[69, 69, 69, 69]`** | `>= 30ms` 간격 반복음 100% 보존 |
| 같은 음 4회 반복 (`gap = 10ms` / `0ms`) | `[69, 69, 69, 69]` / `[69]` | **`[69]` / `[69]`** | 3프레임 유성 스무딩(`~35ms`)으로 무음 골이 채워지고 `onset < 0.4`이면 단일 지속음으로 병합 |

### 5.3 남은 한계

1. **초고속 스타카토 (`< 30ms` 무음 간격 + 약한 어택)**: 3프레임 유성 스무딩 및 `< 6`프레임(`~70ms`) 드롭아웃 완화 규칙상, 명확한 신경망 onset 피크(`>= onset_threshold`)가 동반되지 않는 `10ms` 이하 미세 끊김은 단일 지속음으로 합쳐질 수 있다.
2. **동일 클립 내 극단적 음량 편차 (`-28 dB` 이하)**: `log_mel_spectrogram`이 클립 전역 `max_power` 기준 `-80 dB` 동적 범위를 사용하므로, 같은 클립에 `amp=0.50` 파열음/고함과 `amp=0.02` 속삭임이 동시에 들어가면 저음량 구간의 신경망 확률 자체가 `0.18~0.31`로 떨어진다.
3. **저음역(특히 C3~E3 이하 남성 음역)의 `+12` 반음 옥타브 모호성**: 가중치 재학습 없이 추론기만으로 강제 하향 보정할 경우 `_D` 미적용 남성 가창의 악보 옥타브 일관성을 해치므로 현재 보류 상태다.
4. **백엔드 `502` / 프론트엔드 트랙명 미세 차이**: `ProjectApplicationConfiguration.java:81`의 `h2c` 문제와 `composition-actions.ts`의 트랙 이름 미사용은 본 `hti-server` 모델 범위 밖이다.

---

## 6. 재현 명령, 체크포인트, 테스트, `/health` 및 실제 WAV 변환 확인 결과

### 6.1 체크포인트 무결성 및 단위 테스트 (2026-11-14 실행 기준)

```bash
cd /Users/kimmingun/narackrock/hti-server
shasum -a 256 artifacts/checkpoints/humtrans-max-v4-factorized/vocal-v4-final.pt
# 5b2c27a2bd93833984cdd30a81de992f194a2a1fac6a9d6e471caf17845ee888  artifacts/checkpoints/humtrans-max-v4-factorized/vocal-v4-final.pt

PYTHONPATH=/Users/kimmingun/narackrock/hti-server /tmp/narackrock-qa.Kf8sSJ/hti-venv/bin/python -m unittest discover -s tests -v
# Ran 50 tests in 1.372s
# OK
```

추가된 단위 테스트 6종(기존 44개 + 신규 6개 = 50개 전부 통과):
- `tests/test_training_pipeline.py`: `test_log_mel_returns_zeros_on_pure_silence`, `test_min_rms_and_periodicity_reject_silence_and_noise_despite_bypass`, `test_refiner_clamps_digital_silence_noise_floor`
- `tests/test_transcription.py`: `test_segment_bridges_brief_mid_note_glitch_into_single_note`, `test_segment_preserves_wobbling_note_whose_sub_segments_are_short`, `test_segment_keeps_rearticulated_repeated_notes_separate`

### 6.2 벤치마크 재현 명령

```bash
cd /Users/kimmingun/narackrock/hti-server

# 1) 합성 36클립 + 무음/백색잡음 12클립 벤치마크
PYTHONPATH=/Users/kimmingun/narackrock/hti-server /tmp/narackrock-qa.Kf8sSJ/hti-venv/bin/python /tmp/narackrock-qa.Kf8sSJ/evaluate_hti_now.py

# 2) 실제 HumTrans-20 프레임 및 최종 노트 지표
PYTHONPATH=/Users/kimmingun/narackrock/hti-server /tmp/narackrock-qa.Kf8sSJ/hti-venv/bin/python /tmp/narackrock-qa.Kf8sSJ/humtrans-eval/measure.py
```

### 6.3 FastAPI `/health` 및 실제 WAV HTTP 변환 확인 결과

FastAPI `TestClient(app)`으로 `GET /`, `GET /health`, `POST /api/v1/clips/{clipId}/hti-transform` (`bpm=120, ppq=480, velocity=100, quantize=0, min_note_ms=80`), `GET /api/v1/clips/{clipId}/hti-transform`를 검증했다(검증용 임시 `data/transcriptions/clip-*.json`은 확인 후 정리하여 `.gitkeep`만 유지).

| 엔드포인트 / 입력 WAV | HTTP 상태 | 주요 응답 / 변환 결과 |
| --- | --- | --- |
| `GET /` | `200 OK` | `{"service":"hti-midi-service","status":"ok","apiVersion":"v1","engine":"hti-vocal-neural-v4","transformEndpoint":"/api/v1/clips/{clipId}/hti-transform"}` |
| `GET /health` | `200 OK` | `{"status":"ok","engine":"hti-vocal-neural-v4"}` |
| `POST/GET .../clips/99001/hti-transform` (`silence.wav`, `2040 ms`) | `200 OK` | `status="COMPLETED"`, `durationTick=1958`, **`noteCount=0`, `midiNotes=[]`** |
| `POST/GET .../clips/99002/hti-transform` (`noise.wav`, `2040 ms`) | `200 OK` | `status="COMPLETED"`, `durationTick=1958`, **`noteCount=0`, `midiNotes=[]`** |
| `POST/GET .../clips/99003/hti-transform` (`mid-register.wav`, `2040 ms`) | `200 OK` | `status="COMPLETED"`, `durationTick=1958`, **`noteCount=3`, `pitches=[72, 76, 79]`** |
| `POST/GET .../clips/99004/hti-transform` (`F01_0477_0001_2_D.wav`, `20930 ms`) | `200 OK` | `status="COMPLETED"`, `durationTick=20093`, **`noteCount=31`**, `firstNote={"pitch":60,"startTick":256,"durationTick":1003,"velocity":100}` |

---

## 7. 실음성 허밍 정확도 70~90% 목표 달성: 4단계 진단·다중 추정기 비교 및 하이브리드 개선 (2026-11-15)

아스트라 테스트 UI(`/Users/kimmingun/narackrock/outputs/hti-test/`) 및 실제 사용자 저음 허밍(`/Users/kimmingun/Downloads/녹음  215.wav`) 검증에서 **합성음은 높지만 실제 사람 보이스 허밍에서 정확도가 크게 떨어지는 문제**를 해결하기 위해 4단계 권장 절차에 따라 진단·구현·검증을 완료했다. 기존 체크포인트(`vocal-v4-final.pt`, SHA-256 `5b2c27a2...`)·엔진명(`hti-vocal-neural-v4`)·HTTP/MIDI API 계약은 모두 유지했다.

### 7.1 1단계: 신뢰할 수 있는 다층 평가 자료 구축

1. **기존 평가 파이프라인의 두 가지 오류 수정**:
   - `download_sample.py:70`이 `k not in corrected` 필터를 사용해 인간 보정(`*_onsets_offsets.txt`) 클립을 전원 제외했고, `outputs/hti-test/measure-corrected.py:35`는 `corrected-test.zip` 내부 경로의 `TEST/` 접두사를 빼고 조회해 매칭이 `0건`(`n=0`, `real-baseline.json` 빈 파일)으로 끝났다.
   - `corrected-test.zip` 및 `all_midi.zip`을 음향 기본 주파수(FFT 피크·PESTO·YIN 합의)와 대조한 결과, 여성 클립(`F01..F05`)은 실제 음향 F0와 MIDI 라벨이 일치(`diff = 0.0 ± 0.5` 반음)하지만 **남성 클립 다수(`M01, M02, M04, M05`, 일부 `_D` 포함)의 라벨이 실제 가창 F0보다 `+12`~`+24` 반음 높은 악보 옥타브**로 기록되어 있었다.
2. **3계층 검증 세트 구성**:
   - **Tier A — 인간 보정 HumTrans `TEST` 20클립** (`/tmp/narackrock-qa.Kf8sSJ/humtrans-eval/corrected-20/`, 화자 `F01..F05`, `M01..M05` 각 2곡, 총 **484노트**): `*_onsets_offsets.txt`(`sample / 44100.0`) 기반 실측 경계 + 음향 옥타브 검증 라벨.
   - **Tier B — 사용자 실음성 저음 허밍 (`/Users/kimmingun/Downloads/녹음  215.wav`)**: `7.058s`, `MIDI 38–47` (`73–123 Hz`) 대역의 저음 멜로디 재현 사례.
   - **Tier C — 8종 제어 카테고리 스위트**: 저음(`A2-C3-D3 = [45,48,50]`), 중음(`C5-E5-G5 = [72,76,79]`), 고음(`A4-C5-D5-E5 = [69,72,74,76]`), 반복음(`C4 x4, 50ms gap`), 짧은 음(`100ms`), 작은 허밍(`amp=0.003`), 완전 무음, 백색 잡음 바닥(`std=0.0005`), 그리고 QA WAV 4종(`silence.wav`, `noise.wav`, `mid-register.wav` 실제 주파수 `[60,64,67]`, `low-register.wav` `[45,48,52]`).

### 7.2 2단계: 누락·음정/옥타브 오류·노트 생성 손실 3단계 분리 측정

인간 보정 HumTrans 20클립(`484`노트) 기준, 기존 모델이 어느 단계에서 틀리는지 분리 측정했다.

1. **단계 1 — 발성 검출 누락 (`Voicing Miss`)**:
   - `v4_baseline`은 전체 `Voiced F1 = 93.0%` (`Miss = 10.1%`, 무음 오검출 `SilFP = 6.1%`)이지만, 남성 저음역(`Miss = 15.3%`)과 합성 저음(`low_register_A2_C3_D3`의 `C3 = 48`)에서 `voicing_probability`가 `0.25–0.38`로 떨어져 음 자체가 통째로 빠졌다(`v4=[57, 62]`).
2. **단계 2 — 발성은 잡았지만 음높이/옥타브가 틀리는 오류**:
   - `v4_baseline`은 크로마(음이름) 정확도는 `87.1%`로 높지만 **`+12` 반음 옥타브 오류가 `39.1%`**(남성 `OctErr = 79.3%`, 여성 `OctErr = 0.0%`)에 달해 프레임 정확도가 **`52.1%`**로 급락했다(남성 `FrameExact = 8.2%`).
   - 더 큰 원인은 `MIDI 52 (< 165 Hz)` 이하 저음역(예: `녹음  215.wav`)에서 `v4`의 선형 STFT(`n_fft=1024, sr=22050` → `21.53 Hz/bin`) 해상도가 반음 4개 간격으로 무너지며 음높이 자체를 **`55 (G3)`·`57 (A3)`** 두 음으로 뭉개버린 점이다.
3. **단계 3 — 프레임 음높이는 맞았는데 노트 세그멘테이션에서 손실/분할되는 현상**:
   - `YIN`이나 `PESTO` 원시 출력을 그대로 반올림해 `v4`를 덮어쓰면, 비브라토나 어택 스쿠프(`0.2–0.4` 반음)가 `X.5` 경계를 넘나들며 하나의 음이 여러 개로 쪼개져 노트 F1이 하락했다(`YIN pred=668/ref=484`, `PESTO pred=605/ref=484`).
   - 아스트라의 YIN 보정(`HTI_LOW_REGISTER_REFINEMENT=true`)은 `yin_confidence >= 0.95` & `delta <= 0.75`를 요구해, 실음성에서 `yin_confidence`가 잠시 `0.86–0.94`로 내려갈 때마다 `v4`의 `55/57`로 복귀하며 `녹음  215.wav`에 4개의 `+12` 반음 스파이크를 남겼다.

### 7.3 3단계: 다중 추정기 비교 (`v4` vs `YIN` vs `PESTO` vs `Hybrid P+Y`)

동일한 조건(인간 보정 HumTrans 20클립 `484`노트·음향 옥타브 기준)에서 5가지 방식을 비교했다.

| 추정 방식 | Voiced F1 (Miss / SilFP) | Frame Exact | Frame `±1st` | Frame Chroma | OctErr | SegFrame Exact | Note F1 Exact | Note F1 `±1st` | Note F1 Chroma`±1st` | pred / ref |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`v4_baseline`** (`140 ms/clip`) | `93.0%` (`10.1%` / `6.1%`) | `52.1%` | `54.4%` | `87.1%` | `39.1%` | `52.3%` | `45.8%` | `49.4%` | **`84.4%`** | `495 / 484` |
| ↳ Female (`F01..F05`) | `96.9%` (`4.3%` / `4.0%`) | `94.9%` | `97.1%` | `94.9%` | `0.0%` | `94.9%` | `88.9%` | `93.6%` | `93.6%` | `234 / 234` |
| ↳ Male (`M01..M05`) | `89.3%` (`15.3%` / `7.4%`) | `8.2%` | `10.4%` | `79.2%` | `79.3%` | `8.3%` | `6.3%` | `9.0%` | `75.9%` | `261 / 250` |
| **`v4 + Astra YIN`** (`182 ms/clip`) | `93.5%` (`6.8%` / `10.8%`) | `71.7%` | `80.5%` | `81.4%` | `11.1%` | `74.5%` | `61.5%` | `72.1%` | `79.8%` | `556 / 484` |
| **`yin_raw`** (피크 정규화) | `87.5%` (`2.6%` / `44.7%`) | `75.2%` | `89.6%` | `75.3%` | `0.2%` | `76.3%` | `57.3%` | `71.0%` | `71.0%` | `668 / 484` |
| **`pesto_raw`** (`mir-1k_g7`) | `91.2%` (`4.9%` / `23.7%`) | `75.0%` | `90.3%` | `75.2%` | `0.2%` | `78.2%` | `61.7%` | `76.4%` | `76.6%` | `605 / 484` |
| **`hybrid_pesto_yin` (기본 적용, `1231 ms/clip`)** | **`93.3%`** (`6.9%` / `11.3%`) | **`83.4%`** | **`90.7%`** | `83.6%` | **`0.3%`** | **`83.6%`** | **`73.9%`** | **`84.0%`** | **`84.2%`** | **`504 / 484`** |
| ↳ Female (`F01..F05`) | **`96.9%`** (`4.3%` / `4.0%`) | **`94.9%`** | **`97.1%`** | **`94.9%`** | **`0.0%`** | **`94.9%`** | **`88.9%`** | **`93.6%`** | `93.6%` | **`234 / 234`** |
| ↳ Male (`M01..M05`) | **`90.1%`** (`9.3%` / `15.7%`) | **`72.3%`** | **`84.5%`** | `72.8%` | **`0.6%`** | **`72.7%`** | **`60.4%`** | **`75.4%`** | `75.8%` | `270 / 250` |

### 7.4 4단계: 적용한 하이브리드 보정 및 향후 재학습 판단

**코드 개선으로 70~90% 목표 달성 (`HTI_HYBRID_REFINEMENT=true` 기본 활성화)**:
1. **경량 내장형 PESTO(`mir-1k_g7.ckpt`) 로드 지원**: [third_party/pesto/core.py](../third_party/pesto/core.py)와 [third_party/pesto/loader.py](../third_party/pesto/loader.py)에서 `torchaudio`/`tqdm`/`omegaconf`를 선택적 의존성으로 전환하여 추가 패키지 설치 없이 CPU 추론이 동작한다.
2. **피크 정규화 음향 합의 + 히스테리시스 플래토 양자화** ([app/infrastructure/acoustic_pitch_refiner.py](../app/infrastructure/acoustic_pitch_refiner.py) `extract_normalized_acoustic_tracks`, `refine_hybrid_acoustic`, `quantize_low_register_plateaus`):
   - 유성음 오디오(`peak >= 5e-4`)를 피크 정규화한 뒤 YIN + PESTO를 추출해 작은 허밍(`amp=0.003`)에서도 음향 피치를 복원한다(`rms < 0.002` 무음·잡음은 차단 유지).
   - **저음역(`< 54` MIDI) 복구 및 교체**: PESTO(`>= 0.45`)와 YIN(`>= 0.78`)이 `±1.5` 반음 이내로 합의할 때, 누락된 저음 발성(`C3` 등)을 복구하고 `v4`가 `55/57`로 뭉갠 구간을 `0.55 * PESTO + 0.45 * YIN` 보간·5프레임 중앙값 평활화·히스테리시스 플래토(`step_thresh=0.85, min_hold=4`)로 변환한다. 일시적 YIN 신뢰도 하락 시에도 `v4`의 `55/57`로 되돌아가지 않는다.
   - **중·고음역 플래토 옥타브 정렬**: 일정 피치 `v4` 플래토에서 PESTO+YIN 합의와 반음 차이가 `±12` 또는 `-24` 옥타브에 해당하면 `v4`의 안정적인 노트 경계·크로마를 유지한 채 옥타브만 이동한다.
3. **실음성/제어/테스트 검증 결과**:
   - **인간 보정 HumTrans 20클립**: 정확한 노트 F1 **`45.8% → 73.9%`**, `±1` 반음 노트 F1 **`49.4% → 84.0%`**, 정확한 프레임 정확도 **`52.1% → 83.4%`**(`±1` 반음 `90.7%`), 옥타브 오류 **`39.1% → 0.3%`**로 개선되었고 여성 곡(`88.9%` / `94.9%`)의 손실은 `0%`다.
   - **`녹음  215.wav`**: `v4_baseline` `13`노트(`55/57` 고착, `102.1 ms`) → `v4+YIN` `14`노트(`55/57` 스파이크 4회, `122.2 ms`) → **`hybrid_pesto_yin` `18`노트(`MIDI 38..47`, 스파이크 `0`회, `535.8 ms`)**로 개선됐다.
   - **8종 제어 카테고리 + QA WAV 4종**: 저음(`[45,48,50]`), 중음(`[72,76,79]`), 고음(`[69,72,74,76]`), 반복음(`[60,60,60,60]`), 짧은 100ms 음(`[60,62,64,65]`), 작은 허밍(`[60,62,64]`), 완전 무음(`[]`), 백색 잡음(`[]`), QA WAV `mid-register.wav`(`[60,64,67]`)·`low-register.wav`(`[45,48,52]`)·`silence.wav`(`[]`)·`noise.wav`(`[]`) **전 항목 100% 일치**.
   - **단위 테스트 및 체크포인트 무결성**: `tests/` 전체 **60개** (`Ran 60 tests in 1.094s - OK`, [tests/test_acoustic_pitch_refiner.py](../tests/test_acoustic_pitch_refiner.py) 신규 5종 포함), 체크포인트 SHA-256 `5b2c27a2bd93833984cdd30a81de992f194a2a1fac6a9d6e471caf17845ee888` 불변.
   - **라이브 서버 검증** (`uvicorn server:app --host 127.0.0.1 --port 8000`):
     - `GET /health` → `200 OK` (`{"status":"ok","engine":"hti-vocal-neural-v4"}`)
     - `GET /test` → `200 OK`, `/comparison/before`·`/comparison/after` → `200 OK`
     - `POST /api/v1/clips/99001..99005/hti-transform` → `silence.wav` `0`노트, `noise.wav` `0`노트, `mid-register.wav` `[60, 64, 67]`, `low-register.wav` `[45, 48, 52]`, `녹음  215.wav` `18`노트(`[43, 41, 41, 42, 43, 45, 45, 47, 44, 43, 40, 41, 43, 43, 44, 42, 41, 38]`).
4. **향후 모델 재학습(`v5`)이 필요한 영역**:
   - 현재 하이브리드 후처리만으로도 전체 정확도 `73.9%` (`±1st 84.0%`)·여성 `88.9%`에 도달했으나, 남성 저음역의 프레임 정밀도(`Male FrameExact = 72.3%`, `NoteF1 = 60.4%`)를 여성 수준(`90%+`)까지 끌어올리려면 향후 `v5` 재학습 시 (1) HumTrans 남성 악보 옥타브(`+12/+24`) 라벨을 `PESTO+YIN` 합의 음향 F0로 재정렬하고, (2) 1024-pt 선형 STFT 프론트엔드를 저주파 로그 해상도를 갖는 CQT/HCQT 프론트엔드로 교체하는 작업이 필요하다.

