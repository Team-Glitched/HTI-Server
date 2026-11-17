# 나락락 HTI 자연 허밍 앱 적용형 품질 개선 보고서 (2026-11-17 · PR #1 리뷰 반영 포함)

기존 작업(`HTI_HUMMING_FIX_2026_11_16.md`)이 정체됐던 근본 원인과, 잔여 반음 오차·스쿱 분할·연결음 구간 왜곡·저음/반복음 누락 원인을 **1~3차에 걸쳐** 프레임·세그먼트 단위로 추적·수정했고, **4~6차**에서는 **양방향 음길이·연음 보정**, **음 수준 다중 트래커 합의**, **`note_rearticulation_calibration`** 을 설계·검증했다.

저장소·Docker 이미지에 기본 포함된 **운영 기본 구성(`v4 + YIN + PESTO`, `rmvpe.pt`·`some/model.ckpt` 불포함)** 과 선택 가중치를 별도 마운트했을 때 자동 활성되는 **선택 확장 구성(`+ RMVPE + SOME`)** 의 역할과 실측 성능을 명확히 구분한다.

- **운영 기본 구성 (`v4 + YIN + PESTO`, 저장소·Docker 기본 포함)**: 4개 핵심 보정(`suppress_unvoiced_hallucinations`, `melodic_scale_calibration`, `melodic_interval_refinement`, `cue_agreement_rearticulation`)이 기본 활성화되며, `origin/main` (`v4` 단독 `User truth 21.33%`) 대비 비캐시 라이브 실행 기준 **사용자 직접 검수 정답 Note F1 `21.33% → 88.10%` (`37/45`, 정밀도 `94.87%` / 재현율 `82.22%`, `Note+Offset F1 50.00%`)**, **`User tune` `32.39% → 74.65%`**, **`User check` `51.46% → 68.93%`**, **`Dev-Speakers Blind` `81.68% → 82.11%`**, **`Vocadito tune/check` Chroma F1 `47.81%/47.24% → 57.91%/55.96%`** 를 기록한다.
- **선택 확장 구성 (`+ RMVPE + SOME`, 외부 가중치 마운트 시 자동 활성)**: `artifacts/checkpoints/rmvpe/rmvpe.pt` 및 `artifacts/checkpoints/some/model.ckpt` 가 존재할 때 9개 전체 보정이 활성화되며, 하이브리드 `RMVPE+SOME` 기준선(`79.52%`) 대비 **사용자 직접 검수 정답 Note F1 `79.52% → 98.88%` (`44/45`, 정밀도 `100.00%` / 재현율 `97.78%`, `4f993c1f` `13/13`, `1a6396c9` `31/32 = 98.41%`)**, **`Note+Offset F1` `43.37% → 60.67%`**, **종료점 평균 오차 `100.9ms → 61.3ms`**, 실사용 4클립 끊긴 연음 갭 **`17 → 8`개** 를 달성한다.
- **블라인드 4개 평가군 (총 118클립: `HumTrans test` 50 + `Dev-Speakers blind` 45 + `User check` 5 + `Vocadito check` 18)** 에서도 선택 확장 구성(`HumTrans test 60.26%`, `Dev-Speakers 82.22%`, `User check 69.90%`, `Vocadito check 57.01%`) 및 운영 기본 구성(`HumTrans test 59.89%`, `Dev-Speakers 82.11%`, `User check 68.93%`, `Vocadito check 55.96%`) 모두 안정적으로 동작함을 확인했다.
- **PR #1 리뷰 후속 보완**: `<=93ms` 초단음 입력 HTTP 500 방어 및 하이브리드 `try/except` 폴백, `_calibrate_melodic_plateaus` Pass 2 반음 왕복 병합 방지(`56`케이스 붕괴 `0`건), 임의 `min_note_ms` 정합화, `PESTO` 기동 시 선로드 + Toeplitz GEMM/ResNet 청크화/`humming_input` `O(N)` 누적합/YIN 벡터화를 통한 CPU 추론 가속(`arm64` 2-thread `10s 0.784s / 30s 2.260s / 58s 4.769s`), `third_party/some/LICENSE` MIT 라이선스 명시, 단위 테스트 **`133`개** 확충을 완료했다. 체크포인트 `vocal-v4-final.pt` 가중치는 수정하지 않았다.

---

## 0. 비파괴 백업 및 체크포인트 무결성

- 백업 폴더 (로컬 테스트 작업공간):
  - 1~2차 백업: `../outputs/hti-test/backup-2026-11-17-app-ready/`
  - 3차 백업: `../outputs/hti-test/backup-2026-11-17-round3/hashes.json` (`app/`, `tests/`, `working-tree-before-round3.diff`, `hashes.json`)
  - 4차 백업: `../outputs/hti-test/backup-2026-11-17-round4/hashes.json` (`75`개 파일, `app/`, `tests/`, `fable/`, `working-tree-before-round4.diff`, `hashes.json`)
  - 5차 백업: `../outputs/hti-test/backup-2026-11-17-round5/hashes.json` (`app/`, `tests/`, `fable/{eval_app_ready.py, app-ready-eval.json, server.py}`, `working-tree-before-round5.diff`, `hashes.json`)
  - 6차 백업: `../outputs/hti-test/backup-2026-11-17-round6/hashes.json` (`29`개 해시 항목, `app/`, `tests/`, `fable/`, `working-tree-before-round6.diff`, `hashes.json`)
  - 기존 `backup-before-humming-fix/`, `boundary-consistency/`, `fable/backup/` 등은 건드리지 않았다.
- 적용 체크포인트 SHA-256 (변경 없음):
  - `vocal-v4-final.pt`: `5b2c27a2bd93833984cdd30a81de992f194a2a1fac6a9d6e471caf17845ee888`
  - `rmvpe.pt`: `6d62215f4306e3ca278246188607209f09af3dc77ed4232efdd069798c4ec193`
  - `some/model.ckpt`: `aa710fce920b4dae281b0e6cc2acba83345d82ee62d51f7bafeb29636f28f97c`
  - `third_party/pesto/weights/mir-1k_g7.ckpt`: `16c32e06ddd950e3e4866dfa3c7f8a87c4988f8adf43e57977b189f031f26f3e`

---

## 1. 단계별 실패 원인 진단 (1차 → 2차 → 3차)

### 1차 진단 (기본 활성화 · 반복음 보존 · 무성/서브하모닉 제거)
1. **유효 옵션 기본 꺼짐(`False`)**: `consensus_voicing_rescue`, `cue_agreement_rearticulation`이 모두 기본 `False`라 기본 서버(`8000`)에서 미적용.
2. **명시적 동음 반복(`seg.onset == True`) 사후 병합**: `transcribe.py`의 `_merge_unarticulated_segments`가 `seg.onset`과 전이 직후 `<=45ms` 지연 시작점을 구분하지 못함.
3. **무성 환각 & 주기-3 서브하모닉(`-19`반음)**: 숨소리 고음(`1b4259c9`), 휘파람(`e451bf38`), 보컬 프라이 `36`(`ede3eb25`) 오검출.

### 2차 진단 (`melodic_scale_calibration` + `"vdip"` 단서)
1. **튜닝 오프셋 `±0.35` 클램프 & `mod 1.0` 부호 반전**: `-0.45 ~ -0.70` 반음 플랫 허밍에서 오프셋 추정이 탈락·부호 반전되어 곡 전체 반음 이탈 발생(`HumTrans M04_0323` `+52.09%p` 개선).
2. **종지음 기반 온음계 판별 & 스쿱 병합**: `1a6396c9`(`G` 종지)에서 `61, 61 → 62, 62` 복원, 구절 첫머리 상향 스쿱(`62→64`, `52→54`) 병합, `"vdip"` 5번째 단서로 `1.53s`/`7.48s` 반복음 분리.

### 3차 진단 (`melodic_interval_refinement`: 물리음향·상대음정 기반 일반화)
1. **비터비 디코더에서 `v4` 옥타브 이탈 무효화 (`viterbi_decode_pitch_contour`)**: 바리톤/남성 허밍을 `v4`가 chroma는 맞추고 옥타브만 `+12` 위에 예측할 때(`|v4 - ac| > 1.5`), 기존 `w_v4` 가중치가 `0.03`으로 죽어버려 `v4`의 학습된 멜로디 문맥을 못 썼다. 제2배음 FFT 분해능 한계(`MIDI 52.5`, ~330 Hz) 위에서만 `v4`를 가장 가까운 옥타브로 정렬(`align_v4_octaves=True`)해 `HumTrans val/test`, `dev-speakers`, `823a5344`의 음정 오류를 줄였다.
2. **구절 정점 아치형 음표의 중앙값 왜곡 & 상대 음정 불일치 (`_calibrate_melodic_plateaus` Pass 5)**: `4f993c1f`의 5번째 음(`48`, `2.65s`)처럼 짧은 상향-하향 아치 정점 음표는 양끝 포르타멘토 진입/이탈 프레임이 내부 중앙값을 끌어내려 `47`로 오판되었다. 정점 안정 상위 분위수(Q75)와 앞·뒤 노트 간 실제 물리 Hz 상대 음정(`df_in`, `df_out`)을 함께 비교해 `47 → 48`을 복원했다(`4f993c1f` `13/13` 100%).
3. **접힌 첫머리 스쿱 내부 가짜 재발음 & 평탄 첫 음표 보호**: `1a6396c9` `6.57s`처럼 `1.1`반음 이상 연속 상승한 스쿱을 하나로 합친 뒤에도 `cue_agreement`가 도달 프레임에 뒤늦게 가짜 반복음을 자르던 현상을 억제(`causal_rearticulation=True`)하고, 반대로 안정된 첫 8분음표(`IQR <= 0.20`, `SOME 경계 >= 0.30`)는 스쿱으로 잘못 삼켜지지 않게 보호했다. 또한 물리 음정이 흔들림 없이 평탄(`<= 0.55st`)하면서 `SOME 경계` + `flux`/`vdip` + 시작점 피크가 겹치는 짧은 반복음(`1a6396c9` `1.20s`·`8.11s`)을 추가로 분리했다.

### 4차 진단 (`note_boundary_calibration`: 양방향 음 길이·연음·과연장 정밀 보정)
3차 기준으로 Note F1은 `96.55%`였으나 종료점 정합(`Note+Offset F1`)은 `50.57%`(`Offset MAE 80.4ms`)에 머물렀으며, 사용자 검수 45음 중 **조기 단절(`<-50ms`) 31.0%**, **과연장(`>+50ms`) 26.1%** 가 동시에 혼재해 있었다.
1. **노트가 반대로 더 길게 이어지는 원인 (Pass A에서 컷)**:
   - `transcribe.py`의 `is_pre_transition` 역병합이 무성/폐쇄 틈(`20~65ms`) 앞 스쿱을 이전 노트로 역흡수해 `4f993c1f` `seg[3]`(`2.54→2.72s`, `+173ms`)처럼 다음 음 직전까지 길게 늘어나게 만들었다.
   - 긴 음(`>=26`프레임) 끝자락 내부의 재발음 스쿱(`onset_p>=0.65`, `SOME 경계>=0.30`)이 이전 음에 흡수(`1a6396c9` `4.32→4.87s`, `+320ms`)되었다.
   - 구절 끝/쉼표 앞에서 저신뢰 잔향·호흡꼬리(`vprob < 0.35`, `rms < 0.28 * peak_rms`, `pesto_c < 0.50`)가 과구제(`_rescue_consensus_voicing`)로 `50~180ms` 덧붙었다(`HumTrans val` 25.8% 과연장 원인).
2. **노트가 일찍 끊기고 연음이 뚝뚝 끊기는 원인 (Pass B에서 연장·연결)**:
   - `transcribe.py`의 `finish(gap_started)`가 성대가 계속 울리는 `<=58ms` 짧은 음정이행 틈에서도 `gap_started`로 앞 음을 잘라 `23~58ms` 빈 구멍을 만들었다.
   - 비음 허밍(`"음~"`)·포르타멘토 연음(`<=185ms`) 구간에서 에너지가 평탄하게 유지(`min_g >= 0.50 * med_g`)되고 `SOME`(`>=0.80/0.88`)이 음정을 추적함에도 `v4`가 무성 처리해 연음이 끊겼다. 반면 가사 발음(`"ta/da/sa"`)의 V자 파열음·마찰음 틈(`min_g < 0.50 * med_g` 또는 `onset_p >= 0.70 & flux > 1.35`)은 연음과 구분해 분리 유지했다.
   - 성대 진동이 살아 있는 꼬리(`rms >= 0.28 * peak_rms`)에서 `v4`가 조기 컷할 때 **물리 F0 트래커(`YIN >= 0.86`, `PESTO >= 0.52`, `RMVPE >= 0.45`) 2개 이상이 일치**하는 프레임까지만 연장하고, 무음 구간으로 관성 연장(`coasting`)하는 `SOME` 단독 연장·동음 반복음(`>=25ms` 재어택 간격 유지)은 차단했다.

### 5차 진단 (`note_level_calibration`: 음 수준 다중 트래커 합의 · 도약 후 스쿱 통합 · 정합 수정)
4차 이후 잔여 **음 수준(`note-level`)** 오류를 분석한 결과, 프레임 리파이너를 건드리지 않고 양자화된 노트 시퀀스 단계에서 안전하게 해결 가능한 4가지 구조적 패턴과 1건의 라이브 정합 누락을 확인했다.
1. **분할 전 인접 음 병합 잔재 (`P1`)**: `refine_hybrid_acoustic` 내부에서 인접 고원이 병합된 뒤 후속 온셋/재발음 검출로 다시 분할되면, 앞쪽 음표(`8b40a495` `49→50`)가 옛 병합 음높이를 상속했다. 3개 이상 독립 트래커(`spread <= 0.45`, raw·보정 중앙값이 동일 정수 `cand` 일치, `0.85 <= |med_c - p| <= 2.20`)가 만장일치할 때 교정했다.
2. **A440 근방 `v4 + SOME` 합의 반음 복원 (`P2`) & 라이브 `raw_v4_midi` 버그 수정**: 비브라토/엣지 흔들림으로 `PESTO+YIN`이 `v4`(동일 옥타브)와 `SOME` 양쪽 합의와 `±1` 반음 어긋날 때(`|tc_med| <= 0.20`, `|sm_raw - v4_int| <= 0.42`, `|med_c - v4_int| <= 0.62`), 원래 음높이로 복원했다(`HumTrans val`, `Vocadito`, `8b40a495` `44→43`). 특히 라이브 `NeuralPitchExtractor.extract`에서 `refine_hybrid_acoustic` 호출로 `pitch`가 덮어씌워지기 전의 **`raw_v4_midi`** 를 보존하도록 수정해 오프라인 리플레이와 live HTTP 결과를 100% 일치시켰다.
3. **옥타브 이탈 구간의 `v4` 잔여 `±1` 반음 정리 (`P3`)**: `v4`가 옥타브 이상 튄 구간(`|v4 - med_raw| >= 6.0`, 예: `Vocadito` 저음/알토)에서 A440 근방(`|tc_med| <= 0.18`) 4개 트래커 전원이 `<= 0.38` 반음 폭으로 `cand_r`에 밀집할 때 잔여 `±1` 반음 오차를 정리했다.
4. **도약 후 미분절 스쿱 접기 (`S1`) · 가짜 계단음 병합 (`S2`) · 고신뢰 온음계 보호**: 직전 음에서 `>= 5` 반음 도약 직후 `<= 175ms` 짧은 `1~3` 반음 상향 스쿱이 `SOME bound < 0.18`·`onset < 0.30`이고 `SOME`이 이미 목표음을 안정적으로 유지(`<= 0.42` 반음)하면 목표음에 합쳤다(`8b40a495` `52+54→54`). 또한 `P1~P3` 복원으로 인접 두 음이 같은 음높이(`43+44→43`)가 되고 경계에 재발음 단서(`onset < 0.25`, `SOME bound < 0.18`)가 없으면 하나로 묶었다. 고신뢰 온음계(`sc_conf >= 0.93`) 내부 음을 음계 밖으로 되돌리는 역수정(`1a6396c9` `62→61`)은 `breaks_scale` 가드로 차단하고, 반음계 이끈음(`vocadito01` `B2`, `vocadito29` `F#3`)을 지우던 과도한 강제 온음계 치환은 제거했다.

### 6차 진단 (`note_rearticulation_calibration`: `SOME` 동음 재발음 · 3계통 멜리스마 · 교차 연음)
1. **미분리 동음 재발음 복원 (`M1-Same`)**: `1a6396c9`의 마지막 누락 음이던 `5.81s`(`ref[20]`)·`8.11s`(`ref[27]`)처럼 앞선 음의 종료점 오차(`+166.5ms`, `+446.5ms`)까지 유발하던 긴 동음 지속 구간(`>= 470ms`)에서, **`SOME` 디코더 자체가 이미 2개의 상수 음표로 분리(`some_bounds >= 0.34`, pitch jump)** 했고 `(onset >= 0.35 + flux >= 1.15 + RMS valley)` 또는 `(vprob 골짜기 <= 0.72 * pre_vp + RMS 하락 후 재상승)`이 동반된 재발음을 복원했다(`1a6396c9` `29→31/32`, 합산 Note F1 `96.55% → 98.88%`).
2. **3계통(v4 + SOME + 물리 트래커) 간격 합의 멜리스마 분리 (`M1-Diff`) & 휴지 후 `1~2`반음 스쿱 접기**: `Vocadito tune`의 부드러운 연음 멜리스마 중 `v4`, `SOME`, 물리 트래커 중앙값이 **모두 같은 방향·`<= 0.75`반음 이내 동일 보폭**으로 전이할 때만 분리(`|ac_step - v4_step| <= 0.75`, `|ac_step - sm_step| <= 0.75`)해 스쿱(`v4` 평탄 유지)을 100% 차단했다. 휴지 직후 짧은(`<= 135ms`) `1~2`반음 미분절 상향 스쿱은 `SOME` 목표음으로 접었다.
3. **`SOME` 음정 교차점 신뢰도 하락 구간 연음 가교 (`M2-Legato`)**: `4f993c1f` `note[8]`(`43→45`)·`note[11]`(`41→38`)처럼 성대 에너지가 평탄하게 유지되는 음정 교차점에서 `SOME` softmax 신뢰도가 `1~2`프레임 `0.60~0.78`로 일시 하락해 끊기던 연음을 교차 허용 가교(`min(some_c) >= 0.60, p25 >= 0.80, med >= 0.88` 또는 물리 트래커 2+개 연속)로 이어 `4f993c1f` `OffMAE`를 **`56.1ms → 48.0ms`** (`Note+Offset F1` `61.54% → 69.23%`)로 낮췄다.

---

## 2. 수정 요약 (운영 기본 `v4 + YIN + PESTO` 4종 활성 / `RMVPE + SOME` 마운트 시 9종 전체 활성)

| 모듈 | 주요 변경 | 효과 |
|---|---|---|
| [`models.py`](../app/domain/models.py), [`ports.py`](../app/application/ports.py), [`yin_pitch_extractor.py`](../app/infrastructure/yin_pitch_extractor.py), [`transcribe.py`](../app/application/transcribe.py) | `PitchTrack.calibrated_note_ends` · `calibrated_notes` · `calibrated_min_note_seconds` 추가 및 `min_note_seconds` 동적 전달(`options.min_note_ms != 80` 포함 모든 임의 설정 지원) | 기존 API·신뢰성 100% 하위 호환 + 노트 분리/병합 및 임의 최소 음길이 정확 반영 |
| [`acoustic_pitch_refiner.py`](../app/infrastructure/acoustic_pitch_refiner.py) | `extract_pesto_track`/`rmvpe`/`some` `<=2048`/`1024` 샘플 짧은 입력 가드, `_calibrate_melodic_plateaus` Pass 2 내부 마진·폭 제한 강화(반음 왕복 보존), 4~6차 음표 보정(`calibrate_note_boundaries`, `calibrate_note_pitches_and_scoops`, `calibrate_note_rearticulations_and_legato`) | 초단음 HTTP 500 제거, `[64,65]*3`·엘리제를 위하여·`56`케이스 반음 왕복 붕괴 `0`건, 확장 구성 `User truth` **`98.88%`** (`P=100%`) |
| [`neural_pitch_extractor.py`](../app/infrastructure/neural_pitch_extractor.py) | `_resolve_flag` 기반 핵심 4종 기본 `True` + `RMVPE/SOME` 5종 `has_multi` 연동, `__init__` 시 `_warmup_hybrid_models()` PESTO 선로드, `_MIN_HYBRID_SAMPLES = 2_049` 가드 및 하이브리드 `try/except` v4 폴백, 불필요한 `inspect.signature`/`getattr` 정리 | 첫 요청 모델 로드 지연 제거, 운영 기본(`v4+YIN+PESTO`) `88.10%`, 짧은 오디오·예외 안전 폴백 |
| [`third_party/pesto/model.py`](../third_party/pesto/model.py), [`humming_input.py`](../app/infrastructure/humming_input.py), [`periodicity.py`](../training/periodicity.py), [`hybrid.py`](../training/hybrid.py) | `ToeplitzLinear` 캐시 행렬곱, `Resnet1d` 64프레임 청크화, 평가 모드 무음 프레임 인코더 스킵, `_moving_mean_same` `O(N)` 누적합, `centered_rms`/256청크 FFT YIN 벡터화 | 수치 오차 `0.00e+00`/`<1e-12` 유지하면서 `10s/30s/58s` CPU 추론 **`0.78s / 2.26s / 4.77s`** (`arm64` 2-thread) 가속 |
| [`third_party/some/LICENSE`](../third_party/some/LICENSE), [`pyproject.toml`](../pyproject.toml), [`docs/HTI_QUIET_HUMMING.md`](HTI_QUIET_HUMMING.md) | SOME MIT 라이선스·출처 명시 및 패키지 데이터 등록, 조용한 입력 정규화 기본값(`true`) 문서 정합화 | 라이선스 투명성 확보 및 환경변수 기본값 문서 일치 |

---

## 3. 동일 조건 정량 비교 결과 (Baseline → 1차 → 2차 → 3차 → 4차 → 5차 → 6차 현재 기본값)

전체 원본 수치: 로컬 평가 산출물 `../outputs/hti-test/fable/app-ready-eval.json`

### 3-1. 사용자 직접 검수 정답 (`4f993c1f` 13음 + `1a6396c9` 32음 = 총 45음, 모호 구간 제외)

| 지표 (`0.20s` 허용, 괄호 `0.12s`) | Baseline | 3차 | 4차 | 5차 | **6차 (현재 기본값)** | 총 변화 (전 → 6차) |
|---|---:|---:|---:|---:|---:|---:|
| **합산 Note F1 (`45`음)** | 79.52% (`33/45`) | 96.55% (`42/45`) | 96.55% (`42/45`) | 96.55% (`42/45`) | **98.88% (`44/45`, 출력 `44`)** | **+19.36%p** (누락 `12→1`, 여분 `5→0`) |
| **합산 `0.12s` Note F1** | 69.88% | 89.66% | 89.66% | 89.66% | **92.13%** | **+22.25%p** |
| **합산 Precision / Recall** | 86.84% / 73.33% | 100.00% / 93.33% | 100.00% / 93.33% | 100.00% / 93.33% | **100.00% / 97.78%** | **+13.16%p / +24.45%p** |
| **Note+Offset F1 (음정+시작+길이)** | 43.37% | 50.57% | 55.17% | 55.17% | **60.67%** | **+17.30%p** (`+5.50%p` vs 5차) |
| **시작점 / 종료점 평균 오차 (MAE)** | 40.4 / 100.9 ms | 40.8 / 80.4 ms | 40.8 / 67.0 ms | 40.8 / 67.0 ms | **41.6 / 61.3 ms** | 종료 **`-39.6ms`** |
| 실사용 4클립 끊긴 연음 갭 수 | 17 | 17 | 9 | 9 | **8** | **`-9`개 (`-53%`)** |
| `4f993c1f` (`13`음) F1 / `OffMAE` | 92.31% / 85.7ms | 100.00% / 74.2ms | 100.00% / 56.1ms | 100.00% / 56.1ms | **100.00% / 48.0ms** | F1 **`+7.69%p`** · 길이 **`-37.7ms`** |
| `1a6396c9` (`32`음) F1 / `OffMAE` | 73.68% / 109.6ms | 95.08% / 83.1ms | 95.08% / 71.8ms | 95.08% / 71.8ms | **98.41% / 66.9ms** | F1 **`+24.73%p`** · 길이 **`-42.7ms`** |

#### 단계별 누적 기여도 (`4f993c1f + 1a6396c9` 45음)
| 단계 | `4f993c1f` (OffMAE) | `1a6396c9` (OffMAE) | 합산 Note F1 | Note+Offset F1 |
|---|---:|---:|---:|---:|
| 0. Baseline (모두 끔) | 92.31% (85.7ms) | 73.68% (109.6ms) | 79.52% (`33/45`) | 43.37% |
| 1. + `preserve_short_repeats` | 92.31% (85.7ms) | 75.86% (102.4ms) | 80.95% (`34/45`) | 45.24% |
| 2. + `cue_agreement_rearticulation` | 92.31% (85.7ms) | 81.97% (81.8ms) | 85.06% (`37/45`) | 48.28% |
| 3. + `consensus_rescue + suppress` (1차) | 92.31% (72.1ms) | 81.97% (86.9ms) | 85.06% (`37/45`) | 48.28% |
| 4. + 2차 (`melodic_scale_calibration + vdip`) | 92.31% (72.1ms) | 91.80% (92.0ms) | 91.95% (`40/45`) | 50.57% |
| 5. + 3차 (`melodic_interval_refinement`) | 100.00% (74.2ms) | 95.08% (83.1ms) | 96.55% (`42/45`) | 50.57% |
| 6. + 4차 (`note_boundary_calibration`) | 100.00% (56.1ms) | 95.08% (71.8ms) | 96.55% (`42/45`) | 55.17% |
| 7. + 5차 (`note_level_calibration`) | 100.00% (56.1ms) | 95.08% (71.8ms) | 96.55% (`42/45`) | 55.17% |
| 8. + **6차 (`note_rearticulation_calibration`)** | **100.00% (48.0ms)** | **98.41% (66.9ms)** | **98.88% (`44/45`)** | **60.67%** |

---

### 3-2. 개발 분할 vs 4개 완전 블라인드 테스트 분할 (과적합 검증 · 총 118개 블라인드 클립)

| 구분 | 평가군 (역할) | 지표 | Baseline | 4차 | 5차 | **6차 (현재 기본값)** |
|---|---|---|---:|---:|---:|---:|
| 개발 | 사용자 다른 녹음 **`tune`** (`4`개, `71`음) | 멜로디 LCS | 71.83% (`51/71`) | 74.65% (`53/71`) | 74.65% (`53/71`) | **74.65% (`53/71`, `dc0b` 13/13)** |
| **블라인드** | 사용자 다른 녹음 **`check`** (`5`개, `103`음) | 멜로디 LCS | 67.96% (`70/103`) | 71.84% (`74/103`) | 69.90% (`72/103`) | **69.90% (`72/103`, `823a` 13/13)** |
| 개발 | **`HumTrans val`** (`50`클립, `1,292`음) | `chroma` / `exact` / `NoteOff` | 70.35 / 37.92 / 60.21 | 72.09 / 38.13 / 57.65 | 72.77 / 38.66 / 58.18 | **72.87 / 38.68 / 58.13** |
| **블라인드** | **`HumTrans test`** (`50`클립, `1,282`음) | `chroma` / `exact` / `NoteOff` | 59.70 / 39.34 / 51.21 | 60.10 / 39.64 / 47.43 | 60.55 / 39.72 / 47.96 | **60.60 / 39.78 / 47.87** |
| **블라인드** | **`HumTrans dev-speakers`** (`45`클립, `1,331`음) | `chroma` / `exact` / `NoteOff` | 81.33 / 74.30 / 75.65 | 81.56 / 74.37 / 73.93 | 81.93 / 74.74 / 74.30 | **81.93 / 74.74 / 74.22** |
| 개발 | **`Vocadito tune`** (`22`클립, `1,160`음) | `exact` / `NoteOff` / `OffMAE` | 57.69 / 35.70 / 97.2ms | 57.80 / 41.64 / 79.6ms | 60.51 / 43.45 / 78.8ms | **60.73 / 43.41 / 78.8ms** |
| **블라인드** | **`Vocadito check`** (`18`클립, `1,077`음) | `exact` / `NoteOff` / `OffMAE` | 54.57 / 35.11 / 93.4ms | 53.73 / 36.67 / 85.7ms | 56.40 / 39.02 / 85.5ms | **56.21 / 38.49 / 85.5ms** |

- 문제 클립 (`user_45clips` 718 → 784 → **787**음): `8b40a495` **`20`음 유지** (`[58, 53, 50, 49, 49, 51, 50, 50, 53, 45, 48, 47, 46, 47, 45, 45, 43, 45, 54, 53]`), `1a6396c9` `29→31`음, `ce5a6a85` `19`음, `1b4259c9` `6`음(`max 57`), `e451bf38` `13`음(`max 53`), `ede3eb25` `32`음(`min 44`), `3d24ad84` `30`음, `dc0b6578` `13`음(`13/13` 0 extra).
- **클립별 승률 (5차 → 6차)**: `HumTrans val` **1개 개선 / 0개 회귀** (`+4.96%p`), `HumTrans test`(블라인드) **1개 개선 / 0개 회귀** (`+4.50%p`), `HumTrans dev-speakers`(블라인드) **45/45 불변 (`0.00%p`)**, `Vocadito tune` **3개 개선 / 1개 회귀** (`min -0.63%p`, `max +2.67%p`), `Vocadito check`(블라인드) **2개 개선 / 2개 회귀** (`min -3.49%p`, `max +0.80%p`).

### 3-3. 운영 기본 (`v4 + YIN + PESTO`) vs 선택 확장 (`+ RMVPE + SOME`) 비교

| 지표 / 분할 | `origin/main` (`v4` 단독) | **운영 기본 (`v4+YIN+PESTO`, Docker 기본)** | **선택 확장 (`+RMVPE+SOME`, 외부 가중치 마운트)** |
|---|---|---|---|
| `User truth` Note F1@0.20s (`4f+1a`, `45`음) | 21.33% (`8/45`) | **88.10%** (`37/45`, P `94.87%` / R `82.22%`) | **98.88%** (`44/45`, P `100.00%` / R `97.78%`) |
| `User truth` F1@0.12s / Note+Offset F1 | 18.67% / 8.00% | **80.95% / 50.00%** | **92.13% / 60.67%** |
| `User truth` Onset / Offset MAE | 53.3ms / 111.1ms | **37.1ms / 85.2ms** | **41.6ms / 61.3ms** |
| `User tune` (`71`음) / `User check` (`103`음) | 32.39% / 51.46% | **74.65% / 68.93%** | **74.65% / 69.90%** |
| `HumTrans val` (50클립) / `test` Blind (50클립) Chroma F1 | 72.52% / 60.12% | **72.05% / 59.89%** | **72.95% / 60.26%** |
| `HumTrans dev-speakers` Blind (45클립) Chroma F1 | 81.68% | **82.11%** | **82.22%** |
| `Vocadito tune` (22) / `check` Blind (18) Chroma F1 | 47.81% / 47.24% | **57.91% / 55.96%** | **60.89% / 57.01%** |

---

### 3-4. 합성 회귀 방어 및 CPU 추론 속도 (`arm64` Mac 비캐시 3회 평균 · `PESTO` 기동 시 선로드)

| 항목 | `origin/main` (`v4` 단독) | **운영 기본 (`v4+YIN+PESTO`)** | **선택 확장 (`+RMVPE+SOME`)** |
|---|---|---|---|
| 초단음 `60ms` WAV (`<= 2,048` 샘플) | `200 OK` (`0`음) | **`200 OK` (`0`음, 500 미발생)** | **`200 OK` (`0`음)** |
| `[64,65]*3` / 엘리제를 위하여(9음) / `[60,61,60,61,60]` | 옥타브 튐·반음 붕괴 | **전음 정확 일치 (`6/6`, `9/9`, `5/5`)** | **전음 정확 일치** |
| 반음 왕복 56케이스 (`MIDI 43..70` ±1) | — | **단일음 붕괴 `0/56` (`53/56` 정확, 평균 `5.02`음)** | — |
| 도레미 `10 / 30 / 60`음 | 전음 +12 옥타브 튐 | **`10/10` · `30/30` · `60/60` 정확 일치** | — |
| 무음 (`2.0s`) / 백색 잡음 (`2.0s`, σ=`1e-3`) | `0음 / 0음` | **`0음 / 0음`** | **`0음 / 0음`** |
| CPU (`10s / 30s / 58s`, `1`스레드 평균) | 0.109s / 0.284s / 0.501s | **1.047s / 3.166s / 5.506s (RTF 0.095)** | — |
| CPU (`10s / 30s / 58s`, `2`스레드 평균) | 0.127s / 0.236s / 0.469s | **0.784s / 2.260s / 4.769s (RTF 0.082)** | — |
| CPU (`10s / 30s / 58s`, 기본 4스레드 평균) | 0.125s / 0.486s / 0.462s | **0.942s / 2.056s / 4.737s (RTF 0.082)** | — |
| 확장 실음원 `4f(7.06s)` / `1a(9.78s)` / `8b(5.46s)` (`2`스레드) | — | — | **1.486s / 2.125s / 1.345s** |
| 단위 테스트 (`unittest discover -s tests`) | — | **133개 (RMVPE/SOME 부재 시 131 통과 · 2 skipped)** | **133개 전체 통과 (0 failures)** |

> 참고: 위 지연 시간은 로컬 `arm64` Mac 기준 실측이므로, 실제 배포 대상인 `linux/amd64` 컨테이너에서도 스테이징 파드 배포 후 동일 길이 스모크 측정을 권장한다.

---

## 4. 실행 중인 로컬 비교 · 앱 테스트 서버 및 재현

1. **원본 · 개선 버전 비교 UI + 직접 녹음/정답 편집**: `http://127.0.0.1:8018/test` (`../outputs/hti-test/fable/server.py`)
2. **앱 API 계약 동일 로컬 테스트 서버**: `http://127.0.0.1:8000/test` (`../outputs/hti-test/server.py`, `diagnostics.engine == "hti-vocal-neural-v4"`)
- **환경변수 토글**:
  - **핵심 4종 (기본 `true`)**: `HTI_SUPPRESS_UNVOICED_HALLUCINATIONS`, `HTI_MELODIC_SCALE_CALIBRATION`, `HTI_MELODIC_INTERVAL_REFINEMENT`, `HTI_CUE_AGREEMENT_REARTICULATION`
  - **확장 5종 (`RMVPE + SOME` 모두 가용 시 기본 `true`, 그 외 `false`)**: `HTI_CONSENSUS_VOICING_RESCUE`, `HTI_PRESERVE_SHORT_REPEATS`, `HTI_NOTE_BOUNDARY_CALIBRATION`, `HTI_NOTE_LEVEL_CALIBRATION`, `HTI_NOTE_REARTICULATION_CALIBRATION`
- **롤백**: `HTI_HYBRID_REFINEMENT=false` 또는 개별 `HTI_*` 비활성화, 또는 `../outputs/hti-test/backup-2026-11-17-pr1-review/` 복원
- **재현**:
  ```bash
  python -m unittest discover -s tests -v
  python ../outputs/hti-test/fable/eval_app_ready.py
  ```
