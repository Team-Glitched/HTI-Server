# Low-register & Hybrid Acoustic Refinement Trial

> **Status update (2026-11-15)**: The YIN-only trial (`HTI_LOW_REGISTER_REFINEMENT=true`) has been **superseded** by the default hybrid acoustic consensus refiner (`HTI_HYBRID_REFINEMENT=true`, `v4 + PESTO mir-1k_g7 + YIN` with hysteresis plateau quantization) in [app/infrastructure/acoustic_pitch_refiner.py](../app/infrastructure/acoustic_pitch_refiner.py) and [app/infrastructure/neural_pitch_extractor.py](../app/infrastructure/neural_pitch_extractor.py). Set `HTI_HYBRID_REFINEMENT=false` to revert to raw neural `v4` output.

## Why the YIN-only trial (`HTI_LOW_REGISTER_REFINEMENT`) was rejected as default

1. **Unstable YIN gating caused mid-phrase `+12` octave spikes on real humming**:
   - `refine_low_register` required `yin_confidence >= 0.95` and `abs(yin[i] - yin[i - 1]) <= 0.75` for `>= 7` contiguous frames. On user recording `/Users/kimmingun/Downloads/녹음  215.wav`, whenever YIN confidence dipped briefly to `0.86–0.94`, frames reverted to neural `v4`'s collapsed predictions (`55`/`57`), leaving 4 octave spikes (`[43, 41, 43, 45, 57, 45, 42, 43, 41, 55, 44, 43, 55, 55]`).
2. **Misdiagnosis on `mid-register.wav`**:
   - FFT inspection showed `/tmp/narackrock-qa.Kf8sSJ/mid-register.wav` was synthesized at **C4–E4–G4 (`[60, 64, 67]`, `261.6/329.6/392.0 Hz`)**, whereas neural `v4` predicted it one octave too high (`[72, 76, 79]`). Because `refine_low_register` cut off at `< 60`, it shifted only the first note (`[60, 76, 79]`), making the phrase inconsistent.
3. **Evaluation script bug hid human-corrected HumTrans labels (`n=0`)**:
   - `outputs/hti-test/measure-corrected.py` searched `corrected-test.zip` for bare filenames without the `TEST/` prefix (`name in archive.namelist()`), and `download_sample.py` explicitly excluded corrected IDs (`k not in corrected`). No human-corrected HumTrans score had actually been measured during the YIN-only trial (`real-baseline.json` was empty).

## Hybrid `v4 + PESTO (mir-1k_g7) + YIN` Validation Summary

Evaluated across a freshly downloaded **20 human-corrected HumTrans `TEST` clips** (`corrected-test.zip`, `484` reference notes, acoustic-octave verified), `/Users/kimmingun/Downloads/녹음  215.wav`, and an **8-category synthetic suite**:

| Configuration | Human-Corrected 20 Clips: Frame Exact / `±1st` | Human-Corrected 20 Clips: Octave Error | Human-Corrected 20 Clips: Note F1 Exact / `±1st` | `녹음 215.wav` Notes | `mid-register.wav` (`[60,64,67]`) & `low-register.wav` (`[45,48,52]`) |
| --- | --- | --- | --- | --- | --- |
| **`v4_baseline`** (`HTI_HYBRID_REFINEMENT=false`) | `52.1%` / `54.4%` | `39.1%` | `45.8%` / `49.4%` | `13` notes (stuck at `55/57`) | `[72, 76, 79]` / `[57, 60, 64]` |
| **`v4 + Astra YIN`** (`HTI_LOW_REGISTER_REFINEMENT=true`) | `71.7%` / `80.5%` | `11.1%` | `61.5%` / `72.1%` | `14` notes (`4` spikes at `55/57`) | `[60, 76, 79]` / `[45, 48, 52]` |
| **`Hybrid PESTO+YIN` (Default `HTI_HYBRID_REFINEMENT=true`)** | **`83.4%` / `90.7%`** | **`0.3%`** | **`73.9%` / `84.0%`** | **`18` notes (`38..47`, 0 jumps)** | **`[60, 64, 67]` / `[45, 48, 52]`** |

Silence (`silence.wav`, `noise.wav`, `white_noise_floor`) remains **`0` notes** in all modes. See [docs/HTI_IMPROVEMENT_REPORT.md](HTI_IMPROVEMENT_REPORT.md) Section 7 for the full 4-step diagnostic breakdown, female/male breakdown, and retraining roadmap.
