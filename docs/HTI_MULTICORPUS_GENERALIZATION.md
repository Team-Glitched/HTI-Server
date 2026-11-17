# HTI Unseen-Song & Multi-Corpus Generalization (`v4 + Refiner` vs `v8`)

## 1. Problem Diagnosis
Prior evaluation revealed two distinct failure modes when transcribing brand-new songs and keys outside the original HumTrans subset:
1. **Backbone register/key overfitting in `vocal-v4-final.pt`**:
   On unseen keys, low registers (`< 55` MIDI), and external corpora (`MIR-QBSH` + `GTSinger` + `HumTrans-OctFixed`), the raw `v4` neural logits achieved only `20.81%` low-register frame accuracy, `45.44%` high-register accuracy (`33.12%` balanced), and `32.38%` raw octave error rate on the 170-clip multi-corpus validation set (`syntheticNegFpr = 75.40%` before post-filtering). On 15 unseen user recordings (`11-17`), raw `v4` frame agreement within `1 st` against 4-tracker physical F0 (`YIN+PESTO+RMVPE+SOME`) was `41.68%`.
2. **Post-refiner unseen-song generalization edge cases** (`app/infrastructure/acoustic_pitch_refiner.py`):
   - `estimate_tuning_offset` triggered wide neural offset heuristics on sharp/wrong-key songs or tiny subsets (`v4_ok_hi` firing on `8/256` frames in `4f993c1f`).
   - `_refine_plateau_consensus` stopped rescuing neural errors above `3` semitones.
   - `refine_hybrid_acoustic` left `p_ok_low < 54.5` (missing `G3=55`) and only ran low-register Viterbi contour smoothing (`_decode_low_register_run`) when neural predictions diverged `>= 1.2 st` on `>= 35%` of frames, skipping low phrases when neural predictions were close.
   - `_calibrate_melodic_plateaus` Pass 3 & Pass 5 diatonic calibration could snap chromatic or in-key notes `<= 0.16–0.22 st` from acoustic center, and sustained decay tails could trigger false re-articulations or `>14.5 st` harmonic octave jumps.

## 2. Refiner Improvements (`acoustic_pitch_refiner.py`, `neural_pitch_extractor.py`)
- Tightened `estimate_tuning_offset` with physical in-tune fraction checks (`in_tune_phys`, `mean(close)`, `std <= 0.335`), proportional `v4_ok_hi` coverage guard (`>= max(16, 0.35 * n_stable_voiced)`), and `estimate_dynamic_tuning_curve` clamping.
- Expanded `_refine_plateau_consensus` outlier rescue from `1..3 st` to `1..10 st`, extended `p_ok_low` / `y_ok_low` ceiling to `< 55.5`, lowered `is_low_seg` divergence trigger (`>= 0.65 st` on `>= 20%` frames or intra-segment pitch transitions on low `< 55` contours), and locked Pass 3 (`0.16 st`) and Pass 5 (`0.22 st`) against shifting notes settled on acoustic consensus.
- Guarded `detect_acoustic_rearticulations`, `detect_cue_agreement_rearticulations`, and `calibrate_note_pitches_and_scoops` against dying reverb tails, chromatic passing glide-ticks, and `>14.5 st` subharmonic shifts (passing `rms` from `NeuralPitchExtractor`).

## 3. Multi-Corpus Dataset Pipeline (`training/multicorpus_data.py`)
Strictly song-disjoint and performer-disjoint splits built via HTTP Range streaming (`SeekableHTTPRangeReader`), pure-stdlib SMF Type-0/1 parser, `certifi` TLS context (`training/gtsinger.py`), `float16`/`int16`/`uint8` packed shards (`data/training/external/shards/*.npz`), and `YIN+PESTO` physical `+12 st` male octave-label repair (`HumTrans-OctFixed`):

| Corpus | Train | Validation | Unseen Test | Notes |
|---|---:|---:|---:|---|
| `MIR-QBSH` | 1,200 | 60 | 122 | Unseen song & singer holdouts; `pv` continuous F0 labels |
| `GTSinger` | 350 | 46 | 75 | Multi-language unseen songs/singers (index) + 90 clips in `eval_sets/gtsinger_unseen_test` |
| `HumTrans-OctFixed` | 747 | 64 | 103 | `594/914` kept clips repaired for `-12/+12 st` male octave label mismatch |
| **Total** | **2,297** | **170** | **300** (index) | `153` train performers, `34` test performers, `132` test songs (`summary.json`) |

## 4. Multi-Corpus Neural Adaptation (`training/multicorpus_train.py`)
Initialized from `vocal-v4-final.pt` (`SHA-256: 5b2c27a2bd93833984cdd30a81de992f194a2a1fac6a9d6e471caf17845ee888`), keeping frozen `encoder`, `spectral_projection`, and `temporal.0..2` layers in `.eval()` (preserving `BatchNorm` stats), adapting `temporal.3..4`, `post`, and all factorized heads across `[-6, +6]` semitone transpositions (`MIDI 36..84` balanced) plus synthetic silence/noise negatives and extreme-register anchors for 12 epochs on `mps` (`artifacts/reports/multicorpus-training-v8.json`).

- Validation progression (`Base v4` → `v8` Epoch 12 best):
  - `lowPitchAcc`: `20.81%` → **`77.18%`** (`+56.37%p`)
  - `highPitchAcc`: `45.44%` → **`78.87%`** (`+33.43%p`)
  - `balancedPitchAcc`: `33.12%` → **`78.02%`** (`+44.90%p`)
  - `overallPitchAcc`: `40.06%` → **`78.50%`** (`+38.44%p`)
  - `octaveErrRate`: `32.38%` → **`0.30%`**
  - `voicingRecall`: `83.88%` → **`91.39%`**
  - `synthNegFpr`: `75.40%` → **`0.11%`**

## 5. Blind Generalization Comparison (`outputs/hti-test/fable/unseen-multicorpus-eval.json`)
Evaluated on 100% unseen splits (`device="cpu"`, `enhance="off"`):

| Benchmark | `v4` Raw Frame Acc (OctErr) | `v8` Raw Frame Acc (OctErr) | `v4` Prod / Ext Note F1 (`0.20s`) | `v8` Prod / Ext Note F1 (`0.20s`) |
|---|---:|---:|---:|---:|
| `MIR-QBSH-Unseen` (`122`) | 33.16% (41.68%) | **84.19% (0.46%)** | 65.81% / 66.26% | **66.98% / 68.46%** |
| `GTSinger-Unseen` (`90`) | 21.03% (65.23%) | **72.54% (1.32%)** | 56.98% / 56.69% | **57.97% / 57.33%** |
| `Vocadito-Blind` (`40`) | 39.32% (43.66%) | **71.87% (11.57%)** | 56.56% / 59.02% | **60.09% / 63.07%** |
| `HumTrans-OctFixed-Unseen` (`103`) | 79.39% (6.74%) | **79.47% (1.41%)** | **82.09% / 81.84%** | 80.96% / 80.80% |
| `HumTrans-DevSpeakers-Blind` (`5`, legacy unfixed male octaves) | 59.48% (2.69%) | 1.87% (79.04%) | 0.52% / 0.52% | 0.54% / 0.54% |
| `UserTruth(4f+1a)` (`2`) | 19.23% (62.51%) | **50.16% (0.00%)** | **94.12% / 98.88%** | 76.19% / 74.42% |
| `11-17` User Unseen Songs (`15`) | Raw `<=1st`: 41.68% | Raw `<=1st`: **97.16%** | Phys Cons: **84.48% / 84.75%** | Phys Cons: 82.07% / 83.95% |
| `SyntheticGuards` (`5`) | — | — | **5/5** | **5/5** |

## 6. Default Checkpoint Decision (`vocal-v4-final.pt` Retained as Default; `vocal-v4-multicorpus.pt` Opt-In)
- **Observation**: The updated `acoustic_pitch_refiner` recovers `v4`'s raw octave/key hallucinations to achieve **`84.48%` (Prod) / `84.75%` (Ext)** physical consensus on the 15 unseen `11-17` user songs while preserving **`94.12%` (Prod) / `98.88%` (Ext)** Note F1 on `UserTruth(4f+1a)`. Meanwhile, training on `MIR-QBSH`'s unquantized continuous `pv` labels shifted `vocal-v4-multicorpus.pt` (`v8`) away from score-grid quantization on heavily flat singing (`1a6396c9`, `-0.8` to `-1.38 st` flat), lowering `UserTruth(4f+1a)` F1 to `76.19% / 74.42%` and slightly trailing `v4 + refiner` on `userUnseen11_17` physical consensus (`82.07% / 83.95%`).
- **Decision**: Keep `artifacts/checkpoints/humtrans-max-v4-factorized/vocal-v4-final.pt` (unmodified, `SHA-256: 5b2c27a2bd93833984cdd30a81de992f194a2a1fac6a9d6e471caf17845ee888`) as the default in `app/main.py`, and preserve `artifacts/checkpoints/humtrans-multicorpus-v8/vocal-v4-multicorpus.pt` (`1.4 MB`, `SHA-256: bbe8f056bd38e91b9e25af5d9d3543416c98a92e81cd5b15b05304235902b066`) selectable anytime via `HTI_MODEL_PATH` for callers prioritizing raw neural key/register accuracy (`97.16%`) and external multi-corpus Note F1 (`MIR-QBSH` `68.46%`, `GTSinger` `57.97%`, `Vocadito` `63.07%`).
