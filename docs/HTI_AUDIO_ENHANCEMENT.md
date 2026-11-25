# HTI Audio Noise Suppression (`enhance`)

## 1. Architecture & Routing (`app/tool/denoiser.py`)
The pipeline's noise-removal stage runs right after decoding and before model selection; model selection, the HTI branch and the Basic Pitch branch all receive its output. Short/silent edge guards stay untouched (`_MIN_ENHANCE_SAMPLES = 2,048`, peak `< 1e-4` bypassed safely):

- **Form field / API parameter**: `enhance: "auto" | "off" | "denoise"` on `POST /api/v1/clips/{clipId}/hti-transform` (default `"auto"`, validated to HTTP `422` on invalid values).
- **Diagnostics metadata**: responses preserve the `hti-vocal-neural-v4` engine contract and record the applied backend in `diagnostics.enhancement` (`"none"`, `"gtcrn"`).
- **Adaptive `auto` routing**:
  1. Clean solo humming (`yp_act >= 0.96` and `bg_flat < 0.08`) is passed untouched (`"none"`) so studio-clean pitch contours suffer zero distortion.
  2. Fan, room, or broadband hiss (`noise_ratio >= 0.025` or `snr_db < 26.0 and yp_act < 0.94`) routes through `GTCRN`.
- **Degraded environment safety**: `GTCRN` weights are bundled in `app/models/gtcrn/weights/model_trained_on_dns3.tar` (`HTI_GTCRN_MODEL_PATH`). When they are absent, every mode returns the original audio (`"none"`).

## 2. Clean Non-Regression (`outputs/hti-test/fable/noise-separation-eval.json`)
Evaluated after final refiner updates (`vocal-v4-final.pt` default):

| Clean Subset | `off` | `auto` | `denoise` (`gtcrn`) | Applied in `auto` |
|---|---:|---:|---:|---|
| `UserTruth (4f+1a)` Production F1 (`0.20s`) | 84.34% | **84.34%** | 88.10% | `none` / `none` |
| `UserTruth (4f+1a)` Extended F1 (`0.20s`) | 98.88% | **98.88%** | 95.56% | `none` / `none` |
| User Takes (`tune`, 71 notes) Prod / Ext | 76.06% / 71.83% | **76.06% / 76.06%** | 76.06% / 76.06% | `3 gtcrn, 1 none` |
| User Takes (`check`, 103 notes) Prod / Ext | 63.11% / 66.02% | **64.08% / 66.99%** | 65.05% / 67.96% | `1 gtcrn, 4 none` |
| `HumTrans Dev-Speakers` (45 clips, chroma F1 Prod) | 81.31% | **81.16%** | — | `33 none, 12 gtcrn` |

## 3. Degraded Stress Matrix (`4f + 1a` Combined, 45 Notes)

| Condition | Prod `off` | Prod `auto` | Prod `denoise` | Ext `off` | Ext `auto` | Ext `denoise` |
|---|---:|---:|---:|---:|---:|---:|
| Clean baseline | 84.34% | 84.34% | 88.10% | 98.88% | 98.88% | 95.56% |
| Fan / AC noise (`+5 dB`) | 25.00% | **69.66%** | 69.66% | 16.84% | **68.13%** | 68.13% |
| Fan / AC noise (`0 dB`) | 22.78% | **51.16%** | 51.16% | 18.95% | **59.09%** | 59.09% |
| White noise (`+10 dB`) | 62.65% | **79.52%** | 79.52% | 74.42% | **87.36%** | 87.36% |

## 4. Warm CPU Latency (10s Clip, 2 Threads, Production Mode)
- `off` (`none`): **0.890s** (`RTF 0.089`)
- `auto` (`none` bypass): **1.006s** (`RTF 0.101`)
- `denoise` (`gtcrn`): **1.020s** (`RTF 0.102`)
