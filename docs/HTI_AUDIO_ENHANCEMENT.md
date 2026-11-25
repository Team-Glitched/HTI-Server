# HTI Audio Noise, Accompaniment & Speaker Separation (`enhance`)

## 1. Architecture & Routing (`app/tool/denoiser.py`)
The pipeline's noise-removal stage runs right after decoding and before model selection; model selection, the HTI branch and the Basic Pitch branch all receive its output. Short/silent edge guards stay untouched (`_MIN_ENHANCE_SAMPLES = 2,048`, peak `< 1e-4` bypassed safely):

- **Form field / API parameter**: `enhance: "auto" | "off" | "denoise" | "vocal" | "speaker"` on `POST /api/v1/clips/{clipId}/hti-transform` (default `"auto"`, validated to HTTP `422` on invalid values).
- **Diagnostics metadata**: responses preserve the `hti-vocal-neural-v4` engine contract and record the applied backend in `diagnostics.enhancement` (`"none"`, `"gtcrn"`, `"hdemucs"`, `"hdemucs+gtcrn"`, `"convtasnet"`, `"convtasnet+gtcrn"`).
- **Adaptive `auto` routing**:
  1. Clean solo humming (`yp_act >= 0.96` and `bg_flat < 0.08`) is passed untouched (`"none"`) so studio-clean pitch contours suffer zero distortion.
  2. Musical accompaniment bleed (`hdemucs` available, `yp_act < 0.90`, `snr_db < 22.0`, `bg_flat < 0.12`, `bg_crest > 18.0`, `noise_ratio >= 0.12`) routes through `HDemucs` (`+ GTCRN` if residual background remains).
  3. Fan, room, or broadband hiss (`noise_ratio >= 0.025` or `snr_db < 26.0 and yp_act < 0.94`) routes through `GTCRN`.
- **Degraded environment safety**: `GTCRN` weights are bundled in `app/models/gtcrn/weights/model_trained_on_dns3.tar` (`HTI_GTCRN_MODEL_PATH`). When optional `HDemucs` (`HTI_HDEMUCS_MODEL_PATH`) or `Conv-TasNet` (`HTI_CONVTASNET_MODEL_PATH`) checkpoints are absent, `vocal` and `speaker` gracefully fall back to `GTCRN` (`"gtcrn"`) or `"none"`.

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

| Condition | Prod `off` | Prod `auto` | Prod Dedicated Mode | Ext `off` | Ext `auto` | Ext Dedicated Mode |
|---|---:|---:|---:|---:|---:|---:|
| Clean baseline | 84.34% | 84.34% | 88.10% (`denoise`) | 98.88% | 98.88% | 95.56% (`denoise`) |
| Fan / AC noise (`+5 dB`) | 25.00% | **69.66%** | 69.66% (`denoise`) | 16.84% | **68.13%** | 68.13% (`denoise`) |
| Fan / AC noise (`0 dB`) | 22.78% | **51.16%** | 51.16% (`denoise`) | 18.95% | **59.09%** | 59.09% (`denoise`) |
| White noise (`+10 dB`) | 62.65% | **79.52%** | 79.52% (`denoise`) | 74.42% | **87.36%** | 87.36% (`denoise`) |
| Music chord bleed (`+5 dB`) | 22.73% | **82.93%** | 82.93% (`vocal`) | 37.50% | **90.70%** | 90.70% (`vocal`) |
| Music chord bleed (`0 dB`) | 15.38% | 68.18% | **82.93%** (`vocal`) | 37.78% | 74.16% | **93.18%** (`vocal`) |
| Background speaker (`+6 dB`) | 58.06% | 60.00% | **86.75%** (`speaker`) | 59.41% | 60.42% | **87.36%** (`speaker`) |
| Background speaker (`+3 dB`) | 51.61% | 55.32% | **81.93%** (`speaker`) | 52.08% | 57.14% | **72.94%** (`speaker`) |

## 4. Warm CPU Latency (10s Clip, 2 Threads, Production Mode)
- `off` (`none`): **0.890s** (`RTF 0.089`)
- `auto` (`none` bypass): **1.006s** (`RTF 0.101`)
- `denoise` (`gtcrn`): **1.020s** (`RTF 0.102`)
- `speaker` (`convtasnet`): **2.051s** (`RTF 0.205`)
- `vocal` (`hdemucs`): **3.610s** (`RTF 0.361`)
