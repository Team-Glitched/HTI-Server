"""Pure-PyTorch Singing-Oriented MIDI Extractor (SOME) inference runtime.

Vendored and adapted from MIT-licensed openvpi/SOME
(https://github.com/openvpi/SOME) without librosa or einops dependencies.
"""

from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from third_party.rmvpe.rvc import _mel_filterbank


class _GLU(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, gate = x.chunk(2, dim=self.dim)
        return out * gate.sigmoid()


class _Attention(nn.Module):
    def __init__(
        self,
        dim: int,
        heads: int = 4,
        dim_head: int = 32,
        conditiondim: int | None = None,
    ) -> None:
        super().__init__()
        if conditiondim is None:
            conditiondim = dim
        self.heads = heads
        self.dim_head = dim_head
        self.scale = dim_head ** -0.5
        hidden_dim = dim_head * heads
        self.to_q = nn.Linear(dim, hidden_dim, bias=False)
        self.to_kv = nn.Linear(conditiondim, hidden_dim * 2, bias=False)
        self.to_out = nn.Sequential(nn.Linear(hidden_dim, dim))

    def forward(
        self,
        q: torch.Tensor,
        kv: torch.Tensor | None = None,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if kv is None:
            kv = q
        b, t, _ = q.shape
        q = self.to_q(q)
        k, v = self.to_kv(kv).chunk(2, dim=2)
        q = q.view(b, t, self.heads, self.dim_head).transpose(1, 2)
        k = k.view(b, -1, self.heads, self.dim_head).transpose(1, 2)
        v = v.view(b, -1, self.heads, self.dim_head).transpose(1, 2)
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(b, t, self.heads * self.dim_head)
        return self.to_out(out)


class _ConformConv(nn.Module):
    def __init__(
        self,
        channels: int,
        kernel_size: int = 31,
        DropoutL: float = 0.1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.act2 = nn.SiLU()
        self.act1 = _GLU(1)
        self.pointwise_conv1 = nn.Conv1d(
            channels, 2 * channels, kernel_size=1, stride=1, padding=0, bias=bias
        )
        if (kernel_size - 1) % 2 != 0:
            raise ValueError("kernel_size must be odd")
        padding = (kernel_size - 1) // 2
        self.depthwise_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size,
            stride=1,
            padding=padding,
            groups=channels,
            bias=bias,
        )
        self.norm = nn.BatchNorm1d(channels)
        self.pointwise_conv2 = nn.Conv1d(
            channels, channels, kernel_size=1, stride=1, padding=0, bias=bias
        )
        self.drop = nn.Dropout(DropoutL) if DropoutL > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.act1(self.pointwise_conv1(x))
        x = self.depthwise_conv(x)
        x = self.norm(x)
        x = self.act2(x)
        x = self.pointwise_conv2(x)
        return self.drop(x).transpose(1, 2)


class _ConformFFN(nn.Module):
    def __init__(
        self, dim: int, DropoutL1: float = 0.1, DropoutL2: float = 0.1
    ) -> None:
        super().__init__()
        self.ln1 = nn.Linear(dim, dim * 4)
        self.ln2 = nn.Linear(dim * 4, dim)
        self.drop1 = nn.Dropout(DropoutL1) if DropoutL1 > 0.0 else nn.Identity()
        self.drop2 = nn.Dropout(DropoutL2) if DropoutL2 > 0.0 else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ln1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.ln2(x)
        return self.drop2(x)


class _ConformBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int = 31,
        conv_drop: float = 0.1,
        ffn_latent_drop: float = 0.1,
        ffn_out_drop: float = 0.1,
        attention_drop: float = 0.1,
        attention_heads: int = 4,
        attention_heads_dim: int = 64,
    ) -> None:
        super().__init__()
        self.ffn1 = _ConformFFN(dim, ffn_latent_drop, ffn_out_drop)
        self.ffn2 = _ConformFFN(dim, ffn_latent_drop, ffn_out_drop)
        self.att = _Attention(dim, heads=attention_heads, dim_head=attention_heads_dim)
        self.attdrop = (
            nn.Dropout(attention_drop) if attention_drop > 0.0 else nn.Identity()
        )
        self.conv = _ConformConv(dim, kernel_size=kernel_size, DropoutL=conv_drop)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.norm5 = nn.LayerNorm(dim)

    def forward(
        self, x: torch.Tensor, mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        x = self.ffn1(self.norm1(x)) * 0.5 + x
        x = self.attdrop(self.att(self.norm2(x), mask=mask)) + x
        x = self.conv(self.norm3(x)) + x
        x = self.ffn2(self.norm4(x)) * 0.5 + x
        return self.norm5(x)


class _Gcf(nn.Module):
    def __init__(
        self,
        dim: int,
        kernel_size: int = 31,
        conv_drop: float = 0.1,
        ffn_latent_drop: float = 0.1,
        ffn_out_drop: float = 0.1,
        attention_drop: float = 0.1,
        attention_heads: int = 4,
        attention_heads_dim: int = 64,
    ) -> None:
        super().__init__()
        kwargs = dict(
            dim=dim,
            kernel_size=kernel_size,
            conv_drop=conv_drop,
            ffn_latent_drop=ffn_latent_drop,
            ffn_out_drop=ffn_out_drop,
            attention_drop=attention_drop,
            attention_heads=attention_heads,
            attention_heads_dim=attention_heads_dim,
        )
        self.att1 = _ConformBlock(**kwargs)
        self.att2 = _ConformBlock(**kwargs)
        self.glu1 = nn.Sequential(nn.Linear(dim, dim * 2), _GLU(2))
        self.glu2 = nn.Sequential(nn.Linear(dim, dim * 2), _GLU(2))

    def forward(
        self, midi: torch.Tensor, bound: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        midi = self.att1(midi)
        bound = self.att2(bound)
        midis = self.glu1(midi)
        bounds = self.glu2(bound)
        return midi + bounds, bound + midis


class _GMidiConform(nn.Module):
    def __init__(
        self,
        lay: int,
        dim: int,
        indim: int,
        outdim: int,
        use_lay_skip: bool,
        kernel_size: int = 31,
        conv_drop: float = 0.1,
        ffn_latent_drop: float = 0.1,
        ffn_out_drop: float = 0.1,
        attention_drop: float = 0.1,
        attention_heads: int = 4,
        attention_heads_dim: int = 64,
    ) -> None:
        super().__init__()
        self.inln = nn.Linear(indim, dim)
        self.inln1 = nn.Linear(indim, dim)
        self.outln = nn.Linear(dim, outdim)
        self.cutheard = nn.Linear(dim, 1)
        self.lay = lay
        self.use_lay_skip = use_lay_skip
        kwargs = dict(
            dim=dim,
            kernel_size=kernel_size,
            conv_drop=conv_drop,
            ffn_latent_drop=ffn_latent_drop,
            ffn_out_drop=ffn_out_drop,
            attention_drop=attention_drop,
            attention_heads=attention_heads,
            attention_heads_dim=attention_heads_dim,
        )
        self.cf_lay = nn.ModuleList([_Gcf(**kwargs) for _ in range(lay)])
        self.att1 = _ConformBlock(**kwargs)
        self.att2 = _ConformBlock(**kwargs)

    def forward(
        self, x: torch.Tensor, pitch: torch.Tensor, mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del pitch
        x1 = x.clone()
        x = self.inln(x)
        x1 = self.inln1(x1)
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0)
        for layer in self.cf_lay:
            x, x1 = layer(x, x1)
            if mask is not None:
                x = x.masked_fill(~mask.unsqueeze(-1), 0)
        x, x1 = self.att1(x), self.att2(x1)
        cutprp = torch.sigmoid(self.cutheard(x1)).squeeze(-1)
        midiout = self.outln(x)
        return midiout, cutprp


class _MidiConforms(nn.Module):
    def __init__(self, config: dict[str, Any]) -> None:
        super().__init__()
        cfg = dict(config["midi_extractor_args"])
        cfg.update({"indim": config["units_dim"], "outdim": config["midi_num_bins"]})
        self.model = _GMidiConform(**cfg)

    def forward(
        self,
        x: torch.Tensor,
        f0: torch.Tensor,
        mask: torch.Tensor | None = None,
        softmax: bool = False,
        sig: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        midi, bound = self.model(x, f0, mask)
        if sig:
            midi = torch.sigmoid(midi)
        if softmax:
            midi = F.softmax(midi, dim=2)
        return midi, bound


class _SOMEMelSpectrogram(nn.Module):
    """Librosa-free HTK log-mel spectrogram matching SOME's RMVPE mel parameters."""

    def __init__(
        self,
        n_mel_channels: int = 80,
        sampling_rate: int = 44_100,
        win_length: int = 2048,
        hop_length: int = 512,
        n_fft: int | None = None,
        mel_fmin: float = 40.0,
        mel_fmax: float | None = 8000.0,
        clamp: float = 1e-5,
    ) -> None:
        super().__init__()
        n_fft = win_length if n_fft is None else n_fft
        fmax = sampling_rate / 2.0 if mel_fmax is None else float(mel_fmax)
        mel_basis = _mel_filterbank(
            sampling_rate, n_fft, n_mel_channels, float(mel_fmin), fmax
        )
        self.register_buffer("mel_basis", torch.from_numpy(mel_basis).float())
        self.register_buffer(
            "hann_window", torch.hann_window(win_length).float(), persistent=False
        )
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.sampling_rate = sampling_rate
        self.n_mel_channels = n_mel_channels
        self.clamp = clamp

    def forward(self, audio: torch.Tensor, center: bool = True) -> torch.Tensor:
        if center:
            pad_left = self.win_length // 2
            pad_right = (self.win_length + 1) // 2
            audio = F.pad(audio, (pad_left, pad_right))
        fft = torch.stft(
            audio,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.hann_window,
            center=False,
            return_complex=True,
        )
        magnitude = fft.abs()
        mel_output = torch.matmul(self.mel_basis, magnitude)
        return torch.log(torch.clamp(mel_output, min=self.clamp))


def decode_gaussian_blurred_probs(
    probs: torch.Tensor,
    vmin: float,
    vmax: float,
    deviation: float,
    threshold: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode Gaussian-blurred MIDI pitch probabilities and rest flags."""
    num_bins = int(probs.shape[-1])
    interval = (vmax - vmin) / (num_bins - 1)
    width = int(3 * deviation / interval)
    idx = torch.arange(num_bins, device=probs.device)[None, None, :]
    idx_values = idx * interval + vmin
    center = torch.argmax(probs, dim=-1, keepdim=True)
    start = torch.clip(center - width, min=0)
    end = torch.clip(center + width + 1, max=num_bins)
    idx_masks = (idx >= start) & (idx < end)
    weights = probs * idx_masks
    product_sum = torch.sum(weights * idx_values, dim=2)
    weight_sum = torch.sum(weights, dim=2)
    values = product_sum / (weight_sum + (weight_sum == 0))
    rest = probs.max(dim=-1)[0] < threshold
    return values, rest


def decode_bounds_to_alignment(bounds: torch.Tensor, use_diff: bool = True) -> torch.Tensor:
    """Convert per-frame boundary probabilities into 1-based item/note indices."""
    bounds_step = bounds.cumsum(dim=1).round().long()
    if use_diff:
        bounds_inc = (
            torch.diff(
                bounds_step,
                dim=1,
                prepend=torch.full(
                    (bounds.shape[0], 1),
                    fill_value=-1,
                    dtype=bounds_step.dtype,
                    device=bounds_step.device,
                ),
            )
            > 0
        )
    else:
        bounds_inc = F.pad((bounds_step[:, 1:] > bounds_step[:, :-1]), [1, 0], value=True)
    return bounds_inc.long().cumsum(dim=1)


def decode_note_sequence(
    frame2item: torch.Tensor,
    values: torch.Tensor,
    masks: torch.Tensor,
    threshold: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Aggregate frame-level pitches and masks into note-level MIDI values and durations."""
    b = frame2item.shape[0]
    space = int(frame2item.max().item()) + 1
    item_dur = frame2item.new_zeros(b, space, dtype=frame2item.dtype).scatter_add(
        1, frame2item, torch.ones_like(frame2item)
    )[:, 1:]
    item_unmasked_dur = frame2item.new_zeros(b, space, dtype=frame2item.dtype).scatter_add(
        1, frame2item, masks.long()
    )[:, 1:]
    item_masks = item_unmasked_dur / item_dur.clamp(min=1) >= threshold

    values_quant = values.round().long().clamp(min=0, max=127)
    histogram = (
        frame2item.new_zeros(b, space * 128, dtype=frame2item.dtype)
        .scatter_add(
            1, frame2item * 128 + values_quant, torch.ones_like(frame2item) * masks.long()
        )
        .unflatten(1, [space, 128])[:, 1:, :]
    )
    item_values_center = histogram.float().argmax(dim=2).to(dtype=values.dtype)
    values_center = torch.gather(F.pad(item_values_center, [1, 0]), 1, frame2item)
    values_near_center = (
        masks & (values >= values_center - 0.5) & (values <= values_center + 0.5)
    )
    item_valid_dur = frame2item.new_zeros(b, space, dtype=frame2item.dtype).scatter_add(
        1, frame2item, values_near_center.long()
    )[:, 1:]
    item_values = values.new_zeros(b, space, dtype=values.dtype).scatter_add(
        1, frame2item, values * values_near_center
    )[:, 1:] / (item_valid_dur + (item_valid_dur == 0))
    return item_values, item_dur, item_masks


_DEFAULT_CONFIG: dict[str, Any] = {
    "audio_sample_rate": 44100,
    "hop_size": 512,
    "win_size": 2048,
    "fmin": 40,
    "fmax": 8000,
    "units_dim": 80,
    "midi_min": 0,
    "midi_max": 127,
    "midi_num_bins": 128,
    "midi_prob_deviation": 1.0,
    "rest_threshold": 0.1,
    "midi_extractor_args": {
        "lay": 8,
        "dim": 512,
        "use_lay_skip": True,
        "kernel_size": 31,
        "conv_drop": 0.1,
        "ffn_latent_drop": 0.1,
        "ffn_out_drop": 0.1,
        "attention_drop": 0.1,
        "attention_heads": 8,
        "attention_heads_dim": 64,
    },
}


class SOMEMidiExtractor:
    """Run openvpi/SOME checkpoint inference on CPU or GPU."""

    def __init__(self, checkpoint_path: str | Path, device: str = "cpu") -> None:
        ckpt_path = Path(checkpoint_path).resolve()
        config_path = ckpt_path.with_name("config.yaml")
        if config_path.is_file():
            with config_path.open("r", encoding="utf8") as handle:
                loaded_cfg = yaml.safe_load(handle) or {}
            self.config = {**_DEFAULT_CONFIG, **loaded_cfg}
        else:
            self.config = dict(_DEFAULT_CONFIG)

        self.device = "cpu" if device == "auto" else device
        self.sample_rate = int(self.config["audio_sample_rate"])
        self.hop_size = int(self.config["hop_size"])
        self.timestep = float(self.hop_size) / float(self.sample_rate)
        self.midi_min = float(self.config["midi_min"])
        self.midi_max = float(self.config["midi_max"])
        self.midi_deviation = float(self.config["midi_prob_deviation"])
        self.rest_threshold = float(self.config["rest_threshold"])

        self.mel_spec = _SOMEMelSpectrogram(
            n_mel_channels=int(self.config["units_dim"]),
            sampling_rate=self.sample_rate,
            win_length=int(self.config["win_size"]),
            hop_length=self.hop_size,
            mel_fmin=float(self.config["fmin"]),
            mel_fmax=float(self.config["fmax"]),
        ).to(self.device)

        model = _MidiConforms(self.config).eval().to(self.device)
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=True)
        raw_sd = ckpt.get("state_dict", ckpt)
        prefix = "model."
        state_dict = OrderedDict(
            {
                (k[len(prefix) :] if k.startswith(prefix) else k): v
                for k, v in raw_sd.items()
            }
        )
        model.load_state_dict(state_dict, strict=True)
        self.model = model

    def extract(
        self,
        samples: np.ndarray,
        sample_rate: int,
        frame_count: int,
        hop_length: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return frame-aligned (some_midi, some_conf, some_bounds) arrays."""
        if frame_count <= 0:
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty, empty

        arr = np.asarray(samples, dtype=np.float32)
        peak = float(np.max(np.abs(arr))) if len(arr) > 0 else 0.0
        if peak < 5e-4:
            nan_track = np.full(frame_count, np.nan, dtype=np.float32)
            zero_track = np.zeros(frame_count, dtype=np.float32)
            return nan_track, zero_track, zero_track.copy()

        norm_arr = (arr * (0.5 / peak)).astype(np.float32)
        sr = int(sample_rate)
        if sr != self.sample_rate:
            divisor = math.gcd(sr, self.sample_rate)
            arr_model = resample_poly(
                norm_arr, self.sample_rate // divisor, sr // divisor
            ).astype(np.float32)
        else:
            arr_model = norm_arr

        wav_tensor = torch.from_numpy(arr_model).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            units = self.mel_spec(wav_tensor).transpose(1, 2)
            pitch_zeros = torch.zeros(
                units.shape[:2], dtype=torch.float32, device=self.device
            )
            masks = torch.ones_like(pitch_zeros, dtype=torch.bool)
            probs, bounds = self.model(x=units, f0=pitch_zeros, mask=masks, sig=True)
            probs = probs * masks[..., None]
            bounds = bounds * masks
            midi_pred, rest_pred = decode_gaussian_blurred_probs(
                probs,
                vmin=self.midi_min,
                vmax=self.midi_max,
                deviation=self.midi_deviation,
                threshold=self.rest_threshold,
            )
            unit2note = decode_bounds_to_alignment(bounds) * masks
            note_midi, _, note_mask = decode_note_sequence(
                unit2note, midi_pred, ~rest_pred & masks
            )
            aligned_note_midi = torch.gather(F.pad(note_midi, [1, 0]), 1, unit2note)
            aligned_note_mask = torch.gather(F.pad(note_mask, [1, 0]), 1, unit2note)

        raw_conf = probs.max(dim=-1)[0].squeeze(0).cpu().numpy().astype(np.float32)
        raw_bounds = bounds.squeeze(0).cpu().numpy().astype(np.float32)
        note_m_np = aligned_note_midi.squeeze(0).cpu().numpy().astype(np.float32)
        note_active = aligned_note_mask.squeeze(0).cpu().numpy().astype(bool)
        raw_midi = np.where(note_active, note_m_np, np.nan).astype(np.float32)

        t_target = np.arange(frame_count, dtype=np.float32) * (
            float(hop_length) / float(sr)
        )
        idx = np.clip(
            np.round(t_target / self.timestep).astype(int),
            0,
            max(0, len(raw_midi) - 1),
        )
        return (
            raw_midi[idx].astype(np.float32),
            raw_conf[idx].astype(np.float32),
            raw_bounds[idx].astype(np.float32),
        )
