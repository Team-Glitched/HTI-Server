from __future__ import annotations

from app.models.hti_vocal.config import TrainingConfig


def build_vocal_model(config: TrainingConfig):
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("PyTorch is required; install the project with .[train]") from exc

    class SeparableSpectralBlock(nn.Module):
        def __init__(self, input_channels: int, output_channels: int) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv2d(
                    input_channels,
                    input_channels,
                    kernel_size=3,
                    stride=(2, 1),
                    padding=1,
                    groups=input_channels,
                    bias=False,
                ),
                nn.Conv2d(input_channels, output_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(output_channels),
                nn.GELU(),
            )

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            return self.layers(features)

    class TemporalResidualBlock(nn.Module):
        def __init__(self, channels: int, dilation: int) -> None:
            super().__init__()
            self.layers = nn.Sequential(
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size=5,
                    padding=2 * dilation,
                    dilation=dilation,
                    groups=channels,
                    bias=False,
                ),
                nn.BatchNorm1d(channels),
                nn.GELU(),
                nn.Conv1d(channels, channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(channels),
                nn.GELU(),
                nn.Dropout(0.1),
            )

        def forward(self, features: torch.Tensor) -> torch.Tensor:
            return features + self.layers(features)

    class VocalTranscriberV4(nn.Module):
        """Convolutional spectral encoder and dilated temporal blocks with explicit chroma and octave
        residual pitch heads."""

        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(
                    1,
                    24,
                    kernel_size=5,
                    stride=(2, 1),
                    padding=2,
                    bias=False,
                ),
                nn.BatchNorm2d(24),
                nn.GELU(),
                SeparableSpectralBlock(24, 48),
                SeparableSpectralBlock(48, 64),
            )
            spectral_bins = (config.n_mels + 7) // 8
            self.spectral_projection = nn.Sequential(
                nn.Linear(64 * spectral_bins, 192),
                nn.GELU(),
                nn.LayerNorm(192),
                nn.Dropout(0.1),
            )
            self.temporal = nn.Sequential(
                *(TemporalResidualBlock(192, dilation) for dilation in (1, 2, 4, 8, 16))
            )
            self.post = nn.LayerNorm(192)
            self.pitch_head = nn.Linear(192, config.pitch_classes)
            self.chroma_head = nn.Linear(192, 12)
            minimum_octave = config.midi_min // 12
            maximum_octave = config.midi_max // 12
            self.octave_head = nn.Linear(192, maximum_octave - minimum_octave + 1)
            self.voicing_head = nn.Linear(192, 1)
            self.onset_head = nn.Linear(192, 1)
            midi = torch.arange(config.midi_min, config.midi_max + 1)
            self.register_buffer("pitch_chroma", midi % 12, persistent=False)
            self.register_buffer(
                "pitch_octave", midi // 12 - minimum_octave, persistent=False
            )
            # The residual heads start at zero, so training begins from the plain pitch head.
            nn.init.zeros_(self.chroma_head.weight)
            nn.init.zeros_(self.chroma_head.bias)
            nn.init.zeros_(self.octave_head.weight)
            nn.init.zeros_(self.octave_head.bias)

        def forward(self, features: torch.Tensor):
            encoded = self.encoder(features.unsqueeze(1).transpose(2, 3))
            encoded = encoded.permute(0, 3, 1, 2).flatten(start_dim=2)
            encoded = self.spectral_projection(encoded)
            temporal = self.temporal(encoded.transpose(1, 2)).transpose(1, 2)
            temporal = self.post(temporal)
            pitch = self.pitch_head(temporal)
            pitch = pitch + self.chroma_head(temporal)[..., self.pitch_chroma]
            pitch = pitch + self.octave_head(temporal)[..., self.pitch_octave]
            return (
                pitch,
                self.voicing_head(temporal).squeeze(-1),
                self.onset_head(temporal).squeeze(-1),
            )

    return VocalTranscriberV4()
