from __future__ import annotations

from app.infrastructure.vocal_model.config import TrainingConfig


def build_vocal_model(config: TrainingConfig):
    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError("PyTorch is required; install the project with .[train]") from exc

    class VocalTranscriberV1(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 16, kernel_size=3, padding=1),
                nn.BatchNorm2d(16),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(2, 1)),
                nn.Conv2d(16, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(2, 1)),
            )
            spectral_features = 32 * (config.n_mels // 4)
            self.spectral_projection = nn.Sequential(
                nn.Linear(spectral_features, 128),
                nn.GELU(),
                nn.LayerNorm(128),
            )
            self.temporal = nn.GRU(
                input_size=128,
                hidden_size=64,
                num_layers=1,
                batch_first=True,
                bidirectional=True,
            )
            self.pitch_head = nn.Linear(128, config.pitch_classes)
            self.voicing_head = nn.Linear(128, 1)
            self.onset_head = nn.Linear(128, 1)

        def forward(self, features: torch.Tensor):
            encoded = self.encoder(features.unsqueeze(1).transpose(2, 3))
            encoded = encoded.permute(0, 3, 1, 2).flatten(start_dim=2)
            encoded = self.spectral_projection(encoded)
            temporal, _ = self.temporal(encoded)
            return (
                self.pitch_head(temporal),
                self.voicing_head(temporal).squeeze(-1),
                self.onset_head(temporal).squeeze(-1),
            )

    class VocalTranscriberV2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder = nn.Sequential(
                nn.Conv2d(1, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(2, 1)),
                nn.Conv2d(32, 64, kernel_size=3, padding=1),
                nn.BatchNorm2d(64),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(2, 1)),
                nn.Conv2d(64, 96, kernel_size=3, padding=1),
                nn.BatchNorm2d(96),
                nn.GELU(),
                nn.MaxPool2d(kernel_size=(2, 1)),
            )
            spectral_features = 96 * (config.n_mels // 8)
            self.spectral_projection = nn.Sequential(
                nn.Linear(spectral_features, 256),
                nn.GELU(),
                nn.LayerNorm(256),
                nn.Dropout(0.15),
            )
            self.temporal = nn.GRU(
                input_size=256,
                hidden_size=128,
                num_layers=2,
                batch_first=True,
                bidirectional=True,
                dropout=0.15,
            )
            self.post = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.15))
            self.pitch_head = nn.Linear(256, config.pitch_classes)
            self.voicing_head = nn.Linear(256, 1)
            self.onset_head = nn.Linear(256, 1)

        def forward(self, features: torch.Tensor):
            encoded = self.encoder(features.unsqueeze(1).transpose(2, 3))
            encoded = encoded.permute(0, 3, 1, 2).flatten(start_dim=2)
            encoded = self.spectral_projection(encoded)
            temporal, _ = self.temporal(encoded)
            temporal = self.post(temporal)
            return (
                self.pitch_head(temporal),
                self.voicing_head(temporal).squeeze(-1),
                self.onset_head(temporal).squeeze(-1),
            )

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

    class VocalTranscriberV3(nn.Module):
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
            self.voicing_head = nn.Linear(192, 1)
            self.onset_head = nn.Linear(192, 1)

        def forward(self, features: torch.Tensor):
            encoded = self.encoder(features.unsqueeze(1).transpose(2, 3))
            encoded = encoded.permute(0, 3, 1, 2).flatten(start_dim=2)
            encoded = self.spectral_projection(encoded)
            temporal = self.temporal(encoded.transpose(1, 2)).transpose(1, 2)
            temporal = self.post(temporal)
            return (
                self.pitch_head(temporal),
                self.voicing_head(temporal).squeeze(-1),
                self.onset_head(temporal).squeeze(-1),
            )

    class VocalTranscriberV4(nn.Module):
        """V3 backbone with explicit chroma and octave residual pitch heads."""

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
            # A V3 checkpoint can initialize V4 without changing its initial output.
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

    if config.model_version == "v4":
        return VocalTranscriberV4()
    if config.model_version == "v3":
        return VocalTranscriberV3()
    if config.model_version == "v2":
        return VocalTranscriberV2()
    return VocalTranscriberV1()
