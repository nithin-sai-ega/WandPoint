"""Neural network architectures.

IMUIntentTCN
    Causal dilated temporal convolutional network over a sliding window of IMU
    features. Heads: corrected wand angular velocity (yaw/pitch rate), click
    recoil gate logit, and gesture/state logits.

FusionPointerNet
    Small MLP that combines the IMU pointer estimate with the webcam's coarse
    hand/face anchors. Heads: parallax residual (gated by vision confidence),
    drift observation and its log-variance (for a confidence-weighted drift
    observer in the engine).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn
from torch.nn import functional as F

from wandpoint.ml.features import N_FUSION_FEATURES, N_IMU_FEATURES, N_STATES


@dataclass
class TCNConfig:
    n_features: int = N_IMU_FEATURES
    channels: int = 32
    levels: int = 4
    kernel: int = 3
    n_states: int = N_STATES
    window: int = 24

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


class CausalConv1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(c_in, c_out, kernel, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel: int, dilation: int) -> None:
        super().__init__()
        self.c1 = CausalConv1d(c_in, c_out, kernel, dilation)
        self.c2 = CausalConv1d(c_out, c_out, kernel, dilation)
        self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.gelu(self.c1(x))
        y = self.c2(y)
        return F.gelu(y + self.skip(x))


class IMUIntentTCN(nn.Module):
    def __init__(self, cfg: TCNConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or TCNConfig()
        c = self.cfg
        blocks = []
        for i in range(c.levels):
            blocks.append(TCNBlock(c.n_features if i == 0 else c.channels, c.channels, c.kernel, 2 ** i))
        self.tcn = nn.Sequential(*blocks)
        self.trunk = nn.Sequential(nn.Linear(c.channels + 2, c.channels), nn.GELU())
        self.omega_head = nn.Linear(c.channels, 2)
        self.gate_head = nn.Linear(c.channels, 1)
        self.state_head = nn.Linear(c.channels, c.n_states)

    @property
    def receptive_field(self) -> int:
        return 1 + 2 * (self.cfg.kernel - 1) * (2 ** self.cfg.levels - 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """x: (B, T, F) -> omega (B, 2) [scaled rate units], gate_logit (B, 1), state_logits (B, S)."""
        h = self.tcn(x.transpose(1, 2))[:, :, -1]
        # Skip connection of the newest raw yaw/pitch rate: the net predicts a correction to it.
        raw = x[:, -1, 0:2]
        z = self.trunk(torch.cat([h, raw], dim=1))
        omega = raw + self.omega_head(z)
        return omega, self.gate_head(z), self.state_head(z)


@dataclass
class FusionConfig:
    n_features: int = N_FUSION_FEATURES
    hidden: int = 64

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


C_VIS_INDEX = 7
LOGVAR_MIN, LOGVAR_MAX = -14.0, 2.0


class FusionPointerNet(nn.Module):
    def __init__(self, cfg: FusionConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or FusionConfig()
        h = self.cfg.hidden
        self.body = nn.Sequential(
            nn.Linear(self.cfg.n_features, h), nn.SiLU(),
            nn.Linear(h, h), nn.SiLU(),
        )
        self.head = nn.Linear(h, 6)

    def forward_raw(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.head(self.body(x))
        parallax = out[:, 0:2]
        drift = out[:, 2:4]
        logvar = out[:, 4:6].clamp(LOGVAR_MIN, LOGVAR_MAX)
        return parallax, drift, logvar

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Parallax residual is multiplied by vision confidence: zero vision => pure IMU."""
        parallax, drift, logvar = self.forward_raw(x)
        c_vis = x[:, C_VIS_INDEX : C_VIS_INDEX + 1]
        return parallax * c_vis, drift, logvar
