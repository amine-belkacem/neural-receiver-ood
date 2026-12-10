"""R2: the neural receiver.

It replaces channel estimation, equalization and demapping by one convolutional
network. The network reads the received resource grid and returns one LLR per
coded bit; the LDPC decoder behind it is the one R0 and R1 use.

It gets the same information as R1 and nothing more: the received grid, the
DMRS sequence and the noise variance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from torch import nn

KERNEL = 3


def input_channels(num_rx_ant: int) -> int:
    # y (re, im) and y * conj(pilot) (re, im) per antenna, pilot (re, im), noise level.
    return 4 * num_rx_ant + 3


class SeparableConv(nn.Sequential):
    """Depthwise then pointwise convolution, same output size."""

    def __init__(self, channels: int, dilation: tuple[int, int]):
        padding = tuple(d * (KERNEL // 2) for d in dilation)
        super().__init__(
            nn.Conv2d(channels, channels, KERNEL, padding=padding, dilation=dilation,
                      groups=channels, bias=False),
            nn.Conv2d(channels, channels, 1, bias=False),
        )


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: tuple[int, int]):
        super().__init__()
        self.body = nn.Sequential(
            nn.BatchNorm2d(channels), nn.ReLU(), SeparableConv(channels, dilation),
            nn.BatchNorm2d(channels), nn.ReLU(), SeparableConv(channels, dilation),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


class NeuralReceiver(nn.Module):
    """Received grid -> LLRs, for every resource element of the slot."""

    def __init__(self, num_rx_ant: int, bits_per_symbol: int, channels: int,
                 dilations: Sequence[Sequence[int]]):
        super().__init__()
        self.hparams = {
            "num_rx_ant": num_rx_ant,
            "bits_per_symbol": bits_per_symbol,
            "channels": channels,
            "dilations": [list(d) for d in dilations],
        }
        self.stem = nn.Conv2d(input_channels(num_rx_ant), channels, KERNEL, padding=KERNEL // 2)
        self.blocks = nn.Sequential(*(ResidualBlock(channels, tuple(d)) for d in dilations))
        self.head = nn.Sequential(nn.BatchNorm2d(channels), nn.ReLU(),
                                  nn.Conv2d(channels, bits_per_symbol, 1))

    @staticmethod
    def features(y: torch.Tensor, pilots: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        """y: complex [batch, rx_ant, symbols, subcarriers]; pilots: complex [symbols, subcarriers],
        zero outside the DMRS; no: noise variance, scalar or [batch]."""
        batch, _, symbols, subcarriers = y.shape
        # LS estimate up to a constant, only where a pilot was sent. No interpolation:
        # spreading it over the grid is the network's job.
        ls = y * pilots.conj()
        pilot_maps = torch.stack([pilots.real, pilots.imag]).expand(batch, -1, -1, -1)
        noise = torch.log10(no).reshape(-1, 1, 1, 1).expand(batch, 1, symbols, subcarriers)
        return torch.cat([y.real, y.imag, ls.real, ls.imag, pilot_maps, noise], dim=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """[batch, features, symbols, subcarriers] -> LLRs [batch, bits, symbols, subcarriers]."""
        return self.head(self.blocks(self.stem(features)))


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_checkpoint(path: str | Path, model: NeuralReceiver, mcs_index: int, info: dict) -> None:
    torch.save({"hparams": model.hparams, "mcs_index": mcs_index, "info": info,
                "state_dict": model.state_dict()}, path)


def load_checkpoint(path: str | Path, mcs_index: int, device: str) -> tuple[NeuralReceiver, dict]:
    data = torch.load(path, map_location=device, weights_only=True)
    if data["mcs_index"] != mcs_index:
        raise ValueError(f"{path} was trained for MCS {data['mcs_index']}, not MCS {mcs_index}")
    model = NeuralReceiver(**data["hparams"]).to(device)
    model.load_state_dict(data["state_dict"])
    return model.eval(), data["info"]
