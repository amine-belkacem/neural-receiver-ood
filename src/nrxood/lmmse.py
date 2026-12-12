"""LMMSE channel estimation with a covariance learned on one channel condition (R1b).

The estimator is the linear one with the smallest mean squared error for the
channel statistics it was given:

    h_hat = R_hp (R_pp + N0 / |p|^2 I)^-1 h_ls

h_ls holds the least-squares estimates at the pilots of all receive antennas,
R_hp the covariance between the full grid and the pilots, R_pp the covariance
between pilots. Time, frequency and antennas are treated jointly, without
assuming that the covariance is separable.

On another channel the matrices are wrong and the estimator does not know it,
which is exactly what R1b is there to show.
"""

from __future__ import annotations

from collections.abc import Iterable

import torch


class WienerChannelEstimator:
    """Drop-in channel estimator for Sionna's PUSCHReceiver, one transmit antenna."""

    def __init__(self, pilots: torch.Tensor, num_rx_ant: int, channels: Iterable[torch.Tensor]):
        """pilots: complex [symbols, subcarriers], zero outside the DMRS.
        channels: batches of true channels [batch, rx_ant, symbols, subcarriers]."""
        self.pilots = pilots
        self.grid_shape = (num_rx_ant, *pilots.shape)
        in_one_grid = torch.nonzero(pilots.flatten()).squeeze(-1)
        offsets = torch.arange(num_rx_ant, device=pilots.device)[:, None] * pilots.numel()
        self.index = (in_one_grid + offsets).flatten()
        self.pilot_values = pilots.flatten()[in_one_grid].repeat(num_rx_ant)

        size = num_rx_ant * pilots.numel()
        cov = torch.zeros(size, len(self.index), dtype=torch.complex128, device=pilots.device)
        power = torch.zeros(size, dtype=torch.float64, device=pilots.device)
        self.num_slots = 0
        for h in channels:
            h = h.reshape(len(h), size).to(torch.complex128)
            cov += h.T @ h[:, self.index].conj()
            power += h.abs().square().sum(0)
            self.num_slots += len(h)
        self.cov_grid_pilots = cov / self.num_slots
        self.power = power / self.num_slots
        self._cache: tuple[float, torch.Tensor, torch.Tensor] | None = None

    def filter(self, no: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Interpolation matrix [grid, pilots] and error variance [grid] for one N0."""
        if self._cache is None or self._cache[0] != no:
            noise = torch.diag(no / self.pilot_values.abs().square()).to(torch.complex128)
            cov_pilots = self.cov_grid_pilots[self.index]
            # Solve W (R_pp + noise) = R_hp; the matrix is Hermitian, so transpose-conjugate it.
            w = torch.linalg.solve(cov_pilots + noise, self.cov_grid_pilots.mH).mH
            err = self.power - (w * self.cov_grid_pilots.conj()).sum(-1).real
            self._cache = (no, w.to(torch.complex64), err.clamp_min(0.0).float())
        return self._cache[1], self._cache[2]

    def __call__(self, y: torch.Tensor, no: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """y: [batch, 1, rx_ant, symbols, subcarriers], no: one noise variance for the batch."""
        if torch.as_tensor(no).numel() != 1:
            raise ValueError("this estimator needs one noise variance for the whole batch")
        w, err = self.filter(float(no))
        h_ls = y.flatten(1)[:, self.index] / self.pilot_values
        ant, symbols, subcarriers = self.grid_shape
        shape = (len(y), 1, ant, 1, 1, symbols, subcarriers)
        return (h_ls @ w.T).reshape(shape), err.reshape(1, 1, ant, 1, 1, symbols, subcarriers).expand(shape)
