"""Block error rate estimation with confidence intervals.

I use the Wilson score interval rather than the usual p +/- z*sqrt(p(1-p)/n):
at low BLER there are only a few errors per point, and the normal interval
then goes below zero or collapses to a single value when no error is seen.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Mapping

from scipy.stats import norm


def wilson_interval(errors: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion errors/trials."""
    if trials <= 0:
        raise ValueError(f"trials must be > 0, got {trials}")
    if not 0 <= errors <= trials:
        raise ValueError(f"errors must be in [0, trials], got {errors}/{trials}")
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")

    z = norm.ppf(0.5 + confidence / 2.0)
    p = errors / trials
    z2_n = z * z / trials
    denom = 1.0 + z2_n
    center = (p + z2_n / 2.0) / denom
    half = z * math.sqrt(p * (1.0 - p) / trials + z2_n / (4.0 * trials)) / denom
    # Both bounds are exact at the extremes; rounding must not push them past the estimate.
    low = 0.0 if errors == 0 else float(max(0.0, center - half))
    high = 1.0 if errors == trials else float(min(1.0, center + half))
    return low, high


@dataclass
class BlerPoint:
    receiver: str
    snr_db: float
    blocks: int
    block_errors: int
    ci_low: float
    ci_high: float

    @property
    def bler(self) -> float:
        return self.block_errors / self.blocks


def simulate_bler_point(
    step: Callable[[int, float], Mapping[str, int]],
    snr_db: float,
    batch_size: int,
    min_block_errors: int,
    max_blocks: int,
    confidence: float = 0.95,
) -> list[BlerPoint]:
    """Run batches until every receiver has min_block_errors, or max_blocks is reached.

    step(batch_size, snr_db) simulates one batch and returns, per receiver, the
    number of erroneous blocks. All receivers see the same transmitted blocks
    and the same channel realizations, so their BLER are paired: a difference
    between them is not channel luck.
    """
    if batch_size < 1 or max_blocks < batch_size:
        raise ValueError(f"need 1 <= batch_size <= max_blocks, got {batch_size}, {max_blocks}")

    errors: dict[str, int] = {}
    blocks = 0
    while blocks < max_blocks:
        result = step(batch_size, snr_db)
        for name, count in result.items():
            errors[name] = errors.get(name, 0) + int(count)
        blocks += batch_size
        if errors and min(errors.values()) >= min_block_errors:
            break

    points = []
    for name, err in errors.items():
        low, high = wilson_interval(err, blocks, confidence)
        points.append(BlerPoint(name, snr_db, blocks, err, low, high))
    return points
