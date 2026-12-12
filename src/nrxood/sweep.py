"""Conditions of the generalization map and the SNR sweep run on each of them."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from dataclasses import replace

from .link import ChannelCondition
from .stats import BlerPoint

AXES = ("channel_model", "speed_kmh", "delay_spread_ns", "num_dmrs_symbols")


def move(base: ChannelCondition, axis: str, value) -> ChannelCondition:
    """The base condition with a single axis changed."""
    if axis == "channel_model":
        return replace(base, channel_model=value)
    if axis == "speed_kmh":
        return replace(base, speed_min_kmh=float(value), speed_max_kmh=float(value))
    if axis == "delay_spread_ns":
        return replace(base, delay_spread_s=round(value * 1e-9, 12))
    if axis == "num_dmrs_symbols":
        return replace(base, num_dmrs_symbols=int(value))
    raise ValueError(f"unknown axis {axis!r}, expected one of {AXES}")


def map_conditions(base: ChannelCondition, axes: dict) -> dict[ChannelCondition, list[tuple[str, object]]]:
    """Distinct conditions, each with the (axis, value) points it stands for.

    The training condition belongs to several axes and is measured once.
    """
    conditions: dict[ChannelCondition, list[tuple[str, object]]] = {}
    for axis, values in axes.items():
        for value in values:
            conditions.setdefault(move(base, axis, value), []).append((axis, value))
    return conditions


def sweep(measure: Callable[[float], list[BlerPoint]], start: float, stop: float, step: float,
          stop_below: float) -> Iterator[list[BlerPoint]]:
    """Measure increasing SNRs until every receiver is below stop_below, then the last SNR.

    The last SNR is always measured: a receiver outside its domain may get worse
    again at high SNR, and stopping early would hide it.
    """
    count = round((stop - start) / step)
    for i in range(count):
        points = measure(round(start + i * step, 3))
        yield points
        if all(p.bler < stop_below for p in points):
            break
    yield measure(stop)
