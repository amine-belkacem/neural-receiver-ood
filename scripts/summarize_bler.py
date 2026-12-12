"""Turn BLER CSVs into the numbers quoted in the README: SNR at a target BLER and gaps.

The SNR at the target is read by linear interpolation of log10(BLER) between
the two measured points that bracket it. Its 95 % interval comes from a
parametric bootstrap: error counts are redrawn from the measured BLER of each
point. A target that the sweep does not bracket for every receiver is left out.
The receivers share the same blocks, but only their counts are stored,
so the gap interval treats them as independent.

When the neural receiver R2 is present, its gain over R1 is also given as a
fraction of the R1 - R0 gap: 0 means no better than R1, 1 means as good as R0.

It also pools the highest SNR points of each receiver, to tell a real error
floor from a curve that is still falling.

Example:
    python scripts/summarize_bler.py results/j1_cdlc_qpsk.csv results/j1_cdlc_16qam.csv \
        --out results/j1_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nrxood.stats import wilson_interval  # noqa: E402

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 2026


def snr_at_target(snr: np.ndarray, bler: np.ndarray, target: float, blocks: np.ndarray | None = None) -> float:
    """SNR of the first downward crossing of target, or NaN if it is not bracketed.

    A point without any error has no logarithm. Given the block counts, it counts
    as half an error; without them, the crossing is left undefined.
    """
    for i in range(len(snr) - 1):
        high, low = bler[i], bler[i + 1]
        if low == 0.0 and blocks is not None:
            low = 0.5 / blocks[i + 1]
        if high >= target > low and low > 0.0:
            frac = (np.log10(high) - np.log10(target)) / (np.log10(high) - np.log10(low))
            return float(snr[i] + frac * (snr[i + 1] - snr[i]))
    return float("nan")


def read_counts(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    rows: dict[str, list[tuple[float, int, int]]] = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.setdefault(r["receiver"], []).append(
                (float(r["snr_db"]), int(r["blocks"]), int(r["block_errors"]))
            )
    return {name: tuple(np.array(col) for col in zip(*sorted(v))) for name, v in rows.items()}


def gap_closed(r0_db, r1_db, r2_db):
    """Fraction of the R1 - R0 gap recovered by R2 (negative if R2 is worse than R1)."""
    return (r1_db - r2_db) / (r1_db - r0_db)


def interval(draws: np.ndarray) -> list[float]:
    return [round(float(q), 3) for q in np.nanpercentile(draws, [2.5, 97.5])]


def summarize(path: Path, targets: list[float], floor_from_db: float | None) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    counts = read_counts(path)
    redrawn = {
        name: rng.binomial(n, k / n, size=(BOOTSTRAP_DRAWS, len(n))) / n
        for name, (_, n, k) in counts.items()
    }
    out: dict = {"targets": {}}
    for target in targets:
        entry, draws = {}, {}
        for name, (snr, n, k) in counts.items():
            draws[name] = np.array([snr_at_target(snr, b, target, n) for b in redrawn[name]])
            entry[name] = {
                "snr_db": round(snr_at_target(snr, k / n, target, n), 3),
                "ci95_db": interval(draws[name]),
            }
        if any(np.isnan(e["snr_db"]) for e in entry.values()):
            continue  # this sweep does not bracket the target for every receiver
        if {"R0", "R1"} <= counts.keys():
            entry["gap_R1_minus_R0_db"] = round(entry["R1"]["snr_db"] - entry["R0"]["snr_db"], 3)
            entry["gap_ci95_db"] = interval(draws["R1"] - draws["R0"])
        if {"R0", "R1", "R2"} <= counts.keys():
            entry["gain_R2_over_R1_db"] = round(entry["R1"]["snr_db"] - entry["R2"]["snr_db"], 3)
            entry["gain_ci95_db"] = interval(draws["R1"] - draws["R2"])
            entry["gap_closed"] = round(gap_closed(*(entry[r]["snr_db"] for r in ("R0", "R1", "R2"))), 3)
            entry["gap_closed_ci95"] = interval(gap_closed(draws["R0"], draws["R1"], draws["R2"]))
        out["targets"][f"{target:g}"] = entry

    if floor_from_db is not None:
        out["pooled_high_snr"] = {"from_db": floor_from_db}
        for name, (snr, n, k) in counts.items():
            sel = snr >= floor_from_db
            if sel.any():
                errors, blocks = int(k[sel].sum()), int(n[sel].sum())
                low, high = wilson_interval(errors, blocks)
                out["pooled_high_snr"][name] = {
                    "block_errors": errors, "blocks": blocks,
                    "bler": errors / blocks, "ci95": [low, high],
                }
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv", nargs="+", type=Path)
    p.add_argument("--targets", type=float, nargs="+", default=[1e-1, 1e-2, 1e-3])
    p.add_argument("--floor-from", type=float, default=9.0, help="pool points at or above this SNR (dB)")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    result = {path.stem: summarize(path, args.targets, args.floor_from) for path in args.csv}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
