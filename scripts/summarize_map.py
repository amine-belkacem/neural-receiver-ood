"""Summarize the generalization map: SNR at 10 % BLER, gains of R2, and the verdicts.

The verdict rules were written in docs/decisions.md before any unseen condition
was measured. Interpolation and bootstrap are those of summarize_bler.py. The
bootstrap draws the receivers independently although they share the same blocks.

Example:
    python scripts/summarize_map.py results/j3_map_qpsk.csv results/j3_map_16qam.csv \\
        --out results/j3_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_map import condition_key  # noqa: E402
from summarize_bler import BOOTSTRAP_DRAWS, BOOTSTRAP_SEED, interval, snr_at_target  # noqa: E402

from nrxood.config import load_config  # noqa: E402
from nrxood.link import train_condition  # noqa: E402
from nrxood.sweep import map_conditions  # noqa: E402

TARGET = 0.1
REFERENCES = ("R1", "R1b")


def verdict(r2_reaches: bool, reference_reaches: bool, gain_ci: list[float] | None) -> str:
    if not r2_reaches:
        return "collapse" if reference_reaches else "neither works"
    if not reference_reaches:
        return "only R2 works"
    if gain_ci[0] > 0.0:
        return "keeps its advantage"
    if gain_ci[1] < 0.0:
        return "worse"
    return "no clear difference"


def summarize_condition(counts: dict[str, list[tuple[float, int, int]]], rng: np.random.Generator) -> dict:
    """counts: receiver -> [(SNR, blocks, block errors)]."""
    receivers, draws = {}, {}
    for name, points in sorted(counts.items()):
        snr, n, k = (np.array(c) for c in zip(*sorted(points)))
        bler = k / n
        if bler[0] < TARGET:
            raise ValueError(f"{name} is already below {TARGET:.0%} BLER at {snr[0]} dB: start the sweep lower")
        reached = snr_at_target(snr, bler, TARGET, n)
        entry = {"snr_db": None, "ci95_db": None, "bler_at_last_snr": float(bler[-1]), "last_snr_db": float(snr[-1])}
        if not np.isnan(reached):
            redrawn = rng.binomial(n, bler, size=(BOOTSTRAP_DRAWS, len(n))) / n
            draws[name] = np.array([snr_at_target(snr, b, TARGET, n) for b in redrawn])
            entry.update(snr_db=round(reached, 3), ci95_db=interval(draws[name]))
        receivers[name] = entry

    out = {"receivers": receivers, "R2_against": {}}
    for ref in REFERENCES:
        gain = gain_ci = None
        if "R2" in draws and ref in draws:
            gain = round(receivers[ref]["snr_db"] - receivers["R2"]["snr_db"], 3)
            gain_ci = interval(draws[ref] - draws["R2"])
        out["R2_against"][ref] = {"gain_db": gain, "ci95_db": gain_ci,
                                  "verdict": verdict("R2" in draws, ref in draws, gain_ci)}
    return out


def summarize(path: Path, places: dict[tuple, list[tuple[str, object]]]) -> list[dict]:
    conditions: dict[tuple, dict] = {}
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            point = (float(r["snr_db"]), int(r["blocks"]), int(r["block_errors"]))
            conditions.setdefault(condition_key(r), {}).setdefault(r["receiver"], []).append(point)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    return [{"points": [list(p) for p in places[key]], **summarize_condition(counts, rng)}
            for key, counts in conditions.items()]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    axes = yaml.safe_load((ROOT / "configs" / "j3_map.yaml").read_text(encoding="utf-8"))["axes"]
    base = train_condition(load_config(ROOT / "configs" / "base.yaml"))
    places = {condition_key(c.__dict__): pts for c, pts in map_conditions(base, axes).items()}
    result = {path.stem: summarize(path, places) for path in args.csv}
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    for name, conditions in result.items():
        print(f"\n{name}: SNR (dB) at {TARGET:.0%} BLER, then gain of R2")
        for c in conditions:
            snrs = "  ".join(f"{r} {e['snr_db'] if e['snr_db'] is not None else 'never':>6}"
                             for r, e in c["receivers"].items())
            gains = "  ".join(f"vs {ref}: {g['gain_db']} {g['ci95_db']} {g['verdict']}"
                              for ref, g in c["R2_against"].items())
            print(f"{', '.join(f'{a}={v}' for a, v in c['points'])}\n    {snrs}\n    {gains}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
