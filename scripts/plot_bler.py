"""BLER vs SNR figure from one or more result CSVs written by run_bler.py.

Points are plotted exactly as measured (no smoothing), with their Wilson
interval as error bars. Points with zero errors cannot be drawn on a log
axis; their upper confidence bound is drawn as a downward triangle instead,
so that "no error seen in N blocks" stays visible and honest.

Example:
    python scripts/plot_bler.py results/j1_cdlc_qpsk.csv results/j1_cdlc_16qam.csv \
        --labels QPSK 16-QAM --out figures/j1_bler_cdlc.png
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Project palette: blue and orange only as a last resort. R0 is the genie bound -> grey.
RECEIVER_STYLE = {
    "R0": {"color": "#8a8986", "label": "R0 perfect CSI + LMMSE (bound)", "ls": "--"},
    "R1": {"color": "#1baf7a", "label": "R1 LS + LMMSE", "ls": "-"},
    "R2": {"color": "#6250d6", "label": "R2 neural receiver", "ls": "-"},
}
DATASET_MARKERS = ["o", "s", "^", "D"]


def read_csv(path: Path) -> dict[str, list[dict]]:
    by_receiver = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_receiver[row["receiver"]].append({k: float(v) if k != "receiver" else v for k, v in row.items()})
    for rows in by_receiver.values():
        rows.sort(key=lambda r: r["snr_db"])
    return by_receiver


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv", nargs="+", type=Path)
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--title", default=None)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    labels = args.labels or [c.stem for c in args.csv]
    if len(labels) != len(args.csv):
        raise SystemExit("--labels needs one label per CSV")

    fig, ax = plt.subplots(figsize=(7.0, 5.2))
    for i, (path, dataset) in enumerate(zip(args.csv, labels)):
        marker = DATASET_MARKERS[i % len(DATASET_MARKERS)]
        for receiver, rows in sorted(read_csv(path).items()):
            style = RECEIVER_STYLE.get(receiver, {"color": "#008300", "label": receiver, "ls": "-"})
            seen = [r for r in rows if r["block_errors"] > 0]
            unseen = [r for r in rows if r["block_errors"] == 0]
            if seen:
                x = [r["snr_db"] for r in seen]
                y = [r["bler"] for r in seen]
                # CSVs written before the Wilson rounding fix can hold ci_high = 1 - 1e-16 at BLER 1.
                yerr = [[max(0.0, r["bler"] - r["ci_low"]) for r in seen],
                        [max(0.0, r["ci_high"] - r["bler"]) for r in seen]]
                ax.errorbar(x, y, yerr=yerr, color=style["color"], ls=style["ls"], marker=marker,
                            ms=5, capsize=2, lw=1.4, label=f"{style['label']}, {dataset}")
            if unseen:
                ax.plot([r["snr_db"] for r in unseen], [r["ci_high"] for r in unseen],
                        ls="none", marker="v", color=style["color"], ms=5, alpha=0.7)

    ax.set_yscale("log")
    ax.set_xlabel("SNR per RE per RX antenna (dB)")
    ax.set_ylabel("Block error rate (TB)")
    ax.grid(True, which="both", alpha=0.3)
    ax.set_title(args.title or "BLER vs SNR")
    ax.plot([], [], ls="none", marker="v", color="#8a8986", label="0 errors: 95 % upper bound")
    # Below the axes: inside, it hid measured points whatever the corner.
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
