"""Figures of the generalization map, from the JSON written by summarize_map.py.

  <out>_snr.png   SNR needed for 10 % BLER, per receiver, along each axis
  <out>_gain.png  gain of R2 over R1 and R1b in every condition

A receiver that never reaches 10 % BLER is drawn on a separate line at the top,
not dropped.

Example:
    python scripts/plot_map.py results/j3_summary.json --labels QPSK 16-QAM --out figures/j3_map
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402

AXIS_LABELS = {"channel_model": "Channel model", "speed_kmh": "Speed (km/h)",
               "delay_spread_ns": "Delay spread (ns)", "num_dmrs_symbols": "DMRS symbols"}
SEEN = {"channel_model": "CDL-C", "speed_kmh": None, "delay_spread_ns": 100, "num_dmrs_symbols": 1}
STYLE = {
    "R0": {"color": "#8a8986", "label": "R0 perfect CSI (bound)", "ls": "--", "marker": "o"},
    "R1": {"color": "#1baf7a", "label": "R1 LS + LMMSE", "ls": "-", "marker": "s"},
    "R1b": {"color": "#e87ba4", "label": "R1b LMMSE, training statistics", "ls": "-", "marker": "^"},
    "R2": {"color": "#6250d6", "label": "R2 neural receiver", "ls": "-", "marker": "D"},
}
# Cells without a gain: the verdict decides the background.
VERDICT_COLORS = {"collapse": "#f3c4d6", "only R2 works": "#bfe8d8", "neither works": "#e4e3e0"}
NEVER_DB = 13.5   # drawn above the 12 dB end of the sweep


def by_axis(conditions: list[dict]) -> dict[str, list[tuple[object, dict]]]:
    axes: dict[str, list] = {}
    for c in conditions:
        for axis, value in c["points"]:
            axes.setdefault(axis, []).append((value, c))
    return {a: sorted(axes[a], key=lambda vc: vc[0]) for a in AXIS_LABELS if a in axes}


def plot_snr(data: dict[str, list[dict]], labels: list[str], out: Path) -> None:
    axes_names = list(by_axis(next(iter(data.values()))))
    fig, grid = plt.subplots(len(data), len(axes_names), figsize=(3.2 * len(axes_names), 3.3 * len(data) + 0.6),
                             sharey="row", squeeze=False)
    for row, (conditions, label) in enumerate(zip(data.values(), labels)):
        for col, (axis, points) in enumerate(by_axis(conditions).items()):
            ax = grid[row][col]
            x = np.arange(len(points))
            for i, (name, style) in enumerate(STYLE.items()):
                entries = [c["receivers"][name] for _, c in points]
                y = np.array([np.nan if e["snr_db"] is None else e["snr_db"] for e in entries])
                err = np.array([[0.0, 0.0] if e["snr_db"] is None else
                                [max(0.0, e["snr_db"] - e["ci95_db"][0]), max(0.0, e["ci95_db"][1] - e["snr_db"])]
                                for e in entries]).T
                # Channel models have no order, so their points are not joined.
                ls = "none" if axis == "channel_model" else style["ls"]
                ax.errorbar(x, y, yerr=err, color=style["color"], ls=ls, marker=style["marker"], ms=5,
                            capsize=2, lw=1.4, label=style["label"])
                never = np.isnan(y)
                ax.plot(x[never] + (i - 1.5) * 0.14, np.full(never.sum(), NEVER_DB), ls="none", marker="x",
                        color=style["color"], ms=7, mew=2)
            ax.axhline(12.0, color="#8a8986", lw=0.8, ls=":")
            ax.set_xticks(x, [f"{v}\n(seen)" if v == SEEN[axis] else str(v) for v, _ in points])
            ax.set_ylim(top=NEVER_DB + 0.8)
            ax.grid(True, alpha=0.3)
            if row == len(data) - 1:
                ax.set_xlabel(AXIS_LABELS[axis])
            if col == 0:
                ax.set_ylabel(f"{label}\nSNR at 10 % BLER (dB)")
    handles, names = grid[0][0].get_legend_handles_labels()
    handles.append(plt.Line2D([], [], ls="none", marker="x", color="#8a8986", ms=7, mew=2))
    names.append("never reaches 10 % up to 12 dB")
    fig.legend(handles, names, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.5 / fig.get_figheight(), 1, 1))
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def plot_gain(data: dict[str, list[dict]], labels: list[str], out: Path) -> None:
    references = ("R1", "R1b")
    rows = [(axis, value) for axis, points in by_axis(next(iter(data.values()))).items() for value, _ in points]
    gains, texts = np.full((len(rows), 2 * len(data)), np.nan), {}
    for m, conditions in enumerate(data.values()):
        cells = {(axis, value): c for axis, points in by_axis(conditions).items() for value, c in points}
        for i, place in enumerate(rows):
            for j, ref in enumerate(references):
                if place not in cells:
                    continue
                g = cells[place]["R2_against"][ref]
                if g["gain_db"] is None:
                    texts[i, 2 * m + j] = g["verdict"]
                else:
                    gains[i, 2 * m + j] = g["gain_db"]
                    low, high = g["ci95_db"]
                    texts[i, 2 * m + j] = f"{g['gain_db']:+.2f}  [{low:+.2f}, {high:+.2f}]"
    limit = max(0.5, np.nanmax(np.abs(gains))) if np.isfinite(gains).any() else 1.0
    cmap = LinearSegmentedColormap.from_list("loss_gain", ["#e87ba4", "#ffffff", "#1baf7a"])
    cmap.set_bad("#e4e3e0")
    fig, ax = plt.subplots(figsize=(2.4 * gains.shape[1] + 2.4, 0.36 * len(rows) + 1.5))
    image = ax.imshow(gains, cmap=cmap, norm=TwoSlopeNorm(0.0, -limit, limit), aspect="auto")
    for (i, j), text in texts.items():
        if text in VERDICT_COLORS:
            ax.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, color=VERDICT_COLORS[text], zorder=2))
        ax.text(j, i, text, ha="center", va="center", fontsize=8, color="#222222", zorder=3)
    ax.set_xticks(range(gains.shape[1]), [f"{label}\nR2 vs {ref}" for label in labels for ref in references])
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(rows)), [f"{AXIS_LABELS[a]}: {v}" + (" (seen)" if v == SEEN[a] else "") for a, v in rows])
    for i in range(1, len(rows)):
        if rows[i][0] != rows[i - 1][0]:
            ax.axhline(i - 0.5, color="#222222", lw=1.0)
    fig.colorbar(image, ax=ax, label="Gain of R2 at 10 % BLER (dB)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    print(f"wrote {out}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("summary", type=Path)
    p.add_argument("--labels", nargs="+", default=None)
    p.add_argument("--out", type=Path, required=True, help="output prefix")
    args = p.parse_args()
    data = json.loads(args.summary.read_text(encoding="utf-8"))
    labels = args.labels or list(data)
    if len(labels) != len(data):
        raise SystemExit("--labels needs one label per result file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plot_snr(data, labels, args.out.with_name(args.out.name + "_snr.png"))
    plot_gain(data, labels, args.out.with_name(args.out.name + "_gain.png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
