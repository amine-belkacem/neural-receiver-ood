"""Generate the Kaggle notebooks in kaggle/ from code that lives in the repository.

Why the notebooks run everything with `!python ...` instead of in the kernel:
installing sionna-no-rt upgrades NumPy on Kaggle, but the Kaggle kernel has
already imported the old NumPy at startup. Importing Sionna in that same
kernel then fails inside SciPy (first J0 run, version 1). A fresh Python
process loads the upgraded packages cleanly.

Usage:
    python scripts/make_kaggle_notebooks.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = ROOT / "kaggle"
REPO_URL = "https://github.com/amine-belkacem/neural-receiver-ood.git"
SIONNA_PIN = "sionna-no-rt==2.2.0"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.splitlines(keepends=True)}


def notebook(cells: list[dict]) -> dict:
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i}"
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
        "cells": cells,
    }


def j0() -> dict:
    script = (KAGGLE / "j0_env_check.py").read_text(encoding="utf-8")
    return notebook([
        md("# neural-receiver-ood - J0: environment check\n\n"
           "Settings: **Accelerator GPU**, **Internet On**, then **Save Version -> Save & Run All**.\n\n"
           "Output: `/kaggle/working/j0_env.json` -> `results/j0_env.json` in the repository.\n\n"
           f"Source: `kaggle/j0_env_check.py` in {REPO_URL[:-4]}\n"),
        code(f"# Sionna 2.x uses PyTorch; tutorials written for 0.x/1.x (TensorFlow) do not apply.\n"
             f"!pip install -q {SIONNA_PIN}\n"),
        code("%%writefile j0_env_check.py\n" + script),
        code("# Fresh process: the kernel still holds the NumPy that was loaded before pip ran.\n"
             "!python j0_env_check.py\n"),
    ])


J1_RUNS = [
    # (name, MCS, SNR start, stop, step)
    ("j1_cdlc_qpsk", 7, -6.0, 6.0, 0.5),
    ("j1_cdlc_16qam", 13, 0.0, 14.0, 0.5),
]
J1_MAX_BLOCKS = 100_000


def j1() -> dict:
    runs = "\n".join(
        f"!python scripts/run_bler.py --mcs {mcs} --snr {a} {b} {s} --batch 512 "
        f"--max-blocks {J1_MAX_BLOCKS} --out /kaggle/working/results/{name}"
        for name, mcs, a, b, s in J1_RUNS
    )
    csvs = " ".join(f"/kaggle/working/results/{name}.csv" for name, *_ in J1_RUNS)
    return notebook([
        md("# neural-receiver-ood - J1: classical receivers on CDL-C\n\n"
           "R0 (perfect CSI + LMMSE) and R1 (LS + linear interpolation + LMMSE) on the training "
           "condition: CDL-C, 100 ns, 0-30 km/h, 1 DMRS symbol, QPSK (MCS 7) and 16-QAM (MCS 13).\n\n"
           f"Stopping rule: 100 block errors per receiver or {J1_MAX_BLOCKS:,} blocks per SNR point.\n\n"
           "Settings: **Accelerator GPU**, **Internet On**, then **Save Version -> Save & Run All**.\n\n"
           "Outputs in `/kaggle/working/results/` (CSV + JSON per run) and `/kaggle/working/figures/`.\n"),
        code(f"!git clone -q {REPO_URL}\n"
             "%cd neural-receiver-ood\n"
             "!git log --oneline -1\n"
             "!pip install -q -e '.[test]'\n"),
        code("# Unit tests first: no point burning GPU hours on a broken install.\n"
             "!python -m pytest -q\n"),
        code(runs + "\n"),
        code(f"!python scripts/plot_bler.py {csvs} --labels QPSK 16-QAM "
             "--title 'CDL-C, 100 ns, 0-30 km/h, 1 DMRS (seen condition)' "
             "--out /kaggle/working/figures/j1_bler_cdlc.png\n"),
    ])


def main() -> int:
    for name, nb in (("j0_env_check", j0()), ("j1_classical_cdlc", j1())):
        path = KAGGLE / f"{name}.ipynb"
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
