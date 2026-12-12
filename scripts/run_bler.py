"""BLER vs SNR sweep of the receivers on one channel condition.

Writes one CSV row per (receiver, SNR) with the Wilson interval, plus a JSON
file with everything needed to reproduce the run (versions, device, git
commit, config, timing).

Examples:
    python scripts/run_bler.py --mcs 7  --snr -6 6 1 --out results/j1_cdlc_qpsk
    python scripts/run_bler.py --mcs 13 --snr 0 14 1 --out results/j1_cdlc_16qam
    python scripts/run_bler.py --mcs 7 --snr -4 4 2 --max-blocks 512 --out results/smoke   # quick check
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

import sionna
from sionna.phy import config as sionna_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from nrxood.config import load_config, mcs_bits_and_rate  # noqa: E402
from nrxood.link import ChannelCondition, UplinkLink, train_condition  # noqa: E402
from nrxood.neural import load_checkpoint  # noqa: E402
from nrxood.stats import simulate_bler_point  # noqa: E402

CSV_FIELDS = ["receiver", "snr_db", "blocks", "block_errors", "bler", "ci_low", "ci_high"]


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    p.add_argument("--mcs", type=int, default=None, help="MCS index (default: config)")
    p.add_argument("--snr", type=float, nargs=3, metavar=("START", "STOP", "STEP"), required=True)
    p.add_argument("--channel", default=None, help="override channel model, e.g. CDL-A")
    p.add_argument("--speed", type=float, nargs=2, default=None, metavar=("MIN", "MAX"), help="km/h")
    p.add_argument("--delay-spread", type=float, default=None, help="seconds")
    p.add_argument("--dmrs", type=int, default=None, help="number of DMRS symbols")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--max-blocks", type=int, default=None, help="override config bler.max_blocks")
    p.add_argument("--min-errors", type=int, default=None, help="override config bler.min_block_errors")
    p.add_argument("--checkpoint", type=Path, default=None, help="also run R2 from this checkpoint")
    p.add_argument("--lmmse", action="store_true", help="also run R1b (LMMSE with training statistics)")
    p.add_argument("--out", required=True, help="output path without extension")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    raw = load_config(args.config)
    base = train_condition(raw)
    condition = ChannelCondition(
        channel_model=args.channel or base.channel_model,
        delay_spread_s=args.delay_spread if args.delay_spread is not None else base.delay_spread_s,
        speed_min_kmh=args.speed[0] if args.speed else base.speed_min_kmh,
        speed_max_kmh=args.speed[1] if args.speed else base.speed_max_kmh,
        num_dmrs_symbols=args.dmrs or base.num_dmrs_symbols,
    )
    start, stop, step = args.snr
    if step <= 0 or stop < start:
        raise SystemExit("--snr needs START <= STOP and STEP > 0")
    snrs = np.round(np.arange(start, stop + step / 2, step), 3).tolist()
    min_errors = args.min_errors or raw["bler"]["min_block_errors"]
    max_blocks = args.max_blocks or raw["bler"]["max_blocks"]
    max_blocks = max(max_blocks, args.batch)

    sionna_config.seed = raw["seed"]
    link = UplinkLink(raw, condition, args.mcs)
    neural_info = None
    if args.checkpoint is not None:
        model, neural_info = load_checkpoint(args.checkpoint, link.mcs_index, sionna_config.device)
        if raw["seed"] in neural_info["seeds"]:
            raise SystemExit(f"evaluation seed {raw['seed']} was used to train or select {args.checkpoint}")
        link.attach_neural(model)
    if args.lmmse:
        link.attach_lmmse(link.fit_lmmse(raw))
        sionna_config.seed = raw["seed"]
    bits, rate = mcs_bits_and_rate(link.mcs_index)
    print(f"{condition} | MCS {link.mcs_index} ({bits} bits/symb, R={rate:.3f}) | TB {link.tb_size} bits")
    print(f"device {sionna_config.device} | {min_errors} errors or {max_blocks} blocks per point")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows, timing = [], []
    with open(out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for snr in snrs:
            t0 = time.perf_counter()
            points = simulate_bler_point(link.step, snr, args.batch, min_errors, max_blocks,
                                         raw["bler"]["confidence"])
            dt = time.perf_counter() - t0
            timing.append({"snr_db": snr, "blocks": points[0].blocks, "seconds": round(dt, 2),
                           "slots_per_s": round(points[0].blocks / dt, 1)})
            for pt in sorted(points, key=lambda p: p.receiver):
                row = {"receiver": pt.receiver, "snr_db": snr, "blocks": pt.blocks,
                       "block_errors": pt.block_errors, "bler": pt.bler,
                       "ci_low": pt.ci_low, "ci_high": pt.ci_high}
                writer.writerow(row)
                rows.append(row)
            f.flush()
            summary = "  ".join(f"{p.receiver} {p.bler:.2e}" for p in sorted(points, key=lambda p: p.receiver))
            print(f"SNR {snr:6.2f} dB  {points[0].blocks:7d} blocks  {dt:7.1f} s  {summary}")
            # BLER only decreases with SNR: once every receiver went through max_blocks
            # without a single error, higher SNRs would just burn GPU time.
            if all(p.block_errors == 0 for p in points) and points[0].blocks >= max_blocks:
                print("no error left for any receiver at max_blocks, stopping the sweep")
                break

    meta = {
        "command": " ".join(sys.argv),
        "git_commit": git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "sionna": sionna.__version__,
        "device": sionna_config.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seed": raw["seed"],
        "condition": condition.__dict__,
        "mcs_index": link.mcs_index,
        "tb_size": link.tb_size,
        "neural": neural_info,
        "lmmse_statistics": raw["statistics"] if args.lmmse else None,
        "batch": args.batch,
        "min_block_errors": min_errors,
        "max_blocks": max_blocks,
        "snr_definition": "1/N0, unit TX energy per RE, normalized channel: SNR per RE per RX antenna",
        "timing": timing,
    }
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {out.with_suffix('.csv')} and {out.with_suffix('.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
