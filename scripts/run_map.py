"""Generalization map (J3): BLER sweeps of R0, R1, R1b and R2 on every condition of j3_map.yaml.

Everything goes to one CSV, written as the run goes. Started again with the same
--out, the script keeps the finished conditions and runs the missing ones. Each condition starts from the
evaluation seed, so its numbers do not depend on what ran before it.

Examples:
    python scripts/run_map.py --mcs 7 --checkpoint checkpoints/r2_qpsk.pt --out results/j3_map_qpsk
    python scripts/run_map.py --mcs 7 --checkpoint checkpoints/r2_qpsk.pt --out results/smoke \\
        --axes speed_kmh --max-blocks 128 --batch 64 --statistics-slots 1024   # quick check
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from pathlib import Path

import sionna
import torch
import yaml
from sionna.phy import config as sionna_config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_bler import git_commit  # noqa: E402

from nrxood.config import load_config  # noqa: E402
from nrxood.link import UplinkLink, train_condition  # noqa: E402
from nrxood.neural import load_checkpoint  # noqa: E402
from nrxood.stats import simulate_bler_point  # noqa: E402
from nrxood.sweep import map_conditions, sweep  # noqa: E402

CONDITION_FIELDS = ["channel_model", "delay_spread_s", "speed_min_kmh", "speed_max_kmh", "num_dmrs_symbols"]
CSV_FIELDS = CONDITION_FIELDS + ["receiver", "snr_db", "blocks", "block_errors", "bler", "ci_low", "ci_high"]


def condition_key(values: dict) -> tuple:
    return (values["channel_model"], *(float(values[f]) for f in CONDITION_FIELDS[1:]))


def keep_finished(path: Path, last_snr: float) -> tuple[list[dict], set[tuple]]:
    """Rows of the conditions that reached their last SNR; rows of interrupted ones are dropped."""
    if not path.is_file():
        return [], set()
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    done = {condition_key(r) for r in rows if float(r["snr_db"]) == last_snr}
    return [r for r in rows if condition_key(r) in done], done


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    p.add_argument("--map", default=str(ROOT / "configs" / "j3_map.yaml"))
    p.add_argument("--mcs", type=int, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--axes", nargs="+", default=None, help="only these axes")
    p.add_argument("--batch", type=int, default=None)
    p.add_argument("--max-blocks", type=int, default=None)
    p.add_argument("--statistics-slots", type=int, default=None, help="override config statistics.slots")
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    args = p.parse_args()

    raw = load_config(args.config)
    plan = yaml.safe_load(Path(args.map).read_text(encoding="utf-8"))
    axes = {a: plan["axes"][a] for a in (args.axes or plan["axes"])}
    cfg = plan["sweep"]
    start, stop = cfg["snr_start_db"][args.mcs], cfg["snr_stop_db"]
    batch, max_blocks = args.batch or cfg["batch_size"], args.max_blocks or cfg["max_blocks"]
    min_errors, confidence = raw["bler"]["min_block_errors"], raw["bler"]["confidence"]

    model, neural_info = load_checkpoint(args.checkpoint, args.mcs, sionna_config.device)
    if raw["seed"] in neural_info["seeds"]:
        raise SystemExit(f"evaluation seed {raw['seed']} was used to train or select {args.checkpoint}")

    out_csv = args.out.with_suffix(".csv")
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows, done = keep_finished(out_csv, stop)
    conditions = map_conditions(train_condition(raw), axes)
    print(f"MCS {args.mcs} | {len(conditions)} conditions, {len(done)} already done | {sionna_config.device}", flush=True)

    estimators, minutes, t_start = {}, {}, time.perf_counter()
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
        f.flush()
        for condition, places in conditions.items():
            if condition_key(condition.__dict__) in done:
                continue
            t0 = time.perf_counter()
            link = UplinkLink(raw, condition, args.mcs)
            n_dmrs = condition.num_dmrs_symbols
            if n_dmrs not in estimators:
                estimators[n_dmrs] = link.fit_lmmse(raw, args.statistics_slots)
            link.attach_lmmse(estimators[n_dmrs])
            link.attach_neural(model)
            sionna_config.seed = raw["seed"]
            print("== " + ", ".join(f"{a} = {v}" for a, v in places), flush=True)

            def measure(snr_db):
                return simulate_bler_point(link.step, snr_db, batch, min_errors, max_blocks, confidence)

            for points in sweep(measure, start, stop, cfg["snr_step_db"], cfg["stop_below_bler"]):
                points = sorted(points, key=lambda pt: pt.receiver)
                for pt in points:
                    writer.writerow({**condition.__dict__, "receiver": pt.receiver, "snr_db": pt.snr_db,
                                     "blocks": pt.blocks, "block_errors": pt.block_errors, "bler": pt.bler,
                                     "ci_low": pt.ci_low, "ci_high": pt.ci_high})
                f.flush()
                print(f"SNR {points[0].snr_db:6.2f} dB  {points[0].blocks:6d} blocks  "
                      + "  ".join(f"{pt.receiver} {pt.bler:.2e}" for pt in points), flush=True)
            minutes[", ".join(f"{a}={v}" for a, v in places)] = round((time.perf_counter() - t0) / 60.0, 2)

    meta = {
        "command": " ".join(sys.argv), "git_commit": git_commit(), "python": sys.version.split()[0],
        "platform": platform.platform(), "torch": torch.__version__, "sionna": sionna.__version__,
        "device": sionna_config.device,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "seed": raw["seed"], "mcs_index": args.mcs, "neural": neural_info, "axes": axes,
        "sweep": {**cfg, "batch_size": batch, "max_blocks": max_blocks, "min_block_errors": min_errors},
        "statistics": {**raw["statistics"], "slots": args.statistics_slots or raw["statistics"]["slots"]},
        "conditions_kept_from_a_previous_run": len(done), "minutes_per_condition": minutes,
        "minutes": round((time.perf_counter() - t_start) / 60.0, 1),
    }
    args.out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    print(f"done in {meta['minutes']} min, wrote {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
