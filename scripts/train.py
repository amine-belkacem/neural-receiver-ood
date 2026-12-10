"""Train the neural receiver R2 on the training condition and keep the best checkpoint.

Data is generated on the fly, so no example is ever seen twice. The model is
selected on a fixed validation set drawn from the same condition with another
seed. Progress is reported as bit-metric information, 1 - BCE / ln 2: 0 for a
receiver that knows nothing, 1 for perfect LLRs. R0 and R1 are scored on the
same validation set as reference points.

Examples:
    python scripts/train.py --mcs 7 --out checkpoints/r2_qpsk
    python scripts/train.py --mcs 7 --steps 50 --batch 16 --out checkpoints/smoke   # quick check
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import torch
from sionna.phy import config as sionna_config
from torch.nn.functional import binary_cross_entropy_with_logits as bce

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from run_bler import git_commit  # noqa: E402

from nrxood.config import load_config  # noqa: E402
from nrxood.link import UplinkLink, train_condition  # noqa: E402
from nrxood.neural import NeuralReceiver, count_parameters, save_checkpoint  # noqa: E402

LOG_FIELDS = ["step", "train_loss", "val_loss", "val_information", "learning_rate", "minutes"]


def information(loss: float) -> float:
    return 1.0 - loss / math.log(2.0)


def draw_batch(link: UplinkLink, batch: int, snr_range: list[float], device: str):
    low, high = snr_range
    snr = low + (high - low) * torch.rand(batch, device=device, generator=sionna_config.torch_rng(device))
    bits, y, h, no = link.transmit(batch, snr)
    return y, h, no, link.coded_bits(bits)


def learning_rate(step: int, cfg: dict, steps: int) -> float:
    """Linear warm-up, then cosine decay to zero."""
    warmup = min(cfg["warmup_steps"], max(1, steps // 10))
    if step < warmup:
        return cfg["learning_rate"] * (step + 1) / warmup
    progress = (step - warmup) / max(1, steps - warmup)
    return cfg["learning_rate"] * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def validate(link, model, batches, amp: bool) -> float:
    model.eval()
    total = 0.0
    for y, no, labels in batches:
        with torch.autocast(y.device.type, dtype=torch.float16, enabled=amp):
            llrs = link.neural_llrs(model, y, no)
        total += bce(llrs.float(), labels.float()).item()
    model.train()
    return total / len(batches)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default=str(ROOT / "configs" / "base.yaml"))
    p.add_argument("--mcs", type=int, required=True)
    p.add_argument("--steps", type=int, default=None, help="override config training.steps")
    p.add_argument("--batch", type=int, default=None, help="override config training.batch_size")
    p.add_argument("--out", type=Path, required=True, help="output path without extension")
    args = p.parse_args()

    raw = load_config(args.config)
    cfg = raw["training"]
    steps, batch = args.steps or cfg["steps"], args.batch or cfg["batch_size"]
    validate_every = min(cfg["validate_every"], max(1, steps // 5))
    snr_range = raw["train_domain"]["snr_db"]
    device = sionna_config.device
    amp = device.startswith("cuda")

    link = UplinkLink(raw, train_condition(raw), args.mcs)

    # Validation set first, with its own seed, together with the classical references.
    sionna_config.seed = cfg["validation_seed"]
    val, reference = [], {"R0": 0.0, "R1": 0.0}
    for _ in range(cfg["validation_batches"]):
        y, h, no, labels = draw_batch(link, batch, snr_range, device)
        for name in reference:
            reference[name] += bce(link.classical_llrs(name, y, no, h), labels.float()).item()
        val.append((y, no, labels))
    reference = {k: information(v / len(val)) for k, v in reference.items()}

    sionna_config.seed = cfg["seed"]
    torch.manual_seed(cfg["seed"])
    model = NeuralReceiver(link.num_rx_ant, link.bits_per_symbol, **raw["neural"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler(enabled=amp)
    print(f"MCS {args.mcs} | {count_parameters(model):,} parameters | {device} | {steps} steps of {batch} slots")
    print("validation information  " + "  ".join(f"{k} {v:.4f}" for k, v in reference.items()), flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    best, running, count, start = math.inf, 0.0, 0, time.perf_counter()
    with open(args.out.with_suffix(".csv"), "w", newline="", encoding="utf-8") as f:
        log = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        log.writeheader()
        for step in range(steps):
            lr = learning_rate(step, cfg, steps)
            for group in optimizer.param_groups:
                group["lr"] = lr
            y, _, no, labels = draw_batch(link, batch, snr_range, device)
            with torch.autocast(y.device.type, dtype=torch.float16, enabled=amp):
                llrs = link.neural_llrs(model, y, no)
            loss = bce(llrs.float(), labels.float())
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            running, count = running + loss.detach(), count + 1

            if (step + 1) % validate_every == 0 or step + 1 == steps:
                val_loss = validate(link, model, val, amp)
                train_loss = float(running) / count
                if not math.isfinite(train_loss) or not math.isfinite(val_loss):
                    raise RuntimeError(f"training diverged at step {step + 1}: {train_loss=} {val_loss=}")
                minutes = (time.perf_counter() - start) / 60.0
                log.writerow({"step": step + 1, "train_loss": train_loss, "val_loss": val_loss,
                              "val_information": information(val_loss), "learning_rate": lr,
                              "minutes": round(minutes, 2)})
                f.flush()
                mark = ""
                if val_loss < best:
                    best, mark = val_loss, "  *"
                    save_checkpoint(args.out.with_suffix(".pt"), model, args.mcs, {
                        "step": step + 1, "val_information": information(val_loss),
                        "seeds": [cfg["seed"], cfg["validation_seed"]], "git_commit": git_commit()})
                print(f"step {step + 1:6d}  train {train_loss:.4f}  val {val_loss:.4f}  "
                      f"information {information(val_loss):.4f}  {minutes:6.1f} min{mark}", flush=True)
                running, count = 0.0, 0

    minutes = (time.perf_counter() - start) / 60.0
    summary = {
        "git_commit": git_commit(), "torch": torch.__version__, "device": device,
        "gpu": torch.cuda.get_device_name(0) if amp else None,
        "mcs_index": args.mcs, "parameters": count_parameters(model), "steps": steps, "batch": batch,
        "training": cfg, "neural": raw["neural"], "reference_information": reference,
        "best_val_information": information(best), "minutes": round(minutes, 1),
        "slots_per_s": round(steps * batch / (minutes * 60.0), 1),
    }
    args.out.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"done in {minutes:.1f} min, {summary['slots_per_s']} slots/s, best information {information(best):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
