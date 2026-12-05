# J0 - environment check on Kaggle (GPU, Internet ON).
#
# Questions this answers before any real simulation:
#   1. Does sionna-no-rt 2.2.0 (PyTorch backend) install and see the Kaggle GPU?
#   2. Does a coded link behave as expected (BLER falls steeply with Eb/N0)?
#   3. How many LDPC blocks per second does the GPU push through, and how does
#      that scale with the batch size? This sizes the Monte-Carlo budget of J1.
#
# How to run: import kaggle/j0_env_check.ipynb into Kaggle (or paste this file
# into a cell after "!pip install -q sionna-no-rt==2.2.0"), set
# Settings -> Accelerator: GPU and Internet: On, then Run All.
# Download /kaggle/working/j0_env.json and put it in results/j0_env.json.
#
# The file is self-contained on purpose: no git clone, nothing to configure.

import json
import platform
import statistics
import sys
import time
from pathlib import Path

import torch

import sionna
from sionna.phy import config as sionna_config
from sionna.phy.channel import AWGN
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import BinarySource, Constellation, Demapper, Mapper
from sionna.phy.utils import ebnodb2no

EXPECTED_SIONNA = "2.2.0"
INFO_BITS = 512            # k
CODEWORD_BITS = 1024       # n -> rate 1/2, as in configs/base.yaml
BITS_PER_SYMBOL = 2        # QPSK
SEED = 2026

# BLER sweep: a few points across the LDPC waterfall, as a sanity check only.
EBNO_SWEEP_DB = [0.5, 1.0, 1.5, 2.0, 2.5]
SWEEP_BATCH = 2048
SWEEP_BATCHES_PER_POINT = 10           # 20 480 blocks per point

# Throughput: how the rate scales with the batch size.
THROUGHPUT_BATCHES = [256, 1024, 4096, 16384]
THROUGHPUT_EBNO_DB = 2.0
WARMUP_RUNS = 3
TIMED_RUNS = 10

OUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path(".")
OUT_FILE = OUT_DIR / "j0_env.json"


def sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def build_link(device: str):
    """Build the Sionna blocks once; only the returned closure is timed."""
    source = BinarySource(device=device)
    encoder = LDPC5GEncoder(INFO_BITS, CODEWORD_BITS, device=device)
    decoder = LDPC5GDecoder(encoder, hard_out=True, device=device)
    constellation = Constellation("qam", BITS_PER_SYMBOL, device=device)
    mapper = Mapper(constellation=constellation, device=device)
    demapper = Demapper("app", constellation=constellation, device=device)
    channel = AWGN(device=device)
    rate = INFO_BITS / CODEWORD_BITS

    @torch.no_grad()
    def run(batch: int, ebno_db: float) -> int:
        no = ebnodb2no(ebno_db, BITS_PER_SYMBOL, rate)
        bits = source([batch, INFO_BITS])
        y = channel(mapper(encoder(bits)), no)
        bits_hat = decoder(demapper(y, no))
        return int(torch.any(bits != bits_hat, dim=-1).sum().item())

    return run


def main() -> dict:
    report = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "sionna": sionna.__version__,
        "sionna_available_devices": list(sionna_config.available_devices),
    }
    if sionna.__version__ != EXPECTED_SIONNA:
        print(f"ATTENTION : Sionna {sionna.__version__} installe, {EXPECTED_SIONNA} attendu")

    device = sionna_config.device  # Sionna 2.x picks the first GPU by itself
    report["device"] = device
    if device.startswith("cuda"):
        report["gpu"] = torch.cuda.get_device_name(device)
        report["gpu_memory_gb"] = round(torch.cuda.get_device_properties(device).total_memory / 1e9, 1)
    else:
        print("ATTENTION : pas de GPU vu par Sionna. Verifie Settings -> Accelerator: GPU.")
        report["cpu_threads"] = torch.get_num_threads()
    for key, value in report.items():
        print(f"{key:26s} {value}")

    sionna_config.seed = SEED
    run = build_link(device)
    for _ in range(WARMUP_RUNS):
        run(THROUGHPUT_BATCHES[0], THROUGHPUT_EBNO_DB)

    # 1) BLER sweep across the waterfall
    print(f"\nBLER, QPSK + LDPC ({CODEWORD_BITS},{INFO_BITS}), AWGN")
    sweep = []
    for ebno in EBNO_SWEEP_DB:
        errors = sum(run(SWEEP_BATCH, ebno) for _ in range(SWEEP_BATCHES_PER_POINT))
        blocks = SWEEP_BATCH * SWEEP_BATCHES_PER_POINT
        sweep.append({"ebno_db": ebno, "block_errors": errors, "blocks": blocks})
        print(f"  Eb/N0 = {ebno:4.1f} dB   {errors:6d} / {blocks}   BLER = {errors / blocks:.3e}")
    report["bler_sweep"] = sweep

    # 2) throughput vs batch size
    print(f"\nDebit a Eb/N0 = {THROUGHPUT_EBNO_DB} dB ({WARMUP_RUNS} passages de chauffe, {TIMED_RUNS} mesures)")
    throughput = []
    for batch in THROUGHPUT_BATCHES:
        try:
            for _ in range(WARMUP_RUNS):
                run(batch, THROUGHPUT_EBNO_DB)
            rates = []
            for _ in range(TIMED_RUNS):
                sync(device)
                t0 = time.perf_counter()
                run(batch, THROUGHPUT_EBNO_DB)
                sync(device)
                rates.append(batch / (time.perf_counter() - t0))
        except torch.OutOfMemoryError:
            print(f"  batch {batch:6d}   memoire GPU insuffisante, arret du balayage")
            break
        entry = {
            "batch": batch,
            "median_blocks_per_s": round(statistics.median(rates)),
            "min_blocks_per_s": round(min(rates)),
            "max_blocks_per_s": round(max(rates)),
            "timed_runs": TIMED_RUNS,
        }
        throughput.append(entry)
        print(
            f"  batch {batch:6d}   mediane {entry['median_blocks_per_s']:>9,} blocs/s"
            f"   (min {entry['min_blocks_per_s']:,}, max {entry['max_blocks_per_s']:,})"
        )
    report["throughput"] = throughput

    OUT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nResultats ecrits dans {OUT_FILE.resolve()}")
    return report


if __name__ == "__main__":
    main()
