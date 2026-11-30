"""Environment check, meant to be run first on Kaggle (and locally).

It prints the versions that end up in the results metadata, then runs a tiny
coded QPSK link over AWGN with Sionna to make sure the install really works,
and measures how many LDPC blocks per second the device pushes through.
That last number is only a first order of magnitude: the real throughput of
the full OFDM chain is measured in J1.

Usage:
    python scripts/check_env.py [--batch 1024] [--repeats 20]
"""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time

import torch

import sionna
from sionna.phy import config as sionna_config
from sionna.phy.channel import AWGN
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import BinarySource, Constellation, Demapper, Mapper
from sionna.phy.utils import ebnodb2no

INFO_BITS = 512          # k
CODEWORD_BITS = 1024     # n -> rate 1/2, same as configs/base.yaml
BITS_PER_SYMBOL = 2      # QPSK
EBNO_DB = 4.0
WARMUP_RUNS = 3


def describe_device() -> str:
    # Sionna 2.x picks its default device itself (first GPU if there is one)
    # and only accepts device names from config.available_devices, as strings.
    dev = sionna_config.device
    print(f"python   {sys.version.split()[0]} on {platform.platform()}")
    print(f"torch    {torch.__version__}")
    print(f"sionna   {sionna.__version__}")
    if dev.startswith("cuda"):
        print(f"device   {dev}: {torch.cuda.get_device_name(dev)} (CUDA {torch.version.cuda})")
    else:
        print(f"device   {dev}, {torch.get_num_threads()} threads")
    return dev


def build_link(device: str):
    """Build the Sionna blocks once; only the returned closure is timed."""
    source = BinarySource(device=device)
    encoder = LDPC5GEncoder(INFO_BITS, CODEWORD_BITS, device=device)
    decoder = LDPC5GDecoder(encoder, hard_out=True, device=device)
    constellation = Constellation("qam", BITS_PER_SYMBOL, device=device)
    mapper = Mapper(constellation=constellation, device=device)
    demapper = Demapper("app", constellation=constellation, device=device)
    channel = AWGN(device=device)
    no = ebnodb2no(EBNO_DB, BITS_PER_SYMBOL, INFO_BITS / CODEWORD_BITS)

    @torch.no_grad()
    def run(batch: int) -> int:
        bits = source([batch, INFO_BITS])
        y = channel(mapper(encoder(bits)), no)
        bits_hat = decoder(demapper(y, no))
        return int(torch.any(bits != bits_hat, dim=-1).sum().item())

    return run


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    if args.batch < 1 or args.repeats < 1:
        parser.error("--batch and --repeats must be >= 1")

    sionna_config.seed = 2026
    device = describe_device()
    run_link = build_link(device)

    for _ in range(WARMUP_RUNS):
        run_link(args.batch)

    durations, errors = [], 0
    for _ in range(args.repeats):
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        errors += run_link(args.batch)
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        durations.append(time.perf_counter() - t0)

    blocks = args.batch * args.repeats
    rates = [args.batch / d for d in durations]
    print(f"link     QPSK, LDPC ({CODEWORD_BITS},{INFO_BITS}), AWGN, Eb/N0 = {EBNO_DB} dB")
    print(f"BLER     {errors}/{blocks} = {errors / blocks:.3e}")
    print(
        f"speed    {statistics.median(rates):,.0f} blocks/s "
        f"(median of {args.repeats} runs, min {min(rates):,.0f}, max {max(rates):,.0f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
