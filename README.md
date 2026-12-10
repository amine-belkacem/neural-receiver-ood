# neural-receiver-ood

**Status: milestone J1 done (classical receivers). The neural receiver is not trained yet.**

Does a neural OFDM receiver keep its advantage over a classical LS + LMMSE receiver
on channels, speeds and pilot patterns it never saw during training? And when it
does not, can a cheap fallback catch it?

I simulate a 5G NR-like uplink (3.5 GHz, 30 kHz, 12 PRB, SIMO 1x2, 5G LDPC) with
[Sionna](https://github.com/NVlabs/sionna), train a small convolutional receiver on
one narrow domain (CDL-C, 0-30 km/h, 1 DMRS symbol), and then move one parameter
at a time away from it.

## Plan

| Milestone | Content | State |
|---|---|---|
| J0 | Environment, config, related work | paper notes under review |
| J1 | Classical chain validated (AWGN vs. theory, BLER with Wilson intervals) | done |
| J2 | Neural receiver, in-distribution BLER | - |
| J3 | Generalization map (channel, speed, delay spread, pilots) | - |
| J4 | CRC-triggered and LLR-based fallback | - |
| J5 | FLOPs, latency (GPU / CPU / Raspberry Pi 5), INT8 | - |

## J1: how much is there to win?

R0 knows the channel perfectly; R1 estimates it from one DMRS symbol (LS, linear
interpolation). Both use LMMSE and the same LDPC decoder, on the same blocks.

![BLER of R0 and R1 on CDL-C](figures/j1_bler_cdlc.png)

| SNR gap R1 - R0 (95 % interval) | QPSK, R = 0.51 | 16-QAM, R = 0.48 |
|---|---|---|
| at BLER 10^-1 | 1.42 dB [1.39, 1.44] | 1.09 dB [1.07, 1.12] |
| at BLER 10^-2 | 1.53 dB [1.48, 1.59] | 1.15 dB [1.10, 1.20] |
| at BLER 10^-3 | 1.80 dB [1.69, 1.93] | 1.40 dB [1.27, 1.53] |

That gap is roughly the room left for a neural receiver on this channel.

In 16-QAM, R1 stops improving above 9 dB: 34 blocks lost out of 1,103,872
between 9 and 14 dB (BLER 3.1e-5, interval [2.2e-5, 4.3e-5]), against none for R0
on the same blocks. R0 differs only by its channel knowledge, so the floor comes
from channel estimation. Whether Doppler or frequency interpolation causes it is
not tested yet.

Conditions: CDL-C, 100 ns, 0-30 km/h, Tesla T4, 100 errors per receiver or about
100,000 blocks per point. Numbers come from `results/j1_summary.json`, produced by
`scripts/summarize_bler.py`.

See [docs/related_work.md](docs/related_work.md) for what is already published and
what this project adds.

## Run the tests

```bash
python -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -e ".[test]"
.venv/bin/pytest -v
```

## License

MIT. Sionna is Apache 2.0.
