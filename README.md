# neural-receiver-ood

**Status: milestone J2 done. The neural receiver beats LS + LMMSE on the channel it was trained on.
Nothing is measured outside that channel yet, which is the actual question of this project.**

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
| J2 | Neural receiver, in-distribution BLER | done |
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

## J2: the neural receiver on the channel it knows

R2 is a convolutional network of about 298,000 parameters. It reads the received
grid, the pilots and the noise level, and outputs one LLR per coded bit. It replaces
channel estimation, equalization and demapping; the LDPC decoder stays the same.
One network is trained per modulation, 2 h 20 each on a T4.

![BLER of R0, R1 and R2 on CDL-C](figures/j2_bler_cdlc.png)

I fixed the target before training: close at least half of the R1 - R0 gap at 10 %
BLER ([docs/decisions.md](docs/decisions.md)). It is met for both modulations.

| | QPSK | 16-QAM |
|---|---|---|
| Gain of R2 over R1 at BLER 10^-1 | 1.35 dB [1.33, 1.37] | 1.02 dB [0.99, 1.04] |
| Gain of R2 over R1 at BLER 10^-2 | 1.38 dB [1.33, 1.43] | 1.03 dB [0.98, 1.08] |
| Gain of R2 over R1 at BLER 10^-3 | 1.56 dB [1.43, 1.69] | 1.14 dB [1.00, 1.25] |
| Share of the gap closed at BLER 10^-1 | 94 % [92, 96] | 93 % [90, 96] |
| Share of the gap closed at BLER 10^-3 | 87 % [80, 93] | 81 % [73, 88] |

How to read this:

- **This is the easy case.** R2 is tested on the channel model it was trained on
  (with other random seeds), so it had every chance to learn that channel's statistics.
- **R1 is a simple baseline.** It interpolates linearly between pilots and knows
  nothing about the channel statistics. An LMMSE channel estimator given the CDL-C
  covariance would sit somewhere between R1 and R0. I have not measured it, so I
  cannot say how much of the gain comes from the network itself and how much from
  knowing the channel statistics.
- **At high SNR I cannot conclude.** From 10 to 14 dB in 16-QAM, R2 loses 2 blocks
  and R1 loses 7 out of 301,056: the intervals overlap.

Training was cut from 60,000 to 30,000 steps to fit my weekly GPU quota, before the
full run. The reasons are in `docs/decisions.md`. Numbers come from
`results/j2_summary.json`.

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
