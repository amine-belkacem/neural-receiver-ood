# neural-receiver-ood

**Status: milestone J3 done, the generalization map.** Short answer: the neural receiver keeps
its gain over LS + LMMSE on most unseen channels and copes best with speed, but almost all of its
gain on the training channel also comes with a classical LMMSE estimator that knows the channel
statistics. It collapses when the delay spread is ten times larger and gets worse with more pilots
than it was trained with.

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
| J3 | Generalization map (channel, speed, delay spread, pilots) | done |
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
  nothing about the channel statistics. J3 adds a classical receiver that does
  (R1b), and it matches R2 on this channel to within 0.06 dB.
- **At high SNR I cannot conclude.** From 10 to 14 dB in 16-QAM, R2 loses 2 blocks
  and R1 loses 7 out of 301,056: the intervals overlap.

Training was cut from 60,000 to 30,000 steps to fit my weekly GPU quota, before the
full run. The reasons are in `docs/decisions.md`. Numbers come from
`results/j2_summary.json`.

## J3: what happens outside the training channel

The two networks of J2 are frozen and tested while one parameter at a time moves away
from the training condition. A fourth receiver joins: **R1b**, an LMMSE channel
estimator whose covariance is measured on the training condition and then never
changed. It has the same prior knowledge as R2, without a network. The protocol and
the verdict rules were written before any unseen run
([docs/decisions.md](docs/decisions.md)).

![SNR needed for 10 % BLER along each axis](figures/j3_map_snr.png)

![Gain of R2 over R1 and R1b in every condition](figures/j3_map_gain.png)

What the map says, at 10 % BLER:

- **On the training channel, a classical receiver gets the same gain.** R2 beats R1
  by 1.35 dB (QPSK) and 1.01 dB (16-QAM), but beats R1b by only 0.04 and 0.06 dB.
  Most of what the network learned is the channel statistics.
- **Other channel models: R2 keeps its gain over R1** (0.7 to 1.3 dB) and pulls
  ahead of R1b on CDL-B, D and E (0.2 to 0.6 dB), where the learned covariance no
  longer fits.
- **Speed: R2 is the most robust.** At 120 km/h it needs 2.9 dB less than R1 in
  QPSK, and in 16-QAM it is the only receiver that reaches 10 % BLER at all, at
  9.0 dB against 3.4 dB for R0. At 250 and 500 km/h, nobody does.
- **Delay spread of 1000 ns: R2 collapses, R1 does not.** R1 still needs only
  0.8 dB (QPSK) and 5.1 dB (16-QAM); at 12 dB, R2 still loses 50 % (QPSK) and 81 % (16-QAM) of the blocks,
  R1b 65 % and 92 %.
  At 300 ns R1b already fails in 16-QAM while R2 holds.
- **More pilots make R2 worse.** With 3 DMRS symbols instead of 1, R2 in 16-QAM
  needs 4.35 dB instead of 3.39, while R1b stays at 3.46. Its gain over R1 drops
  from 1.01 to 0.18 dB.

What I think explains the failures. These are hypotheses, not tested yet:

- *High speed.* With one DMRS symbol, nothing in the slot measures how the channel
  turns over time. At 250 km/h the Doppler shift reaches 810 Hz, so the phase of the
  fastest path moves by about 2 rad between the pilot and the last symbol. R1 assumes
  the channel is frozen over the slot. R2 seems to track part of that change, perhaps
  from the data symbols themselves, which would explain why it degrades last.
- *Large delay spread.* At 1000 ns the channel changes every few subcarriers (rough
  coherence bandwidth 200 kHz, about 7 subcarriers). R1 interpolates between pilots
  only 2 subcarriers apart, with no assumption about smoothness, so it still follows.
  R1b assumes the 100 ns correlation and R2 most likely learned it: both smooth over
  variations that are really there. R1b failing the same way supports this.
- *More pilots.* R2 never saw a pilot outside symbol 2. A pilot at another place is
  input it was never trained to read, and it loses data symbols around it to a
  pattern it does not know.

Limits of these numbers:

- The channel is applied per subcarrier, so interference between symbols (echoes
  beyond the 2.3 us cyclic prefix, at 300 and 1000 ns) and between subcarriers
  (Doppler at 250 and 500 km/h) is not simulated. All receivers look better there
  than they would in reality.
- Each SNR point stops at 100 errors per receiver or 10,240 blocks. The intervals
  come from a bootstrap that treats receivers as independent although they see the
  same blocks.
- One network per modulation, one training run each, no repetition with other seeds.

Numbers come from `results/j3_summary.json`, written by `scripts/summarize_map.py`.
The run took 2 h 30 (QPSK) and 3 h 30 (16-QAM) on two T4.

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
