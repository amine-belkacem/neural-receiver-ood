# Decisions fixed before looking at the results

## 2026-12-10 - Acceptance target for the neural receiver (J2)

My first target was a gain of at least 1 dB over R1 (LS + LMMSE) at 10 % BLER.
J1 then measured how much there is to gain: only 1.42 dB (QPSK) and 1.09 dB
(16-QAM) separate R1 from R0, which knows the channel. One dB would mean
recovering 92 % of the gap in 16-QAM.

New target, written before any training run: on the seen condition, at 10 % BLER,
the neural receiver R2 must close **at least half of the R1 - R0 gap**, for each
modulation:

| | Gap R1 - R0 | Target gain of R2 over R1 |
|---|---|---|
| QPSK (MCS 7) | 1.42 dB | 0.71 dB |
| 16-QAM (MCS 13) | 1.09 dB | 0.55 dB |

If R2 misses it, the README says so.

Rules that go with it:

- Training and model selection only see the training condition (CDL-C, 100 ns,
  0-30 km/h, 1 DMRS symbol). The unseen conditions of J3 are never used to pick
  a model, a learning rate or a stopping step.
- Training, validation and BLER evaluation use different random seeds.
- R0, R1 and R2 are compared on the same blocks with the same LDPC decoder.

## 2026-12-10 - Training length cut to 30,000 steps (J2)

I had planned 60,000 steps of 128 slots. A short trial on a T4 (600 steps, commit
6a6903b) trains at about 400 to 420 slots/s, so that plan would take more than
5 hours per modulation, before any BLER measurement. My weekly Kaggle GPU quota
does not leave enough room for it, so I train for **30,000 steps** (3.84 million
slots, all different) with the same network and the same learning rate schedule.

I made this choice before the full training. The trial did include a small BLER
run (5,120 blocks per point) to check the whole chain. It only covered SNRs where
R1 made no error, so it says nothing about the 10 % BLER target. It did show R2
still losing blocks there, so I added a few high SNR points to the measurement
plan to see whether the fully trained network keeps an error floor.

If R2 misses the target and I train longer afterwards, both results are reported.

## 2026-12-11 - Protocol of the generalization map (J3)

Written before R2 has been run on a single unseen condition.

**What moves.** One axis at a time, from the training condition (CDL-C, 100 ns,
0-30 km/h, 1 DMRS symbol):

| Axis | Values |
|---|---|
| Channel model | CDL-A, B, C, D, E |
| Speed (fixed, not a range) | 0, 30, 60, 120, 250, 500 km/h |
| Delay spread | 30, 100, 300, 1000 ns |
| DMRS symbols | 1, 2, 3 |

The networks are the two from J2, frozen. No retraining, no tuning.

**A fourth receiver, R1b.** R1 interpolates linearly and knows nothing about the
channel, so beating it proves little. R1b is an LMMSE channel estimator whose
covariance matrix is measured on the training condition only, then left unchanged
everywhere. It has the same prior knowledge as R2, learned from the same domain,
without a network. Comparing the two tells whether the network adds something, and
which one breaks first outside its domain.

**What I measure.** For each receiver, the SNR that reaches 10 % BLER, with its
95 % interval. The SNR goes up by 0.5 dB steps until every receiver is below 1 %,
at most up to 12 dB, the top of the training range. Each point stops at 100 errors
per receiver or 10,240 blocks. The 12 dB point is always measured, to catch a
receiver that gets worse again at high SNR.

**Verdict of R2 against a reference (R1 or R1b)**, at 10 % BLER:

- *keeps its advantage*: the whole interval of the gain is above 0 dB;
- *worse*: the whole interval is below 0 dB;
- *no clear difference*: the interval contains 0 dB;
- *collapse*: the reference reaches 10 % BLER by 12 dB and R2 does not;
- *only R2 works*: the opposite;
- *neither works*: none of the two reaches it.

**Known limits of the simulation.** The channel is applied per subcarrier, so
interference between symbols and between subcarriers is not simulated. That matters
when echoes outlast the cyclic prefix (2.3 us): the last CDL-C echo arrives after
2.6 us at 300 ns and 8.7 us at 1000 ns. It also matters at 500 km/h, where the
maximum Doppler shift is 1.6 kHz, 5 % of the subcarrier spacing. At those points all
receivers look better than they would be in reality. The comparison between receivers
still says how each one copes with a channel that varies faster in frequency or time.
