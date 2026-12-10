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
