# neural-receiver-ood

**Status: milestone J0 (setup). No results yet.**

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
| J0 | Environment, config, related work | in progress |
| J1 | Classical chain validated (AWGN vs. theory, BLER with Wilson intervals) | - |
| J2 | Neural receiver, in-distribution BLER | - |
| J3 | Generalization map (channel, speed, delay spread, pilots) | - |
| J4 | CRC-triggered and LLR-based fallback | - |
| J5 | FLOPs, latency (GPU / CPU / Raspberry Pi 5), INT8 | - |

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
