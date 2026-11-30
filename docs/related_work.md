# Related work, and where this project sits

I read these before writing any receiver code, to make sure I was not about to
re-run an experiment that is already published. Short version: neural OFDM
receivers are well studied, and so is training on varied channels. What I could
not find in one place is a systematic, one-axis-at-a-time map of where a receiver
trained on a narrow domain stops beating LMMSE, together with a cheap fallback and
its measured compute cost on a CPU-class device.

## The papers

**DeepRx: Fully Convolutional Deep Learning Receiver.**
M. Honkala, D. Korpi, J. M. J. Huttunen (Nokia Bell Labs).
IEEE Trans. Wireless Commun., vol. 20, no. 6, pp. 3925-3940, June 2021.
doi:10.1109/TWC.2021.3054520 - arXiv:2005.01494.
A single fully convolutional network takes the frequency-domain resource grid and
outputs soft bits for the 5G LDPC decoder, replacing estimation, equalization and
demapping. The authors argue the gain comes from using data symbols, not only
pilots, to estimate the channel. My receiver follows the same idea at a much
smaller size.

**End-to-end Learning for OFDM: From Neural Receivers to Pilotless Communication.**
F. Ait Aoudia, J. Hoydis (NVIDIA).
IEEE Trans. Wireless Commun., vol. 21, no. 2, pp. 1049-1063, Feb. 2022. arXiv:2009.05261.
Studies a neural receiver over frequency- and time-selective channels and shows it
reduces the need for pilots. This is the reason pilot density is one of my test
axes: if the network learned to lean on fewer pilots, changing the pilot pattern
at test time is exactly the kind of shift that could break it.

**A Neural Receiver for 5G NR Multi-user MIMO.**
S. Cammerer, F. Ait Aoudia, J. Hoydis, A. Oeldemann, A. Roessler, T. Mayer, A. Keller
(NVIDIA, Rohde & Schwarz). IEEE Globecom 2023. arXiv:2312.02601.
A 5G NR PUSCH-compatible neural receiver validated with 3GPP conformance-style
scenarios. It is trained on randomized conditions, so the generalization question
is already partly addressed there for a large receiver; I look at what happens
when the training domain is deliberately narrow.

**Design of a Standard-Compliant Real-Time Neural Receiver for 5G NR.**
R. Wiesmayr, S. Cammerer, F. Ait Aoudia, J. Hoydis et al. arXiv:2409.02912.
Follow-up focused on meeting real-time latency on GPU. It is the reference I
compare against when I measure latency in milestone J5, and the reason I do not
claim anything about real-time feasibility on a Raspberry Pi.

## What this project adds

1. A generalization map: one axis changed at a time (channel profile, speed,
   delay spread, number of DMRS symbols) with confidence intervals on every BLER point.
2. A fallback to the classical receiver, triggered by the CRC or by a cheap
   statistic on the LLRs, and its measured cost.
3. Latency and INT8 measurements on a GPU, a desktop CPU and a Raspberry Pi 5.

None of this needs the neural receiver to win. If it generalizes well, that is
the result.

## Tools

Simulation uses [Sionna](https://github.com/NVlabs/sionna) (Apache 2.0),
package `sionna-no-rt` 2.2.0, PyTorch backend. Version 2.x moved Sionna PHY from
TensorFlow to PyTorch, so tutorials and forum answers written for 0.x/1.x do not
apply as-is.
