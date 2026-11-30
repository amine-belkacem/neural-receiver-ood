# Running on Kaggle

The heavy simulations run in a Kaggle notebook with a GPU (Settings ->
Accelerator -> GPU, Internet on). The notebook only clones this repository and
calls the scripts, so the code that produced a result is always the code in a
tagged commit.

First cell:

```python
!git clone --depth 1 https://github.com/amine-belkacem/neural-receiver-ood.git
%cd neural-receiver-ood
!pip install -q -e .
!python scripts/check_env.py
```

`check_env.py` prints the Python, PyTorch and Sionna versions and the GPU name,
then runs a coded QPSK link over AWGN. Copy its output into the J0 notes: the
versions go into every results file later on.

For reference, the same script on my laptop CPU (4 threads, batch 256,
5 timed runs after 3 warm-up runs) gave a median of 107 LDPC blocks/s. At that
rate one BLER point at 10^-3 (about 10^5 blocks) takes about 15 minutes, which
is why everything beyond unit tests runs on the GPU.
