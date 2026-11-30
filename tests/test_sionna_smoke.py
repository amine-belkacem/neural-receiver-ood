"""Smoke test of the Sionna install: a noiseless coded QPSK link must be error-free.

This is spec test 2 (LDPC encode/decode without noise -> 0 errors). If it fails,
the install or the API changed, and nothing downstream can be trusted.
"""

import torch
from sionna.phy import config as sionna_config
from sionna.phy.fec.ldpc import LDPC5GDecoder, LDPC5GEncoder
from sionna.phy.mapping import BinarySource, Constellation, Demapper, Mapper

K, N, BITS_PER_SYMBOL, BATCH = 512, 1024, 2, 64
NOISE_VARIANCE = 1e-3  # demapper needs a finite variance; at 30 dB SNR QPSK is error-free


@torch.no_grad()
def test_noiseless_qpsk_ldpc_link_is_error_free():
    sionna_config.seed = 1
    encoder = LDPC5GEncoder(K, N)
    decoder = LDPC5GDecoder(encoder, hard_out=True)
    constellation = Constellation("qam", BITS_PER_SYMBOL)
    mapper, demapper = Mapper(constellation=constellation), Demapper("app", constellation=constellation)

    bits = BinarySource()([BATCH, K])
    codeword = encoder(bits)
    assert codeword.shape == (BATCH, N), f"ECHEC forme du mot de code : obtenu {tuple(codeword.shape)}, attendu {(BATCH, N)}"

    bits_hat = decoder(demapper(mapper(codeword), NOISE_VARIANCE))
    errors = int((bits != bits_hat).sum().item())
    assert errors == 0, f"ECHEC erreurs binaires sans bruit : obtenu {errors}, attendu 0"
