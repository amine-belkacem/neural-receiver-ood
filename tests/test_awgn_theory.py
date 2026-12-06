"""Spec test 3: uncoded QPSK BER over AWGN must match theory.

Theory (Gray QPSK): BER = Q(sqrt(2 Eb/N0)).
  Eb/N0 = 4 dB -> 10^0.4 = 2.5119 -> Q(sqrt(5.0238)) = Q(2.2414) = 1.250e-2
  Eb/N0 = 6 dB -> 10^0.6 = 3.9811 -> Q(sqrt(7.9621)) = Q(2.8217) = 2.388e-3
The test passes if the theoretical value lies inside the 99.9 % Wilson
interval of the simulated BER (wide on purpose: with 4 points at 95 %, a
correct simulation would fail about once every 5 runs).
"""

import math

import pytest
import torch
from sionna.phy import config as sionna_config
from sionna.phy.channel import AWGN
from sionna.phy.mapping import BinarySource, Constellation, Demapper, Mapper
from sionna.phy.utils import ebnodb2no

from nrxood.stats import wilson_interval

NUM_BITS = 400_000


def q_function(x: float) -> float:
    return 0.5 * math.erfc(x / math.sqrt(2.0))


@pytest.mark.parametrize("ebno_db, expected", [(4.0, 1.250e-2), (6.0, 2.388e-3)])
def test_hand_values_of_theory(ebno_db, expected):
    got = q_function(math.sqrt(2.0 * 10 ** (ebno_db / 10)))
    assert abs(got - expected) / expected < 2e-3, f"ECHEC theorie a {ebno_db} dB : obtenu {got:.4e}, attendu {expected:.4e}"


@pytest.mark.parametrize("ebno_db", [0.0, 2.0, 4.0, 6.0])
@torch.no_grad()
def test_uncoded_qpsk_ber_matches_theory(ebno_db):
    sionna_config.seed = 7
    constellation = Constellation("qam", 2)
    mapper, demapper = Mapper(constellation=constellation), Demapper("app", constellation=constellation)
    no = ebnodb2no(ebno_db, 2, 1.0)   # uncoded: rate 1

    bits = BinarySource()([NUM_BITS])
    llr = demapper(AWGN()(mapper(bits), no), no)
    bits_hat = (llr > 0).to(bits.dtype)   # Sionna LLR = log p(b=1) / p(b=0)
    errors = int((bits != bits_hat).sum().item())

    theory = q_function(math.sqrt(2.0 * 10 ** (ebno_db / 10)))
    low, high = wilson_interval(errors, NUM_BITS, 0.999)
    assert low <= theory <= high, (
        f"ECHEC BER QPSK a {ebno_db} dB : obtenu {errors / NUM_BITS:.4e} "
        f"(IC 99.9 % [{low:.4e}, {high:.4e}]), attendu {theory:.4e}"
    )
