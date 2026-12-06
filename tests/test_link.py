"""Checks on the PUSCH + CDL link and the two classical receivers."""

from pathlib import Path

import pytest
import torch
from sionna.phy import config as sionna_config

from nrxood.config import ConfigError, load_config
from nrxood.link import ChannelCondition, UplinkLink, train_condition

BASE = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


@pytest.fixture(scope="module")
def raw():
    return load_config(BASE)


@pytest.fixture(scope="module")
def link(raw):
    sionna_config.seed = 3
    return UplinkLink(raw, train_condition(raw))


def test_resource_grid_and_tb_size(link):
    rg = link.transmitter.resource_grid
    assert (rg.num_ofdm_symbols, rg.fft_size) == (14, 144), (
        f"ECHEC grille : obtenu {(rg.num_ofdm_symbols, rg.fft_size)}, attendu (14, 144)"
    )
    # 12 PRB x 12 subcarriers x 13 data symbols (DMRS symbol carries no data) = 1872 RE,
    # x 2 bits x 526/1024 = 1923 information bits before the TB size quantization of 38.214.
    # Sionna's TB size for this allocation is 1928 bits (checked against its own tb config).
    assert link.tb_size == 1928, f"ECHEC taille du TB : obtenu {link.tb_size}, attendu 1928"


@pytest.mark.parametrize("n_dmrs", [1, 2, 3, 4])
def test_dmrs_symbol_count(raw, n_dmrs):
    cond = ChannelCondition("CDL-C", 100e-9, 0.0, 30.0, n_dmrs)
    rg = UplinkLink(raw, cond).transmitter.resource_grid
    mask = rg.pilot_pattern.mask[0, 0]                      # [symbols, subcarriers]
    pilot_symbols = int(mask.any(dim=-1).sum().item())
    assert pilot_symbols == n_dmrs, f"ECHEC symboles DMRS : obtenu {pilot_symbols}, attendu {n_dmrs}"


def test_shapes(link):
    bits, y, h, _ = link.transmit(4, 10.0)
    assert tuple(bits.shape) == (4, 1, 1928), f"ECHEC forme bits : obtenu {tuple(bits.shape)}, attendu (4, 1, 1928)"
    assert tuple(y.shape) == (4, 1, 2, 14, 144), f"ECHEC forme y : obtenu {tuple(y.shape)}, attendu (4, 1, 2, 14, 144)"


def test_high_snr_is_error_free(link):
    # At 30 dB on CDL-C at <= 30 km/h both receivers must decode every block.
    errors = link.step(32, 30.0)
    assert errors == {"R0": 0, "R1": 0}, f"ECHEC erreurs a 30 dB : obtenu {errors}, attendu R0 = R1 = 0"


def test_genie_not_worse_than_ls(link):
    # Same blocks, same channel: perfect CSI must not lose more blocks than LS.
    # At 0 dB, R1 loses a fraction of blocks (17 % in my prototype run) while R0 loses ~none.
    errors = link.step(64, 0.0)
    assert errors["R0"] <= errors["R1"], f"ECHEC R0 > R1 a 0 dB : obtenu {errors}"
    assert errors["R1"] > 0, f"ECHEC R1 sans erreur a 0 dB : obtenu {errors}, le test ne discrimine plus rien"


def test_bad_condition_rejected():
    with pytest.raises(ConfigError):
        ChannelCondition("CDL-C", 100e-9, 30.0, 0.0, 1)
    with pytest.raises(ConfigError):
        ChannelCondition("CDL-Z", 100e-9, 0.0, 30.0, 1)
    with pytest.raises(ConfigError):
        ChannelCondition("CDL-C", 100e-9, 0.0, 30.0, 5)
