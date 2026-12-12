"""Checks on the configuration loader and the quantities derived from it.

Every expected value below is computed by hand in the comment next to it.
"""

import copy
from pathlib import Path

import pytest

from nrxood.config import ConfigError, load_config, max_doppler_hz, mcs_bits_and_rate, parse_system, validate

BASE = Path(__file__).resolve().parents[1] / "configs" / "base.yaml"


def check(name, got, expected, tol=0.0):
    assert abs(got - expected) <= tol, f"ECHEC {name} : obtenu {got}, attendu {expected} (tolerance {tol})"


@pytest.fixture
def raw():
    return load_config(BASE)


def test_base_config_loads(raw):
    assert raw["seed"] == 2026, f"ECHEC seed : obtenu {raw['seed']}, attendu 2026"


def test_grid_size(raw):
    s = parse_system(raw)
    # 12 PRB x 12 subcarriers = 144
    check("num_subcarriers", s.num_subcarriers, 144)
    # 144 subcarriers x 14 symbols = 2016 resource elements per slot
    check("num_resource_elements", s.num_resource_elements, 2016)


def test_slot_duration(raw):
    s = parse_system(raw)
    # 30 kHz = 2 x 15 kHz -> 2 slots per 1 ms subframe -> 0.5 ms
    check("slot_duration_s", s.slot_duration_s, 0.5e-3, tol=1e-15)


def test_doppler_hand_values():
    # 30 km/h = 8.3333 m/s ; 8.3333 * 3.5e9 / 299792458 = 97.29 Hz
    check("doppler 30 km/h", max_doppler_hz(30.0, 3.5e9), 97.29, tol=0.01)
    # 500 km/h = 138.889 m/s ; 138.889 * 3.5e9 / 299792458 = 1621.5 Hz
    check("doppler 500 km/h", max_doppler_hz(500.0, 3.5e9), 1621.5, tol=0.1)
    check("doppler 0 km/h", max_doppler_hz(0.0, 3.5e9), 0.0)


def test_negative_speed_rejected():
    with pytest.raises(ConfigError):
        max_doppler_hz(-1.0, 3.5e9)


@pytest.mark.parametrize(
    "path, value, fragment",
    [
        (("train_domain", "speed_kmh"), [30.0, 0.0], "reversed"),
        (("link", "mcs_index"), 3, "mcs_index"),
        (("link", "mcs_table"), 2, "mcs_table"),
        (("pilots", "num_dmrs_symbols"), 5, "num_dmrs_symbols"),
        (("train_domain", "channel_model"), "TDL-Z", "channel_model"),
        (("system", "subcarrier_spacing_hz"), 20e3, "numerology"),
        (("bler", "min_block_errors"), 10**6, "max_blocks"),
        (("training", "seed"), 2026, "seeds must differ"),
        (("statistics", "seed"), 11, "seeds must differ"),
    ],
)
def test_bad_values_rejected(raw, path, value, fragment):
    bad = copy.deepcopy(raw)
    bad[path[0]][path[1]] = value
    with pytest.raises(ConfigError, match=fragment):
        validate(bad)


def test_missing_key_named_in_error(raw):
    bad = copy.deepcopy(raw)
    del bad["system"]["num_rx_ant"]
    with pytest.raises(ConfigError, match="system.num_rx_ant"):
        validate(bad)


def test_missing_file():
    with pytest.raises(ConfigError, match="not found"):
        load_config("does/not/exist.yaml")


def test_mcs_hand_values():
    # MCS 7: QPSK, 526/1024 = 0.513671875 ; MCS 13: 16-QAM, 490/1024 = 0.478515625
    bits, rate = mcs_bits_and_rate(7)
    check("bits MCS 7", bits, 2)
    check("rate MCS 7", rate, 0.513671875, tol=1e-12)
    bits, rate = mcs_bits_and_rate(13)
    check("bits MCS 13", bits, 4)
    check("rate MCS 13", rate, 0.478515625, tol=1e-12)
