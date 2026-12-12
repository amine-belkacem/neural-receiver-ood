"""Load and check the YAML experiment configuration.

I validate the config once, at load time, so that a typo in a sweep file
(for example a speed range written backwards) fails immediately instead of
producing a silently wrong BLER curve after two hours on Kaggle.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

SUBCARRIERS_PER_PRB = 12
LTE_SUBCARRIER_SPACING_HZ = 15.0e3      # numerology 0 reference
SUBFRAME_DURATION_S = 1.0e-3
SPEED_OF_LIGHT_M_S = 299_792_458.0
KMH_TO_MS = 1000.0 / 3600.0

# Subset of NR MCS table 1 (38.214, table 5.1.3.1-1) used in this project:
# index -> (bits per symbol, target code rate x 1024).
MCS_TABLE_1 = {7: (2, 526), 13: (4, 490)}
SUPPORTED_CHANNEL_MODELS = ("CDL-A", "CDL-B", "CDL-C", "CDL-D", "CDL-E")
MAX_DMRS_SYMBOLS = 4                    # NR allows 1 front-loaded + up to 3 additional


class ConfigError(ValueError):
    """Raised when a configuration value is missing or out of range."""


@dataclass(frozen=True)
class SystemConfig:
    carrier_frequency_hz: float
    subcarrier_spacing_hz: float
    num_prb: int
    num_ofdm_symbols: int
    num_tx_ant: int
    num_rx_ant: int

    @property
    def num_subcarriers(self) -> int:
        return self.num_prb * SUBCARRIERS_PER_PRB

    @property
    def num_resource_elements(self) -> int:
        return self.num_subcarriers * self.num_ofdm_symbols

    @property
    def slot_duration_s(self) -> float:
        # 1 ms subframe holds 2^mu slots, with SCS = 15 kHz * 2^mu.
        slots_per_subframe = self.subcarrier_spacing_hz / LTE_SUBCARRIER_SPACING_HZ
        return SUBFRAME_DURATION_S / slots_per_subframe


def max_doppler_hz(speed_kmh: float, carrier_frequency_hz: float) -> float:
    """Maximum Doppler shift f_d = v * f_c / c."""
    if speed_kmh < 0:
        raise ConfigError(f"speed must be >= 0 km/h, got {speed_kmh}")
    return speed_kmh * KMH_TO_MS * carrier_frequency_hz / SPEED_OF_LIGHT_M_S


def _require(section: dict, key: str, where: str):
    if key not in section:
        raise ConfigError(f"missing key '{where}.{key}'")
    return section[key]


def _check_range(name: str, value, low: float, high: float | None = None) -> None:
    if value < low or (high is not None and value > high):
        bound = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise ConfigError(f"{name} = {value} is outside {bound}")


def _check_interval(name: str, interval) -> None:
    if not isinstance(interval, (list, tuple)) or len(interval) != 2:
        raise ConfigError(f"{name} must be a [low, high] pair, got {interval!r}")
    if interval[0] > interval[1]:
        raise ConfigError(f"{name} = {interval} is reversed (low > high)")


def parse_system(raw: dict) -> SystemConfig:
    sys_raw = _require(raw, "system", "<root>")
    cfg = SystemConfig(
        carrier_frequency_hz=float(_require(sys_raw, "carrier_frequency_hz", "system")),
        subcarrier_spacing_hz=float(_require(sys_raw, "subcarrier_spacing_hz", "system")),
        num_prb=int(_require(sys_raw, "num_prb", "system")),
        num_ofdm_symbols=int(_require(sys_raw, "num_ofdm_symbols", "system")),
        num_tx_ant=int(_require(sys_raw, "num_tx_ant", "system")),
        num_rx_ant=int(_require(sys_raw, "num_rx_ant", "system")),
    )
    _check_range("system.carrier_frequency_hz", cfg.carrier_frequency_hz, 1.0e8)
    if cfg.subcarrier_spacing_hz not in (15e3, 30e3, 60e3, 120e3):
        raise ConfigError(
            f"system.subcarrier_spacing_hz = {cfg.subcarrier_spacing_hz} is not an NR numerology"
        )
    _check_range("system.num_prb", cfg.num_prb, 1, 273)
    _check_range("system.num_ofdm_symbols", cfg.num_ofdm_symbols, 1, 14)
    _check_range("system.num_tx_ant", cfg.num_tx_ant, 1)
    _check_range("system.num_rx_ant", cfg.num_rx_ant, 1)
    return cfg


def validate(raw: dict) -> None:
    """Check every section the experiments rely on. Raises ConfigError."""
    parse_system(raw)

    link = _require(raw, "link", "<root>")
    if _require(link, "mcs_table", "link") != 1:
        raise ConfigError("link.mcs_table: only table 1 is supported")
    mcs = _require(link, "mcs_index", "link")
    if mcs not in MCS_TABLE_1:
        raise ConfigError(f"link.mcs_index = {mcs}, expected one of {sorted(MCS_TABLE_1)}")

    n_dmrs = _require(_require(raw, "pilots", "<root>"), "num_dmrs_symbols", "pilots")
    _check_range("pilots.num_dmrs_symbols", n_dmrs, 1, MAX_DMRS_SYMBOLS)

    train = _require(raw, "train_domain", "<root>")
    model = _require(train, "channel_model", "train_domain")
    if model not in SUPPORTED_CHANNEL_MODELS:
        raise ConfigError(
            f"train_domain.channel_model = {model!r}, expected one of {SUPPORTED_CHANNEL_MODELS}"
        )
    _check_range("train_domain.delay_spread_s", float(_require(train, "delay_spread_s", "train_domain")), 0.0)
    speed = _require(train, "speed_kmh", "train_domain")
    _check_interval("train_domain.speed_kmh", speed)
    _check_range("train_domain.speed_kmh[0]", speed[0], 0.0)
    _check_interval("train_domain.snr_db", _require(train, "snr_db", "train_domain"))

    bler = _require(raw, "bler", "<root>")
    _check_range("bler.min_block_errors", _require(bler, "min_block_errors", "bler"), 1)
    if bler["min_block_errors"] > _require(bler, "max_blocks", "bler"):
        raise ConfigError("bler.min_block_errors cannot exceed bler.max_blocks")
    conf = _require(bler, "confidence", "bler")
    if not 0.0 < conf < 1.0:
        raise ConfigError(f"bler.confidence = {conf} must be strictly between 0 and 1")

    training = _require(raw, "training", "<root>")
    statistics = _require(raw, "statistics", "<root>")
    _check_range("statistics.slots", _require(statistics, "slots", "statistics"), 1)
    _check_range("statistics.batch_size", _require(statistics, "batch_size", "statistics"), 1)
    seeds = [_require(raw, "seed", "<root>"), _require(training, "seed", "training"),
             _require(training, "validation_seed", "training"), _require(statistics, "seed", "statistics")]
    if len(set(seeds)) != len(seeds):
        raise ConfigError(f"evaluation, training, validation and statistics seeds must differ, got {seeds}")


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    with path.open(encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ConfigError(f"{path} does not contain a YAML mapping")
    validate(raw)
    return raw


def mcs_bits_and_rate(mcs_index: int) -> tuple[int, float]:
    """Bits per symbol and target code rate of an MCS of table 1."""
    if mcs_index not in MCS_TABLE_1:
        raise ConfigError(f"mcs_index = {mcs_index}, expected one of {sorted(MCS_TABLE_1)}")
    bits, rate_x1024 = MCS_TABLE_1[mcs_index]
    return bits, rate_x1024 / 1024
