"""5G NR-like uplink (PUSCH) over a 3GPP CDL channel, with the classical receivers.

Transmitter: Sionna's PUSCHTransmitter (TB CRC, LDPC, rate matching, QAM,
DMRS, resource grid), so everything but the receiver follows the standard.

Receivers sharing the same received grid:
  R0  perfect CSI + LMMSE detection + TB decoding. Genie bound: no practical
      receiver should beat it.
  R1  LS estimation on the DMRS + linear interpolation + LMMSE + TB decoding.
      The realistic classical reference.

SNR convention: unit average transmit energy per resource element, channel
normalized to unit average energy per receive antenna, noise variance
N0 = 10^(-SNR/10). SNR is therefore the average received SNR per RE and per
receive antenna, before any combining gain.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from sionna.phy.channel import OFDMChannel
from sionna.phy.channel.tr38901 import CDL, AntennaArray
from sionna.phy.nr import PUSCHConfig, PUSCHReceiver, PUSCHTransmitter

from .config import KMH_TO_MS, SUPPORTED_CHANNEL_MODELS, ConfigError, mcs_bits_and_rate, parse_system

RECEIVERS = ("R0", "R1")


@dataclass(frozen=True)
class ChannelCondition:
    """One point of the test grid: everything that changes between seen and unseen."""

    channel_model: str
    delay_spread_s: float
    speed_min_kmh: float
    speed_max_kmh: float
    num_dmrs_symbols: int

    def __post_init__(self):
        if self.channel_model not in SUPPORTED_CHANNEL_MODELS:
            raise ConfigError(f"channel_model {self.channel_model!r} not in {SUPPORTED_CHANNEL_MODELS}")
        if not 0.0 <= self.speed_min_kmh <= self.speed_max_kmh:
            raise ConfigError(f"need 0 <= speed_min <= speed_max, got {self.speed_min_kmh}, {self.speed_max_kmh}")
        if not 1 <= self.num_dmrs_symbols <= 4:
            raise ConfigError(f"num_dmrs_symbols must be in [1, 4], got {self.num_dmrs_symbols}")
        if self.delay_spread_s <= 0.0:
            raise ConfigError(f"delay_spread_s must be > 0, got {self.delay_spread_s}")


def train_condition(raw: dict) -> ChannelCondition:
    """The training ("seen") condition described in the config."""
    train = raw["train_domain"]
    return ChannelCondition(
        channel_model=train["channel_model"],
        delay_spread_s=float(train["delay_spread_s"]),
        speed_min_kmh=float(train["speed_kmh"][0]),
        speed_max_kmh=float(train["speed_kmh"][1]),
        num_dmrs_symbols=int(raw["pilots"]["num_dmrs_symbols"]),
    )


def build_pusch_config(raw: dict, mcs_index: int, num_dmrs_symbols: int) -> PUSCHConfig:
    system = parse_system(raw)
    mcs_bits_and_rate(mcs_index)  # validates the index
    pc = PUSCHConfig()
    pc.carrier.subcarrier_spacing = system.subcarrier_spacing_hz / 1e3   # Sionna wants kHz
    pc.carrier.n_size_grid = system.num_prb
    pc.num_antenna_ports = system.num_tx_ant
    pc.num_layers = system.num_tx_ant
    # One front-loaded DMRS symbol plus (n - 1) additional ones, single-symbol DMRS.
    pc.dmrs.length = 1
    pc.dmrs.additional_position = num_dmrs_symbols - 1
    pc.tb.mcs_table = raw["link"]["mcs_table"]
    pc.tb.mcs_index = mcs_index
    return pc


class UplinkLink:
    """Transmitter + CDL channel + classical receivers, built once and reused per batch."""

    def __init__(self, raw: dict, condition: ChannelCondition, mcs_index: int | None = None):
        system = parse_system(raw)
        self.condition = condition
        self.mcs_index = raw["link"]["mcs_index"] if mcs_index is None else mcs_index
        self.pusch_config = build_pusch_config(raw, self.mcs_index, condition.num_dmrs_symbols)

        self.transmitter = PUSCHTransmitter(self.pusch_config, output_domain="freq", return_bits=True)
        fc = system.carrier_frequency_hz
        ut_array = AntennaArray(1, system.num_tx_ant, "single", "V", "omni", fc)
        bs_array = AntennaArray(1, system.num_rx_ant, "single", "V", "38.901", fc)
        cdl = CDL(
            condition.channel_model.split("-")[1],
            condition.delay_spread_s,
            fc,
            ut_array,
            bs_array,
            "uplink",
            min_speed=condition.speed_min_kmh * KMH_TO_MS,
            max_speed=condition.speed_max_kmh * KMH_TO_MS,
        )
        self.channel = OFDMChannel(
            cdl, self.transmitter.resource_grid, normalize_channel=True, return_channel=True
        )
        self.receivers = {
            "R0": PUSCHReceiver(self.transmitter, channel_estimator="perfect", return_tb_crc_status=True),
            "R1": PUSCHReceiver(self.transmitter, return_tb_crc_status=True),
        }

    @property
    def tb_size(self) -> int:
        return int(self.pusch_config.tb_size)

    @staticmethod
    def noise_variance(snr_db: float) -> torch.Tensor:
        return torch.tensor(10.0 ** (-snr_db / 10.0))

    @torch.no_grad()
    def transmit(self, batch_size: int, snr_db: float):
        """One batch through the channel: bits, received grid y, true channel h, N0."""
        no = self.noise_variance(snr_db)
        x, bits = self.transmitter(batch_size)
        y, h = self.channel(x, no)
        return bits, y, h, no

    @torch.no_grad()
    def step(self, batch_size: int, snr_db: float) -> dict[str, int]:
        """Number of erroneous transport blocks per receiver, on shared blocks."""
        bits, y, h, no = self.transmit(batch_size, snr_db)
        errors = {}
        for name, receiver in self.receivers.items():
            bits_hat, _crc_ok = receiver(y, no, h) if name == "R0" else receiver(y, no)
            errors[name] = int(torch.any(bits_hat != bits, dim=-1).sum().item())
        return errors
