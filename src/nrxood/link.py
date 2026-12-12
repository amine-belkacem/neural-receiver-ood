"""5G NR-like uplink (PUSCH) over a 3GPP CDL channel, with the classical receivers.

Transmitter: Sionna's PUSCHTransmitter (TB CRC, LDPC, rate matching, QAM,
DMRS, resource grid), so everything but the receiver follows the standard.

Receivers sharing the same received grid:
  R0  perfect CSI + LMMSE detection + TB decoding. Genie bound: no practical
      receiver should beat it.
  R1  LS estimation on the DMRS + linear interpolation + LMMSE + TB decoding.
      The simple classical reference.
  R1b same as R1, but with an LMMSE channel estimator whose statistics come from
      the training condition, once attach_lmmse() is called (lmmse.py).
  R2  neural receiver (neural.py) + TB decoding, once attach_neural() is called.

SNR convention: unit average transmit energy per resource element, channel
normalized to unit average energy per receive antenna, noise variance
N0 = 10^(-SNR/10). SNR is therefore the average received SNR per RE and per
receive antenna, before any combining gain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from sionna.phy import config as sionna_config
from sionna.phy.channel import GenerateOFDMChannel, OFDMChannel
from sionna.phy.channel.tr38901 import CDL, AntennaArray
from sionna.phy.nr import PUSCHConfig, PUSCHReceiver, PUSCHTransmitter, TBDecoder

from .config import KMH_TO_MS, SUPPORTED_CHANNEL_MODELS, ConfigError, mcs_bits_and_rate, parse_system
from .lmmse import WienerChannelEstimator
from .neural import NeuralReceiver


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


def build_cdl(raw: dict, condition: ChannelCondition) -> CDL:
    system = parse_system(raw)
    fc = system.carrier_frequency_hz
    return CDL(
        condition.channel_model.split("-")[1],
        condition.delay_spread_s,
        fc,
        AntennaArray(1, system.num_tx_ant, "single", "V", "omni", fc),
        AntennaArray(1, system.num_rx_ant, "single", "V", "38.901", fc),
        "uplink",
        min_speed=condition.speed_min_kmh * KMH_TO_MS,
        max_speed=condition.speed_max_kmh * KMH_TO_MS,
    )


class UplinkLink:
    """Transmitter + CDL channel + classical receivers, built once and reused per batch."""

    def __init__(self, raw: dict, condition: ChannelCondition, mcs_index: int | None = None):
        system = parse_system(raw)
        self.condition = condition
        self.mcs_index = raw["link"]["mcs_index"] if mcs_index is None else mcs_index
        self.pusch_config = build_pusch_config(raw, self.mcs_index, condition.num_dmrs_symbols)

        self.transmitter = PUSCHTransmitter(self.pusch_config, output_domain="freq", return_bits=True)
        self.channel = OFDMChannel(
            build_cdl(raw, condition), self.transmitter.resource_grid, normalize_channel=True, return_channel=True
        )
        self.receivers = {
            "R0": PUSCHReceiver(self.transmitter, channel_estimator="perfect", return_tb_crc_status=True),
            "R1": PUSCHReceiver(self.transmitter, return_tb_crc_status=True),
        }

        self.bits_per_symbol, _ = mcs_bits_and_rate(self.mcs_index)
        self.num_rx_ant = system.num_rx_ant
        self.neural: NeuralReceiver | None = None
        # Same private blocks PUSCHReceiver uses; safe because the Sionna version is pinned.
        self._tb_encoder = self.transmitter._tb_encoder
        self._tb_decoder = TBDecoder(self._tb_encoder)
        pattern = self.transmitter.resource_grid.pilot_pattern
        is_data = ~pattern.mask[0, 0].bool().flatten()
        # Data symbols fill the grid subcarrier first, then OFDM symbol.
        self.data_index = torch.nonzero(is_data).squeeze(-1)
        # Grid holding only the DMRS: map all-zero data symbols.
        no_data = torch.zeros(1, 1, 1, len(self.data_index), dtype=torch.complex64,
                              device=self.data_index.device)
        self.pilots = self.transmitter._resource_grid_mapper(no_data)[0, 0, 0]

    @property
    def tb_size(self) -> int:
        return int(self.pusch_config.tb_size)

    def noise_variance(self, snr_db: float | torch.Tensor) -> torch.Tensor:
        """N0 for one SNR, or for one SNR per example."""
        snr = torch.as_tensor(snr_db, dtype=torch.float32, device=self.data_index.device)
        return 10.0 ** (-snr / 10.0)

    @torch.no_grad()
    def transmit(self, batch_size: int, snr_db: float | torch.Tensor):
        """One batch through the channel: bits, received grid y, true channel h, N0."""
        no = self.noise_variance(snr_db)
        x, bits = self.transmitter(batch_size)
        y, h = self.channel(x, no)
        return bits, y, h, no

    def fit_lmmse(self, raw: dict, slots: int | None = None) -> WienerChannelEstimator:
        """Channel estimator of R1b for this pilot pattern. Its statistics always come from the training condition, whatever this link tests.

        This moves Sionna's random generator: seed it again before measuring.
        """
        stats = raw["statistics"]
        slots, batch = slots or stats["slots"], stats["batch_size"]
        sionna_config.seed = stats["seed"]
        generate = GenerateOFDMChannel(build_cdl(raw, train_condition(raw)), self.transmitter.resource_grid,
                                       normalize_channel=True)
        with torch.no_grad():
            channels = (generate(batch)[:, 0, :, 0, 0] for _ in range(math.ceil(slots / batch)))
            return WienerChannelEstimator(self.pilots, self.num_rx_ant, channels)

    def attach_lmmse(self, estimator: WienerChannelEstimator) -> None:
        if not torch.equal(estimator.pilots, self.pilots):
            raise ValueError("the estimator was fitted for another pilot pattern")
        self.receivers["R1b"] = PUSCHReceiver(self.transmitter, channel_estimator=estimator,
                                              return_tb_crc_status=True)

    def attach_neural(self, model: NeuralReceiver) -> None:
        if model.hparams["bits_per_symbol"] != self.bits_per_symbol:
            raise ValueError(f"model outputs {model.hparams['bits_per_symbol']} bits per symbol, "
                             f"this link needs {self.bits_per_symbol}")
        self.neural = model.eval()

    @torch.no_grad()
    def coded_bits(self, bits: torch.Tensor) -> torch.Tensor:
        """Scrambled, rate-matched codeword: the training labels, [batch, coded bits]."""
        return self._tb_encoder(bits)[:, 0]

    def grid_to_codeword(self, grid: torch.Tensor) -> torch.Tensor:
        """[batch, bits, symbols, subcarriers] -> [batch, coded bits], in transmission order."""
        return grid.flatten(2)[:, :, self.data_index].transpose(1, 2).flatten(1)

    def neural_llrs(self, model: NeuralReceiver, y: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        return self.grid_to_codeword(model(model.features(y[:, 0], self.pilots, no)))

    @torch.no_grad()
    def classical_llrs(self, name: str, y, no, h) -> torch.Tensor:
        """LLRs of a classical receiver before LDPC decoding, to compare with the network's."""
        receiver = self.receivers[name]
        if name == "R0":
            h_hat, err_var = h, torch.zeros(1, device=y.device)
        else:
            h_hat, err_var = receiver._channel_estimator(y, no)
        return receiver._layer_demapper(receiver._mimo_detector(y, h_hat, err_var, no)).flatten(1)

    @torch.no_grad()
    def decode(self, llrs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """LDPC + CRC decoding of [batch, coded bits]: bits [batch, 1, TB size] and CRC status."""
        return self._tb_decoder(llrs[:, None, :])

    @torch.no_grad()
    def step(self, batch_size: int, snr_db: float) -> dict[str, int]:
        """Number of erroneous transport blocks per receiver, on shared blocks."""
        bits, y, h, no = self.transmit(batch_size, snr_db)
        errors = {}
        for name, receiver in self.receivers.items():
            bits_hat, _crc_ok = receiver(y, no, h) if name == "R0" else receiver(y, no)
            errors[name] = int(torch.any(bits_hat != bits, dim=-1).sum().item())
        if self.neural is not None:
            bits_hat, _crc_ok = self.decode(self.neural_llrs(self.neural, y, no))
            errors["R2"] = int(torch.any(bits_hat != bits, dim=-1).sum().item())
        return errors
