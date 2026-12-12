"""R1b: LMMSE channel estimation, on a case solved by hand and on the training channel."""

from pathlib import Path

import pytest
import torch
from sionna.phy import config as sionna_config

from nrxood.config import load_config
from nrxood.link import ChannelCondition, UplinkLink, train_condition
from nrxood.lmmse import WienerChannelEstimator

RAW = load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")


def test_two_resource_elements_by_hand():
    # One antenna, one symbol, two subcarriers; the pilot (value 2) is on the first one.
    # E|h|^2 = 1 on both, and E[h1 h0*] = (1 + 1 + 0.6 + 0.6) / 4 = 0.8 (the +-0.8j cancel).
    channels = torch.tensor([[1, 1], [1, 1], [1, 0.6 + 0.8j], [1, 0.6 - 0.8j]], dtype=torch.complex64)
    pilots = torch.tensor([[2.0, 0.0]], dtype=torch.complex64)
    estimator = WienerChannelEstimator(pilots, 1, [channels.reshape(4, 1, 1, 2)])
    # N0 = 1 and |p|^2 = 4: noise 0.25 on the LS estimate. W = [1, 0.8] / 1.25 = [0.8, 0.64].
    # Error variance = 1 - W R_ph = [1 - 0.8, 1 - 0.64 * 0.8] = [0.2, 0.488].
    # y = 2 on the pilot, so h_ls = 1 and h_hat = W.
    y = torch.tensor([2.0, 5.0], dtype=torch.complex64).reshape(1, 1, 1, 1, 2)
    h_hat, err = estimator(y, torch.tensor(1.0))
    for name, got, expected in [("estimation", h_hat.flatten().real, [0.8, 0.64]),
                                ("variance d'erreur", err.flatten(), [0.2, 0.488])]:
        assert torch.allclose(got, torch.tensor(expected), atol=1e-5), \
            f"ECHEC {name} : obtenu {got.tolist()}, attendu {expected}"


def make_link(n_dmrs=1, speed=(0.0, 30.0)):
    return UplinkLink(RAW, ChannelCondition("CDL-C", 100e-9, *speed, n_dmrs), 7)


@pytest.fixture(scope="module")
def fitted():
    return make_link().fit_lmmse(RAW, slots=2560)


def mse(link, estimator, snr_db):
    sionna_config.seed = 5
    _, y, h, no = link.transmit(512, snr_db)
    h_hat, err = estimator(y, no)
    return float((h_hat - h).abs().square().mean()), float(err.mean())


def test_error_matches_its_own_prediction_on_the_training_channel(fitted):
    link = make_link()
    link.attach_lmmse(fitted)
    measured, predicted = mse(link, fitted, 0.0)
    assert 0.85 < measured / predicted < 1.15, f"ECHEC erreur : mesuree {measured:.4f}, predite {predicted:.4f}"
    simple, _ = mse(link, link.receivers["R1"]._channel_estimator, 0.0)
    assert measured < simple, f"ECHEC : R1b ({measured:.4f}) devrait battre R1 ({simple:.4f})"


def test_error_is_underestimated_at_high_speed(fitted):
    # At 500 km/h (Doppler 1.6 kHz) the channel changes within the slot. The filter only saw
    # 0-30 km/h and one DMRS symbol cannot reveal it.
    measured, predicted = mse(make_link(speed=(500.0, 500.0)), fitted, 10.0)
    assert measured > 1.5 * predicted, f"ECHEC : erreur {measured:.4f} trop proche de la prediction {predicted:.4f}"


def test_wrong_pilot_pattern_is_refused(fitted):
    with pytest.raises(ValueError, match="pilot pattern"):
        make_link(n_dmrs=2).attach_lmmse(fitted)


def test_r1b_joins_the_bler_step(fitted):
    link = make_link()
    link.attach_lmmse(fitted)
    errors = link.step(8, 10.0)
    assert errors == {"R0": 0, "R1": 0, "R1b": 0}, f"ECHEC a 10 dB : obtenu {errors}, attendu 0 erreur partout"
