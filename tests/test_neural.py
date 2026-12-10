"""Plumbing of the neural receiver: bit order, shapes, checkpoints, and that it can learn."""

from pathlib import Path

import pytest
import torch
from sionna.phy import config as sionna_config

from nrxood.config import load_config
from nrxood.link import ChannelCondition, UplinkLink, train_condition
from nrxood.neural import NeuralReceiver, count_parameters, load_checkpoint, save_checkpoint

RAW = load_config(Path(__file__).resolve().parents[1] / "configs" / "base.yaml")


def make_link(mcs, n_dmrs=1):
    base = train_condition(RAW)
    return UplinkLink(RAW, ChannelCondition(base.channel_model, base.delay_spread_s, base.speed_min_kmh,
                                            base.speed_max_kmh, n_dmrs), mcs)


def small_model(bits):
    return NeuralReceiver(2, bits, channels=16, dilations=[[1, 1], [1, 2]]).to(sionna_config.device)


@pytest.mark.parametrize("mcs, n_dmrs, coded", [
    (7, 1, 3744),    # 144 subcarriers x 13 data symbols x 2 bits
    (7, 3, 3168),    # 144 x 11 x 2
    (13, 1, 7488),   # 144 x 13 x 4
])
@torch.no_grad()
def test_codeword_order_matches_transmitter(mcs, n_dmrs, coded):
    """Reading the sent symbols back through grid_to_codeword must give the codeword.

    A wrong order would still train (the loss only sees a permutation it could never
    learn as ~ln 2), so it is checked without any network.
    """
    from sionna.phy.mapping import Constellation, Demapper
    link = make_link(mcs, n_dmrs)
    x, bits = link.transmitter(4)
    labels = link.coded_bits(bits)
    assert labels.shape == (4, coded), f"ECHEC bits codes : obtenu {tuple(labels.shape)}, attendu (4, {coded})"
    demapper = Demapper("app", constellation=Constellation("qam", link.bits_per_symbol))
    llr = demapper(x[:, 0, 0].flatten(1), torch.tensor(1e-3))
    grid = llr.reshape(4, 14, 144, link.bits_per_symbol).permute(0, 3, 1, 2)
    codeword = link.grid_to_codeword(grid)
    wrong = int(((codeword > 0) != labels.bool()).sum())
    assert wrong == 0, f"ECHEC ordre des bits : {wrong} bits differents, attendu 0"
    decoded, crc = link.decode(codeword)
    assert torch.equal(decoded, bits) and bool(crc.all()), "ECHEC decodage du mot de code exact"


def test_pilot_grid_is_the_transmitted_dmrs():
    link = make_link(7)
    x, _ = link.transmitter(1)
    sent = x[0, 0, 0].clone()
    sent.flatten()[link.data_index] = 0
    assert torch.allclose(sent, link.pilots), "ECHEC grille DMRS : differente des pilotes emis"
    assert int((link.pilots.abs() > 0).any(dim=-1).sum()) == 1, "ECHEC : un seul symbole DMRS attendu"


@torch.no_grad()
def test_classical_llrs_reproduce_the_sionna_receiver():
    sionna_config.seed = 5
    link = make_link(7)
    bits, y, h, no = link.transmit(32, 0.0)
    for name in ("R0", "R1"):
        mine, _ = link.decode(link.classical_llrs(name, y, no, h))
        theirs, _ = link.receivers[name](y, no, h) if name == "R0" else link.receivers[name](y, no)
        assert torch.equal(mine, theirs), f"ECHEC {name} : LLR extraits differents du recepteur Sionna"


def test_full_model_size_and_output():
    link = make_link(13)
    model = NeuralReceiver(2, 4, **RAW["neural"]).to(sionna_config.device)
    params = count_parameters(model)
    assert 100_000 <= params <= 1_000_000, f"ECHEC taille : {params} parametres, attendu 1e5 a 1e6"
    _, y, _, no = link.transmit(2, torch.tensor([3.0, 9.0]))
    llrs = link.neural_llrs(model, y, no)
    assert llrs.shape == (2, 7488), f"ECHEC forme LLR : obtenu {tuple(llrs.shape)}, attendu (2, 7488)"
    assert torch.isfinite(llrs).all(), "ECHEC : LLR non finis"


def test_every_output_sees_the_pilots():
    # Gradient of one LLR, far from the DMRS (last symbol), with respect to the pilot symbol.
    model = NeuralReceiver(2, 2, **RAW["neural"]).eval()
    features = torch.randn(1, 11, 14, 144, requires_grad=True)
    model(features)[0, 0, 13, 72].backward()
    reach = int((features.grad[0, :, 2].abs().sum(0) > 0).sum())
    assert reach >= 48, f"ECHEC champ receptif : {reach} sous-porteuses du DMRS vues, attendu >= 48"


def test_network_learns_on_one_batch():
    torch.manual_seed(0)
    sionna_config.seed = 6
    link = make_link(7)
    bits, y, _, no = link.transmit(8, 10.0)
    labels = link.coded_bits(bits).float()
    model = small_model(2)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(60):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(link.neural_llrs(model, y, no), labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    # ln 2 = 0.693 is the loss of a receiver that knows nothing.
    assert loss.item() < 0.5, f"ECHEC apprentissage : perte {loss.item():.3f}, attendu < 0.5"


def test_checkpoint_round_trip(tmp_path):
    model = small_model(2).eval()
    save_checkpoint(tmp_path / "m.pt", model, 7, {"step": 3})
    loaded, info = load_checkpoint(tmp_path / "m.pt", 7, sionna_config.device)
    x = torch.randn(1, 11, 14, 144, device=sionna_config.device)
    assert torch.equal(model(x), loaded(x)) and info == {"step": 3}, "ECHEC : modele relu different"
    with pytest.raises(ValueError, match="MCS 7"):
        load_checkpoint(tmp_path / "m.pt", 13, "cpu")


def test_neural_receiver_joins_the_bler_step():
    link = make_link(7)
    with pytest.raises(ValueError, match="bits per symbol"):
        link.attach_neural(small_model(4))
    link.attach_neural(small_model(2))
    errors = link.step(4, 10.0)
    assert set(errors) == {"R0", "R1", "R2"}, f"ECHEC recepteurs : obtenu {sorted(errors)}"
    assert errors["R2"] == 4, f"ECHEC : un reseau non entraine doit tout perdre, obtenu {errors['R2']}/4"
