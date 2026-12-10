"""Wilson interval and Monte-Carlo stopping rule. Expected values computed by hand."""

import pytest

from nrxood.stats import simulate_bler_point, wilson_interval


def check(name, got, expected, tol):
    assert abs(got - expected) <= tol, f"ECHEC {name} : obtenu {got}, attendu {expected} (tolerance {tol})"


def test_wilson_10_errors_in_1000():
    # z = 1.959964, z^2/n = 0.0038415, p = 0.01
    # center = (0.01 + 0.0019207) / 1.0038415 = 0.0118751
    # half   = 1.959964 * sqrt(0.01*0.99/1000 + 0.0038415/4000) / 1.0038415
    #        = 1.959964 * 0.0032955 / 1.0038415 = 0.0064344
    low, high = wilson_interval(10, 1000, 0.95)
    check("borne basse", low, 0.0054407, 1e-6)
    check("borne haute", high, 0.0183095, 1e-6)


def test_wilson_zero_errors():
    # p = 0 -> low = 0, high = (z^2/n) / (1 + z^2/n) = 0.0384146 / 1.0384146 = 0.0369935
    low, high = wilson_interval(0, 100, 0.95)
    check("borne basse", low, 0.0, 1e-12)   # float rounding of center - half
    check("borne haute", high, 0.0369935, 1e-6)


def test_wilson_contains_point_estimate():
    for k, n in [(1, 10), (50, 100), (99, 100), (100, 100)]:
        low, high = wilson_interval(k, n)
        assert low <= k / n <= high, f"ECHEC {k}/{n} : intervalle [{low}, {high}] ne contient pas {k / n}"


@pytest.mark.parametrize("k, n, conf", [(-1, 10, 0.95), (11, 10, 0.95), (1, 0, 0.95), (1, 10, 1.0)])
def test_wilson_rejects_bad_input(k, n, conf):
    with pytest.raises(ValueError):
        wilson_interval(k, n, conf)


def test_stopping_rule_waits_for_slowest_receiver():
    # A always errs, B errs on 1 block per batch of 10: B needs 5 batches to reach 5 errors.
    def step(batch, snr):
        return {"A": batch, "B": 1}

    points = {p.receiver: p for p in simulate_bler_point(step, 0.0, 10, 5, 1000)}
    check("blocs simules", points["B"].blocks, 50, 0)
    check("erreurs B", points["B"].block_errors, 5, 0)
    check("BLER A", points["A"].bler, 1.0, 0.0)


def test_stopping_rule_caps_at_max_blocks():
    points = simulate_bler_point(lambda b, s: {"A": 0}, 0.0, 100, 10, 1000)
    check("blocs simules", points[0].blocks, 1000, 0)
    check("erreurs", points[0].block_errors, 0, 0)


@pytest.mark.parametrize("n", [512, 1000, 3072, 100_352])
def test_wilson_bounds_are_exact_at_the_extremes(n):
    # p = 1: (1 + z2/2n + z2/2n) / (1 + z2/n) = 1 exactly, and symmetrically 0 for p = 0.
    # In floating point 512/512 came out as 1 - 1e-16, below the estimate itself, which
    # made matplotlib refuse the error bar at the end of the first J1 run.
    _, high = wilson_interval(n, n)
    low, _ = wilson_interval(0, n)
    check(f"borne haute {n}/{n}", high, 1.0, 0.0)
    check(f"borne basse 0/{n}", low, 0.0, 0.0)
