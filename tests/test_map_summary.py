"""Verdicts of the J3 map: the rules of docs/decisions.md, then a full synthetic condition."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_map.py"
spec = importlib.util.spec_from_file_location("summarize_map", SCRIPT)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


@pytest.mark.parametrize("r2, reference, ci, expected", [
    (True, True, [0.2, 0.4], "keeps its advantage"),
    (True, True, [-0.4, -0.2], "worse"),
    (True, True, [-0.1, 0.1], "no clear difference"),
    (False, True, None, "collapse"),
    (True, False, None, "only R2 works"),
    (False, False, None, "neither works"),
])
def test_verdict_rules(r2, reference, ci, expected):
    got = summary.verdict(r2, reference, ci)
    assert got == expected, f"ECHEC verdict : obtenu {got!r}, attendu {expected!r}"


def curve(first_snr):
    # 1 at the first SNR, 1e-2 two dB later: 10 % is crossed 1 dB after the first SNR.
    return [(first_snr, 100_000, 100_000), (first_snr + 2.0, 100_000, 1_000)]


def test_condition_with_a_gain_and_a_collapse():
    # 10 % at: R0 1 dB, R2 2 dB, R1 4 dB; R1b stays on a 50 % floor.
    counts = {"R0": curve(0.0), "R1": curve(3.0), "R2": curve(1.0),
              "R1b": [(0.0, 1000, 500), (12.0, 1000, 500)]}
    got = summary.summarize_condition(counts, np.random.default_rng(0))
    r1, r1b = got["R2_against"]["R1"], got["R2_against"]["R1b"]
    assert abs(r1["gain_db"] - 2.0) < 1e-9, f"ECHEC gain sur R1 : obtenu {r1['gain_db']}, attendu 2.0"
    assert r1["verdict"] == "keeps its advantage", f"ECHEC verdict R1 : obtenu {r1['verdict']!r}"
    assert r1b == {"gain_db": None, "ci95_db": None, "verdict": "only R2 works"}, f"ECHEC R1b : obtenu {r1b}"
    floor = got["receivers"]["R1b"]["bler_at_last_snr"]
    assert floor == 0.5, f"ECHEC plancher R1b : obtenu {floor}, attendu 0.5"


def test_sweep_that_starts_too_high_is_refused():
    # 5 % at the first SNR: the 10 % crossing is somewhere below, so no number can be given.
    with pytest.raises(ValueError, match="start the sweep lower"):
        summary.summarize_condition({"R0": [(0.0, 1000, 50), (12.0, 1000, 0)]}, np.random.default_rng(0))
