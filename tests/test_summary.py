"""SNR-at-target interpolation, checked against a hand-computed crossing."""

import importlib.util
import math
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_bler.py"
spec = importlib.util.spec_from_file_location("summarize_bler", SCRIPT)
summary = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summary)


def test_crossing_is_interpolated_in_log_domain():
    # From 1e-1 at 2 dB to 1e-3 at 4 dB, log10(BLER) loses 1 per dB: 1e-2 is at 3 dB.
    got = summary.snr_at_target(np.array([2.0, 4.0]), np.array([1e-1, 1e-3]), 1e-2)
    assert abs(got - 3.0) < 1e-12, f"ECHEC SNR a 1e-2 : obtenu {got}, attendu 3.0"


def test_unreached_target_is_nan_not_extrapolated():
    got = summary.snr_at_target(np.array([0.0, 1.0]), np.array([1.0, 0.5]), 1e-1)
    assert math.isnan(got), f"ECHEC cible non atteinte : obtenu {got}, attendu NaN"


def test_gap_closed_by_the_neural_receiver():
    # Gap of 2 dB between R1 (3 dB) and R0 (1 dB).
    # R2 at 1.5 dB recovers 1.5 of the 2 dB; at 3.5 dB it loses 0.5 dB instead.
    for r2, expected in [(1.5, 0.75), (3.0, 0.0), (1.0, 1.0), (3.5, -0.25)]:
        got = summary.gap_closed(1.0, 3.0, r2)
        assert abs(got - expected) < 1e-12, f"ECHEC part de l'ecart, R2 a {r2} dB : obtenu {got}, attendu {expected}"


def test_summary_reports_r2_gain(tmp_path):
    # Every curve falls from 1e-1 to 1e-3 in 2 dB, so 1e-2 is crossed 1 dB after the first point:
    # R0 at 1 dB, R2 at 1.5 dB, R1 at 3 dB. Gain of R2 = 1.5 dB out of a 2 dB gap.
    path = tmp_path / "curve.csv"
    lines = ["receiver,snr_db,blocks,block_errors"]
    for name, start in [("R0", 0.0), ("R1", 2.0), ("R2", 0.5)]:
        lines += [f"{name},{start},100000,10000", f"{name},{start + 2},100000,100"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    entry = summary.summarize(path, [1e-2], None)["targets"]["0.01"]
    for key, expected in [("gain_R2_over_R1_db", 1.5), ("gap_closed", 0.75)]:
        assert abs(entry[key] - expected) < 1e-9, f"ECHEC {key} : obtenu {entry[key]}, attendu {expected}"
        low, high = entry[{"gain_R2_over_R1_db": "gain_ci95_db", "gap_closed": "gap_closed_ci95"}[key]]
        assert low < expected < high, f"ECHEC intervalle {key} : [{low}, {high}] ne contient pas {expected}"


def test_unbracketed_target_is_left_out(tmp_path):
    # BLER only goes from 1e-1 to 1e-3: 1e-2 is crossed, 1e-5 is not.
    path = tmp_path / "curve.csv"
    path.write_text("receiver,snr_db,blocks,block_errors\nR0,0,100000,10000\nR0,2,100000,100\n", encoding="utf-8")
    got = list(summary.summarize(path, [1e-2, 1e-5], None)["targets"])
    assert got == ["0.01"], f"ECHEC cibles resumees : obtenu {got}, attendu ['0.01']"


def test_point_without_error_counts_as_half_an_error():
    # 1e-1 at 0 dB, then 0 errors in 500 blocks at 1 dB, read as 0.5 / 500 = 1e-3.
    # log10 drops by 2 per dB, so 1e-2 is reached at 0.5 dB.
    snr, bler, blocks = np.array([0.0, 1.0]), np.array([1e-1, 0.0]), np.array([1000, 500])
    got = summary.snr_at_target(snr, bler, 1e-2, blocks)
    assert abs(got - 0.5) < 1e-12, f"ECHEC point sans erreur : obtenu {got}, attendu 0.5"
