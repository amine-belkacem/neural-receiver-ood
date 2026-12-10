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
