"""Conditions of the J3 map, and the rule that decides which SNRs are measured."""

import importlib.util
from pathlib import Path

import yaml

from nrxood.config import load_config
from nrxood.link import ChannelCondition, train_condition
from nrxood.stats import BlerPoint
from nrxood.sweep import map_conditions, sweep

ROOT = Path(__file__).resolve().parents[1]
BASE = train_condition(load_config(ROOT / "configs" / "base.yaml"))
AXES = yaml.safe_load((ROOT / "configs" / "j3_map.yaml").read_text(encoding="utf-8"))["axes"]

spec = importlib.util.spec_from_file_location("run_map", ROOT / "scripts" / "run_map.py")
run_map = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_map)


def test_training_condition_is_measured_once():
    # 5 models + 6 speeds + 4 delay spreads + 3 pilot counts = 18 points. The training condition
    # is in three axes (CDL-C, 100 ns, 1 DMRS; speeds are fixed, so not there): 18 - 2 = 16 runs.
    conditions = map_conditions(BASE, AXES)
    assert len(conditions) == 16, f"ECHEC conditions distinctes : obtenu {len(conditions)}, attendu 16"
    places = conditions[BASE]
    expected = [("channel_model", "CDL-C"), ("delay_spread_ns", 100), ("num_dmrs_symbols", 1)]
    assert places == expected, f"ECHEC condition d'entrainement : obtenu {places}, attendu {expected}"


def test_each_condition_differs_on_one_axis_only():
    for condition, places in map_conditions(BASE, AXES).items():
        changed = {k for k, v in condition.__dict__.items() if v != BASE.__dict__[k]}
        changed = {"speed" if k.startswith("speed") else k for k in changed}
        assert len(changed) <= 1, f"ECHEC {places} : {changed} changent, attendu un seul axe"


def run_sweep(curve, stop=4.0):
    measured = []

    def measure(snr):
        measured.append(snr)
        return [BlerPoint("R2", snr, 1000, curve(snr), 0.0, 1.0)]

    list(sweep(measure, 0.0, stop, 1.0, stop_below=0.01))
    return measured


def test_sweep_stops_early_but_always_measures_the_last_snr():
    # 500 errors out of 1000 up to 1 dB, then 5 (0.5 % < 1 %) from 2 dB on: 3 dB is skipped.
    got = run_sweep(lambda snr: 500 if snr < 2 else 5)
    assert got == [0.0, 1.0, 2.0, 4.0], f"ECHEC SNR mesures : obtenu {got}, attendu [0, 1, 2, 4]"


def test_sweep_goes_to_the_end_on_an_error_floor():
    got = run_sweep(lambda snr: 200)
    assert got == [0.0, 1.0, 2.0, 3.0, 4.0], f"ECHEC SNR mesures : obtenu {got}, attendu [0, 1, 2, 3, 4]"


def test_interrupted_condition_is_run_again(tmp_path):
    # CDL-A reached its last SNR (12 dB), CDL-B was cut at 3 dB.
    path = tmp_path / "map.csv"
    lines = [",".join(run_map.CSV_FIELDS)]
    for model, snr in [("CDL-A", 0.0), ("CDL-A", 12.0), ("CDL-B", 3.0)]:
        lines.append(f"{model},1e-07,0.0,30.0,1,R2,{snr},512,100,0.195,0.16,0.23")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rows, done = run_map.keep_finished(path, 12.0)
    finished = run_map.condition_key(ChannelCondition("CDL-A", 100e-9, 0.0, 30.0, 1).__dict__)
    assert done == {finished}, f"ECHEC conditions finies : obtenu {done}, attendu {{{finished}}}"
    assert len(rows) == 2, f"ECHEC lignes gardees : obtenu {len(rows)}, attendu 2"
