"""Vérifications de bout en bout du serveur et de ses processus clients."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from federation.server import run_federation
from federation.params_io import load_params


ROOT = Path(__file__).resolve().parents[1]
CLINICS = ("clinic_1", "clinic_2", "clinic_3")
SAMPLE_COUNTS = {
    clinic: len(pd.read_csv(ROOT / "data" / clinic / f"{clinic}.csv"))
    for clinic in CLINICS
}


def run_dir(run_id):
    return ROOT / "offchain" / "runs" / run_id


def assert_global_is_weighted_average(run_id, round_index, retained):
    folder = run_dir(run_id) / f"r{round_index:03d}"
    total = sum(SAMPLE_COUNTS[clinic] for clinic in retained)
    expected_w = sum(
        SAMPLE_COUNTS[clinic] * load_params(folder / f"{clinic}.npz")["W"]
        for clinic in retained
    ) / total
    expected_b = sum(
        SAMPLE_COUNTS[clinic] * load_params(folder / f"{clinic}.npz")["b"]
        for clinic in retained
    ) / total
    actual = load_params(folder / "global_model.npz")
    assert np.allclose(actual["W"], expected_w, rtol=1e-12, atol=1e-12)
    assert np.allclose(actual["b"], expected_b, rtol=1e-12, atol=1e-12)


def test_three_clients_multiround_fedavg_and_same_seed_reproduce():
    runs = [
        run_federation(n_rounds=2, seed=123, anchor=False,
                       update_latest_history=False),
        run_federation(n_rounds=2, seed=123, anchor=False,
                       update_latest_history=False),
    ]
    first, second = (run_dir(run_id) for run_id in runs)

    history = json.loads((first / "history.json").read_text(encoding="utf-8"))
    assert [row["round"] for row in history] == [0, 1, 2]
    for round_index in (1, 2):
        folder_a = first / f"r{round_index:03d}"
        folder_b = second / f"r{round_index:03d}"
        for clinic in CLINICS:
            local_a = folder_a / f"{clinic}.npz"
            local_b = folder_b / f"{clinic}.npz"
            assert local_a.is_file() and local_b.is_file()
            params_a, params_b = load_params(local_a), load_params(local_b)
            assert np.array_equal(params_a["W"], params_b["W"])
            assert np.array_equal(params_a["b"], params_b["b"])
        global_a = load_params(folder_a / "global_model.npz")
        global_b = load_params(folder_b / "global_model.npz")
        assert np.array_equal(global_a["W"], global_b["W"])
        assert np.array_equal(global_a["b"], global_b["b"])
        assert_global_is_weighted_average(runs[0], round_index, CLINICS)


def test_poisoned_fedavg_includes_all_clinics_and_robust_discards_outlier():
    attack = {
        "type": "sign_inversion", "clinic_id": "clinic_3",
        "start_round": 1, "end_round": 1, "strength": 10,
    }
    fedavg_run = run_federation(
        n_rounds=1, seed=42, strategy="fedavg", attack=attack,
        anchor=False, update_latest_history=False,
    )
    robust_run = run_federation(
        n_rounds=1, seed=42, strategy="robust_median", tau=3.0,
        attack=attack, anchor=False, update_latest_history=False,
    )

    fedavg_history = json.loads(
        (run_dir(fedavg_run) / "history.json").read_text(encoding="utf-8")
    )[1]
    assert fedavg_history["retained"] == list(CLINICS)
    assert fedavg_history["discarded"] == []
    assert_global_is_weighted_average(fedavg_run, 1, CLINICS)

    robust_history = json.loads(
        (run_dir(robust_run) / "history.json").read_text(encoding="utf-8")
    )[1]
    assert "clinic_3" in [item["clinic_id"] for item in robust_history["discarded"]]
    assert "clinic_3" not in robust_history["retained"]
    assert_global_is_weighted_average(robust_run, 1, robust_history["retained"])
