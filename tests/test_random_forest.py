"""Focused checks for the RF dataset contract and safe artifact format."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from federation.autoimmune import load_dataset, simulate_clients, split_train_test
from federation.random_forest import (
    canonical_artifact_hash, export_forest, predict_proba_artifact, soft_vote,
)


def test_external_dataset_split_and_client_partition_are_deterministic():
    frame = load_dataset()
    train_a, test_a = split_train_test(frame, seed=29)
    train_b, test_b = split_train_test(frame, seed=29)
    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(test_a, test_b)
    clients_a = simulate_clients(train_a, n_clients=3, alpha=1.5, seed=29)
    clients_b = simulate_clients(train_a, n_clients=3, alpha=1.5, seed=29)
    assert [len(x) for x in clients_a] == [len(x) for x in clients_b]
    assert [x["Disease"].value_counts().to_dict() for x in clients_a] == [
        x["Disease"].value_counts().to_dict() for x in clients_b
    ]
    assert sum(map(len, clients_a)) == len(train_a)
    assert set(frame["Disease"].unique()) == set(train_a["Disease"].unique())
    assert set(frame["Disease"].unique()) == set(test_a["Disease"].unique())


def test_tree_artifact_matches_sklearn_and_aligns_missing_class(tmp_path):
    x = np.asarray([[0.0], [0.2], [0.8], [1.0]])
    y = np.asarray([0, 0, 2, 2])
    model = RandomForestClassifier(n_estimators=7, random_state=13).fit(x, y)
    path = tmp_path / "client.npz"
    export_forest(model, path, classes=["A", "B", "C"], feature_names=["x"], params={"n_estimators": 7})
    expected = np.zeros((len(x), 3))
    expected[:, model.classes_.astype(int)] = model.predict_proba(x)
    actual = predict_proba_artifact(path, x, ["A", "B", "C"])
    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(actual.sum(axis=1), 1)
    assert canonical_artifact_hash(path) == canonical_artifact_hash(path)


def test_soft_vote_uses_normalized_weights_and_rejects_bad_rows():
    p1 = np.asarray([[0.8, 0.2]])
    p2 = np.asarray([[0.2, 0.8]])
    np.testing.assert_allclose(soft_vote([p1, p2], [3, 1]), [[0.65, 0.35]])
    with pytest.raises(ValueError):
        soft_vote([np.asarray([[0.4, 0.4]])], [1])
    with pytest.raises(ValueError):
        soft_vote([p1], [-1])
