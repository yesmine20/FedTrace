"""Trace and certify a saved Random Forest Soft Voting ensemble in FedTrace."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from anchoring.service import AnchoringService
from federation.autoimmune import load_dataset, split_train_test
from federation.random_forest import (
    canonical_artifact_hash, manifest_hash, predict_proba_artifact, soft_vote,
)
from fingerprint import preprocessing_hash
from measures.autoimmune_experiments import _metrics


def anchor_rf_run(run_id: str, run_dir: str | Path, report: dict, *, backend: str = "local",
                  fabric_url: str = "http://localhost:3001") -> dict:
    """Anchor local artifacts before making and certifying the global ensemble."""
    run_dir = Path(run_dir)
    round_dir = run_dir / "r001"
    preprocess = json.loads((run_dir / "preprocess.json").read_text(encoding="utf-8"))
    prep_hash = preprocessing_hash(preprocess)
    classes = list(report["classes"])
    client_entries = list(report["local_artifacts"])
    artifacts = []
    for entry in client_entries:
        path = round_dir / entry["artifact"]
        digest = canonical_artifact_hash(path)
        artifacts.append({**entry, "path": path, "artifact_hash": digest})

    service = AnchoringService(run_id, backend=backend, fabric_url=fabric_url,
                               server_signer="rf_server")
    try:
        service.set_preprocessing(preprocess)
        root_contract = {
            "format": "fedtrace-rf-root-v1", "dataset": report["dataset"],
            "dataset_version": report["dataset_version"], "preprocess_hash": prep_hash,
            "classes": classes, "feature_names": report["feature_names"],
        }
        root_hash = manifest_hash(root_contract)
        root_tx = service.anchor_initial_model(
            {}, {"accuracy_6": 0.0, "accuracy_normal": 0.0}, digest=root_hash
        )
        if not root_tx:
            raise RuntimeError("Le modèle racine RF n'a pas été certifié.")

        updates = []
        for item in artifacts:
            cid = item["client_id"]
            tx = service.anchor_contribution(
                cid, 1, item["path"], item["n_samples"], artifact_hash=item["artifact_hash"]
            )
            if not tx:
                raise RuntimeError(f"La contribution de {cid} n'a pas été ancrée.")
            updates.append({"clinic_id": cid, "n_samples": item["n_samples"],
                            "artifact_hash": item["artifact_hash"], "artifact": item["artifact"]})
        service.ensure_round_contributions(1, [item["client_id"] for item in artifacts])

        total = sum(item["n_samples"] for item in artifacts)
        weights = [item["n_samples"] / total for item in artifacts]
        train, test = split_train_test(load_dataset(), seed=report["test_protocol"]["seed"])
        # Only the evaluator reads test labels. The server-side ensemble receives transformed rows.
        from federation.autoimmune import fit_preprocess_from_client_summaries, simulate_clients
        client_parts = simulate_clients(train, n_clients=len(artifacts),
                                        alpha=report["federation"]["partition_alpha"],
                                        seed=report["test_protocol"]["seed"])
        contract = fit_preprocess_from_client_summaries(client_parts)
        x_test = contract.transform(test)
        probabilities = [predict_proba_artifact(item["path"], x_test, classes) for item in artifacts]
        global_probabilities = soft_vote(probabilities, weights)
        label_to_id = {label: i for i, label in enumerate(classes)}
        y_test = test["Disease"].map(label_to_id).to_numpy(dtype=int)
        metrics = _metrics(y_test, global_probabilities, classes)

        manifest = {
            "format": "fedtrace-soft-voting-v1", "run_id": run_id,
            "dataset": report["dataset"], "dataset_version": report["dataset_version"],
            "round_id": "r001", "round_semantics": "independent local refit; no FedAvg parameter update",
            "client_provenance": "simulated partitions; dataset has no site column",
            "classes": classes, "feature_names": report["feature_names"],
            "preprocess_hash": prep_hash, "preprocess_contract": preprocess,
            "random_forest_params": report["selected_rf_params"],
            "aggregation": "soft_voting_sample_weighted", "weights": weights,
            "clients": [{k: v for k, v in item.items() if k in
                         ("client_id", "n_samples", "artifact", "artifact_hash", "classes")}
                        for item in artifacts],
            "metrics": {k: metrics[k] for k in ("accuracy", "precision_macro", "recall_macro",
                                                   "f1_macro", "f1_weighted", "log_loss",
                                                   "brier_multiclass", "ece_10_bins", "roc_auc_ovr_macro")},
        }
        digest = manifest_hash(manifest)
        payload = {"manifest": manifest, "model_hash": digest}
        global_path = round_dir / "global_model.json"
        global_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                               encoding="utf-8")
        record_metrics = {**manifest["metrics"], "accuracy_6": metrics["accuracy"]}
        tx = service.anchor_model(
            1, global_path, record_metrics, "rf_soft_voting",
            retained=[item["client_id"] for item in artifacts], discarded=[],
            clinic_ids=[item["client_id"] for item in artifacts],
            strategy_params={"weight_method": "n_samples", "n_clients": len(artifacts),
                             "artifact_format": "fedtrace-rf-arrays-v1"},
            digest=digest,
        )
        if not tx:
            raise RuntimeError("Le manifeste Soft Voting n'a pas été certifié.")
        result = {"root_hash": root_hash, "root_transaction": root_tx,
                  "model_hash": digest, "model_transaction": tx,
                  "preprocess_hash": prep_hash, "metrics": metrics}
        (round_dir / "certification.json").write_text(
            json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        return result
    finally:
        service.close()
