"""Aggregate, anchor, and certify a multi-round RF soft-voting run."""
from __future__ import annotations

import json
from pathlib import Path

from anchoring.service import AnchoringService
from federation.autoimmune import PreprocessContract, load_dataset, split_train_test
from federation.random_forest import (
    canonical_artifact_hash, manifest_hash, median_vote,
    predict_proba_artifact, soft_vote,
)
from fingerprint import preprocessing_hash
from measures.autoimmune_experiments import _metrics


def _anchor_failure(service: AnchoringService, key: str, label: str) -> RuntimeError:
    state = service.queue.get(key) or {}
    detail = state.get("last_error") or f"état={state.get('status', 'absent')}"
    return RuntimeError(f"{label} non certifié ({detail}). Voir la file {service.queue_path}.")


def anchor_rf_run(
    run_id: str,
    run_dir: str | Path,
    report: dict,
    *,
    backend: str = "local",
    fabric_url: str = "http://localhost:3001",
    aggregation: str = "probability_median",
) -> dict:
    """Anchor each round's latest local forests before its global vote."""
    if aggregation not in {"probability_median", "soft_voting_sample_weighted"}:
        raise ValueError(f"Agrégation RF inconnue : {aggregation}")

    run_dir = Path(run_dir)
    preprocess = json.loads((run_dir / "preprocess.json").read_text(encoding="utf-8"))
    prep_hash = preprocessing_hash(preprocess)
    classes = list(report["classes"])
    n_rounds = int(report["federation"]["n_rounds"])
    round_artifacts = report["round_artifacts"]
    contract = PreprocessContract.from_dict(preprocess)
    _, test = split_train_test(load_dataset(), seed=report["test_protocol"]["seed"])
    x_test = contract.transform(test)
    label_to_id = {label: i for i, label in enumerate(classes)}
    y_test = test["Disease"].map(label_to_id).to_numpy(dtype=int)

    service = AnchoringService(
        run_id, backend=backend, fabric_url=fabric_url, server_signer="rf_server"
    )
    try:
        service.set_preprocessing(preprocess)
        root_contract = {
            "format": "fedtrace-rf-root-v1",
            "dataset": report["dataset"],
            "dataset_version": report["dataset_version"],
            "preprocess_hash": prep_hash,
            "classes": classes,
            "feature_names": report["feature_names"],
        }
        root_hash = manifest_hash(root_contract)
        root_tx = service.anchor_initial_model(
            {}, {"accuracy_6": 0.0, "accuracy_normal": 0.0}, digest=root_hash
        )
        if not root_tx:
            raise _anchor_failure(service, "model:r000", "La racine RF r000")

        round_certificates: dict[str, dict] = {}
        for round_index in range(1, n_rounds + 1):
            round_name = f"r{round_index:03d}"
            round_dir = run_dir / round_name
            entries = round_artifacts[round_name]
            artifacts = []
            for entry in entries:
                path = round_dir / entry["artifact"]
                digest = canonical_artifact_hash(path)
                artifacts.append({**entry, "path": path, "artifact_hash": digest})

            for item in artifacts:
                cid = item["client_id"]
                tx = service.anchor_contribution(
                    cid, round_index, item["path"], item["n_samples"],
                    artifact_hash=item["artifact_hash"], base_model_hash=service.parent_hash,
                )
                if not tx:
                    raise _anchor_failure(
                        service, f"{round_name}:{cid}", f"Contribution RF {cid} de {round_name}"
                    )

            clinic_ids = [item["client_id"] for item in artifacts]
            service.ensure_round_contributions(round_index, clinic_ids)

            client_counts = [int(item["n_samples"]) for item in artifacts]
            weights = [count / sum(client_counts) for count in client_counts]
            local_probabilities = [
                predict_proba_artifact(item["path"], x_test, classes) for item in artifacts
            ]
            if aggregation == "probability_median":
                global_probabilities = median_vote(local_probabilities)
            else:
                global_probabilities = soft_vote(local_probabilities, client_counts)
            metrics = _metrics(y_test, global_probabilities, classes)

            round_metrics = report["round_metrics"][round_name]
            manifest = {
                "format": "fedtrace-soft-voting-v1",
                "run_id": run_id,
                "dataset": report["dataset"],
                "dataset_version": report["dataset_version"],
                "round_id": round_name,
                "parent_round_id": service.parent_round,
                "round_semantics": "round 1 uses labeled client data; later rounds use the previous globally aggregated probabilities as teacher for filtered local pseudo-labeling",
                "global_feedback": "federated distillation via prior-round globally aggregated probabilities and pseudo-labels",
                "teacher_round_id": f"r{round_index - 1:03d}" if round_index > 1 else None,
                "pseudo_label_threshold": round_metrics["pseudo_label_threshold"],
                "pseudo_labeled_counts": round_metrics["pseudo_labels_by_client"],
                "client_provenance": "simulated partitions; dataset has no site column",
                "classes": classes,
                "feature_names": report["feature_names"],
                "preprocess_hash": prep_hash,
                "preprocess_contract": preprocess,
                "random_forest_params": report["selected_rf_params"],
                "round_tree_count_per_client": round_metrics["trees_per_client"],
                "aggregation": aggregation,
                "clients": [{
                    key: value for key, value in item.items()
                    if key in ("client_id", "n_samples", "pseudo_labeled_count", "effective_training_samples",
                               "artifact", "artifact_hash", "classes")
                } for item in artifacts],
                "metrics": {key: metrics[key] for key in (
                    "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted",
                    "log_loss", "brier_multiclass", "ece_10_bins", "roc_auc_ovr_macro",
                )},
            }
            if aggregation == "soft_voting_sample_weighted":
                manifest["weights"] = weights

            digest = manifest_hash(manifest)
            payload = {"manifest": manifest, "model_hash": digest}
            global_path = round_dir / "global_model.json"
            global_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
            record_metrics = {**manifest["metrics"], "accuracy_6": metrics["accuracy"]}
            tx = service.anchor_model(
                round_index, global_path, record_metrics, f"rf_{aggregation}",
                retained=clinic_ids, discarded=[], clinic_ids=clinic_ids,
                strategy_params={
                    "aggregation": aggregation,
                    "n_clients": len(artifacts),
                    "round_tree_count_per_client": round_metrics["trees_per_client"],
                    "teacher_round_id": f"r{round_index - 1:03d}" if round_index > 1 else None,
                    "pseudo_label_threshold": round_metrics["pseudo_label_threshold"],
                    "artifact_format": "fedtrace-rf-arrays-v1",
                },
                digest=digest,
            )
            if not tx:
                raise _anchor_failure(service, f"model:{round_name}", f"Modèle RF {round_name}")

            certificate = {
                "round_id": round_name,
                "parent_round_id": manifest["parent_round_id"],
                "model_hash": digest,
                "model_transaction": tx,
                "metrics": metrics,
                "aggregation": aggregation,
            }
            (round_dir / "certification.json").write_text(
                json.dumps(certificate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            round_certificates[round_name] = certificate

        return {
            "root_hash": root_hash,
            "root_transaction": root_tx,
            "rounds": round_certificates,
            "preprocess_hash": prep_hash,
            "aggregation": aggregation,
        }
    finally:
        service.close()
