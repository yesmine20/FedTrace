"""Reproducible central, local and Soft Voting Random Forest experiments."""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score,
    log_loss, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge

from federation.autoimmune import (
    CATEGORICAL_FEATURES, DATASET_PATH, FEATURES, NUMERIC_FEATURES, TARGET,
    class_counts, fit_preprocess_from_client_summaries, load_dataset,
    simulate_clients, split_train_test,
)
from federation.random_forest import (
    canonical_artifact_hash, export_forest, manifest_hash, median_vote,
    predict_proba_artifact, soft_vote,
)
from fingerprint import preprocessing_hash

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "offchain" / "runs"
PARAM_DISTRIBUTIONS = {
    "forest__n_estimators": [150, 300],
    "forest__max_depth": [None, 12, 24],
    "forest__min_samples_split": [2, 5],
    "forest__min_samples_leaf": [1, 2, 5],
    "forest__max_features": ["sqrt", 0.7],
    "forest__class_weight": [None, "balanced_subsample"],
}


def _default_anchor_settings() -> tuple[str, str]:
    config_path = ROOT / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    backend = os.environ.get("FEDTRACE_BACKEND") or config.get("anchor_backend", "local")
    fabric_url = os.environ.get("FEDTRACE_FABRIC_URL") or config.get(
        "fabric_url", "http://localhost:3001"
    )
    return backend, fabric_url


def _pipeline(params: dict | None = None, seed: int = 42):
    num = SimpleImputer(strategy="mean")
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])
    prep = ColumnTransformer([
        ("numeric", num, list(NUMERIC_FEATURES)),
        ("categorical", cat, list(CATEGORICAL_FEATURES)),
    ])
    forest = RandomForestClassifier(random_state=seed, n_jobs=-1, **(params or {}))
    return Pipeline([("preprocess", prep), ("forest", forest)])


def _notebook_reference(train: pd.DataFrame, test: pd.DataFrame, y_train: np.ndarray,
                        y_test: np.ndarray, class_names: list[str], seed: int) -> dict:
    """Reproduce the notebook's MICE + one-hot + RF(200) recipe on this fixed split."""
    num = IterativeImputer(estimator=BayesianRidge(), max_iter=20, random_state=42,
                           initial_strategy="median")
    cat = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", drop="first")),
    ])
    prep = ColumnTransformer([
        ("numeric", num, list(NUMERIC_FEATURES)),
        ("categorical", cat, list(CATEGORICAL_FEATURES)),
    ])
    xtr = prep.fit_transform(train[list(FEATURES)])
    xte = prep.transform(test[list(FEATURES)])
    model = RandomForestClassifier(n_estimators=200, max_depth=None, random_state=seed, n_jobs=-1)
    model.fit(xtr, y_train)
    probs = np.zeros((len(test), len(class_names)), dtype=np.float64)
    probs[:, np.asarray(model.classes_, dtype=int)] = model.predict_proba(xte)
    return _metrics(y_test, probs, class_names)


def _metrics(y_true: np.ndarray, probabilities: np.ndarray, class_names: list[str]) -> dict:
    codes = np.arange(len(class_names))
    y_pred = probabilities.argmax(axis=1)
    report = classification_report(
        y_true, y_pred, labels=codes, target_names=class_names,
        output_dict=True, zero_division=0,
    )
    onehot = np.eye(len(class_names))[y_true]
    confidence = probabilities.max(axis=1)
    correct = (y_pred == y_true).astype(float)
    ece = 0.0
    for lower in np.linspace(0, 0.9, 10):
        mask = (confidence >= lower) & (confidence < lower + 0.1)
        if mask.any():
            ece += float(mask.mean() * abs(correct[mask].mean() - confidence[mask].mean()))
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=codes, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=codes, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=codes, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, labels=codes, average="weighted", zero_division=0)),
        "log_loss": float(log_loss(y_true, probabilities, labels=codes)),
        "brier_multiclass": float(np.mean(np.sum((probabilities - onehot) ** 2, axis=1))),
        "ece_10_bins": ece,
        "roc_auc_ovr_macro": float(roc_auc_score(y_true, probabilities, labels=codes, multi_class="ovr", average="macro")),
        "recall_by_class": {name: float(report[name]["recall"]) for name in class_names},
        "precision_by_class": {name: float(report[name]["precision"]) for name in class_names},
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=codes).tolist(),
    }
    return result


def _align(probs: np.ndarray, model_classes: np.ndarray, n_classes: int) -> np.ndarray:
    aligned = np.zeros((len(probs), n_classes), dtype=np.float64)
    aligned[:, np.asarray(model_classes, dtype=int)] = probs
    row_sum = aligned.sum(axis=1, keepdims=True)
    return np.divide(aligned, row_sum, out=np.zeros_like(aligned), where=row_sum > 0)


def _split_local_label_pool(part: pd.DataFrame, *, seed: int, client_index: int,
                            class_to_code: dict[str, int], contract) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Keep a deterministic, label-hidden local pool for round-to-round distillation."""
    unlabeled_features = []
    rng = np.random.default_rng(seed + 1009 * (client_index + 1))
    indices = rng.permutation(part.index.to_numpy())
    pool_size = min(max(1, int(round(len(indices) * 0.2))), max(0, len(indices) - 1))
    pool_indices, train_indices = indices[:pool_size], indices[pool_size:]
    labeled = part.loc[train_indices].copy() if len(train_indices) else part.iloc[0:0]
    if len(pool_indices):
        # Deliberately drop Disease here; the client trainer never sees these labels.
        unlabeled_features.append(part.loc[pool_indices, list(FEATURES)].copy())
    unlabeled = (pd.concat(unlabeled_features).sort_index() if unlabeled_features
                 else pd.DataFrame(columns=list(FEATURES)))
    x_labeled = contract.transform(labeled)
    y_labeled = labeled["Disease"].map(class_to_code).to_numpy(dtype=int)
    x_pool = contract.transform(unlabeled)
    return x_labeled, y_labeled, x_pool, np.ones(len(y_labeled), dtype=float)


def _summary(rows: list[dict]) -> dict:
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted",
            "log_loss", "brier_multiclass", "ece_10_bins", "roc_auc_ovr_macro"]
    return {
        key: {"mean": float(np.mean([r[key] for r in rows])),
              "stdev": float(np.std([r[key] for r in rows]))}
        for key in keys
    }


def _print_metric_details(label: str, metrics: dict, *, confusion: bool = False) -> None:
    print(
        f"  {label}: accuracy={metrics['accuracy']:.4f} "
        f"precision_macro={metrics['precision_macro']:.4f} "
        f"recall_macro={metrics['recall_macro']:.4f} f1_macro={metrics['f1_macro']:.4f}",
        flush=True,
    )
    recalls = ", ".join(
        f"{name}={value:.3f}" for name, value in metrics["recall_by_class"].items()
    )
    print(f"    recall par classe: {recalls}", flush=True)
    if confusion:
        print("    matrice de confusion (réel x prédit):", flush=True)
        for row in metrics["confusion_matrix"]:
            print("      " + " ".join(f"{int(value):5d}" for value in row), flush=True)


def run_experiments(*, seed: int = 42, model_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
                    n_clients: int = 3, alpha: float = 1.5, n_iter: int = 8,
                    cv_folds: int = 3, run_id: str | None = None, anchor: bool = True,
                    backend: str = "local", fabric_url: str = "http://localhost:3001",
                    n_rounds: int = 5, aggregation: str = "probability_median") -> dict:
    if n_rounds < 2:
        raise ValueError("Une campagne RF conforme au cahier des charges doit contenir au moins 2 rounds.")
    if n_clients < 1:
        raise ValueError("Le nombre de clients doit être positif.")
    if anchor and n_clients != 3:
        raise ValueError("Le parcours RF certifié est configuré pour exactement trois cliniques.")
    if aggregation not in {"probability_median", "soft_voting_sample_weighted"}:
        raise ValueError(f"Agrégation RF inconnue : {aggregation}")
    if aggregation == "probability_median" and n_clients < 3:
        raise ValueError("La médiane robuste requiert au moins trois cliniques.")
    print(f"Dataset : {DATASET_PATH}", flush=True)
    frame = load_dataset(DATASET_PATH)
    train, test = split_train_test(frame, seed=seed)
    client_parts = simulate_clients(train, n_clients=n_clients, alpha=alpha, seed=seed)
    classes = sorted(train["Disease"].unique())
    print(
        f"Split indépendant : train={len(train)}, test={len(test)}; "
        f"clients={n_clients}; rounds={n_rounds}; aggregation={aggregation}; seed={seed}",
        flush=True,
    )
    print("Répartition locale :", flush=True)
    for index, part in enumerate(client_parts, start=1):
        counts = part["Disease"].value_counts().reindex(classes, fill_value=0).to_dict()
        print(f"  rf_simulated_client_{index}: n={len(part)}, classes={counts}", flush=True)
    class_to_code = {name: i for i, name in enumerate(classes)}
    y_train = train["Disease"].map(class_to_code).to_numpy(dtype=int)
    y_test = test["Disease"].map(class_to_code).to_numpy(dtype=int)

    # CV fits imputers and encoders inside each fold; the final test is not used here.
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    print(
        f"Recherche des hyperparamètres: {n_iter} configurations, CV={cv_folds}, "
        "scoring=macro-F1 (jeu de test exclu)", flush=True,
    )
    search = RandomizedSearchCV(
        _pipeline(seed=seed), PARAM_DISTRIBUTIONS, n_iter=n_iter,
        scoring="f1_macro", cv=cv, random_state=seed, n_jobs=1,
        refit=True, return_train_score=True, verbose=1,
    )
    search.fit(train[list(FEATURES)], y_train)
    best_params = {key.split("__", 1)[1]: value for key, value in search.best_params_.items()}
    print(f"Meilleurs paramètres RF: {best_params}", flush=True)

    contract = fit_preprocess_from_client_summaries(client_parts)
    x_test = contract.transform(test)
    central_params = {**best_params, "n_estimators": int(best_params["n_estimators"])}
    class_codes = np.arange(len(classes))
    per_seed: dict[str, list[dict]] = {}
    seed42_artifacts: dict = {"rounds": {}}
    first_seed_round_metrics: dict[str, dict] = {}
    importances = []

    for model_seed in model_seeds:
        detailed_seed = model_seed == model_seeds[0]
        print(
            f"\nÉvaluation avec la graine modèle {model_seed}"
            + (" (artefacts sauvegardés et matrices détaillées)" if detailed_seed else ""),
            flush=True,
        )
        reference_metrics = _notebook_reference(train, test, y_train, y_test, classes, model_seed)
        central = RandomForestClassifier(**central_params, random_state=model_seed, n_jobs=-1)
        x_train = contract.transform(train)
        central.fit(x_train, y_train)
        central_probs = _align(central.predict_proba(x_test), central.classes_, len(classes))
        client_models, client_probs, counts, labeled_counts = [], [], [], []
        local_x_y = []
        for idx, part in enumerate(client_parts):
            x_local, y_local, x_pool, _ = _split_local_label_pool(
                part, seed=seed, client_index=idx, class_to_code=class_to_code, contract=contract
            )
            local_x_y.append((x_local, y_local, x_pool))
            counts.append(len(part))
            labeled_counts.append(len(y_local))
            client_models.append(None)

        final_round_probabilities = {}
        for round_index in range(1, n_rounds + 1):
            pseudo_label_counts = [0] * n_clients
            print(f"  Round r{round_index:03d}/{n_rounds:03d}", flush=True)
            round_probabilities = []
            previous_models = client_models
            new_models = []
            for client_index, (x_local, y_local, x_pool) in enumerate(local_x_y, start=1):
                fit_x, fit_y = x_local, y_local
                sample_weight = np.ones(len(y_local), dtype=float)
                if round_index > 1 and len(x_pool):
                    teacher_probabilities = [
                        _align(model.predict_proba(x_pool), model.classes_, len(classes))
                        for model in previous_models
                    ]
                    if aggregation == "probability_median":
                        teacher = median_vote(teacher_probabilities)
                    else:
                        teacher = soft_vote(teacher_probabilities, counts)
                    confidence = teacher.max(axis=1)
                    selected = confidence >= 0.50
                    pseudo_y = teacher.argmax(axis=1)
                    pseudo_label_counts[client_index - 1] = int(selected.sum())
                    if selected.any():
                        fit_x = np.concatenate([x_local, x_pool[selected]], axis=0)
                        fit_y = np.concatenate([y_local, pseudo_y[selected]], axis=0)
                        sample_weight = np.concatenate([sample_weight, confidence[selected]])
                model = RandomForestClassifier(
                    **best_params, random_state=model_seed + client_index, n_jobs=-1
                )
                model.fit(fit_x, fit_y, sample_weight=sample_weight)
                new_models.append(model)
                round_probabilities.append(
                    _align(model.predict_proba(x_test), model.classes_, len(classes))
                )
                print(
                    f"    rf_simulated_client_{client_index}: entraîné, "
                    f"arbres={len(model.estimators_)}, exemples étiquetés={len(y_local)}, "
                    f"pseudo-labels={pseudo_label_counts[client_index - 1]}",
                    flush=True,
                )
            client_models = new_models
            local_round_metrics = {
                f"rf_simulated_client_{index+1}": _metrics(y_test, probabilities, classes)
                for index, probabilities in enumerate(round_probabilities)
            }
            equal_round = soft_vote(round_probabilities, [1.0] * n_clients)
            weighted_round = soft_vote(round_probabilities, counts)
            median_round = median_vote(round_probabilities) if n_clients >= 3 else None
            round_id = f"r{round_index:03d}"
            round_metrics = {
                "soft_voting_equal": _metrics(y_test, equal_round, classes),
                "soft_voting_sample_weighted": _metrics(y_test, weighted_round, classes),
                "soft_voting_probability_median": (
                    _metrics(y_test, median_round, classes) if median_round is not None else None
                ),
                "local_by_client": local_round_metrics,
                "client_sample_counts": counts,
                "labeled_sample_counts": labeled_counts,
                "pseudo_labels_by_client": pseudo_label_counts.copy(),
                "pseudo_label_threshold": 0.50,
                "trees_per_client": int(best_params["n_estimators"]),
            }
            for client_id, metrics in local_round_metrics.items():
                _print_metric_details(client_id, metrics, confusion=detailed_seed)
            _print_metric_details(
                "Soft Voting pondéré", round_metrics["soft_voting_sample_weighted"],
                confusion=detailed_seed,
            )
            if round_metrics["soft_voting_probability_median"] is not None:
                _print_metric_details(
                    "Médiane robuste", round_metrics["soft_voting_probability_median"],
                    confusion=detailed_seed,
                )
            final_round_probabilities = {
                "equal": equal_round, "weighted": weighted_round, "median": median_round,
            }
            if model_seed == model_seeds[0]:
                first_seed_round_metrics[round_id] = round_metrics
                seed42_artifacts["rounds"][round_id] = copy.deepcopy(client_models)

        client_probs = round_probabilities
        equal_probs = final_round_probabilities["equal"]
        weighted_probs = final_round_probabilities["weighted"]
        median_probs = final_round_probabilities["median"]
        per_seed[str(model_seed)] = {
            "notebook_reference": reference_metrics,
            "centralized": _metrics(y_test, central_probs, classes),
            "local_by_client": {
                f"simulated_client_{i+1}": _metrics(y_test, prob, classes)
                for i, prob in enumerate(client_probs)
            },
            "soft_voting_equal": _metrics(y_test, equal_probs, classes),
            "soft_voting_sample_weighted": _metrics(y_test, weighted_probs, classes),
            "soft_voting_probability_median": (
                _metrics(y_test, median_probs, classes) if median_probs is not None else None
            ),
            "client_sample_counts": counts,
            "client_weights_equal": [1.0 / n_clients] * n_clients,
            "client_weights_sample_weighted": [n / sum(counts) for n in counts],
        }
        importances.append(central.feature_importances_)
        if model_seed == model_seeds[0]:
            seed42_artifacts["central"] = central
            seed42_artifacts["clients"] = client_models
            seed42_artifacts["probabilities_equal"] = equal_probs
            seed42_artifacts["probabilities_weighted"] = weighted_probs
            seed42_artifacts["probabilities_median"] = median_probs

    model_names = ["notebook_reference", "centralized", "soft_voting_equal", "soft_voting_sample_weighted"]
    if n_clients >= 3:
        model_names.append("soft_voting_probability_median")
    summaries = {}
    for name in model_names:
        metrics = [per_seed[str(s)][name] for s in model_seeds]
        summaries[name] = _summary(metrics)
        summaries[name]["recall_by_class_mean"] = {
            label: float(np.mean([m["recall_by_class"][label] for m in metrics])) for label in classes
        }
        summaries[name]["recall_by_class_stdev"] = {
            label: float(np.std([m["recall_by_class"][label] for m in metrics])) for label in classes
        }
    for idx in range(n_clients):
        name = f"local_simulated_client_{idx+1}"
        metrics = [per_seed[str(s)]["local_by_client"][f"simulated_client_{idx+1}"] for s in model_seeds]
        summaries[name] = _summary(metrics)
        summaries[name]["recall_by_class_mean"] = {
            label: float(np.mean([m["recall_by_class"][label] for m in metrics])) for label in classes
        }

    run_id = run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_rf_soft_voting")
    run_dir = RUNS / run_id
    if run_dir.exists():
        raise FileExistsError(f"Le run existe déjà : {run_dir}")
    run_dir.mkdir(parents=True)
    round_dirs = {}
    for round_index in range(1, n_rounds + 1):
        round_id = f"r{round_index:03d}"
        round_dirs[round_id] = run_dir / round_id
        round_dirs[round_id].mkdir()
    preprocess = contract.as_dict()
    (run_dir / "preprocess.json").write_text(json.dumps(preprocess, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    first_round_dir = round_dirs["r001"]
    round_artifacts = {}
    for round_id, models in seed42_artifacts["rounds"].items():
        current_dir = round_dirs[round_id]
        entries = []
        for idx, model in enumerate(models):
            cid = f"rf_simulated_client_{idx+1}"
            path = current_dir / f"{cid}.npz"
            meta = export_forest(
                model, path, classes=classes, feature_names=list(contract.feature_names),
                params={**best_params, "n_estimators": len(model.estimators_)},
            )
            pseudo_count = int(first_seed_round_metrics[round_id]["pseudo_labels_by_client"][idx])
            entries.append({"client_id": cid, "n_samples": len(client_parts[idx]),
                            "pseudo_labeled_count": pseudo_count,
                            "effective_training_samples": int(first_seed_round_metrics[round_id]["labeled_sample_counts"][idx] + pseudo_count),
                            "artifact": path.name, "classes": meta["classes"],
                            "n_estimators": len(model.estimators_)})
        round_artifacts[round_id] = entries
    client_metas = round_artifacts["r001"]
    central_meta = export_forest(
        seed42_artifacts["central"], first_round_dir / "central_rf.npz",
        classes=classes, feature_names=list(contract.feature_names), params=central_params,
    )

    output = {
        "run_id": run_id, "dataset": "doi:10.7910/DVN/VM4OR3", "dataset_version": 3,
        "dataset_path": str(DATASET_PATH.relative_to(ROOT)),
        "test_protocol": {"method": "stratified holdout", "test_size": 0.2, "seed": seed,
                          "n_train": len(train), "n_test": len(test),
                          "exact_duplicates": int(frame.duplicated().sum()),
                          "source_or_patient_id_available": False,
                          "client_sources": "simulated; not clinical institutions"},
        "dataset_audit": {
            "rows": len(frame), "columns": list(frame.columns),
            "class_counts": class_counts(frame, classes),
            "missing_values": {
                name: int(frame[name].isna().sum()) if name in NUMERIC_FEATURES
                else int((frame[name] == "Missing").sum()) if name in CATEGORICAL_FEATURES
                else int(frame[name].isna().sum())
                for name in FEATURES
            },
            "exact_duplicate_rows": int(frame.duplicated().sum()),
        },
        "class_compatibility": {
            "legacy_fedtrace_classes": [
                "Autoimmune orchitis", "Graves' disease", "Normal",
                "Rheumatoid arthritis", "Sjögren syndrome",
                "Systemic lupus erythematosus (SLE)",
            ],
            "shared_diagnostic_concepts": [
                "Normal", "Rheumatoid arthritis", "Sjögren syndrome",
                "Systemic lupus erythematosus",
            ],
            "legacy_only": ["Autoimmune orchitis", "Graves' disease"],
            "external_only": ["Ankylosing Spondylitis", "Psoriatic Arthritis", "Reactive Arthritis"],
            "automatic_label_merge": False,
        },
        "classes": classes, "feature_names": list(contract.feature_names),
        "client_class_counts": {f"simulated_client_{i+1}": class_counts(part, classes)
                                for i, part in enumerate(client_parts)},
        "selected_rf_params": best_params,
        "central_baseline_params": central_params,
        "selection": {"method": "RandomizedSearchCV, StratifiedKFold", "folds": cv_folds,
                      "iterations": n_iter, "score": "macro_f1", "best_cv_macro_f1": float(search.best_score_),
                      "cv_results": [{"params": {key.split("__", 1)[1]: value for key, value in params.items()}, "mean_test_f1_macro": float(mean),
                                      "std_test_f1_macro": float(std)}
                                     for params, mean, std in zip(search.cv_results_["params"],
                                                                  search.cv_results_["mean_test_score"],
                                                                  search.cv_results_["std_test_score"])]},
        "model_seeds": list(model_seeds), "summary": summaries, "per_seed": per_seed,
        "feature_importance_mean": {name: float(v) for name, v in zip(contract.feature_names, np.mean(importances, axis=0))},
        "local_artifacts": client_metas,
        "round_artifacts": round_artifacts,
        "round_metrics": first_seed_round_metrics,
        "central_artifact": central_meta,
        "federation": {
            "strategy": f"rf_{aggregation}", "aggregation": aggregation,
            "round_semantics": "round 1 trains local forests on labeled client subsets; later rounds distill the previous global probability ensemble into fresh local forests using confidence-filtered pseudo-labels from label-hidden local feature pools",
            "global_feedback": "federated distillation via prior-round globally aggregated probabilities and pseudo-labels",
            "pseudo_label_threshold": 0.50,
            "n_rounds": n_rounds, "trees_per_round": int(best_params["n_estimators"]),
            "artifact_model_seed": int(model_seeds[0]),
            "n_clients": n_clients, "partition_alpha": alpha,
        },
    }
    # Persist an inspectable global ensemble even in --no-anchor mode. The
    # manifest points only to the current round's client forests; it does not
    # certify them or write anything to Fabric.
    preprocess_digest = preprocessing_hash(preprocess)
    for round_index, (round_id, entries) in enumerate(round_artifacts.items(), start=1):
        current_dir = round_dirs[round_id]
        clients = []
        probabilities = []
        counts = []
        for entry in entries:
            artifact_path = current_dir / entry["artifact"]
            artifact_hash = canonical_artifact_hash(artifact_path)
            clients.append({
                **entry,
                "artifact_hash": artifact_hash,
            })
            probabilities.append(
                predict_proba_artifact(artifact_path, x_test, classes)
            )
            counts.append(int(entry["n_samples"]))
        if aggregation == "probability_median":
            global_probabilities = median_vote(probabilities)
        else:
            global_probabilities = soft_vote(probabilities, counts)
        global_metrics = _metrics(y_test, global_probabilities, classes)
        total_samples = sum(counts)
        manifest = {
            "format": "fedtrace-soft-voting-v1",
            "run_id": run_id,
            "dataset": output["dataset"],
            "dataset_version": output["dataset_version"],
            "round_id": round_id,
            "parent_round_id": f"r{round_index - 1:03d}",
            "round_semantics": "local forests are freshly fitted each round; from r002 onward, the prior globally aggregated probabilities supply filtered pseudo-labels on local unlabeled feature pools",
            "teacher_round_id": f"r{round_index - 1:03d}" if round_index > 1 else None,
            "pseudo_label_threshold": first_seed_round_metrics[round_id]["pseudo_label_threshold"],
            "pseudo_labeled_counts": first_seed_round_metrics[round_id]["pseudo_labels_by_client"],
            "client_provenance": "simulated partitions; dataset has no site column",
            "classes": classes,
            "feature_names": list(contract.feature_names),
            "preprocess_hash": preprocess_digest,
            "preprocess_contract": preprocess,
            "random_forest_params": best_params,
            "round_tree_count_per_client": first_seed_round_metrics[round_id]["trees_per_client"],
            "aggregation": aggregation,
            "clients": [{key: client[key] for key in (
                "client_id", "n_samples", "pseudo_labeled_count", "effective_training_samples",
                "artifact", "artifact_hash", "classes"
            )} for client in clients],
            "metrics": {key: global_metrics[key] for key in (
                "accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted",
                "log_loss", "brier_multiclass", "ece_10_bins", "roc_auc_ovr_macro",
            )},
        }
        if aggregation == "soft_voting_sample_weighted":
            manifest["weights"] = [count / total_samples for count in counts]
        digest = manifest_hash(manifest)
        (current_dir / "global_model.json").write_text(
            json.dumps({"manifest": manifest, "model_hash": digest}, indent=2,
                        ensure_ascii=False, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    (run_dir / "run_meta.json").write_text(json.dumps({"run_id": run_id, "model_family": "random_forest",
        "strategy": f"rf_{aggregation}", "aggregation": aggregation,
        "anchor_mode": "pending" if anchor else "none",
        "anchor_backend": backend if anchor else "none",
        "fabric_url": fabric_url if backend == "fabric" else None,
        "n_rounds": n_rounds, "dataset": output["dataset"]}, indent=2) + "\n", encoding="utf-8")
    (run_dir / "experiment_report.json").write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame([{"model": model, **{k: v["mean"] for k, v in summary.items() if isinstance(v, dict) and "mean" in v},
                   **{f"{c}_recall": r for c, r in summary.get("recall_by_class_mean", {}).items()}}
                  for model, summary in summaries.items()]).to_csv(run_dir / "comparison.csv", index=False)
    pd.DataFrame([{"feature": k, "importance_mean": v} for k, v in output["feature_importance_mean"].items()]
                 ).sort_values("importance_mean", ascending=False).to_csv(run_dir / "feature_importance.csv", index=False)
    round_rows = []
    for round_id, metrics in first_seed_round_metrics.items():
        selected_name = (
            "soft_voting_probability_median" if aggregation == "probability_median"
            else "soft_voting_sample_weighted"
        )
        selected_metrics = metrics[selected_name]
        round_rows.append({
            "round_id": round_id,
            "aggregation": aggregation,
            "trees_per_client": metrics["trees_per_client"],
            "pseudo_label_threshold": metrics["pseudo_label_threshold"],
            **{f"{client_id}_pseudo_labels": count for client_id, count in zip(
                (f"client_{i+1}" for i in range(n_clients)), metrics["pseudo_labels_by_client"]
            )},
            "accuracy": selected_metrics["accuracy"],
            "precision_macro": selected_metrics["precision_macro"],
            "recall_macro": selected_metrics["recall_macro"],
            "f1_macro": selected_metrics["f1_macro"],
            **{f"recall_{name}": value for name, value in selected_metrics["recall_by_class"].items()},
        })
    pd.DataFrame(round_rows).to_csv(run_dir / "round_metrics.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_names = ["notebook_reference", "centralized", "soft_voting_equal", "soft_voting_sample_weighted"]
    plot_labels = ["Référence notebook", "Centralisé optimisé", "Soft Voting égal", "Soft Voting pondéré"]
    if n_clients >= 3:
        plot_names.append("soft_voting_probability_median")
        plot_labels.append("Médiane robuste")
    means = [summaries[n]["f1_macro"]["mean"] for n in plot_names]
    stds = [summaries[n]["f1_macro"]["stdev"] for n in plot_names]
    ax.bar(plot_labels, means, yerr=stds, capsize=5)
    ax.set_ylabel("F1 macro (moyenne ± écart-type sur graines)")
    ax.set_title("Comparaison des modèles sur le même test stratifié")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(run_dir / "comparison_f1_macro.png", dpi=160)
    plt.close(fig)

    # Keep class-level performance visible; a single aggregate score hides
    # weak recall on minority diseases.
    selected_metric_name = (
        "soft_voting_probability_median" if aggregation == "probability_median"
        else "soft_voting_sample_weighted"
    )
    first = per_seed[str(model_seeds[0])][selected_metric_name]
    matrix = np.asarray(first["confusion_matrix"], dtype=int)
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(np.arange(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(classes)), classes)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title(f"{aggregation} — matrice de confusion (graine 1)")
    fig.colorbar(image, ax=ax, label="Observations")
    fig.tight_layout()
    fig.savefig(run_dir / f"confusion_{aggregation}.png", dpi=160)
    plt.close(fig)

    recalls = summaries[selected_metric_name]["recall_by_class_mean"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(list(recalls), list(recalls.values()), color="#3274a1")
    ax.set_ylabel("Recall moyen")
    ax.set_title(f"Recall par classe — {aggregation}")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(run_dir / f"recall_by_class_{aggregation}.png", dpi=160)
    plt.close(fig)
    if anchor:
        from federation.rf_server import anchor_rf_run
        print(
            f"\nAncrage activé : backend={backend}, URL={fabric_url}; "
            "les contributions précèdent le modèle de chaque round.",
            flush=True,
        )
        certification = anchor_rf_run(
            run_id, run_dir, output, backend=backend, fabric_url=fabric_url,
            aggregation=aggregation,
        )
        output["certification"] = certification
        (run_dir / "experiment_report.json").write_text(
            json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        meta_path = run_dir / "run_meta.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata["anchor_mode"] = "full"
        metadata["anchor_backend"] = "local_jsonl" if backend == "local" else "fabric"
        metadata["fabric_url"] = fabric_url if backend == "fabric" else None
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    else:
        print("Ancrage désactivé : aucun backend Fabric/local ni aucune clé de signature utilisés.", flush=True)
    print(f"Rapport complet : {run_dir / 'experiment_report.json'}", flush=True)
    print(f"Progression par round : {run_dir / 'round_metrics.csv'}", flush=True)
    print(f"Manifestes du modèle global : {run_dir / 'rNNN' / 'global_model.json'} (un par round)", flush=True)
    print(f"Artefacts et confusion matrices : {run_dir}", flush=True)
    return output


def main() -> None:
    default_backend, default_fabric_url = _default_anchor_settings()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Graine du split train/test fixe")
    parser.add_argument("--model-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=1.5, help="Concentration Dirichlet des partitions simulées")
    parser.add_argument("--search-iterations", type=int, default=8)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--run-id")
    parser.add_argument("--rounds", type=int, default=5,
                        help="Nombre de rounds RF (distillation du global précédent à partir de r002)")
    parser.add_argument("--aggregation", choices=("probability_median", "soft_voting_sample_weighted"),
                        default="probability_median",
                        help="Agrégation du modèle global à chaque round")
    parser.add_argument("--no-anchor", action="store_true", help="Produire une expérience sans certification")
    parser.add_argument("--backend", choices=("local", "fabric"), default=default_backend)
    parser.add_argument("--fabric-url", default=default_fabric_url,
                        help="URL de l'API HTTP Fabric (si --backend fabric)")
    args = parser.parse_args()
    print(
        f"Configuration demandée : rounds={args.rounds}, clients={args.clients}, "
        f"agrégation={args.aggregation}, ancrage={'non' if args.no_anchor else args.backend}",
        flush=True,
    )
    result = run_experiments(seed=args.seed, model_seeds=tuple(args.model_seeds), n_clients=args.clients,
                             alpha=args.alpha, n_iter=args.search_iterations, cv_folds=args.cv_folds,
                             run_id=args.run_id, anchor=not args.no_anchor, backend=args.backend,
                             fabric_url=args.fabric_url, n_rounds=args.rounds,
                             aggregation=args.aggregation)
    print(f"Run : {result['run_id']}")
    for model, metrics in result["summary"].items():
        print(f"{model:<36} accuracy={metrics['accuracy']['mean']:.3f} F1_macro={metrics['f1_macro']['mean']:.3f} ± {metrics['f1_macro']['stdev']:.3f}")


if __name__ == "__main__":
    main()
