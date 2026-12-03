"""Reproducible central, local and Soft Voting Random Forest experiments."""
from __future__ import annotations

import argparse
import json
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
from federation.random_forest import export_forest, soft_vote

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


def _summary(rows: list[dict]) -> dict:
    keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted",
            "log_loss", "brier_multiclass", "ece_10_bins", "roc_auc_ovr_macro"]
    return {
        key: {"mean": float(np.mean([r[key] for r in rows])),
              "stdev": float(np.std([r[key] for r in rows]))}
        for key in keys
    }


def run_experiments(*, seed: int = 42, model_seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
                    n_clients: int = 3, alpha: float = 1.5, n_iter: int = 8,
                    cv_folds: int = 3, run_id: str | None = None, anchor: bool = True,
                    backend: str = "local") -> dict:
    frame = load_dataset(DATASET_PATH)
    train, test = split_train_test(frame, seed=seed)
    client_parts = simulate_clients(train, n_clients=n_clients, alpha=alpha, seed=seed)
    classes = sorted(train["Disease"].unique())
    class_to_code = {name: i for i, name in enumerate(classes)}
    y_train = train["Disease"].map(class_to_code).to_numpy(dtype=int)
    y_test = test["Disease"].map(class_to_code).to_numpy(dtype=int)

    # CV fits imputers and encoders inside each fold; the final test is not used here.
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        _pipeline(seed=seed), PARAM_DISTRIBUTIONS, n_iter=n_iter,
        scoring="f1_macro", cv=cv, random_state=seed, n_jobs=1,
        refit=True, return_train_score=True,
    )
    search.fit(train[list(FEATURES)], y_train)
    best_params = {key.split("__", 1)[1]: value for key, value in search.best_params_.items()}

    contract = fit_preprocess_from_client_summaries(client_parts)
    x_test = contract.transform(test)
    class_codes = np.arange(len(classes))
    per_seed: dict[str, list[dict]] = {}
    seed42_artifacts = {}
    importances = []

    for model_seed in model_seeds:
        reference_metrics = _notebook_reference(train, test, y_train, y_test, classes, model_seed)
        central = RandomForestClassifier(**best_params, random_state=model_seed, n_jobs=-1)
        x_train = contract.transform(train)
        central.fit(x_train, y_train)
        central_probs = _align(central.predict_proba(x_test), central.classes_, len(classes))
        client_models, client_probs, counts = [], [], []
        for idx, part in enumerate(client_parts):
            x_local = contract.transform(part)
            y_local = part["Disease"].map(class_to_code).to_numpy(dtype=int)
            model = RandomForestClassifier(**best_params, random_state=model_seed + idx + 1, n_jobs=-1)
            model.fit(x_local, y_local)
            local_probs = _align(model.predict_proba(x_test), model.classes_, len(classes))
            client_models.append(model)
            client_probs.append(local_probs)
            counts.append(len(part))
        equal_probs = soft_vote(client_probs, [1.0] * n_clients)
        weighted_probs = soft_vote(client_probs, counts)
        per_seed[str(model_seed)] = {
            "notebook_reference": reference_metrics,
            "centralized": _metrics(y_test, central_probs, classes),
            "local_by_client": {
                f"simulated_client_{i+1}": _metrics(y_test, prob, classes)
                for i, prob in enumerate(client_probs)
            },
            "soft_voting_equal": _metrics(y_test, equal_probs, classes),
            "soft_voting_sample_weighted": _metrics(y_test, weighted_probs, classes),
            "client_sample_counts": counts,
            "client_weights_equal": [1.0 / n_clients] * n_clients,
            "client_weights_sample_weighted": [n / sum(counts) for n in counts],
        }
        importances.append(central.feature_importances_)
        if model_seed == model_seeds[0]:
            seed42_artifacts = {"central": central, "clients": client_models,
                                "probabilities_equal": equal_probs,
                                "probabilities_weighted": weighted_probs}

    model_names = ["notebook_reference", "centralized", "soft_voting_equal", "soft_voting_sample_weighted"]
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
    round_dir = run_dir / "r001"
    round_dir.mkdir(parents=True)
    preprocess = contract.as_dict()
    (run_dir / "preprocess.json").write_text(json.dumps(preprocess, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (round_dir / "central_rf.npz").parent.mkdir(parents=True, exist_ok=True)
    central_meta = export_forest(seed42_artifacts["central"], round_dir / "central_rf.npz",
                                 classes=classes, feature_names=list(contract.feature_names), params=best_params)
    client_metas = []
    for idx, model in enumerate(seed42_artifacts["clients"]):
        cid = f"rf_simulated_client_{idx+1}"
        path = round_dir / f"{cid}.npz"
        meta = export_forest(model, path, classes=classes, feature_names=list(contract.feature_names), params=best_params)
        client_metas.append({"client_id": cid, "n_samples": len(client_parts[idx]), "artifact": path.name, "classes": meta["classes"]})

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
        "central_artifact": central_meta,
        "federation": {"strategy": "soft_voting", "aggregation": "weighted mean of predict_proba",
                       "round_semantics": "one complete local refit per round; RF has no FedAvg-style shared parameters",
                       "n_clients": n_clients, "partition_alpha": alpha},
    }
    (run_dir / "run_meta.json").write_text(json.dumps({"run_id": run_id, "model_family": "random_forest",
        "strategy": "rf_soft_voting", "anchor_mode": "pending" if anchor else "none",
        "anchor_backend": backend if anchor else "none",
        "n_rounds": 1, "dataset": output["dataset"]}, indent=2) + "\n", encoding="utf-8")
    (run_dir / "experiment_report.json").write_text(json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    pd.DataFrame([{"model": model, **{k: v["mean"] for k, v in summary.items() if isinstance(v, dict) and "mean" in v},
                   **{f"{c}_recall": r for c, r in summary.get("recall_by_class_mean", {}).items()}}
                  for model, summary in summaries.items()]).to_csv(run_dir / "comparison.csv", index=False)
    pd.DataFrame([{"feature": k, "importance_mean": v} for k, v in output["feature_importance_mean"].items()]
                 ).sort_values("importance_mean", ascending=False).to_csv(run_dir / "feature_importance.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    plot_names = ["notebook_reference", "centralized", "soft_voting_equal", "soft_voting_sample_weighted"]
    means = [summaries[n]["f1_macro"]["mean"] for n in plot_names]
    stds = [summaries[n]["f1_macro"]["stdev"] for n in plot_names]
    ax.bar(["Référence notebook", "Centralisé optimisé", "Soft Voting égal", "Soft Voting pondéré"], means, yerr=stds, capsize=5)
    ax.set_ylabel("F1 macro (moyenne ± écart-type sur graines)")
    ax.set_title("Comparaison des modèles sur le même test stratifié")
    ax.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(run_dir / "comparison_f1_macro.png", dpi=160)
    plt.close(fig)

    # Keep class-level performance visible; a single aggregate score hides
    # weak recall on minority diseases.
    first = per_seed[str(model_seeds[0])]["soft_voting_sample_weighted"]
    matrix = np.asarray(first["confusion_matrix"], dtype=int)
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(np.arange(len(classes)), classes, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(classes)), classes)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")
    ax.set_title("Soft Voting pondéré — matrice de confusion (graine 1)")
    fig.colorbar(image, ax=ax, label="Observations")
    fig.tight_layout()
    fig.savefig(run_dir / "confusion_soft_voting.png", dpi=160)
    plt.close(fig)

    recalls = summaries["soft_voting_sample_weighted"]["recall_by_class_mean"]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(list(recalls), list(recalls.values()), color="#3274a1")
    ax.set_ylabel("Recall moyen")
    ax.set_title("Recall par classe — Soft Voting pondéré")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(run_dir / "recall_by_class.png", dpi=160)
    plt.close(fig)
    if anchor:
        from federation.rf_server import anchor_rf_run
        certification = anchor_rf_run(run_id, run_dir, output, backend=backend)
        output["certification"] = certification
        (run_dir / "experiment_report.json").write_text(
            json.dumps(output, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
        )
        meta_path = run_dir / "run_meta.json"
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        metadata["anchor_mode"] = "full"
        metadata["anchor_backend"] = "local_jsonl" if backend == "local" else "fabric"
        meta_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="Graine du split train/test fixe")
    parser.add_argument("--model-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--clients", type=int, default=3)
    parser.add_argument("--alpha", type=float, default=1.5, help="Concentration Dirichlet des partitions simulées")
    parser.add_argument("--search-iterations", type=int, default=8)
    parser.add_argument("--cv-folds", type=int, default=3)
    parser.add_argument("--run-id")
    parser.add_argument("--no-anchor", action="store_true", help="Produire une expérience sans certification")
    parser.add_argument("--backend", choices=("local", "fabric"), default="local")
    args = parser.parse_args()
    result = run_experiments(seed=args.seed, model_seeds=tuple(args.model_seeds), n_clients=args.clients,
                             alpha=args.alpha, n_iter=args.search_iterations, cv_folds=args.cv_folds,
                             run_id=args.run_id, anchor=not args.no_anchor, backend=args.backend)
    print(f"Run : {result['run_id']}")
    for model, metrics in result["summary"].items():
        print(f"{model:<36} accuracy={metrics['accuracy']['mean']:.3f} F1_macro={metrics['f1_macro']['mean']:.3f} ± {metrics['f1_macro']['stdev']:.3f}")


if __name__ == "__main__":
    main()
