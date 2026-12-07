"""Évalue séparément les modèles locaux et global d'un run FedTrace.

Écrit les métriques et les matrices de confusion sur le jeu de test commun.
Exemple : python -m measures.evaluate_run_models <run_id> --round r005
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from federation.metrics import NORMAL, TARGET, evaluate, feature_columns, load_split, to_xy
from federation.params_io import load_params
from federation.model import predict

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "offchain" / "runs"


def scores(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> dict[str, float]:
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(float)
    precision = np.divide(tp, cm.sum(axis=0), out=np.zeros_like(tp), where=cm.sum(axis=0) != 0)
    recall = np.divide(tp, cm.sum(axis=1), out=np.zeros_like(tp), where=cm.sum(axis=1) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) != 0)
    return {
        "accuracy_6": float(tp.sum() / max(cm.sum(), 1)),
        "macro_precision": float(precision.mean()),
        "macro_recall": float(recall.mean()),
        "macro_f1": float(f1.mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_id", help="Nom du dossier dans offchain/runs")
    parser.add_argument("--round", dest="round_id", help="Round à évaluer, par exemple r005 (défaut : dernier round)")
    args = parser.parse_args()

    run_dir = (RUNS / args.run_id).resolve()
    if run_dir.parent != RUNS.resolve() or not run_dir.is_dir():
        parser.error(f"Run introuvable : {args.run_id}")
    prep_path = run_dir / "preprocess.json"
    if not prep_path.is_file():
        parser.error(f"Prétraitement absent : {prep_path}")
    prep = json.loads(prep_path.read_text(encoding="utf-8"))

    round_dirs = sorted(
        (p for p in run_dir.iterdir() if p.is_dir() and p.name.startswith("r") and p.name[1:].isdigit()),
        key=lambda p: int(p.name[1:]),
    )
    round_dir = run_dir / args.round_id if args.round_id else (round_dirs[-1] if round_dirs else None)
    if round_dir is None or not round_dir.is_dir():
        parser.error(f"Round introuvable : {args.round_id or '(aucun)'}")

    _, test_df = load_split(str(ROOT))
    classes = prep["classes"]
    cols = prep["feature_columns"]
    missing = [c for c in cols + [TARGET] if c not in test_df.columns]
    if missing:
        parser.error("Colonnes manquantes dans le jeu de test : " + ", ".join(missing))
    x_raw, y_true = to_xy(test_df, classes, cols)
    mu = np.asarray([prep["means"][c] for c in cols], dtype=np.float64)
    sd = np.asarray([prep["stds"][c] for c in cols], dtype=np.float64)
    x = (x_raw - mu) / sd

    model_paths = [("global", round_dir / "global_model.npz")]
    model_paths += [(f"local_{p.stem}", p) for p in sorted(round_dir.glob("clinic_*.npz"))]
    model_paths = [(name, path) for name, path in model_paths if path.is_file()]
    if not model_paths:
        parser.error(f"Aucun fichier de modèle dans {round_dir}")

    out_dir = run_dir / "evaluations" / round_dir.name
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = [str(c) for c in classes]
    normal_idx = classes.index(NORMAL)
    summary: list[dict] = []

    for model_name, path in model_paths:
        y_pred = predict(load_params(path), x)
        metrics = scores(y_true, y_pred, len(classes))
        metrics["accuracy_normal_vs_maladie"] = float(
            np.mean((y_true == normal_idx) == (y_pred == normal_idx))
        )
        summary.append({"modele": model_name, "round": round_dir.name,
                        "fichier": str(path.relative_to(ROOT)), "n_test": len(y_true), **metrics})

        cm = np.zeros((len(classes), len(classes)), dtype=np.int64)
        np.add.at(cm, (y_true, y_pred), 1)
        matrix = pd.DataFrame(cm, index=labels, columns=labels)
        matrix.index.name = "réel \\ prédit"
        matrix.to_csv(out_dir / f"matrice_{model_name}.csv", encoding="utf-8-sig")

        print(f"\n{model_name} — {round_dir.name} — {path.name}")
        print("Matrice de confusion (lignes = vrai, colonnes = prédit) :")
        print(matrix.to_string())
        print("Métriques : " + " | ".join(f"{k}={v:.4f}" for k, v in metrics.items()))

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_dir / "metriques.csv", index=False, encoding="utf-8-sig")
    print(f"\nFichiers créés dans : {out_dir.relative_to(ROOT)}")
    print("Métriques comparées :")
    print(summary_df[["modele", "accuracy_6", "accuracy_normal_vs_maladie",
                      "macro_precision", "macro_recall", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
