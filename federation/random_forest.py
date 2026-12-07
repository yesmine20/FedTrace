"""Random Forest artifacts and probability voting without pickle deserialization."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

ARTIFACT_FORMAT = "fedtrace-rf-arrays-v1"


def train_forest(x: np.ndarray, y: np.ndarray, *, params: dict, seed: int) -> RandomForestClassifier:
    model = RandomForestClassifier(**params, random_state=seed, n_jobs=1)
    model.fit(x, y)
    return model


def export_forest(model: RandomForestClassifier, path: str | Path, *, classes: list[str], feature_names: list[str], params: dict) -> dict:
    """Persist tree arrays as NPZ (no executable pickle) and a small JSON manifest."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    for i, estimator in enumerate(model.estimators_):
        tree = estimator.tree_
        prefix = f"tree_{i:04d}_"
        arrays[prefix + "children_left"] = np.asarray(tree.children_left, dtype="<i8")
        arrays[prefix + "children_right"] = np.asarray(tree.children_right, dtype="<i8")
        arrays[prefix + "feature"] = np.asarray(tree.feature, dtype="<i8")
        arrays[prefix + "threshold"] = np.asarray(tree.threshold, dtype="<f8")
        values = np.asarray(tree.value[:, 0, :], dtype="<f8")
        arrays[prefix + "value"] = values
    np.savez_compressed(path, **arrays)
    meta = {
        "format": ARTIFACT_FORMAT,
        "n_estimators": len(model.estimators_),
        "classes": [classes[int(code)] for code in model.classes_],
        "class_codes": [int(x) for x in model.classes_],
        "feature_names": list(feature_names),
        "n_features": int(model.n_features_in_),
        "params": _json_safe(params),
    }
    meta_path = path.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    return meta


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def canonical_artifact_hash(path: str | Path) -> str:
    """Hash semantic tree arrays plus canonical metadata, independent of ZIP bytes."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("format") != ARTIFACT_FORMAT:
        raise ValueError("Format d'artefact Random Forest inconnu.")
    digest = hashlib.sha256(b"FedTrace RandomForest artifact v1\0")
    digest.update(json.dumps(meta, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8"))
    with np.load(path, allow_pickle=False) as archive:
        for name in sorted(archive.files):
            arr = np.asarray(archive[name])
            if arr.dtype.kind not in "fiu" or not np.isfinite(arr).all():
                raise ValueError(f"Tableau d'arbre invalide : {name}")
            dtype = arr.dtype.newbyteorder("<")
            normalized = np.ascontiguousarray(arr.astype(dtype, copy=False))
            digest.update(name.encode("utf-8") + b"\0")
            digest.update(json.dumps({"dtype": normalized.dtype.str, "shape": normalized.shape}, separators=(",", ":")).encode("ascii"))
            digest.update(normalized.tobytes(order="C"))
    return digest.hexdigest()


def predict_proba_artifact(path: str | Path, x: np.ndarray, canonical_classes: list[str]) -> np.ndarray:
    """Evaluate exported trees directly; no pickle or sklearn object is loaded."""
    path = Path(path)
    meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if meta.get("format") != ARTIFACT_FORMAT or list(meta["feature_names"]) == []:
        raise ValueError("Manifeste d'artefact invalide.")
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != meta["n_features"] or not np.isfinite(x).all():
        raise ValueError("Schéma d'entrée RF invalide.")
    local_classes = list(meta["classes"])
    if not set(local_classes) <= set(canonical_classes):
        raise ValueError("L'artefact contient des classes hors manifeste global.")
    out = np.zeros((len(x), len(canonical_classes)), dtype=np.float64)
    class_indices = np.asarray([canonical_classes.index(c) for c in local_classes], dtype=int)
    with np.load(path, allow_pickle=False) as archive:
        tree_count = int(meta["n_estimators"])
        for i in range(tree_count):
            prefix = f"tree_{i:04d}_"
            left, right = archive[prefix+"children_left"], archive[prefix+"children_right"]
            feature, threshold, values = archive[prefix+"feature"], archive[prefix+"threshold"], archive[prefix+"value"]
            nodes = np.zeros(len(x), dtype=np.int64)
            while True:
                is_leaf = left[nodes] == right[nodes]
                rows = np.flatnonzero(~is_leaf)
                if not len(rows):
                    break
                current = nodes[rows]
                go_left = x[rows, feature[current]] <= threshold[current]
                nodes[rows] = np.where(go_left, left[current], right[current])
            leaf_values = values[nodes]
            denom = leaf_values.sum(axis=1, keepdims=True)
            local_prob = np.divide(leaf_values, denom, out=np.zeros_like(leaf_values), where=denom > 0)
            out[:, class_indices] += local_prob / tree_count
    return out


def soft_vote(probabilities: list[np.ndarray], weights: list[float]) -> np.ndarray:
    if not probabilities or len(probabilities) != len(weights):
        raise ValueError("Une matrice de probabilités et un poids par client sont requis.")
    w = np.asarray(weights, dtype=np.float64)
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError("Poids de vote invalides.")
    w /= w.sum()
    shape = np.asarray(probabilities[0]).shape
    if len(shape) != 2:
        raise ValueError("Les probabilités doivent être des matrices 2D.")
    result = np.zeros(shape, dtype=np.float64)
    for weight, prob in zip(w, probabilities):
        prob = np.asarray(prob, dtype=np.float64)
        if prob.shape != shape or not np.isfinite(prob).all() or (prob < 0).any():
            raise ValueError("Matrices de probabilités incompatibles ou invalides.")
        if not np.allclose(prob.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("Les probabilités d'un client ne somment pas à 1.")
        result += weight * prob
    if not np.allclose(result.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("La somme du Soft Voting n'est pas égale à 1.")
    return result


def median_vote(probabilities: list[np.ndarray]) -> np.ndarray:
    """Coordinate-wise median of client probabilities, renormalized per row.

    A component-wise median can produce an all-zero row when clients strongly
    disagree. In that edge case, fall back to the arithmetic mean for that row
    so callers still receive a valid probability distribution.
    """
    if len(probabilities) < 3:
        raise ValueError("La médiane robuste requiert au moins trois clients.")
    arrays = [np.asarray(prob, dtype=np.float64) for prob in probabilities]
    shape = arrays[0].shape
    if len(shape) != 2 or shape[1] < 2:
        raise ValueError("Les probabilités doivent être des matrices 2D multiclasses.")
    for prob in arrays:
        if prob.shape != shape or not np.isfinite(prob).all() or (prob < 0).any() or (prob > 1).any():
            raise ValueError("Matrices de probabilités incompatibles ou invalides.")
        if not np.allclose(prob.sum(axis=1), 1.0, atol=1e-6):
            raise ValueError("Les probabilités d'un client ne somment pas à 1.")

    result = np.median(np.stack(arrays, axis=0), axis=0)
    totals = result.sum(axis=1, keepdims=True)
    invalid = totals[:, 0] <= np.finfo(np.float64).eps
    if np.any(invalid):
        result[invalid] = np.mean(np.stack(arrays, axis=0)[:, invalid, :], axis=0)
        totals = result.sum(axis=1, keepdims=True)
    result /= totals
    return result


def manifest_hash(manifest: dict) -> str:
    encoded = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(b"FedTrace SoftVoting manifest v1\0" + encoded).hexdigest()
