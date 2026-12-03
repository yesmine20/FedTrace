"""Dataset and deterministic preprocessing for the rheumatic disease demo."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DATASET_PATH = Path(__file__).resolve().parents[1] / "data" / "external" / "Rheumatic and Autoimmune Disease Dataset.xlsx"
TARGET = "Disease"
NUMERIC_FEATURES = ("Age", "ESR", "CRP", "RF", "Anti-CCP", "C3", "C4")
CATEGORICAL_FEATURES = ("Gender", "HLA-B27", "ANA", "Anti-Ro", "Anti-La", "Anti-dsDNA", "Anti-Sm")
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CATEGORIES = {
    "Gender": ("Female", "Male"),
    **{name: ("Negative", "Positive", "Missing") for name in CATEGORICAL_FEATURES if name != "Gender"},
}


def load_dataset(path: str | Path = DATASET_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(
            f"Dataset absent : {path}. Récupérez la version 3 depuis "
            "https://doi.org/10.7910/DVN/VM4OR3 avec `python -m scripts.fetch_autoimmune_dataset`."
        )
    frame = pd.read_excel(path, engine="openpyxl")
    expected = set(FEATURES) | {TARGET}
    if set(frame.columns) != expected:
        raise ValueError(f"Schéma inattendu. Colonnes manquantes={sorted(expected-set(frame.columns))}; "
                         f"colonnes inconnues={sorted(set(frame.columns)-expected)}")
    if frame.empty or frame[TARGET].isna().any():
        raise ValueError("Le dataset est vide ou contient des labels absents.")
    for name in NUMERIC_FEATURES:
        frame[name] = pd.to_numeric(frame[name], errors="coerce")
    for name in CATEGORICAL_FEATURES:
        frame[name] = frame[name].fillna("Missing").astype(str).str.strip()
        invalid = set(frame[name].unique()) - set(CATEGORIES[name])
        if invalid:
            raise ValueError(f"Valeurs catégorielles inconnues dans {name}: {sorted(invalid)}")
    frame[TARGET] = frame[TARGET].astype(str).str.strip()
    return frame


def split_train_test(frame: pd.DataFrame, *, seed: int = 42, test_size: float = 0.20):
    """One fixed, stratified row split; no patient/site identifiers exist in the workbook."""
    train, test = train_test_split(
        frame, test_size=test_size, random_state=seed, stratify=frame[TARGET]
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def simulate_clients(train: pd.DataFrame, *, n_clients: int = 3, alpha: float = 1.5, seed: int = 42):
    """Create explicit simulated non-IID client partitions by label (never site labels)."""
    if n_clients < 2 or alpha <= 0:
        raise ValueError("n_clients doit être >=2 et alpha >0.")
    rng = np.random.default_rng(seed)
    buckets: list[list[int]] = [[] for _ in range(n_clients)]
    for label in sorted(train[TARGET].unique()):
        idx = train.index[train[TARGET] == label].to_numpy()
        rng.shuffle(idx)
        proportions = rng.dirichlet(np.full(n_clients, alpha))
        cuts = (np.cumsum(proportions)[:-1] * len(idx)).astype(int)
        for client_idx, part in enumerate(np.split(idx, cuts)):
            buckets[client_idx].extend(int(i) for i in part)
    parts = []
    for bucket in buckets:
        idx = np.asarray(bucket, dtype=int)
        rng.shuffle(idx)
        parts.append(train.loc[idx].reset_index(drop=True))
    return parts


@dataclass(frozen=True)
class PreprocessContract:
    classes: tuple[str, ...]
    means: dict[str, float]
    feature_names: tuple[str, ...]
    numeric_features: tuple[str, ...] = NUMERIC_FEATURES
    categorical_features: tuple[str, ...] = CATEGORICAL_FEATURES
    categories: dict[str, tuple[str, ...] | tuple] = None
    version: str = "rf-preprocess-v1"

    def __post_init__(self):
        if self.categories is None:
            object.__setattr__(self, "categories", CATEGORIES)

    def as_dict(self) -> dict:
        return {
            "version": self.version,
            "classes": list(self.classes),
            "numeric_features": list(self.numeric_features),
            "categorical_features": list(self.categorical_features),
            "categories": {k: list(v) for k, v in self.categories.items()},
            "means": {k: float(self.means[k]) for k in self.numeric_features},
            "feature_names": list(self.feature_names),
            "numeric_imputation": "client_sum_count_global_mean",
            "categorical_imputation": "explicit_missing_category",
        }

    @classmethod
    def from_dict(cls, value: dict) -> "PreprocessContract":
        return cls(
            classes=tuple(value["classes"]), means={k: float(v) for k, v in value["means"].items()},
            feature_names=tuple(value["feature_names"]),
            numeric_features=tuple(value["numeric_features"]),
            categorical_features=tuple(value["categorical_features"]),
            categories={k: tuple(v) for k, v in value["categories"].items()},
            version=str(value["version"]),
        )

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        missing = set(FEATURES) - set(frame.columns)
        if missing:
            raise ValueError(f"Variables manquantes : {sorted(missing)}")
        columns = []
        for name in self.numeric_features:
            values = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)
            columns.append(np.where(np.isfinite(values), values, self.means[name]))
        for name in self.categorical_features:
            values = frame[name].fillna("Missing").astype(str).str.strip().to_numpy()
            allowed = self.categories[name]
            unknown = sorted(set(values) - set(allowed))
            if unknown:
                raise ValueError(f"Catégories inconnues dans {name}: {unknown}")
            columns.extend((values == category).astype(np.float64) for category in allowed[1:])
        x = np.column_stack(columns)
        if x.shape[1] != len(self.feature_names) or not np.isfinite(x).all():
            raise ValueError("La transformation produit un schéma invalide ou des valeurs non finies.")
        return x


def fit_preprocess_from_client_summaries(parts: list[pd.DataFrame]) -> PreprocessContract:
    """Fit only from training-client sum/count summaries and a fixed category vocabulary."""
    if not parts:
        raise ValueError("Aucune partition cliente.")
    sums = {name: 0.0 for name in NUMERIC_FEATURES}
    counts = {name: 0 for name in NUMERIC_FEATURES}
    class_names = set()
    for part in parts:
        class_names.update(part[TARGET].unique())
        for name in NUMERIC_FEATURES:
            values = pd.to_numeric(part[name], errors="coerce").to_numpy(dtype=np.float64)
            finite = values[np.isfinite(values)]
            sums[name] += float(finite.sum())
            counts[name] += int(len(finite))
    means = {name: sums[name] / counts[name] if counts[name] else 0.0 for name in NUMERIC_FEATURES}
    features = list(NUMERIC_FEATURES)
    for name in CATEGORICAL_FEATURES:
        features.extend(f"{name}={category}" for category in CATEGORIES[name][1:])
    return PreprocessContract(tuple(sorted(class_names)), means, tuple(features))


def class_counts(frame: pd.DataFrame, classes: tuple[str, ...] | list[str]) -> dict[str, int]:
    counts = frame[TARGET].value_counts()
    return {name: int(counts.get(name, 0)) for name in classes}
