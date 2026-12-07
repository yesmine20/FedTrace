"""Empreintes deterministes FedTrace - format v3 (GELE).

Regle : ne plus modifier la serialisation ci-dessous. Tout changement = v4,
et v3 doit rester disponible pour verifier les anciens enregistrements.

Ce qui est hache : les VALEURS des parametres (pas les octets d'un fichier .npz).
"update" = poids locaux complets d'une clinique ; "model" = poids du modele global.
"""
import hashlib
import json
import unicodedata
from pathlib import Path
from typing import Union

import numpy as np

FORMAT_VERSION = "v3"
_KINDS = ("model", "update")
_DTYPE_NAME = "float64-le"


class FingerprintError(ValueError, TypeError):
    """Toute erreur d'empreinte (attrapable comme ValueError ou TypeError)."""


def _canonical_bytes(params: dict, kind: str) -> bytes:
    if kind not in _KINDS:
        raise FingerprintError(f"kind doit etre dans {_KINDS}, recu {kind!r}")
    if not isinstance(params, dict) or not params:
        raise FingerprintError("params doit etre un dictionnaire non vide")
    if any(not isinstance(n, str) for n in params):
        raise FingerprintError("le nom de chaque parametre doit etre une chaine")

    header, blobs = [], []
    for name in sorted(params):                                   # (1) ordre des noms
        array = np.asarray(params[name])
        if array.dtype != np.float64:                             # (2) type strict
            raise FingerprintError(f"{name!r}: float64 attendu, recu {array.dtype}")
        if not np.isfinite(array).all():                          # (3) NaN / inf
            raise FingerprintError(f"{name!r}: valeur non finie")
        array = np.where(array == 0.0, 0.0, array)                # (4) -0.0 -> +0.0 (copie)
        array = np.ascontiguousarray(array.astype("<f8", copy=False))  # (5) octets + ordre C
        header.append({"name": name, "type": _DTYPE_NAME, "shape": list(array.shape)})
        blobs.append(array.tobytes(order="C"))

    header_bytes = json.dumps(                                    # (6) JSON canonique
        header, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("ascii")
    prefix = (f"FedTrace {kind} {FORMAT_VERSION}\0".encode("ascii")
              + len(header_bytes).to_bytes(8, "little"))          # (7) kind + version + longueur
    return prefix + header_bytes + b"".join(blobs)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def model_hash(params: dict) -> str:
    return _sha(_canonical_bytes(params, "model"))


def update_hash(params: dict) -> str:
    return _sha(_canonical_bytes(params, "update"))


def fingerprint_file(path: Union[str, Path], kind: str = "update") -> str:
    """Charge les valeurs d'un fichier de parametres puis les empreinte."""
    from federation.params_io import load_params   # import tardif : module autonome
    return _sha(_canonical_bytes(load_params(path), kind))


def explanation_hash(text: str) -> str:
    """SHA-256 de l'explication en NFC + UTF-8 (ni strip, ni lower)."""
    if not isinstance(text, str):
        raise FingerprintError("l'explication doit etre une chaine")
    return _sha(unicodedata.normalize("NFC", text).encode("utf-8"))


def preprocessing_hash(metadata: dict) -> str:
    """Empreinte canonique des paramètres et de l'ordre des variables d'inférence."""
    if not isinstance(metadata, dict) or not metadata:
        raise FingerprintError("les métadonnées de prétraitement doivent être un objet non vide")
    try:
        encoded = json.dumps(
            metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise FingerprintError(f"métadonnées de prétraitement non canoniques : {exc}") from exc
    return _sha(b"FedTrace preprocessing v1\0" + encoded)


def save_explanation(path: Union[str, Path], text: str) -> None:
    """Ecrit l'explication sans toucher aux fins de ligne (important sous Windows)."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def load_explanation(path: Union[str, Path]) -> str:
    """Relit l'explication exactement telle qu'ecrite."""
    with open(path, "r", encoding="utf-8", newline="") as f:
        return f.read()


__all__ = ["FingerprintError", "model_hash", "update_hash", "fingerprint_file",
           "explanation_hash", "preprocessing_hash", "save_explanation", "load_explanation"]
