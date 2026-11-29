"""Porte de certification, diagnostics démonstratifs et audit hors chaîne."""
from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from crypto.pseudonyms import case_pseudo, load_key
from crypto.signing import sign
from fingerprint import (explanation_hash, load_explanation, model_hash,
                         preprocessing_hash, save_explanation)
from federation.model import predict_proba
from federation.params_io import load_params
from ledger.local import LocalLedger
from anchoring.service import AnchoringService


ROOT = Path(__file__).resolve().parents[1]
MEMBERS = ROOT / "ledger" / "members.json"
PRIVATE_DIR = ROOT / "secrets"


class CertificationError(ValueError):
    """Le modèle ne possède pas de certificat valide dans le registre choisi."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _signed(payload: dict, signer: str) -> dict:
    key_path = PRIVATE_DIR / f"{signer}.key"
    if not key_path.is_file():
        raise FileNotFoundError(f"Clé privée absente : {key_path}; lancez python -m crypto.make_keys.")
    record = {**payload, "signer": signer, "timestamp": _now()}
    record["signature"] = sign(record, key_path.read_text(encoding="utf-8").strip())
    return record


class AuditService:
    def __init__(self, run_id: str, ledger_path: str | Path | None = None):
        self.run_id = run_id
        self.run_dir = ROOT / "offchain" / "runs" / run_id
        self.ledger_path = Path(ledger_path) if ledger_path else ROOT / "ledger" / "runs" / f"{run_id}.jsonl"
        if not self.ledger_path.is_file():
            raise FileNotFoundError(f"Registre du run absent : {self.ledger_path}")
        self.ledger = LocalLedger(self.ledger_path, MEMBERS)

    def models(self) -> list[dict]:
        return [self.ledger._record_from_block(b) for b in self.ledger._read_blocks()
                if b["record"].get("record_type") == "model"]

    def certify(self, params: dict) -> dict:
        digest = model_hash(params)
        model = next((item for item in self.models() if item["model_hash"] == digest), None)
        if model is None:
            raise CertificationError(f"Modèle inconnu : {digest}")
        return model

    def diagnose(self, row: dict, signer: str = "clinic_1") -> dict:
        """Refuse d'abord tout modèle non certifié; la donnée clinique reste locale."""
        meta_path = self.run_dir / "preprocess.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Prétraitement du run introuvable : {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_preprocess_hash = preprocessing_hash(meta)
        round_name = str(row.get("round_id", ""))
        model_path = self.run_dir / round_name / "global_model.npz"
        if not model_path.is_file():
            raise CertificationError(f"Fichier de modèle introuvable pour {round_name}.")
        params = load_params(model_path)
        model_record = self.certify(params)
        if model_record["round_id"] != round_name:
            raise CertificationError("Le modèle certifié ne correspond pas au round demandé.")
        expected_preprocess_hash = model_record.get("preprocess_hash")
        if expected_preprocess_hash is None:
            raise CertificationError("Ce certificat ne lie pas les paramètres de prétraitement du diagnostic.")
        if actual_preprocess_hash != expected_preprocess_hash:
            raise CertificationError("Le prétraitement hors chaîne ne correspond pas à son empreinte certifiée.")

        cols = meta["feature_columns"]
        missing = [name for name in cols if name not in row]
        if missing:
            raise ValueError("Variables manquantes : " + ", ".join(missing[:5]))
        x_raw = np.asarray([[float(row[name]) for name in cols]], dtype=np.float64)
        mu = np.asarray([meta["means"][name] for name in cols], dtype=np.float64)
        sd = np.asarray([meta["stds"][name] for name in cols], dtype=np.float64)
        probabilities = predict_proba(params, (x_raw - mu) / sd)[0]
        predicted = int(np.argmax(probabilities))
        classes = meta["classes"]
        rival = int(np.argsort(probabilities)[-2])
        margin_weights = params["W"][:, predicted] - params["W"][:, rival]
        contributions = ((x_raw[0] - mu) / sd) * margin_weights
        top = sorted(zip(cols, contributions.tolist()), key=lambda item: abs(item[1]), reverse=True)[:5]
        explanation = (
            f"Classe prédite : {classes[predicted]} ({probabilities[predicted]:.1%}). "
            f"Facteurs qui distinguent cette classe de {classes[rival]} : "
            + "; ".join(f"{name} ({value:+.3f})" for name, value in top)
            + ". Explication indicative du modèle linéaire, à interpréter par un clinicien."
        )

        pseudo_key = load_key(PRIVATE_DIR / "pseudo.key")
        pseudo = case_pseudo(row.get("case_pseudo", uuid.uuid4().hex), key=pseudo_key)
        decision_id = f"dec-{uuid.uuid4().hex}"
        decision = _signed({
            "record_type": "decision", "decision_id": decision_id,
            "case_pseudo": pseudo, "round_id": round_name,
            "model_hash": model_record["model_hash"], "predicted_class": classes[predicted],
            "probability": float(probabilities[predicted]),
            "explanation_hash": explanation_hash(explanation),
            "validation_status": "pending_clinician_review",
        }, signer)
        output_dir = self.run_dir / "decisions"
        output_dir.mkdir(parents=True, exist_ok=True)
        explanation_path = output_dir / f"{decision_id}.txt"
        save_explanation(explanation_path, explanation)
        anchoring = AnchoringService(self.run_id, self.ledger_path)
        try:
            tx = anchoring.anchor_decision(decision)
            queue_state = anchoring.queue.get(decision_id)
        finally:
            anchoring.close()
        sidecar = {
            "decision_id": decision_id, "round_id": round_name,
            "model_path": str(model_path.relative_to(ROOT)),
            "explanation_path": str(explanation_path.relative_to(ROOT)),
            "transaction_id": tx,
            "anchor_status": "anchored" if tx else (queue_state or {}).get("status", "pending"),
        }
        (output_dir / f"{decision_id}.json").write_text(
            json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return {"record": decision, "transaction_id": tx,
                "anchor_status": sidecar["anchor_status"], "explanation": explanation,
                "explanation_path": explanation_path, "model_path": model_path}

    def verify_explanation(self, decision_id: str) -> dict:
        record = next((self.ledger._record_from_block(b) for b in self.ledger._read_blocks()
                       if b["record"].get("record_type") == "decision"
                       and b["record"].get("decision_id") == decision_id), None)
        if record is None:
            return {"valid": False, "reason": "Décision inconnue"}
        explanation_path = self.run_dir / "decisions" / f"{decision_id}.txt"
        if not explanation_path.is_file():
            return {"valid": False, "reason": "Explication hors chaîne absente"}
        actual = explanation_hash(load_explanation(explanation_path))
        return {"valid": actual == record["explanation_hash"],
                "expected_hash": record["explanation_hash"], "actual_hash": actual,
                "reason": "intégrité vérifiée" if actual == record["explanation_hash"]
                else "explication modifiée après son ancrage"}

    def verify_model_artifact(self, model_record: dict) -> dict:
        """Recalcule l'empreinte des poids hors chaîne d'un round certifié."""
        round_name = model_record["round_id"]
        model_path = self.run_dir / round_name / "global_model.npz"
        expected = model_record["model_hash"]
        if not model_path.is_file():
            return {
                "round_id": round_name, "model_path": str(model_path),
                "valid": False, "expected_hash": expected, "actual_hash": None,
                "reason": "fichier des poids hors chaîne absent",
            }

        try:
            # Préserver les types stockés : une conversion implicite de float32
            # vers float64 pourrait masquer une substitution de format.
            with np.load(model_path, allow_pickle=False) as stored:
                if set(stored.files) != {"W", "b"}:
                    raise ValueError("le fichier doit contenir exactement W et b")
                params = {name: stored[name].copy() for name in ("W", "b")}
            actual = model_hash(params)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            return {
                "round_id": round_name, "model_path": str(model_path),
                "valid": False, "expected_hash": expected, "actual_hash": None,
                "reason": f"poids illisibles ou format invalide : {exc}",
            }

        valid = actual == expected
        return {
            "round_id": round_name, "model_path": str(model_path),
            "valid": valid, "expected_hash": expected, "actual_hash": actual,
            "reason": "empreinte conforme" if valid else "poids modifiés après ancrage",
        }

    def provenance_for_decision(self, decision_id: str) -> dict:
        decision = next((self.ledger._record_from_block(b) for b in self.ledger._read_blocks()
                         if b["record"].get("record_type") == "decision"
                         and b["record"].get("decision_id") == decision_id), None)
        if decision is None:
            raise KeyError(f"Décision inconnue : {decision_id}")
        provenance = self.ledger.get_provenance(decision["model_hash"])
        model_checks = []
        for level in provenance["rounds"]:
            check = self.verify_model_artifact(level["model"])
            level["artifact_check"] = check
            model_checks.append(check)
        explanation_check = self.verify_explanation(decision_id)
        return {
            "decision": decision,
            "explanation_check": explanation_check,
            "model_artifact_checks": model_checks,
            "artifacts_valid": explanation_check["valid"] and all(
                check["valid"] for check in model_checks
            ),
            "provenance": provenance,
        }


__all__ = ["AuditService", "CertificationError"]
