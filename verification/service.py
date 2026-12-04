"""Porte de certification, diagnostics démonstratifs et audit hors chaîne."""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from anchoring.factory import make_fabric_registry
from anchoring.queue import AnchorQueue
from anchoring.service import AnchoringService
from crypto.pseudonyms import case_pseudo, load_key
from crypto.signing import sign
from federation.model import predict_proba
from federation.params_io import load_params
from federation.autoimmune import PreprocessContract
from federation.random_forest import (
    canonical_artifact_hash, manifest_hash, median_vote,
    predict_proba_artifact, soft_vote,
)
from fingerprint import (explanation_hash, load_explanation, model_hash,
                         preprocessing_hash, save_explanation)
from ledger.local import LocalLedger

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


def _normalize_block_record(block: dict) -> dict:
    if isinstance(block.get("record"), dict):
        rec = dict(block["record"])
        if "signer" in block and "signer" not in rec:
            rec["signer"] = block["signer"]
        if "signature" in block and "signature" not in rec:
            rec["signature"] = block["signature"]
        return rec
    return block


class AuditService:
    def __init__(
        self,
        run_id: str,
        ledger_path: str | Path | None = None,
        backend: str | None = None,
        fabric_url: str | None = None,
    ):
        self.run_id = run_id
        self.run_dir = ROOT / "offchain" / "runs" / run_id
        self.ledger_path = Path(ledger_path) if ledger_path else ROOT / "ledger" / "runs" / f"{run_id}.jsonl"
        self.queue_path = self.ledger_path.with_suffix(".queue.db")

        meta_path = self.run_dir / "run_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        config_path = ROOT / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}

        if backend is not None:
            resolved_backend = backend
        elif meta.get("anchor_backend") == "fabric":
            resolved_backend = "fabric"
        elif meta.get("anchor_backend") in ("local", "local_jsonl") or self.ledger_path.is_file():
            resolved_backend = "local"
        else:
            resolved_backend = os.environ.get("FEDTRACE_BACKEND") or config.get("anchor_backend", "local")

        if resolved_backend not in ("local", "fabric"):
            raise ValueError(f"Backend inconnu : {resolved_backend}")

        self.backend = resolved_backend
        self.fabric_url = (
            fabric_url
            or meta.get("fabric_url")
            or os.environ.get("FEDTRACE_FABRIC_URL")
            or config.get("fabric_url", "http://localhost:3001")
        )

        if self.backend == "local":
            if not self.ledger_path.is_file():
                raise FileNotFoundError(f"Registre du run absent : {self.ledger_path}")
            self.ledger = LocalLedger(self.ledger_path, MEMBERS)
            self.registry = self.ledger
        else:
            self.ledger = None
            self.registry = make_fabric_registry(self.fabric_url, run_id=self.run_id)

    def _is_model_pending_in_queue(self, round_name: str) -> bool:
        if not round_name or not self.queue_path.is_file():
            return False
        queue = AnchorQueue(self.queue_path)
        try:
            state = queue.get(f"model:{round_name}")
            return state is not None and state["status"] != "done"
        finally:
            queue.close()

    def _latest_certified_provenance(self) -> dict | None:
        if not self.run_dir.is_dir():
            return None
        round_dirs = [
            p for p in self.run_dir.iterdir()
            if p.is_dir() and p.name.startswith("r") and p.name[1:].isdigit()
            and ((p / "global_model.npz").is_file() or (p / "global_model.json").is_file())
        ]
        round_dirs.sort(key=lambda p: int(p.name[1:]), reverse=True)
        for rdir in round_dirs:
            if (rdir / "global_model.json").is_file():
                payload = json.loads((rdir / "global_model.json").read_text(encoding="utf-8"))
                digest = manifest_hash(payload["manifest"])
            else:
                params = load_params(rdir / "global_model.npz")
                digest = model_hash(params)
            history = self.registry.get_history(rdir.name)
            run_model_exists = False
            for block in history:
                record = _normalize_block_record(block)
                if (
                    record.get("record_type") == "model"
                    and record.get("round_id") == rdir.name
                    and record.get("model_hash") == digest
                    and record.get("run_id") in (None, self.run_id)
                ):
                    run_model_exists = True
                    break
            if run_model_exists and self.registry.verify_model(digest) == "certified":
                return self.registry.get_provenance(digest, self.run_id)
        return None

    def verify_chain(self):
        return self.registry.verify_chain()

    def models(self) -> list[dict]:
        if self.backend == "local":
            return [
                self.ledger._record_from_block(b)
                for b in self.ledger._read_blocks()
                if b["record"].get("record_type") == "model"
            ]
        prov = self._latest_certified_provenance()
        if not prov:
            return []
        rounds = prov.get("rounds", [])
        return [
            lvl["model"]
            for lvl in reversed(rounds)
            if isinstance(lvl, dict) and isinstance(lvl.get("model"), dict)
        ]

    def audit_overview(self) -> dict:
        """Retourne les modèles, contributions, décisions et hashes de transaction du run."""
        if self.backend == "local":
            blocks = self.ledger._read_blocks()
            records = [self.ledger._record_from_block(b) for b in blocks]
            models = [r for r in records if r["record_type"] == "model"]
            contributions = [r for r in records if r["record_type"] == "contribution"]
            decisions = [r for r in records if r["record_type"] == "decision"]
            model_tx = {
                b["record"]["round_id"]: b["block_hash"]
                for b in blocks if b["record"].get("record_type") == "model"
            }
            contrib_tx = {
                b["record"]["contribution_id"]: b["block_hash"]
                for b in blocks if b["record"].get("record_type") == "contribution"
            }
            return {
                "tx_count": len(blocks),
                "models": models,
                "contributions": contributions,
                "decisions": decisions,
                "model_tx": model_tx,
                "contrib_tx": contrib_tx,
            }

        prov = self._latest_certified_provenance()
        rounds = list(reversed(prov.get("rounds", []))) if prov else []
        models = [lvl["model"] for lvl in rounds if isinstance(lvl, dict) and lvl.get("model")]
        contributions = [
            c for lvl in rounds if isinstance(lvl, dict)
            for c in lvl.get("contributions", []) if c
        ]

        model_tx = {}
        for m in models:
            tx = "—"
            try:
                for b in self.registry.get_history(m["round_id"]):
                    rec = _normalize_block_record(b)
                    if rec.get("record_type") == "model" and rec.get("model_hash") == m["model_hash"]:
                        tx = b.get("block_hash", "—")
                        break
            except Exception:
                pass
            model_tx[m["round_id"]] = tx

        contrib_tx = {}
        for c in contributions:
            tx = "—"
            try:
                for b in self.registry.get_history(c["contribution_id"]):
                    rec = _normalize_block_record(b)
                    if rec.get("record_type") == "contribution" and rec.get("update_hash") == c["update_hash"]:
                        tx = b.get("block_hash", "—")
                        break
            except Exception:
                pass
            contrib_tx[c["contribution_id"]] = tx

        decisions = []
        dec_dir = self.run_dir / "decisions"
        if dec_dir.is_dir():
            for sidecar_path in sorted(dec_dir.glob("*.json")):
                sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
                dec_id = sidecar.get("decision_id")
                if not dec_id:
                    continue
                rec = self._get_decision_record(dec_id)
                if rec is not None:
                    decisions.append(rec)

        return {
            "tx_count": len(models) + len(contributions) + len(decisions),
            "models": models,
            "contributions": contributions,
            "decisions": decisions,
            "model_tx": model_tx,
            "contrib_tx": contrib_tx,
        }

    def certify(self, params: dict | None = None, *, digest: str | None = None) -> dict:
        """Vérifie la certification du modèle sur le registre actif (local ou Fabric)."""
        if digest is None:
            if params is None:
                raise ValueError("Paramètres ou empreinte de modèle requis.")
            digest = model_hash(params)

        if self.backend == "local":
            model = next((item for item in self.models() if item["model_hash"] == digest), None)
            if model is None:
                raise CertificationError(f"Modèle inconnu : {digest}")
            if self._is_model_pending_in_queue(model["round_id"]):
                raise CertificationError(f"Modèle encore en file d'ancrage : {model['round_id']}")
            return model

        try:
            status = self.registry.verify_model(digest)
        except Exception as exc:
            raise CertificationError(
                f"Impossible de vérifier le modèle sur Fabric : {exc}"
            ) from exc

        if status != "certified":
            raise CertificationError(
                f"Modèle non certifié sur Fabric : {digest} (statut : {status})"
            )

        provenance = self.registry.get_provenance(digest, self.run_id)
        model_record = None

        if isinstance(provenance, dict) and isinstance(provenance.get("rounds"), list):
            for entry in provenance["rounds"]:
                candidate = entry.get("model") if isinstance(entry, dict) else None
                if (
                    isinstance(candidate, dict)
                    and candidate.get("record_type") == "model"
                    and candidate.get("model_hash") == digest
                ):
                    model_record = candidate
                    break
        else:
            records = (
                provenance.get("records", provenance.get("provenance", []))
                if isinstance(provenance, dict)
                else provenance
            )
            if isinstance(records, dict):
                records = list(records.values())
            model_record = next(
                (
                    item for item in (records or [])
                    if isinstance(item, dict)
                    and item.get("record_type") == "model"
                    and item.get("model_hash") == digest
                ),
                None,
            )

        if model_record is None:
            raise CertificationError(
                "Modèle certifié, mais ses informations de provenance sont introuvables."
            )

        if self._is_model_pending_in_queue(model_record.get("round_id", "")):
            raise CertificationError(
                f"Modèle encore en file d'ancrage : {model_record.get('round_id')}"
            )

        return model_record

    def diagnose(self, row: dict, signer: str = "clinic_1") -> dict:
        """Refuse d'abord tout modèle non certifié; la donnée clinique reste locale."""
        meta_path = self.run_dir / "preprocess.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Prétraitement du run introuvable : {meta_path}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        actual_preprocess_hash = preprocessing_hash(meta)
        round_name = str(row.get("round_id", ""))
        if self._is_model_pending_in_queue(round_name):
            raise CertificationError(f"Le modèle {round_name} est encore en file d'ancrage.")
        model_dir = self.run_dir / round_name
        rf_path = model_dir / "global_model.json"
        model_path = model_dir / "global_model.npz"
        if not rf_path.is_file() and not model_path.is_file():
            raise CertificationError(f"Fichier de modèle introuvable pour {round_name}.")
        rf_manifest = None
        if rf_path.is_file():
            try:
                rf_payload = json.loads(rf_path.read_text(encoding="utf-8"))
                rf_manifest = rf_payload["manifest"]
                digest = manifest_hash(rf_manifest)
                if digest != rf_payload.get("model_hash"):
                    raise CertificationError("Manifeste global modifié.")
                if signer == "clinic_1":
                    signer = "rf_simulated_client_1"
                params = None
            except (OSError, ValueError, KeyError, TypeError) as exc:
                if isinstance(exc, CertificationError):
                    raise
                raise CertificationError(f"Manifeste Random Forest illisible : {exc}") from exc
        else:
            params = load_params(model_path)
            digest = model_hash(params)
        model_record = self.certify(params, digest=digest)
        if model_record["round_id"] != round_name:
            raise CertificationError("Le modèle certifié ne correspond pas au round demandé.")
        if rf_manifest is not None:
            artifact_check = self.verify_model_artifact(model_record)
            if not artifact_check["valid"]:
                raise CertificationError("Artefact Random Forest modifié : " + artifact_check["reason"])
        expected_preprocess_hash = model_record.get("preprocess_hash")
        if expected_preprocess_hash is None:
            raise CertificationError("Ce certificat ne lie pas les paramètres de prétraitement du diagnostic.")
        if actual_preprocess_hash != expected_preprocess_hash:
            raise CertificationError("Le prétraitement hors chaîne ne correspond pas à son empreinte certifiée.")

        if rf_manifest is not None:
            contract = PreprocessContract.from_dict(meta)
            x = contract.transform(__import__("pandas").DataFrame([row]))
            local_probabilities = []
            weights = []
            for client in rf_manifest["clients"]:
                artifact_path = self.run_dir / round_name / client["artifact"]
                local_probabilities.append(
                    predict_proba_artifact(artifact_path, x, rf_manifest["classes"])
                )
            aggregation = rf_manifest.get("aggregation")
            if aggregation == "probability_median":
                probabilities = median_vote(local_probabilities)[0]
            elif aggregation == "soft_voting_sample_weighted":
                weights = [float(weight) for weight in rf_manifest.get("weights", [])]
                probabilities = soft_vote(local_probabilities, weights)[0]
            else:
                raise CertificationError(f"Agrégation RF non prise en charge : {aggregation!r}.")
        else:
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
        if rf_manifest is not None:
            probability_detail = "; ".join(
                f"{name}: {probabilities[i]:.1%}" for i, name in enumerate(classes)
            )
            explanation = (
                f"Ensemble Random Forest expérimental. Classe prédite : {classes[predicted]} "
                f"({probabilities[predicted]:.1%}). Probabilités : {probability_detail}. "
                "Ces probabilités ne représentent pas une certitude clinique."
            )
        else:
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
            "run_id": self.run_id,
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
        anchoring = AnchoringService(
            self.run_id,
            self.ledger_path,
            backend=self.backend,
            fabric_url=self.fabric_url,
        )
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
                "probabilities": {name: float(probabilities[i]) for i, name in enumerate(classes)},
                "explanation_path": explanation_path, "model_path": model_path}

    def _get_decision_record(self, decision_id: str) -> dict | None:
        if self.backend == "local":
            return next(
                (
                    self.ledger._record_from_block(b)
                    for b in self.ledger._read_blocks()
                    if b["record"].get("record_type") == "decision"
                    and b["record"].get("decision_id") == decision_id
                ),
                None,
            )
        for block in self.registry.get_history(decision_id):
            rec = _normalize_block_record(block)
            if rec.get("record_type") == "decision" and rec.get("decision_id") == decision_id:
                return rec
        return None

    def verify_explanation(self, decision_id: str) -> dict:
        record = self._get_decision_record(decision_id)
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
        round_dir = self.run_dir / round_name
        manifest_path = round_dir / "global_model.json"
        if manifest_path.is_file():
            expected = model_record["model_hash"]
            checks = []
            try:
                payload = json.loads(manifest_path.read_text(encoding="utf-8"))
                manifest = payload["manifest"]
                actual = manifest_hash(manifest)
                if actual != expected or payload.get("model_hash") != expected:
                    raise ValueError("empreinte du manifeste différente du certificat")
                for client in manifest["clients"]:
                    artifact_path = round_dir / client["artifact"]
                    artifact_actual = canonical_artifact_hash(artifact_path)
                    checks.append({"client_id": client["client_id"],
                                   "expected_hash": client["artifact_hash"],
                                   "actual_hash": artifact_actual,
                                   "valid": artifact_actual == client["artifact_hash"]})
                preprocess_path = self.run_dir / "preprocess.json"
                preprocess_actual = preprocessing_hash(
                    json.loads(preprocess_path.read_text(encoding="utf-8"))
                )
                preprocess_valid = (
                    preprocess_actual == manifest["preprocess_hash"]
                    and preprocess_actual == model_record.get("preprocess_hash")
                )
                aggregation = manifest.get("aggregation")
                if aggregation == "probability_median":
                    weight_valid = "weights" not in manifest and len(manifest["clients"]) >= 3
                elif aggregation == "soft_voting_sample_weighted":
                    weights = np.asarray(manifest.get("weights", []), dtype=float)
                    expected_weights = [
                        c["n_samples"] / sum(x["n_samples"] for x in manifest["clients"])
                        for c in manifest["clients"]
                    ]
                    weight_valid = (
                        len(weights) == len(manifest["clients"])
                        and np.isfinite(weights).all() and (weights >= 0).all()
                        and np.isclose(weights.sum(), 1.0)
                        and np.allclose(weights, expected_weights)
                    )
                else:
                    weight_valid = False
                valid = all(c["valid"] for c in checks) and preprocess_valid and weight_valid
                reason = "manifeste, modèles locaux, prétraitement et poids conformes" if valid else \
                    "artefact local, prétraitement ou poids d'agrégation modifié"
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                actual, valid, reason = None, False, f"artefact RF illisible ou invalide : {exc}"
                preprocess_actual, preprocess_valid, weight_valid = None, False, False
            return {
                "round_id": round_name, "model_path": str(manifest_path),
                "valid": valid, "expected_hash": expected, "actual_hash": actual,
                "preprocess_hash": preprocess_actual, "preprocess_valid": preprocess_valid,
                "weights_valid": weight_valid, "client_checks": checks, "reason": reason,
            }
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
        decision = self._get_decision_record(decision_id)
        if decision is None:
            raise KeyError(f"Décision inconnue : {decision_id}")
        if self.backend == "fabric":
            provenance = self.registry.get_provenance(
                decision["model_hash"], decision.get("run_id", self.run_id)
            )
        else:
            provenance = self.registry.get_provenance(decision["model_hash"])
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
