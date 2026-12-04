"""Assemblage d'ancrage local utilisé par les hooks du serveur.

Les poids et les explications restent hors chaîne. Seuls leurs SHA-256 et les
métadonnées minimales signées sont inscrits dans le registre JSONL local.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from anchoring.agent import AnchorAgent
from anchoring.fabric_registry import FabricAgentAdapter
from anchoring.factory import make_fabric_registry, make_local_registry
from anchoring.queue import AnchorQueue
from crypto.signing import sign
from fingerprint import model_hash, preprocessing_hash, update_hash
from federation.ids import contribution_id, round_id
from federation.params_io import load_params
from ledger.local import LocalLedger


ROOT = Path(__file__).resolve().parents[1]
MEMBERS = ROOT / "ledger" / "members.json"
PRIVATE_DIR = ROOT / "secrets"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


class AnchoringService:
    """Une file durable et un registre isolés par run de fédération."""

    def __init__(self, run_id: str, ledger_path: str | Path | None = None,
                 anchor_contributions: bool = True, backend: str = "local",
                 fabric_url: str = "http://localhost:3001", server_signer: str = "server"):
        if ledger_path is None:
            ledger_path = ROOT / "ledger" / "runs" / f"{run_id}.jsonl"
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.queue_path = self.ledger_path.with_suffix(".queue.db")
        self.queue = AnchorQueue(self.queue_path)
        self.backend = backend
        self.fabric_url = fabric_url

        if backend == "fabric":
            self.ledger = None
            self.registry = make_fabric_registry(fabric_url, run_id=run_id)
            agent_registry = FabricAgentAdapter(self.registry)
        elif backend == "local":
            self.ledger = LocalLedger(self.ledger_path, MEMBERS)
            self.registry = make_local_registry(self.ledger)
            agent_registry = self.registry
        else:
            raise ValueError(f"Backend inconnu : {backend}")

        self.agent = AnchorAgent(self.queue, agent_registry)
        self.run_id = run_id
        self.anchor_contributions = anchor_contributions
        self.server_signer = server_signer
        self.preprocess_hash: str | None = None
        self.parent_hash: str | None = None
        self.parent_round = ""

    def _signed(self, payload: dict, signer: str) -> dict:
        path = PRIVATE_DIR / f"{signer}.key"
        if not path.is_file():
            raise FileNotFoundError(
                f"Clé privée absente : {path}. Lancez `python -m crypto.make_keys` avant la fédération."
            )
        record = {**payload, "run_id": self.run_id, "signer": signer, "timestamp": utc_now()}
        record["signature"] = sign(record, path.read_text(encoding="utf-8").strip())
        return record

    def _submit(self, key: str, kind: str, index: int, record: dict) -> str:
        self.agent.submit(key, kind, index, record)
        state = self.queue.get(key)
        if state is None or state["status"] != "done":
            return ""
        return self._transaction_for(key, record)

    def _transaction_for(self, key: str, record: dict) -> str:
        if self.backend == "fabric":
            kind = record.get("record_type", "")
            bkey = (
                record.get("contribution_id")
                or record.get("round_id")
                or record.get("decision_id")
                or ""
            )
            tx = self.registry.tx_hashes.get((kind, bkey))
            if tx:
                return tx
            if bkey:
                for block in self.registry.get_history(bkey):
                    rec = block.get("record", {})
                    if rec.get("record_type") == kind and block.get("block_hash"):
                        if kind == "model" and rec.get("model_hash") != record.get("model_hash"):
                            continue
                        if kind == "contribution" and rec.get("update_hash") != record.get("update_hash"):
                            continue
                        return block["block_hash"]
            if self.registry.last_block_hash:
                return self.registry.last_block_hash
            raise RuntimeError(f"Transaction Fabric introuvable après ancrage : {key}")

        blocks = self.ledger._read_blocks(use_cache=True)
        for block in blocks:
            anchored = self.ledger._record_from_block(block)
            if anchored == record:
                return block["block_hash"]
        raise RuntimeError(f"Transaction du registre introuvable après ancrage : {key}")

    def anchor_initial_model(self, params: dict, metrics: dict, *, digest: str | None = None) -> str:
        digest = digest or model_hash(params)
        payload = {
            "record_type": "model", "round_id": round_id(0), "round_index": 0,
            "parent_round_id": "", "model_hash": digest, "strategy": "init",
            "strategy_params": {"audit_mode": "full" if self.anchor_contributions else "models_only"},
            "contributions": [], "retained": [], "discarded": [], "metrics": metrics,
        }
        if self.preprocess_hash is not None:
            payload["preprocess_hash"] = self.preprocess_hash
        record = self._signed(payload, self.server_signer)
        tx = self._submit("model:r000", "model", 0, record)
        if tx:
            self.parent_hash, self.parent_round = digest, round_id(0)
        return tx

    def anchor_contribution(self, clinic: str, index: int, path: str | Path,
                            n_samples: int, *, artifact_hash: str | None = None,
                            base_model_hash: str | None = None) -> str:
        if not self.anchor_contributions:
            return ""
        if self.parent_hash is None:
            raise RuntimeError("Le modèle parent doit être certifié avant les contributions.")
        cid = contribution_id(index, clinic)
        record = self._signed({
            "record_type": "contribution", "contribution_id": cid,
            "round_id": round_id(index), "round_index": index,
            "clinic_id": clinic, "n_samples": int(n_samples),
            "update_hash": artifact_hash or update_hash(load_params(path)),
            # FedAvg and distilled RF clients use the previous certified global
            # model as their parent; RF consumes it as a probability teacher.
            "base_model_hash": base_model_hash or self.parent_hash,
            "privacy": {"mechanism": "none"},
        }, clinic)
        return self._submit(cid, "contribution", index, record)

    def ensure_round_contributions(self, index: int, clinic_ids: list[str]) -> None:
        """La porte d'agrégation reste fermée tant que toutes les preuves ne sont pas ancrées."""
        if not self.anchor_contributions:
            return
        self.agent.flush()
        pending = [contribution_id(index, cid) for cid in clinic_ids
                   if (self.queue.get(contribution_id(index, cid)) or {}).get("status") != "done"]
        if pending:
            raise RuntimeError(
                f"Round {round_id(index)} non agrégé : contributions non ancrées {pending}. "
                f"Les enregistrements sont conservés dans {self.queue_path}; relancez "
                f"`python -m anchoring.replay --run-id {self.run_id}` après rétablissement du registre."
            )

    def anchor_model(self, index: int, path: str | Path, metrics: dict,
                     strategy: str, retained: list[str], discarded: list[dict],
                     clinic_ids: list[str], strategy_params: dict | None = None,
                     *, digest: str | None = None) -> str:
        digest = digest or model_hash(load_params(path))
        audit_mode = "full" if self.anchor_contributions else "models_only"
        if not self.anchor_contributions:
            clinic_ids, retained, discarded = [], [], []
        payload = {
            "record_type": "model", "round_id": round_id(index),
            "round_index": index, "parent_round_id": self.parent_round,
            "model_hash": digest, "strategy": strategy,
            "strategy_params": {**(strategy_params or {}), "audit_mode": audit_mode},
            "contributions": [contribution_id(index, cid) for cid in clinic_ids],
            "retained": list(retained), "discarded": list(discarded),
            "metrics": metrics,
        }
        if self.preprocess_hash is not None:
            payload["preprocess_hash"] = self.preprocess_hash
        record = self._signed(payload, self.server_signer)
        tx = self._submit(f"model:{round_id(index)}", "model", index, record)
        if tx:
            self.parent_hash, self.parent_round = digest, round_id(index)
        return tx

    def anchor_decision(self, record: dict) -> str:
        """Ancre ou met durablement en file une décision signée."""
        if record.get("record_type") != "decision" or not record.get("decision_id"):
            raise ValueError("Une décision signée avec decision_id est requise.")
        index = int(str(record["round_id"])[1:])
        return self._submit(record["decision_id"], "decision", index, record)

    def set_preprocessing(self, metadata: dict) -> str:
        """Lie les certificats du run au contrat d'inférence hors chaîne."""
        digest = preprocessing_hash(metadata)
        if self.preprocess_hash is not None and self.preprocess_hash != digest:
            raise ValueError("Les métadonnées de prétraitement du run ne peuvent pas changer.")
        self.preprocess_hash = digest
        return digest

    def close(self):
        self.queue.close()


_ACTIVE: AnchoringService | None = None


def activate(service: AnchoringService | None) -> None:
    global _ACTIVE
    _ACTIVE = service


def active_service() -> AnchoringService | None:
    return _ACTIVE
