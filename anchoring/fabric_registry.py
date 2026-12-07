"""Adaptateurs Python vers le registre Hyperledger Fabric (API HTTP Node.js)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from anchoring.fake_registry import RegistryUnavailable
from crypto.signing import canonical_bytes
from ledger.local import ChainVerification


@dataclass(frozen=True)
class FabricChainVerification(ChainVerification):
    """Résultat de verify_chain() compatible avec LocalLedger et l'API Fabric."""

    @property
    def ok(self) -> bool:
        return self.valid

    @property
    def message(self) -> str:
        return self.reason or ""


def _extract_error_message(raw_message: str) -> str:
    try:
        parsed = json.loads(raw_message)
        if isinstance(parsed, dict) and parsed.get("error"):
            return str(parsed["error"])
    except ValueError:
        pass
    return raw_message


def _business_key(kind: str, record: dict) -> str:
    if kind == "contribution":
        return str(record.get("contribution_id", ""))
    if kind == "model":
        return str(record.get("round_id", ""))
    if kind == "decision":
        return str(record.get("decision_id", ""))
    return ""


class FabricRegistryAdapter:
    """Implémente le contrat à 7 opérations du registre via l'API HTTP Fabric."""

    def __init__(
        self,
        base_url: str = "http://localhost:3001",
        timeout: int = 10,
        run_id: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.run_id = run_id
        self.last_block_hash = ""
        self.tx_hashes: dict[tuple[str, str], str] = {}

    def _run_key(self, key: str) -> str:
        if self.run_id is None or key.startswith(f"{self.run_id}:"):
            return key
        return f"{self.run_id}:{key}"

    def _request(self, method: str, path: str, data=None):
        url = f"{self.base_url}{path}"
        body = None
        headers = {"Accept": "application/json"}

        if data is not None:
            body = json.dumps(data).encode("utf-8")
            headers["Content-Type"] = "application/json"

        request = Request(url, data=body, headers=headers, method=method)

        try:
            with urlopen(request, timeout=self.timeout) as response:
                raw = response.read().decode("utf-8")
                return json.loads(raw) if raw else {}

        except HTTPError as exc:
            message = exc.read().decode("utf-8", errors="replace")
            if exc.code < 500:
                return {"error": _extract_error_message(message), "rejected": True}
            raise RegistryUnavailable(
                f"Erreur du serveur Fabric : HTTP {exc.code}"
            ) from exc

        except (URLError, TimeoutError, OSError) as exc:
            raise RegistryUnavailable(
                f"Registre Fabric indisponible : {exc}"
            ) from exc

    def anchor(self, idem_key: str, kind: str, record: dict) -> str:
        """Ancre une contribution, un modèle ou une décision et retourne le hash de transaction."""
        if kind not in ("contribution", "model", "decision"):
            raise ValueError("Type d'ancrage non autorisé.")
        if not isinstance(record, dict) or record.get("record_type") != kind:
            raise ValueError(f"Enregistrement invalide pour le type {kind}.")
        if self.run_id is not None and record.get("run_id") not in (None, self.run_id):
            raise ValueError("L'enregistrement ne correspond pas au run de cet adaptateur.")

        canonical = canonical_bytes(record).decode("utf-8")
        signature = record.get("signature")
        if not signature:
            raise ValueError("Signature absente.")

        result = self._request(
            "POST",
            "/anchor",
            {
                "kind": kind,
                "canonical": canonical,
                "signature": signature,
            },
        )

        if result.get("error") or result.get("status") != "ok":
            raise ValueError(str(result.get("error", "Ancrage refusé par Fabric.")))

        tx_hash = result.get("transaction_id", result.get("block_hash", ""))
        if len(tx_hash) != 64 or any(c not in "0123456789abcdef" for c in tx_hash):
            raise ValueError("Hash de transaction Fabric invalide.")

        self.last_block_hash = tx_hash
        bkey = _business_key(kind, record)
        if bkey:
            self.tx_hashes[(kind, bkey)] = tx_hash
        return tx_hash

    def anchor_contribution(self, record: dict) -> str:
        return self.anchor(record["contribution_id"], "contribution", record)

    def anchor_model(self, record: dict) -> str:
        return self.anchor(record["round_id"], "model", record)

    def anchor_decision(self, record: dict) -> str:
        return self.anchor(record["decision_id"], "decision", record)

    def _get(self, path: str, parameter: str, value: str):
        result = self._request("GET", f"{path}?{urlencode({parameter: value})}")
        if isinstance(result, dict):
            if result.get("error"):
                raise ValueError(result["error"])
            return result.get("result", result)
        return result

    def verify_model(self, model_hash: str) -> str:
        result = self._get("/verify-model", "model_hash", model_hash)
        if isinstance(result, dict):
            result = result.get("result", result.get("status", "unknown"))
        return str(result).strip().strip('"').lower()

    def verify_decision(self, decision_id: str) -> str:
        result = self._get("/verify-decision", "decision_id", decision_id)
        if isinstance(result, dict):
            result = result.get("result", result.get("status", "unknown"))
        return str(result).strip().strip('"').lower()

    def get_provenance(self, model_hash: str, run_id: str | None = None) -> dict:
        params = {"model_hash": model_hash}
        resolved_run_id = run_id or self.run_id
        if resolved_run_id is not None:
            params["run_id"] = resolved_run_id
        result = self._request("GET", f"/provenance?{urlencode(params)}")
        if isinstance(result, dict):
            if result.get("error"):
                raise ValueError(result["error"])
            return result.get("result", result)
        return result

    def get_history(self, key: str) -> list[dict]:
        result = self._get("/history", "key", self._run_key(key))
        if isinstance(result, dict):
            return result.get("history", result.get("records", []))
        return list(result)

    def verify_chain(self) -> FabricChainVerification:
        try:
            result = self._request("GET", "/health")
        except RegistryUnavailable as exc:
            return FabricChainVerification(False, None, str(exc))
        fabric = result.get("fabric", {}) if isinstance(result, dict) else {}
        ok = bool(fabric.get("ok", False))
        bad_index = fabric.get("bad_block_index")
        message = fabric.get("message") or fabric.get("reason") or (
            "" if ok else "Chaîne Fabric indisponible ou invalide."
        )
        return FabricChainVerification(ok, bad_index, message)


class FabricAgentAdapter:
    """Adaptateur entre AnchorAgent et FabricRegistryAdapter (même contrat que LocalRegistryAdapter)."""

    def __init__(self, registry: FabricRegistryAdapter):
        self.registry = registry

    def anchor(self, idem_key: str, kind: str, record: dict) -> str:
        if not isinstance(record, dict):
            return "rejected: record must be a JSON object"

        try:
            if kind == "contribution":
                if record.get("record_type") != "contribution":
                    return "rejected: contribution record_type mismatch"
                if idem_key != record.get("contribution_id"):
                    return "rejected: contribution idempotency key mismatch"
                self.registry.anchor_contribution(record)

            elif kind == "model":
                if record.get("record_type") != "model":
                    return "rejected: model record_type mismatch"
                round_id = record.get("round_id")
                if idem_key not in (round_id, f"model:{round_id}"):
                    return "rejected: model idempotency key mismatch"
                self.registry.anchor_model(record)

            elif kind == "decision":
                if record.get("record_type") != "decision":
                    return "rejected: decision record_type mismatch"
                if idem_key != record.get("decision_id"):
                    return "rejected: decision idempotency key mismatch"
                self.registry.anchor_decision(record)

            else:
                return f"rejected: unsupported record kind {kind!r}"

            return "ok"

        except ValueError as exc:
            return f"rejected: {exc}"


__all__ = ["FabricRegistryAdapter", "FabricAgentAdapter", "FabricChainVerification"]
