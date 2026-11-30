"""Tests hors ligne de l'adaptateur Fabric, de l'agent de file et d'AuditService."""

import hashlib
import io
import json
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse

import numpy as np
import pytest

import anchoring.fabric_registry as fabric_reg_mod
import anchoring.replay as replay_mod
import anchoring.service as anchoring_service_mod
import verification.service as verification_service_mod
from anchoring.agent import AnchorAgent
from anchoring.fabric_registry import FabricAgentAdapter, FabricRegistryAdapter
from anchoring.fake_registry import RegistryUnavailable
from anchoring.queue import AnchorQueue
from anchoring.service import AnchoringService
from crypto.signing import generate_keypair, sign
from verification.service import AuditService, CertificationError


TS = "2026-11-30T12:00:00Z"


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _signed(payload: dict, private_key: str) -> dict:
    rec = {**payload, "timestamp": TS}
    rec["signature"] = sign(rec, private_key)
    return rec


class _FakeHTTPResponse:
    def __init__(self, payload):
        self._raw = json.dumps(payload).encode("utf-8")

    def read(self):
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class _FakeFabricState:
    def __init__(self):
        self.down = False
        self.unreachable = False
        self.blocks = []
        self.by_key = {}


def _make_fake_urlopen(state: _FakeFabricState):
    def fake_urlopen(request, timeout=10):
        if state.unreachable:
            raise URLError("connection refused")
        if state.down:
            raise HTTPError(request.full_url, 503, "Service Unavailable", {}, io.BytesIO(b"fabric down"))

        parsed = urlparse(request.full_url)
        qs = parse_qs(parsed.query)
        method = request.get_method()

        if method == "GET":
            if parsed.path == "/health":
                return _FakeHTTPResponse({"fabric": {"ok": True, "bad_block_index": None, "message": ""}})
            if parsed.path == "/verify-model":
                mh = qs.get("model_hash", [""])[0]
                found = any(b["record"].get("record_type") == "model" and b["record"].get("model_hash") == mh for b in state.blocks)
                return _FakeHTTPResponse({"result": "certified" if found else "unknown"})
            if parsed.path == "/verify-decision":
                did = qs.get("decision_id", [""])[0]
                found = any(b["record"].get("record_type") == "decision" and b["record"].get("decision_id") == did for b in state.blocks)
                return _FakeHTTPResponse({"result": "verified" if found else "unknown"})
            if parsed.path == "/history":
                key = qs.get("key", [""])[0]
                hits = [b for b in state.blocks if key in json.dumps(b["record"])]
                return _FakeHTTPResponse(hits)
            if parsed.path == "/provenance":
                mh = qs.get("model_hash", [""])[0]
                models = {b["record"]["round_id"]: b["record"] for b in state.blocks if b["record"].get("record_type") == "model"}
                contribs = {b["record"]["contribution_id"]: b["record"] for b in state.blocks if b["record"].get("record_type") == "contribution"}
                cur = next((m for m in models.values() if m["model_hash"] == mh), None)
                if cur is None:
                    raise HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(json.dumps({"error": "Modèle inconnu"}).encode("utf-8")))
                rounds = []
                while cur is not None:
                    rounds.append({
                        "model": cur,
                        "contributions": [contribs[cid] for cid in cur["contributions"] if cid in contribs],
                    })
                    cur = models.get(cur["parent_round_id"]) if cur["round_index"] > 0 else None
                return _FakeHTTPResponse({"target_model": mh, "rounds": rounds})
            raise HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b"not found"))

        body = json.loads(request.data.decode("utf-8"))
        kind = body["kind"]
        rec = json.loads(body["canonical"])
        if rec.get("signer") == "clinic_bad":
            raise HTTPError(
                request.full_url, 400, "Bad Request", {},
                io.BytesIO(json.dumps({"error": "Signataire inconnu"}).encode("utf-8")),
            )
        key = rec.get("contribution_id") or rec.get("round_id") or rec.get("decision_id")
        existing = state.by_key.get((kind, key))
        if existing is not None:
            if existing["record"] == rec:
                return _FakeHTTPResponse({"status": "ok", "block_hash": existing["block_hash"]})
            raise HTTPError(
                request.full_url, 409, "Conflict", {},
                io.BytesIO(json.dumps({"error": "Conflit d'idempotence"}).encode("utf-8")),
            )
        tx = _digest(f"tx-{len(state.blocks)}-{key}")
        block = {
            "index": len(state.blocks),
            "record": rec,
            "canonical": body["canonical"],
            "signature": body["signature"],
            "block_hash": tx,
        }
        state.blocks.append(block)
        state.by_key[(kind, key)] = block
        return _FakeHTTPResponse({"status": "ok", "block_hash": tx})

    return fake_urlopen


@pytest.fixture
def mock_fabric(monkeypatch):
    state = _FakeFabricState()
    monkeypatch.setattr(fabric_reg_mod, "urlopen", _make_fake_urlopen(state))
    return state, "http://localhost:3001"


def test_fabric_agent_adapter_handles_ok_reject_and_outage(tmp_path, mock_fabric):
    state, url = mock_fabric
    priv, _ = generate_keypair()
    registry = FabricRegistryAdapter(base_url=url)
    agent = AnchorAgent(AnchorQueue(tmp_path / "q.db", base_delay=0.0), FabricAgentAdapter(registry))

    base_payload = {
        "record_type": "contribution",
        "contribution_id": "r001:clinic_1",
        "round_id": "r001",
        "round_index": 1,
        "clinic_id": "clinic_1",
        "n_samples": 10,
        "update_hash": _digest("u1"),
        "base_model_hash": _digest("m0"),
        "signer": "clinic_1",
    }
    ok_contrib = _signed(base_payload, priv)
    agent.submit("r001:clinic_1", "contribution", 1, ok_contrib)
    assert agent.queue.counts() == {"done": 1}

    # Rejeu idempotent
    assert FabricAgentAdapter(registry).anchor("r001:clinic_1", "contribution", ok_contrib) == "ok"

    # Refus métier HTTP 4xx -> statut failed définitif (rejected: ...)
    bad_contrib = _signed({**base_payload, "contribution_id": "r001:clinic_bad", "clinic_id": "clinic_bad", "signer": "clinic_bad"}, priv)
    agent.submit("r001:clinic_bad", "contribution", 1, bad_contrib)
    assert agent.queue.get("r001:clinic_bad")["status"] == "failed"
    assert agent.queue.get("r001:clinic_bad")["last_error"].startswith("rejected:")

    # Panne HTTP 503 -> reste pending puis rejoué avec succès
    state.down = True
    pending_contrib = _signed({**base_payload, "contribution_id": "r001:clinic_2", "clinic_id": "clinic_2", "signer": "clinic_2"}, priv)
    agent.submit("r001:clinic_2", "contribution", 1, pending_contrib)
    assert agent.queue.get("r001:clinic_2")["status"] == "pending"

    state.down = False
    agent.flush(now=1e12)
    assert agent.queue.get("r001:clinic_2")["status"] == "done"
    agent.queue.close()


def test_fabric_unreachable_raises_registry_unavailable(mock_fabric):
    state, url = mock_fabric
    state.unreachable = True
    registry = FabricRegistryAdapter(base_url=url, timeout=1)
    with pytest.raises(RegistryUnavailable):
        registry.verify_model(_digest("x"))
    check = registry.verify_chain()
    assert not check
    assert check.ok is False
    assert check.reason


def test_audit_service_fabric_without_jsonl_and_queue_gate(tmp_path, monkeypatch, mock_fabric):
    _, url = mock_fabric
    monkeypatch.setattr(verification_service_mod, "ROOT", tmp_path)
    monkeypatch.setattr(anchoring_service_mod, "ROOT", tmp_path)
    monkeypatch.setattr(verification_service_mod, "PRIVATE_DIR", tmp_path / "secrets")
    monkeypatch.setattr(anchoring_service_mod, "PRIVATE_DIR", tmp_path / "secrets")

    (tmp_path / "secrets").mkdir(parents=True)
    for name in ("clinic_1", "server"):
        priv, _ = generate_keypair()
        (tmp_path / "secrets" / f"{name}.key").write_text(priv, encoding="utf-8")
    (tmp_path / "secrets" / "pseudo.key").write_text("00" * 32, encoding="utf-8")

    run_id = "run-fabric-test"
    run_dir = tmp_path / "offchain" / "runs" / run_id
    (run_dir / "r000").mkdir(parents=True)
    (run_dir / "r001").mkdir(parents=True)
    (run_dir / "run_meta.json").write_text(
        json.dumps({"run_id": run_id, "anchor_backend": "fabric", "fabric_url": url}),
        encoding="utf-8",
    )

    meta = {
        "feature_columns": ["f1", "f2"],
        "means": {"f1": 0.0, "f2": 0.0},
        "stds": {"f1": 1.0, "f2": 1.0},
        "classes": ["Normal", "MaladieA"],
    }
    (run_dir / "preprocess.json").write_text(json.dumps(meta), encoding="utf-8")

    p0 = {"W": np.zeros((2, 2), dtype=np.float64), "b": np.zeros(2, dtype=np.float64)}
    p1 = {"W": np.ones((2, 2), dtype=np.float64) * 0.2, "b": np.zeros(2, dtype=np.float64)}
    np.savez(run_dir / "r000" / "global_model.npz", **p0)
    np.savez(run_dir / "r001" / "global_model.npz", **p1)

    anchoring = AnchoringService(run_id, backend="fabric", fabric_url=url)
    anchoring.set_preprocessing(meta)
    tx0 = anchoring.anchor_initial_model(p0, {"accuracy_6": 0.5, "accuracy_normal": 0.8})
    txc = anchoring.anchor_contribution("clinic_1", 1, run_dir / "r001" / "global_model.npz", 50)
    tx1 = anchoring.anchor_model(
        1, run_dir / "r001" / "global_model.npz",
        {"accuracy_6": 0.7, "accuracy_normal": 0.9},
        "fedavg", ["clinic_1"], [], ["clinic_1"],
    )
    anchoring.close()
    assert len(tx0) == 64 and len(txc) == 64 and len(tx1) == 64
    assert not (tmp_path / "ledger" / "runs" / f"{run_id}.jsonl").exists()

    # AuditService fonctionne sans fichier .jsonl
    audit = AuditService(run_id)
    assert audit.backend == "fabric"
    assert audit.verify_chain()
    assert [m["round_id"] for m in audit.models()] == ["r000", "r001"]

    diag = audit.diagnose({"f1": 1.0, "f2": -0.5, "round_id": "r001", "case_pseudo": "patient-1"})
    assert diag["anchor_status"] == "anchored"
    dec_id = diag["record"]["decision_id"]

    overview = audit.audit_overview()
    assert len(overview["models"]) == 2
    assert len(overview["contributions"]) == 1
    assert len(overview["decisions"]) == 1

    prov = audit.provenance_for_decision(dec_id)
    assert prov["artifacts_valid"] is True

    # Modèle en attente dans la file -> refus par la porte même s'il existe
    q = AnchorQueue(tmp_path / "ledger" / "runs" / f"{run_id}.queue.db")
    q.enqueue("model:r002", "model", 2, {"round_id": "r002"})
    q.close()
    with pytest.raises(CertificationError, match="file"):
        audit.diagnose({"f1": 1.0, "f2": -0.5, "round_id": "r002"})


def test_replay_resolves_fabric_backend_from_run_meta(tmp_path, monkeypatch):
    monkeypatch.setattr(replay_mod, "ROOT", tmp_path)
    run_id = "r-fab"
    run_dir = tmp_path / "offchain" / "runs" / run_id
    run_dir.mkdir(parents=True)
    (run_dir / "run_meta.json").write_text(
        json.dumps({"anchor_backend": "fabric", "fabric_url": "http://localhost:3999"}),
        encoding="utf-8",
    )
    backend, url = replay_mod._resolve_backend(run_id, None, None)
    assert backend == "fabric"
    assert url == "http://localhost:3999"
