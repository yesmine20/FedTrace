import hashlib
import json

import numpy as np
import pytest

import verification.service as verification_service
from crypto.signing import generate_keypair, sign
from fingerprint import explanation_hash, model_hash, save_explanation, update_hash
from ledger.local import LocalLedger
from verification.service import AuditService


TIMESTAMP = "2026-11-29T12:00:00Z"


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def signed(payload, private_key):
    record = {**payload, "timestamp": TIMESTAMP}
    record["signature"] = sign(record, private_key)
    return record


@pytest.fixture
def audit_case(tmp_path, monkeypatch):
    monkeypatch.setattr(verification_service, "ROOT", tmp_path)
    keys, members = {}, {}
    for signer, role, allowed in (
        ("clinic_1", "clinic", ["contribution", "decision"]),
        ("server", "server", ["model"]),
    ):
        private, public = generate_keypair()
        keys[signer] = private
        members[signer] = {
            "public_key": public, "role": role, "allowed_types": allowed,
        }

    members_path = tmp_path / "members.json"
    members_path.write_text(json.dumps(members), encoding="utf-8")
    monkeypatch.setattr(verification_service, "MEMBERS", members_path)

    run_id = "audit-test"
    run_dir = tmp_path / "offchain" / "runs" / run_id
    for round_name in ("r000", "r001"):
        (run_dir / round_name).mkdir(parents=True, exist_ok=True)
    registry_path = tmp_path / "ledger" / "runs" / f"{run_id}.jsonl"
    ledger = LocalLedger(registry_path, members)

    params0 = {"W": np.zeros((61, 6), dtype=np.float64), "b": np.zeros(6, dtype=np.float64)}
    params1 = {"W": np.full((61, 6), 0.01, dtype=np.float64), "b": np.full(6, 0.02, dtype=np.float64)}
    np.savez(run_dir / "r000" / "global_model.npz", **params0)
    np.savez(run_dir / "r001" / "global_model.npz", **params1)

    hash0, hash1 = model_hash(params0), model_hash(params1)
    ledger.anchor_model(signed({
        "record_type": "model", "round_id": "r000", "round_index": 0,
        "parent_round_id": "", "model_hash": hash0, "strategy": "init",
        "contributions": [], "retained": [], "discarded": [],
        "metrics": {"accuracy_6": 0.2, "accuracy_normal": 0.9},
        "signer": "server",
    }, keys["server"]))
    contribution_id = "r001:clinic_1"
    ledger.anchor_contribution(signed({
        "record_type": "contribution", "contribution_id": contribution_id,
        "round_id": "r001", "round_index": 1, "clinic_id": "clinic_1",
        "n_samples": 100, "update_hash": update_hash(params1),
        "base_model_hash": hash0, "signer": "clinic_1",
    }, keys["clinic_1"]))
    ledger.anchor_model(signed({
        "record_type": "model", "round_id": "r001", "round_index": 1,
        "parent_round_id": "r000", "model_hash": hash1, "strategy": "fedavg",
        "contributions": [contribution_id], "retained": ["clinic_1"],
        "discarded": [], "metrics": {"accuracy_6": 0.3, "accuracy_normal": 0.95},
        "signer": "server",
    }, keys["server"]))

    explanation = "Classe Normal. Facteurs ANA, CRP et ESR."
    decision_id = "dec-test"
    ledger.anchor_decision(signed({
        "record_type": "decision", "decision_id": decision_id,
        "case_pseudo": "pseudo-test", "round_id": "r001", "model_hash": hash1,
        "predicted_class": "Normal", "probability": 0.9,
        "explanation_hash": explanation_hash(explanation),
        "validation_status": "pending_clinician_review", "signer": "clinic_1",
    }, keys["clinic_1"]))
    decision_dir = run_dir / "decisions"
    decision_dir.mkdir()
    save_explanation(decision_dir / f"{decision_id}.txt", explanation)

    return {
        "service": AuditService(run_id, registry_path),
        "run_dir": run_dir,
        "decision_id": decision_id,
        "params1": params1,
    }


def test_provenance_checks_models_to_root_and_explanation(audit_case):
    report = audit_case["service"].provenance_for_decision(audit_case["decision_id"])

    assert report["artifacts_valid"] is True
    assert report["explanation_check"]["valid"] is True
    assert [check["round_id"] for check in report["model_artifact_checks"]] == ["r001", "r000"]
    assert all(check["valid"] for check in report["model_artifact_checks"])
    assert report["provenance"]["rounds"][-1]["model"]["round_id"] == "r000"


def test_provenance_detects_changed_model_weights(audit_case):
    model_path = audit_case["run_dir"] / "r001" / "global_model.npz"
    changed = {key: value.copy() for key, value in audit_case["params1"].items()}
    changed["W"][0, 0] += 0.1
    np.savez(model_path, **changed)

    report = audit_case["service"].provenance_for_decision(audit_case["decision_id"])

    assert report["artifacts_valid"] is False
    assert report["model_artifact_checks"][0]["valid"] is False
    assert report["model_artifact_checks"][0]["reason"] == "poids modifiés après ancrage"


def test_provenance_rejects_float32_model_artifact(audit_case):
    model_path = audit_case["run_dir"] / "r001" / "global_model.npz"
    changed = {key: value.astype(np.float32) for key, value in audit_case["params1"].items()}
    np.savez(model_path, **changed)

    report = audit_case["service"].provenance_for_decision(audit_case["decision_id"])

    assert report["artifacts_valid"] is False
    assert report["model_artifact_checks"][0]["valid"] is False
    assert "float64 attendu" in report["model_artifact_checks"][0]["reason"]


def test_provenance_detects_changed_explanation(audit_case):
    explanation_path = (
        audit_case["run_dir"] / "decisions" / f"{audit_case['decision_id']}.txt"
    )
    explanation_path.write_text("Explication modifiée.", encoding="utf-8")

    report = audit_case["service"].provenance_for_decision(audit_case["decision_id"])

    assert report["artifacts_valid"] is False
    assert report["explanation_check"]["valid"] is False
    assert report["explanation_check"]["reason"] == "explication modifiée après son ancrage"
