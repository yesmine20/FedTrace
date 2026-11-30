"""Tests d'intégration A3 sur Hyperledger Fabric."""

import copy
import hashlib
import json

import pytest

from crypto.signing import generate_keypair, sign


TS = "2026-11-23T12:00:00Z"


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def signed(record, key):
    result = copy.deepcopy(record)
    result["signature"] = sign(result, key)
    return result


def root_model(key):
    return signed({
        "record_type": "model",
        "round_id": "r000",
        "round_index": 0,
        "parent_round_id": "",
        "model_hash": digest("model-0"),
        "strategy": "init",
        "contributions": [],
        "retained": [],
        "discarded": [],
        "metrics": {"accuracy_6": 0.2, "accuracy_normal": 0.9},
        "signer": "server",
        "timestamp": TS,
    }, key)


def contribution(round_index, clinic, parent_hash, key):
    round_id = f"r{round_index:03d}"
    return signed({
        "record_type": "contribution",
        "contribution_id": f"{round_id}:{clinic}",
        "round_id": round_id,
        "round_index": round_index,
        "clinic_id": clinic,
        "n_samples": 100,
        "update_hash": digest(f"update-{round_id}-{clinic}"),
        "base_model_hash": parent_hash,
        "signer": clinic,
        "timestamp": TS,
    }, key)


def model(round_index, parent_id, model_hash, contributions, retained, key,
          signer="server"):
    return signed({
        "record_type": "model",
        "round_id": f"r{round_index:03d}",
        "round_index": round_index,
        "parent_round_id": parent_id,
        "model_hash": model_hash,
        "strategy": "fedavg",
        "contributions": list(contributions),
        "retained": list(retained),
        "discarded": [],
        "metrics": {"accuracy_6": 0.31, "accuracy_normal": 0.99},
        "signer": signer,
        "timestamp": TS,
    }, key)


def decision(decision_id, model_hash, key, case="fabric-test-case"):
    return signed({
        "record_type": "decision",
        "decision_id": decision_id,
        "case_pseudo": case,
        "round_id": "r001",
        "model_hash": model_hash,
        "predicted_class": "Normal",
        "probability": 0.9,
        "explanation_hash": digest("explanation"),
        "validation_status": "pending_clinician_review",
        "signer": "clinic_1",
        "timestamp": TS,
    }, key)


def test_fabric_contract(fabric_registry_world):
    world = fabric_registry_world
    registry, keys = world["registry"], world["keys"]

    # Racine unique et idempotence
    root = root_model(keys["server"])
    root_tx = registry.anchor_model(root)
    assert len(root_tx) == 64
    assert registry.anchor_model(root) == root_tx

    # Contribution : ancrage et rejeu sans doublon
    item = contribution(1, "clinic_1", digest("model-0"), keys["clinic_1"])
    contribution_tx = registry.anchor_contribution(item)
    assert len(contribution_tx) == 64
    assert registry.anchor_contribution(item) == contribution_tx

    # Un contenu différent avec le même identifiant doit être refusé
    changed = copy.deepcopy(item)
    changed["n_samples"] += 1
    changed["signature"] = sign(changed, keys["clinic_1"])
    with pytest.raises(ValueError):
        registry.anchor_contribution(changed)

    # Modèle et vérification
    model_hash = digest("model-1")
    global_model = model(
        1, "r000", model_hash,
        [item["contribution_id"]], ["clinic_1"], keys["server"]
    )
    model_tx = registry.anchor_model(global_model)
    assert len(model_tx) == 64
    assert registry.verify_model(model_hash) == "certified"
    assert registry.verify_model(digest("unknown-model")) == "unknown"

    # Décisions et historique
    for decision_id in ("fabric-d1", "fabric-d2", "fabric-d3"):
        registry.anchor_decision(
            decision(decision_id, model_hash, keys["clinic_1"])
        )

    assert registry.verify_decision("fabric-d1") == "verified"

    history = registry.get_history("fabric-test-case")
    assert len(history) == 3

    # Provenance jusqu'à la racine
    provenance = registry.get_provenance(model_hash)
    assert [entry["model"]["round_index"]
            for entry in provenance["rounds"]] == [1, 0]

    # Un signataire inconnu est refusé
    unknown_key, _ = generate_keypair()
    unknown = contribution(
        2, "clinic_9", model_hash, unknown_key
    )
    with pytest.raises(ValueError):
        registry.anchor_contribution(unknown)

    # Une clinique ne peut pas signer un modèle
    invalid_model = model(
        2, "r001", digest("invalid-model"),
        [], [], keys["clinic_1"], signer="clinic_1"
    )
    with pytest.raises(ValueError):
        registry.anchor_model(invalid_model)

    # Une contribution arrivée après la clôture du round est refusée
    late = contribution(1, "clinic_2", digest("model-0"), keys["clinic_2"])
    with pytest.raises(ValueError):
        registry.anchor_contribution(late)

    # Une décision ne peut pas référencer un modèle inconnu
    bad_decision = decision(
        "fabric-bad-decision", digest("never-anchored"), keys["clinic_1"]
    )
    with pytest.raises(ValueError):
        registry.anchor_decision(bad_decision)

    # Une seconde racine est refusée
    second_root = root_model(keys["server"])
    second_root["model_hash"] = digest("second-root")
    second_root["signature"] = sign(second_root, keys["server"])
    with pytest.raises(ValueError):
        registry.anchor_model(second_root)

    # L'intégrité globale de Fabric reste valide
    assert registry.verify_chain()
