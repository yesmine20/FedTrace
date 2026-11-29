"""Contrat A3 : tester l'interface du registre, pas son stockage interne."""

import copy
import hashlib
import json

import pytest

from crypto.signing import generate_keypair, sign


CLINICS = ("clinic_1", "clinic_2", "clinic_3")
TS = "2026-11-23T12:00:00Z"


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def signed(record, key):
    result = copy.deepcopy(record)
    result["signature"] = sign(result, key)
    return result


def root_model(server_key):
    return signed({
        "record_type": "model", "round_id": "r000", "round_index": 0,
        "parent_round_id": "", "model_hash": digest("model-0"),
        "strategy": "init", "contributions": [], "retained": [], "discarded": [],
        "metrics": {"accuracy_6": 0.2, "accuracy_normal": 0.9},
        "signer": "server", "timestamp": TS,
    }, server_key)


def contribution(round_index, clinic, parent_hash, key, suffix=""):
    round_id = f"r{round_index:03d}"
    return signed({
        "record_type": "contribution", "contribution_id": f"{round_id}:{clinic}",
        "round_id": round_id, "round_index": round_index, "clinic_id": clinic,
        "n_samples": 100, "update_hash": digest(f"update-{round_id}-{clinic}{suffix}"),
        "base_model_hash": parent_hash, "signer": clinic,
        "timestamp": TS,
    }, key)


def model(round_index, parent_round_id, model_hash, contributions, retained, server_key,
          discarded=(), signer="server"):
    round_id = f"r{round_index:03d}"
    value = {
        "record_type": "model", "round_id": round_id, "round_index": round_index,
        "parent_round_id": parent_round_id, "model_hash": model_hash,
        "strategy": "init" if round_index == 0 else "fedavg",
        "contributions": list(contributions), "retained": list(retained),
        "discarded": [{"clinic_id": c, "reason": "outlier"} for c in discarded],
        "metrics": {"accuracy_6": 0.31, "accuracy_normal": 0.99},
        "signer": signer, "timestamp": TS,
    }
    return signed(value, server_key)


def decision(decision_id, round_index, model_hash, signer, key, case="case-001"):
    return signed({
        "record_type": "decision", "decision_id": decision_id,
        "case_pseudo": case, "round_id": f"r{round_index:03d}",
        "model_hash": model_hash, "predicted_class": "Normal", "probability": 0.9,
        "explanation_hash": digest("explanation"),
        "validation_status": "pending_clinician_review", "signer": signer,
        "timestamp": TS,
    }, key)


def root_tx(world):
    return world["registry"].anchor_model(root_model(world["keys"]["server"]))


def run_round(world, round_index):
    registry, keys = world["registry"], world["keys"]
    parent_hash = digest(f"model-{round_index - 1}") if round_index > 1 else digest("model-0")
    contribution_ids = []
    for clinic in CLINICS:
        item = contribution(round_index, clinic, parent_hash, keys[clinic])
        registry.anchor_contribution(item)
        contribution_ids.append(item["contribution_id"])
    model_hash = digest(f"model-{round_index}")
    registry.anchor_model(model(round_index, f"r{round_index - 1:03d}", model_hash,
                                contribution_ids, CLINICS, keys["server"]))
    return model_hash


def blocks(world):
    return [json.loads(line) for line in world["path"].read_text(encoding="utf-8").splitlines()]


def test_va3_1_anchor_contribution_model_decision_and_chain_valid(registry_world):
    world = registry_world
    registry, keys = world["registry"], world["keys"]
    root_tx(world)
    c = contribution(1, "clinic_1", digest("model-0"), keys["clinic_1"])
    c_tx = registry.anchor_contribution(c)
    m_hash = digest("model-1")
    m = model(1, "r000", m_hash, [c["contribution_id"]], ["clinic_1"], keys["server"])
    m_tx = registry.anchor_model(m)
    d_tx = registry.anchor_decision(decision("d-1", 1, m_hash, "clinic_1", keys["clinic_1"]))
    assert all(len(tx) == 64 for tx in (c_tx, m_tx, d_tx))
    assert len({c_tx, m_tx, d_tx}) == 3
    assert registry.verify_model(m_hash) == "certified"
    assert registry.verify_decision("d-1") == "verified"
    assert registry.verify_chain()

    block = blocks(world)[1]
    assert set(block) == {"index", "prev_hash", "timestamp", "record", "signer", "signature", "block_hash"}
    hashed_fields = {k: v for k, v in block.items() if k != "block_hash"}
    canonical = json.dumps(hashed_fields, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False, allow_nan=False).encode("utf-8")
    assert hashlib.sha256(canonical).hexdigest() == c_tx == block["block_hash"]


def test_va3_2_altered_jsonl_reports_the_bad_block(registry_world, tamper_block):
    world = registry_world
    root_tx(world)
    world["registry"].anchor_contribution(
        contribution(1, "clinic_1", digest("model-0"), world["keys"]["clinic_1"])
    )
    tamper_block(world["path"], 1, lambda block: block["record"].update(n_samples=101))
    result = world["registry"].verify_chain()
    assert not result
    assert result.bad_block_index == 1


def test_va3_3_replaying_contribution_returns_same_transaction(registry_world):
    world = registry_world
    root_tx(world)
    item = contribution(1, "clinic_1", digest("model-0"), world["keys"]["clinic_1"])
    first = world["registry"].anchor_contribution(item)
    assert world["registry"].anchor_contribution(item) == first
    assert len([b for b in blocks(world) if b["record"].get("contribution_id") == item["contribution_id"]]) == 1


def test_va3_4_signer_absent_from_members_is_refused(registry_world):
    world = registry_world
    root_tx(world)
    unknown_private, _ = generate_keypair()
    item = contribution(1, "clinic_9", digest("model-0"), unknown_private)
    with pytest.raises(ValueError):
        world["registry"].anchor_contribution(item)


def test_va3_5_clinic_cannot_anchor_a_model(registry_world):
    world = registry_world
    item = model(0, "", digest("model-0"), [], [], world["keys"]["clinic_1"],
                 signer="clinic_1")
    with pytest.raises(ValueError):
        world["registry"].anchor_model(item)


@pytest.mark.parametrize("failure", ["parent", "contribution"])
def test_va3_6_model_with_missing_parent_or_contribution_is_refused(registry_world, failure):
    world = registry_world
    root_tx(world)
    if failure == "parent":
        item = model(2, "r001", digest("model-2"), [], [], world["keys"]["server"])
    else:
        item = model(1, "r000", digest("model-1"), ["r001:clinic_1"],
                     ["clinic_1"], world["keys"]["server"])
    with pytest.raises(ValueError):
        world["registry"].anchor_model(item)


def test_va3_7_unknown_model_returns_unknown(registry_world):
    assert registry_world["registry"].verify_model(digest("never-anchored")) == "unknown"


def test_va3_8_history_returns_three_entries_in_chronological_order(registry_world):
    world = registry_world
    registry, keys = world["registry"], world["keys"]
    root_tx(world)
    for i in range(3):
        registry.anchor_decision(decision(f"d-{i}", 0, digest("model-0"),
                                          "clinic_1", keys["clinic_1"], case="same-key"))
    history = registry.get_history("same-key")
    assert len(history) == 3
    assert [block["index"] for block in history] == sorted(block["index"] for block in history)


def test_va3_9_provenance_of_round_five_reaches_root_and_lists_contributions(registry_world):
    world = registry_world
    registry, keys = world["registry"], world["keys"]
    root_tx(world)
    parent_hash = digest("model-0")
    for r in range(1, 6):
        round_id = f"r{r:03d}"
        item = contribution(r, "clinic_1", parent_hash, keys["clinic_1"])
        registry.anchor_contribution(item)
        parent_hash = digest(f"model-{r}")
        registry.anchor_model(model(r, f"r{r-1:03d}", parent_hash,
                                    [item["contribution_id"]], ["clinic_1"], keys["server"]))
    provenance = registry.get_provenance(parent_hash)
    assert [entry["model"]["round_index"] for entry in provenance["rounds"]] == [5, 4, 3, 2, 1, 0]
    assert [len(entry["contributions"]) for entry in provenance["rounds"]] == [1, 1, 1, 1, 1, 0]


def test_va3_10_falsified_contribution_signature_is_refused(registry_world):
    world = registry_world
    root_tx(world)
    item = contribution(1, "clinic_1", digest("model-0"), world["keys"]["clinic_1"])
    item["signature"] = "0" * 128
    with pytest.raises(ValueError, match="Signature"):
        world["registry"].anchor_contribution(item)


def test_identical_replay_is_idempotent_and_changed_content_is_rejected(registry_world):
    world = registry_world
    root_tx(world)
    item = contribution(1, "clinic_1", digest("model-0"), world["keys"]["clinic_1"])
    tx = world["registry"].anchor_contribution(item)
    assert world["registry"].anchor_contribution(item) == tx
    changed = copy.deepcopy(item)
    changed["n_samples"] += 1
    changed["signature"] = sign(changed, world["keys"]["clinic_1"])
    with pytest.raises(ValueError, match="idempotence"):
        world["registry"].anchor_contribution(changed)


def test_round_rejects_late_contribution(registry_world):
    world = registry_world
    registry, keys = world["registry"], world["keys"]
    root_tx(world)
    c1 = contribution(1, "clinic_1", digest("model-0"), keys["clinic_1"])
    c2 = contribution(1, "clinic_2", digest("model-0"), keys["clinic_2"])
    registry.anchor_contribution(c1)
    registry.anchor_contribution(c2)
    registry.anchor_model(model(1, "r000", digest("model-1"),
                                [c1["contribution_id"], c2["contribution_id"]],
                                ["clinic_1", "clinic_2"], keys["server"]))
    with pytest.raises(ValueError, match="fermé"):
        registry.anchor_contribution(contribution(1, "clinic_3", digest("model-0"), keys["clinic_3"]))


def test_model_must_account_for_every_anchored_contribution(registry_world):
    world = registry_world
    registry, keys = world["registry"], world["keys"]
    root_tx(world)
    items = [contribution(1, clinic, digest("model-0"), keys[clinic]) for clinic in CLINICS]
    for item in items:
        registry.anchor_contribution(item)
    with pytest.raises(ValueError, match="toutes les contributions"):
        registry.anchor_model(model(1, "r000", digest("model-1"),
                                   [items[0]["contribution_id"], items[1]["contribution_id"]],
                                   ["clinic_1", "clinic_2"], keys["server"]))


def test_decision_must_reference_an_anchored_model(registry_world):
    world = registry_world
    bad = decision("d-bad", 1, digest("unknown-model"), "clinic_1", world["keys"]["clinic_1"])
    with pytest.raises(ValueError, match="modèle non ancré"):
        world["registry"].anchor_decision(bad)
