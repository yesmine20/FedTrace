"""Scénario 5 (partie provenance) sur le VRAI pipeline : AnchoringService + LocalLedger + AuditService.

Fédération ancrée (10 rounds) -> diagnostic -> provenance remontée jusqu'au round 0.

Prérequis : les clés existent (python -m crypto.make_keys).
Démo :  python scripts/scenario5_real.py
Test :  pytest scripts/scenario5_real.py -v
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pytest

from federation import server
from verification.service import AuditService

ROUNDS = 10
N_CLINICS = 3
KEYS_OK = (ROOT / "secrets" / "server.key").is_file() and (ROOT / "secrets" / "pseudo.key").is_file()


def run_real_scenario() -> dict:
    t0 = time.perf_counter()
    run_id = server.run_federation(n_rounds=ROUNDS, seed=42, strategy="fedavg",
                                   update_latest_history=False)     # ancrage réel activé
    t_fed = time.perf_counter() - t0

    audit = AuditService(run_id)
    blocks = audit.ledger._read_blocks()
    types = [b["record"].get("record_type") for b in blocks]

    # Un cas de démonstration : les variables valent leur moyenne d'entraînement
    meta = json.loads((ROOT / "offchain" / "runs" / run_id / "preprocess.json").read_text(encoding="utf-8"))
    row = {**meta["means"], "round_id": f"r{ROUNDS:03d}", "case_pseudo": "cas-demo-scenario5"}
    t1 = time.perf_counter()
    out = audit.diagnose(row)
    decision_id = out["record"]["decision_id"]
    t_diag = time.perf_counter() - t1

    t2 = time.perf_counter()
    prov = audit.provenance_for_decision(decision_id)
    t_prov = time.perf_counter() - t2

    round_ids = sorted({lvl["model"]["round_id"] for lvl in prov["provenance"]["rounds"]})
    return {
        "run_id": run_id, "decision_id": decision_id,
        "ledger_contrib": types.count("contribution"), "ledger_models": types.count("model"),
        "anchor_status": out["anchor_status"],
        "round_ids": round_ids, "artifacts_valid": prov["artifacts_valid"],
        "t_fed_s": t_fed, "t_diag_s": t_diag, "t_prov_s": t_prov,
    }


@pytest.mark.skipif(not KEYS_OK, reason="Clés absentes : python -m crypto.make_keys")
def test_real_pipeline_provenance_reaches_round_0():
    r = run_real_scenario()
    assert r["ledger_contrib"] == N_CLINICS * ROUNDS          # 30
    assert r["ledger_models"] == ROUNDS + 1                   # 11
    assert r["anchor_status"] == "anchored"
    assert r["round_ids"][0] == "r000" and r["round_ids"][-1] == f"r{ROUNDS:03d}", r["round_ids"]
    assert len(r["round_ids"]) == ROUNDS + 1                  # 11 modèles ; +1 avec la décision = 12
    assert r["artifacts_valid"]


if __name__ == "__main__":
    if not KEYS_OK:
        sys.exit("Clés absentes : lancez d'abord  python -m crypto.make_keys")
    r = run_real_scenario()
    print(f"Run        : {r['run_id']}")
    print(f"Registre   : {r['ledger_contrib']} contributions, {r['ledger_models']} modèles")
    print(f"Décision   : {r['decision_id']} (statut {r['anchor_status']})")
    print(f"Provenance : {len(r['round_ids'])} modèles, de {r['round_ids'][0]} à {r['round_ids'][-1]}")
    print(f"Artefacts hors chaîne conformes : {r['artifacts_valid']}")
    print(f"Temps : fédération {r['t_fed_s']:.1f} s | diagnostic {r['t_diag_s']:.2f} s | provenance {r['t_prov_s']:.3f} s")