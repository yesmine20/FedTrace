# """Scénario 5 (B7) : panne du registre pendant des rounds -> rien de perdu, ordre respecté.

# Démo :  python test_scenario5.py
# Test :  pytest test_scenario5.py -v
# """
# import hashlib
# import json
# import tempfile
# import time
# from contextlib import contextmanager
# from pathlib import Path
# import sys
# ROOT = Path(__file__).resolve().parents[1]      # racine FedTrace
# sys.path.insert(0, str(ROOT))
# import pytest

# from federation import server                          # ADAPTER si server.py est dans un autre package
# from anchoring.agent import AnchorAgent                # ADAPTER : chemin du module de AnchorAgent
# from anchoring.queue import AnchorQueue                # ADAPTER : nom/chemin de votre file SQLite
# from anchoring.fake_registry import FakeRegistry

# ROUNDS = 10
# DOWN_AT, UP_AT = 4, 6      # registre coupé à partir du round 4, relancé au début du round 6
# N_CLINICS = 3


# def _future():
#     """Instant 'suffisamment tard' pour que tous les essais de la file soient dus.
#     ADAPTER si votre file utilise autre chose que time.time() (datetime, ISO...)."""
#     return time.time() + 10**6


# def _plain(obj):
#     """Rend un dict JSON-compatible (floats numpy, etc.)."""
#     return json.loads(json.dumps(obj, default=float))


# def _sha(path):
#     # Provisoire : remplacer par update_hash / model_hash de A2 (canonicalisation sur les valeurs)
#     return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# @contextmanager
# def hooks_installed(agent, registry, produced):
#     """Remplace les crochets de server.py par des versions qui passent par l'agent."""
#     orig = (server.on_local_update, server.on_round_end)

#     def on_local_update(run_id, cid, round_idx, update_path, n_samples):
#         if round_idx == DOWN_AT:
#             registry.mode = "down"
#         if round_idx == UP_AT and registry.mode == "down":
#             registry.mode = "ok"
#             agent.flush(now=_future())               # redémarrage : rejeu
#         key = f"{run_id}:contrib:{round_idx}:{cid}"
#         produced.append(("contribution", key))
#         agent.submit(key, "contribution", round_idx, {
#             "clinic_id": cid, "round": round_idx,
#             "update_hash": _sha(update_path), "n_samples": n_samples,
#         })

#     def on_round_end(run_id, round_idx, parent_round_id, global_path,
#                      metrics, strategy, retained, discarded):
#         key = f"{run_id}:model:{round_idx}"
#         produced.append(("model", key))
#         agent.submit(key, "model", round_idx, {
#             "round": round_idx, "model_hash": _sha(global_path),
#             "parent": f"{run_id}:model:{round_idx - 1}" if round_idx > 0 else None,
#             "strategy": strategy, "metrics": _plain(metrics),
#             "retained": _plain(retained), "discarded": _plain(discarded),
#         })

#     server.on_local_update, server.on_round_end = on_local_update, on_round_end
#     try:
#         yield
#     finally:
#         server.on_local_update, server.on_round_end = orig


# def run_scenario5(workdir: Path) -> dict:
#     registry = FakeRegistry()
#     queue = AnchorQueue(workdir / "queue.sqlite")
#     agent = AnchorAgent(queue, registry)
#     produced = []
#     t0 = time.perf_counter()
#     with hooks_installed(agent, registry, produced):
#         run_id = server.run_federation(n_rounds=ROUNDS, seed=42, strategy="fedavg")
#     registry.mode = "ok"
#     agent.flush(now=_future())                       # au cas où il reste des éléments
#     elapsed = time.perf_counter() - t0

#     keys_logged = [k for _, k in registry.log]
#     pos = {k: i for i, k in enumerate(keys_logged)}
#     order_ok = all(
#         pos[f"{run_id}:contrib:{r}:clinic_{c}"] < pos[f"{run_id}:model:{r}"]
#         and pos[f"{run_id}:model:{r - 1}"] < pos[f"{run_id}:model:{r}"]
#         for r in range(1, ROUNDS + 1) for c in range(1, N_CLINICS + 1)
#     )

#     depth, key = 0, f"{run_id}:model:{ROUNDS}"       # remontée provisoire (en attendant provenance() de A4)
#     while key is not None:
#         depth += 1
#         key = registry.records[key]["parent"]

#     pending_left = queue.counts()
#     queue.close()                                    # libère queue.sqlite (obligatoire sous Windows)

#     return {
#         "queue_counts": pending_left,
#         "produced_contrib": sum(k == "contribution" for k, _ in produced),
#         "produced_models": sum(k == "model" for k, _ in produced),
#         "anchored_contrib": sum(k == "contribution" for k, _ in registry.log),
#         "anchored_models": sum(k == "model" for k, _ in registry.log),
#         "duplicates": len(keys_logged) - len(set(keys_logged)),
#         "order_ok": order_ok, "model_chain_depth": depth, "elapsed_s": elapsed,
#     }


# # ------------------------------------------------------------------ tests
# def test_scenario5_no_loss_no_duplicate():
#     with tempfile.TemporaryDirectory() as d:
#         r = run_scenario5(Path(d))
#     assert r["produced_contrib"] == r["anchored_contrib"] == N_CLINICS * ROUNDS     # 30
#     assert r["produced_models"] == r["anchored_models"] == ROUNDS + 1               # 11
#     assert r["duplicates"] == 0
#     assert r["order_ok"]
#     assert r["model_chain_depth"] == ROUNDS + 1      # modèles r10 -> r0 ; +1 avec la décision = 12


# def test_ack_lost_no_duplicate():
#     """Accusé perdu : l'écriture a eu lieu, le rejeu doit répondre 'duplicate'."""
#     with tempfile.TemporaryDirectory() as d:
#         registry = FakeRegistry()
#         queue = AnchorQueue(Path(d) / "q.sqlite")
#         agent = AnchorAgent(queue, registry)
#         registry.lose_ack_next = True
#         agent.submit("k1", "contribution", 1, {"x": 1})
#         agent.flush(now=_future())
#         queue.close()
#         assert len(registry.log) == 1 and len(registry.records) == 1


# @pytest.mark.skip(reason="En attente de provenance() (A4) et diagnose() (B6)")
# def test_provenance_reaches_round_0():
#     ...


# # ------------------------------------------------------------------- démo
# if __name__ == "__main__":
#     out = ROOT / "offchain" / "scenario5_demo"
#     out.mkdir(parents=True, exist_ok=True)
#     (out / "queue.sqlite").unlink(missing_ok=True)
#     r = run_scenario5(out)
#     print(f"Fichier de la file : {out / 'queue.sqlite'}")
#     print(f"Contributions : produites {r['produced_contrib']} / ancrées {r['anchored_contrib']}")
#     print(f"Modèles       : produits  {r['produced_models']} / ancrés  {r['anchored_models']}")
#     print(f"File SQLite   : {r['queue_counts']}")
#     print(f"Doublons : {r['duplicates']} | ordre respecté : {r['order_ok']} | profondeur chaîne : {r['model_chain_depth']}")
#     ok = (r["produced_contrib"] == r["anchored_contrib"] and r["produced_models"] == r["anchored_models"]
#           and r["duplicates"] == 0 and r["order_ok"])
#     print("RÉSULTAT :", "OK, aucune perte" if ok else "ÉCHEC")
#     print(f"Durée : {r['elapsed_s']:.1f} s")
"""Scénario 5 (B7) : panne du registre pendant des rounds -> rien de perdu, ordre respecté.

Démo :  python scripts/scenario5.py
Test :  pytest scripts/scenario5.py -v
(à lancer depuis la racine du projet)
"""
import hashlib
import json
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]      # racine FedTrace
sys.path.insert(0, str(ROOT))

import pytest

from federation import server
from anchoring.agent import AnchorAgent
from anchoring.queue import AnchorQueue
from anchoring.fake_registry import FakeRegistry

ROUNDS = 10
DOWN_AT, UP_AT = 4, 6      # registre coupé à partir du round 4, relancé au début du round 6
N_CLINICS = 3


def _future():
    """Instant 'suffisamment tard' pour que tous les essais de la file soient dus."""
    return time.time() + 10**6


def _plain(obj):
    """Rend un objet JSON-compatible (floats numpy, etc.)."""
    return json.loads(json.dumps(obj, default=float))


def _sha(path):
    # Provisoire : remplacer par update_hash / model_hash (fingerprint/__init__.py de A)
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def hooks_installed(agent, registry, produced):
    """Remplace les crochets de server.py par des versions qui passent par l'agent."""
    orig = (server.on_local_update, server.on_round_end)

    def on_local_update(run_id, cid, round_idx, update_path, n_samples, **kwargs):
        if round_idx == DOWN_AT:
            registry.mode = "down"
        if round_idx == UP_AT and registry.mode == "down":
            registry.mode = "ok"
            agent.flush(now=_future())               # redémarrage : rejeu
        key = f"{run_id}:contrib:{round_idx}:{cid}"
        produced.append(("contribution", key))
        agent.submit(key, "contribution", round_idx, {
            "clinic_id": cid, "round": round_idx,
            "update_hash": _sha(update_path), "n_samples": n_samples,
        })

    def on_round_end(run_id, round_idx, parent_round_id, global_path, metrics,
                     strategy, retained, discarded, strategy_params=None, **kwargs):
        key = f"{run_id}:model:{round_idx}"
        produced.append(("model", key))
        agent.submit(key, "model", round_idx, {
            "round": round_idx, "model_hash": _sha(global_path),
            "parent": f"{run_id}:model:{round_idx - 1}" if round_idx > 0 else None,
            "strategy": strategy, "strategy_params": _plain(strategy_params or {}),
            "metrics": _plain(metrics),
            "retained": _plain(retained), "discarded": _plain(discarded),
        })

    server.on_local_update, server.on_round_end = on_local_update, on_round_end
    try:
        yield
    finally:
        server.on_local_update, server.on_round_end = orig


def run_scenario5(workdir: Path) -> dict:
    registry = FakeRegistry()
    queue = AnchorQueue(workdir / "queue.sqlite")
    agent = AnchorAgent(queue, registry)
    produced = []
    t0 = time.perf_counter()
    try:
        with hooks_installed(agent, registry, produced):
            # anchor=False : on désactive l'ancrage intégré de A, nos crochets le remplacent
            # update_latest_history=False : ne pas écraser measures/federation_history.json
            run_id = server.run_federation(
                n_rounds=ROUNDS, seed=42, strategy="fedavg",
                anchor=False, update_latest_history=False,
            )
        registry.mode = "ok"
        agent.flush(now=_future())                   # au cas où il reste des éléments
        elapsed = time.perf_counter() - t0

        keys_logged = [k for _, k in registry.log]
        pos = {k: i for i, k in enumerate(keys_logged)}
        order_ok = all(
            pos[f"{run_id}:contrib:{r}:clinic_{c}"] < pos[f"{run_id}:model:{r}"]
            and pos[f"{run_id}:model:{r - 1}"] < pos[f"{run_id}:model:{r}"]
            for r in range(1, ROUNDS + 1) for c in range(1, N_CLINICS + 1)
        )

        depth, key = 0, f"{run_id}:model:{ROUNDS}"   # remontée provisoire (avant provenance() de A4)
        while key is not None:
            depth += 1
            key = registry.records[key]["parent"]

        counts = queue.counts() if hasattr(queue, "counts") else {}
    finally:
        queue.close()                                # libère queue.sqlite (obligatoire sous Windows)

    return {
        "queue_counts": counts,
        "produced_contrib": sum(k == "contribution" for k, _ in produced),
        "produced_models": sum(k == "model" for k, _ in produced),
        "anchored_contrib": sum(k == "contribution" for k, _ in registry.log),
        "anchored_models": sum(k == "model" for k, _ in registry.log),
        "duplicates": len(keys_logged) - len(set(keys_logged)),
        "order_ok": order_ok, "model_chain_depth": depth, "elapsed_s": elapsed,
    }


# ------------------------------------------------------------------ tests
def test_scenario5_no_loss_no_duplicate():
    with tempfile.TemporaryDirectory() as d:
        r = run_scenario5(Path(d))
    assert r["produced_contrib"] == r["anchored_contrib"] == N_CLINICS * ROUNDS     # 30
    assert r["produced_models"] == r["anchored_models"] == ROUNDS + 1               # 11
    assert r["duplicates"] == 0
    assert r["order_ok"]
    assert r["model_chain_depth"] == ROUNDS + 1      # modèles r10 -> r0 ; +1 avec la décision = 12


def test_ack_lost_no_duplicate():
    """Accusé perdu : l'écriture a eu lieu, le rejeu doit répondre 'duplicate'."""
    with tempfile.TemporaryDirectory() as d:
        registry = FakeRegistry()
        queue = AnchorQueue(Path(d) / "q.sqlite")
        try:
            agent = AnchorAgent(queue, registry)
            registry.lose_ack_next = True
            agent.submit("k1", "contribution", 1, {"x": 1})
            agent.flush(now=_future())
        finally:
            queue.close()
        assert len(registry.log) == 1 and len(registry.records) == 1


@pytest.mark.skip(reason="En attente de branchement sur verification/service.py (provenance de A4)")
def test_provenance_reaches_round_0():
    ...


# ------------------------------------------------------------------- démo
if __name__ == "__main__":
    out = ROOT / "offchain" / "scenario5_demo"
    out.mkdir(parents=True, exist_ok=True)
    (out / "queue.sqlite").unlink(missing_ok=True)
    r = run_scenario5(out)
    print(f"Fichier de la file : {out / 'queue.sqlite'}")
    print(f"Contributions : produites {r['produced_contrib']} / ancrées {r['anchored_contrib']}")
    print(f"Modèles       : produits  {r['produced_models']} / ancrés  {r['anchored_models']}")
    print(f"File SQLite   : {r['queue_counts']}")
    print(f"Doublons : {r['duplicates']} | ordre respecté : {r['order_ok']} | profondeur chaîne : {r['model_chain_depth']}")
    ok = (r["produced_contrib"] == r["anchored_contrib"] and r["produced_models"] == r["anchored_models"]
          and r["duplicates"] == 0 and r["order_ok"])
    print("RÉSULTAT :", "OK, aucune perte" if ok else "ÉCHEC")
    print(f"Durée : {r['elapsed_s']:.1f} s")