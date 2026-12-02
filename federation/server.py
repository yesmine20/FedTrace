"""Serveur fédéré FedTrace — Étape A1.

Chaque run est horodaté et isolé dans offchain/runs/<run_id>/ :
  offchain/runs/
  └── 20261113_152301_fedavg/          # un run = un dossier unique
      ├── run_meta.json                # stratégie, hyperparamètres, seed, ...
      ├── r000/global_model.npz        # modèle initial W=0, b=0
      ├── r001/
      │   ├── clinic_1.npz            # poids locaux après entraînement local
      │   ├── clinic_2.npz
      │   ├── clinic_3.npz
      │   └── global_model.npz        # poids globaux après agrégation FedAvg
      └── ...r020/

Un nouveau run n'écrase jamais un run précédent. Chaque run possède son
registre local et sa file de reprise afin que plusieurs expériences restent
auditées indépendamment.
"""
import json
import multiprocessing as mp
import os
from datetime import datetime, timezone
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from federation.client import client_main
from federation.ids import round_id, clinic_id
from federation.metrics import (
    CLINIC_FILES, load_split, class_names, feature_columns, to_xy, evaluate
)
from federation.model import init_params, loss, predict
from federation.params_io import save_params, load_params
from federation.robust import robust_aggregate
from federation.poisoning import ATTACK_TYPES, validate_attack
from anchoring.service import AnchoringService, activate, active_service


# ---------------------------------------------------------------------------
# Crochets d'ancrage — les contributions sont inscrites avant l'agrégation,
# puis le modèle et les conditions du round avant qu'il soit certifiable.
# ---------------------------------------------------------------------------
def on_local_update(
    run_id: str,
    cid: str,
    round_idx: int,
    update_path: str,
    n_samples: int,
    **kwargs,
) -> None:
    """Appelé dès réception de la mise à jour locale d'une clinique.
    Paramètres transmis à B pour construire l'enregistrement 'contribution'.
    """
    service = active_service()
    if service is not None:
        if not service.anchor_contributions:
            print(f"  contribution {cid} : non ancrée (mode modèles seuls)")
            return
        tx = service.anchor_contribution(cid, round_idx, update_path, n_samples)
        print(f"  ancrage contribution {cid} : {tx[:16] + '…' if tx else 'mise en file'}")


# def on_round_end(
#     run_id: str,
#     round_idx: int,
#     parent_round_id: str,
#     global_path: str,
#     metrics: dict,
#     strategy: str,
#     retained: list,
#     discarded: list,
#     strategy_params: dict | None = None,
#     **kwargs
# ) -> None:
#     """Appelé après agrégation et évaluation du modèle global.
#     Paramètres transmis à B pour construire l'enregistrement 'model'.
#     """
#     service = active_service()
#     if service is not None:
#         params = load_params(global_path)
#         if round_idx == 0:
#             tx = service.anchor_initial_model(params, metrics)
            
#             if not tx:
#                 raise RuntimeError("Le modèle initial n'est pas ancré; arrêt avant tout entraînement.")
            
#         else:
#             clinics = sorted(set(retained) | {item["clinic_id"] for item in discarded})
#             tx = service.anchor_model(
#                 round_idx, global_path, metrics, strategy, retained, discarded, clinics,
#                 strategy_params=strategy_params,
#             )
#             if not tx:
#                 raise RuntimeError(
#                     f"Modèle de r{round_idx:03d} non certifié; arrêt avant le round suivant. "
#                     f"File persistante : {service.queue_path}"
#                 )
#         print(f"  ancrage modèle r{round_idx:03d} : {tx[:16]}…")

def _anchor_failure_detail(service, run_id: str, round_idx: int) -> str:
    """Retourne la cause de l'échec d'ancrage lue dans la file de reprise.

    La clé d'idempotence d'un modèle a la forme '<run_id>:model:<round>'
    (format observé dans la table 'anchors').
    """
    try:
        state = service.queue.get(f"{run_id}:model:{round_idx}")
    except Exception as exc:  # la lecture de la file ne doit pas masquer l'erreur
        return f"file illisible ({type(exc).__name__}: {exc})"
    if not state:
        return "aucune entrée dans la file"
    return f"statut={state.get('status')}, essais={state.get('attempts')}, erreur={state.get('last_error')}"


def on_round_end(
    run_id: str,
    round_idx: int,
    parent_round_id: str,
    global_path: str,
    metrics: dict,
    strategy: str,
    retained: list,
    discarded: list,
    strategy_params: dict | None = None,
    **kwargs
) -> None:
    """Appelé après agrégation et évaluation du modèle global.
    Paramètres transmis à B pour construire l'enregistrement 'model'.
    """
    service = active_service()
    if service is not None:
        params = load_params(global_path)
        if round_idx == 0:
            tx = service.anchor_initial_model(params, metrics)
            if not tx:
                raise RuntimeError(
                    "Le modèle initial n'est pas ancré; arrêt avant tout entraînement. "
                    f"Cause : {_anchor_failure_detail(service, run_id, 0)}. "
                    f"File persistante : {service.queue_path}"
                )
        else:
            clinics = sorted(set(retained) | {item["clinic_id"] for item in discarded})
            tx = service.anchor_model(
                round_idx, global_path, metrics, strategy, retained, discarded, clinics,
                strategy_params=strategy_params,
            )
            if not tx:
                raise RuntimeError(
                    f"Modèle de r{round_idx:03d} non certifié; arrêt avant le round suivant. "
                    f"Cause : {_anchor_failure_detail(service, run_id, round_idx)}. "
                    f"File persistante : {service.queue_path}"
                )
        print(f"  ancrage modèle r{round_idx:03d} : {tx[:16]}…")
# ---------------------------------------------------------------------------
# Agrégation FedAvg — Moyenne pondérée par n_samples
# ---------------------------------------------------------------------------
def aggregate_fedavg(updates: list[dict]) -> dict:
    """Moyenne pondérée des paramètres locaux.

    updates : liste de dicts {'clinic_id', 'path', 'n_samples'}
    Retourne : {'W': ndarray, 'b': ndarray}
    """
    total_samples = sum(u["n_samples"] for u in updates)
    if total_samples <= 0:
        raise ValueError("Le nombre total d'échantillons doit être > 0.")

    first = load_params(updates[0]["path"])
    w_acc = np.zeros_like(first["W"])
    b_acc = np.zeros_like(first["b"])

    for u in updates:
        p = load_params(u["path"])
        w = u["n_samples"] / total_samples
        w_acc += w * p["W"]
        b_acc += w * p["b"]

    return {"W": w_acc, "b": b_acc}


# ---------------------------------------------------------------------------
# Agrégation robuste — Médiane + filtrage L2 (implémentation B3)
# ---------------------------------------------------------------------------
def aggregate_robust_median(updates: list[dict], tau: float) -> dict:
    """Charge les poids et délègue à federation/robust.py (étape B3).

    Retourne : {'params', 'retained', 'discarded', 'distances'}
    """
    params_by_clinic = {u["clinic_id"]: load_params(u["path"]) for u in updates}
    samples_by_clinic = {u["clinic_id"]: u["n_samples"] for u in updates}
    return robust_aggregate(params_by_clinic, samples_by_clinic, tau)


# ---------------------------------------------------------------------------
# Création du dossier de run et écriture du manifeste
# ---------------------------------------------------------------------------
def _make_run_dir(strategy: str, tau: float | None, n_rounds: int,
                  lr: float, local_epochs: int, l2: float, seed: int,
                  attack: dict, start_round: int,
                  initial_model: str | None, anchor_mode: str) -> tuple[str, Path]:
    """Crée offchain/runs/<timestamp>_<strategy>/ et écrit run_meta.json.

    Retourne (run_id, run_dir).
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    suffix = f"{strategy}_tau{tau}" if (strategy == "robust_median" and tau is not None) else strategy
    if attack["type"] != "none":
        suffix += f"_{attack['type']}_{attack['clinic_id']}_r{attack['start_round']}"
        if attack["end_round"] is not None:
            suffix += f"-r{attack['end_round']}"
    run_id = f"{ts}_{suffix}"
    run_dir = PROJECT_ROOT / "offchain" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    meta = {
        "run_id": run_id,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "strategy": strategy,
        "tau": tau,
        "attack": attack,
        "start_round": start_round,
        "initial_model": initial_model,
        "anchor_mode": anchor_mode,
        "hyperparameters": {
            "n_rounds": n_rounds,
            "lr": lr,
            "local_epochs": local_epochs,
            "l2": l2,
            "seed": seed,
        },
    }
    (run_dir / "run_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return run_id, run_dir


# ---------------------------------------------------------------------------
# Orchestration principale
# ---------------------------------------------------------------------------
def _default_anchor_settings() -> tuple[str, str]:
    config_path = PROJECT_ROOT / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}
    backend = os.environ.get("FEDTRACE_BACKEND") or config.get("anchor_backend", "local")
    fabric_url = os.environ.get("FEDTRACE_FABRIC_URL") or config.get("fabric_url", "http://localhost:3001")
    return backend, fabric_url


def run_federation(
    n_rounds: int = 20,
    lr: float = 0.1,
    local_epochs: int = 5,
    l2: float = 0.1,
    seed: int = 42,
    strategy: str = "fedavg",
    tau: float | None = None,
    attack: dict | None = None,
    initial_model: str | None = None,
    start_round: int = 1,
    anchor: bool = True,
    anchor_contributions: bool = True,
    update_latest_history: bool = True,
    anchor_backend: str | None = None,
    fabric_url: str | None = None,
) -> str:
    """Lance une fédération complète et retourne le run_id créé.

    strategy : 'fedavg' ou 'robust_median' (aligné sur model.schema.json)
    tau      : seuil de rejet pour robust_median (ignoré pour fedavg)
    """
    # --- Validation des arguments ---
    VALID_STRATEGIES = {"fedavg", "robust_median"}
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"Stratégie invalide '{strategy}'. Valeurs acceptées : {VALID_STRATEGIES}")
    if strategy == "robust_median":
        if tau is None or not np.isfinite(tau) or tau <= 0:
            raise ValueError("robust_median exige un tau fini et strictement positif (ex: --tau 1.3).")

    if not isinstance(start_round, int) or start_round < 1:
        raise ValueError("start_round doit être un entier supérieur ou égal à 1.")
    if n_rounds < start_round:
        raise ValueError("rounds doit être supérieur ou égal à start_round.")
    checkpoint_path = None
    if initial_model is not None:
        checkpoint_path = Path(initial_model).expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Modèle initial introuvable : {checkpoint_path}")
    elif start_round != 1:
        raise ValueError("Pour démarrer après r1, fournissez --initial-model.")
    if anchor and checkpoint_path is not None:
        raise ValueError(
            "L'ancrage d'un run repris sur checkpoint exige que son modèle parent soit déjà certifié. "
            "Utilisez --no-anchor pour une expérience hors registre."
        )

    attack_cfg = validate_attack(attack)
    if attack_cfg["type"] != "none":
        available = {clinic_id(k) for k in CLINIC_FILES}
        if attack_cfg["clinic_id"] not in available:
            raise ValueError(f"Clinique ciblée absente des données : {attack_cfg['clinic_id']}")

    # --- Création du dossier de run isolé ---
    default_backend, default_fabric_url = _default_anchor_settings()
    resolved_backend = anchor_backend or default_backend
    resolved_fabric_url = fabric_url or default_fabric_url
    anchor_mode = "none" if not anchor else ("full" if anchor_contributions else "models_only")
    run_id, run_dir = _make_run_dir(
        strategy, tau, n_rounds, lr, local_epochs, l2, seed, attack_cfg,
        start_round, str(checkpoint_path) if checkpoint_path else None, anchor_mode,
    )
    anchor_service = AnchoringService(
        run_id,
        anchor_contributions=anchor_contributions,
        backend=resolved_backend,
        fabric_url=resolved_fabric_url,
    ) if anchor else None
    activate(anchor_service)
    if anchor_service is not None:
        meta_path = run_dir / "run_meta.json"
        run_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        run_meta["anchor_queue"] = str(anchor_service.queue_path.relative_to(PROJECT_ROOT))
        if resolved_backend == "fabric":
            run_meta["anchor_backend"] = "fabric"
            run_meta["fabric_url"] = resolved_fabric_url
            run_meta["registry"] = resolved_fabric_url
        else:
            run_meta["anchor_backend"] = "local_jsonl"
            run_meta["registry"] = str(anchor_service.ledger_path.relative_to(PROJECT_ROOT))
        meta_path.write_text(json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8")

    print("=" * 72)
    print(f"  FedTrace — Run : {run_id}")
    print(f"  Stratégie : {strategy}" + (f" | τ = {tau}" if strategy == "robust_median" else ""))
    if attack_cfg["type"] == "none":
        attack_summary = "aucune"
    else:
        attack_end = (
            f" à r{attack_cfg['end_round']:03d}"
            if attack_cfg["end_round"] is not None else " jusqu’au dernier round"
        )
        attack_summary = (
            f"{attack_cfg['type']} sur {attack_cfg['clinic_id']} "
            f"de r{attack_cfg['start_round']:03d}{attack_end}, force={attack_cfg['strength']}"
        )
    print(f"  Attaque : {attack_summary}")
    print(f"  Rounds : r{start_round:03d} à r{n_rounds:03d} | LR : {lr} | Époques : {local_epochs} | L2 : {l2} | Seed : {seed}")
    if checkpoint_path:
        print(f"  Modèle de départ : {checkpoint_path}")
    print(f"  Dossier de run : offchain/runs/{run_id}/")
    print("=" * 72)

    # Fixer la graine aléatoire globale
    np.random.seed(seed)

    # --- Chargement des données ---
    clinics, test_df = load_split(str(PROJECT_ROOT))
    classes = class_names(clinics)
    cols = feature_columns(clinics[1])
    n_clinics = len(clinics)

    cfg = {
        "data_root": str(PROJECT_ROOT),
        "classes": classes,
        "cols": cols,
        "lr": lr,
        "local_epochs": local_epochs,
        "l2": l2,
        "attack": attack_cfg,
    }

    # --- Démarrage des processus clients ---
    pipes: dict[str, mp.connection.Connection] = {}
    processes: list[mp.Process] = []
    for k in range(1, n_clinics + 1):
        cid = clinic_id(k)
        client_cfg = {**cfg, "seed": seed + k}
        parent_conn, child_conn = mp.Pipe()
        proc = mp.Process(
            target=client_main,
            args=(cid, child_conn, client_cfg),
            name=f"FedTrace_{cid}",
            daemon=True,
        )
        proc.start()
        pipes[cid] = parent_conn
        processes.append(proc)

    try:
        # ----------------------------------------------------------------
        # Round 0 : Normalisation globale + modèle initial
        # ----------------------------------------------------------------
        print(f"\n[r000] Collecte des statistiques pour la normalisation...")
        total_n = 0
        sum_x: np.ndarray | None = None
        sum_sq_x: np.ndarray | None = None

        for cid, conn in pipes.items():
            conn.send(("stats",))
            resp = conn.recv()
            if resp[0] != "stats":
                raise RuntimeError(f"{cid} → réponse inattendue à 'stats' : {resp}")
            _, _, n_k, sum_k, sum_sq_k = resp
            total_n += n_k
            if sum_x is None:
                sum_x = sum_k.copy()
                sum_sq_x = sum_sq_k.copy()
            else:
                sum_x += sum_k
                sum_sq_x += sum_sq_k

        # Moyenne et écart-type globaux (calculés sur les données d'entraînement uniquement)
        global_mu = sum_x / total_n
        var_x = (sum_sq_x / total_n) - global_mu ** 2
        global_sd = np.sqrt(np.maximum(var_x, 0.0))
        global_sd[var_x < 1e-10] = 1.0
        print(f"[r000] Normalisation : {total_n} exemples d'entraînement, {len(cols)} features.")

        # Envoi du scaler à chaque client
        for cid, conn in pipes.items():
            conn.send(("scaler", global_mu, global_sd))
            resp = conn.recv()
            if resp != ("ok", cid):
                raise RuntimeError(f"Échec synchronisation scaler avec {cid} : {resp}")

        # Persistance des constantes de normalisation (étape 0 du sujet)
        preprocess_data = {
            "means": dict(zip(cols, global_mu.tolist())),
            "stds": dict(zip(cols, global_sd.tolist())),
            "n_samples_train": int(total_n),
            "feature_columns": cols,
            "classes": classes,
        }
        (run_dir / "preprocess.json").write_text(
            json.dumps(preprocess_data, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        if anchor_service is not None:
            anchor_service.set_preprocessing(preprocess_data)
        (PROJECT_ROOT / "data" / "preprocess.json").write_text(
            json.dumps(preprocess_data, indent=2), encoding="utf-8"
        )
        (PROJECT_ROOT / "data" / "labels.json").write_text(
            json.dumps({c: i for i, c in enumerate(classes)}, indent=2), encoding="utf-8"
        )

        # Jeu de test normalisé (jamais utilisé pour calculer mu/sd)
        xt, yt = to_xy(test_df, classes, cols)
        xt = (xt - global_mu) / global_sd

        # Le run peut démarrer du modèle initial ou d'un checkpoint sain copié
        # dans son propre dossier : le fichier source n'est jamais modifié.
        initial_round = start_round - 1
        global_params = load_params(str(checkpoint_path)) if checkpoint_path else init_params()
        r0_dir = run_dir / round_id(initial_round)
        r0_dir.mkdir(exist_ok=True)
        r0_path = r0_dir / "global_model.npz"
        save_params(r0_path, global_params)

        m0 = evaluate(yt, predict(global_params, xt), classes)
        loss0 = loss(global_params, xt, yt, l2=0.0)
        initial_label = "checkpoint sain" if checkpoint_path else "modèle initial"
        print(f"[r{initial_round:03d}] {initial_label}  | Perte : {loss0:.4f} | acc6 : {m0['accuracy_6']:.3f} | accN : {m0['accuracy_normal']:.3f}")
        if checkpoint_path is None:
            on_round_end(run_id, 0, "", str(r0_path), {**m0, "loss": loss0},
                         strategy="init", retained=[], discarded=[], strategy_params={})

        # ----------------------------------------------------------------
        # Boucle des rounds
        # ----------------------------------------------------------------
        history = [{"round": initial_round,
                    "strategy": "checkpoint" if checkpoint_path else "init",
                    "loss": loss0,
                    "retained": [], "discarded": {}, **m0}]
        current_global_path = r0_path

        col_w = 72
        print("\n" + f"{'Round':<8}{'Perte test':>12}{'accuracy_6':>14}{'accuracy_normal':>18}{'Rejetées':>12}")
        print("-" * col_w)

        for r in range(start_round, n_rounds + 1):
            round_started = perf_counter()
            rid = round_id(r)
            round_dir = run_dir / rid
            round_dir.mkdir(exist_ok=True)

            # a) Ordre d'entraînement local à toutes les cliniques
            for k in range(1, n_clinics + 1):
                cid = clinic_id(k)
                out_path = round_dir / f"{cid}.npz"
                pipes[cid].send(("train", r, str(current_global_path), str(out_path)))

            # b) Réception des mises à jour locales
            updates: list[dict] = []
            contribution_anchor_seconds = 0.0
            for k in range(1, n_clinics + 1):
                cid = clinic_id(k)
                resp = pipes[cid].recv()
                if resp[0] == "error":
                    raise RuntimeError(f"Erreur dans le processus {cid} : {resp[2]}")
                _, _, out_path, n_samples = resp
                # Crochet B : ancrage de la contribution
                anchor_started = perf_counter()
                on_local_update(run_id, cid, r, out_path, n_samples)
                contribution_anchor_seconds += perf_counter() - anchor_started
                updates.append({"clinic_id": cid, "path": out_path, "n_samples": n_samples})

            if anchor_service is not None:
                ensure_started = perf_counter()
                anchor_service.ensure_round_contributions(r, [u["clinic_id"] for u in updates])
                contribution_anchor_seconds += perf_counter() - ensure_started

            # c) Agrégation selon la stratégie choisie
            distances: dict = {}
            if strategy == "fedavg":
                new_params = aggregate_fedavg(updates)
                retained = [u["clinic_id"] for u in updates]
                discarded = []
            else:  # robust_median
                result = aggregate_robust_median(updates, tau)
                retained = result["retained"]
                discarded = result["discarded"]
                distances = result["distances"]
                if not retained or result["params"] is None:
                    print(f"  [ALERTE {rid}] Toutes les cliniques ont été rejetées ! Modèle précédent conservé.")
                    new_params = load_params(current_global_path)
                else:
                    new_params = result["params"]

            # d) Sauvegarde du modèle global de ce round
            next_global_path = round_dir / "global_model.npz"
            save_params(next_global_path, new_params)
            current_global_path = next_global_path

            # e) Évaluation sur le jeu de test commun
            m = evaluate(yt, predict(new_params, xt), classes)
            round_loss = loss(new_params, xt, yt, l2=0.0)

            discarded_ids = [d["clinic_id"] for d in discarded] if discarded else []
            print(
                f"{rid:<8}{round_loss:>12.4f}{m['accuracy_6']:>14.3f}"
                f"{m['accuracy_normal']:>18.3f}{str(discarded_ids):>12}"
            )

            # Crochet B : ancrage du modèle global
            parent_rid = round_id(r - 1)
            model_metrics = {
                **m, "loss": round_loss,
                "contribution_anchor_ms": contribution_anchor_seconds * 1000,
            }
            model_anchor_started = perf_counter()
            on_round_end(run_id, r, parent_rid, str(current_global_path), model_metrics,
                         strategy=strategy, retained=retained, discarded=discarded,
                         strategy_params={"tau": tau} if strategy == "robust_median" else {})
            model_anchor_seconds = perf_counter() - model_anchor_started if anchor else 0.0
            history.append({
                "round": r,
                "strategy": strategy,
                "loss": round_loss,
                "retained": retained,
                "discarded": discarded,
                "distances": distances,
                "contribution_anchor_ms": contribution_anchor_seconds * 1000,
                "model_anchor_ms": model_anchor_seconds * 1000,
                "round_wall_ms": (perf_counter() - round_started) * 1000,
                **m,
            })

        # ----------------------------------------------------------------
        # Fin du run : sauvegarde de l'historique dans le dossier du run
        # ----------------------------------------------------------------
        print("-" * col_w)
        history_path = run_dir / "history.json"
        history_path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

        # Lien symbolique measures/latest_history.json -> run courant (optionnel, Windows)
        if update_latest_history:
            latest = PROJECT_ROOT / "measures" / "federation_history.json"
            latest.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")

        m_final = history[-1]
        print(f"\n[OK] Run '{run_id}' terminé.")
        print(f"  Round final : acc6 = {m_final['accuracy_6']:.3f} | accN = {m_final['accuracy_normal']:.3f}")
        print(f"  Historique  : offchain/runs/{run_id}/history.json")
        return run_id

    finally:
        activate(None)
        if anchor_service is not None:
            anchor_service.close()
        # Arrêt propre de tous les processus clients
        for cid, conn in pipes.items():
            try:
                conn.send(("stop",))
            except Exception:
                pass
        for proc in processes:
            proc.join(timeout=3.0)
            if proc.is_alive():
                proc.terminate()


# ---------------------------------------------------------------------------
# Point d'entrée CLI
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import argparse

    config = json.loads((PROJECT_ROOT / "config.json").read_text(encoding="utf-8"))

    parser = argparse.ArgumentParser(
        description="Serveur fédéré FedTrace — chaque exécution crée un run isolé.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--rounds",   type=int,   default=config.get("rounds", 20),     help="Nombre de rounds")
    parser.add_argument("--epochs",   type=int,   default=5,                             help="Époques locales par round")
    parser.add_argument("--lr",       type=float, default=0.1,                           help="Taux d'apprentissage")
    parser.add_argument("--l2",       type=float, default=0.1,                           help="Régularisation L2")
    parser.add_argument("--seed",     type=int,   default=config.get("seed", 42),        help="Graine aléatoire")
    parser.add_argument(
        "--initial-model", default=None,
        help="Chemin d'un checkpoint global servant de point de départ (copié dans le nouveau run)",
    )
    parser.add_argument(
        "--start-round", type=int, default=1,
        help="Premier round à exécuter (rounds indique le dernier round)",
    )
    parser.add_argument(
        "--strategy",
        choices=("fedavg", "robust_median"),
        default=config.get("strategy", "fedavg"),
        help="Stratégie d'agrégation (aligné sur model.schema.json)",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=config.get("tau"),
        help="Seuil de filtrage pour robust_median (ex: 1.3)",
    )
    parser.add_argument(
        "--attack-type",
        choices=tuple(sorted(ATTACK_TYPES)),
        default="none",
        help="Attaque simulée à appliquer côté client (défaut: aucune)",
    )
    parser.add_argument(
        "--attack-clinic", default="clinic_3",
        help="Clinique ciblée (défaut: clinic_3)",
    )
    parser.add_argument(
        "--attack-start-round", type=int, default=1,
        help="Premier round attaqué (défaut: 1)",
    )
    parser.add_argument(
        "--attack-end-round", type=int, default=None,
        help="Dernier round attaqué (omis = attaque maintenue jusqu'à la fin)",
    )
    parser.add_argument(
        "--attack-strength", type=float, default=10.0,
        help="Force : k pour inversion, multiplicateur RMS pour bruit, fraction pour label_flip",
    )
    anchor_group = parser.add_mutually_exclusive_group()
    anchor_group.add_argument(
        "--anchor-models-only", action="store_true",
        help="Ancre les modèles et leurs métriques sans écrire les contributions (référence expérimentale)",
    )
    anchor_group.add_argument(
        "--no-anchor", action="store_true",
        help="Exécute une expérience sans aucun ancrage",
    )
    parser.add_argument("--no-update-latest-history", action="store_true",
                        help="ne modifie pas measures/federation_history.json")
    parser.add_argument("--backend", choices=("local", "fabric"),
                        default=config.get("anchor_backend", "local"),
                        help="Backend d'ancrage (registre local JSONL ou Hyperledger Fabric)")
    parser.add_argument("--fabric-url", default=config.get("fabric_url", "http://localhost:3001"),
                        help="URL de l'API HTTP Fabric (si --backend fabric)")
    args = parser.parse_args()
    no_anchor = args.no_anchor or (not bool(config.get("anchor", True)) and not args.anchor_models_only)

    run_federation(
        n_rounds=args.rounds,
        lr=args.lr,
        local_epochs=args.epochs,
        l2=args.l2,
        seed=args.seed,
        strategy=args.strategy,
        tau=args.tau,
        attack={
            "type": args.attack_type,
            "clinic_id": args.attack_clinic,
            "start_round": args.attack_start_round,
            "end_round": args.attack_end_round,
            "strength": args.attack_strength,
        },
        initial_model=args.initial_model,
        start_round=args.start_round,
        anchor=not no_anchor,
        anchor_contributions=not args.anchor_models_only,
        update_latest_history=not args.no_update_latest_history,
        anchor_backend=args.backend,
        fabric_url=args.fabric_url,
    )
