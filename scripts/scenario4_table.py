"""Tableau du scenario 4 : lit offchain/runs/*/ (history.json + run_meta.json).

Usage :
    python -m scripts.scenario4_table              # tableau a l'ecran + 2 CSV dans measures/
    python -m scripts.scenario4_table --copy       # copie aussi les preuves dans measures/scenario4/
    python -m scripts.scenario4_table --tau 1.5    # tau des runs robust_median a retenir (defaut 1.5)
"""
import argparse
import csv
import json
import shutil
from pathlib import Path

RUNS = Path("offchain/runs")
OUT = Path("measures")
ROUNDS = 20
ORDRE = {"none": 0, "sign_inversion": 1, "gaussian_noise": 2, "label_flip": 3}


def charge_runs(tau_voulu):
    """Retourne {(strategie, attaque, force): run} en gardant le run le plus recent de chaque cas."""
    gardes = {}
    for d in sorted(RUNS.iterdir()):  # le nom du dossier commence par la date : tri = ordre chronologique
        meta_f, hist_f = d / "run_meta.json", d / "history.json"
        if not (meta_f.is_file() and hist_f.is_file()):
            continue
        meta = json.loads(meta_f.read_text(encoding="utf-8"))
        if meta.get("initial_model"):  # run parti d'un checkpoint : on l'ignore
            continue
        if meta.get("hyperparameters", {}).get("n_rounds") != ROUNDS:
            continue
        if meta["strategy"] == "robust_median" and meta.get("tau") != tau_voulu:
            continue
        att = meta.get("attack") or {"type": "none"}
        kind = att.get("type", "none")
        force = None if kind == "none" else att.get("strength")
        cible = None if kind == "none" else att.get("clinic_id")
        hist = json.loads(hist_f.read_text(encoding="utf-8"))
        gardes[(meta["strategy"], kind, force)] = {
            "dir": d, "meta": meta, "hist": hist, "cible": cible,
        }
    return gardes


def resume(run):
    """Chiffres du dernier round + rounds ou la defense a ecarte quelqu'un."""
    rounds = [h for h in run["hist"] if h["round"] >= 1]
    final = rounds[-1]
    ecartes = [h["round"] for h in rounds
               if isinstance(h.get("discarded"), list) and h["discarded"]
               and (run["cible"] is None or any(x["clinic_id"] == run["cible"] for x in h["discarded"]))]
    return final, ecartes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=1.5)
    ap.add_argument("--copy", action="store_true", help="copie les preuves dans measures/scenario4/")
    args = ap.parse_args()

    runs = charge_runs(args.tau)
    if not runs:
        raise SystemExit(f"Aucun run de {ROUNDS} rounds trouve dans {RUNS} (tau = {args.tau}).")

    cles = sorted(runs, key=lambda k: (ORDRE.get(k[1], 9), k[2] or 0, k[0]))
    lignes = []
    print(f"tau retenu pour robust_median : {args.tau}\n")
    print(f"{'attaque':<16}{'force':>9} {'strategie':<14}{'acc6':>7}{'accN':>7}{'perte':>8}  ecartee")
    for k in cles:
        strat, kind, force = k
        run = runs[k]
        final, ecartes = resume(run)
        if strat == "fedavg":
            txt = "(aucune : fedavg ne rejette personne)"
        elif kind == "none":
            txt = f"{len(ecartes)}/{ROUNDS} (fausses alertes)"
        else:
            txt = f"{len(ecartes)}/{ROUNDS}"
        f_txt = "-" if force is None else f"{force:g}"
        print(f"{kind:<16}{f_txt:>9} {strat:<14}{final['accuracy_6']:>7.3f}{final['accuracy_normal']:>7.3f}"
              f"{final['loss']:>8.3f}  {txt}")
        lignes.append([kind, f_txt, strat, args.tau if strat == "robust_median" else "",
                       round(final["accuracy_6"], 4), round(final["accuracy_normal"], 4),
                       round(final["loss"], 4), len(ecartes), ROUNDS, run["dir"].name])

    OUT.mkdir(exist_ok=True)
    with open(OUT / "scenario4_table.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["attaque", "force", "strategie", "tau", "acc6_final", "accN_final",
                    "perte_finale", "rounds_ecartes", "rounds", "run_id"])
        w.writerows(lignes)

    with open(OUT / "scenario4_discarded.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["run_id", "strategie", "attaque", "force", "round", "clinic_id", "raison"])
        for k in cles:
            strat, kind, force = k
            if strat != "robust_median":
                continue
            for h in runs[k]["hist"]:
                if h["round"] >= 1 and isinstance(h.get("discarded"), list):
                    for x in h["discarded"]:
                        w.writerow([runs[k]["dir"].name, strat, kind, force, h["round"],
                                    x["clinic_id"], x["reason"]])

    print("\nEcrit : measures/scenario4_table.csv et measures/scenario4_discarded.csv")

    if args.copy:
        dest = OUT / "scenario4"
        dest.mkdir(exist_ok=True)
        for k in cles:
            strat, kind, force = k
            nom = strat + (f"_tau{args.tau:g}" if strat == "robust_median" else "")
            nom += "_none" if kind == "none" else f"_{kind}_k{force:g}"
            for src in ("history.json", "run_meta.json"):
                shutil.copy(runs[k]["dir"] / src, dest / f"{nom}_{src}")
        print(f"Preuves copiees dans {dest}/ ({len(cles)} runs)")


if __name__ == "__main__":
    main()