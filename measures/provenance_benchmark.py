"""Mesure l'audit d'une décision pour des provenances de 1, 5, 10 et 20 rounds.

Usage : python -m measures.provenance_benchmark
Chaque profondeur crée un run complet local et une décision signée de démonstration.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from federation.metrics import load_split
from federation.server import run_federation
from verification.service import AuditService


ROOT = Path(__file__).resolve().parents[1]
DEPTHS = (1, 5, 10, 20)


def benchmark(rounds: int, seed: int, repetitions: int, epochs: int,
              lr: float, l2: float) -> dict:
    """Crée un run complet puis chronomètre provenance_for_decision."""
    _, test_df = load_split(ROOT)
    case = test_df.iloc[0].to_dict()
    run_id = run_federation(
        n_rounds=rounds, lr=lr, local_epochs=epochs, l2=l2, seed=seed,
        strategy="fedavg", anchor=True, anchor_contributions=True,
        update_latest_history=False,
    )

    service = AuditService(run_id)
    case["round_id"] = f"r{rounds:03d}"
    result = service.diagnose(case)
    if result["anchor_status"] != "anchored":
        raise RuntimeError(
            f"La décision de démonstration du run {run_id} n'est pas ancrée : "
            f"{result['anchor_status']}"
        )
    decision_id = result["record"]["decision_id"]

    timings_ms = []
    for _ in range(repetitions):
        started = time.perf_counter()
        report = service.provenance_for_decision(decision_id)
        timings_ms.append((time.perf_counter() - started) * 1000)
        if not report["artifacts_valid"]:
            raise RuntimeError(
                f"Intégrité invalide pendant la mesure du run {run_id}: "
                f"{report['model_artifact_checks']}"
            )

    return {
        "training_rounds": rounds,
        "provenance_model_levels_including_root": rounds + 1,
        "run_id": run_id,
        "decision_id": decision_id,
        "iterations": repetitions,
        "mean_ms": statistics.fmean(timings_ms),
        "median_ms": statistics.median(timings_ms),
        "min_ms": min(timings_ms),
        "max_ms": max(timings_ms),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--repetitions", type=int, default=20,
                        help="nombre de lectures de provenance chronométrées par profondeur")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--l2", type=float, default=0.1)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "measures" / "provenance_timings.json")
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions doit être supérieur ou égal à 1")

    rows = [benchmark(depth, args.seed, args.repetitions, args.epochs, args.lr, args.l2)
            for depth in DEPTHS]
    report = {
        "measurement": "AuditService.provenance_for_decision (chaîne, poids et explication)",
        "environment_note": "Temps locaux indicatifs; ils dépendent de la machine et du registre JSONL.",
        "protocol": {
            "seed": args.seed, "epochs": args.epochs, "lr": args.lr,
            "l2": args.l2, "strategy": "fedavg", "repetitions_per_depth": args.repetitions,
        },
        "results": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Mesures écrites dans : {args.output}")


if __name__ == "__main__":
    main()
