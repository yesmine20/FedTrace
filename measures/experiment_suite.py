"""Lance les runs comparables pour les trois modes d'ancrage FedTrace.

Usage : python -m measures.experiment_suite --seeds 0 1 2 3 4
Les runs et leurs journaux restent isolés dans offchain/runs/<run_id>/.
"""
import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from federation.server import run_federation
from measures.compare_configurations import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--rounds", type=int, default=20)
    parser.add_argument("--strategy", choices=("fedavg", "robust_median"), default="fedavg")
    parser.add_argument("--tau", type=float, default=1.3,
                        help="seuil de la stratégie robuste")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--l2", type=float, default=0.1)
    parser.add_argument("--output", type=Path, default=ROOT / "measures" / "comparaison.json")
    args = parser.parse_args()
    if not args.seeds or len(set(args.seeds)) != len(args.seeds):
        parser.error("fournir au moins une graine, sans doublon")

    run_ids = {"none": [], "models": [], "full": []}
    configurations = (
        ("none", False, False),
        ("models", True, False),
        ("full", True, True),
    )
    total = len(args.seeds) * len(configurations)
    completed = 0
    for seed in args.seeds:
        for label, anchor, anchor_contributions in configurations:
            output = StringIO()
            with redirect_stdout(output):
                run_id = run_federation(
                    n_rounds=args.rounds, lr=args.lr, local_epochs=args.epochs,
                    l2=args.l2, seed=seed, strategy=args.strategy,
                    tau=args.tau if args.strategy == "robust_median" else None,
                    anchor=anchor, anchor_contributions=anchor_contributions,
                    update_latest_history=False,
                )
            run_ids[label].append(run_id)
            run_dir = ROOT / "offchain" / "runs" / run_id
            (run_dir / "experiment.log").write_text(output.getvalue(), encoding="utf-8")
            completed += 1
            print(f"[{completed}/{total}] mode={label}, seed={seed}, run={run_id}")

    from measures.compare_configurations import compare
    report = compare(run_ids["none"], run_ids["models"], run_ids["full"])
    report["protocol"] = {
        "seeds": args.seeds, "rounds": args.rounds, "strategy": args.strategy,
        "tau": args.tau if args.strategy == "robust_median" else None,
        "epochs": args.epochs, "lr": args.lr, "l2": args.l2,
        "clinics": 3,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    import json
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Rapport écrit : {args.output}")


if __name__ == "__main__":
    main()
