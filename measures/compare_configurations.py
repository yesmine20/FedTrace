"""Compare les trois configurations FedTrace sur des runs reproductibles.

Exemple :
python -m measures.compare_configurations `
  --none RUN_ID_1 RUN_ID_2 --models RUN_ID_1 RUN_ID_2 --full RUN_ID_1 RUN_ID_2
"""
import argparse
import json
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def summarize(values):
    return {
        "mean": statistics.fmean(values) if values else None,
        "stdev": statistics.stdev(values) if len(values) > 1 else (0.0 if values else None),
        "runs": len(values),
    }


def load_run(run_id):
    run_dir = ROOT / "offchain" / "runs" / run_id
    history_path = run_dir / "history.json"
    if not history_path.is_file():
        raise FileNotFoundError(f"Historique absent pour le run {run_id}: {history_path}")
    meta_path = run_dir / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    history = json.loads(history_path.read_text(encoding="utf-8"))
    if not history:
        raise ValueError(f"Historique vide pour le run {run_id}.")
    final = history[-1]
    rounds = [item for item in history if item.get("round", 0) > 0]
    ledger = ROOT / "ledger" / "runs" / f"{run_id}.jsonl"
    return {
        "run_id": run_id,
        "seed": meta.get("hyperparameters", {}).get("seed"),
        "rounds": len(rounds),
        "accuracy_6": final.get("accuracy_6"),
        "accuracy_normal": final.get("accuracy_normal"),
        "mean_round_wall_ms": summarize([float(r["round_wall_ms"]) for r in rounds if "round_wall_ms" in r])["mean"],
        "mean_contribution_anchor_ms": summarize([float(r["contribution_anchor_ms"]) for r in rounds if "contribution_anchor_ms" in r])["mean"],
        "mean_model_anchor_ms": summarize([float(r["model_anchor_ms"]) for r in rounds if "model_anchor_ms" in r])["mean"],
        "ledger_bytes": ledger.stat().st_size if ledger.is_file() else 0,
        "anchor_mode": meta.get("anchor_mode", "none" if not ledger.exists() else "unspecified"),
    }


def compare(none_runs, model_runs, full_runs):
    report = {}
    for label, run_ids in (("none", none_runs), ("models_only", model_runs), ("full", full_runs)):
        rows = [load_run(run_id) for run_id in run_ids]
        report[label] = {
            "runs": rows,
            "summary": {
                "accuracy_6": summarize([r["accuracy_6"] for r in rows if r["accuracy_6"] is not None]),
                "accuracy_normal": summarize([r["accuracy_normal"] for r in rows if r["accuracy_normal"] is not None]),
                "round_wall_ms": summarize([r["mean_round_wall_ms"] for r in rows if r["mean_round_wall_ms"] is not None]),
                "contribution_anchor_ms": summarize([r["mean_contribution_anchor_ms"] for r in rows if r["mean_contribution_anchor_ms"] is not None]),
                "model_anchor_ms": summarize([r["mean_model_anchor_ms"] for r in rows if r["mean_model_anchor_ms"] is not None]),
                "ledger_bytes": summarize([r["ledger_bytes"] for r in rows]),
            },
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--none", nargs="+", required=True, metavar="RUN_ID",
                        help="runs sans ancrage")
    parser.add_argument("--models", nargs="+", required=True, metavar="RUN_ID",
                        help="runs avec ancrage des seuls modèles")
    parser.add_argument("--full", nargs="+", required=True, metavar="RUN_ID",
                        help="runs avec contributions, modèles et porte")
    parser.add_argument("--output", type=Path, help="écrit le rapport JSON à cet emplacement")
    args = parser.parse_args()

    report = compare(args.none, args.models, args.full)
    serialized = json.dumps(report, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
