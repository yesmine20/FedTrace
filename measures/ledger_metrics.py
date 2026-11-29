"""Mesure l'état et le coût observable d'un registre local FedTrace.

Usage : python -m measures.ledger_metrics ledger/runs/<run_id>.jsonl
"""
import argparse
import json
import statistics
import time
from pathlib import Path

from ledger.local import LocalLedger


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ledger", type=Path)
    args = parser.parse_args()
    ledger = LocalLedger(args.ledger)
    verification = ledger.verify_chain()
    if not verification:
        raise SystemExit(f"Chaîne invalide au bloc {verification.bad_block_index}: {verification.reason}")
    blocks = ledger._read_blocks()
    counts = {}
    models = []
    for block in blocks:
        record = block["record"]
        kind = record["record_type"]
        counts[kind] = counts.get(kind, 0) + 1
        if kind == "model":
            models.append(record)
    start = time.perf_counter()
    depth = None
    if models:
        depth = len(ledger.get_provenance(models[-1]["model_hash"])["rounds"])
    provenance_ms = (time.perf_counter() - start) * 1000 if models else 0.0
    size = args.ledger.stat().st_size
    run_id = args.ledger.stem
    history_path = args.ledger.resolve().parents[2] / "offchain" / "runs" / run_id / "history.json"
    history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.is_file() else []
    rounds = [row for row in history if row.get("round", 0) > 0]

    def timing(field):
        values = [float(row[field]) for row in rounds if field in row]
        return {
            "mean_ms": statistics.fmean(values) if values else None,
            "stdev_ms": statistics.stdev(values) if len(values) > 1 else (0.0 if values else None),
            "rounds": len(values),
        }

    report = {
        "ledger": str(args.ledger), "valid": True, "blocks": len(blocks),
        "counts": counts, "bytes": size,
        "mean_bytes_per_block": size / len(blocks) if blocks else 0.0,
        "last_model_round": models[-1]["round_id"] if models else None,
        "provenance_depth": depth, "provenance_ms": provenance_ms,
        "timings": {
            "contribution_anchor": timing("contribution_anchor_ms"),
            "model_anchor": timing("model_anchor_ms"),
            "round_wall": timing("round_wall_ms"),
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
