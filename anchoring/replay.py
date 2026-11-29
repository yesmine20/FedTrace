"""Rejoue une file d'ancrage persistante : python -m anchoring.replay --run-id ID"""
import argparse
from pathlib import Path

from anchoring.agent import AnchorAgent
from anchoring.factory import make_local_registry
from anchoring.queue import AnchorQueue

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description="Rejoue les ancrages en attente d'un run FedTrace.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--retry-failed", action="store_true",
                        help="remet en attente les échecs transitoires ayant épuisé leurs tentatives")
    args = parser.parse_args()
    ledger = ROOT / "ledger" / "runs" / f"{args.run_id}.jsonl"
    queue_path = ledger.with_suffix(".queue.db")
    if not queue_path.exists():
        raise SystemExit(f"File introuvable : {queue_path}")
    queue = AnchorQueue(queue_path)
    try:
        if args.retry_failed:
            print("Échecs transitoires réactivés :", queue.retry_exhausted())
        agent = AnchorAgent(queue, make_local_registry(ledger))
        agent.flush()
        counts = queue.counts()
        print("État de la file :", counts or {"vide": 0})
        if counts.get("pending", 0) or counts.get("failed", 0):
            raise SystemExit("Des ancrages restent en attente ou ont été rejetés; consulter last_error dans la base.")
    finally:
        queue.close()


if __name__ == "__main__":
    main()
