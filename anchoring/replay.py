"""Rejoue une file d'ancrage persistante : python -m anchoring.replay --run-id ID"""
import argparse
import json
from pathlib import Path

from anchoring.agent import AnchorAgent
from anchoring.factory import make_fabric_agent_registry, make_local_registry
from anchoring.queue import AnchorQueue

ROOT = Path(__file__).resolve().parents[1]


def _resolve_backend(run_id: str, cli_backend: str | None, cli_fabric_url: str | None) -> tuple[str, str]:
    meta_path = ROOT / "offchain" / "runs" / run_id / "run_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    config_path = ROOT / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.is_file() else {}

    if cli_backend is not None:
        backend = cli_backend
    else:
        raw = meta.get("anchor_backend", config.get("anchor_backend", "local"))
        backend = "fabric" if raw == "fabric" else "local"

    fabric_url = cli_fabric_url or meta.get("fabric_url") or config.get("fabric_url") or "http://localhost:3001"
    return backend, fabric_url


def main():
    parser = argparse.ArgumentParser(description="Rejoue les ancrages en attente d'un run FedTrace.")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--backend", choices=("local", "fabric"), default=None,
                        help="registre cible (défaut : détecté depuis run_meta.json)")
    parser.add_argument("--fabric-url", default=None,
                        help="URL du serveur Fabric HTTP (défaut : run_meta.json ou config.json)")
    parser.add_argument("--retry-failed", action="store_true",
                        help="remet en attente les échecs transitoires ayant épuisé leurs tentatives")
    args = parser.parse_args()
    ledger = ROOT / "ledger" / "runs" / f"{args.run_id}.jsonl"
    queue_path = ledger.with_suffix(".queue.db")
    if not queue_path.exists():
        raise SystemExit(f"File introuvable : {queue_path}")
    backend, fabric_url = _resolve_backend(args.run_id, args.backend, args.fabric_url)
    queue = AnchorQueue(queue_path)
    try:
        if args.retry_failed:
            print("Échecs transitoires réactivés :", queue.retry_exhausted())
        registry = (
            make_fabric_agent_registry(fabric_url, run_id=args.run_id)
            if backend == "fabric"
            else make_local_registry(ledger)
        )
        agent = AnchorAgent(queue, registry)
        agent.flush()
        counts = queue.counts()
        print(f"Backend : {backend} | État de la file :", counts or {"vide": 0})
        if counts.get("pending", 0) or counts.get("failed", 0):
            raise SystemExit("Des ancrages restent en attente ou ont été rejetés; consulter last_error dans la base.")
    finally:
        queue.close()


if __name__ == "__main__":
    main()
