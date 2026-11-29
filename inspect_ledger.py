"""Inspecte un registre : python inspect_ledger.py [chemin_du_chain.jsonl]"""
import json
import sys
from collections import Counter
from pathlib import Path

from ledger.local import DEFAULT_CHAIN, LocalLedger

path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(DEFAULT_CHAIN)
print(f"Fichier : {path}")
if not path.exists():
    print("-> n'existe pas : rien n'a jamais été ancré dans ce registre.")
    sys.exit(0)

ledger = LocalLedger(path)
check = ledger.verify_chain()
print("Chaîne valide :", bool(check),
      "" if check else f"(bloc {check.bad_block_index} : {check.reason})")

with path.open(encoding="utf-8") as stream:
    blocks = [json.loads(line) for line in stream if line.strip()]
kinds = Counter(b["record"]["record_type"] for b in blocks)
print(f"Blocs : {len(blocks)} | contributions : {kinds['contribution']} | "
      f"modèles : {kinds['model']} | décisions : {kinds['decision']}")

models = [b["record"] for b in blocks if b["record"]["record_type"] == "model"]
for m in models:
    print(f"  {m['round_id']}  stratégie={m['strategy']:<8} retenues={m['retained']} "
          f"écartées={[d['clinic_id'] for d in m['discarded']]}")

if check and models:
    last = models[-1]
    depth = len(ledger.get_provenance(last["model_hash"])["rounds"])
    print(f"Provenance du dernier modèle ({last['round_id']}) : {depth} niveaux jusqu'au round 0")