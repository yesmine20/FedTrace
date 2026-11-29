"""Vérifie que secrets/<nom>.key correspond à la clé publique de ledger/members.json."""
import json
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

members = json.loads(Path("ledger/members.json").read_text(encoding="utf-8"))
ok = True
for name, info in sorted(members.items()):
    path = Path("secrets") / f"{name}.key"
    if not path.is_file():
        print(f"MANQUANT   {path}")
        ok = False
        continue
    priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(path.read_text(encoding="utf-8").strip()))
    pub = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    same = pub == info["public_key"]
    ok = ok and same
    print(f"{'OK       ' if same else 'DIFFERENT'}  {name:<9} role={info['role']:<7} types={info['allowed_types']}")
print("\nRESULTAT :", "clés cohérentes" if ok else "PROBLÈME : régénère les clés (make_keys.py) ou corrige members.json")