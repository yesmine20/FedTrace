"""Create isolated signing identities for the three simulated RF clients and RF server."""
from __future__ import annotations

import json
from pathlib import Path

from crypto.signing import generate_keypair

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_DIR = ROOT / "secrets"
MEMBERS_FILE = ROOT / "ledger" / "members.json"
FABRIC_REGISTRATION_FILE = ROOT / "ledger" / "rf_fabric_registration.json"


def main() -> None:
    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    members = json.loads(MEMBERS_FILE.read_text(encoding="utf-8"))
    additions = {
        **{f"rf_simulated_client_{i}": {"role": "clinic", "allowed_types": ["contribution", "decision"]}
           for i in range(1, 4)},
        "rf_server": {"role": "server", "allowed_types": ["model"]},
    }
    for name, info in additions.items():
        private_path = PRIVATE_DIR / f"{name}.key"
        if name in members and private_path.is_file():
            members[name].update(info)
            continue
        if name in members or private_path.exists():
            raise FileExistsError(f"Identité RF partiellement présente; aucun écrasement : {name}")
        private, public = generate_keypair()
        with private_path.open("x", encoding="utf-8") as stream:
            stream.write(private)
        members[name] = {"public_key": public, **info}
    MEMBERS_FILE.write_text(json.dumps(members, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    registration = [
        {"member_id": name, "public_key_hex": members[name]["public_key"],
         "roles": members[name]["allowed_types"]}
        for name in additions
    ]
    FABRIC_REGISTRATION_FILE.write_text(
        json.dumps(registration, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("Identités applicatives RF prêtes; aucune inscription Fabric n'a été effectuée.")
    print(f"Inscrivez les membres avec un administrateur Fabric à partir de : {FABRIC_REGISTRATION_FILE}")


if __name__ == "__main__":
    main()
