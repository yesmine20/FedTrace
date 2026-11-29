"""Initialise les cles locales Ed25519 et le registre des membres."""
import json
from pathlib import Path

from crypto.signing import generate_keypair
from crypto.pseudonyms import generate_key as generate_pseudo_key

MEMBERS = {
    "clinic_1": {"role": "clinic", "allowed_types": ["contribution", "decision"]},
    "clinic_2": {"role": "clinic", "allowed_types": ["contribution", "decision"]},
    "clinic_3": {"role": "clinic", "allowed_types": ["contribution", "decision"]},
    "server":   {"role": "server", "allowed_types": ["model"]},
}

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_DIR = ROOT / "secrets"       # hors depot
MEMBERS_FILE = ROOT / "ledger" / "members.json"  # registre public versionne


def main():
    MEMBERS_FILE.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(MEMBERS_FILE.read_text(encoding="utf-8")) if MEMBERS_FILE.exists() else {}
    names = set(MEMBERS)
    existing_keys = {p.stem for p in PRIVATE_DIR.glob("*.key")} if PRIVATE_DIR.exists() else set()
    if existing_keys:
        missing = names - existing_keys
        if missing:
            raise SystemExit(
                "Initialisation interrompue : clés privées manquantes pour "
                + ", ".join(sorted(missing)) + ". Restaurer les sauvegardes avant toute rotation."
            )
        for name in names:
            public_key = existing.get(name, {}).get("public_key")
            private_key = (PRIVATE_DIR / f"{name}.key").read_text(encoding="utf-8").strip()
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
            derived = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(private_key)).public_key()
            if derived.public_bytes(Encoding.Raw, PublicFormat.Raw).hex() != public_key:
                raise SystemExit(f"Clé privée et clé publique divergentes pour {name}.")
        pseudo_path = PRIVATE_DIR / "pseudo.key"
        if not pseudo_path.exists():
            generate_pseudo_key(str(pseudo_path))
        print("Les quatre clés privées existent déjà; aucune clé n'a été modifiée.")
        return

    PRIVATE_DIR.mkdir(parents=True, exist_ok=True)
    public = {}
    for name, info in MEMBERS.items():
        priv, pub = generate_keypair()
        with open(PRIVATE_DIR / f"{name}.key", "x", encoding="utf-8") as f:
            f.write(priv)
        public[name] = {"public_key": pub, **info}
    MEMBERS_FILE.write_text(json.dumps(public, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    generate_pseudo_key(str(PRIVATE_DIR / "pseudo.key"))
    print("Clés initialisées pour :", ", ".join(public))
    if existing:
        print("Les anciennes clés publiques ont été remplacées. Aucun registre existant n'est altéré.")


if __name__ == "__main__":
    main()
