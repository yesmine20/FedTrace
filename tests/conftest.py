"""Adaptateur des tests de contrat vers le registre local actuel.

Pour rejouer ledger_contract_test.py sur une autre plateforme, on remplace ce
fixture par un adaptateur de la même interface; les tests de contrat restent
inchangés.
"""

import json
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pytest

from anchoring.fabric_registry import FabricRegistryAdapter
from crypto.signing import generate_keypair
from ledger import LocalLedger


@pytest.fixture
def registry_world(tmp_path):
    keys, members = {}, {}
    allowed = {
        "clinic_1": ("clinic", ["contribution", "decision"]),
        "clinic_2": ("clinic", ["contribution", "decision"]),
        "clinic_3": ("clinic", ["contribution", "decision"]),
        "clinic_4": ("clinic", ["contribution", "decision"]),
        "server": ("server", ["model"]),
    }
    for signer, (role, allowed_types) in allowed.items():
        private_key, public_key = generate_keypair()
        keys[signer] = private_key
        members[signer] = {
            "public_key": public_key,
            "role": role,
            "allowed_types": allowed_types,
        }
    path = tmp_path / "chain.jsonl"
    return {"registry": LocalLedger(path, members), "path": path,
            "keys": keys, "members": members}


@pytest.fixture
def tamper_block():
    """Test helper: simule une altération du JSONL sans dépendre du format API."""
    def tamper(path, block_index, edit):
        lines = path.read_text(encoding="utf-8").splitlines()
        block = json.loads(lines[block_index])
        edit(block)
        lines[block_index] = json.dumps(
            block, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        with path.open("w", encoding="utf-8", newline="") as stream:
            stream.write("\n".join(lines) + "\n")

    return tamper


@pytest.fixture
def fabric_registry_world():
    root = Path(__file__).resolve().parents[1]
    base_url = "http://localhost:3001"
    key_paths = {name: root / "secrets" / f"{name}.key" for name in ("clinic_1", "clinic_2", "clinic_3", "server")}
    if not all(p.is_file() for p in key_paths.values()):
        pytest.skip("Clés absentes dans secrets/ (python -m crypto.make_keys)")

    try:
        with urlopen(f"{base_url}/health", timeout=2):
            pass
    except (URLError, TimeoutError, OSError):
        pytest.skip("Serveur Fabric indisponible sur http://localhost:3001")

    keys = {name: p.read_text(encoding="utf-8").strip() for name, p in key_paths.items()}
    registry = FabricRegistryAdapter(base_url=base_url)
    return {"registry": registry, "keys": keys}
