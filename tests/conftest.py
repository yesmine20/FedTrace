"""Adaptateur des tests de contrat vers le registre local actuel.

Pour rejouer ledger_contract_test.py sur une autre plateforme, on remplace ce
fixture par un adaptateur de la même interface; les tests de contrat restent
inchangés.
"""

import json

from matplotlib import lines
import pytest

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
