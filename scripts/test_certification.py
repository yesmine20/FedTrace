"""Scénario 3 : la porte de certification doit refuser tout modèle non ancré."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from verification.service import AuditService, CertificationError, load_params

RUN = "20261130_145242_836861_fedavg"
audit = AuditService(RUN)
FAKES = ROOT / "tests_falsifies"

for name in ["r005_intact.npz", "r005_modifie.npz", "r005_float32.npz"]:
    try:
        rec = audit.certify(load_params(FAKES / name))
        print(f"{name:20s} -> CERTIFIÉ (round {rec['round_id']})")
    except CertificationError as e:
        print(f"{name:20s} -> REFUSÉ : {e}")
    except Exception as e:
        print(f"{name:20s} -> ERREUR inattendue : {type(e).__name__}: {e}")
