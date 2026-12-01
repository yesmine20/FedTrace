"""Outils de falsification pour les tests des scénarios 2 et 3.
Usage : python scripts/tamper.py explanation | weights | fakes
"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = "20261130_145242_836861_fedavg"
DID = "dec-28e62975ffe544e092b084cd40eac231"
RUN_DIR = ROOT / "offchain" / "runs" / RUN
FAKE = ROOT / "tests_falsifies"


def explanation():
    p = RUN_DIR / "decisions" / f"{DID}.txt"
    p.write_bytes(p.read_bytes() + " (retouchée)".encode("utf-8"))
    print("Explication modifiée :", p)


def weights():
    p = RUN_DIR / "r002" / "global_model.npz"
    d = {k: v.copy() for k, v in np.load(p).items()}
    print("Clés du fichier :", list(d), "| types :", {k: str(v.dtype) for k, v in d.items()})
    k = "b" if "b" in d else list(d)[0]
    d[k].flat[0] += 1e-6          # modification minuscule
    np.savez(p, **d)
    print(f"Poids modifiés (clé {k}, +1e-6) :", p)


def fakes():
    FAKE.mkdir(exist_ok=True)
    src = {k: v.copy() for k, v in np.load(RUN_DIR / "r005" / "global_model.npz").items()}
    np.savez(FAKE / "r005_intact.npz", **src)                        # témoin : doit être certifié
    k = "b" if "b" in src else list(src)[0]
    mod = {n: v.copy() for n, v in src.items()}
    mod[k].flat[0] += 0.001
    np.savez(FAKE / "r005_modifie.npz", **mod)                       # modèle "hors fédération"
    np.savez(FAKE / "r005_float32.npz", **{n: v.astype(np.float32) for n, v in src.items()})
    print("Fichiers créés dans", FAKE)


if __name__ == "__main__":
    {"explanation": explanation, "weights": weights, "fakes": fakes}[sys.argv[1]]()