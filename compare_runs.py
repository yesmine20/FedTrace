
"""Compare deux executions completes de FedTrace."""

import sys
from pathlib import Path

import numpy as np

from fingerprint import model_hash, update_hash


def load(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].copy() for k in z.files}


def compare_arrays(data_a, data_b, name):
    if set(data_a) != set(data_b):
        print(f"   [ERREUR] Tableaux differents dans {name}")
        return False

    all_equal = True

    for key in sorted(data_a):
        a, b = data_a[key], data_b[key]

        if a.shape != b.shape or a.dtype != b.dtype:
            print(f"   [DIFFERENT] {key}: forme ou type different")
            all_equal = False
            continue

        equal = np.array_equal(a, b, equal_nan=True)
        print(f"   {key}: {'IDENTIQUE' if equal else 'DIFFERENT'}")

        if not equal:
            if np.issubdtype(a.dtype, np.number):
                diff = np.abs(
                    a.astype(np.float64) - b.astype(np.float64)
                )
                print(f"      Ecart maximal : {np.max(diff):.10e}")
            all_equal = False

    return all_equal


def main(dir_a, dir_b):
    root_a = Path(dir_a)
    root_b = Path(dir_b)

    if not root_a.is_dir() or not root_b.is_dir():
        print("[ERREUR] Un dossier de run est introuvable.")
        return 2

    # Recherche recursive de tous les fichiers NPZ
    files_a = {
        p.relative_to(root_a).as_posix(): p
        for p in root_a.rglob("*.npz")
    }
    files_b = {
        p.relative_to(root_b).as_posix(): p
        for p in root_b.rglob("*.npz")
    }

    print("Fichiers trouves dans A :", len(files_a))
    print("Fichiers trouves dans B :", len(files_b))

    only_a = sorted(set(files_a) - set(files_b))
    only_b = sorted(set(files_b) - set(files_a))

    if only_a or only_b:
        print("Absents de B :", only_a)
        print("Absents de A :", only_b)

    common = sorted(set(files_a) & set(files_b))

    if not common:
        print("[ERREUR] Aucun fichier NPZ correspondant a comparer.")
        return 2

    all_ok = not only_a and not only_b

    for relative_name in common:
        pa, pb = files_a[relative_name], files_b[relative_name]

        data_a = load(pa)
        data_b = load(pb)

        # Les modeles globaux et les mises a jour utilisent
        # leurs fonctions d'empreinte respectives.
        hash_function = (
            model_hash if Path(relative_name).name.startswith("global")
            else update_hash
        )

        ha = hash_function(data_a)
        hb = hash_function(data_b)

        hash_ok = ha == hb

        print(f"\n{relative_name}")
        print("   Hash A :", ha)
        print("   Hash B :", hb)
        print("   Empreinte :", "IDENTIQUE" if hash_ok else "DIFFERENTE")

        arrays_ok = compare_arrays(data_a, data_b, relative_name)

        all_ok = all_ok and hash_ok and arrays_ok

    print("\n" + "=" * 55)
    print("RESULTAT :", "REPRODUCTIBLE" if all_ok else "NON REPRODUCTIBLE")
    print("=" * 55)

    return 0 if all_ok else 1


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print('Usage : python compare_runs.py "run_A" "run_B"')
        sys.exit(2)

    sys.exit(main(sys.argv[1], sys.argv[2]))
