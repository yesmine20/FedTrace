"""Rassemble le code à relire dans dump.txt (python dump_for_review.py)."""
from pathlib import Path

parts = []
files = sorted(Path(".").glob("*.py"))                      # fichiers de la racine (orchestrateur...)
for folder in ("federation", "fingerprint", "crypto", "anchoring"):
    files += sorted(Path(folder).glob("*.py"))

for path in files:
    if path.name in {"dump_for_review.py", "inspect_ledger.py"}:
        continue
    parts.append(f"\n##### {path}\n")
    parts.append(path.read_text(encoding="utf-8"))

Path("dump.txt").write_text("".join(parts), encoding="utf-8")
print("OK :", len(files), "fichiers,", Path("dump.txt").stat().st_size, "octets")