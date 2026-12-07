"""Affiche le contenu de la file SQLite.
Usage :  python view_queue.py [chemin]      (défaut : offchain/scenario5_demo/queue.sqlite)
"""
import sqlite3
import sys

from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "offchain" / "scenario5_demo" / "queue.sqlite")
db = sqlite3.connect(path)

tables = [r[0] for r in db.execute(
    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")]

for t in tables:
    cols = [r[1] for r in db.execute(f"PRAGMA table_info({t})")]
    rows = db.execute(f"SELECT * FROM {t}").fetchall()
    print(f"\n=== table '{t}' : {len(rows)} lignes ===")
    print(" | ".join(cols))
    for row in rows:
        # tronque les longues valeurs (ex. le JSON de l'enregistrement)
        print(" | ".join(str(v)[:40] for v in row))

db.close()