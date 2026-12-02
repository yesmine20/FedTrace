import sqlite3, sys
from collections import Counter
c = sqlite3.connect(rf"ledger\runs\{sys.argv[1]}.queue.db")
rows = c.execute("select idem_key, kind, status, attempts, last_error from anchors").fetchall()
print(Counter(r[2] for r in rows), "| total", len(rows))
for r in rows:
    if r[2] != "done" or r[3] > 0:
        print(r)
