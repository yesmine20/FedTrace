import sqlite3
c = sqlite3.connect(r"ledger\runs\20261130_132707_568838_fedavg.queue.db")
rows = c.execute("select idem_key, kind, status, attempts, last_error from anchors where status != 'done'").fetchall()
print(len(rows), "ligne(s) non terminée(s)")
for r in rows:
    print(r)
