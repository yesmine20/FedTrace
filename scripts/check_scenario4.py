import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verification.service import AuditService

run_id, n = sys.argv[1], int(sys.argv[2])
a = AuditService(run_id)
for i in range(1, n + 1):
    rid = f"r{i:03d}"
    for b in a.registry.get_history(rid):
        r = b["record"]
        if r.get("record_type") == "model":
            m = r["metrics"]
            print(rid, r["strategy"], "| retenues", r["retained"], "| écartées", r["discarded"],
                  "| acc6 %.3f accN %.3f" % (m["accuracy_6"], m["accuracy_normal"]))
