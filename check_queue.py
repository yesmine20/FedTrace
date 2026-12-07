"""Vérification rapide : file SQLite + AnchorAgent + FakeRegistry.
Lancer depuis la racine du projet :  python check_queue.py
"""
import os
import time

from anchoring.agent import AnchorAgent
from anchoring.queue import AnchorQueue
from anchoring.fake_registry import FakeRegistry

DB = "check_queue.sqlite"
if os.path.exists(DB):
    os.remove(DB)

reg = FakeRegistry()
q = AnchorQueue(DB)
agent = AnchorAgent(q, reg)

reg.mode = "down"
agent.submit("k1", "contribution", 1, {"x": 1})
print("registre en panne -> ancrés :", len(reg.log), "(attendu 0)")
print("file :", q.counts())

reg.mode = "ok"
agent.flush(now=time.time() + 1e6)
print("registre relancé  -> ancrés :", len(reg.log), "(attendu 1)")
print("file :", q.counts())

q.close()
os.remove(DB)