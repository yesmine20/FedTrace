"""Tests de refus et d'idempotence du chaincode FedTrace sur Fabric (critères B5).

À lancer dans Ubuntu (WSL), depuis la racine du dépôt FedTrace (là où se trouvent
crypto/ et secrets/), serveur Node déjà démarré sur localhost:3001 :

    python3 refusal_tests.py [chemin_test-network]

Hypothèses : clés privées dans secrets/<membre>.key ; r000, r001 et au moins une
décision de benchmark existent déjà dans le registre. Ce script n'ajoute RIEN au
registre si tous les refus fonctionnent (c'est le but) ; il rejoue seulement r000.
"""
import copy
import json
import os
import subprocess
import sys
import urllib.parse
import urllib.request

sys.path.insert(0, os.getcwd())
from crypto.signing import canonical_bytes, sign  # noqa: E402

TN = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/fedtrace/fabric/fabric-samples/test-network")
API = "http://localhost:3001"
DECISION_KEY = os.environ.get("DECISION_ID", "benchmark-20261129214905-1")
O = f"{TN}/organizations"

ENV = dict(os.environ)
ENV.update({
    "PATH": f"{TN}/../bin:" + ENV["PATH"], "FABRIC_CFG_PATH": f"{TN}/../config/",
    "CORE_PEER_TLS_ENABLED": "true", "CORE_PEER_LOCALMSPID": "Org1MSP",
    "CORE_PEER_TLS_ROOTCERT_FILE": f"{O}/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt",
    "CORE_PEER_MSPCONFIGPATH": f"{O}/peerOrganizations/org1.example.com/users/Admin@org1.example.com/msp",
    "CORE_PEER_ADDRESS": "localhost:7051",
})


def invoke(fn, canonical, signature):
    cmd = ["peer", "chaincode", "invoke", "-o", "localhost:7050", "--ordererTLSHostnameOverride", "orderer.example.com",
           "--tls", "--cafile", f"{O}/ordererOrganizations/example.com/orderers/orderer.example.com/msp/tlscacerts/tlsca.example.com-cert.pem",
           "-C", "mychannel", "-n", "fedtrace",
           "--peerAddresses", "localhost:7051", "--tlsRootCertFiles", f"{O}/peerOrganizations/org1.example.com/peers/peer0.org1.example.com/tls/ca.crt",
           "--peerAddresses", "localhost:9051", "--tlsRootCertFiles", f"{O}/peerOrganizations/org2.example.com/peers/peer0.org2.example.com/tls/ca.crt",
           "-c", json.dumps({"function": fn, "Args": [canonical, signature]})]
    r = subprocess.run(cmd, env=ENV, capture_output=True, text=True, cwd=TN)
    return r.returncode == 0, (r.stdout + r.stderr)


def history(key):
    with urllib.request.urlopen(f"{API}/history?key={urllib.parse.quote(key)}") as f:
        return json.load(f)


def block(key, record_type):
    return next(b for b in history(key) if b["record"]["record_type"] == record_type)


def key_of(name):
    return open(f"secrets/{name}.key").read().strip()


def resign(record, who):
    c = canonical_bytes(record).decode("utf-8")
    return c, sign(record, key_of(who))


results = []


def expect_refused(name, fn, canonical, signature, *fragments):
    ok, out = invoke(fn, canonical, signature)
    low = out.lower()
    good = (not ok) and any(f.lower() in low for f in fragments)
    results.append(good)
    print(("OK   " if good else "ECHEC"), name)
    if not good:
        print("      accepté par erreur" if ok else "      message inattendu : " + out.strip()[-300:])


contrib_b = block("r001:clinic_1", "contribution")
model_b = block("r001", "model")
root_b = block("r000", "model")
dec_b = block(DECISION_KEY, "decision")

# 1. contribution modifiée après signature
c = contrib_b["canonical"].replace('"n_samples":', '"n_samples":9', 1)
expect_refused("contribution modifiée après signature", "AnchorContribution", c, contrib_b["signature"], "signature invalide")

# 2. clinique qui signe pour une autre (clinic_id != signer)
r = json.loads(contrib_b["canonical"]); r["signer"] = "clinic_2"
c, s = resign(r, "clinic_2")
expect_refused("clinique qui signe pour une autre", "AnchorContribution", c, s, "clinic_id different")

# 3. signataire inconnu
r = json.loads(contrib_b["canonical"]); r["signer"] = "clinic_9"; r["clinic_id"] = "clinic_9"; r["contribution_id"] = "r001:clinic_9"
c, s = resign(r, "clinic_1")
expect_refused("signataire absent de members", "AnchorContribution", c, s, "signataire inconnu")

# 4. une clinique ne peut pas ancrer un modèle
r = json.loads(model_b["canonical"]); r["signer"] = "clinic_1"
c, s = resign(r, "clinic_1")
expect_refused("clinique qui ancre un modèle", "AnchorModel", c, s, "type non autorise", "Schéma invalide")

# 5. modèle dont le parent n'existe pas
r = json.loads(model_b["canonical"])
r.update(round_id="r005", round_index=5, parent_round_id="r004", model_hash="ab" * 32,
         contributions=[], retained=[], discarded=[])
c, s = resign(r, "server")
expect_refused("modèle sans parent ancré", "AnchorModel", c, s, "parent")

# 6. seconde racine différente
r = json.loads(root_b["canonical"]); r["metrics"]["accuracy_6"] = 0.999
c, s = resign(r, "server")
expect_refused("seconde racine r000 différente", "AnchorModel", c, s, "idempotence", "racine")

# 7. décision sur un modèle non ancré
r = json.loads(dec_b["canonical"]); r["decision_id"] = "refus-test-1"; r["model_hash"] = "cd" * 32
c, s = resign(r, r["signer"])
expect_refused("décision sur un modèle non ancré", "AnchorDecision", c, s, "modèle non ancré")

# 8. idempotence : rejouer r000 à l'identique -> même block_hash, pas de nouveau bloc
ok, out = invoke("AnchorModel", root_b["canonical"], root_b["signature"])
same = ok and root_b["block_hash"] in out
results.append(same)
print(("OK   " if same else "ECHEC"), "idempotence : r000 rejoué donne le même block_hash")
if not same:
    print("      " + out.strip()[-300:])

print(f"\n{sum(results)} / {len(results)} contrôles réussis")
sys.exit(0 if all(results) else 1)