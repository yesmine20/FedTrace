"""Interface d'audit locale FedTrace : streamlit run app.py."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from anchoring.fake_registry import RegistryUnavailable
from verification.service import AuditService, CertificationError


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "offchain" / "runs"
REGISTRIES = ROOT / "ledger" / "runs"
MEMBERS = ROOT / "ledger" / "members.json"

st.set_page_config(page_title="FedTrace | Audit", page_icon="🔎", layout="wide")
st.title("FedTrace")
st.caption("Fédération locale, registre des empreintes et audit de provenance")


def _is_anchored_run(name: str) -> bool:
    if (REGISTRIES / f"{name}.jsonl").is_file():
        return True
    meta_path = RUNS / name / "run_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        return meta.get("anchor_backend") == "fabric"
    return False


run_ids = sorted((d.name for d in RUNS.iterdir() if d.is_dir()), reverse=True) if RUNS.exists() else []
available = [name for name in run_ids if _is_anchored_run(name)]
if not available:
    st.info("Aucun run ancré. Initialisez les clés puis lancez `python -m federation.server`.")
    st.stop()

run_id = st.selectbox("Run à auditer", available)
run_meta_path = RUNS / run_id / "run_meta.json"
if run_meta_path.is_file():
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
    if run_meta.get("anchor_mode") == "models_only":
        st.warning("Mode de comparaison « modèles seuls » : les contributions ne sont pas ancrées; la provenance clinique est donc incomplète.")
    if run_meta.get("anchor_backend") == "fabric":
        st.info(f"Backend du run : Hyperledger Fabric ({run_meta.get('fabric_url', 'http://localhost:3001')})")

ledger_path = REGISTRIES / f"{run_id}.jsonl"
service = AuditService(run_id, ledger_path if ledger_path.is_file() else None)

try:
    verification = service.verify_chain()
    overview = service.audit_overview()
except (RegistryUnavailable, ValueError, OSError) as exc:
    st.error(f"Impossible de lire le registre ({service.backend}) : {exc}")
    st.stop()

if verification:
    st.success(f"Registre valide ({service.backend}) · {overview['tx_count']} transactions")
else:
    st.error(f"Registre invalide au bloc {verification.bad_block_index} : {verification.reason}")
    st.stop()

models = overview["models"]
contributions = overview["contributions"]
decisions = overview["decisions"]
model_tx = overview["model_tx"]
contrib_tx = overview["contrib_tx"]

a, b, c, d = st.columns(4)
a.metric("Modèles certifiés", len(models))
b.metric("Contributions", len(contributions))
c.metric("Décisions", len(decisions))
d.metric("État", "Valide" if verification else "Erreur")

tab_rounds, tab_diagnosis, tab_audit = st.tabs(["Rounds", "Diagnostic", "Provenance et intégrité"])
with tab_rounds:
    rows = []
    for model in models:
        rows.append({
            "Round": model["round_id"], "Stratégie": model["strategy"],
            "Paramètres": str(model.get("strategy_params", {})),
            "Empreinte modèle": model["model_hash"],
            "Parent": model["parent_round_id"] or "—",
            "Retenues": ", ".join(model["retained"]),
            "Écartées": ", ".join(x["clinic_id"] for x in model["discarded"]),
            "Accuracy 6": model["metrics"].get("accuracy_6"),
            "Accuracy normal": model["metrics"].get("accuracy_normal"),
            "Transaction": model_tx.get(model["round_id"], "—"),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.subheader("Contributions ancrées")
    st.dataframe(pd.DataFrame([{
        "Round": r["round_id"], "Clinique": r["clinic_id"],
        "Échantillons déclarés": r["n_samples"], "Empreinte update": r["update_hash"],
        "Modèle parent": r["base_model_hash"], "Confidentialité": r.get("privacy", {"mechanism": "non précisée"}),
        "Signataire": r["signer"],
        "Transaction": contrib_tx.get(r["contribution_id"], "—"),
    } for r in contributions]), use_container_width=True, hide_index=True)

with tab_diagnosis:
    st.subheader("Porte de certification")
    uploaded = st.file_uploader("Vérifier un fichier de modèle .npz", type=["npz"])
    if uploaded is not None and st.button("Vérifier l'empreinte dans le registre"):
        import io
        import numpy as np
        with np.load(io.BytesIO(uploaded.getvalue())) as params_file:
            candidate = {"W": params_file["W"].astype(np.float64),
                         "b": params_file["b"].astype(np.float64)}
        try:
            certificate = service.certify(candidate)
            st.success(f"Modèle certifié : {certificate['round_id']} · {certificate['model_hash']}")
        except CertificationError as exc:
            st.error(f"Diagnostic refusé : {exc}")

    rounds = [r["round_id"] for r in models if (RUNS / run_id / r["round_id"] / "global_model.npz").is_file()]
    if not rounds:
        st.warning("Aucun modèle certifié avec son fichier hors chaîne disponible.")
    else:
        round_name = st.selectbox("Modèle certifié", rounds, key="diagnosis_round")
        test_path = ROOT / "data" / "test" / "test.csv"
        data = pd.read_csv(test_path)
        index = st.number_input("Cas de démonstration (index du jeu de test)", 0, len(data) - 1, 0)
        st.caption("Les identifiants, le groupe source et le diagnostic réel ne sont pas affichés ni ancrés.")
        if st.button("Vérifier le modèle et produire le diagnostic"):
            row = data.iloc[int(index)].to_dict()
            row["round_id"] = round_name
            try:
                result = service.diagnose(row)
                if result["anchor_status"] == "anchored":
                    st.success(f"Modèle certifié · transaction {result['transaction_id']}")
                    st.write("Classe prédite :", result["record"]["predicted_class"])
                    st.write("Probabilité :", f"{result['record']['probability']:.1%}")
                    st.write(result["explanation"])
                    st.code(result["record"]["decision_id"])
                elif result["anchor_status"] == "failed":
                    st.error("La décision n'a pas pu être ancrée. Consultez la file du run avant de poursuivre.")
                else:
                    st.warning(
                        "Diagnostic calculé avec un modèle certifié, mais décision conservée dans la file "
                        "hors ligne. Rejouez `python -m anchoring.replay --run-id "
                        f"{run_id} --retry-failed` après rétablissement du registre."
                    )
            except (CertificationError, ValueError, OSError) as exc:
                st.error(str(exc))

with tab_audit:
    if not decisions:
        st.info("Aucune décision n'a encore été ancrée pour ce run.")
    else:
        decision_id = st.selectbox("Décision", [r["decision_id"] for r in decisions])
        if st.button("Vérifier la décision et remonter la provenance"):
            try:
                report = service.provenance_for_decision(decision_id)
                status = report["explanation_check"]
                if report["artifacts_valid"]:
                    st.success("Conforme : les poids de tous les rounds et l'explication correspondent au registre.")
                else:
                    st.error("Falsifié ou incomplet : au moins un artefact ne correspond pas au registre.")
                st.write(
                    "Explication :",
                    "conforme" if status["valid"] else status["reason"],
                )
                st.json(report["decision"])
                for level in report["provenance"]["rounds"]:
                    model = level["model"]
                    with st.expander(f"{model['round_id']} · {model['strategy']} · {model['model_hash'][:16]}…"):
                        artifact = level["artifact_check"]
                        st.write(
                            "Poids :",
                            "conformes" if artifact["valid"] else artifact["reason"],
                        )
                        st.write("Clinique contributrices et empreintes")
                        st.json(level["contributions"])
                        st.write("Retenues :", model["retained"])
                        st.write("Écartées :", model["discarded"])
            except (KeyError, RegistryUnavailable, ValueError, OSError) as exc:
                st.error(str(exc))

if service.backend == "fabric":
    st.caption("Prototype pédagogique connecté à Hyperledger Fabric (API locale).")
else:
    st.caption("Prototype pédagogique local. Le registre JSONL n'est pas une blockchain déployée ni une preuve hospitalière certifiée.")
