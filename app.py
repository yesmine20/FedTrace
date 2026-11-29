"""Interface d'audit locale FedTrace : streamlit run app.py."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from verification.service import AuditService, CertificationError


ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "offchain" / "runs"
REGISTRIES = ROOT / "ledger" / "runs"
MEMBERS = ROOT / "ledger" / "members.json"

st.set_page_config(page_title="FedTrace | Audit", page_icon="🔎", layout="wide")
st.title("FedTrace")
st.caption("Fédération locale, registre des empreintes et audit de provenance")

run_ids = sorted((d.name for d in RUNS.iterdir() if d.is_dir()), reverse=True) if RUNS.exists() else []
available = [name for name in run_ids if (REGISTRIES / f"{name}.jsonl").is_file()]
if not available:
    st.info("Aucun run ancré. Initialisez les clés puis lancez `python -m federation.server`.")
    st.stop()

run_id = st.selectbox("Run à auditer", available)
run_meta_path = RUNS / run_id / "run_meta.json"
if run_meta_path.is_file():
    import json
    run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
    if run_meta.get("anchor_mode") == "models_only":
        st.warning("Mode de comparaison « modèles seuls » : les contributions ne sont pas ancrées; la provenance clinique est donc incomplète.")
ledger_path = REGISTRIES / f"{run_id}.jsonl"
service = AuditService(run_id, ledger_path)
verification = service.ledger.verify_chain()
blocks = service.ledger._read_blocks()
records = [service.ledger._record_from_block(block) for block in blocks]

if verification:
    st.success(f"Registre valide · {len(blocks)} transactions")
else:
    st.error(f"Registre invalide au bloc {verification.bad_block_index} : {verification.reason}")
    st.stop()

models = [r for r in records if r["record_type"] == "model"]
contributions = [r for r in records if r["record_type"] == "contribution"]
decisions = [r for r in records if r["record_type"] == "decision"]
a, b, c, d = st.columns(4)
a.metric("Modèles certifiés", len(models))
b.metric("Contributions", len(contributions))
c.metric("Décisions", len(decisions))
d.metric("État", "Valide" if verification else "Erreur")

tab_rounds, tab_diagnosis, tab_audit = st.tabs(["Rounds", "Diagnostic", "Provenance et intégrité"])
with tab_rounds:
    rows = []
    for model in models:
        block = next(b for b in blocks if b["record"].get("round_id") == model["round_id"]
                     and b["record"].get("record_type") == "model")
        rows.append({
            "Round": model["round_id"], "Stratégie": model["strategy"],
            "Paramètres": str(model.get("strategy_params", {})),
            "Empreinte modèle": model["model_hash"],
            "Parent": model["parent_round_id"] or "—",
            "Retenues": ", ".join(model["retained"]),
            "Écartées": ", ".join(x["clinic_id"] for x in model["discarded"]),
            "Accuracy 6": model["metrics"].get("accuracy_6"),
            "Accuracy normal": model["metrics"].get("accuracy_normal"),
            "Transaction": block["block_hash"],
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
    st.subheader("Contributions ancrées")
    st.dataframe(pd.DataFrame([{
        "Round": r["round_id"], "Clinique": r["clinic_id"],
        "Échantillons déclarés": r["n_samples"], "Empreinte update": r["update_hash"],
        "Modèle parent": r["base_model_hash"], "Confidentialité": r.get("privacy", {"mechanism": "non précisée"}),
        "Signataire": r["signer"],
        "Transaction": next(b["block_hash"] for b in blocks
                            if b["record"].get("contribution_id") == r["contribution_id"]),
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
            except (KeyError, ValueError, OSError) as exc:
                st.error(str(exc))

st.caption("Prototype pédagogique local. Le registre JSONL n'est pas une blockchain déployée ni une preuve hospitalière certifiée.")
