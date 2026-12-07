"""Interface d'audit locale FedTrace : streamlit run app.py."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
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
st.warning("Outil expérimental de classification. Il ne remplace pas l'avis d'un professionnel de santé et les probabilités ne sont pas des certitudes cliniques.")

with st.expander("Lancer une campagne Random Forest"):
    st.write("Le dataset source n'indique pas l'établissement de chaque ligne. Les trois clients sont des partitions simulées, pas des hôpitaux identifiés.")
    rf_rounds = st.number_input("Rounds RF", min_value=2, max_value=20, value=5, step=1)
    rf_aggregation = st.selectbox(
        "Agrégation globale",
        options=("probability_median", "soft_voting_sample_weighted"),
        format_func=lambda value: "Médiane robuste des probabilités" if value == "probability_median"
        else "Moyenne pondérée par les effectifs",
    )
    rf_backend_label = st.selectbox("Registre", options=("local", "fabric"), index=0)
    rf_fabric_url = st.text_input("URL API Fabric", value="http://localhost:3001")
    process = st.session_state.get("rf_experiment_process")
    if process is not None:
        status = "en cours" if process.poll() is None else f"terminé (code {process.returncode})"
        st.caption(f"Campagne {status} · journal : {st.session_state.get('rf_experiment_log')}")
    if st.button("Lancer les expériences RF", key="launch_rf_experiments"):
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        log_path = ROOT / "tmp" / f"rf_experiments_{stamp}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        stream = log_path.open("x", encoding="utf-8")
        command = [
            sys.executable, "-m", "measures.autoimmune_experiments",
            "--clients", "3", "--rounds", str(int(rf_rounds)),
            "--aggregation", rf_aggregation, "--backend", rf_backend_label,
            "--fabric-url", rf_fabric_url,
        ]
        process = subprocess.Popen(
            command,
            cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
        )
        st.session_state["rf_experiment_process"] = process
        st.session_state["rf_experiment_log"] = str(log_path.relative_to(ROOT))
        st.info(f"Campagne lancée (PID {process.pid}). Actualisez la page pour son état.")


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

tab_dataset, tab_rounds, tab_diagnosis, tab_audit = st.tabs(["Dataset et métriques", "Rounds et clients", "Classification", "Certification et intégrité"])

with tab_dataset:
    st.subheader("Dataset et origine des clients")
    report_path = RUNS / run_id / "experiment_report.json"
    if report_path.is_file():
        exp = json.loads(report_path.read_text(encoding="utf-8"))
        st.write("Harvard Dataverse · CC0-1.0 · DOI `10.7910/DVN/VM4OR3` · version 3")
        st.write(f"{exp['test_protocol']['n_train']:,} observations d'entraînement · {exp['test_protocol']['n_test']:,} observations de test · {len(exp['classes'])} classes")
        st.caption("Le classeur ne contient aucun identifiant d'établissement. Les partitions sont simulées et stratifiées par classe ; aucune provenance clinique n'est attribuée.")
        st.write("Classes : " + ", ".join(exp["classes"]))
        if exp.get("dataset_audit"):
            st.caption("Colonnes : " + ", ".join(exp["dataset_audit"]["columns"]))
            st.write("Valeurs manquantes par variable")
            st.dataframe(pd.DataFrame([
                {"Variable": name, "Manquantes": count}
                for name, count in exp["dataset_audit"]["missing_values"].items()
            ]), use_container_width=True, hide_index=True)
        st.subheader("Métriques sur le test indépendant commun")
        summary_rows = []
        for model_name, values in exp["summary"].items():
            row = {"Modèle": model_name}
            for metric in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "roc_auc_ovr_macro"):
                if metric in values:
                    row[metric] = f"{values[metric]['mean']:.3f} ± {values[metric]['stdev']:.3f}"
            summary_rows.append(row)
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
        if exp.get("round_metrics"):
            aggregation = exp.get("federation", {}).get("aggregation", "probability_median")
            selected_key = (
                "soft_voting_probability_median" if aggregation == "probability_median"
                else "soft_voting_sample_weighted"
            )
            round_rows = []
            for round_id, values in exp["round_metrics"].items():
                metrics = values[selected_key]
                round_rows.append({
                    "Round": round_id,
                    "Arbres par clinique": values["trees_per_client"],
                    "Clinique 1 pseudo-labels": values["pseudo_labels_by_client"][0],
                    "Clinique 2 pseudo-labels": values["pseudo_labels_by_client"][1],
                    "Clinique 3 pseudo-labels": values["pseudo_labels_by_client"][2],
                    "Accuracy": metrics["accuracy"],
                    "Précision macro": metrics["precision_macro"],
                    "Recall macro": metrics["recall_macro"],
                    "F1 macro": metrics["f1_macro"],
                })
            st.subheader("Progression du modèle global par round")
            st.caption(f"À partir de r002, le global du round précédent sert de professeur. Les pseudo-labels par clinique sont affichés ci-dessous. Métriques des artefacts de la graine {exp.get('federation', {}).get('artifact_model_seed', 42)}.")
            st.dataframe(pd.DataFrame(round_rows), use_container_width=True, hide_index=True)
        chart = RUNS / run_id / "comparison_f1_macro.png"
        if chart.is_file():
            st.image(str(chart), caption="F1 macro sur le même test ; moyenne et écart-type entre graines")
        aggregation = exp.get("federation", {}).get("aggregation", "soft_voting_sample_weighted")
        if aggregation not in ("probability_median", "soft_voting_sample_weighted"):
            aggregation = "soft_voting_sample_weighted"
        for filename, caption in (
            (f"recall_by_class_{aggregation}.png", f"Recall par classe — {aggregation}"),
            (f"confusion_{aggregation}.png", f"Matrice de confusion — {aggregation}"),
        ):
            plot = RUNS / run_id / filename
            if not plot.is_file() and aggregation == "soft_voting_sample_weighted":
                legacy_name = "recall_by_class.png" if filename.startswith("recall_") else "confusion_soft_voting.png"
                plot = RUNS / run_id / legacy_name
            if plot.is_file():
                st.image(str(plot), caption=caption)
        st.subheader("Répartition simulée des labels par client")
        st.dataframe(pd.DataFrame(exp["client_class_counts"]).T, use_container_width=True)
        importance_path = RUNS / run_id / "feature_importance.csv"
        if importance_path.is_file():
            st.subheader("Importance moyenne des variables — RF centralisé")
            st.dataframe(pd.read_csv(importance_path).head(15), use_container_width=True, hide_index=True)
    else:
        st.info("Ce run ne contient pas de rapport d'expérimentation RF.")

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
    st.subheader("Porte de certification et classification")
    uploaded = st.file_uploader("Vérifier un fichier de modèle .npz", type=["npz"])
    if uploaded is not None and st.button("Vérifier l'empreinte dans le registre"):
        import io
        import numpy as np
        try:
            with np.load(io.BytesIO(uploaded.getvalue()), allow_pickle=False) as params_file:
                if set(params_file.files) != {"W", "b"}:
                    raise ValueError("Le fichier doit contenir uniquement les tableaux W et b.")
                candidate = {"W": params_file["W"].astype(np.float64),
                             "b": params_file["b"].astype(np.float64)}
            if (candidate["W"].ndim != 2 or candidate["b"].ndim != 1
                    or candidate["W"].shape[1] != candidate["b"].shape[0]):
                raise ValueError("Dimensions invalides : W doit être une matrice compatible avec le vecteur b.")
            if not np.isfinite(candidate["W"]).all() or not np.isfinite(candidate["b"]).all():
                raise ValueError("Le modèle contient des valeurs non finies.")
            certificate = service.certify(candidate)
            st.success(f"Modèle certifié : {certificate['round_id']} · {certificate['model_hash']}")
        except (CertificationError, ValueError, OSError, KeyError, EOFError) as exc:
            st.error(f"Fichier refusé : {exc}")

    rounds = [r["round_id"] for r in models if (
        (RUNS / run_id / r["round_id"] / "global_model.npz").is_file()
        or (RUNS / run_id / r["round_id"] / "global_model.json").is_file()
    )]
    if not rounds:
        st.warning("Aucun modèle certifié avec son fichier hors chaîne disponible.")
    else:
        round_name = st.selectbox("Modèle certifié", rounds, key="diagnosis_round")
        rf_round = (RUNS / run_id / round_name / "global_model.json").is_file()
        if rf_round:
            report_path = RUNS / run_id / "experiment_report.json"
            exp = json.loads(report_path.read_text(encoding="utf-8"))
            contract = json.loads((RUNS / run_id / "preprocess.json").read_text(encoding="utf-8"))
            with st.form("rf_patient_input"):
                st.caption("Saisissez les variables du modèle. Les champs sont des mesures numériques ou des résultats de laboratoire ; ce formulaire ne vérifie pas leur validité clinique.")
                left, right = st.columns(2)
                row = {}
                for idx, name in enumerate(contract["numeric_features"]):
                    with (left if idx % 2 == 0 else right):
                        default = float(contract["means"][name])
                        row[name] = st.number_input(name, value=default, format="%.3f", key=f"rf_{name}")
                for idx, name in enumerate(contract["categorical_features"]):
                    with (left if idx % 2 == 0 else right):
                        options = contract["categories"][name]
                        row[name] = st.selectbox(name, options, key=f"rf_cat_{name}")
                submit_rf = st.form_submit_button("Vérifier le certificat et classer")
            if submit_rf:
                row["round_id"] = round_name
                try:
                    result = service.diagnose(row)
                    if result["anchor_status"] == "anchored":
                        st.success(f"Modèle certifié · hash `{result['record']['model_hash']}` · transaction {result['transaction_id']}")
                        st.write("Classe prédite :", result["record"]["predicted_class"])
                        st.bar_chart(pd.Series(result["probabilities"], name="Probabilité RF"))
                        st.write(result["explanation"])
                        st.code(result["record"]["decision_id"])
                    else:
                        st.error("La décision n'a pas été ancrée. Consultez la file du run avant de présenter le résultat.")
                except (CertificationError, ValueError, OSError) as exc:
                    st.error(str(exc))
        else:
            test_path = ROOT / "data" / "test" / "test.csv"
            data = pd.read_csv(test_path)
            index = st.number_input("Cas de démonstration (index du jeu de test historique)", 0, len(data) - 1, 0)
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
                        st.warning("Diagnostic calculé avec un modèle certifié, mais décision conservée dans la file hors ligne.")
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
