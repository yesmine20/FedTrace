"""Interface d'audit FedTrace (version complète) : streamlit run app_pro.py

Utilise uniquement l'API de AuditService déjà employée par app.py :
verify_chain(), audit_overview(), certify(), diagnose(), provenance_for_decision(), backend.
"""
from __future__ import annotations

import io
import json
from pathlib import Path

import pandas as pd
import streamlit as st

from anchoring.fake_registry import RegistryUnavailable
from verification.service import AuditService, CertificationError

ROOT = Path(__file__).resolve().parent
RUNS = ROOT / "offchain" / "runs"
REGISTRIES = ROOT / "ledger" / "runs"

SEUIL_6 = 0.212      # classe majoritaire du test (docs/evaluation.md)
SEUIL_NORMAL = 0.95  # seuil "Normal contre maladie"

st.set_page_config(page_title="FedTrace | Plateforme d’audit", page_icon="🔎", layout="wide", initial_sidebar_state="expanded")

# Identité visuelle FedTrace — couche de présentation uniquement.
st.markdown("""
<style>
:root { --ft-navy:#10243a; --ft-blue:#2563eb; --ft-cyan:#0891b2; --ft-bg:#f4f7fb; }
.stApp { background: var(--ft-bg); }
[data-testid="stHeader"] { background: rgba(244,247,251,.92); }
.block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1500px; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#10243a 0%,#173b5b 100%); }
[data-testid="stSidebar"] * { color: #edf5ff !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color:#c8d8e8 !important; }
[data-testid="stSidebar"] hr { border-color:rgba(255,255,255,.18); }
[data-testid="stMetric"] { background:#ffffff; border:1px solid #e4eaf2; padding:16px 18px; border-radius:14px; box-shadow:0 3px 12px rgba(16,36,58,.045); }
[data-testid="stMetricLabel"] { color:#64748b; font-weight:600; }
[data-testid="stMetricValue"] { color:#10243a; font-weight:750; }
.stTabs [data-baseweb="tab-list"] { gap:8px; border-bottom:1px solid #dbe4ef; }
.stTabs [data-baseweb="tab"] { background:#eaf0f7; border-radius:9px 9px 0 0; padding:10px 15px; color:#334155; }
.stTabs [aria-selected="true"] { background:#ffffff !important; color:#1d4ed8 !important; border-top:3px solid #2563eb; }
[data-testid="stDataFrame"] { border:1px solid #e4eaf2; border-radius:12px; overflow:hidden; }
[data-testid="stAlert"] { border-radius:12px; }
.stButton > button, .stDownloadButton > button { border-radius:9px; font-weight:650; }
.stButton > button[kind="primary"] { background:linear-gradient(90deg,#2563eb,#0891b2); border:0; }
.ft-hero { background:linear-gradient(115deg,#10243a 0%,#17466a 62%,#087e91 100%); padding:25px 28px; border-radius:18px; color:white; margin:0 0 20px 0; box-shadow:0 8px 24px rgba(16,36,58,.12); }
.ft-hero h1 { color:white; margin:0; font-size:2rem; letter-spacing:-.03em; }
.ft-hero p { color:#d8e8f7; margin:.35rem 0 0 0; font-size:1rem; }
.ft-kicker { color:#a9d9ed; text-transform:uppercase; font-size:.72rem; letter-spacing:.14em; font-weight:800; margin-bottom:8px; }
.ft-section-note { color:#64748b; font-size:.9rem; }
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------- utilitaires
def short(value, n: int = 10) -> str:
    value = str(value or "")
    return value if len(value) <= n + 5 else f"{value[:n]}…{value[-4:]}"


def discarded_ids(model: dict) -> list[str]:
    out = []
    for x in model.get("discarded", []) or []:
        out.append(x.get("clinic_id", "?") if isinstance(x, dict) else str(x))
    return out


def is_anchored_run(name: str) -> bool:
    if (REGISTRIES / f"{name}.jsonl").is_file():
        return True
    meta_path = RUNS / name / "run_meta.json"
    if meta_path.is_file():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return meta.get("anchor_backend") == "fabric"
    return False


def read_meta(run_id: str) -> dict:
    path = RUNS / run_id / "run_meta.json"
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
    return {}


def open_run(run_id: str):
    """Retourne (service, verification, overview). Peut lever RegistryUnavailable/ValueError/OSError."""
    ledger_path = REGISTRIES / f"{run_id}.jsonl"
    service = AuditService(run_id, ledger_path if ledger_path.is_file() else None)
    verification = service.verify_chain()
    overview = service.audit_overview()
    return service, verification, overview


def clinic_status(model: dict, clinic_id: str, contributed: bool) -> str:
    if clinic_id in discarded_ids(model):
        return "⛔ écartée"
    if clinic_id in (model.get("retained") or []):
        return "✅ retenue"
    return "— absente" if not contributed else "❔ inconnue"


def metrics_frame(models: list[dict]) -> pd.DataFrame:
    rows = []
    for m in models:
        met = m.get("metrics") or {}
        rows.append({
            "round": m["round_id"],
            "accuracy_6": met.get("accuracy_6"),
            "accuracy_normal": met.get("accuracy_normal"),
        })
    return pd.DataFrame(rows).set_index("round") if rows else pd.DataFrame()


def provenance_dot(models: list[dict], contributions: list[dict],
                   upto_round: str | None = None, decision: dict | None = None) -> str:
    """Graphe Graphviz : [décision] -> modèle -> modèle parent ... -> round 0, avec les cliniques."""
    by_round = {m["round_id"]: m for m in models}
    if not by_round:
        return "digraph G {}"
    current = upto_round if upto_round in by_round else sorted(by_round)[-1]
    contrib_by_round: dict[str, list[dict]] = {}
    for c in contributions:
        contrib_by_round.setdefault(c["round_id"], []).append(c)

    lines = ["digraph G {", "rankdir=TB;", 'node [shape=box, style="rounded,filled", fontname="Helvetica"];']
    if decision:
        did = str(decision.get("decision_id", "decision"))
        label = f"🩺 Décision\\n{short(did, 8)}\\n{decision.get('predicted_class', '')}"
        label = label.replace('"', "'")
        lines.append(f'"decision" [label="{label}", fillcolor="#fff3cd"];')
        lines.append(f'"decision" -> "{current}" [label="produit par"];')

    seen = set()
    while current and current in by_round and current not in seen:
        seen.add(current)
        m = by_round[current]
        label = f"{current}\\n{m.get('strategy', '')}\\n{short(m.get('model_hash'), 8)}"
        lines.append(f'"{current}" [label="{label}", fillcolor="#cfe2ff"];')
        for c in sorted(contrib_by_round.get(current, []), key=lambda x: x["clinic_id"]):
            status = clinic_status(m, c["clinic_id"], True)
            color = "#f8d7da" if status.startswith("⛔") else "#d4edda"
            node = f"{current}:{c['clinic_id']}"
            lab = f"{status}\\n{c['clinic_id']}\\nn={c.get('n_samples', '?')}"
            lines.append(f'"{node}" [label="{lab}", fillcolor="{color}", shape=note];')
            lines.append(f'"{current}" -> "{node}" [style=dashed, arrowhead=none];')
        parent = m.get("parent_round_id") or ""
        if parent and parent in by_round:
            lines.append(f'"{current}" -> "{parent}" [label="parent"];')
        current = parent
    lines.append("}")
    return "\n".join(lines)


# --------------------------------------------------------------------- en-tête
st.markdown("""
<div class="ft-hero">
  <div class="ft-kicker">Federated learning · Trust · Traceability</div>
  <h1>🔎 FedTrace</h1>
  <p>Plateforme de certification des modèles, de vérification d’intégrité et d’audit de provenance fédérée.</p>
</div>
""", unsafe_allow_html=True)

run_ids = sorted((d.name for d in RUNS.iterdir() if d.is_dir()), reverse=True) if RUNS.exists() else []
available = [name for name in run_ids if is_anchored_run(name)]
if not available:
    st.info("Aucun run ancré. Initialisez les clés puis lancez `python -m federation.server`.")
    st.stop()

with st.sidebar:
    st.markdown("## 🔎 FedTrace")
    st.caption("CONSOLE DE GOUVERNANCE & D’AUDIT")
    st.divider()
    st.header("Espace de travail")
    st.caption("Sélectionnez une exécution pour explorer ses preuves.")
    run_id = st.selectbox("Run à auditer", available)
    if st.button("🔄 Actualiser les données", use_container_width=True):
        st.rerun()
    meta = read_meta(run_id)
    if meta:
        st.caption("Métadonnées du run")
        st.json(meta, expanded=False)
    st.divider()
    st.divider()
    st.caption("SEUILS DE RÉFÉRENCE · docs/evaluation.md")
    st.write(f"• accuracy_6 > **{SEUIL_6}**")
    st.write(f"• accuracy_normal ≥ **{SEUIL_NORMAL}**")

if meta.get("anchor_mode") == "models_only":
    st.warning("Mode de comparaison « modèles seuls » : les contributions ne sont pas ancrées ; "
               "la provenance clinique est donc incomplète.")
if meta.get("anchor_backend") == "fabric":
    st.info(f"Backend du run : Hyperledger Fabric ({meta.get('fabric_url', 'http://localhost:3001')})")

try:
    service, verification, overview = open_run(run_id)
except (RegistryUnavailable, ValueError, OSError) as exc:
    st.error(f"❌ Impossible de lire le registre : {exc}")
    st.stop()

if verification:
    st.success(f"✅ Registre valide ({service.backend}) · {overview['tx_count']} transactions")
else:
    st.error(f"🚨 Registre invalide au bloc {verification.bad_block_index} : {verification.reason}")
    st.stop()

models = overview["models"]
contributions = overview["contributions"]
decisions = overview["decisions"]
model_tx = overview.get("model_tx", {})
contrib_tx = overview.get("contrib_tx", {})

st.markdown("### Vue d’ensemble")
st.markdown('<div class="ft-section-note">Indicateurs calculés à partir du registre vérifié du run sélectionné.</div>', unsafe_allow_html=True)
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Modèles certifiés", len(models))
k2.metric("Contributions", len(contributions))
k3.metric("Décisions", len(decisions))
k4.metric("Transactions", overview["tx_count"])
k5.metric("État", "✅ Valide")

tab_dash, tab_rounds, tab_prov, tab_diag, tab_integrity, tab_compare = st.tabs(
    ["📊 Vue d’ensemble", "🧱 Fédération & rounds", "🌳 Provenance", "🩺 Certification & diagnostic", "🛡️ Intégrité", "⚖️ Comparaison"]
)

# ------------------------------------------------------------ tableau de bord
with tab_dash:
    mf = metrics_frame(models)
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Accuracy 6 classes par round")
        if not mf.empty and mf["accuracy_6"].notna().any():
            d = mf[["accuracy_6"]].copy()
            d[f"seuil ({SEUIL_6})"] = SEUIL_6
            st.line_chart(d)
        else:
            st.info("Pas de métriques disponibles.")
    with c2:
        st.subheader("Normal contre maladie par round")
        if not mf.empty and mf["accuracy_normal"].notna().any():
            d = mf[["accuracy_normal"]].copy()
            d[f"seuil ({SEUIL_NORMAL})"] = SEUIL_NORMAL
            st.line_chart(d)
        else:
            st.info("Pas de métriques disponibles.")

    st.subheader("Cliniques par round : retenue ou écartée")
    clinics = sorted({c["clinic_id"] for c in contributions} |
                     {cid for m in models for cid in (m.get("retained") or []) + discarded_ids(m)})
    contributed = {(c["round_id"], c["clinic_id"]) for c in contributions}
    if clinics:
        matrix = pd.DataFrame(
            {cid: {m["round_id"]: clinic_status(m, cid, (m["round_id"], cid) in contributed) for m in models}
             for cid in clinics}
        )
        matrix.index.name = "Round"
        st.dataframe(matrix, use_container_width=True)
        total_discarded = sum(len(discarded_ids(m)) for m in models)
        if total_discarded:
            st.warning(f"⛔ {total_discarded} contribution(s) écartée(s) au total : voir l'onglet Rounds pour le motif.")
        else:
            st.caption("Aucune contribution écartée dans ce run.")
    else:
        st.info("Aucune contribution ancrée.")

    st.subheader("Volume déclaré par clinique et par round")
    if contributions:
        vol = pd.DataFrame(contributions).pivot_table(
            index="round_id", columns="clinic_id", values="n_samples", aggfunc="sum")
        st.bar_chart(vol)

    st.download_button(
        "⬇️ Télécharger le rapport d'audit (JSON)",
        data=json.dumps({"run_id": run_id, "backend": service.backend, "overview": overview},
                        indent=2, ensure_ascii=False, default=str),
        file_name=f"audit_{run_id}.json", mime="application/json")

# --------------------------------------------------------------------- rounds
with tab_rounds:
    st.subheader("Modèles globaux ancrés")
    st.caption("Historique des modèles agrégés, des stratégies appliquées et des décisions de conservation des contributions.")
    rows = [{
        "Round": m["round_id"], "Stratégie": m["strategy"],
        "Paramètres": str(m.get("strategy_params", {})),
        "Empreinte modèle": m["model_hash"],
        "Parent": m.get("parent_round_id") or "—",
        "Retenues": ", ".join(m.get("retained") or []),
        "Écartées": ", ".join(discarded_ids(m)) or "—",
        "Accuracy 6": (m.get("metrics") or {}).get("accuracy_6"),
        "Accuracy normal": (m.get("metrics") or {}).get("accuracy_normal"),
        "Transaction": model_tx.get(m["round_id"], "—"),
    } for m in models]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    excluded = [(m["round_id"], x) for m in models for x in (m.get("discarded") or []) if isinstance(x, dict)]
    if excluded:
        st.subheader("⛔ Preuve d'exclusion")
        st.dataframe(pd.DataFrame([{"Round": r, "Clinique": x.get("clinic_id"), "Motif": x.get("reason")}
                                   for r, x in excluded]), use_container_width=True, hide_index=True)

    st.subheader("Contributions ancrées (avant agrégation)")
    st.caption("Chaque empreinte permet de contrôler l’intégrité de la mise à jour clinique sans publier les poids ni les données patients.")
    st.dataframe(pd.DataFrame([{
        "Round": r["round_id"], "Clinique": r["clinic_id"],
        "Échantillons déclarés": r["n_samples"], "Empreinte update": r["update_hash"],
        "Modèle parent": r["base_model_hash"],
        "Confidentialité": str(r.get("privacy", {"mechanism": "non précisée"})),
        "Signataire": r["signer"], "Transaction": contrib_tx.get(r["contribution_id"], "—"),
    } for r in contributions]), use_container_width=True, hide_index=True)

# ----------------------------------------------------------------- provenance
with tab_prov:
    st.subheader("Arbre de provenance d'un modèle")
    st.caption("Du modèle choisi jusqu'au round 0, avec les cliniques de chaque round "
               "(✅ retenue, ⛔ écartée). Ne nécessite pas de décision.")
    round_ids = [m["round_id"] for m in models]
    chosen = st.selectbox("Modèle de départ", round_ids, index=len(round_ids) - 1, key="prov_round")
    st.graphviz_chart(provenance_dot(models, contributions, upto_round=chosen), use_container_width=True)
    depth = 1
    by_round = {m["round_id"]: m for m in models}
    cur = by_round.get(chosen)
    while cur and cur.get("parent_round_id") in by_round:
        depth += 1
        cur = by_round[cur["parent_round_id"]]
    st.caption(f"Profondeur de la chaîne : {depth} modèle(s) jusqu'à la racine.")

# ----------------------------------------------------------------- diagnostic
with tab_diag:
    st.subheader("Porte de certification")
    st.caption("Le diagnostic est autorisé uniquement après vérification de l’empreinte du modèle dans le registre.")
    uploaded = st.file_uploader("Vérifier un fichier de modèle .npz", type=["npz"])
    if uploaded is not None and st.button("Vérifier l'empreinte dans le registre"):
        import numpy as np
        try:
            with np.load(io.BytesIO(uploaded.getvalue())) as params_file:
                candidate = {"W": params_file["W"].astype(np.float64),
                             "b": params_file["b"].astype(np.float64)}
            certificate = service.certify(candidate)
            st.success(f"✅ Modèle certifié : {certificate['round_id']} · {certificate['model_hash']}")
        except CertificationError as exc:
            st.error(f"⛔ Diagnostic refusé : {exc}")
        except (KeyError, ValueError, OSError) as exc:
            st.error(f"Fichier illisible : {exc}")

    st.divider()
    st.subheader("Diagnostic avec un modèle certifié")
    rounds = [r["round_id"] for r in models if (RUNS / run_id / r["round_id"] / "global_model.npz").is_file()]
    test_path = ROOT / "data" / "test" / "test.csv"
    if not rounds:
        st.warning("Aucun modèle certifié avec son fichier hors chaîne disponible.")
    elif not test_path.is_file():
        st.warning("data/test/test.csv introuvable.")
    else:
        round_name = st.selectbox("Modèle certifié", rounds, index=len(rounds) - 1, key="diagnosis_round")
        data = pd.read_csv(test_path)
        index = st.number_input("Cas de démonstration (index du jeu de test)", 0, len(data) - 1, 0)
        st.caption("Les identifiants, le groupe source et le diagnostic réel ne sont pas affichés ni ancrés.")
        if st.button("Vérifier le modèle et produire le diagnostic"):
            row = data.iloc[int(index)].to_dict()
            row["round_id"] = round_name
            try:
                result = service.diagnose(row)
                if result["anchor_status"] == "anchored":
                    st.success(f"✅ Modèle certifié · transaction {result['transaction_id']}")
                    a, b = st.columns(2)
                    a.metric("Classe prédite", result["record"]["predicted_class"])
                    b.metric("Probabilité", f"{result['record']['probability']:.1%}")
                    st.write(result["explanation"])
                    st.code(result["record"]["decision_id"])
                    st.info("Décision ancrée. Rechargez la page (🔄 Actualiser) puis ouvrez l'onglet Intégrité.")
                elif result["anchor_status"] == "failed":
                    st.error("La décision n'a pas pu être ancrée. Consultez la file du run avant de poursuivre.")
                else:
                    st.warning("Diagnostic calculé avec un modèle certifié, mais décision conservée dans la file "
                               "hors ligne. Rejouez `python -m anchoring.replay --run-id "
                               f"{run_id} --retry-failed` après rétablissement du registre.")
            except (CertificationError, ValueError, OSError) as exc:
                st.error(f"⛔ {exc}")

# ------------------------------------------------------------------ intégrité
with tab_integrity:
    st.subheader("Vérifier une décision et remonter sa provenance")
    st.caption("Contrôle des artefacts hors chaîne et remontée de la chaîne de confiance jusqu’aux contributions des cliniques.")
    if not decisions:
        st.info("Aucune décision n'a encore été ancrée pour ce run. "
                "Produisez-en une dans l'onglet Diagnostic.")
    else:
        decision_id = st.selectbox("Décision", [r["decision_id"] for r in decisions])
        if st.button("Vérifier la décision et remonter la provenance"):
            try:
                report = service.provenance_for_decision(decision_id)
                status = report["explanation_check"]
                if report["artifacts_valid"]:
                    st.success("✅ CONFORME : les poids de tous les rounds et l'explication correspondent au registre.")
                else:
                    st.error("🚨 FALSIFIÉ ou incomplet : au moins un artefact ne correspond pas au registre.")
                st.write("**Explication :**", "✅ conforme" if status["valid"] else f"🚨 {status['reason']}")

                decision = report["decision"]
                target = next((m["round_id"] for m in models if m["model_hash"] == decision.get("model_hash")), None)
                st.graphviz_chart(provenance_dot(models, contributions, upto_round=target, decision=decision),
                                  use_container_width=True)
                with st.expander("Enregistrement de la décision"):
                    st.json(decision)
                for level in report["provenance"]["rounds"]:
                    model = level["model"]
                    ok = level["artifact_check"]["valid"]
                    icon = "✅" if ok else "🚨"
                    with st.expander(f"{icon} {model['round_id']} · {model['strategy']} · {short(model['model_hash'], 16)}"):
                        st.write("Poids :", "conformes" if ok else level["artifact_check"]["reason"])
                        st.write("Cliniques contributrices et empreintes")
                        st.json(level["contributions"])
                        st.write("Retenues :", model["retained"])
                        st.write("Écartées :", model["discarded"])
            except (KeyError, RegistryUnavailable, ValueError, OSError) as exc:
                st.error(str(exc))

# ------------------------------------------------------------ comparer 2 runs
with tab_compare:
    st.subheader("Comparer deux exécutions")
    st.caption("Comparez notamment FedAvg et l’agrégation robuste. Interprétez les écarts uniquement si les paramètres expérimentaux sont comparables.")
    if len(available) < 2:
        st.info("Il faut au moins deux runs ancrés pour comparer.")
    else:
        ca, cb = st.columns(2)
        run_a = ca.selectbox("Run A", available, index=0, key="cmp_a")
        run_b = cb.selectbox("Run B", available, index=1, key="cmp_b")
        loaded = {}
        for label, rid in (("A", run_a), ("B", run_b)):
            try:
                _, ver, ov = open_run(rid)
                loaded[label] = (rid, ver, ov)
            except (RegistryUnavailable, ValueError, OSError) as exc:
                st.error(f"Run {label} illisible : {exc}")
        if len(loaded) == 2:
            summary = []
            for label, (rid, ver, ov) in loaded.items():
                last = ov["models"][-1] if ov["models"] else {}
                met = last.get("metrics") or {}
                summary.append({
                    "Run": f"{label} · {rid}",
                    "Registre": "✅ valide" if ver else "🚨 invalide",
                    "Stratégie": last.get("strategy", "—"),
                    "Rounds": len(ov["models"]),
                    "Contributions": len(ov["contributions"]),
                    "Écartées (total)": sum(len(discarded_ids(m)) for m in ov["models"]),
                    "Accuracy 6 (final)": met.get("accuracy_6"),
                    "Accuracy normal (final)": met.get("accuracy_normal"),
                })
            st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)

            ma = metrics_frame(loaded["A"][2]["models"])
            mb = metrics_frame(loaded["B"][2]["models"])
            for metric, title in (("accuracy_normal", "Normal contre maladie"), ("accuracy_6", "Accuracy 6 classes")):
                if metric in ma and metric in mb:
                    joined = pd.concat([ma[metric].rename(f"A · {run_a[-12:]}"),
                                        mb[metric].rename(f"B · {run_b[-12:]}")], axis=1)
                    st.write(f"**{title}**")
                    st.line_chart(joined)

            for label, (rid, _, ov) in loaded.items():
                excl = [(m["round_id"], c) for m in ov["models"] for c in discarded_ids(m)]
                st.write(f"**Run {label}** : " + (", ".join(f"{r}→{c}" for r, c in excl) if excl
                                                   else "aucune clinique écartée"))

if service.backend == "fabric":
    st.caption("Prototype pédagogique connecté à Hyperledger Fabric (API locale).")
else:
    st.caption("Prototype pédagogique local. Le registre JSONL n'est pas une blockchain déployée "
               "ni une preuve hospitalière certifiée.")
