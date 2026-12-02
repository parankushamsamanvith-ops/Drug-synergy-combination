"""
SynRes-AI: Drug Resistance Signature Synergy Predictor
Streamlit Dashboard Connected to Real Benchmark Models (OncologyScreen & O'Neil)
with Multi-Model Benchmarks, Chemical Structure Baseline, and Interactive Plotly Charts.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.inference import get_predictor

predictor = get_predictor()

st.set_page_config(
    page_title="SynRes-AI | Real Benchmark Synergy Explorer",
    page_icon="⚗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------- SIDEBAR CONTROLS -----------------
st.sidebar.header("⚙️ Combination Setup")

dataset_choice = st.sidebar.selectbox(
    "1. Benchmark Dataset",
    options=["OncologyScreen (1,160 Assays)", "O'Neil (2,714 Assays)"],
    index=0,
)
ds_name = "OncologyScreen" if "Oncology" in dataset_choice else "Oneil"

cell_options = predictor.get_cell_line_options()
cell_label_map = {opt["label"]: opt["id"] for opt in cell_options}
selected_cell_label = st.sidebar.selectbox(
    "2. Target Cell Line (Multi-Omics)",
    options=list(cell_label_map.keys()),
    index=0,
)
selected_cell = cell_label_map[selected_cell_label]

drugs_info = predictor.get_supported_drugs()
drug_names = [d["name"] for d in drugs_info]
default_a_idx = drug_names.index("Bortezomib") if "Bortezomib" in drug_names else 0
default_b_idx = drug_names.index("Dasatinib") if "Dasatinib" in drug_names else (1 if len(drug_names) > 1 else 0)

selected_drug_a = st.sidebar.selectbox("3. Primary Drug (Drug A)", drug_names, index=default_a_idx)
selected_drug_b = st.sidebar.selectbox("4. Partner Drug (Drug B)", drug_names, index=default_b_idx)

feature_choice = st.sidebar.radio(
    "5. Feature Space Representation",
    options=[
        "DRS (Resistance-Informed)",
        "Structure (Chemical Substructure)",
        "DS (Conventional Treated/Untreated)",
    ],
    index=0,
    help="DRS contrasts resistant vs sensitive cell lines; DS uses treated vs untreated; Structure uses ESPF chemical embeddings.",
)
if "DRS" in feature_choice:
    feat_key = "DRS"
elif "Structure" in feature_choice:
    feat_key = "Structure"
else:
    feat_key = "DS"

real_models = list(predictor.real_models.keys())
st.sidebar.caption(f"🟢 Active Models Loaded: {len(real_models)} ({', '.join(real_models[:3])}...)")
st.sidebar.caption("Benchmark Data: DrugComb / PRISM / GDSC / DepMap")

# ----------------- LIVE ML INFERENCE -----------------
result = predictor.predict(
    drug_a=selected_drug_a,
    drug_b=selected_drug_b,
    cell_line=selected_cell,
    dataset=ds_name,
    feature_type=feat_key,
)

pred_score = result["predicted_score"]
is_synergistic = result["is_synergistic"]
classification = result["classification"]
conf_int = result["confidence_interval"]
metrics = result["model_metrics"]
mechanism = result["mechanism"]

# ----------------- MAIN INTERFACE -----------------
st.title("⚗️ SynRes-AI: Real Benchmark Drug Synergy Explorer")
st.markdown(
    f"Live XGBoost inference on **{ds_name}** screening assays using **{feat_key}** features "
    f"and **985-cell multi-omics** representations."
)

col1, col2, col3, col4 = st.columns([2, 1, 1, 1])

with col1:
    st.subheader("Predicted Synergy (S-Score)")
    delta_str = f"{classification} (95% CI: [{conf_int[0]}, {conf_int[1]}])"
    st.metric(
        label=f"{selected_drug_a} + {selected_drug_b} ({selected_cell})",
        value=f"{pred_score:.2f}",
        delta=delta_str,
        delta_color="normal" if is_synergistic else "off",
    )

with col2:
    st.subheader("Pearson r")
    st.metric(label="5-Fold CV", value=f"{metrics['pearson_r']:.3f}")

with col3:
    st.subheader("ROC AUC")
    st.metric(label="Synergy > 10", value=f"{metrics['auc']:.3f}")

with col4:
    st.subheader("RMSE")
    st.metric(label="5-Fold CV", value=f"{metrics['rmse']:.2f}")

st.info(f"🧬 **Biological Mechanism & Uncertainty**: {mechanism}")
st.markdown("---")

# ----------------- ANALYTICS TABS -----------------
tab1, tab2, tab3 = st.tabs([
    "🏆 Candidate Drug Screening",
    "📊 Multi-Model & Base Paper Comparison",
    "🧬 Interpretability & Symmetry Check",
])

with tab1:
    st.subheader(f"Live Partner Drug Screening for {selected_drug_a} in {selected_cell} ({feat_key})")
    screen_rows = predictor.screen_partners(
        drug_a=selected_drug_a,
        cell_line=selected_cell,
        dataset=ds_name,
        feature_type=feat_key,
    )
    df_screen = pd.DataFrame([
        {
            "Partner Drug": r["partner"],
            "Synergy Score": r["predicted_score"],
            "CI_Low": r["confidence_interval"][0],
            "CI_High": r["confidence_interval"][1],
            "Classification": r["classification"],
            "95% CI": f"[{r['confidence_interval'][0]}, {r['confidence_interval'][1]}]",
        }
        for r in screen_rows
    ])
    df_screen.index = df_screen.index + 1

    fig_screen = px.bar(
        df_screen.sort_values("Synergy Score", ascending=True),
        x="Synergy Score",
        y="Partner Drug",
        color="Classification",
        orientation="h",
        color_discrete_map={
            "Highly Synergistic": "#10b981",
            "Moderately Synergistic": "#3b82f6",
            "Additive / Non-Synergistic": "#f59e0b",
        },
        title=f"Ranked Partner Combinations for {selected_drug_a} ({ds_name} · {feat_key})",
    )
    fig_screen.add_vline(x=10.0, line_dash="dash", line_color="#10b981", annotation_text="Synergy Threshold (S=10)")
    fig_screen.update_layout(height=480, margin=dict(l=20, r=20, t=45, b=20))
    st.plotly_chart(fig_screen, use_container_width=True)

    st.dataframe(
        df_screen[["Partner Drug", "Synergy Score", "Classification", "95% CI"]],
        use_container_width=True,
    )

with tab2:
    st.subheader("Milestone-1 Multi-Model Evaluation: LASSO vs. Random Forest vs. AdaBoost vs. XGBoost")
    bench_summary = predictor.get_benchmark_summary()
    ds_bench = bench_summary.get(ds_name, {})
    models_dict = ds_bench.get("models", {})

    rows = []
    for model_name in ["LASSO", "Random Forest", "AdaBoost", "XGBoost"]:
        for f_mode in ["DRS", "Structure", "DS"]:
            s = models_dict.get(model_name, {}).get(f_mode)
            if s:
                rows.append({
                    "Model": model_name,
                    "Feature Space": f_mode,
                    "Samples": s["samples"],
                    "RMSE": round(s["RMSE"], 2),
                    "Pearson r": round(s["Pearson_r"], 3),
                    "Spearman rho": round(s["Spearman_rho"], 3),
                    "ROC AUC": round(s["AUC"], 3),
                })

    if rows:
        df_bench = pd.DataFrame(rows)
        c_left, c_right = st.columns(2)

        with c_left:
            fig_r = px.bar(
                df_bench,
                x="Model",
                y="Pearson r",
                color="Feature Space",
                barmode="group",
                text="Pearson r",
                color_discrete_map={"DRS": "#3b82f6", "Structure": "#10b981", "DS": "#f59e0b"},
                title=f"Pearson Correlation (r) Across Models ({ds_name})",
            )
            fig_r.update_layout(yaxis_range=[0, 1.0], height=380)
            st.plotly_chart(fig_r, use_container_width=True)

        with c_right:
            fig_auc = px.bar(
                df_bench,
                x="Model",
                y="ROC AUC",
                color="Feature Space",
                barmode="group",
                text="ROC AUC",
                color_discrete_map={"DRS": "#3b82f6", "Structure": "#10b981", "DS": "#f59e0b"},
                title=f"Synergy Classification ROC AUC ({ds_name})",
            )
            fig_auc.update_layout(yaxis_range=[0.4, 1.0], height=380)
            st.plotly_chart(fig_auc, use_container_width=True)

        st.dataframe(df_bench, use_container_width=True, hide_index=True)

    st.markdown("#### Base Paper (Frontiers in Pharmacology, 2025) vs. SynRes-AI Deployed System")
    comparison_df = pd.DataFrame([
        {
            "System": "Base Paper (SynergyX + DRS)",
            "Features": "Full DRS + Cell Graph",
            "Pearson r": "0.78 – 0.80",
            "Conventional DS r": "0.15 – 0.28",
            "Deployment": "Offline Research Scripts",
        },
        {
            "System": "SynRes-AI (XGBoost + DRS, OncologyScreen)",
            "Features": "165-dim DRS + 64-dim Multi-Omics",
            "Pearson r": f"{bench_summary['OncologyScreen']['DRS']['Pearson_r']:.3f}",
            "Conventional DS r": f"{bench_summary['OncologyScreen']['DS']['Pearson_r']:.3f}",
            "Deployment": "FastAPI + Streamlit + Docker",
        },
        {
            "System": "SynRes-AI (XGBoost + DRS, O'Neil)",
            "Features": "165-dim DRS + 64-dim Multi-Omics",
            "Pearson r": f"{bench_summary['Oneil']['DRS']['Pearson_r']:.3f}",
            "Conventional DS r": f"{bench_summary['Oneil']['DS']['Pearson_r']:.3f}",
            "Deployment": "FastAPI + Streamlit + Docker",
        },
    ])
    st.dataframe(comparison_df, use_container_width=True, hide_index=True)

with tab3:
    st.subheader("Beyond Base Paper: Fusion Interpretability & Order-Invariance Check")
    imp_dict = ds_bench.get("feature_group_importance", {})
    if imp_dict:
        df_imp = pd.DataFrame([
            {"Fusion Component": k, "Importance (%)": v}
            for k, v in imp_dict.items()
        ]).sort_values("Importance (%)", ascending=True)
        fig_imp = px.bar(
            df_imp,
            x="Importance (%)",
            y="Fusion Component",
            orientation="h",
            text="Importance (%)",
            color="Importance (%)",
            color_continuous_scale="Blues",
            title=f"XGBoost + DRS Feature Group Contribution ({ds_name})",
        )
        fig_imp.update_layout(height=340, coloraxis_showscale=False)
        st.plotly_chart(fig_imp, use_container_width=True)

    st.markdown("#### Live Order-Invariance Verification: `predict(A, B) == predict(B, A)`")
    rev_result = predictor.predict(
        drug_a=selected_drug_b,
        drug_b=selected_drug_a,
        cell_line=selected_cell,
        dataset=ds_name,
        feature_type=feat_key,
    )
    c1, c2, c3 = st.columns(3)
    c1.metric(f"Forward: {selected_drug_a} + {selected_drug_b}", f"{pred_score:.2f}")
    c2.metric(f"Reversed: {selected_drug_b} + {selected_drug_a}", f"{rev_result['predicted_score']:.2f}")
    delta_sym = abs(pred_score - rev_result["predicted_score"])
    c3.metric("Symmetry Error |Δ|", f"{delta_sym:.4f}")
    if delta_sym == 0:
        st.success("Exact order-invariance verified via symmetric pairwise fusion: [vA+vB, vA*vB, |vA-vB|, cell_vec].")
