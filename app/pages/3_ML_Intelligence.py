"""Module 3: Machine Learning Intelligence — Clustering, Classification, and SHAP."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_DIR = ROOT / "app"
for p in (str(ROOT), str(APP_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from components.hero_3d import render_3d_ml_latent_hero
from components.ui import (
    cached_classification,
    cached_clustering,
    cached_global_shap,
    cached_master_routes,
    render_kpi_row,
    render_page_header,
    style_plotly,
)
from src.clustering import assign_dbscan_nearest_core, load_clustering_models
from src.config import CLUSTER_METADATA, FEATURE_LABELS, MODEL_FEATURES, PALETTE
from src.data_loader import load_kmeans_metrics
from src.explainability import explain_single_route_shap

df = cached_master_routes()
clust = cached_clustering()
clf_eval = cached_classification()

if df.empty or not clust:
    render_page_header(
        "ML Intelligence",
        "K-Means & DBSCAN schedule clustering, Random Forest vs XGBoost evaluation, and SHAP explainability.",
    )
    st.error("ML datasets or model artifacts unavailable.")
    st.stop()

xgb_acc = 0.0
if clf_eval and not clf_eval["comparison_df"].empty:
    xgb_rows = clf_eval["comparison_df"].loc[clf_eval["comparison_df"]["Model"] == "XGBoost", "Accuracy"]
    if not xgb_rows.empty:
        xgb_acc = float(xgb_rows.values[0])

render_3d_ml_latent_hero(
    clust_data=clust["data"],
    Xs=clust["Xs"],
    xgb_acc=xgb_acc,
    noise_count=int(clust["dbscan_info"]["n_noise"]),
)

tab_km, tab_db, tab_clf, tab_shap = st.tabs(
    ["K-Means Clustering", "DBSCAN & Comparison", "Classification Models", "SHAP Explainability"]
)

# =====================================================================
# TAB 1: K-MEANS CLUSTERING
# =====================================================================
with tab_km:
    ks = clust["kmeans_scores"]
    pca_var = clust["pca_explained_variance"]
    render_kpi_row(
        [
            {"label": "Clusters (K)", "value": str(ks["n_clusters"]), "meta": "Selected by max silhouette"},
            {"label": "Silhouette Score", "value": f"{ks['silhouette']:.3f}", "meta": "Standardized 9-feature space"},
            {"label": "Davies-Bouldin", "value": f"{ks['davies_bouldin']:.3f}", "meta": "Lower indicates tighter separation"},
            {"label": "Calinski-Harabasz", "value": f"{ks['calinski_harabasz']:.1f}", "meta": f"PCA 2D var: {sum(pca_var)*100:.1f}%"},
        ]
    )

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    cdata = clust["data"]
    color_map = {meta["name"]: meta["color"] for meta in CLUSTER_METADATA.values()}

    c1, c2 = st.columns([1.3, 1.0])
    with c1:
        fig_pca = px.scatter(
            cdata,
            x="pca_1",
            y="pca_2",
            color="kmeans_label",
            color_discrete_map=color_map,
            hover_data=["route_id", "route_short_name", "trip_count", "median_headway_min", "median_trip_duration_min"],
            opacity=0.68,
            title=f"K-Means Clusters in 2D PCA Space ({pca_var[0]*100:.1f}% + {pca_var[1]*100:.1f}% variance)",
            labels={"pca_1": "Principal Component 1", "pca_2": "Principal Component 2", "kmeans_label": ""},
        )
        fig_pca.update_traces(marker=dict(size=5.5))
        st.plotly_chart(style_plotly(fig_pca, height=360), use_container_width=True)

    with c2:
        km_metrics = load_kmeans_metrics()
        if not km_metrics.empty:
            km_sorted = km_metrics.sort_values("k")
            fig_k = px.line(
                km_sorted,
                x="k",
                y="silhouette",
                markers=True,
                title="K-Selection Silhouette Curve",
                labels={"k": "Number of Clusters (k)", "silhouette": "Silhouette Score"},
                color_discrete_sequence=[PALETTE["accent"]],
            )
            st.plotly_chart(style_plotly(fig_k, height=360, show_legend=False), use_container_width=True)

    st.markdown('<div class="rr-section-label">Cluster Characteristics (Medians & Centroids)</div>', unsafe_allow_html=True)
    summary_df = clust["cluster_summary"].copy()
    summary_df = summary_df.rename(
        columns={
            "kmeans_cluster": "Cluster",
            "kmeans_label": "Schedule Label",
            "route_count": "Routes",
            **FEATURE_LABELS,
        }
    )
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    with st.expander("K-Means Cluster Centroids (Inverse-Transformed Original Units)"):
        st.dataframe(clust["centroids"], use_container_width=True, hide_index=True)

# =====================================================================
# TAB 2: DBSCAN & COMPARISON
# =====================================================================
with tab_db:
    db_info = clust["dbscan_info"]
    sil_txt = f"{db_info['silhouette_non_noise']:.3f}" if pd.notna(db_info["silhouette_non_noise"]) else "N/A"
    render_kpi_row(
        [
            {"label": "Density Clusters", "value": str(db_info["n_clusters"]), "meta": f"eps={db_info['eps']}, min_samples={db_info['min_samples']}"},
            {"label": "Noise / Outliers", "value": f"{db_info['n_noise']} routes", "meta": f"{db_info['noise_pct']:.2f}% of network", "tone": "warn"},
            {"label": "Core Points", "value": f"{db_info['core_points']:,}", "meta": "Used for nearest-core assignment"},
            {"label": "Non-Noise Silhouette", "value": sil_txt, "meta": "Evaluated excluding label -1"},
        ]
    )

    st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

    cdata = clust["data"]
    db_colors = {"Density Cluster 0": PALETTE["accent"], "Density Cluster 1": PALETTE["teal"], "Noise / Outlier (-1)": PALETTE["amber"]}
    d1, d2 = st.columns([1.25, 1.0])
    with d1:
        fig_db = px.scatter(
            cdata,
            x="pca_1",
            y="pca_2",
            color="dbscan_label",
            color_discrete_map=db_colors,
            hover_data=["route_id", "route_short_name", "trip_count", "median_headway_min"],
            opacity=0.72,
            title="DBSCAN Density Clusters & Outliers in PCA Space",
            labels={"pca_1": "Principal Component 1", "pca_2": "Principal Component 2", "dbscan_label": ""},
        )
        fig_db.update_traces(marker=dict(size=5.5))
        st.plotly_chart(style_plotly(fig_db, height=360), use_container_width=True)

    with d2:
        st.markdown("**K-Means vs DBSCAN Cross-Tabulation**")
        st.dataframe(clust["crosstab"], use_container_width=True)

        noise_routes = cdata[cdata["dbscan_cluster"] == -1][
            ["route_id", "route_short_name", "trip_count", "median_trip_duration_min", "median_trip_distance_km", "median_headway_min"]
        ].head(12)
        st.markdown("**Sample DBSCAN Noise / Outlier Routes (-1)**")
        st.dataframe(noise_routes, use_container_width=True, hide_index=True)

    with st.expander("Nearest-Core-Point Assignment for Unseen Routes (DBSCAN Limitation Handler)"):
        st.caption(
            "Standard DBSCAN does not implement predict() for new points. RouteRanker assigns unseen or simulated feature "
            "vectors to the cluster of their nearest core point if Euclidean distance in standardized space <= eps (1.8); otherwise -1."
        )
        models = load_clustering_models()
        test_rid = st.selectbox(
            "Test Nearest-Core Assignment on Route",
            cdata["route_id"].tolist(),
            key="db_test_route",
        )
        t_row = df[df["route_id"] == test_rid][MODEL_FEATURES].fillna(df[MODEL_FEATURES].median())
        t_xs = models["scaler"].transform(t_row)
        assigned, dists = assign_dbscan_nearest_core(models["dbscan"], clust["Xs"], t_xs)
        st.write(
            f"Route `{test_rid}` -> Assigned DBSCAN Label: **{int(assigned[0])}** "
            f"(nearest core distance: `{dists[0]:.3f}`, threshold `eps = {db_info['eps']}`)."
        )

# =====================================================================
# TAB 3: CLASSIFICATION (RF vs XGBoost)
# =====================================================================
with tab_clf:
    if not clf_eval or clf_eval["comparison_df"].empty:
        st.warning("Classification evaluation unavailable.")
    else:
        comp_df = clf_eval["comparison_df"]
        best_row = comp_df.sort_values("Weighted F1", ascending=False).iloc[0]
        rf_acc = comp_df.loc[comp_df["Model"] == "Random Forest", "Accuracy"].values[0]
        xgb_acc = comp_df.loc[comp_df["Model"] == "XGBoost", "Accuracy"].values[0]

        render_kpi_row(
            [
                {"label": "Best Classifier", "value": str(best_row["Model"]), "meta": f"Weighted F1 {best_row['Weighted F1']:.3f}"},
                {"label": "Random Forest Acc.", "value": f"{rf_acc*100:.2f}%", "meta": f"n={clf_eval['split_sizes']['test']} held-out routes"},
                {"label": "XGBoost Acc.", "value": f"{xgb_acc*100:.2f}%", "meta": f"Train split n={clf_eval['split_sizes']['train']}"},
                {"label": "Target Provenance", "value": "K-Means Proxy", "meta": "Reproduces schedule clusters", "tone": "warn"},
            ]
        )

        st.markdown("<div style='height:0.75rem'></div>", unsafe_allow_html=True)

        m_left, m_right = st.columns([1.05, 1.15])
        with m_left:
            melted = comp_df.melt(
                id_vars="Model",
                value_vars=["Accuracy", "Weighted Precision", "Weighted Recall", "Weighted F1"],
                var_name="Metric",
                value_name="Score",
            )
            fig_cmp = px.bar(
                melted,
                x="Metric",
                y="Score",
                color="Model",
                barmode="group",
                color_discrete_map={"Random Forest": "#64748B", "XGBoost": PALETTE["accent"]},
                title="Model Evaluation Comparison (Held-Out Test Split)",
            )
            fig_cmp.update_yaxes(range=[0.90, 1.005])
            st.plotly_chart(style_plotly(fig_cmp, height=330), use_container_width=True)

        with m_right:
            st.dataframe(
                comp_df.style.format(
                    {
                        "Accuracy": "{:.4f}",
                        "Weighted Precision": "{:.4f}",
                        "Weighted Recall": "{:.4f}",
                        "Weighted F1": "{:.4f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
            st.caption(
                "Methodological Note: Classification targets are K-Means cluster labels (0, 1, 2). "
                "High accuracy demonstrates faithful reproduction of cluster boundaries on unseen routes, "
                "not validation against external passenger performance data."
            )

        # Confusion matrices side by side
        cm1, cm2 = st.columns(2)
        class_names = [f"C{c}: {clf_eval['class_names'][c].split()[0]}" for c in clf_eval["classes"]]

        for col, mname in [(cm1, "Random Forest"), (cm2, "XGBoost")]:
            if mname in clf_eval["models"]:
                m_res = clf_eval["models"][mname]
                with col:
                    fig_cm = px.imshow(
                        m_res["confusion_matrix"],
                        x=class_names,
                        y=class_names,
                        text_auto=True,
                        color_continuous_scale=["#F8FAFC", "#BFDBFE", "#1D4ED8"],
                        title=f"{mname} Confusion Matrix",
                        labels=dict(x="Predicted", y="Actual Cluster"),
                    )
                    fig_cm.update_coloraxes(showscale=False)
                    st.plotly_chart(style_plotly(fig_cm, height=300, show_legend=False), use_container_width=True)
                    with st.expander(f"{mname} Per-Class Classification Report"):
                        st.dataframe(
                            m_res["report_df"].style.format(
                                {"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"}
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )

# =====================================================================
# TAB 4: EXPLAINABLE AI (SHAP)
# =====================================================================
with tab_shap:
    s1, s2 = st.columns([1.0, 1.6])
    with s1:
        shap_model = st.selectbox("Explainability Model", ["XGBoost", "Random Forest"], key="shap_mod")
    shap_res = cached_global_shap(shap_model)

    if not shap_res:
        st.warning("Unable to initialize SHAP TreeExplainer.")
    else:
        with s2:
            target_cls = st.selectbox(
                "Summary Plot Target Cluster",
                shap_res["classes"],
                format_func=lambda c: f"Cluster {c}: {CLUSTER_METADATA.get(c, {}).get('name', c)}",
            )

        g1, g2 = st.columns(2)
        with g1:
            imp_df = shap_res["importance_df"].sort_values("mean_abs_shap", ascending=True)
            fig_imp = go.Figure(
                go.Bar(
                    x=imp_df["mean_abs_shap"],
                    y=imp_df["label"],
                    orientation="h",
                    marker_color=PALETTE["accent"],
                )
            )
            fig_imp.update_layout(title=f"Global Mean |SHAP| Importance ({shap_model})")
            fig_imp.update_xaxes(title_text="Mean |SHAP value| across all classes")
            st.plotly_chart(style_plotly(fig_imp, height=360, show_legend=False), use_container_width=True)

        with g2:
            # Interactive Plotly SHAP Beeswarm / Summary for selected target cluster
            mat = shap_res["per_class_matrices"][target_cls]
            X_s = shap_res["X_sample"]
            top_feats = shap_res["importance_df"]["feature"].tolist()[::-1]

            fig_bee = go.Figure()
            rng = np.random.default_rng(42)
            for idx, feat in enumerate(top_feats):
                f_idx = MODEL_FEATURES.index(feat)
                vals = mat[:, f_idx]
                f_raw = X_s[feat].to_numpy(dtype=float)
                f_norm = (f_raw - np.nanmin(f_raw)) / (np.nanmax(f_raw) - np.nanmin(f_raw) + 1e-9)
                jitter = rng.uniform(-0.22, 0.22, size=len(vals))
                fig_bee.add_trace(
                    go.Scatter(
                        x=vals,
                        y=np.full(len(vals), idx) + jitter,
                        mode="markers",
                        marker=dict(
                            size=4.5,
                            color=f_norm,
                            colorscale=[[0.0, "#64748B"], [0.5, "#60A5FA"], [1.0, "#1D4ED8"]],
                            opacity=0.72,
                            showscale=(idx == len(top_feats) - 1),
                            colorbar=dict(title="Feature Value", tickvals=[0, 1], ticktext=["Low", "High"], thickness=10),
                        ),
                        text=[f"{FEATURE_LABELS[feat]}: {v:.2f}<br>SHAP: {sv:+.3f}" for v, sv in zip(f_raw, vals)],
                        hoverinfo="text",
                        showlegend=False,
                    )
                )
            fig_bee.update_yaxes(
                tickvals=list(range(len(top_feats))),
                ticktext=[FEATURE_LABELS[f] for f in top_feats],
            )
            fig_bee.add_vline(x=0, line_width=1, line_color="#CBD5E1")
            fig_bee.update_layout(title=f"SHAP Summary Distribution (Cluster {target_cls}, n=250)")
            fig_bee.update_xaxes(title_text="SHAP impact on prediction")
            st.plotly_chart(style_plotly(fig_bee, height=360, show_legend=False), use_container_width=True)

        st.markdown('<div class="rr-section-label">Individual Route Local Explanation</div>', unsafe_allow_html=True)
        route_labels = df.set_index("route_id")["display_name"].to_dict()
        sel_rid = st.selectbox(
            "Inspect Route SHAP Breakdown",
            df["route_id"].tolist(),
            format_func=lambda r: f"{route_labels.get(r, r)} ({r})",
            key="shap_single_rid",
        )
        one_row = df[df["route_id"] == sel_rid].iloc[[0]]
        local = explain_single_route_shap(one_row, fill_medians=df[MODEL_FEATURES].median(), model_choice=shap_model)
        if local:
            lc = local["contributions"].sort_values("shap_value", ascending=True)
            l_colors = [PALETTE["accent"] if v >= 0 else "#64748B" for v in lc["shap_value"]]
            fig_loc = go.Figure(
                go.Bar(
                    x=lc["shap_value"],
                    y=[f"{lbl} = {val:.2f}" for lbl, val in zip(lc["label"], lc["value"])],
                    orientation="h",
                    marker_color=l_colors,
                )
            )
            fig_loc.update_layout(
                title=f"Why {sel_rid} -> Cluster {local['predicted_cluster']} ({CLUSTER_METADATA[local['predicted_cluster']]['name']}, {local['confidence']*100:.1f}% conf.)"
            )
            fig_loc.update_xaxes(title_text="Feature contribution (SHAP value)")
            st.plotly_chart(style_plotly(fig_loc, height=310, show_legend=False), use_container_width=True)
