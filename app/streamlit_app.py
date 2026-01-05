import os
import json
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px

st.set_page_config(page_title="DG Marketing Decision Science", layout="wide")

st.title("Dollar General — Marketing Decision Science Dashboard")
st.caption("Executive decision support: ROI (incrementality proxy) + personalization response by segment.")

metrics_path = os.path.join("data","outputs","training_metrics.json")
inc_path = os.path.join("data","outputs","incrementality_campaign_summary.csv")
scored_path = os.path.join("data","outputs","scored_sample.csv")
campaigns_path = os.path.join("data","raw","campaigns.csv")

col1, col2, col3 = st.columns(3)

if os.path.exists(metrics_path):
    with open(metrics_path, "r", encoding="utf-8") as f:
        m = json.load(f)
    col1.metric("Model", m.get("model_name","-"))
    col2.metric("Test AUC", f"{m.get('test_auc',0):.3f}")
    col3.metric("Rows", f"{m.get('rows_features',0):,}")
else:
    st.info("Run `python scripts/train_models.py` to generate model metrics.")

st.divider()

tabs = st.tabs(["Executive KPI View", "Campaign ROI Proxy", "Personalization & Segments", "Model Explainability"])

# --- Executive KPI View ---
with tabs[0]:
    st.subheader("Executive KPI Snapshot")
    if os.path.exists(inc_path):
        inc = pd.read_csv(inc_path)
        if not inc.empty:
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Campaigns Scored", f"{len(inc):,}")
            k2.metric("Median ROI (GP/$) Proxy", f"{np.nanmedian(inc['roi_gp_proxy']):.2f}")
            k3.metric("Top Category (by ROI)", inc.sort_values("roi_gp_proxy", ascending=False).iloc[0]["category"])
            k4.metric("Total Incremental GP Proxy", f"${inc['incremental_gp_total_proxy'].sum():,.0f}")

            st.dataframe(inc.head(25), use_container_width=True)
        else:
            st.warning("Incrementality output is empty. Run `python scripts/incrementality_report.py`.")
    else:
        st.info("Run `python scripts/incrementality_report.py` to populate ROI proxy metrics.")

# --- Campaign ROI Proxy ---
with tabs[1]:
    st.subheader("Campaign ROI Proxy (Incremental GP per $ Spend)")
    if os.path.exists(inc_path):
        inc = pd.read_csv(inc_path)
        if not inc.empty:
            fig = px.scatter(
                inc,
                x="media_spend",
                y="incremental_gp_total_proxy",
                size="treated_customers",
                color="category",
                hover_data=["campaign_code","channel","mechanic","discount_depth","roi_gp_proxy"],
                title="Incrementality Proxy: Spend vs Incremental GP (bubble size = treated customers)"
            )
            st.plotly_chart(fig, use_container_width=True)

            top = inc.sort_values("roi_gp_proxy", ascending=False).head(10)
            st.markdown("**Top 10 campaigns by ROI (proxy)**")
            st.dataframe(top, use_container_width=True)
        else:
            st.warning("Incrementality output is empty.")
    else:
        st.info("Run `python scripts/incrementality_report.py` first.")

# --- Personalization & Segments ---
with tabs[2]:
    st.subheader("Which segments respond to which offers?")
    if os.path.exists(scored_path):
        df = pd.read_csv(scored_path)
        # lightweight response proxy: top propensity decile
        df["propensity_decile"] = pd.qcut(df["propensity_score"].rank(method="first"), 10, labels=False) + 1
        seg = df.groupby(["segment","category"]).agg(
            rows=("customer_id","count"),
            avg_propensity=("propensity_score","mean"),
            top_decile_share=("propensity_decile", lambda x: (x==10).mean())
        ).reset_index()

        fig = px.imshow(
            seg.pivot(index="segment", columns="category", values="avg_propensity"),
            aspect="auto",
            title="Average Propensity by Segment x Category"
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Targeting shortlist** (segments x categories with high propensity)")
        shortlist = seg.sort_values(["avg_propensity","top_decile_share"], ascending=False).head(20)
        st.dataframe(shortlist, use_container_width=True)

        if "uplift_score" in df.columns:
            st.markdown("**Uplift proxy** (two-model): higher means better incremental targeting impact")
            upl = df.groupby(["segment","category"]).agg(
                avg_uplift=("uplift_score","mean"),
                p90_uplift=("uplift_score", lambda x: np.quantile(x, 0.9))
            ).reset_index().sort_values("avg_uplift", ascending=False)
            st.dataframe(upl.head(20), use_container_width=True)
    else:
        st.info("Run `python scripts/train_models.py` to generate scored_sample.csv")

# --- Model Explainability ---
with tabs[3]:
    st.subheader("Explainability (Feature Importance)")
    fi_path = os.path.join("data","outputs","feature_importance.csv")
    if os.path.exists(fi_path):
        fi = pd.read_csv(fi_path).head(25)
        fig = px.bar(fi.sort_values("importance", ascending=True), x="importance", y="feature", orientation="h",
                     title="Top Drivers of Campaign Response")
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(fi, use_container_width=True)
    else:
        st.info("Feature importance not found. If you installed LightGBM/XGBoost, rerun training.")

st.divider()
st.caption("Built for an executive-ready Decision Science repo: dashboards + scalable ETL + ML + practical incrementality.")
