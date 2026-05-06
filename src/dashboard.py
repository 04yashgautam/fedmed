"""
FedMed — Redesigned Streamlit Dashboard
Run: streamlit run dashboard.py
"""

import os
import json
import time
import math
import pandas as pd
import numpy as np
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import io

# ─────────────────────────── Config ───────────────────────────
LOG_PATH = os.path.join(os.path.dirname(__file__), "logs", "training_log.jsonl")
DATA_DIR  = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

DISEASE_COLOR      = {"uti": "#38bdf8", "diabetes": "#a78bfa", "heart": "#f87171"}
DISEASE_COLOR_FILL = {"uti": "rgba(56,189,248,0.08)", "diabetes": "rgba(167,139,250,0.08)", "heart": "rgba(248,113,113,0.08)"}
HOSPITAL_MARKERS = ["circle", "square", "diamond", "star"]
PRIVACY_TARGET   = 8.0          # TARGET_EPSILON from client.py

st.set_page_config(
    page_title="FedMed — Federated Medical AI",
    layout="wide",
    initial_sidebar_state="expanded",
    page_icon="🏥",
)

# ─────────────────────────── Custom CSS ───────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'Space Grotesk', sans-serif;
}

/* Dark clinical theme */
.stApp {
    background: #0a0f1a;
    color: #e2e8f0;
}

[data-testid="stSidebar"] {
    background: #0d1322 !important;
    border-right: 1px solid #1e293b;
}

/* Header strip */
.fedmed-header {
    background: linear-gradient(135deg, #0f172a 0%, #1e1b4b 50%, #0c1a2e 100%);
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 24px 32px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    gap: 20px;
}
.fedmed-title {
    font-size: 2rem;
    font-weight: 700;
    background: linear-gradient(90deg, #38bdf8, #818cf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -0.5px;
}
.fedmed-subtitle {
    color: #64748b;
    font-size: 0.85rem;
    font-family: 'JetBrains Mono', monospace;
    margin-top: 4px;
}

/* KPI cards */
.kpi-grid { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 18px; }
.kpi-card {
    background: #0f1929;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 18px 20px;
    position: relative;
    overflow: hidden;
}
.kpi-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: var(--accent);
}
.kpi-label { color: #64748b; font-size: 0.72rem; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px; }
.kpi-value { font-size: 2rem; font-weight: 700; color: #f1f5f9; font-family: 'JetBrains Mono', monospace; }
.kpi-sub   { color: #475569; font-size: 0.78rem; margin-top: 4px; }

/* Status pills */
.pill { display: inline-block; padding: 3px 10px; border-radius: 20px; font-size: 0.7rem; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; }
.pill-green  { background: #052e16; color: #4ade80; border: 1px solid #166534; }
.pill-yellow { background: #422006; color: #fbbf24; border: 1px solid #92400e; }
.pill-red    { background: #3f0f0f; color: #f87171; border: 1px solid #7f1d1d; }
.pill-blue   { background: #082f49; color: #38bdf8; border: 1px solid #075985; }

/* Section headers */
.section-title {
    font-size: 0.7rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 2px;
    color: #475569;
    margin: 20px 0 10px;
    padding-left: 2px;
    border-left: 3px solid #334155;
    padding-left: 10px;
}

/* Alert box */
.alert-box {
    background: #1a0a0a;
    border: 1px solid #7f1d1d;
    border-left: 3px solid #f87171;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 0.82rem;
    color: #fca5a5;
}
.info-box {
    background: #0a1929;
    border: 1px solid #1e3a5f;
    border-left: 3px solid #38bdf8;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 0.82rem;
    color: #7dd3fc;
}
.warn-box {
    background: #1a1200;
    border: 1px solid #78350f;
    border-left: 3px solid #fbbf24;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 0.82rem;
    color: #fcd34d;
}
.success-box {
    background: #022c1a;
    border: 1px solid #14532d;
    border-left: 3px solid #4ade80;
    border-radius: 8px;
    padding: 12px 16px;
    margin: 8px 0;
    font-size: 0.82rem;
    color: #86efac;
}

/* Table override */
.stDataFrame { border: 1px solid #1e293b !important; border-radius: 8px; }

/* Plotly chart background */
.js-plotly-plot .plotly .bg { fill: transparent !important; }

/* Upload zone */
.upload-zone {
    border: 2px dashed #334155;
    border-radius: 12px;
    padding: 30px;
    text-align: center;
    background: #0d1526;
    transition: border-color 0.2s;
}
.upload-zone:hover { border-color: #38bdf8; }

/* Mono text */
.mono { font-family: 'JetBrains Mono', monospace; font-size: 0.82rem; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────── Data Helpers ───────────────────────────
def load_logs(path: str) -> pd.DataFrame:
    """
    Load training_log.jsonl into a DataFrame.

    BUG FIX: The log writes val_accuracy / val_f1 / train_accuracy / train_f1.
    The original load_logs tried to coerce columns named 'accuracy' and 'f1'
    which don't exist, causing dropna to silently wipe every row and the
    dashboard to show empty charts even after a completed training run.

    Fix: coerce the actual column names, then create unified 'accuracy' and
    'f1' alias columns (preferring validation metrics) so all existing chart
    code continues to work without modification.
    """
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return pd.DataFrame()
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    if not rows:
        return pd.DataFrame()

    df = pd.DataFrame(rows)

    # Coerce all numeric columns that actually exist in the log
    for col in ["round", "train_accuracy", "val_accuracy",
                "train_f1", "val_f1", "epsilon"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows missing the essential index columns
    df = df.dropna(subset=["round", "epsilon"])
    df["round"] = df["round"].astype(int)

    # ── Create unified 'accuracy' and 'f1' alias columns ──────────────────
    # All chart code below references these names; we prefer val metrics.
    if "val_accuracy" in df.columns:
        df["accuracy"] = df["val_accuracy"]
    elif "train_accuracy" in df.columns:
        df["accuracy"] = df["train_accuracy"]
    else:
        df["accuracy"] = np.nan

    if "val_f1" in df.columns:
        df["f1"] = df["val_f1"]
    elif "train_f1" in df.columns:
        df["f1"] = df["train_f1"]
    else:
        df["f1"] = np.nan

    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")
    df["f1"]       = pd.to_numeric(df["f1"],       errors="coerce")

    df["hospital_id"] = df["hospital_id"].astype(str)
    df = df.sort_values(["disease", "hospital_id", "round"])
    return df


def saved_models():
    if not os.path.exists(MODEL_DIR):
        return []
    return [f for f in os.listdir(MODEL_DIR) if f.endswith(".pt")]


def plotly_theme() -> dict:
    return dict(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,25,41,0.6)",
        font=dict(family="Space Grotesk", color="#94a3b8"),
        margin=dict(l=10, r=10, t=30, b=10),
    )


def health_badge(acc: float, f1: float, eps: float) -> str:
    if acc >= 0.80 and f1 >= 0.75 and eps <= PRIVACY_TARGET:
        return '<span class="pill pill-green">Healthy</span>'
    elif acc >= 0.60 or f1 >= 0.55:
        return '<span class="pill pill-yellow">Degraded</span>'
    else:
        return '<span class="pill pill-red">Poor</span>'


# ─────────────────────────── Sidebar ───────────────────────────
with st.sidebar:
    st.markdown('<div style="padding: 10px 0;">', unsafe_allow_html=True)
    st.markdown('<p style="color:#38bdf8;font-weight:700;font-size:1.1rem;letter-spacing:-0.3px;">🏥 FedMed</p>', unsafe_allow_html=True)
    st.markdown('<p class="mono" style="color:#475569;font-size:0.72rem;">Federated Medical AI Platform</p>', unsafe_allow_html=True)
    st.markdown("---")

    log_source = st.radio(
        "Log Source",
        ["Default log path", "Upload custom log"],
        label_visibility="collapsed",
    )

    if log_source == "Upload custom log":
        uploaded_log = st.file_uploader("Upload training_log.jsonl", type=["jsonl", "json"])
        if uploaded_log:
            content = uploaded_log.read().decode("utf-8")
            tmp_path = "/tmp/fedmed_custom_log.jsonl"
            with open(tmp_path, "w") as f:
                f.write(content)
            log_path = tmp_path
            st.success("Custom log loaded")
        else:
            log_path = LOG_PATH
    else:
        log_path = LOG_PATH

    st.markdown("---")
    auto_refresh = st.toggle("Auto-refresh (live training)", value=False)
    refresh_interval = st.slider("Refresh interval (s)", 1, 10, 3, disabled=not auto_refresh)

    st.markdown("---")
    st.markdown('<p class="section-title">Filters</p>', unsafe_allow_html=True)

    df_raw = load_logs(log_path)
    if not df_raw.empty:
        df_raw["hospital_id"] = df_raw["hospital_id"].astype(str).str.strip()
    available_diseases  = sorted(df_raw["disease"].unique().tolist()) if not df_raw.empty else ["uti", "diabetes", "heart"]
    available_hospitals = sorted(df_raw["hospital_id"].unique().tolist()) if not df_raw.empty else []

    sel_diseases  = st.multiselect("Diseases",  available_diseases,  default=available_diseases)
    sel_hospitals = st.multiselect("Hospitals", available_hospitals, default=available_hospitals)

    st.markdown("---")
    st.markdown('<p class="section-title">Privacy Threshold</p>', unsafe_allow_html=True)
    eps_threshold = st.slider("Max ε warning level", 1.0, 10.0, PRIVACY_TARGET, 0.5)

    st.markdown("---")
    st.markdown('<p class="mono" style="color:#334155;font-size:0.68rem;">v2.1 · FedMed Dashboard</p>', unsafe_allow_html=True)


# ─────────────────────────── Load & filter data ───────────────────────────
df_all = load_logs(log_path)

if not df_all.empty:
    df = df_all.copy()
    df["hospital_id"] = df["hospital_id"].astype(str).str.strip()
    if sel_diseases and set(sel_diseases) != set(available_diseases):
        df = df[df["disease"].isin(sel_diseases)]
    if sel_hospitals and set(str(h) for h in sel_hospitals) != set(available_hospitals):
        df = df[df["hospital_id"].isin([str(h).strip() for h in sel_hospitals])]
else:
    df = pd.DataFrame()


# ─────────────────────────── Header ───────────────────────────
st.markdown("""
<div class="fedmed-header">
  <div>
    <div class="fedmed-title">FedMed — Federated Medical AI</div>
    <div class="fedmed-subtitle">differential-privacy · anomaly-filtering · multi-disease · opacus + flower</div>
  </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────── KPI Row ───────────────────────────
if not df.empty:
    last_round  = df["round"].max()
    n_hospitals = df["hospital_id"].nunique()
    n_diseases  = df["disease"].nunique()

    latest_df = df[df["round"] == last_round]
    mean_acc  = latest_df["accuracy"].mean()
    mean_f1   = latest_df["f1"].mean()
    max_eps   = df["epsilon"].max()
    eps_ok    = max_eps <= eps_threshold

    kpis = [
        ("Rounds Completed", str(last_round),    f"{n_hospitals} hospitals · {n_diseases} diseases", "#38bdf8"),
        ("Avg Val Accuracy", f"{mean_acc:.1%}",   f"Latest round — {n_hospitals} clients",           "#4ade80" if mean_acc >= 0.75 else "#fbbf24"),
        ("Avg Val F1 Score", f"{mean_f1:.3f}",    "Weighted macro — latest round",                   "#a78bfa"),
        ("Max ε Spent",      f"{max_eps:.3f}",    f"Target ≤ {eps_threshold:.1f} — {'✓ OK' if eps_ok else '⚠ Over budget'}", "#4ade80" if eps_ok else "#f87171"),
    ]

    cols = st.columns(4)
    for col, (label, value, sub, accent) in zip(cols, kpis):
        with col:
            st.markdown(f"""
            <div class="kpi-card" style="--accent:{accent}">
              <div class="kpi-label">{label}</div>
              <div class="kpi-value">{value}</div>
              <div class="kpi-sub">{sub}</div>
            </div>
            """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="info-box">
      No training data found yet. Run <code>python main.py</code> to start federated training,
      or upload a <code>training_log.jsonl</code> file using the sidebar.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────── Tabs ───────────────────────────
tab_overview, tab_baselines, tab_convergence, tab_privacy, tab_fairness, tab_health, tab_data, tab_models, tab_logs = st.tabs([
    "📊 Overview",
    "🏆 FL Value",
    "📈 Convergence",
    "🔒 Privacy",
    "⚖️ Fairness",
    "🩺 Model Health",
    "📂 Data Explorer",
    "💾 Models",
    "🗂️ Raw Logs",
])


# ══════════════════════════════════════════════════════
# TAB 1 — OVERVIEW
# ══════════════════════════════════════════════════════
with tab_overview:
    if df.empty:
        st.info("Waiting for training data…")
    else:
        # ── Per-disease accuracy sparklines ──
        st.markdown('<p class="section-title">Validation Accuracy Trend by Disease</p>', unsafe_allow_html=True)
        diseases = sorted(df["disease"].unique())
        cols = st.columns(len(diseases))
        for col, disease in zip(cols, diseases):
            with col:
                ddf = df[df["disease"] == disease].copy()
                agg = ddf.groupby("round")[["accuracy", "f1"]].mean().reset_index()
                color = DISEASE_COLOR.get(disease, "#94a3b8")

                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=agg["round"].tolist(), y=agg["accuracy"].tolist(),
                    mode="lines+markers",
                    name="Val Accuracy",
                    line=dict(color=color, width=2.5),
                    marker=dict(size=5),
                    fill="tozeroy",
                    fillcolor=DISEASE_COLOR_FILL.get(disease, "rgba(148,163,184,0.08)"),
                ))
                fig.add_hline(y=0.8, line_dash="dot", line_color="#475569", annotation_text="0.8")
                fig.update_layout(
                    **plotly_theme(),
                    title=dict(text=f"<b>{disease.upper()}</b>", font=dict(color=color, size=13)),
                    height=200,
                    showlegend=False,
                    xaxis=dict(title="Round", showgrid=False, color="#475569"),
                    yaxis=dict(title="Val Acc", range=[0, 1.05], color="#475569", showgrid=True, gridcolor="#1e293b"),
                )
                st.plotly_chart(fig, use_container_width=True, key=f"overview_acc_{disease}")

        # ── Per-hospital latest round summary ──
        st.markdown('<p class="section-title">Hospital Summary — Latest Round</p>', unsafe_allow_html=True)
        latest = df[df["round"] == df["round"].max()].copy()
        latest["Status"]   = latest.apply(lambda r: health_badge(r["accuracy"], r["f1"], r["epsilon"]), axis=1)
        latest["Hospital"] = "H" + latest["hospital_id"]

        display_cols = ["Hospital", "disease", "round", "accuracy", "f1", "epsilon", "Status"]
        display_df = latest[display_cols].rename(columns={
            "disease": "Disease", "round": "Round",
            "accuracy": "Val Acc", "f1": "Val F1", "epsilon": "ε",
        })
        display_df["Val Acc"] = display_df["Val Acc"].map("{:.3f}".format)
        display_df["Val F1"]  = display_df["Val F1"].map("{:.3f}".format)
        display_df["ε"]       = display_df["ε"].map("{:.4f}".format)
        st.markdown(display_df.to_html(escape=False, index=False, classes=""), unsafe_allow_html=True)

        # ── Scatter: Acc vs F1 (bubble=ε) ──
        st.markdown('<p class="section-title">Val Accuracy vs F1 — Bubble Size = ε Spend</p>', unsafe_allow_html=True)
        scatter_df = latest.assign(Hospital="H" + latest["hospital_id"]).copy()
        scatter_df = scatter_df[
            (scatter_df["accuracy"].between(0, 1)) & (scatter_df["f1"].between(0, 1))
        ].reset_index(drop=True)
        if not scatter_df.empty:
            fig_scatter = go.Figure()
            for disease in scatter_df["disease"].unique():
                dset = scatter_df[scatter_df["disease"] == disease].reset_index(drop=True)
                fig_scatter.add_trace(go.Scatter(
                    x=dset["accuracy"].tolist(),
                    y=dset["f1"].tolist(),
                    mode="markers",
                    name=disease.upper(),
                    text=[f"H{h} · ε={e:.3f}" for h, e in zip(dset["hospital_id"], dset["epsilon"])],
                    hovertemplate="%{text}<br>ValAcc=%{x:.3f} F1=%{y:.3f}<extra></extra>",
                    marker=dict(
                        color=DISEASE_COLOR.get(disease, "#94a3b8"),
                        size=[max(8, e * 3) for e in dset["epsilon"].tolist()],
                        opacity=0.85,
                        line=dict(color="#0a0f1a", width=1),
                    ),
                ))
            fig_scatter.update_layout(
                **plotly_theme(), height=350,
                xaxis=dict(range=[-0.05, 1.05], title="Val Accuracy", gridcolor="#1e293b", showgrid=True),
                yaxis=dict(range=[-0.05, 1.05], title="Val F1 Score", gridcolor="#1e293b", showgrid=True),
            )
            st.plotly_chart(fig_scatter, use_container_width=True, key="scatter_acc_f1")


# ══════════════════════════════════════════════════════
# TAB 2 — FL VALUE (BEFORE VS AFTER)
# ══════════════════════════════════════════════════════
with tab_baselines:
    st.markdown('<p class="section-title">Before vs. After: The Value of Federated Learning</p>', unsafe_allow_html=True)
    
    baseline_file = os.path.join(os.path.dirname(__file__), "reports", "baselines.json")
    
    if not os.path.exists(baseline_file):
        st.markdown("""
        <div class="warn-box">
          ⚠️ <b>Baseline data not found.</b> Run <code>python generate_baselines.py</code> to 
          generate Local and Centralized performance metrics for comparison.
        </div>
        """, unsafe_allow_html=True)
    elif df.empty:
        st.info("Waiting for federated training data to compare against baselines...")
    else:
        with open(baseline_file, "r") as f:
            baselines = json.load(f)
            
        st.markdown("""
        <div class="info-box">
          <b>Local Only (Before FL):</b> Hospital trains entirely in isolation on its limited data.<br>
          <b>Federated (After FL):</b> Hospital collaborates via FedMed without sharing data.<br>
          <b>Centralized:</b> The theoretical maximum if all hospitals violated privacy and pooled their data.
        </div>
        """, unsafe_allow_html=True)

        diseases = sorted(df["disease"].unique())
        cols = st.columns(len(diseases))
        
        for col, disease in zip(cols, diseases):
            with col:
                if disease not in baselines:
                    continue
                
                # Get the latest federated accuracies for this disease
                latest_fl = df[(df["disease"] == disease) & (df["round"] == df["round"].max())]
                
                hospitals = sorted(latest_fl["hospital_id"].unique())
                local_accs = [baselines[disease]["local"].get(f"H{h}", 0.0) for h in hospitals]
                fl_accs = [latest_fl[latest_fl["hospital_id"] == h]["accuracy"].values[0] for h in hospitals]
                h_labels = [f"H{h}" for h in hospitals]
                
                centralized_acc = baselines[disease]["centralized"]

                fig = go.Figure()
                
                # 1. Local (Before)
                fig.add_trace(go.Bar(
                    name='Local Only (Before FL)',
                    x=h_labels, y=local_accs,
                    marker_color='#f87171', # Red
                    text=[f"{val:.2f}" for val in local_accs], textposition='auto'
                ))
                
                # 2. Federated (After)
                fig.add_trace(go.Bar(
                    name='Federated (After FL)',
                    x=h_labels, y=fl_accs,
                    marker_color='#38bdf8', # Blue
                    text=[f"{val:.2f}" for val in fl_accs], textposition='auto'
                ))

                # 3. Centralized (Upper Bound Line)
                fig.add_hline(
                    y=centralized_acc, 
                    line_dash="dash", line_color="#4ade80", # Green
                    annotation_text=f"Centralized Upper Bound ({centralized_acc:.2f})",
                    annotation_font_color="#4ade80"
                )

                fig.update_layout(
                    **plotly_theme(),
                    barmode='group',
                    title=dict(text=f"<b>{disease.upper()}</b>", font=dict(color=DISEASE_COLOR.get(disease, "#fff"))),
                    yaxis=dict(title='Validation Accuracy', range=[0, 1.1], gridcolor="#1e293b"),
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig, use_container_width=True, key=f"baseline_{disease}")


# ══════════════════════════════════════════════════════
# TAB 3 — CONVERGENCE
# ══════════════════════════════════════════════════════
with tab_convergence:
    if df.empty:
        st.info("No data yet.")
    else:
        st.markdown('<p class="section-title">Per-Hospital Validation Accuracy Convergence</p>', unsafe_allow_html=True)
        diseases = sorted(df["disease"].unique())

        view = st.radio("View mode", ["Split by disease", "Combined"], horizontal=True, key="conv_view")

        if view == "Split by disease":
            cols = st.columns(len(diseases))
            for col, disease in zip(cols, diseases):
                with col:
                    ddf = df[df["disease"] == disease]
                    fig = go.Figure()
                    for hid in sorted(ddf["hospital_id"].unique()):
                        hdf = ddf[ddf["hospital_id"] == hid].sort_values("round")
                        fig.add_trace(go.Scatter(
                            x=hdf["round"].tolist(), y=hdf["accuracy"].tolist(),
                            mode="lines+markers",
                            name=f"H{hid}",
                            line=dict(width=2),
                            marker=dict(size=5),
                        ))
                    fig.add_hline(y=0.8, line_dash="dot", line_color="#475569")
                    fig.update_layout(**plotly_theme(), height=320,
                                      title=dict(text=f"<b>{disease.upper()}</b>",
                                                 font=dict(color=DISEASE_COLOR.get(disease), size=13)),
                                      xaxis_title="Round", yaxis_title="Val Accuracy",
                                      yaxis=dict(range=[0, 1.05], gridcolor="#1e293b"),
                                      xaxis=dict(showgrid=False),
                                      legend=dict(font=dict(size=10)))
                    st.plotly_chart(fig, use_container_width=True, key=f"conv_{disease}")
        else:
            fig = make_subplots(rows=1, cols=1)
            for disease in diseases:
                ddf = df[df["disease"] == disease]
                agg = ddf.groupby("round")["accuracy"].mean().reset_index()
                fig.add_trace(go.Scatter(
                    x=agg["round"].tolist(), y=agg["accuracy"].tolist(),
                    mode="lines+markers",
                    name=disease.upper(),
                    line=dict(color=DISEASE_COLOR.get(disease), width=2.5),
                ))
            fig.update_layout(**plotly_theme(), height=350,
                              yaxis=dict(range=[0, 1.05], gridcolor="#1e293b", title="Mean Val Accuracy"),
                              xaxis=dict(showgrid=False, title="Round"))
            st.plotly_chart(fig, use_container_width=True, key="conv_combined")

        # ── Train vs Val accuracy ──
        st.markdown('<p class="section-title">Train vs Validation Accuracy (Overfitting Check)</p>', unsafe_allow_html=True)
        if "train_accuracy" in df.columns and "val_accuracy" in df.columns:
            cols2 = st.columns(len(diseases))
            for col, disease in zip(cols2, diseases):
                with col:
                    ddf = df[df["disease"] == disease]
                    agg = ddf.groupby("round")[["train_accuracy", "val_accuracy"]].mean().reset_index()
                    fig_tv = go.Figure()
                    fig_tv.add_trace(go.Scatter(
                        x=agg["round"].tolist(), y=agg["train_accuracy"].tolist(),
                        mode="lines", name="Train", line=dict(color="#64748b", width=2, dash="dot"),
                    ))
                    fig_tv.add_trace(go.Scatter(
                        x=agg["round"].tolist(), y=agg["val_accuracy"].tolist(),
                        mode="lines+markers", name="Val",
                        line=dict(color=DISEASE_COLOR.get(disease, "#94a3b8"), width=2.5),
                    ))
                    fig_tv.update_layout(**plotly_theme(), height=260,
                                         title=dict(text=f"<b>{disease.upper()}</b>",
                                                    font=dict(color=DISEASE_COLOR.get(disease), size=13)),
                                         xaxis_title="Round", yaxis_title="Accuracy",
                                         yaxis=dict(range=[0, 1.05], gridcolor="#1e293b"),
                                         xaxis=dict(showgrid=False),
                                         legend=dict(font=dict(size=9)))
                    st.plotly_chart(fig_tv, use_container_width=True, key=f"trainval_{disease}")
        else:
            st.info("Train/val split columns not found in log — run a fresh training to see this chart.")

        # ── F1 convergence ──
        st.markdown('<p class="section-title">Val F1 Score Convergence</p>', unsafe_allow_html=True)
        cols3 = st.columns(len(diseases))
        for col, disease in zip(cols3, diseases):
            with col:
                ddf = df[df["disease"] == disease]
                fig = go.Figure()
                for hid in sorted(ddf["hospital_id"].unique()):
                    hdf = ddf[ddf["hospital_id"] == hid].sort_values("round")
                    fig.add_trace(go.Scatter(
                        x=hdf["round"].tolist(), y=hdf["f1"].tolist(),
                        mode="lines", name=f"H{hid}", line=dict(width=2),
                    ))
                agg = ddf.groupby("round")["f1"].mean().reset_index()
                fig.add_trace(go.Scatter(
                    x=agg["round"].tolist(), y=agg["f1"].tolist(),
                    mode="lines", name="Mean",
                    line=dict(color=DISEASE_COLOR.get(disease, "#94a3b8"), width=3, dash="dash"),
                ))
                fig.update_layout(**plotly_theme(), height=260,
                                  title=dict(text=f"<b>{disease.upper()}</b>",
                                             font=dict(color=DISEASE_COLOR.get(disease), size=13)),
                                  xaxis_title="Round", yaxis_title="Val F1",
                                  yaxis=dict(range=[0, 1.05], gridcolor="#1e293b"),
                                  xaxis=dict(showgrid=False),
                                  legend=dict(font=dict(size=9)))
                st.plotly_chart(fig, use_container_width=True, key=f"f1_{disease}")

        # ── Convergence velocity ──
        st.markdown('<p class="section-title">Convergence Velocity (Δ Val Accuracy Round-over-Round)</p>', unsafe_allow_html=True)
        velocity_rows = []
        for disease in diseases:
            agg = df[df["disease"] == disease].groupby("round")["accuracy"].mean().reset_index()
            agg["delta"] = agg["accuracy"].diff()
            agg["disease"] = disease
            velocity_rows.append(agg)
        vel_df = pd.concat(velocity_rows, ignore_index=True).dropna(subset=["delta"])
        vel_df["round"] = vel_df["round"].astype(int)

        fig_vel = go.Figure()
        for disease in diseases:
            vd = vel_df[vel_df["disease"] == disease].reset_index(drop=True)
            fig_vel.add_trace(go.Bar(
                x=vd["round"].tolist(),
                y=vd["delta"].tolist(),
                name=disease.upper(),
                marker_color=DISEASE_COLOR.get(disease, "#94a3b8"),
                opacity=0.8,
            ))
        fig_vel.add_hline(y=0, line_color="#475569", line_width=1)
        fig_vel.update_layout(
            **plotly_theme(), height=280, barmode="group",
            xaxis=dict(title="Round", dtick=1, showgrid=False,
                       tickmode="linear", tick0=1),
            yaxis=dict(title="Δ Val Accuracy", gridcolor="#1e293b"),
        )
        st.plotly_chart(fig_vel, use_container_width=True, key="velocity")


# ══════════════════════════════════════════════════════
# TAB 4 — PRIVACY BUDGET
# ══════════════════════════════════════════════════════
with tab_privacy:
    if df.empty:
        st.info("No data yet.")
    else:
        st.markdown('<p class="section-title">Cumulative ε Budget per Hospital</p>', unsafe_allow_html=True)

        max_eps = df["epsilon"].max()
        if max_eps > eps_threshold:
            st.markdown(f"""
            <div class="alert-box">
              ⚠️ One or more hospitals have exceeded the privacy threshold
              (ε = {max_eps:.3f} > target {eps_threshold:.1f}).
              Lower LR, reduce MAX_GRAD_NORM, or reduce rounds.
            </div>
            """, unsafe_allow_html=True)
        else:
            st.markdown(f"""
            <div class="success-box">
              ✓ All hospitals within privacy budget (max ε = {max_eps:.3f} ≤ {eps_threshold:.1f}).
            </div>
            """, unsafe_allow_html=True)

        diseases = sorted(df["disease"].unique())
        cols = st.columns(len(diseases))
        for col, disease in zip(cols, diseases):
            with col:
                ddf = df[df["disease"] == disease]
                fig = go.Figure()
                for hid in sorted(ddf["hospital_id"].unique()):
                    hdf = ddf[ddf["hospital_id"] == hid].sort_values("round")
                    fig.add_trace(go.Scatter(
                        x=hdf["round"].tolist(), y=hdf["epsilon"].tolist(),
                        mode="lines+markers", name=f"H{hid}",
                        line=dict(width=2), marker=dict(size=4),
                    ))
                fig.add_hline(y=eps_threshold, line_color="#f87171",
                              line_dash="dash",
                              annotation_text=f"Target ε={eps_threshold}",
                              annotation_font_color="#f87171")
                fig.update_layout(**plotly_theme(), height=280,
                                  title=dict(text=f"<b>{disease.upper()}</b>",
                                             font=dict(color=DISEASE_COLOR.get(disease), size=13)),
                                  xaxis_title="Round", yaxis_title="ε",
                                  yaxis=dict(gridcolor="#1e293b"),
                                  xaxis=dict(showgrid=False))
                st.plotly_chart(fig, use_container_width=True, key=f"eps_{disease}")

        # ── Privacy-Accuracy tradeoff ──
        st.markdown('<p class="section-title">Privacy–Accuracy Tradeoff</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="info-box">
          Each point = one (hospital, round). Higher ε = more privacy spent.
          Ideal models cluster top-left (high accuracy, low ε).
          Run <code>python privacy_curve.py</code> for a full ε sweep plot.
        </div>
        """, unsafe_allow_html=True)
        tradeoff_df = df[df["accuracy"].between(0, 1)].reset_index(drop=True)
        diseases_t  = sorted(tradeoff_df["disease"].unique())
        fig_tradeoff = make_subplots(
            rows=1, cols=len(diseases_t),
            subplot_titles=[d.upper() for d in diseases_t],
        )
        for i, disease in enumerate(diseases_t, 1):
            dset = tradeoff_df[tradeoff_df["disease"] == disease].reset_index(drop=True)
            for hid in dset["hospital_id"].unique():
                hset = dset[dset["hospital_id"] == hid].reset_index(drop=True)
                fig_tradeoff.add_trace(go.Scatter(
                    x=hset["epsilon"].tolist(),
                    y=hset["accuracy"].tolist(),
                    mode="markers",
                    name=f"H{hid}",
                    showlegend=(i == 1),
                    text=[f"Round {r}" for r in hset["round"].tolist()],
                    hovertemplate=f"H{{hid}} %{{text}}<br>ε=%{{x:.3f}} ValAcc=%{{y:.3f}}<extra></extra>",
                    marker=dict(
                        color=DISEASE_COLOR.get(disease, "#94a3b8"),
                        size=7, opacity=0.75,
                        line=dict(color="#0a0f1a", width=0.5),
                    ),
                ), row=1, col=i)
        fig_tradeoff.update_layout(
            **plotly_theme(), height=300, showlegend=False,
        )
        fig_tradeoff.update_yaxes(range=[-0.05, 1.05], title_text="Val Accuracy", gridcolor="#1e293b")
        fig_tradeoff.update_xaxes(title_text="ε (privacy spend)", showgrid=False)
        st.plotly_chart(fig_tradeoff, use_container_width=True, key="tradeoff")

        # ── ε table ──
        st.markdown('<p class="section-title">Final ε Per Hospital</p>', unsafe_allow_html=True)
        last_round = df["round"].max()
        eps_table  = df[df["round"] == last_round][["hospital_id", "disease", "epsilon"]].copy()
        eps_table["Status"] = eps_table["epsilon"].apply(
            lambda e: "✅ OK" if e <= eps_threshold else "❌ Over"
        )
        eps_table["epsilon"] = eps_table["epsilon"].map("{:.4f}".format)
        eps_table = eps_table.rename(columns={"hospital_id": "Hospital", "disease": "Disease", "epsilon": "ε"})
        st.dataframe(eps_table, use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════
# TAB 5 — FAIRNESS
# ══════════════════════════════════════════════════════
with tab_fairness:
    if df.empty:
        st.info("No data yet.")
    else:
        st.markdown('<p class="section-title">Fairness Heatmap — Val Accuracy by Hospital × Disease</p>', unsafe_allow_html=True)
        st.markdown("""
        <div class="warn-box">
          Fairness check: accuracy should not vary wildly across hospitals for the same disease.
          Large variance = data heterogeneity (IID violation). Run <code>noniid_analysis.py</code>
          to quantify this effect across different Dirichlet α values.
        </div>
        """, unsafe_allow_html=True)

        last_round = df["round"].max()
        latest = df[df["round"] == last_round]

        for metric, label in [("accuracy", "Val Accuracy"), ("f1", "Val F1 Score")]:
            pivot = latest.pivot_table(index="hospital_id", columns="disease", values=metric, aggfunc="mean")
            fig, ax = plt.subplots(figsize=(8, 3.5))
            fig.patch.set_facecolor("#0a0f1a")
            ax.set_facecolor("#0f1929")
            sns.heatmap(
                pivot, annot=True, fmt=".2f",
                cmap="YlGn" if metric == "accuracy" else "PuRd",
                vmin=0.0, vmax=1.0, ax=ax,
                linewidths=0.5, linecolor="#1e293b",
                annot_kws={"size": 12, "weight": "bold"},
                cbar_kws={"shrink": 0.8},
            )
            ax.set_title(f"{label} — Latest Round", color="#e2e8f0", fontsize=12, pad=10)
            ax.set_xlabel("Disease", color="#64748b")
            ax.set_ylabel("Hospital ID", color="#64748b")
            ax.tick_params(colors="#94a3b8")
            plt.setp(ax.get_xticklabels(), color="#94a3b8")
            plt.setp(ax.get_yticklabels(), color="#94a3b8")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close()

        # ── Per-hospital variance ──
        st.markdown('<p class="section-title">Val Accuracy Variance Across Rounds (Stability)</p>', unsafe_allow_html=True)
        var_df = df.groupby(["disease", "hospital_id"])["accuracy"].agg(["mean", "std"]).reset_index()
        var_df.columns = ["Disease", "Hospital", "Mean Val Acc", "Std Dev"]
        var_df["CV"] = (var_df["Std Dev"] / var_df["Mean Val Acc"]).map("{:.3f}".format)
        var_df["Mean Val Acc"] = var_df["Mean Val Acc"].map("{:.3f}".format)
        var_df["Std Dev"]      = var_df["Std Dev"].map("{:.3f}".format)
        st.dataframe(var_df, use_container_width=True, hide_index=True)

        # ── Jitter plot ──
        st.markdown('<p class="section-title">Val Accuracy Distribution (All Rounds)</p>', unsafe_allow_html=True)
        violin_df = df.reset_index(drop=True)
        fig_box = go.Figure()
        for disease in sorted(violin_df["disease"].unique()):
            vals = violin_df[violin_df["disease"] == disease]["accuracy"].tolist()
            fig_box.add_trace(go.Violin(
                y=vals,
                name=disease.upper(),
                box_visible=True,
                meanline_visible=True,
                points="all",
                line_color=DISEASE_COLOR.get(disease, "#94a3b8"),
                fillcolor=DISEASE_COLOR_FILL.get(disease, "rgba(148,163,184,0.2)"),
                opacity=0.8,
                jitter=0.3,
                pointpos=-1.5,
            ))
        fig_box.update_layout(
            **plotly_theme(), height=380, showlegend=True,
            yaxis=dict(range=[-0.05, 1.05], title="Val Accuracy", gridcolor="#1e293b"),
            xaxis=dict(title="Disease"),
        )
        st.plotly_chart(fig_box, use_container_width=True, key="violin")


# ══════════════════════════════════════════════════════
# TAB 6 — MODEL HEALTH
# ══════════════════════════════════════════════════════
with tab_health:
    st.markdown('<p class="section-title">Model Health Diagnostics</p>', unsafe_allow_html=True)

    issues_found = False

    if not df.empty:
        # Check Hospital 0 UTI collapse
        uti_h0 = df[(df["disease"] == "uti") & (df["hospital_id"] == "0")]
        if not uti_h0.empty and uti_h0["accuracy"].mean() < 0.3:
            st.markdown("""
            <div class="alert-box">
              🔴 <b>Critical — Hospital 0 (UTI)</b>: Val accuracy stuck near random chance (~0.2).
              Caused by an extreme Dirichlet split. Hospital 0 received mostly one class.
              <br><br>
              <b>Fix</b>: Increase <code>ALPHA</code> in <code>data_prep.py</code> (e.g. 1.0 or 2.0),
              or apply class-weighted loss. Run <code>noniid_analysis.py</code> to characterise the effect.
            </div>
            """, unsafe_allow_html=True)
            issues_found = True

        # Check epsilon > target
        over_eps = df[df["epsilon"] > eps_threshold]
        if not over_eps.empty:
            st.markdown(f"""
            <div class="warn-box">
              ⚠️ <b>Privacy Budget Exceeded</b>: {over_eps["hospital_id"].nunique()} hospital(s)
              spent more than target ε={eps_threshold:.1f}.
              <br><b>Fix</b>: Reduce <code>TARGET_EPSILON</code>, lower learning rate, or reduce rounds.
            </div>
            """, unsafe_allow_html=True)
            issues_found = True

        # Check non-convergence
        for disease in df["disease"].unique():
            last_r   = df["round"].max()
            late_acc = df[(df["disease"] == disease) & (df["round"] >= max(1, last_r - 2))]["accuracy"].mean()
            if late_acc < 0.6:
                st.markdown(f"""
                <div class="warn-box">
                  ⚠️ <b>{disease.upper()}</b>: Late-round val accuracy ({late_acc:.2f}) still below 0.6.
                  Consider more rounds, higher LR, or improved data distribution.
                </div>
                """, unsafe_allow_html=True)
                issues_found = True

        # BUG FIX: removed hardcoded "No Model Checkpoint Saving" alert.
        # The server.py already saves checkpoints after each aggregation.
        # Instead, show a dynamic check based on what's actually on disk.
        model_files = saved_models()
        if not model_files:
            st.markdown("""
            <div class="warn-box">
              ⚠️ <b>No checkpoints found in models/</b> — training may not have completed yet,
              or the models/ directory is not accessible from this path.
            </div>
            """, unsafe_allow_html=True)
            issues_found = True
        else:
            st.markdown(f"""
            <div class="success-box">
              ✓ {len(model_files)} checkpoint(s) found in <code>models/</code>.
              Run <code>python evaluate.py --all --save-report</code> for full evaluation reports.
            </div>
            """, unsafe_allow_html=True)

        if not issues_found:
            st.markdown("""
            <div class="success-box">✓ No critical issues detected.</div>
            """, unsafe_allow_html=True)

        # ── Per-client health matrix ──
        st.markdown('<p class="section-title">Per-Client Health Matrix</p>', unsafe_allow_html=True)
        last_round = df["round"].max()
        health_rows = []
        for _, row in df[df["round"] == last_round].iterrows():
            acc_ok  = row["accuracy"] >= 0.75
            f1_ok   = row["f1"]       >= 0.65
            eps_ok2 = row["epsilon"]  <= eps_threshold
            issues  = []
            if not acc_ok:  issues.append("Low Val Acc")
            if not f1_ok:   issues.append("Low Val F1")
            if not eps_ok2: issues.append("ε Over")
            status = "🟢 OK" if not issues else ("🟡 Warn" if len(issues) == 1 else "🔴 Poor")
            health_rows.append({
                "Hospital": f"H{row['hospital_id']}",
                "Disease":  row["disease"],
                "Val Acc":  f"{row['accuracy']:.3f}",
                "Val F1":   f"{row['f1']:.3f}",
                "ε":        f"{row['epsilon']:.4f}",
                "Status":   status,
                "Issues":   ", ".join(issues) if issues else "—",
            })
        st.dataframe(pd.DataFrame(health_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No training data found.")

    # ── Architecture summary ──
    st.markdown('<p class="section-title">Model Architecture</p>', unsafe_allow_html=True)
    arch_data = {
        "Disease":       ["UTI", "Diabetes", "Heart"],
        "Input Dim":     [6, 8, 13],
        "Hidden":        ["64→32", "64→32", "64→32"],
        "Classes":       [2, 2, 2],
        "Params (est.)": ["~2.4K", "~2.6K", "~3.0K"],
        "Dropout":       ["0.3", "0.3", "0.3"],
    }
    st.dataframe(pd.DataFrame(arch_data), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════
# TAB 7 — DATA EXPLORER
# ══════════════════════════════════════════════════════
with tab_data:
    st.markdown('<p class="section-title">Upload & Explore Hospital CSV Data</p>', unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
      Upload any <code>hospital_N_DISEASE.csv</code> file generated by <code>data_prep.py</code>
      to inspect label distributions and feature statistics.
    </div>
    """, unsafe_allow_html=True)

    uploaded_csv = st.file_uploader("Upload hospital CSV", type=["csv"], key="data_upload")

    if uploaded_csv:
        csv_df = pd.read_csv(uploaded_csv)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", len(csv_df))
        c2.metric("Features", len(csv_df.columns) - 1)
        c3.metric("Positive labels", int(csv_df["label"].sum()) if "label" in csv_df.columns else "?")
        c4.metric("Negative labels", int((csv_df["label"] == 0).sum()) if "label" in csv_df.columns else "?")

        col_l, col_r = st.columns(2)

        with col_l:
            st.markdown('<p class="section-title">Label Distribution</p>', unsafe_allow_html=True)
            if "label" in csv_df.columns:
                vc = csv_df["label"].value_counts().reset_index()
                vc.columns = ["Label", "Count"]
                fig_pie = px.pie(vc, values="Count", names="Label",
                                 color_discrete_sequence=["#38bdf8", "#f87171"])
                fig_pie.update_layout(**plotly_theme(), height=250)
                st.plotly_chart(fig_pie, use_container_width=True, key="pie_label")

        with col_r:
            st.markdown('<p class="section-title">Feature Statistics</p>', unsafe_allow_html=True)
            desc = csv_df.describe().T[["mean", "std", "min", "max"]].round(3)
            st.dataframe(desc, use_container_width=True)

        st.markdown('<p class="section-title">Feature Distributions</p>', unsafe_allow_html=True)
        feat_cols = [c for c in csv_df.columns if c != "label"]
        fig_hist = make_subplots(rows=1, cols=len(feat_cols), subplot_titles=feat_cols)
        for i, col_name in enumerate(feat_cols, 1):
            if "label" in csv_df.columns:
                for lbl, color in [(0, "#f87171"), (1, "#38bdf8")]:
                    sub = csv_df[csv_df["label"] == lbl][col_name]
                    fig_hist.add_trace(
                        go.Histogram(x=sub, name=f"Label {lbl}", opacity=0.7,
                                     marker_color=color, showlegend=(i == 1)),
                        row=1, col=i,
                    )
            else:
                fig_hist.add_trace(go.Histogram(x=csv_df[col_name], marker_color="#38bdf8"), row=1, col=i)
        fig_hist.update_layout(**plotly_theme(), height=280, barmode="overlay")
        st.plotly_chart(fig_hist, use_container_width=True, key="feat_hist")

        st.markdown('<p class="section-title">Raw Data Preview</p>', unsafe_allow_html=True)
        st.dataframe(csv_df.head(50), use_container_width=True)

    else:
        if os.path.exists(DATA_DIR):
            csvs = [f for f in os.listdir(DATA_DIR) if f.endswith(".csv")]
            if csvs:
                st.markdown('<p class="section-title">Available Data Files</p>', unsafe_allow_html=True)
                for fname in sorted(csvs):
                    fpath = os.path.join(DATA_DIR, fname)
                    size  = os.path.getsize(fpath)
                    rows  = sum(1 for _ in open(fpath)) - 1
                    st.markdown(f'<div class="mono" style="color:#64748b;padding:4px 0;">'
                                f'📄 {fname} &nbsp;·&nbsp; {rows} rows &nbsp;·&nbsp; {size/1024:.1f} KB</div>',
                                unsafe_allow_html=True)
        st.markdown("""
        <div class="upload-zone">
          <p style="color:#475569;margin:0;">Drop a hospital CSV here to explore it →</p>
          <p style="color:#334155;font-size:0.75rem;margin-top:6px;">hospital_N_DISEASE.csv from data/</p>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════
# TAB 8 — MODELS
# ══════════════════════════════════════════════════════
with tab_models:
    st.markdown('<p class="section-title">Saved Models</p>', unsafe_allow_html=True)

    models = saved_models()
    if models:
        st.markdown(f"""
        <div class="success-box">
          ✓ Found {len(models)} saved model checkpoint(s) in <code>models/</code>.
          Run <code>python evaluate.py --all --save-report</code> to generate full evaluation reports.
        </div>
        """, unsafe_allow_html=True)
        for m in models:
            size = os.path.getsize(os.path.join(MODEL_DIR, m)) / 1024
            st.markdown(f'<div class="mono" style="color:#94a3b8;padding:4px 0;">💾 {m} — {size:.1f} KB</div>',
                        unsafe_allow_html=True)
    else:
        st.markdown("""
        <div class="alert-box">
          🔴 <b>No saved models found.</b> Run <code>python main.py</code> first.
          The server saves a checkpoint after every aggregation round automatically.
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<p class="section-title">How to Run Inference</p>', unsafe_allow_html=True)
    st.code("""
# Interactive (prompts for each feature):
python inference.py --disease diabetes

# Pass features directly:
python inference.py --disease diabetes --features 6,148,72,35,0,33.6,0.627,50

# Batch CSV inference:
python inference.py --disease uti --csv data/hospital_0_uti.csv --csv-scaled

# Full evaluation report (all diseases):
python evaluate.py --all --save-report
""", language="bash")

    st.markdown('<p class="section-title">How to Load a Saved Model for Inference</p>', unsafe_allow_html=True)
    st.code("""
import torch
from model import DiagnosticMLP, DISEASE_CONFIG

disease  = "diabetes"
cfg      = DISEASE_CONFIG[disease]
model    = DiagnosticMLP(cfg["input_dim"], cfg["num_classes"])
ckpt     = torch.load("models/global_diabetes_round10.pt", weights_only=False)
model.load_state_dict(ckpt["state_dict"])
model.eval()

import numpy as np
X = torch.tensor(np.array([[...]], dtype=np.float32))   # shape (1, 8)
with torch.no_grad():
    probs = torch.softmax(model(X), dim=1)
    pred  = probs.argmax(dim=1).item()
print(f"Prediction: {pred}, Probabilities: {probs}")
""", language="python")


# ══════════════════════════════════════════════════════
# TAB 9 — RAW LOGS
# ══════════════════════════════════════════════════════
with tab_logs:
    st.markdown('<p class="section-title">Raw Training Log</p>', unsafe_allow_html=True)

    if not df_all.empty:
        col1, col2, col3 = st.columns(3)
        with col1:
            f_disease  = st.multiselect("Disease",  sorted(df_all["disease"].unique()), key="log_dis")
        with col2:
            f_hospital = st.multiselect("Hospital", sorted(df_all["hospital_id"].unique()), key="log_hosp")
        with col3:
            f_round    = st.slider("Round range",
                                   int(df_all["round"].min()), int(df_all["round"].max()),
                                   (int(df_all["round"].min()), int(df_all["round"].max())),
                                   key="log_round")

        filtered = df_all.copy()
        if f_disease:  filtered = filtered[filtered["disease"].isin(f_disease)]
        if f_hospital: filtered = filtered[filtered["hospital_id"].isin(f_hospital)]
        filtered = filtered[(filtered["round"] >= f_round[0]) & (filtered["round"] <= f_round[1])]

        # Show only the meaningful columns
        show_cols = [c for c in ["round", "hospital_id", "disease",
                                  "train_accuracy", "val_accuracy",
                                  "train_f1", "val_f1", "epsilon", "timestamp"]
                     if c in filtered.columns]
        st.caption(f"Showing {len(filtered)} / {len(df_all)} rows")
        st.dataframe(filtered[show_cols].sort_values(["round", "hospital_id"]),
                     use_container_width=True, hide_index=True)

        csv_bytes = filtered.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download filtered log as CSV",
            data=csv_bytes,
            file_name="fedmed_filtered_log.csv",
            mime="text/csv",
        )
    else:
        st.info("No log data found.")


# ─────────────────────────── Auto-refresh ───────────────────────────
if auto_refresh:
    time.sleep(refresh_interval)
    st.rerun()