"""
app.py
IoT-ML-Cloud Production Intelligence Dashboard
================================================
A Streamlit application implementing the three-layer IoT-ML-Cloud framework
for real-time multiphase flow monitoring, anomaly detection, and regulatory
verification as described in the thesis methodology (Chapter 3).

Run: streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import time
import json
from pathlib import Path
from collections import deque

# Local modules
from data_processor import load_all_channels, get_active_data, get_feature_matrix
from ml_models import ProductionModels, train_all_models
from simulator import (
    SensorSimulator, learn_profile, FAULT_TYPES, FAULT_INFO,
)

# ═══════════════════════════════════════════════════════════
#  PAGE CONFIG
# ═══════════════════════════════════════════════════════════
st.set_page_config(
    page_title="IoT-ML-Cloud Production Intelligence",
    page_icon="🛢️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ═══════════════════════════════════════════════════════════
#  CUSTOM CSS
# ═══════════════════════════════════════════════════════════
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Source+Sans+3:wght@300;400;600;700&family=DM+Mono:wght@400;500&display=swap');
    .stApp { font-family: 'Source Sans 3', sans-serif; }
    .metric-card {
        background: white; border: 1px solid #e2e8f0; border-radius: 10px;
        padding: 14px 16px; box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    .metric-label {
        font-size: 10px; font-family: 'DM Mono', monospace; color: #64748b;
        letter-spacing: 0.08em; text-transform: uppercase; margin-bottom: 4px;
    }
    .metric-value { font-size: 26px; font-weight: 700; }
    .tier-badge {
        display: inline-block; padding: 2px 8px; border-radius: 4px;
        font-size: 10px; font-weight: 700; font-family: 'DM Mono', monospace;
    }
    .alert-row {
        display: flex; align-items: center; gap: 8px; padding: 5px 0;
        border-bottom: 1px solid #f1f5f9; font-family: 'DM Mono', monospace; font-size: 11px;
    }
    div[data-testid="stSidebar"] { background: #f8fafc; }
    .stTabs [data-baseweb="tab-list"] { gap: 2px; }
    .stTabs [data-baseweb="tab"] {
        font-family: 'DM Mono', monospace; font-size: 12px; font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════
#  STATE INITIALIZATION
# ═══════════════════════════════════════════════════════════
EXCEL_PATH = "WORK-IoT-PTF-Updated.xlsx"

if "channels" not in st.session_state:
    st.session_state.channels = None
    st.session_state.models = {}
    st.session_state.profiles = {}
    st.session_state.simulators = {}
    st.session_state.stream_data = {}
    st.session_state.alerts = []
    st.session_state.audit_log = []
    st.session_state.running = False


def load_data_and_train():
    """Load Excel data, preprocess, train all ML models."""
    with st.spinner("Loading NNPCL field data and training ML models..."):
        channels = load_all_channels(EXCEL_PATH)
        st.session_state.channels = channels

        # Learn profiles for simulator
        for name, df in channels.items():
            st.session_state.profiles[name] = learn_profile(df)

        # Train models
        st.session_state.models = train_all_models(channels, save_dir="models")

        # Init simulators
        for name in channels:
            profile = st.session_state.profiles[name]
            st.session_state.simulators[name] = SensorSimulator(profile, name)
            st.session_state.stream_data[name] = deque(maxlen=150)

        st.session_state.alerts = []
        st.session_state.audit_log = []


# ═══════════════════════════════════════════════════════════
#  SIDEBAR
# ═══════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 🛢️ IoT-ML-Cloud")
    st.markdown("**Production Intelligence**")
    st.markdown("---")

    # Data loading
    uploaded = st.file_uploader("Upload NNPCL Excel Workbook", type=["xlsx"])
    if uploaded:
        with open(EXCEL_PATH, "wb") as f:
            f.write(uploaded.read())

    if st.button("🚀 Load Data & Train Models", type="primary", use_container_width=True):
        if Path(EXCEL_PATH).exists():
            load_data_and_train()
            st.success("Models trained successfully!")
        else:
            st.error("Please upload the Excel file first.")

    st.markdown("---")

    if st.session_state.channels:
        channel_names = list(st.session_state.channels.keys())
        selected_channel = st.selectbox("Select Production Channel", channel_names)

        st.markdown("---")
        st.markdown("### ⚙️ Simulation Controls")
        sim_speed = st.slider("Stream Speed (seconds)", 0.5, 5.0, 1.5, 0.5)
        sensitivity = st.slider("Detection Sensitivity (σ)", 1.0, 4.0, 2.5, 0.1)
        n_steps = st.number_input("Steps per run", 1, 100, 20)

        st.markdown("---")
        st.markdown("### ⚡ Fault Injection")
        fault_type = st.selectbox(
            "Scenario",
            FAULT_TYPES,
            format_func=lambda x: f"{FAULT_INFO[x]['icon']} {FAULT_INFO[x]['label']}",
        )
        if fault_type:
            info = FAULT_INFO[fault_type]
            st.caption(info["desc"])

        col1, col2 = st.columns(2)
        with col1:
            inject_btn = st.button("⚡ Inject", use_container_width=True)
        with col2:
            clear_btn = st.button("🧹 Clear", use_container_width=True)

        if inject_btn and selected_channel in st.session_state.simulators:
            st.session_state.simulators[selected_channel].inject_fault(fault_type)
            st.toast(f"Injected: {FAULT_INFO[fault_type]['label']}", icon="⚡")

        if clear_btn and selected_channel in st.session_state.simulators:
            st.session_state.simulators[selected_channel].clear_fault()

        st.markdown("---")
        st.markdown("### 📊 Model Status")
        for name, pm in st.session_state.models.items():
            icon = "✅" if pm.is_trained else "⏳"
            st.markdown(f"{icon} **{name}**")
    else:
        selected_channel = None
        sim_speed = 1.5
        sensitivity = 2.5
        n_steps = 20
        st.info("Upload Excel data and click 'Load Data & Train Models' to begin.")


# ═══════════════════════════════════════════════════════════
#  HEADER
# ═══════════════════════════════════════════════════════════
st.markdown("""
    <div style="background:linear-gradient(135deg,#0f172a,#1e293b);color:#f1f5f9;
    padding:18px 24px;border-radius:12px;margin-bottom:16px;">
        <h1 style="margin:0;font-size:22px;font-weight:700;">
            IoT–ML–Cloud Production Intelligence Platform
        </h1>
        <p style="margin:4px 0 0;font-size:12px;color:#94a3b8;font-family:'DM Mono',monospace;">
            Real-Time Multiphase Flow Monitoring · 3-Tier Anomaly Detection · Regulatory Verification
        </p>
    </div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════
#  MAIN TABS
# ═══════════════════════════════════════════════════════════
if st.session_state.channels is None:
    st.warning("👆 Upload your NNPCL Excel workbook and train models using the sidebar.")
    st.stop()

tabs = st.tabs([
    "📡 Layer 1: IoT Monitor",
    "🔍 Layer 2: Anomaly Detection",
    "📈 Layer 2: ML Forecasting",
    "🛡️ Layer 3: Trust & Fraud",
    "☁️ Layer 3: Cloud Governance",
    "📊 Historical Analysis",
])


# ═══════════════════════════════════════════════════════════
#  HELPER: Run simulation steps
# ═══════════════════════════════════════════════════════════
def run_simulation(channel: str, steps: int, placeholder=None):
    """Run N simulation steps, using actual trained models for detection."""
    sim = st.session_state.simulators.get(channel)
    models = st.session_state.models.get(channel)
    history = list(st.session_state.stream_data.get(channel, []))

    if not sim or not models:
        st.error("Models not trained for this channel.")
        return

    new_points = []

    for step in range(steps):
        pt = sim.generate()
        feat_vec = sim.generate_feature_vector(pt, history[-50:] if history else [])

        # ── TIER 1: Z-Score statistical detection ──
        tier1_flags = []
        for metric in ["GROSS", "NET", "BSW_PCT", "PRESSURE"]:
            vals = [h[metric] for h in history[-30:]] if history else []
            if len(vals) >= 8:
                mu = np.mean(vals)
                sig = np.std(vals) or 1
                z = abs((pt[metric] - mu) / sig)
                if z > sensitivity:
                    tier1_flags.append({
                        "tier": 1, "type": "z_score", "metric": metric,
                        "z": round(z, 2), "value": pt[metric], "expected": round(mu, 0),
                        "severity": "critical" if z > sensitivity * 1.5 else "warning",
                    })

        # ── TIER 2: Isolation Forest (real model) ──
        tier2_flags = []
        is_iso_anomaly, iso_score = models.iso_forest_predict(feat_vec)
        pt["iso_score"] = round(iso_score, 3)
        if is_iso_anomaly:
            tier2_flags.append({
                "tier": 2, "type": "isolation_forest",
                "score": pt["iso_score"],
                "severity": "critical" if iso_score < -0.2 else "warning",
            })

        # ── TIER 3: XGBoost (real model) ──
        tier3_flags = []
        is_xgb_anomaly, xgb_prob = models.xgb_predict(feat_vec)
        pt["xgb_prob"] = round(xgb_prob, 3)
        if is_xgb_anomaly:
            shap_explanation = models.xgb_explain(feat_vec)
            top_features = sorted(shap_explanation.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
            detail = ", ".join(f"{k}={v:.3f}" for k, v in top_features) if top_features else ""
            tier3_flags.append({
                "tier": 3, "type": "xgboost_classifier",
                "probability": xgb_prob,
                "severity": "critical" if xgb_prob > 0.8 else "warning",
                "detail": f"Top SHAP: {detail}",
            })

        # Mass balance check
        if pt["MB_DEV"] > 5:
            tier3_flags.append({
                "tier": 3, "type": "mass_balance",
                "severity": "critical" if pt["MB_DEV"] > 10 else "warning",
                "detail": f"MB deviation: {pt['MB_DEV']:.1f}%",
            })

        # ── SARIMAX forecast ──
        recent_net = [h["NET"] for h in history[-30:]] if history else []
        sarimax_pred = models.sarimax_predict_single(np.array(recent_net))
        pt["sarimax_forecast"] = round(sarimax_pred, 0)
        pt["rpd"] = round(abs(pt["NET"] - sarimax_pred) / max(sarimax_pred, 1) * 100, 2)

        # ── Trust Index (Eq. 54) ──
        pe = 1 - min(0.5, abs(pt["GROSS"] - sim.profile.gross_mu) / max(sim.profile.gross_mu, 1))
        ti = (1 - pt["DR"] / 100) * pe * (1 - pt["BSW_PCT"] / 100)
        pt["trust_index"] = round(max(0, min(1, ti)), 3)

        # ── Aggregate ──
        all_flags = tier1_flags + tier2_flags + tier3_flags
        pt["detected"] = len(all_flags) > 0
        pt["n_alerts"] = len(all_flags)
        pt["timestamp"] = time.strftime("%H:%M:%S")

        # Store
        history.append(pt)
        new_points.append(pt)

        # Add alerts
        for flag in all_flags:
            alert = {
                "channel": channel,
                "time": pt["timestamp"],
                "tick": pt["tick"],
                **flag,
            }
            st.session_state.alerts.insert(0, alert)
            st.session_state.audit_log.insert(0, {**alert, "iso_ts": time.strftime("%Y-%m-%dT%H:%M:%S")})

    # Trim
    st.session_state.alerts = st.session_state.alerts[:300]
    st.session_state.audit_log = st.session_state.audit_log[:1000]

    # Update stream
    stream = st.session_state.stream_data[channel]
    for pt in new_points:
        stream.append(pt)

    return new_points


def stream_to_df(channel: str) -> pd.DataFrame:
    """Convert stream buffer to DataFrame."""
    data = list(st.session_state.stream_data.get(channel, []))
    if not data:
        return pd.DataFrame()
    return pd.DataFrame(data)


# ═══════════════════════════════════════════════════════════
#  TAB 1: IoT SENSOR MONITOR
# ═══════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown("### 📡 Layer 1: IoT Sensor Monitor")
    st.caption("Real-time production data stream with live ML inference on every data point.")

    col_run, col_status = st.columns([1, 3])
    with col_run:
        if st.button(f"▶ Generate {n_steps} Data Points", type="primary", use_container_width=True):
            with st.spinner(f"Streaming {n_steps} points through ML pipeline..."):
                run_simulation(selected_channel, n_steps)
            st.rerun()

    df_stream = stream_to_df(selected_channel)

    if len(df_stream) > 0:
        latest = df_stream.iloc[-1]
        # KPI cards
        cols = st.columns(7)
        kpis = [
            ("GROSS", f"{int(latest['GROSS']):,}", "bbl/d", "#0ea5e9"),
            ("NET OIL", f"{int(latest['NET']):,}", "bbl/d", "#22c55e"),
            ("WATER", f"{int(latest['WATER']):,}", "bbl/d", "#f59e0b"),
            ("BSW%", f"{latest['BSW_PCT']:.1f}%", "", "#ef4444" if latest["BSW_PCT"] > 60 else "#3b82f6"),
            ("PRESSURE", f"{int(latest['PRESSURE'])}", "psig", "#8b5cf6"),
            ("TRUST IDX", f"{latest['trust_index']:.2f}", "", "#22c55e" if latest["trust_index"] > 0.7 else "#ef4444"),
            ("XGB PROB", f"{latest.get('xgb_prob', 0):.2f}", "", "#ef4444" if latest.get("xgb_prob", 0) > 0.5 else "#22c55e"),
        ]
        for col, (label, val, unit, color) in zip(cols, kpis):
            col.markdown(f"""
                <div class="metric-card">
                    <div class="metric-label">{label}</div>
                    <div class="metric-value" style="color:{color}">{val}</div>
                    <div style="font-size:10px;color:#94a3b8">{unit}</div>
                </div>
            """, unsafe_allow_html=True)

        # Production chart
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                           row_heights=[0.6, 0.4], vertical_spacing=0.08,
                           subplot_titles=["Production Stream (bbl/d)", "BSW% with Thresholds"])

        fig.add_trace(go.Scatter(x=df_stream["tick"], y=df_stream["GROSS"],
                                 name="Gross", line=dict(color="#0ea5e9", width=2),
                                 fill="tozeroy", fillcolor="rgba(14,165,233,0.1)"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_stream["tick"], y=df_stream["NET"],
                                 name="Net Oil", line=dict(color="#22c55e", width=2)), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_stream["tick"], y=df_stream["sarimax_forecast"],
                                 name="SARIMAX Forecast", line=dict(color="#3b82f6", width=1.5, dash="dash")), row=1, col=1)

        # Mark anomalies
        anomaly_pts = df_stream[df_stream["detected"]]
        if len(anomaly_pts) > 0:
            fig.add_trace(go.Scatter(x=anomaly_pts["tick"], y=anomaly_pts["GROSS"],
                                     mode="markers", name="⚠ Anomaly",
                                     marker=dict(color="red", size=8, symbol="x")), row=1, col=1)

        fig.add_trace(go.Scatter(x=df_stream["tick"], y=df_stream["BSW_PCT"],
                                 name="BSW%", line=dict(color="#f59e0b", width=2),
                                 fill="tozeroy", fillcolor="rgba(245,158,11,0.1)"), row=2, col=1)
        # BSW thresholds
        for val, color, label in [(10, "#22c55e", "Excellent"), (40, "#3b82f6", "Normal"), (60, "#ef4444", "Critical")]:
            fig.add_hline(y=val, line_dash="dot", line_color=color, opacity=0.4, row=2, col=1,
                         annotation_text=label, annotation_position="bottom right")

        fig.update_layout(height=500, template="plotly_white", legend=dict(orientation="h", y=-0.15),
                         margin=dict(l=50, r=20, t=40, b=40))
        st.plotly_chart(fig, use_container_width=True)

        # Pressure & Temp
        c1, c2 = st.columns(2)
        with c1:
            fig_p = go.Figure()
            fig_p.add_trace(go.Scatter(x=df_stream["tick"], y=df_stream["PRESSURE"],
                                       name="Pressure", line=dict(color="#8b5cf6", width=2)))
            fig_p.update_layout(title="Wellhead Pressure (psig)", height=280, template="plotly_white")
            st.plotly_chart(fig_p, use_container_width=True)
        with c2:
            fig_t = go.Figure()
            fig_t.add_trace(go.Scatter(x=df_stream["tick"], y=df_stream["TEMP"],
                                       name="Temperature", line=dict(color="#ec4899", width=2)))
            fig_t.update_layout(title="Temperature (°C)", height=280, template="plotly_white")
            st.plotly_chart(fig_t, use_container_width=True)
    else:
        st.info("Click 'Generate Data Points' to start the simulation with real ML models.")


# ═══════════════════════════════════════════════════════════
#  TAB 2: ANOMALY DETECTION
# ═══════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("### 🔍 Layer 2: Multi-Tier Anomaly Detection (§3.5)")
    st.caption("3-tier architecture: Statistical → Isolation Forest → XGBoost, running on every data point.")

    df_stream = stream_to_df(selected_channel)
    channel_alerts = [a for a in st.session_state.alerts if a.get("channel") == selected_channel]

    # Tier summary
    t1 = sum(1 for a in channel_alerts if a.get("tier") == 1)
    t2 = sum(1 for a in channel_alerts if a.get("tier") == 2)
    t3 = sum(1 for a in channel_alerts if a.get("tier") == 3)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Tier 1: Statistical", t1, help="Z-Score + IQR (§3.5.2)")
    c2.metric("Tier 2: Isolation Forest", t2, help="Unsupervised multivariate (§3.5.3)")
    c3.metric("Tier 3: XGBoost", t3, help="Supervised composite classifier (§3.5.4)")
    c4.metric("Total Alerts", len(channel_alerts))

    if len(df_stream) > 5:
        # Isolation Forest score chart
        fig_iso = go.Figure()
        fig_iso.add_trace(go.Bar(
            x=df_stream["tick"], y=df_stream.get("iso_score", 0),
            name="Isolation Score",
            marker=dict(color=df_stream.get("iso_score", 0).apply(
                lambda x: "#ef4444" if x < -0.1 else "#3b82f6"
            )),
        ))
        fig_iso.add_hline(y=-0.1, line_dash="dash", line_color="red", opacity=0.5,
                         annotation_text="Anomaly Threshold")
        fig_iso.update_layout(title="Isolation Forest Anomaly Scores (Tier 2)",
                             height=300, template="plotly_white")
        st.plotly_chart(fig_iso, use_container_width=True)

        # XGBoost probability chart
        fig_xgb = go.Figure()
        fig_xgb.add_trace(go.Scatter(
            x=df_stream["tick"], y=df_stream.get("xgb_prob", 0),
            name="XGBoost P(anomaly)", mode="lines+markers",
            line=dict(color="#8b5cf6", width=2),
            marker=dict(
                size=6,
                color=df_stream.get("xgb_prob", 0).apply(lambda x: "#ef4444" if x > 0.5 else "#22c55e"),
            ),
        ))
        fig_xgb.add_hline(y=0.5, line_dash="dash", line_color="red", opacity=0.5,
                         annotation_text="Classification Threshold")
        fig_xgb.update_layout(title="XGBoost Anomaly Probability (Tier 3, §3.5.4)",
                             height=300, template="plotly_white")
        st.plotly_chart(fig_xgb, use_container_width=True)

    # Alert table
    st.markdown("#### Live Alert Feed")
    if channel_alerts:
        alert_df = pd.DataFrame(channel_alerts[:50])
        display_cols = [c for c in ["time", "tier", "type", "severity", "metric", "detail", "z", "probability", "score"] if c in alert_df.columns]
        st.dataframe(alert_df[display_cols], use_container_width=True, height=300)
    else:
        st.info("No anomalies detected yet. Generate data points to start detection.")


# ═══════════════════════════════════════════════════════════
#  TAB 3: ML FORECASTING
# ═══════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("### 📈 Layer 2: ML Forecasting & Model Performance (§3.5.1, §3.10)")

    pm = st.session_state.models.get(selected_channel)
    if pm:
        # Model metrics
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown("#### SARIMAX (§3.5.1)")
            m = pm.metrics.get("sarimax", {})
            if m:
                for k, v in m.items():
                    st.metric(k, v)
            else:
                st.caption("Not trained")

        with c2:
            st.markdown("#### Isolation Forest (§3.5.3)")
            m = pm.metrics.get("isolation_forest", {})
            if m:
                for k, v in m.items():
                    st.metric(k, v)

        with c3:
            st.markdown("#### XGBoost (§3.5.4)")
            m = pm.metrics.get("xgboost", {})
            if m:
                for k, v in m.items():
                    if k != "confusion_matrix":
                        st.metric(k, v)

        # SHAP feature importance
        st.markdown("---")
        st.markdown("#### SHAP Feature Importance (§3.8.2 — Explainable AI)")
        if pm.shap_values_summary:
            shap_df = pd.DataFrame(
                sorted(pm.shap_values_summary.items(), key=lambda x: abs(x[1]), reverse=True),
                columns=["Feature", "Mean |SHAP|"],
            )
            fig_shap = px.bar(
                shap_df, x="Mean |SHAP|", y="Feature", orientation="h",
                color="Mean |SHAP|", color_continuous_scale="Reds",
                title="XGBoost SHAP Feature Attribution — Which sensors drive anomaly decisions?",
            )
            fig_shap.update_layout(height=400, template="plotly_white", yaxis=dict(autorange="reversed"))
            st.plotly_chart(fig_shap, use_container_width=True)
        else:
            st.caption("SHAP values will appear after model training.")

        # Confusion matrix
        cm = pm.metrics.get("xgboost", {}).get("confusion_matrix")
        if cm:
            st.markdown("#### XGBoost Confusion Matrix (§3.10.2)")
            cm_df = pd.DataFrame(cm, index=["Actual Normal", "Actual Anomaly"],
                                columns=["Pred Normal", "Pred Anomaly"])
            st.dataframe(cm_df, use_container_width=True)

        # SARIMAX forecast vs actual from live stream
        df_stream = stream_to_df(selected_channel)
        if len(df_stream) > 5:
            st.markdown("---")
            st.markdown("#### Live SARIMAX Forecast vs Actual (Reconciliation)")
            fig_fc = go.Figure()
            fig_fc.add_trace(go.Scatter(x=df_stream["tick"], y=df_stream["NET"],
                                        name="Actual NET", line=dict(color="#22c55e", width=2)))
            fig_fc.add_trace(go.Scatter(x=df_stream["tick"], y=df_stream["sarimax_forecast"],
                                        name="SARIMAX Forecast", line=dict(color="#3b82f6", width=2, dash="dash")))
            fig_fc.update_layout(height=350, template="plotly_white", title="SARIMAX Forecast vs Actual NET Production")
            st.plotly_chart(fig_fc, use_container_width=True)


# ═══════════════════════════════════════════════════════════
#  TAB 4: TRUST & FRAUD
# ═══════════════════════════════════════════════════════════
with tabs[3]:
    st.markdown("### 🛡️ Layer 3: Trust Index & Fraud Detection (§3.6, §3.7)")

    df_stream = stream_to_df(selected_channel)

    if len(df_stream) > 3:
        c1, c2 = st.columns(2)

        with c1:
            st.markdown("#### Trust Index (Eq. 54)")
            st.caption("TI = (1 − DR/100) × PE × (1 − BSW/100)")
            fig_ti = go.Figure()
            fig_ti.add_trace(go.Scatter(
                x=df_stream["tick"], y=df_stream["trust_index"],
                name="Trust Index", line=dict(color="#0ea5e9", width=2),
                fill="tozeroy", fillcolor="rgba(14,165,233,0.1)",
            ))
            fig_ti.add_hline(y=0.7, line_dash="dash", line_color="#22c55e", opacity=0.5, annotation_text="Trustworthy (0.7)")
            fig_ti.add_hline(y=0.4, line_dash="dash", line_color="#ef4444", opacity=0.5, annotation_text="Critical (0.4)")
            fig_ti.update_layout(height=300, template="plotly_white", yaxis=dict(range=[0, 1]))
            st.plotly_chart(fig_ti, use_container_width=True)

        with c2:
            st.markdown("#### Discrepancy Rate (Eq. 53)")
            st.caption("DR = |GROSS − FLOW_RATE| / GROSS × 100")
            fig_dr = px.bar(
                df_stream, x="tick", y="DR",
                color=df_stream["DR"].apply(lambda x: "Acceptable" if x <= 3 else "Flagged" if x <= 10 else "Critical"),
                color_discrete_map={"Acceptable": "#22c55e", "Flagged": "#f59e0b", "Critical": "#ef4444"},
                title="Discrepancy Rate Classification (Table 3.6)",
            )
            fig_dr.add_hline(y=3, line_dash="dash", line_color="#f59e0b", opacity=0.5)
            fig_dr.add_hline(y=10, line_dash="dash", line_color="#ef4444", opacity=0.5)
            fig_dr.update_layout(height=300, template="plotly_white")
            st.plotly_chart(fig_dr, use_container_width=True)

        # Mass Balance
        st.markdown("#### Mass Balance Audit (Eq. 55)")
        st.caption("GROSS should equal NET + WATER within ±2% tolerance.")
        fig_mb = go.Figure()
        fig_mb.add_trace(go.Scatter(
            x=df_stream["GROSS"], y=df_stream["NET"] + df_stream["WATER"],
            mode="markers", name="Data Points",
            marker=dict(
                color=df_stream["MB_DEV"],
                colorscale="RdYlGn_r", size=7, colorbar=dict(title="MB Dev%"),
            ),
        ))
        max_val = max(df_stream["GROSS"].max(), (df_stream["NET"] + df_stream["WATER"]).max()) * 1.1
        fig_mb.add_trace(go.Scatter(x=[0, max_val], y=[0, max_val], mode="lines",
                                    name="1:1 Line", line=dict(color="gray", dash="dash")))
        fig_mb.update_layout(height=400, template="plotly_white",
                            xaxis_title="GROSS (bbl/d)", yaxis_title="NET + WATER (bbl/d)",
                            title="Mass Balance Scatter — Deviations indicate reporting errors")
        st.plotly_chart(fig_mb, use_container_width=True)

        # BSW classification
        st.markdown("#### BSW Classification (Table 3.4)")
        bsw_vals = df_stream["BSW_PCT"]
        cats = {
            "Excellent (<10%)": (bsw_vals < 10).sum(),
            "Normal (10-40%)": ((bsw_vals >= 10) & (bsw_vals < 40)).sum(),
            "Concern (40-60%)": ((bsw_vals >= 40) & (bsw_vals < 60)).sum(),
            "Critical (>60%)": (bsw_vals >= 60).sum(),
        }
        fig_bsw = px.pie(
            values=list(cats.values()), names=list(cats.keys()),
            color_discrete_sequence=["#22c55e", "#3b82f6", "#f59e0b", "#ef4444"],
            title="BSW Health Classification Distribution",
        )
        fig_bsw.update_layout(height=350)
        st.plotly_chart(fig_bsw, use_container_width=True)
    else:
        st.info("Generate data points to see trust and fraud analysis.")


# ═══════════════════════════════════════════════════════════
#  TAB 5: CLOUD GOVERNANCE
# ═══════════════════════════════════════════════════════════
with tabs[4]:
    st.markdown("### ☁️ Layer 3: Cloud Governance & Audit Trail (§3.8)")

    df_stream = stream_to_df(selected_channel)

    if len(df_stream) > 3:
        # Reconciliation
        st.markdown("#### Automated Reconciliation (Test Case 3, §3.9.3)")
        st.caption("RPD = |ML_Predicted − Reported| / Reported × 100. Threshold: ±2% (API MPMS).")

        fig_rec = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.6, 0.4],
                               subplot_titles=["NET: Reported vs ML Predicted", "Reconciliation RPD%"])

        fig_rec.add_trace(go.Scatter(x=df_stream["tick"], y=df_stream["NET"],
                                     name="Reported NET", line=dict(color="#22c55e", width=2)), row=1, col=1)
        fig_rec.add_trace(go.Scatter(x=df_stream["tick"], y=df_stream["sarimax_forecast"],
                                     name="ML Predicted", line=dict(color="#3b82f6", width=2, dash="dash")), row=1, col=1)

        fig_rec.add_trace(go.Bar(
            x=df_stream["tick"], y=df_stream["rpd"], name="RPD%",
            marker=dict(color=df_stream["rpd"].apply(lambda x: "#ef4444" if x > 2 else "#22c55e")),
        ), row=2, col=1)
        fig_rec.add_hline(y=2, line_dash="dash", line_color="red", opacity=0.5, row=2, col=1,
                         annotation_text="2% API Tolerance")

        fig_rec.update_layout(height=500, template="plotly_white")
        st.plotly_chart(fig_rec, use_container_width=True)

        # Financial impact
        breach_count = (df_stream["rpd"] > 2).sum()
        avg_discrepancy = df_stream.loc[df_stream["rpd"] > 2, "rpd"].mean() if breach_count > 0 else 0
        avg_net = df_stream["NET"].mean()
        est_daily_loss = avg_net * avg_discrepancy / 100 if breach_count > 0 else 0
        annual_loss = est_daily_loss * 365 * 80  # $80/bbl

        c1, c2, c3 = st.columns(3)
        c1.metric("RPD Breaches (>2%)", breach_count)
        c2.metric("Avg Discrepancy (breach days)", f"{avg_discrepancy:.1f}%")
        c3.metric("Est. Annual Revenue Impact", f"${annual_loss:,.0f}")

    # Audit trail
    st.markdown("---")
    st.markdown("#### Immutable Audit Trail (§3.8.1)")
    st.caption("Blockchain-backed event log — every anomaly classification logged with timestamp, model outputs, and SHAP attribution.")

    audit_for_channel = [a for a in st.session_state.audit_log if a.get("channel") == selected_channel]
    if audit_for_channel:
        audit_df = pd.DataFrame(audit_for_channel[:100])
        display_cols = [c for c in ["iso_ts", "tier", "type", "severity", "metric", "detail", "probability", "score", "z"]
                       if c in audit_df.columns]
        st.dataframe(audit_df[display_cols], use_container_width=True, height=400)

        csv = audit_df[display_cols].to_csv(index=False)
        st.download_button("📥 Export Audit Trail (CSV)", csv, f"audit_trail_{selected_channel}.csv", "text/csv")
    else:
        st.info("Audit trail will populate as anomalies are detected.")

    # Multi-channel comparison
    st.markdown("---")
    st.markdown("#### Multi-Channel Comparative Analysis (§3.11)")
    comp_data = []
    for ch_name in st.session_state.channels:
        ch_alerts = [a for a in st.session_state.alerts if a.get("channel") == ch_name]
        ch_stream = list(st.session_state.stream_data.get(ch_name, []))
        n_pts = len(ch_stream)
        comp_data.append({
            "Channel": ch_name,
            "Data Points": n_pts,
            "Total Alerts": len(ch_alerts),
            "T1 (Statistical)": sum(1 for a in ch_alerts if a.get("tier") == 1),
            "T2 (Isolation Forest)": sum(1 for a in ch_alerts if a.get("tier") == 2),
            "T3 (XGBoost)": sum(1 for a in ch_alerts if a.get("tier") == 3),
            "Anomaly Rate %": round(len(ch_alerts) / max(n_pts, 1) * 100, 1),
        })
    if comp_data:
        st.dataframe(pd.DataFrame(comp_data), use_container_width=True)


# ═══════════════════════════════════════════════════════════
#  TAB 6: HISTORICAL ANALYSIS
# ═══════════════════════════════════════════════════════════
with tabs[5]:
    st.markdown("### 📊 Historical Data Analysis (§3.4 EDA)")

    if selected_channel and selected_channel in st.session_state.channels:
        df = st.session_state.channels[selected_channel]
        active = get_active_data(df)

        st.markdown(f"**{selected_channel}** — {len(active)} active production days from "
                   f"{active.index.min().strftime('%Y-%m-%d')} to {active.index.max().strftime('%Y-%m-%d')}")

        # Summary stats
        st.markdown("#### Descriptive Statistics (§3.4.1)")
        stat_cols = ["GROSS", "NET", "WATER", "BSW_PCT", "PRESSURE", "TEMP"]
        available = [c for c in stat_cols if c in active.columns]
        st.dataframe(active[available].describe().round(1), use_container_width=True)

        # Time series
        st.markdown("#### Production Time Series")
        fig_ts = make_subplots(rows=2, cols=1, shared_xaxes=True,
                              subplot_titles=["Daily Production", "BSW% Evolution"])
        for col, color, name in [("GROSS", "#0ea5e9", "Gross"), ("NET", "#22c55e", "Net"), ("WATER", "#f59e0b", "Water")]:
            if col in active.columns:
                fig_ts.add_trace(go.Scatter(x=active.index, y=active[col], name=name,
                                           line=dict(color=color, width=1.5)), row=1, col=1)
        if "BSW_PCT" in active.columns:
            fig_ts.add_trace(go.Scatter(x=active.index, y=active["BSW_PCT"], name="BSW%",
                                       line=dict(color="#ef4444", width=1.5)), row=2, col=1)
        fig_ts.update_layout(height=500, template="plotly_white")
        st.plotly_chart(fig_ts, use_container_width=True)

        # Correlation heatmap
        st.markdown("#### Correlation Analysis (§3.4.3)")
        corr_cols = [c for c in ["GROSS", "NET", "WATER", "BSW_PCT", "PRESSURE", "TEMP"] if c in active.columns]
        corr_mat = active[corr_cols].corr()
        fig_corr = px.imshow(corr_mat, text_auto=".2f", color_continuous_scale="RdBu_r",
                            title="Pearson Correlation Matrix")
        fig_corr.update_layout(height=450)
        st.plotly_chart(fig_corr, use_container_width=True)

        # Trust Index historical
        if "TRUST_INDEX" in active.columns:
            st.markdown("#### Historical Trust Index (§3.6)")
            fig_ti_hist = go.Figure()
            fig_ti_hist.add_trace(go.Scatter(x=active.index, y=active["TRUST_INDEX"],
                                            name="Trust Index", line=dict(color="#0ea5e9", width=1.5),
                                            fill="tozeroy", fillcolor="rgba(14,165,233,0.1)"))
            fig_ti_hist.add_hline(y=0.7, line_dash="dash", line_color="#22c55e", opacity=0.5)
            fig_ti_hist.add_hline(y=0.4, line_dash="dash", line_color="#ef4444", opacity=0.5)
            fig_ti_hist.update_layout(height=300, template="plotly_white", yaxis=dict(range=[0, 1]))
            st.plotly_chart(fig_ti_hist, use_container_width=True)
