"""
app.py  –  FleetIQ Predictive Maintenance Dashboard
=====================================================
Run with:   streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="FleetIQ – Predictive Maintenance",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded",
)

from modules.ingestion import load_data, get_summary_stats
from modules.analytics import (
    compute_combined_risk,
    predict_maintenance_urgency,
    simulate_health_trend,
)
from modules.alerts import generate_alerts
from modules import charts as ch

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.stApp { background: #f0f4f8; color: #1e293b; }

section[data-testid="stSidebar"] { background: #1e3a5f; border-right: none; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] div,
section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

div[data-testid="metric-container"] {
    background: #ffffff; border: 1px solid #e2e8f0;
    border-radius: 12px; padding: 16px 20px;
    box-shadow: 0 1px 4px rgba(0,0,0,0.06);
}
div[data-testid="metric-container"] label {
    font-size: 11px !important; text-transform: uppercase;
    letter-spacing: 0.8px; color: #64748b !important; font-weight: 600 !important;
}
div[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 26px !important; font-weight: 700 !important; color: #0f172a !important;
}
div[data-testid="metric-container"] [data-testid="stMetricDelta"] { font-size: 11px !important; }

div[data-testid="stTabs"] button { font-size: 13px !important; font-weight: 500 !important; color: #64748b !important; }
div[data-testid="stTabs"] button[aria-selected="true"] { color: #2563eb !important; border-bottom-color: #2563eb !important; }

.section-header {
    font-size: 13px; font-weight: 600; color: #0f172a;
    border-left: 3px solid #2563eb; padding-left: 10px; margin: 20px 0 12px;
}

.alert-critical { background: #fef2f2; border-left: 4px solid #ef4444; border-radius: 8px; padding: 12px 16px; margin-bottom: 10px; }
.alert-warning  { background: #fffbeb; border-left: 4px solid #f59e0b; border-radius: 8px; padding: 12px 16px; margin-bottom: 10px; }
.alert-info     { background: #eff6ff; border-left: 4px solid #3b82f6; border-radius: 8px; padding: 12px 16px; margin-bottom: 10px; }
.alert-title { font-size: 12px; font-weight: 600; color: #0f172a; margin-bottom: 3px; }
.alert-desc  { font-size: 11px; color: #475569; }
.alert-rec   { font-size: 11px; color: #2563eb; margin-top: 5px; font-weight: 500; }

div[data-testid="stFileUploader"] {
    background: #2d4f7c; border: 2px dashed #5b8ec4; border-radius: 10px; padding: 8px;
}
div[data-testid="stFileUploader"] * { color: #ffffff !important; }
div[data-testid="stFileUploader"] small { color: #94b8d8 !important; }
div[data-testid="stFileUploader"] button {
    background: #1e3a5f !important; color: #ffffff !important;
    border: 1px solid #5b8ec4 !important; border-radius: 6px !important;
}
div[data-testid="stFileUploader"] button:hover { background: #2563eb !important; }

/* Download button in sidebar */
section[data-testid="stSidebar"] .stDownloadButton button {
    background: #2563eb !important; color: #ffffff !important;
    border: none !important; border-radius: 8px !important;
    font-size: 13px !important; font-weight: 600 !important;
    padding: 10px 16px !important; width: 100% !important;
    cursor: pointer !important;
}
section[data-testid="stSidebar"] .stDownloadButton button:hover {
    background: #1d4ed8 !important;
}

div[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }
h1 { color: #0f172a !important; }
h2, h3 { color: #1e293b !important; }
p, li { color: #334155 !important; }
div[data-testid="stInfo"]    { background: #eff6ff; border-color: #93c5fd; color: #1e40af; border-radius: 8px; }
div[data-testid="stSuccess"] { background: #f0fdf4; border-color: #86efac; color: #166534; border-radius: 8px; }
#MainMenu, footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── DATA ──────────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading and analysing fleet data…")
def get_processed_data(file=None):
    df = load_data(file)
    df = compute_combined_risk(df)
    df = predict_maintenance_urgency(df)
    trend = simulate_health_trend(df)
    return df, trend


# ── SIDEBAR ───────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🚛 FleetIQ")
    st.markdown("<div style='font-size:11px;color:#94b8d8;margin-bottom:20px'>Predictive Maintenance Intelligence</div>", unsafe_allow_html=True)

    uploaded = st.file_uploader("📁 Upload CSV dataset", type=["csv"],
                                help="Upload your own vehicle dataset")

    st.markdown("---")
    st.markdown("### 🎛️ Filters")
    risk_filter = st.multiselect(
        "Risk Level", options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
    )
    alert_filter = st.checkbox("Show only vehicles with active alerts", value=False)
    pattern_filter = st.multiselect(
        "Operational Pattern",
        options=["Aggressive Driving", "Frequent Idling", "Highway Usage",
                 "Normal", "Urban Driving", "High Load Usage"],
        default=["Aggressive Driving", "Frequent Idling", "Highway Usage",
                 "Normal", "Urban Driving", "High Load Usage"],
    )

    st.markdown("---")
    st.markdown("### 📊 Settings")
    n_top = st.slider("Top risky vehicles to show", 5, 30, 15)

    st.markdown("---")
    st.markdown("### 📥 Export")


# ── LOAD & FILTER ─────────────────────────────────────────────────────────

df_raw, trend_df = get_processed_data(uploaded)

df = df_raw.copy()
df = df[df["Risk_Status"].isin(risk_filter)]
df = df[df["Operational_Pattern"].isin(pattern_filter)]
if alert_filter:
    df = df[df["Maintenance_Alert_Bool"]]

csv = df_raw.to_csv(index=False).encode("utf-8")
st.sidebar.download_button(
    label="⬇️ Download Report (CSV)",
    data=csv,
    file_name="fleetiq_report.csv",
    mime="text/csv",
    use_container_width=True,
)

alerts = generate_alerts(df)
stats  = get_summary_stats(df)


# ── HEADER ────────────────────────────────────────────────────────────────

st.markdown("""
<h1 style='font-size:22px;font-weight:700;color:#0f172a;margin:0'>🚛 Fleet Health Dashboard</h1>
<p style='font-size:12px;color:#64748b;margin:4px 0 16px'>Predictive Maintenance & Vehicle Health Intelligence</p>
""", unsafe_allow_html=True)
st.markdown("---")


# ── KPI ROW ───────────────────────────────────────────────────────────────

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("🚛 Total Vehicles",   stats["total_vehicles"])
k2.metric("🚨 High Risk",        stats["high_risk"],      delta=f"{stats['high_risk']} need attention", delta_color="inverse")
k3.metric("⚠️ Active Alerts",    stats["alerts_active"],  delta="vehicles flagged", delta_color="inverse")
k4.metric("💚 Avg Health Score", f"{stats['avg_health']}%")
k5.metric("⚡ Avg Efficiency",   f"{stats['avg_efficiency']}%")
k6.metric("🔧 Service Overdue",  stats["overdue_service"], delta="need scheduling", delta_color="inverse")

st.markdown("---")


# ── TABS ──────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview", "🚨 Alerts & Risk", "🔍 Vehicle Analytics",
    "🤖 AI Predictions", "📋 Data Table"
])


# TAB 1 – OVERVIEW
with tab1:
    c1, c2 = st.columns([2, 1])
    with c1:
        st.markdown("<div class='section-header'>30-Day Fleet Health Trend</div>", unsafe_allow_html=True)
        st.plotly_chart(ch.health_trend_line(trend_df), use_container_width=True, config={"displayModeBar": False})
    with c2:
        st.markdown("<div class='section-header'>Risk Distribution</div>", unsafe_allow_html=True)
        st.plotly_chart(ch.risk_donut(df), use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div class='section-header'>Maintenance History Distribution</div>", unsafe_allow_html=True)
    st.plotly_chart(ch.maintenance_history_chart(df), use_container_width=True, config={"displayModeBar": False})


# TAB 2 – ALERTS & RISK
with tab2:
    severity_map = {"Critical": "alert-critical", "Warning": "alert-warning", "Info": "alert-info"}
    a_col, r_col = st.columns([1, 1])

    with a_col:
        st.markdown("<div class='section-header'>Live Alerts</div>", unsafe_allow_html=True)
        critical_alerts = [a for a in alerts if a.severity == "Critical"]
        warning_alerts  = [a for a in alerts if a.severity == "Warning"]
        if not alerts:
            st.success("✅ No active alerts – all vehicles within normal parameters.")
        else:
            st.markdown(f"**{len(critical_alerts)} Critical · {len(warning_alerts)} Warnings**")
            for a in alerts[:30]:
                css = severity_map.get(a.severity, "alert-info")
                st.markdown(f"""
                <div class='{css}'>
                  <div class='alert-title'>{a.icon} {a.vehicle_id} – {a.category}</div>
                  <div class='alert-desc'>{a.message}</div>
                  <div class='alert-rec'>💡 {a.recommendation}</div>
                </div>
                """, unsafe_allow_html=True)

    with r_col:
        st.markdown("<div class='section-header'>Top High-Risk Vehicles</div>", unsafe_allow_html=True)
        st.plotly_chart(ch.top_risky_vehicles(df, n=n_top), use_container_width=True, config={"displayModeBar": False})


# TAB 3 – VEHICLE ANALYTICS
with tab3:
    c3, c4 = st.columns(2)
    with c3:
        st.markdown("<div class='section-header'>Temperature vs Health Score</div>", unsafe_allow_html=True)
        st.plotly_chart(ch.temp_vs_health(df), use_container_width=True, config={"displayModeBar": False})
    with c4:
        st.markdown("<div class='section-header'>Battery Usage vs Efficiency</div>", unsafe_allow_html=True)
        st.plotly_chart(ch.battery_vs_efficiency(df), use_container_width=True, config={"displayModeBar": False})

    st.markdown("<div class='section-header'>Individual Vehicle Deep Dive</div>", unsafe_allow_html=True)
    unique_ids = sorted(df["Vehicle_ID"].unique())
    sel_vehicle = st.selectbox("Select a vehicle", unique_ids)
    vdf = df[df["Vehicle_ID"] == sel_vehicle].iloc[0]

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Health Score",  f"{vdf['Vehicle_Health_Score']}%")
    col_b.metric("Risk Status",   vdf["Risk_Status"])
    col_c.metric("Temperature",   f"{vdf['Temperature_C']:.1f}°C")
    col_d.metric("Efficiency",    f"{vdf['Operational_Efficiency_Percent']:.1f}%")

    col_e, col_f, col_g, col_h = st.columns(4)
    col_e.metric("Battery Usage", f"{vdf['Battery_Usage_Percent']:.1f}%")
    col_f.metric("Idle Hours",    f"{vdf['Idle_Duration_Hours']:.1f} hrs")
    col_g.metric("Distance (KM)", f"{vdf['Distance_Travelled_KM']:,.0f}")
    col_h.metric("Combined Risk", f"{vdf.get('Combined_Risk_Score', 'N/A')}")

    st.info(
        f"**Urgency:** {vdf.get('Maintenance_Urgency', 'N/A')}  |  "
        f"**Last Service:** {vdf['Last_Service_Date'].strftime('%Y-%m-%d') if pd.notnull(vdf['Last_Service_Date']) else 'Unknown'}  |  "
        f"**Days Since Service:** {vdf.get('Days_Since_Service', 'N/A')}  |  "
        f"**Recommendation:** {vdf['Recommendation']}"
    )


# TAB 4 – AI PREDICTIONS
with tab4:
    st.markdown("<div class='section-header'>🤖 AI-Powered Maintenance Predictions</div>", unsafe_allow_html=True)
    st.caption("Hybrid engine: rule-based scoring (60%) + Isolation Forest anomaly detection (40%).")

    p1, p2, p3, p4 = st.columns(4)
    immediate = int((df["Maintenance_Urgency"] == "Immediate Action").sum()) if "Maintenance_Urgency" in df.columns else 0
    within3   = int((df["Maintenance_Urgency"] == "Schedule Within 3 Days").sum()) if "Maintenance_Urgency" in df.columns else 0
    within7   = int((df["Maintenance_Urgency"] == "Schedule Within 7 Days").sum()) if "Maintenance_Urgency" in df.columns else 0
    anomalies = int(df["Is_Anomaly"].sum()) if "Is_Anomaly" in df.columns else 0

    p1.metric("🚨 Immediate Action", immediate)
    p2.metric("📅 Within 3 Days",    within3)
    p3.metric("📅 Within 7 Days",    within7)
    p4.metric("🤖 ML Anomalies",     anomalies)

    st.markdown("<div class='section-header'>Predicted Risk Score Distribution</div>", unsafe_allow_html=True)
    st.plotly_chart(ch.risk_score_histogram(df), use_container_width=True, config={"displayModeBar": False})

    if "Maintenance_Urgency" in df.columns:
        st.markdown("<div class='section-header'>Maintenance Schedule by Urgency</div>", unsafe_allow_html=True)
        urgency_df = (
            df.groupby("Maintenance_Urgency")
            .agg(Count=("Vehicle_ID","nunique"), Avg_Health=("Vehicle_Health_Score","mean"), Avg_Risk_Score=("Combined_Risk_Score","mean"))
            .round(1).sort_values("Avg_Risk_Score", ascending=False).reset_index()
        )
        st.dataframe(urgency_df, use_container_width=True, hide_index=True)

    if "Is_Anomaly" in df.columns:
        st.markdown("<div class='section-header'>ML-Detected Anomalies</div>", unsafe_allow_html=True)
        st.caption("Vehicles flagged as statistically abnormal by Isolation Forest. 'Triggered Features' shows the top 3 parameters driving each anomaly.")

        # ── FIX: Only select columns that actually exist in the DataFrame ──
        desired_cols = [
            "Vehicle_ID", "Vehicle_Health_Score", "Temperature_C",
            "Battery_Usage_Percent", "Anomaly_Pct", "Risk_Status",
            "Triggered_Features", "Recommendation",
        ]
        available_cols = [c for c in desired_cols if c in df.columns]

        rename_map = {
            "Vehicle_ID":            "Vehicle",
            "Vehicle_Health_Score":  "Health %",
            "Temperature_C":         "Temp °C",
            "Battery_Usage_Percent": "Battery %",
            "Anomaly_Pct":           "Anomaly Score",
            "Risk_Status":           "Risk",
            "Triggered_Features":    "⚠️ Triggered Features",
            "Recommendation":        "Recommendation",
        }
        active_rename = {k: v for k, v in rename_map.items() if k in available_cols}

        anom_df = (
            df[df["Is_Anomaly"]]
            .drop_duplicates("Vehicle_ID")
            [available_cols]
            .copy()
        )

        if "Anomaly_Pct" in anom_df.columns:
            anom_df = anom_df.sort_values("Anomaly_Pct", ascending=False)

        anom_df = anom_df.reset_index(drop=True).rename(columns=active_rename)
        st.dataframe(anom_df, use_container_width=True, hide_index=True)

    st.markdown("<div class='section-header'>Recommendation Frequency</div>", unsafe_allow_html=True)
    rec_counts = df["Recommendation"].value_counts().reset_index()
    rec_counts.columns = ["Recommendation", "Count"]
    for _, row in rec_counts.iterrows():
        bar_pct = int(row["Count"] / rec_counts["Count"].max() * 100)
        st.markdown(f"""
        <div style='margin-bottom:12px'>
          <div style='display:flex;justify-content:space-between;font-size:12px;color:#475569;margin-bottom:4px'>
            <span>{row['Recommendation']}</span>
            <span style='color:#0f172a;font-weight:600'>{row['Count']}</span>
          </div>
          <div style='height:6px;background:#e2e8f0;border-radius:3px;overflow:hidden'>
            <div style='height:100%;width:{bar_pct}%;background:#2563eb;border-radius:3px'></div>
          </div>
        </div>
        """, unsafe_allow_html=True)


# TAB 5 – DATA TABLE
with tab5:
    st.markdown("<div class='section-header'>Complete Vehicle Dataset</div>", unsafe_allow_html=True)
    search = st.text_input("🔍 Search Vehicle ID", "")
    display_df = df.copy()
    if search:
        display_df = display_df[display_df["Vehicle_ID"].str.contains(search, case=False)]

    show_cols = [
        "Vehicle_ID","Vehicle_Health_Score","Risk_Status","Temperature_C",
        "Battery_Usage_Percent","Fuel_Usage_Liters","Idle_Duration_Hours",
        "Distance_Travelled_KM","Operational_Efficiency_Percent",
        "Maintenance_History","Operational_Pattern","Maintenance_Alert",
        "Days_Since_Service","Maintenance_Urgency","Recommendation",
    ]
    show_cols = [c for c in show_cols if c in display_df.columns]
    st.dataframe(display_df[show_cols].reset_index(drop=True),
                 use_container_width=True, hide_index=True, height=500)
    st.caption(f"Showing {len(display_df)} records")