"""
charts.py
---------
All Plotly figure builders used by the Streamlit components.
Each function returns a plotly.graph_objects.Figure.
"""

import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ── SHARED THEME ──────────────────────────────────────────────────────────

THEME = dict(
    bg="#ffffff",
    card_bg="#f8fafc",
    grid="#cbd5e1",
    text="#1e293b",
    text_bright="#0f172a",
    accent="#2563eb",
    green="#16a34a",
    amber="#d97706",
    red="#dc2626",
    purple="#7c3aed",
)

RISK_COLORS = {"Low": THEME["green"], "Medium": THEME["amber"], "High": THEME["red"]}

def _base_layout(**kwargs):
    return dict(
        paper_bgcolor="#ffffff",
        plot_bgcolor="#f8fafc",
        font=dict(color="#1e293b", family="Inter, sans-serif", size=12),
        margin=dict(l=10, r=10, t=40, b=10),
        **kwargs,
    )


def health_distribution(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df, x="Vehicle_Health_Score", nbins=20,
        color="Risk_Status",
        color_discrete_map=RISK_COLORS,
        labels={"Vehicle_Health_Score": "Health Score", "count": "Vehicles"},
        title="Health Score Distribution",
    )
    fig.update_layout(**_base_layout(
        xaxis=dict(showgrid=False, color="#1e293b", tickfont=dict(color="#1e293b")),
        yaxis=dict(showgrid=True, gridcolor=THEME["grid"], color="#1e293b", tickfont=dict(color="#1e293b")),
        legend=dict(title="Risk Level", bgcolor="rgba(0,0,0,0)", font=dict(color="#1e293b")),
        title_font_color=THEME["text_bright"],
    ))
    return fig


def risk_donut(df: pd.DataFrame) -> go.Figure:
    counts = df["Risk_Status"].value_counts().reset_index()
    counts.columns = ["Risk_Status", "Count"]
    fig = go.Figure(go.Pie(
        labels=counts["Risk_Status"],
        values=counts["Count"],
        hole=0.65,
        marker_colors=[RISK_COLORS.get(r, THEME["accent"]) for r in counts["Risk_Status"]],
        textinfo="label+percent",
        textfont=dict(color="#1e293b", size=12),
        hovertemplate="%{label}: %{value} vehicles<extra></extra>",
    ))
    fig.update_layout(**_base_layout(
        title="Risk Status Breakdown",
        title_font_color=THEME["text_bright"],
        showlegend=False,
        height=300,
    ))
    return fig


def temp_vs_health(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        df, x="Temperature_C", y="Vehicle_Health_Score",
        color="Risk_Status",
        color_discrete_map=RISK_COLORS,
        hover_data=["Vehicle_ID", "Operational_Efficiency_Percent"],
        labels={"Temperature_C": "Engine Temp (°C)", "Vehicle_Health_Score": "Health Score"},
        title="Temperature vs Health Score",
        opacity=0.75,
    )
    fig.add_hline(y=40, line_dash="dash", line_color=THEME["red"],
                  annotation_text="Critical threshold", annotation_font_color=THEME["red"])
    fig.add_vline(x=90, line_dash="dash", line_color=THEME["amber"],
                  annotation_text="High temp zone", annotation_font_color=THEME["amber"])
    fig.update_layout(**_base_layout(
        xaxis=dict(showgrid=True, gridcolor=THEME["grid"], color="#1e293b", tickfont=dict(color="#1e293b")),
        yaxis=dict(showgrid=True, gridcolor=THEME["grid"], color="#1e293b", tickfont=dict(color="#1e293b")),
        legend=dict(title="Risk Level", bgcolor="rgba(0,0,0,0)", font=dict(color="#1e293b")),
        title_font_color=THEME["text_bright"],
    ))
    return fig


def battery_vs_efficiency(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        df, x="Battery_Usage_Percent", y="Operational_Efficiency_Percent",
        color="Risk_Status",
        color_discrete_map=RISK_COLORS,
        size="Fuel_Usage_Liters",
        hover_data=["Vehicle_ID"],
        labels={"Battery_Usage_Percent": "Battery Usage %",
                "Operational_Efficiency_Percent": "Efficiency %"},
        title="Battery Usage vs Operational Efficiency",
        opacity=0.7,
    )
    fig.update_layout(**_base_layout(
        xaxis=dict(showgrid=True, gridcolor=THEME["grid"], color="#1e293b", tickfont=dict(color="#1e293b")),
        yaxis=dict(showgrid=True, gridcolor=THEME["grid"], color="#1e293b", tickfont=dict(color="#1e293b")),
        legend=dict(title="Risk Level", bgcolor="rgba(0,0,0,0)", font=dict(color="#1e293b")),
        title_font_color=THEME["text_bright"],
    ))
    return fig


def top_risky_vehicles(df: pd.DataFrame, n: int = 15) -> go.Figure:
    top = (
        df.sort_values("Combined_Risk_Score", ascending=False)
        .drop_duplicates("Vehicle_ID")
        .head(n)
        .sort_values("Combined_Risk_Score")
    )
    colors = [RISK_COLORS.get(r, THEME["accent"]) for r in top["Risk_Status"]]
    fig = go.Figure(go.Bar(
        x=top["Combined_Risk_Score"],
        y=top["Vehicle_ID"],
        orientation="h",
        marker_color=colors,
        hovertemplate="<b>%{y}</b><br>Risk Score: %{x:.1f}<extra></extra>",
        text=top["Combined_Risk_Score"].round(1),
        textposition="outside",
        textfont=dict(color="#1e293b", size=10),
    ))
    fig.update_layout(**_base_layout(
        title=f"Top {n} Highest-Risk Vehicles",
        title_font_color=THEME["text_bright"],
        xaxis=dict(range=[0, 115], showgrid=True, gridcolor=THEME["grid"], color="#1e293b",
                   tickfont=dict(color="#1e293b"), title="Combined Risk Score"),
        yaxis=dict(showgrid=False, color="#1e293b", tickfont=dict(color="#1e293b")),
        height=420,
    ))
    return fig


def maintenance_history_chart(df: pd.DataFrame) -> go.Figure:
    counts = df["Maintenance_History"].value_counts().reset_index()
    counts.columns = ["History", "Count"]
    fig = px.bar(
        counts, x="Count", y="History", orientation="h",
        color="Count",
        color_continuous_scale=[[0, THEME["green"]], [0.5, THEME["amber"]], [1, THEME["red"]]],
        labels={"Count": "Occurrences", "History": "Maintenance Type"},
        title="Maintenance History Distribution",
    )
    fig.update_layout(**_base_layout(
        xaxis=dict(showgrid=True, gridcolor=THEME["grid"], color="#1e293b", tickfont=dict(color="#1e293b")),
        yaxis=dict(showgrid=False, color="#1e293b", tickfont=dict(color="#1e293b")),
        coloraxis_showscale=False,
        title_font_color=THEME["text_bright"],
    ))
    return fig


def operational_pattern_chart(df: pd.DataFrame) -> go.Figure:
    counts = df["Operational_Pattern"].value_counts()
    colors = [THEME["accent"], THEME["purple"], THEME["amber"],
              THEME["green"], THEME["red"], "#0891b2"]
    fig = go.Figure(go.Pie(
        labels=counts.index,
        values=counts.values,
        hole=0.5,
        marker_colors=colors[:len(counts)],
        textinfo="label+percent",
        textfont=dict(color="#1e293b", size=11),
        hovertemplate="%{label}: %{value}<extra></extra>",
    ))
    fig.update_layout(**_base_layout(
        title="Operational Patterns",
        title_font_color=THEME["text_bright"],
        showlegend=False,
        height=300,
    ))
    return fig


def health_trend_line(trend_df: pd.DataFrame, vehicle_ids=None) -> go.Figure:
    if vehicle_ids:
        trend_df = trend_df[trend_df["Vehicle_ID"].isin(vehicle_ids)]
    avg = trend_df.groupby("Date")["Health_Score"].mean().reset_index()
    avg.columns = ["Date", "Avg_Health"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=avg["Date"], y=avg["Avg_Health"],
        mode="lines", name="Fleet avg",
        line=dict(color=THEME["accent"], width=2.5),
        fill="tozeroy",
        fillcolor="rgba(37,99,235,0.08)",
    ))
    fig.add_hline(y=40, line_dash="dash", line_color=THEME["red"],
                  annotation_text="Critical", annotation_font_color=THEME["red"])
    fig.update_layout(**_base_layout(
        title="30-Day Fleet Health Trend",
        title_font_color=THEME["text_bright"],
        xaxis=dict(showgrid=False, color="#1e293b", tickfont=dict(color="#1e293b")),
        yaxis=dict(range=[0, 105], showgrid=True, gridcolor=THEME["grid"],
                   color="#1e293b", tickfont=dict(color="#1e293b"),
                   title="Health Score", title_font=dict(color="#1e293b")),
        height=260,
    ))
    return fig


def risk_score_histogram(df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        df.drop_duplicates("Vehicle_ID"),
        x="Combined_Risk_Score", nbins=20,
        color="Predicted_Risk_Level",
        color_discrete_map=RISK_COLORS,
        labels={"Combined_Risk_Score": "Combined Risk Score", "count": "Vehicles"},
        title="Predicted Risk Score Distribution",
    )
    fig.update_layout(**_base_layout(
        xaxis=dict(showgrid=False, color="#1e293b", tickfont=dict(color="#1e293b")),
        yaxis=dict(showgrid=True, gridcolor=THEME["grid"], color="#1e293b", tickfont=dict(color="#1e293b")),
        legend=dict(title="Predicted Risk", bgcolor="rgba(0,0,0,0)", font=dict(color="#1e293b")),
        title_font_color=THEME["text_bright"],
        height=260,
    ))
    return fig


def idle_vs_fuel(df: pd.DataFrame) -> go.Figure:
    fig = px.scatter(
        df, x="Idle_Duration_Hours", y="Fuel_Usage_Liters",
        color="Risk_Status",
        color_discrete_map=RISK_COLORS,
        hover_data=["Vehicle_ID"],
        labels={"Idle_Duration_Hours": "Idle Duration (hrs)", "Fuel_Usage_Liters": "Fuel Usage (L)"},
        title="Idle Duration vs Fuel Usage",
        opacity=0.7,
        trendline="ols",
        trendline_color_override=THEME["accent"],
    )
    fig.update_layout(**_base_layout(
        xaxis=dict(showgrid=True, gridcolor=THEME["grid"], color="#1e293b", tickfont=dict(color="#1e293b")),
        yaxis=dict(showgrid=True, gridcolor=THEME["grid"], color="#1e293b", tickfont=dict(color="#1e293b")),
        legend=dict(title="Risk Level", bgcolor="rgba(0,0,0,0)", font=dict(color="#1e293b")),
        title_font_color=THEME["text_bright"],
    ))
    return fig