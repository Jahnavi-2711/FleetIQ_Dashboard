"""
ingestion.py
------------
Loads, validates, and cleans the vehicle dataset.
Supports both the default CSV and user-uploaded CSVs.
"""

import pandas as pd
import numpy as np
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent.parent / "data" / "vehicles.csv"

REQUIRED_COLUMNS = [
    "Vehicle_ID", "Distance_Travelled_KM", "Battery_Usage_Percent",
    "Fuel_Usage_Liters", "Idle_Duration_Hours", "Temperature_C",
    "Last_Service_Date", "Service_Count", "Operational_Efficiency_Percent",
    "Maintenance_History", "Operational_Pattern", "Vehicle_Health_Score",
    "Risk_Status", "Maintenance_Alert", "Recommendation",
]


def load_data(uploaded_file=None) -> pd.DataFrame:
    """
    Load data from an uploaded Streamlit file object or the default CSV.
    Returns a cleaned DataFrame.
    """
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_csv(DEFAULT_PATH)
    return clean_data(df)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Validate columns, fix types, drop duplicates, add derived fields."""
    # --- column check ---
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df.copy()

    # --- types ---
    df["Last_Service_Date"] = pd.to_datetime(df["Last_Service_Date"], errors="coerce")
    df["Maintenance_Alert_Bool"] = df["Maintenance_Alert"].str.strip().str.lower() == "yes"

    # --- deduplicate ---
    df = df.drop_duplicates()

    # --- derived columns ---
    today = pd.Timestamp.today().normalize()
    df["Days_Since_Service"] = (today - df["Last_Service_Date"]).dt.days.fillna(0).astype(int)
    df["Service_Overdue"] = df["Days_Since_Service"] > 90

    # Numeric health buckets for charts
    df["Health_Bucket"] = pd.cut(
        df["Vehicle_Health_Score"],
        bins=[0, 40, 60, 80, 100],
        labels=["Critical", "Warning", "Moderate", "Good"],
        include_lowest=True,
    )

    # Risk numeric for sorting
    risk_order = {"Low": 1, "Medium": 2, "High": 3}
    df["Risk_Numeric"] = df["Risk_Status"].map(risk_order).fillna(0)

    return df


def get_summary_stats(df: pd.DataFrame) -> dict:
    """Return a dict of top-level KPI numbers for the dashboard."""
    return {
        "total_vehicles": df["Vehicle_ID"].nunique(),
        "high_risk": int((df["Risk_Status"] == "High").sum()),
        "medium_risk": int((df["Risk_Status"] == "Medium").sum()),
        "low_risk": int((df["Risk_Status"] == "Low").sum()),
        "alerts_active": int(df["Maintenance_Alert_Bool"].sum()),
        "avg_health": round(df["Vehicle_Health_Score"].mean(), 1),
        "avg_efficiency": round(df["Operational_Efficiency_Percent"].mean(), 1),
        "avg_temp": round(df["Temperature_C"].mean(), 1),
        "overdue_service": int(df["Service_Overdue"].sum()),
        "avg_battery": round(df["Battery_Usage_Percent"].mean(), 1),
    }
