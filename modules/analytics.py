"""
analytics.py
------------
Predictive analytics layer.
  1. Rule-based risk scoring (explainable, interpretable)
  2. Isolation Forest anomaly detection (ML layer)
  3. Maintenance prediction helpers
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# ── RULE-BASED RISK ENGINE ────────────────────────────────────────────────

RULE_WEIGHTS = {
    "low_health":        {"condition": lambda df: df["Vehicle_Health_Score"] < 40,  "score": 40},
    "high_temp":         {"condition": lambda df: df["Temperature_C"] > 90,          "score": 25},
    "low_battery":       {"condition": lambda df: df["Battery_Usage_Percent"] > 85,  "score": 20},
    "high_idle":         {"condition": lambda df: df["Idle_Duration_Hours"] > 7,      "score": 15},
    "low_efficiency":    {"condition": lambda df: df["Operational_Efficiency_Percent"] < 40, "score": 20},
    "overdue_service":   {"condition": lambda df: df["Service_Overdue"],              "score": 30},
    "high_distance":     {"condition": lambda df: df["Distance_Travelled_KM"] > 200000, "score": 10},
}


def compute_rule_score(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a `Rule_Risk_Score` column (0-160) based on weighted rule hits.
    Also returns which rules fired per row as a comma-separated string.
    """
    df = df.copy()
    df["Rule_Risk_Score"] = 0
    fired_rules = [[] for _ in range(len(df))]

    for name, rule in RULE_WEIGHTS.items():
        mask = rule["condition"](df)
        df.loc[mask, "Rule_Risk_Score"] += rule["score"]
        for i in df.index[mask]:
            fired_rules[df.index.get_loc(i)].append(name)

    df["Fired_Rules"] = [", ".join(r) if r else "none" for r in fired_rules]
    # Normalise to 0-100
    max_possible = sum(r["score"] for r in RULE_WEIGHTS.values())
    df["Rule_Risk_Score_Norm"] = (df["Rule_Risk_Score"] / max_possible * 100).round(1)
    return df


# ── ML ANOMALY DETECTION (Isolation Forest) ───────────────────────────────

FEATURE_COLS = [
    "Distance_Travelled_KM",
    "Battery_Usage_Percent",
    "Fuel_Usage_Liters",
    "Idle_Duration_Hours",
    "Temperature_C",
    "Service_Count",
    "Operational_Efficiency_Percent",
    "Vehicle_Health_Score",
]

# Human-readable labels for feature names shown in the UI
FEATURE_LABELS = {
    "Distance_Travelled_KM":          "High Distance",
    "Battery_Usage_Percent":          "Battery Usage",
    "Fuel_Usage_Liters":              "Fuel Consumption",
    "Idle_Duration_Hours":            "Idle Duration",
    "Temperature_C":                  "Engine Temp",
    "Service_Count":                  "Service Count",
    "Operational_Efficiency_Percent": "Low Efficiency",
    "Vehicle_Health_Score":           "Low Health Score",
}


def _get_triggered_features(X_scaled: np.ndarray, feature_cols: list, top_n: int = 3) -> list[str]:
    """
    For each row, return the top_n feature names with the highest absolute
    z-scores (i.e. the features deviating most from the mean).
    Returns a list of comma-separated strings, one per row.
    """
    results = []
    for row in X_scaled:
        abs_scores = np.abs(row)
        top_indices = np.argsort(abs_scores)[::-1][:top_n]
        labels = [FEATURE_LABELS.get(feature_cols[i], feature_cols[i]) for i in top_indices]
        results.append(", ".join(labels))
    return results


def run_anomaly_detection(df: pd.DataFrame, contamination: float = 0.1) -> pd.DataFrame:
    """
    Train an Isolation Forest on operational features.
    Adds columns:
      - `Anomaly_Score`      : raw decision function score (lower = more anomalous)
      - `Is_Anomaly`         : bool flag
      - `Anomaly_Pct`        : 0-100 anomaly severity (higher = worse)
      - `Triggered_Features` : top 3 features driving the anomaly (always present)
    """
    df = df.copy()

    # Only use feature cols that actually exist in the dataframe
    available_features = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available_features].fillna(df[available_features].median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    iso = IsolationForest(
        n_estimators=100,
        contamination=contamination,
        random_state=42,
        n_jobs=-1,
    )
    iso.fit(X_scaled)

    df["Anomaly_Score"] = iso.decision_function(X_scaled)
    df["Is_Anomaly"] = iso.predict(X_scaled) == -1   # -1 = anomaly in sklearn

    # Invert and normalise so 100 = most anomalous
    s = df["Anomaly_Score"]
    df["Anomaly_Pct"] = ((s.max() - s) / (s.max() - s.min()) * 100).round(1)

    # ── FIX: Always generate Triggered_Features for every row ──────────────
    # For anomalies: show the actual top deviating features
    # For normal vehicles: show "Normal Operation" as a safe fallback
    all_triggered = _get_triggered_features(X_scaled, available_features, top_n=3)
    df["Triggered_Features"] = [
        feat if is_anom else "Normal Operation"
        for feat, is_anom in zip(all_triggered, df["Is_Anomaly"])
    ]

    return df


# ── COMBINED RISK SCORE ───────────────────────────────────────────────────

def compute_combined_risk(df: pd.DataFrame) -> pd.DataFrame:
    """
    Blend rule-based score (60%) and ML anomaly score (40%) into a
    final `Combined_Risk_Score` (0-100) and `Predicted_Risk_Level`.
    """
    df = compute_rule_score(df)
    df = run_anomaly_detection(df)

    df["Combined_Risk_Score"] = (
        0.60 * df["Rule_Risk_Score_Norm"] +
        0.40 * df["Anomaly_Pct"]
    ).round(1)

    df["Predicted_Risk_Level"] = pd.cut(
        df["Combined_Risk_Score"],
        bins=[0, 33, 66, 100],
        labels=["Low", "Medium", "High"],
        include_lowest=True,
    )

    return df


# ── MAINTENANCE PREDICTION ────────────────────────────────────────────────

def predict_maintenance_urgency(df: pd.DataFrame) -> pd.DataFrame:
    """
    Assign a `Maintenance_Urgency` label and estimated days until
    service is required (`Est_Days_To_Service`).
    """
    df = df.copy()

    conditions = [
        (df["Risk_Status"] == "High") & df["Maintenance_Alert_Bool"],
        (df["Risk_Status"] == "High") & ~df["Maintenance_Alert_Bool"],
        (df["Risk_Status"] == "Medium") & df["Maintenance_Alert_Bool"],
        (df["Risk_Status"] == "Medium") & ~df["Maintenance_Alert_Bool"],
        df["Risk_Status"] == "Low",
    ]
    urgency_labels = [
        "Immediate Action",
        "Schedule Within 3 Days",
        "Schedule Within 7 Days",
        "Schedule Within 14 Days",
        "Routine – Within 30 Days",
    ]
    days_est = [0, 3, 7, 14, 30]

    df["Maintenance_Urgency"] = np.select(conditions, urgency_labels, default="Monitor")
    df["Est_Days_To_Service"] = np.select(conditions, days_est, default=30)

    # Guarantee Triggered_Features always exists even if called standalone
    if "Triggered_Features" not in df.columns:
        df["Triggered_Features"] = "N/A"

    return df


# ── TREND SIMULATION (for charts) ────────────────────────────────────────

def simulate_health_trend(df: pd.DataFrame, n_days: int = 30) -> pd.DataFrame:
    """
    Simulate a 30-day historical health score trend per vehicle
    by adding random walk noise. Returns a long-form DataFrame.
    """
    rng = np.random.default_rng(42)
    records = []
    sample = df.groupby("Vehicle_ID").first().reset_index()
    today = pd.Timestamp.today().normalize()

    for _, row in sample.iterrows():
        base = row["Vehicle_Health_Score"]
        noise = rng.normal(0, 2, n_days)
        scores = np.clip(np.cumsum(noise) + base - noise.sum() / 2, 10, 100)
        for i, score in enumerate(scores):
            records.append({
                "Vehicle_ID": row["Vehicle_ID"],
                "Date": today - pd.Timedelta(days=n_days - i - 1),
                "Health_Score": round(float(score), 1),
                "Risk_Status": row["Risk_Status"],
            })
    return pd.DataFrame(records)
