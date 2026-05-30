"""
alerts.py
---------
Generates structured alert objects and actionable recommendations
from the enriched DataFrame produced by analytics.py.
"""

import pandas as pd
from dataclasses import dataclass, field
from typing import List


@dataclass
class Alert:
    vehicle_id: str
    severity: str          # "Critical" | "Warning" | "Info"
    category: str          # e.g. "Engine", "Battery", "Service"
    message: str
    recommendation: str
    icon: str              # emoji for display


def generate_alerts(df: pd.DataFrame) -> List[Alert]:
    """Return a list of Alert objects for every vehicle needing attention."""
    alerts: List[Alert] = []

    for _, row in df.iterrows():
        vid = row["Vehicle_ID"]

        # Critical temperature
        if row["Temperature_C"] > 90:
            alerts.append(Alert(
                vehicle_id=vid,
                severity="Critical",
                category="Engine Heat",
                message=f"Temperature critical at {row['Temperature_C']:.1f}°C",
                recommendation="Inspect cooling system immediately. Do not operate until resolved.",
                icon="🌡️",
            ))

        # Very low health score
        if row["Vehicle_Health_Score"] < 40:
            alerts.append(Alert(
                vehicle_id=vid,
                severity="Critical",
                category="Vehicle Health",
                message=f"Health score dangerously low: {row['Vehicle_Health_Score']}",
                recommendation="Pull vehicle from service. Full diagnostic inspection required.",
                icon="🚨",
            ))

        # High anomaly detected by ML
        if row.get("Is_Anomaly", False) and row["Risk_Status"] == "High":
            alerts.append(Alert(
                vehicle_id=vid,
                severity="Critical",
                category="Anomaly Detected",
                message="Unusual operational pattern flagged by predictive model",
                recommendation=row.get("Recommendation", "Perform complete diagnostics"),
                icon="🤖",
            ))

        # Battery high usage
        if row["Battery_Usage_Percent"] > 85:
            alerts.append(Alert(
                vehicle_id=vid,
                severity="Warning",
                category="Battery",
                message=f"Battery usage high: {row['Battery_Usage_Percent']:.1f}%",
                recommendation="Check battery health and cooling system.",
                icon="🔋",
            ))

        # High idle
        if row["Idle_Duration_Hours"] > 7:
            alerts.append(Alert(
                vehicle_id=vid,
                severity="Warning",
                category="Idle Duration",
                message=f"Excessive idling: {row['Idle_Duration_Hours']:.1f} hrs",
                recommendation="Review driver behaviour. Excessive idle increases wear and fuel cost.",
                icon="⏱️",
            ))

        # Low efficiency
        if row["Operational_Efficiency_Percent"] < 40:
            alerts.append(Alert(
                vehicle_id=vid,
                severity="Warning",
                category="Efficiency",
                message=f"Operational efficiency low: {row['Operational_Efficiency_Percent']:.1f}%",
                recommendation="Inspect drivetrain and tyre pressure. Consider route optimisation.",
                icon="📉",
            ))

        # Service overdue
        if row.get("Service_Overdue", False):
            alerts.append(Alert(
                vehicle_id=vid,
                severity="Warning",
                category="Service Overdue",
                message=f"Service overdue by {row.get('Days_Since_Service', 'N/A')} days",
                recommendation="Schedule service immediately to avoid warranty or safety issues.",
                icon="🔧",
            ))

    # Sort: Critical first, then Warning, then Info
    order = {"Critical": 0, "Warning": 1, "Info": 2}
    alerts.sort(key=lambda a: order.get(a.severity, 3))
    return alerts


def alerts_to_dataframe(alerts: List[Alert]) -> pd.DataFrame:
    """Convert list of Alert objects to a pandas DataFrame for display."""
    return pd.DataFrame([
        {
            "Icon": a.icon,
            "Severity": a.severity,
            "Vehicle ID": a.vehicle_id,
            "Category": a.category,
            "Message": a.message,
            "Recommendation": a.recommendation,
        }
        for a in alerts
    ])
