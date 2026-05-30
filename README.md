# FleetIQ – Predictive Maintenance & Vehicle Health Intelligence

## Overview
FleetIQ is a Streamlit-based dashboard for predictive vehicle maintenance.
It analyses 2,000 vehicle records to surface risk alerts, maintenance
schedules, and AI-powered anomaly predictions.

## Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Plotly
- Scikit-learn
- Isolation Forest

---

## Project Structure

```
FLEETIQ/
├── components/
│
├── data/
│   ├── fleetiq_report.csv
│   └── vehicles.csv
│
├── Documentation/
│   ├── FleetIQ_Documentation.pdf
│   └── FleetIQ_Screenshot_Explanations.pdf
│
├── modules/
│   ├── ingestion.py      ← Data loading, cleaning, validation, preprocessing
│   ├── analytics.py      ← Risk scoring, health score calculation, Isolation Forest model
│   ├── alerts.py         ← Maintenance alert and recommendation generation
│   └── charts.py         ← Plotly charts and dashboard visualizations
│
├── venv/
│
├── app.py                ← Main Streamlit dashboard application
├── README.md             ← Project overview and setup instructions
└── requirements.txt      ← Project dependencies

```

## Setup & Run

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch dashboard
streamlit run app.py
```

Dashboard opens at **http://localhost:8501**

---

## Dataset

| Column | Type | Description |
|---|---|---|
| Vehicle_ID | str | Unique vehicle identifier (e.g. VH1058) |
| Distance_Travelled_KM | float | Total odometer reading |
| Battery_Usage_Percent | float | Current battery charge used % |
| Fuel_Usage_Liters | float | Daily fuel consumption |
| Idle_Duration_Hours | float | Hours spent idling |
| Temperature_C | float | Engine temperature in °C |
| Last_Service_Date | date | Date of last maintenance |
| Service_Count | int | Total services performed |
| Operational_Efficiency_Percent | float | Overall efficiency score |
| Maintenance_History | str | Most recent maintenance type |
| Operational_Pattern | str | Driving behaviour classification |
| Vehicle_Health_Score | int | 0–100 overall health |
| Risk_Status | str | Low / Medium / High |
| Maintenance_Alert | str | Yes / No |
| Recommendation | str | Suggested action |

**Dataset quality: EXCELLENT** — 2,000 rows, 300 unique vehicles, 0 missing
values, 0 duplicates, all columns present and correctly typed.

---

## Implementation Approach

### 1. Data Layer (`ingestion.py`)
- Loads CSV, validates required columns
- Parses dates, creates derived columns (`Days_Since_Service`, `Health_Bucket`)
- Supports CSV upload at runtime for any dataset matching the schema

### 2. Analytics Layer (`analytics.py`)

**Rule-Based Engine (60% weight)**
Applies 7 thresholds with point scores:
- Health < 40 → 40 pts
- Temperature > 90°C → 25 pts
- Battery > 85% → 20 pts
- Efficiency < 40% → 20 pts
- Service overdue (>90 days) → 30 pts
- Idle > 7 hrs → 15 pts
- Distance > 200,000 km → 10 pts

**ML Layer – Isolation Forest (40% weight)**
- Features: 8 numerical columns
- Contamination: 10% (configurable via slider)
- Output: `Is_Anomaly` flag + `Anomaly_Pct` severity score

**Combined Risk Score** = 0.60 × Rule Score + 0.40 × Anomaly Score

**Maintenance Urgency Prediction**
Maps risk × alert combinations to 5 urgency tiers (0–30 days).

### 3. Alert Engine (`alerts.py`)
Generates structured alerts from 7 rule conditions, sorted by severity.

### 4. Dashboard (`app.py`)
5 tabs: Overview · Alerts & Risk · Vehicle Analytics · AI Predictions · Data Table

---

## Key Observations

1. **63% of vehicles have active maintenance alerts** – fleet needs attention
2. **21.5% of records were classified as High Risk, indicating vehicles requiring immediate maintenance attention.**
3. **Temperature and health score are strongly inversely correlated**
4. **Frequent Idling and Aggressive Driving** are the most common risk-amplifying patterns
5. **Coolant Check and Tire Rotation** are the most common maintenance needs

---

## Future Enhancements

- [ ] Real-time OBD-II / telematics data integration
- [ ] Prophet / ARIMA time-series forecasting per vehicle
- [ ] Multi-vehicle trend comparison charts
- [ ] Automated email/SMS alert dispatch
- [ ] Maintenance cost estimation module
- [ ] Map view of fleet location with risk overlay
- [ ] Role-based access (fleet manager vs mechanic view)


## Conclusion

FleetIQ successfully demonstrates a practical Predictive Maintenance and Vehicle Health Intelligence solution by combining rule-based analytics, anomaly detection, and interactive dashboard visualizations. The system helps identify maintenance risks, monitor vehicle health, generate actionable recommendations, and support preventive maintenance planning to reduce downtime and improve fleet efficiency.


---

