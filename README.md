# IoT-ML-Cloud Production Intelligence Platform

**Real-Time Multiphase Flow Monitoring · 3-Tier Anomaly Detection · Regulatory Verification**

A Streamlit application implementing the integrated IoT-ML-Cloud framework for oil & gas production monitoring, as described in the thesis methodology (Chapters 1–3).

## Architecture

The application implements the three-layer architecture:

```
┌─────────────────────────────────────────────────────────────────┐
│  LAYER 3: CLOUD GOVERNANCE                                      │
│  ├── Automated Reconciliation (RPD vs API ±2% tolerance)        │
│  ├── Trust Index & Discrepancy Rate computation                 │
│  ├── Mass Balance Audit (GROSS ≈ NET + WATER)                   │
│  ├── Immutable Audit Trail (exportable CSV)                     │
│  └── SHAP Explainability for regulatory transparency            │
├─────────────────────────────────────────────────────────────────┤
│  LAYER 2: ML ANALYTICS                                          │
│  ├── Tier 1: Statistical (Z-Score + IQR) — edge-deployable     │
│  ├── Tier 2: Isolation Forest — unsupervised multivariate       │
│  ├── Tier 3: XGBoost Classifier — supervised + SHAP             │
│  └── SARIMAX(1,1,1)(1,0,1,7) — statistical forecasting         │
├─────────────────────────────────────────────────────────────────┤
│  LAYER 1: IoT SENSING                                           │
│  ├── Sensor stream simulator (learned from field data)          │
│  ├── 4 NNPCL channels: Alakiri, Cawthorne Ch 1/2/3             │
│  └── Fault injection: 6 real-world scenarios                    │
└─────────────────────────────────────────────────────────────────┘
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the application

```bash
streamlit run app.py
```

### 3. In the browser

1. **Upload** your `WORK-IoT-PTF-Updated.xlsx` file via the sidebar
2. Click **"Load Data & Train Models"** — this trains SARIMAX, Isolation Forest, and XGBoost on your real production data
3. Select a production channel (e.g., Alakiri)
4. Go to **Layer 1: IoT Monitor** tab and click **"Generate Data Points"**
5. Watch real ML models detect anomalies in real-time
6. Use **Fault Injection** in the sidebar to inject scenarios (equipment failure, water breakthrough, oil theft, etc.)

## ML Models (trained on your data)

| Model | Thesis Section | Purpose |
|-------|---------------|---------|
| **SARIMAX(1,1,1)(1,0,1,7)** | §3.5.1 | NET oil production forecasting with weekly seasonality |
| **Isolation Forest** | §3.5.3 | Unsupervised multivariate anomaly detection (200 trees) |
| **XGBoost Classifier** | §3.5.4 | Supervised anomaly classification with composite labels |
| **SHAP TreeExplainer** | §3.8.2 | Explainable AI — feature attribution for every decision |

## Fault Injection Scenarios

| Scenario | Thesis Reference | What happens |
|----------|-----------------|--------------|
| Equipment Failure | Test Case 2 (§3.9.2) | Progressive production collapse |
| Water Breakthrough | §3.4.2 BSW Analysis | Rapid BSW climb ~3%/tick |
| Gas Slugging | Test Case 2 (§3.9.2) | Flow spikes + pressure oscillation |
| Pressure Decline | §3.4.4 | Reservoir depletion pattern |
| Sensor Drift | §3.2 IoT Layer | Temperature sensor malfunction |
| Oil Theft / Bunkering | §1.2 (Nigerian context) | 8%/tick production loss |

## Key Metrics

| Metric | Equation | Thesis Reference |
|--------|----------|-----------------|
| Discrepancy Rate | DR = \|GROSS − FLOW_RATE\| / GROSS × 100 | Eq. 53, §3.6.1 |
| Trust Index | TI = (1 − DR/100) × PE × (1 − BSW/100) | Eq. 54, §3.6.2 |
| Mass Balance Dev | MB = \|GROSS − (NET + WATER)\| / GROSS × 100 | Eq. 55, §3.7.1 |
| Reconciliation RPD | RPD = \|ŷ − r\| / r × 100 | Eq. 59, §3.8.1 |

## Deployment

### Streamlit Cloud
1. Push this folder to a GitHub repo
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your repo and deploy

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501"]
```

### Flask (alternative)
The ML models are saved as `.pkl` files in the `models/` directory.
You can load them with `joblib.load()` and serve predictions via Flask:

```python
from ml_models import ProductionModels
model = ProductionModels.load("Alakiri", "models")
is_anomaly, prob = model.xgb_predict(feature_vector)
```

## File Structure

```
iot-ml-cloud-app/
├── app.py                 # Main Streamlit dashboard
├── data_processor.py      # Layer 1: Data ingestion & preprocessing
├── ml_models.py           # Layer 2: SARIMAX, Isolation Forest, XGBoost, SHAP
├── simulator.py           # IoT sensor stream simulator + fault injection
├── requirements.txt       # Python dependencies
├── README.md              # This file
└── models/                # Trained model artifacts (auto-generated)
```
