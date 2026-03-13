# 🤖 AI Adoption Analytics Platform

> **Data Mining Course Project** — A production-ready, end-to-end analytics dashboard for analysing AI feature adoption patterns across enterprise clients.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io)
![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Project Overview

The **AI Adoption Analytics Platform** ingests synthetic client data and delivers a four-layer analytics pipeline:

| Layer | Technique | Output |
|---|---|---|
| **Descriptive** | RFM Metrics (Recency, Frequency, Monetary) | KPI cards, ranked table |
| **Diagnostic** | K-Means + Hierarchical Clustering | 3D scatter, dendrogram, silhouette score |
| **Diagnostic** | Cross-tab & Heatmap | Industry × Churn table, Usage heatmap |
| **Prescriptive** | Client Personas + What-If Simulator | Action playbooks, revenue uplift projections |

---

## 📁 Repository Structure

```
ai-adoption-analytics/
│
├── app.py                          # Main Streamlit dashboard
├── generate_data.py                # Synthetic dataset generator
├── ai_adoption_clients_250.csv     # Generated dataset (250 rows)
├── requirements.txt                # Minimal Python dependencies
├── README.md                       # This file
└── .streamlit/
    └── config.toml                 # Dark theme configuration
```

---

## 🚀 Local Setup

### Prerequisites
- Python 3.10 or higher
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/ai-adoption-analytics.git
cd ai-adoption-analytics

# 2. Create and activate a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # macOS/Linux
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Generate the synthetic dataset
python generate_data.py

# 5. Launch the dashboard
streamlit run app.py
```

The dashboard will open automatically at `http://localhost:8501`.

> **Note:** If `ai_adoption_clients_250.csv` is absent when the app starts, it will generate the data in-memory automatically — so the app is always deployable without the CSV file.

---

## ☁️ Deployment on Streamlit Cloud

### Step-by-step

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "feat: initial AI Adoption Analytics Platform"
   git remote add origin https://github.com/<your-username>/ai-adoption-analytics.git
   git push -u origin main
   ```

2. **Connect to Streamlit Cloud**
   - Visit [share.streamlit.io](https://share.streamlit.io)
   - Click **"New app"**
   - Select your GitHub repository and set **Main file path** to `app.py`
   - Click **"Deploy"**

3. **That's it.** The app auto-installs `requirements.txt` and launches.

> The `generate_data.py` script does **not** need to run on Streamlit Cloud — the dataset is either included in the repo or generated in-memory by `app.py`.

---

## 📊 Dataset Schema

| Column | Type | Description |
|---|---|---|
| `client_id` | string | Unique ID: C001 – C250 |
| `industry` | categorical | BFSI, Manufacturing, Healthcare, Retail, IT Services |
| `company_size` | categorical | Small, Medium, Large |
| `subscription_tier` | categorical | Basic, Pro, Enterprise |
| `ai_feature_usage_hours` | float | Hours of AI feature usage (0–95) |
| `contract_value` | float | Annual contract value ($20k–$250k) |
| `churn_status` | categorical | Active (70%), At-Risk (15%), Churned (15%) |
| `onboarding_date` | date | Client start date (Oct 2024 – Jan 2026) |
| `last_ai_usage_date` | date | Most recent AI feature usage date |

---

## 🧠 Analytics Deep-Dive

### RFM Metrics (computed automatically)
- **Recency** — Days since `last_ai_usage_date` (lower = more active)
- **Frequency** — `ai_feature_usage_hours` (higher = more engaged)
- **Monetary** — `contract_value` (higher = more valuable)

### K-Means Clustering
- Configurable K (3–7) via interactive slider
- StandardScaler normalisation applied before clustering
- Silhouette Score KPI shown in real-time

### Hierarchical Dendrogram
- Ward linkage on a 50-client random sample
- Built with `scipy.cluster.hierarchy` + native Plotly traces (no `figure_factory`)
- Colour-coded by merge height for readability

### What-If Revenue Simulator
Simplified linear model:
- **Discount impact**: `base_revenue × (discount% × 0.008)`
- **Workshop impact**: `workshop_budget_$ × 2.5`
- **Net uplift**: gross recovery minus workshop cost

---

## 🛠 Tech Stack

| Library | Purpose |
|---|---|
| `streamlit` | Dashboard framework |
| `pandas` | Data wrangling & RFM computation |
| `plotly` | Interactive charts (3D scatter, heatmap, waterfall, table) |
| `scikit-learn` | K-Means clustering, StandardScaler, Silhouette Score |
| `scipy` | Hierarchical clustering (Ward linkage) |
| `numpy` | Numerical operations |

---

## 📄 License

MIT © 2026 — Data Mining Course Project
