"""
generate_data.py
Generates ai_adoption_clients_250.csv with synthetic but realistic data
for the AI Adoption Analytics Platform dashboard.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

random.seed(42)
np.random.seed(42)

N = 250

# ── client_id ────────────────────────────────────────────────────────────────
client_ids = [f"C{str(i).zfill(3)}" for i in range(1, N + 1)]

# ── categorical columns ───────────────────────────────────────────────────────
industries     = ["BFSI", "Manufacturing", "Healthcare", "Retail", "IT Services"]
company_sizes  = ["Small", "Medium", "Large"]
sub_tiers      = ["Basic", "Pro", "Enterprise"]

industry_col      = np.random.choice(industries,     N, p=[0.25, 0.20, 0.20, 0.20, 0.15])
company_size_col  = np.random.choice(company_sizes,  N, p=[0.35, 0.40, 0.25])
sub_tier_col      = np.random.choice(sub_tiers,      N, p=[0.40, 0.35, 0.25])

# ── ai_feature_usage_hours — clustered ───────────────────────────────────────
# Champions ~60-95, Core Users ~30-60, Casuals ~10-30, Laggards ~0-10
cluster_weights = [0.20, 0.30, 0.30, 0.20]
usage_hours = []
for _ in range(N):
    seg = np.random.choice(4, p=cluster_weights)
    if seg == 0:
        usage_hours.append(round(np.random.uniform(60, 95), 1))
    elif seg == 1:
        usage_hours.append(round(np.random.uniform(30, 60), 1))
    elif seg == 2:
        usage_hours.append(round(np.random.uniform(10, 30), 1))
    else:
        usage_hours.append(round(np.random.uniform(0, 10), 1))

# ── contract_value — correlated with subscription tier ───────────────────────
tier_base = {"Basic": (20_000, 60_000), "Pro": (60_000, 130_000), "Enterprise": (130_000, 250_000)}
contract_values = []
for tier in sub_tier_col:
    lo, hi = tier_base[tier]
    contract_values.append(round(np.random.uniform(lo, hi), -3))   # round to nearest $1k

# ── churn_status ─────────────────────────────────────────────────────────────
churn_col = np.random.choice(
    ["Active", "At-Risk", "Churned"], N, p=[0.70, 0.15, 0.15]
)

# ── onboarding_date: Oct 2024 – Jan 2026, formatted DD-MM-YYYY ───────────────
start_ob = datetime(2024, 10, 1)
end_ob   = datetime(2026, 1, 31)
delta_ob = (end_ob - start_ob).days

onboarding_dates = [
    (start_ob + timedelta(days=int(np.random.randint(0, delta_ob)))).strftime("%d-%m-%Y")
    for _ in range(N)
]

# ── last_ai_usage_date — relative to churn status ────────────────────────────
ref_date = datetime(2026, 3, 14)          # "today" reference
last_usage_dates = []
for status in churn_col:
    if status == "Active":
        days_ago = int(np.random.randint(1, 30))
    elif status == "At-Risk":
        days_ago = int(np.random.randint(30, 90))
    else:  # Churned
        days_ago = int(np.random.randint(90, 400))
    last_usage_dates.append(
        (ref_date - timedelta(days=days_ago)).strftime("%d-%m-%Y")
    )

# ── assemble dataframe ────────────────────────────────────────────────────────
df = pd.DataFrame({
    "client_id":              client_ids,
    "industry":               industry_col,
    "company_size":           company_size_col,
    "subscription_tier":      sub_tier_col,
    "ai_feature_usage_hours": usage_hours,
    "contract_value":         contract_values,
    "churn_status":           churn_col,
    "onboarding_date":        onboarding_dates,
    "last_ai_usage_date":     last_usage_dates,
})

out_path = "ai_adoption_clients_250.csv"
df.to_csv(out_path, index=False)
print(f"✅  Dataset saved → {out_path}  ({len(df)} rows × {len(df.columns)} cols)")
print(df.head(5).to_string())
