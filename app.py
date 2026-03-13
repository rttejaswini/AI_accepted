"""
app.py  –  AI Adoption Analytics Platform
A production-ready Streamlit dashboard for the Data Mining course project.
"""

import io
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import pdist

# ─────────────────────────────────────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Adoption Analytics Platform",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
#  CUSTOM CSS  – polished dark theme tweaks
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Sidebar */
    section[data-testid="stSidebar"] { background: #0d1117; }
    /* KPI cards */
    .kpi-card {
        background: linear-gradient(135deg, #1a1f2e 0%, #0f1520 100%);
        border: 1px solid #30363d;
        border-radius: 12px;
        padding: 1rem 1.4rem;
        text-align: center;
    }
    .kpi-value { font-size: 2rem; font-weight: 700; color: #58a6ff; margin: 0; }
    .kpi-label { font-size: 0.78rem; color: #8b949e; text-transform: uppercase;
                 letter-spacing: .08em; margin-top: .25rem; }
    /* Section headers */
    .section-header {
        font-size: 1.1rem; font-weight: 600; color: #c9d1d9;
        border-left: 3px solid #58a6ff;
        padding-left: .6rem; margin: 1rem 0 .6rem;
    }
    /* Divider */
    hr { border-color: #21262d; }
    /* Table */
    .dataframe thead th { background: #161b22 !important; color: #58a6ff !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
#  DATA LOADING  (with inline generation fallback)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Loading & computing RFM metrics…")
def load_data(path: str = "ai_adoption_clients_250.csv") -> pd.DataFrame:
    try:
        df = pd.read_csv(path)
    except FileNotFoundError:
        # Inline generation so the app works on Streamlit Cloud without
        # running generate_data.py first
        import random, os
        random.seed(42); np.random.seed(42)
        N = 250
        from datetime import datetime, timedelta
        industries   = ["BFSI","Manufacturing","Healthcare","Retail","IT Services"]
        sizes        = ["Small","Medium","Large"]
        tiers        = ["Basic","Pro","Enterprise"]
        industry_col = np.random.choice(industries, N, p=[0.25,0.20,0.20,0.20,0.15])
        size_col     = np.random.choice(sizes,      N, p=[0.35,0.40,0.25])
        tier_col     = np.random.choice(tiers,      N, p=[0.40,0.35,0.25])
        usage = []
        for _ in range(N):
            seg = np.random.choice(4, p=[0.20,0.30,0.30,0.20])
            usage.append(round(np.random.uniform([60,30,10,0][seg],[95,60,30,10][seg]),1))
        tier_base = {"Basic":(20000,60000),"Pro":(60000,130000),"Enterprise":(130000,250000)}
        cv = [round(np.random.uniform(*tier_base[t]),-3) for t in tier_col]
        churn = np.random.choice(["Active","At-Risk","Churned"],N,p=[0.70,0.15,0.15])
        ref = datetime(2026,3,14)
        start_ob = datetime(2024,10,1)
        delta_ob = (datetime(2026,1,31)-start_ob).days
        ob = [(start_ob+timedelta(days=int(np.random.randint(0,delta_ob)))).strftime("%d-%m-%Y") for _ in range(N)]
        lu_map = {"Active":(1,30),"At-Risk":(30,90),"Churned":(90,400)}
        lu = [(ref-timedelta(days=int(np.random.randint(*lu_map[s])))).strftime("%d-%m-%Y") for s in churn]
        df = pd.DataFrame({"client_id":[f"C{str(i).zfill(3)}"for i in range(1,N+1)],
                           "industry":industry_col,"company_size":size_col,
                           "subscription_tier":tier_col,"ai_feature_usage_hours":usage,
                           "contract_value":cv,"churn_status":churn,
                           "onboarding_date":ob,"last_ai_usage_date":lu})

    # ── Parse dates safely ───────────────────────────────────────────────────
    REF_DATE = pd.Timestamp("2026-03-14")
    df["onboarding_date"]    = pd.to_datetime(df["onboarding_date"],    format="%d-%m-%Y", errors="coerce")
    df["last_ai_usage_date"] = pd.to_datetime(df["last_ai_usage_date"], format="%d-%m-%Y", errors="coerce")

    # ── RFM Metrics ──────────────────────────────────────────────────────────
    df["Recency"]   = (REF_DATE - df["last_ai_usage_date"]).dt.days.fillna(999).astype(int)
    df["Frequency"] = df["ai_feature_usage_hours"].fillna(0)
    df["Monetary"]  = df["contract_value"].fillna(0)

    # ── Tenure ───────────────────────────────────────────────────────────────
    df["tenure_days"] = (REF_DATE - df["onboarding_date"]).dt.days.fillna(0).astype(int)

    return df


df = load_data()

# ─────────────────────────────────────────────────────────────────────────────
#  SIDEBAR FILTERS
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🤖 AI Adoption\n### Analytics Platform")
    st.markdown("---")
    st.markdown("**Global Filters**")

    sel_industry = st.multiselect(
        "Industry",
        options=sorted(df["industry"].unique()),
        default=sorted(df["industry"].unique()),
    )
    sel_size = st.multiselect(
        "Company Size",
        options=["Small", "Medium", "Large"],
        default=["Small", "Medium", "Large"],
    )
    sel_churn = st.multiselect(
        "Churn Status",
        options=["Active", "At-Risk", "Churned"],
        default=["Active", "At-Risk", "Churned"],
    )
    st.markdown("---")
    st.markdown(
        "<small style='color:#8b949e'>Data Mining Course · March 2026</small>",
        unsafe_allow_html=True,
    )

# ── Apply filters ────────────────────────────────────────────────────────────
mask = (
    df["industry"].isin(sel_industry)
    & df["company_size"].isin(sel_size)
    & df["churn_status"].isin(sel_churn)
)
dff = df[mask].copy()

if dff.empty:
    st.warning("No data matches the selected filters. Please adjust sidebar selections.")
    st.stop()

# ─────────────────────────────────────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("# 🤖 AI Adoption Analytics Platform")
st.markdown(
    "<p style='color:#8b949e;margin-top:-.5rem'>End-to-end analytics: Descriptive → Diagnostic → Prescriptive</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 1 — DESCRIPTIVE ANALYTICS (KPI row + RFM table)
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>📊 Descriptive Analytics — RFM Overview</div>", unsafe_allow_html=True)

k1, k2, k3, k4, k5, k6 = st.columns(6)
kpi_data = [
    (k1, len(dff),                                    "Total Clients"),
    (k2, f"${dff['Monetary'].sum()/1e6:.2f}M",        "Total Contract Value"),
    (k3, f"{dff['Frequency'].mean():.1f} hrs",        "Avg AI Usage"),
    (k4, f"{int(dff['Recency'].mean())} days",        "Avg Recency"),
    (k5, f"{(dff['churn_status']=='Active').sum()}",  "Active Clients"),
    (k6, f"{(dff['churn_status']=='Churned').sum()}", "Churned Clients"),
]
for col, val, label in kpi_data:
    with col:
        st.markdown(
            f"<div class='kpi-card'><p class='kpi-value'>{val}</p>"
            f"<p class='kpi-label'>{label}</p></div>",
            unsafe_allow_html=True,
        )

st.markdown("")

col_rfm, col_dist = st.columns([3, 2])

with col_rfm:
    st.markdown("**RFM Score Table (Top 15 by Monetary)**")
    rfm_display = (
        dff[["client_id","industry","churn_status","Recency","Frequency","Monetary","tenure_days"]]
        .sort_values("Monetary", ascending=False)
        .head(15)
        .reset_index(drop=True)
    )
    rfm_display["Monetary"] = rfm_display["Monetary"].apply(lambda x: f"${x:,.0f}")
    rfm_display.columns = ["Client","Industry","Status","Recency(d)","Freq(hrs)","Monetary","Tenure(d)"]
    st.dataframe(rfm_display, use_container_width=True, height=280)

with col_dist:
    st.markdown("**Churn Distribution**")
    churn_counts = dff["churn_status"].value_counts().reset_index()
    churn_counts.columns = ["Status", "Count"]
    fig_pie = px.pie(
        churn_counts, names="Status", values="Count",
        color="Status",
        color_discrete_map={"Active":"#238636","At-Risk":"#d29922","Churned":"#da3633"},
        hole=0.55,
    )
    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9", showlegend=True,
        margin=dict(t=10, b=10, l=10, r=10), height=240,
        legend=dict(orientation="h", yanchor="bottom", y=-0.15),
    )
    st.plotly_chart(fig_pie, use_container_width=True)

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 2 — DIAGNOSTIC: CLUSTERING
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>🔬 Diagnostic Analytics — Clustering</div>", unsafe_allow_html=True)

# ── KMeans ──────────────────────────────────────────────────────────────────
ctrl_col, sil_col = st.columns([4, 1])
with ctrl_col:
    k_clusters = st.slider("Number of K-Means Clusters (K)", min_value=3, max_value=7, value=4)

rfm_features = dff[["Recency", "Frequency", "Monetary"]].fillna(0)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(rfm_features)

km = KMeans(n_clusters=k_clusters, random_state=42, n_init=10)
dff = dff.copy()
dff["KMeans_Cluster"] = km.fit_predict(X_scaled)
sil = silhouette_score(X_scaled, dff["KMeans_Cluster"]) if len(dff) > k_clusters else 0.0

with sil_col:
    st.markdown(
        f"<div class='kpi-card' style='margin-top:1.6rem'>"
        f"<p class='kpi-value' style='color:#3fb950'>{sil:.3f}</p>"
        f"<p class='kpi-label'>Silhouette Score</p></div>",
        unsafe_allow_html=True,
    )

col_3d, col_dend = st.columns(2)

with col_3d:
    st.markdown("**3D RFM Scatter by Cluster**")
    fig_3d = px.scatter_3d(
        dff, x="Recency", y="Frequency", z="Monetary",
        color=dff["KMeans_Cluster"].astype(str),
        symbol="churn_status",
        hover_data=["client_id", "industry"],
        color_discrete_sequence=px.colors.qualitative.Bold,
        labels={"color": "Cluster"},
        opacity=0.82,
    )
    fig_3d.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9", margin=dict(t=10, b=10, l=0, r=0), height=420,
        scene=dict(
            xaxis=dict(backgroundcolor="#0d1117", gridcolor="#21262d", title="Recency"),
            yaxis=dict(backgroundcolor="#0d1117", gridcolor="#21262d", title="Freq (hrs)"),
            zaxis=dict(backgroundcolor="#0d1117", gridcolor="#21262d", title="Monetary ($)"),
        ),
        legend=dict(title="Cluster", font=dict(size=11)),
    )
    st.plotly_chart(fig_3d, use_container_width=True)

with col_dend:
    st.markdown("**Hierarchical Clustering Dendrogram**")
    # Use a sample for readability
    sample_n = min(50, len(dff))
    sample_idx = dff.sample(sample_n, random_state=42).index
    X_sample = X_scaled[dff.index.get_indexer(sample_idx)]
    labels_sample = dff.loc[sample_idx, "client_id"].tolist()

    Z = linkage(X_sample, method="ward")

    # Build dendrogram manually from linkage matrix using Plotly traces
    from scipy.cluster.hierarchy import dendrogram as sp_dendrogram
    dend = sp_dendrogram(Z, labels=labels_sample, no_plot=True, color_threshold=np.inf)

    # Colour palette for branches
    palette = ["#58a6ff","#3fb950","#f78166","#d2a8ff","#ffa657","#79c0ff","#56d364"]

    fig_dend = go.Figure()
    icoord = np.array(dend["icoord"])
    dcoord = np.array(dend["dcoord"])

    # Assign colour by distance level (5 buckets)
    max_d = dcoord.max()
    min_d = dcoord[dcoord > 0].min() if (dcoord > 0).any() else 0

    for i, (xs, ys) in enumerate(zip(icoord, dcoord)):
        # Pick colour based on the merge height
        merge_h = max(ys)
        bucket = int((merge_h - min_d) / ((max_d - min_d + 1e-9)) * (len(palette) - 1))
        colour = palette[min(bucket, len(palette) - 1)]
        fig_dend.add_trace(go.Scatter(
            x=xs, y=ys,
            mode="lines",
            line=dict(color=colour, width=1.5),
            hoverinfo="skip",
            showlegend=False,
        ))

    fig_dend.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9",
        xaxis=dict(showticklabels=False, showgrid=False, zeroline=False),
        yaxis=dict(title="Ward Distance", gridcolor="#21262d", zeroline=False),
        margin=dict(t=10, b=10, l=50, r=10), height=420,
    )
    st.plotly_chart(fig_dend, use_container_width=True)

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 3 — DIAGNOSTIC: ASSOCIATION PATTERNS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>🔗 Diagnostic Analytics — Patterns & Associations</div>", unsafe_allow_html=True)

col_ct, col_hm = st.columns(2)

with col_ct:
    st.markdown("**Industry × Churn Status — Cross-Tab**")

    ct = pd.crosstab(dff["industry"], dff["churn_status"])
    ct_pct = ct.div(ct.sum(axis=1), axis=0).round(3)  # row-normalised

    # Build a colour-coded Plotly table
    churn_cols = [c for c in ["Active", "At-Risk", "Churned"] if c in ct_pct.columns]
    ct_pct = ct_pct[churn_cols]

    cell_text  = [ct_pct[col].apply(lambda v: f"{v*100:.1f}%").tolist() for col in ct_pct.columns]
    cell_vals  = [ct_pct[col].tolist() for col in ct_pct.columns]
    color_maps = {"Active":"#238636","At-Risk":"#d29922","Churned":"#da3633"}

    def val_to_rgba(vals, base_hex, alpha_range=(0.15, 0.85)):
        import re
        r,g,b = tuple(int(base_hex.lstrip("#")[i:i+2],16) for i in (0,2,4))
        return [
            f"rgba({r},{g},{b},{alpha_range[0] + v*(alpha_range[1]-alpha_range[0])})"
            for v in vals
        ]

    cell_colors = [val_to_rgba(cv, color_maps.get(col,"#58a6ff")) for col, cv in zip(ct_pct.columns, cell_vals)]

    fig_ct = go.Figure(data=[go.Table(
        header=dict(
            values=["<b>Industry</b>"] + [f"<b>{c}</b>" for c in ct_pct.columns],
            fill_color="#161b22", font=dict(color="#58a6ff", size=13),
            align="center", height=32,
        ),
        cells=dict(
            values=[ct_pct.index.tolist()] + cell_text,
            fill_color=["#0d1117"] + cell_colors,
            font=dict(color="#c9d1d9", size=12),
            align="center", height=28,
        )
    )])
    fig_ct.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", margin=dict(t=5,b=5,l=5,r=5), height=280,
    )
    st.plotly_chart(fig_ct, use_container_width=True)

with col_hm:
    st.markdown("**Avg AI Usage (hrs) — Industry × Company Size**")

    pivot = (
        dff.groupby(["industry", "company_size"])["Frequency"]
        .mean()
        .unstack(fill_value=0)
        .round(1)
    )
    # Ensure all company sizes present
    for sz in ["Small", "Medium", "Large"]:
        if sz not in pivot.columns:
            pivot[sz] = 0
    pivot = pivot[["Small", "Medium", "Large"]]

    fig_hm = px.imshow(
        pivot,
        color_continuous_scale=[[0,"#0d1117"],[0.3,"#1a3a5c"],[0.7,"#1f6feb"],[1,"#58a6ff"]],
        text_auto=".1f",
        aspect="auto",
        labels=dict(x="Company Size", y="Industry", color="Avg Hrs"),
    )
    fig_hm.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9", coloraxis_showscale=True,
        margin=dict(t=10, b=10, l=10, r=10), height=280,
        xaxis=dict(side="bottom"),
    )
    fig_hm.update_traces(textfont=dict(color="white", size=13))
    st.plotly_chart(fig_hm, use_container_width=True)

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 4 — PRESCRIPTIVE ANALYTICS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>🎯 Prescriptive Analytics</div>", unsafe_allow_html=True)

# ── Persona definitions ───────────────────────────────────────────────────────
PERSONA_DEFS = {
    0: {
        "name": "🏆 Champions",
        "desc": "High usage, high value, recently active — your top advocates.",
        "actions": [
            "Offer co-marketing & case study partnerships to deepen loyalty.",
            "Upsell to Enterprise tier with custom SLA & dedicated CSM.",
            "Invite to an exclusive beta programme for upcoming AI features.",
        ],
    },
    1: {
        "name": "💡 Core Adopters",
        "desc": "Solid engagement with room to grow — prime expansion targets.",
        "actions": [
            "Run targeted workshops to unlock underused AI feature modules.",
            "Introduce a usage-based incentive tier (e.g. credits at 50 hrs).",
            "Schedule quarterly business reviews to surface new use-cases.",
        ],
    },
    2: {
        "name": "⚠️ At-Risk Casuals",
        "desc": "Low recent activity and declining usage — act before churn.",
        "actions": [
            "Trigger an automated re-engagement email sequence with tutorials.",
            "Assign a Customer Success playbook focused on quick-win use-cases.",
            "Offer a 30-day extension or discount to restart engagement.",
        ],
    },
    3: {
        "name": "🛑 Laggards",
        "desc": "Minimal usage, low monetary value, high churn probability.",
        "actions": [
            "Conduct a root-cause discovery call to identify adoption blockers.",
            "Provide a guided onboarding reset with 1-on-1 training sessions.",
            "Assess downgrade or right-sizing conversation to retain revenue.",
        ],
    },
    4: {
        "name": "🌱 Emerging Stars",
        "desc": "New clients ramping up — nurture early to build champions.",
        "actions": [
            "Fast-track into an onboarding accelerator programme.",
            "Pair with a Champion peer for peer-to-peer knowledge sharing.",
            "Set 90-day usage milestones with automated progress nudges.",
        ],
    },
    5: {
        "name": "💎 High-Value Dormant",
        "desc": "Large contracts but recent drop in AI usage — urgent attention.",
        "actions": [
            "Executive sponsor outreach within 48 hrs to understand blockers.",
            "Deliver a custom ROI impact report to reinforce platform value.",
            "Offer a complimentary AI Strategy Workshop to rekindle usage.",
        ],
    },
    6: {
        "name": "🔍 Explorers",
        "desc": "Diverse usage patterns — still discovering the platform's value.",
        "actions": [
            "Recommend a personalised feature adoption path based on industry.",
            "Share curated case studies from peers in the same sector.",
            "Engage with targeted in-app guidance and tooltip campaigns.",
        ],
    },
}

col_persona, col_simulator = st.columns(2)

with col_persona:
    st.markdown("**Client Personas — Cluster Playbook**")

    unique_clusters = sorted(dff["KMeans_Cluster"].unique())
    cluster_labels = {c: PERSONA_DEFS.get(c, {}).get("name", f"Cluster {c}") for c in unique_clusters}
    sel_cluster = st.selectbox(
        "Select Cluster",
        options=unique_clusters,
        format_func=lambda c: cluster_labels[c],
    )

    persona = PERSONA_DEFS.get(sel_cluster, {
        "name": f"Cluster {sel_cluster}",
        "desc": "Custom cluster identified by KMeans.",
        "actions": ["Review segment metrics.", "Define targeted outreach.", "Monitor response rates."],
    })

    cluster_df = dff[dff["KMeans_Cluster"] == sel_cluster]
    avg_r = cluster_df["Recency"].mean()
    avg_f = cluster_df["Frequency"].mean()
    avg_m = cluster_df["Monetary"].mean()
    n_clients = len(cluster_df)

    st.markdown(f"### {persona['name']}")
    st.markdown(f"<p style='color:#8b949e'>{persona['desc']}</p>", unsafe_allow_html=True)

    m1, m2, m3, m4 = st.columns(4)
    for col_, val_, lbl_ in [
        (m1, n_clients,       "Clients"),
        (m2, f"{avg_r:.0f}d", "Avg Recency"),
        (m3, f"{avg_f:.1f}h", "Avg Frequency"),
        (m4, f"${avg_m/1e3:.0f}k", "Avg Contract"),
    ]:
        with col_:
            st.markdown(
                f"<div class='kpi-card'><p class='kpi-value' style='font-size:1.3rem'>{val_}</p>"
                f"<p class='kpi-label'>{lbl_}</p></div>",
                unsafe_allow_html=True,
            )

    st.markdown("**Recommended Actions:**")
    for i, action in enumerate(persona["actions"], 1):
        st.markdown(f"**{i}.** {action}")

with col_simulator:
    st.markdown("**What-If Revenue Uplift Simulator**")

    at_risk_churned = dff[dff["churn_status"].isin(["At-Risk","Churned"])]
    n_salvageable   = len(at_risk_churned)
    base_revenue    = at_risk_churned["Monetary"].sum()

    sim1, sim2 = st.columns(2)
    with sim1:
        discount_pct = st.slider("Discount Offered (%)", 0, 30, 10)
    with sim2:
        workshop_budget = st.slider("Workshop Budget ($k)", 0, 100, 20)

    # Simple model: each % discount recovers 0.8% of churned revenue;
    # every $1k workshop spend recovers $2.5k in contract value
    recovered_from_discount  = base_revenue * (discount_pct * 0.008)
    recovered_from_workshops = (workshop_budget * 1000) * 2.5
    total_uplift             = recovered_from_discount + recovered_from_workshops
    net_uplift               = total_uplift - (workshop_budget * 1000)
    uplift_pct               = (total_uplift / (base_revenue + 1)) * 100

    st.markdown("")
    r1, r2, r3 = st.columns(3)
    for col_, val_, lbl_, color_ in [
        (r1, f"${total_uplift/1e3:.1f}k", "Projected Uplift",    "#3fb950"),
        (r2, f"{uplift_pct:.1f}%",        "Revenue Recovery %",  "#58a6ff"),
        (r3, f"${net_uplift/1e3:.1f}k",   "Net Uplift (after cost)", "#d2a8ff"),
    ]:
        with col_:
            st.markdown(
                f"<div class='kpi-card'><p class='kpi-value' style='color:{color_};font-size:1.4rem'>{val_}</p>"
                f"<p class='kpi-label'>{lbl_}</p></div>",
                unsafe_allow_html=True,
            )

    st.markdown("")

    # Waterfall chart
    wf_labels  = ["At-Risk / Churned Revenue", "Discount Impact", "Workshop Impact", "Projected Recovery"]
    wf_values  = [base_revenue, recovered_from_discount, recovered_from_workshops, 0]
    wf_measure = ["absolute","relative","relative","total"]
    wf_text    = [f"${v/1e3:.1f}k" for v in wf_values]

    fig_wf = go.Figure(go.Waterfall(
        orientation="v",
        measure=wf_measure,
        x=wf_labels,
        y=[base_revenue, recovered_from_discount, recovered_from_workshops,
           base_revenue + recovered_from_discount + recovered_from_workshops],
        text=wf_text,
        textposition="outside",
        decreasing=dict(marker_color="#da3633"),
        increasing=dict(marker_color="#238636"),
        totals=dict(marker_color="#1f6feb"),
        connector=dict(line=dict(color="#30363d", width=1)),
    ))
    fig_wf.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9", showlegend=False,
        margin=dict(t=30, b=10, l=10, r=10), height=260,
        yaxis=dict(gridcolor="#21262d", tickformat="$,.0f"),
        xaxis=dict(gridcolor="#21262d"),
    )
    st.plotly_chart(fig_wf, use_container_width=True)

st.markdown("---")

# ─────────────────────────────────────────────────────────────────────────────
#  SECTION 5 — EXPORT
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("<div class='section-header'>📥 Export — At-Risk Outreach List</div>", unsafe_allow_html=True)

exp_left, exp_right = st.columns([3, 1])

with exp_left:
    export_df = (
        df[df["churn_status"].isin(["At-Risk", "Churned"])]
        .sort_values(["churn_status", "Monetary"], ascending=[True, False])
        .head(50)
        .copy()
    )

    def recommend_action(row):
        if row["churn_status"] == "Churned":
            return "Win-back call + 20% renewal discount"
        elif row["ai_feature_usage_hours"] < 10:
            return "Onboarding reset + 1-on-1 training session"
        elif row["ai_feature_usage_hours"] < 30:
            return "Re-engagement email + feature tutorial"
        else:
            return "QBR with CSM + ROI impact report"

    export_df["recommended_action"] = export_df.apply(recommend_action, axis=1)
    export_df["onboarding_date"]    = export_df["onboarding_date"].dt.strftime("%d-%m-%Y")
    export_df["last_ai_usage_date"] = export_df["last_ai_usage_date"].dt.strftime("%d-%m-%Y")

    st.dataframe(
        export_df[["client_id","industry","company_size","subscription_tier",
                   "churn_status","Recency","Frequency","Monetary","recommended_action"]]
        .rename(columns={"Recency":"Recency(d)","Frequency":"Freq(hrs)","Monetary":"Contract($)"}),
        use_container_width=True,
        height=260,
    )

with exp_right:
    st.markdown("")
    st.markdown("")
    csv_buffer = io.StringIO()
    export_df.to_csv(csv_buffer, index=False)
    st.download_button(
        label="⬇️  Download CSV (Top 50 At-Risk)",
        data=csv_buffer.getvalue(),
        file_name="at_risk_outreach_list.csv",
        mime="text/csv",
        use_container_width=True,
    )
    st.markdown(
        f"<p style='color:#8b949e;font-size:.8rem;margin-top:.5rem'>"
        f"{len(export_df)} clients · includes recommended action column</p>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
#  FOOTER
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#30363d;font-size:.75rem'>"
    "AI Adoption Analytics Platform · Data Mining Course Project · Built with Streamlit + Plotly</p>",
    unsafe_allow_html=True,
)
