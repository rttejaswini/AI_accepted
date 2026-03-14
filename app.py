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

st.markdown("")
st.markdown("<div class='section-header'>🧩 Diagnostic Deep-Dive</div>", unsafe_allow_html=True)

tab_cluster, tab_churn, tab_segment, tab_time = st.tabs([
    "📦 Cluster Breakdown",
    "⚠️ Churn Driver Analysis",
    "🏭 Industry & Segment",
    "📅 Cohort & Tenure",
])

# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 — CLUSTER BREAKDOWN
# ══════════════════════════════════════════════════════════════════════════════
with tab_cluster:
    st.markdown("##### Cluster Comparison — Average RFM Metrics")

    # ── Cluster summary table ─────────────────────────────────────────────────
    cluster_summary = (
        dff.groupby("KMeans_Cluster")
        .agg(
            Clients=("client_id", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
            Pct_Churned=("churn_status", lambda x: (x == "Churned").mean() * 100),
            Pct_AtRisk=("churn_status", lambda x: (x == "At-Risk").mean() * 100),
        )
        .round(1)
        .reset_index()
    )
    cluster_summary.columns = [
        "Cluster", "Clients", "Avg Recency (d)",
        "Avg Freq (hrs)", "Avg Contract ($)", "% Churned", "% At-Risk"
    ]
    cluster_summary["Avg Contract ($)"] = cluster_summary["Avg Contract ($)"].apply(lambda x: f"${x:,.0f}")
    st.dataframe(cluster_summary, use_container_width=True, height=220)

    st.markdown("")
    cb_left, cb_right = st.columns(2)

    # ── Grouped bar: avg RFM per cluster ─────────────────────────────────────
    with cb_left:
        st.markdown("**Avg RFM Metrics per Cluster (normalised)**")
        cs_raw = (
            dff.groupby("KMeans_Cluster")[["Recency","Frequency","Monetary"]]
            .mean()
            .reset_index()
        )
        # Normalise each metric 0-1 for comparison
        for col in ["Recency","Frequency","Monetary"]:
            rng = cs_raw[col].max() - cs_raw[col].min()
            cs_raw[col + "_n"] = (cs_raw[col] - cs_raw[col].min()) / (rng + 1e-9)

        fig_bar_rfm = go.Figure()
        bar_colors = {"Recency_n":"#f78166","Frequency_n":"#3fb950","Monetary_n":"#58a6ff"}
        bar_names  = {"Recency_n":"Recency","Frequency_n":"Frequency","Monetary_n":"Monetary"}
        for metric, color in bar_colors.items():
            fig_bar_rfm.add_trace(go.Bar(
                x=cs_raw["KMeans_Cluster"].astype(str),
                y=cs_raw[metric],
                name=bar_names[metric],
                marker_color=color,
            ))
        fig_bar_rfm.update_layout(
            barmode="group",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",
            xaxis=dict(title="Cluster", gridcolor="#21262d"),
            yaxis=dict(title="Normalised Score (0–1)", gridcolor="#21262d"),
            legend=dict(orientation="h", y=1.12),
            margin=dict(t=30,b=30,l=40,r=10), height=320,
        )
        st.plotly_chart(fig_bar_rfm, use_container_width=True)

    # ── Radar / spider chart ──────────────────────────────────────────────────
    with cb_right:
        st.markdown("**Cluster Radar Chart — RFM + Churn Risk Profile**")
        radar_metrics = ["Recency_n","Frequency_n","Monetary_n"]
        # Add churn risk score
        churn_map = {"Active": 0, "At-Risk": 0.5, "Churned": 1.0}
        dff["churn_score"] = dff["churn_status"].map(churn_map)
        cs_radar = dff.groupby("KMeans_Cluster").agg(
            Recency_n=("Recency", "mean"),
            Frequency_n=("Frequency", "mean"),
            Monetary_n=("Monetary", "mean"),
            Churn_Risk=("churn_score", "mean"),
            Tenure_n=("tenure_days", "mean"),
        ).reset_index()
        # Normalise
        for col in ["Recency_n","Frequency_n","Monetary_n","Churn_Risk","Tenure_n"]:
            rng = cs_radar[col].max() - cs_radar[col].min()
            cs_radar[col] = (cs_radar[col] - cs_radar[col].min()) / (rng + 1e-9)

        categories = ["Recency","Frequency","Monetary","Churn Risk","Tenure"]
        radar_cols  = ["Recency_n","Frequency_n","Monetary_n","Churn_Risk","Tenure_n"]
        palette_radar = px.colors.qualitative.Bold

        fig_radar = go.Figure()
        for i, row in cs_radar.iterrows():
            vals = [row[c] for c in radar_cols]
            vals += [vals[0]]  # close polygon
            fig_radar.add_trace(go.Scatterpolar(
                r=vals,
                theta=categories + [categories[0]],
                fill="toself",
                name=f"Cluster {int(row['KMeans_Cluster'])}",
                line_color=palette_radar[i % len(palette_radar)],
                opacity=0.65,
            ))
        fig_radar.update_layout(
            polar=dict(
                bgcolor="#0d1117",
                radialaxis=dict(visible=True, gridcolor="#21262d", linecolor="#30363d",
                                tickfont=dict(color="#8b949e", size=9), range=[0,1]),
                angularaxis=dict(gridcolor="#21262d", linecolor="#30363d",
                                 tickfont=dict(color="#c9d1d9", size=11)),
            ),
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",
            legend=dict(orientation="h", y=-0.12),
            margin=dict(t=20,b=40,l=30,r=30), height=320,
        )
        st.plotly_chart(fig_radar, use_container_width=True)

    # ── Stacked bar: churn composition per cluster ────────────────────────────
    st.markdown("**Churn Status Composition per Cluster**")
    churn_comp = (
        dff.groupby(["KMeans_Cluster","churn_status"])
        .size().reset_index(name="Count")
    )
    churn_comp["Cluster"] = churn_comp["KMeans_Cluster"].astype(str)
    fig_stk = px.bar(
        churn_comp, x="Cluster", y="Count", color="churn_status",
        color_discrete_map={"Active":"#238636","At-Risk":"#d29922","Churned":"#da3633"},
        barmode="stack", text="Count",
    )
    fig_stk.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9",
        xaxis=dict(title="Cluster", gridcolor="#21262d"),
        yaxis=dict(title="Client Count", gridcolor="#21262d"),
        legend=dict(title="Churn Status", orientation="h", y=1.08),
        margin=dict(t=30,b=20,l=40,r=10), height=280,
    )
    fig_stk.update_traces(textposition="inside", textfont_color="white")
    st.plotly_chart(fig_stk, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 — CHURN DRIVER ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════
with tab_churn:
    st.markdown("##### Churn Driver Analysis — Feature Distribution by Churn Status")

    cd_l, cd_r = st.columns(2)

    # ── Box plots ─────────────────────────────────────────────────────────────
    with cd_l:
        st.markdown("**AI Usage Distribution by Churn Status**")
        fig_box_f = px.box(
            dff, x="churn_status", y="Frequency",
            color="churn_status",
            color_discrete_map={"Active":"#238636","At-Risk":"#d29922","Churned":"#da3633"},
            points="outliers",
            labels={"Frequency":"AI Usage (hrs)", "churn_status":"Status"},
        )
        fig_box_f.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", showlegend=False,
            xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"),
            margin=dict(t=10,b=20,l=40,r=10), height=300,
        )
        st.plotly_chart(fig_box_f, use_container_width=True)

    with cd_r:
        st.markdown("**Contract Value Distribution by Churn Status**")
        fig_box_m = px.box(
            dff, x="churn_status", y="Monetary",
            color="churn_status",
            color_discrete_map={"Active":"#238636","At-Risk":"#d29922","Churned":"#da3633"},
            points="outliers",
            labels={"Monetary":"Contract Value ($)", "churn_status":"Status"},
        )
        fig_box_m.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", showlegend=False,
            xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d", tickformat="$,.0f"),
            margin=dict(t=10,b=20,l=60,r=10), height=300,
        )
        st.plotly_chart(fig_box_m, use_container_width=True)

    cd_l2, cd_r2 = st.columns(2)

    # ── Recency box ───────────────────────────────────────────────────────────
    with cd_l2:
        st.markdown("**Recency Distribution by Churn Status**")
        fig_box_r = px.box(
            dff, x="churn_status", y="Recency",
            color="churn_status",
            color_discrete_map={"Active":"#238636","At-Risk":"#d29922","Churned":"#da3633"},
            points="outliers",
            labels={"Recency":"Days Since Last Usage", "churn_status":"Status"},
        )
        fig_box_r.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", showlegend=False,
            xaxis=dict(gridcolor="#21262d"), yaxis=dict(gridcolor="#21262d"),
            margin=dict(t=10,b=20,l=40,r=10), height=300,
        )
        st.plotly_chart(fig_box_r, use_container_width=True)

    # ── Feature importance proxy via mean-difference ──────────────────────────
    with cd_r2:
        st.markdown("**Churn Risk Factor Ranking (Mean Δ vs Active)**")
        active_means   = dff[dff["churn_status"]=="Active"][["Recency","Frequency","Monetary","tenure_days"]].mean()
        churned_means  = dff[dff["churn_status"]=="Churned"][["Recency","Frequency","Monetary","tenure_days"]].mean()
        at_risk_means  = dff[dff["churn_status"]=="At-Risk"][["Recency","Frequency","Monetary","tenure_days"]].mean()

        factors = ["Recency","Frequency","Monetary","Tenure"]
        keys    = ["Recency","Frequency","Monetary","tenure_days"]
        churned_delta  = [(churned_means[k]  - active_means[k]) / (active_means[k] + 1e-9) * 100 for k in keys]
        at_risk_delta  = [(at_risk_means[k]  - active_means[k]) / (active_means[k] + 1e-9) * 100 for k in keys]

        fig_feat = go.Figure()
        fig_feat.add_trace(go.Bar(
            y=factors, x=churned_delta, orientation="h", name="Churned vs Active",
            marker_color="#da3633", opacity=0.85,
        ))
        fig_feat.add_trace(go.Bar(
            y=factors, x=at_risk_delta, orientation="h", name="At-Risk vs Active",
            marker_color="#d29922", opacity=0.85,
        ))
        fig_feat.add_vline(x=0, line_color="#30363d", line_width=1)
        fig_feat.update_layout(
            barmode="group",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",
            xaxis=dict(title="% Difference vs Active", gridcolor="#21262d"),
            yaxis=dict(gridcolor="#21262d"),
            legend=dict(orientation="h", y=1.1),
            margin=dict(t=30,b=20,l=10,r=10), height=300,
        )
        st.plotly_chart(fig_feat, use_container_width=True)

    # ── Subscription tier × churn heatmap ────────────────────────────────────
    st.markdown("**Subscription Tier × Churn Status — Count Heatmap**")
    tier_churn = pd.crosstab(dff["subscription_tier"], dff["churn_status"])
    for c in ["Active","At-Risk","Churned"]:
        if c not in tier_churn.columns:
            tier_churn[c] = 0
    tier_churn = tier_churn[["Active","At-Risk","Churned"]]

    fig_tc_hm = px.imshow(
        tier_churn,
        color_continuous_scale=[[0,"#0d1117"],[0.4,"#7d3300"],[1,"#ffa657"]],
        text_auto=True, aspect="auto",
        labels=dict(x="Churn Status", y="Subscription Tier", color="Count"),
    )
    fig_tc_hm.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9", coloraxis_showscale=True,
        margin=dict(t=10,b=10,l=10,r=10), height=220,
    )
    fig_tc_hm.update_traces(textfont=dict(color="white", size=14))
    st.plotly_chart(fig_tc_hm, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 — INDUSTRY & SEGMENT BREAKDOWNS  (expanded layout)
# ══════════════════════════════════════════════════════════════════════════════
with tab_segment:

    # ── ROW 0: Segment-level KPIs ─────────────────────────────────────────────
    st.markdown("##### Segment Snapshot")
    seg_k1, seg_k2, seg_k3, seg_k4, seg_k5 = st.columns(5)
    top_industry   = dff.groupby("industry")["Monetary"].sum().idxmax()
    top_tier       = dff.groupby("subscription_tier")["Monetary"].sum().idxmax()
    highest_usage  = dff.groupby("industry")["Frequency"].mean().idxmax()
    highest_churn  = dff.groupby("industry").apply(lambda g: (g["churn_status"]=="Churned").mean()*100).idxmax()
    ent_share      = (dff["subscription_tier"]=="Enterprise").mean()*100
    for col_, val_, lbl_ in [
        (seg_k1, top_industry,              "Top Revenue Industry"),
        (seg_k2, top_tier,                  "Top Revenue Tier"),
        (seg_k3, highest_usage,             "Highest Avg Usage"),
        (seg_k4, highest_churn,             "Highest Churn Industry"),
        (seg_k5, f"{ent_share:.0f}%",       "Enterprise Share"),
    ]:
        with col_:
            st.markdown(
                f"<div class='kpi-card'><p class='kpi-value' style='font-size:1.2rem'>{val_}</p>"
                f"<p class='kpi-label'>{lbl_}</p></div>",
                unsafe_allow_html=True,
            )

    st.markdown("")

    # ── ROW 1: Tier mix  +  Violin ────────────────────────────────────────────
    st.markdown("---")
    st.markdown("##### Subscription & Usage Distribution by Industry")
    seg_r1_l, seg_r1_r = st.columns(2)

    with seg_r1_l:
        st.markdown("**Subscription Tier Mix by Industry — 100% Stacked**")
        tier_ind = (
            dff.groupby(["industry","subscription_tier"])
            .size().reset_index(name="Count")
        )
        # Compute row-pct
        tier_total = tier_ind.groupby("industry")["Count"].transform("sum")
        tier_ind["Pct"] = (tier_ind["Count"] / tier_total * 100).round(1)
        fig_tier = px.bar(
            tier_ind, x="industry", y="Pct", color="subscription_tier",
            color_discrete_map={"Basic":"#30363d","Pro":"#1f6feb","Enterprise":"#58a6ff"},
            barmode="stack",
            text=tier_ind["Pct"].apply(lambda v: f"{v:.0f}%"),
            labels={"industry":"Industry","Pct":"Share (%)","subscription_tier":"Tier"},
            custom_data=["Count"],
        )
        fig_tier.update_traces(
            textposition="inside", textfont_color="white",
            hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:.1f}%  (%{customdata[0]} clients)<extra></extra>",
        )
        fig_tier.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", yaxis_range=[0, 100],
            xaxis=dict(gridcolor="#21262d", tickangle=-20),
            yaxis=dict(gridcolor="#21262d", ticksuffix="%"),
            legend=dict(title="Tier", orientation="h", y=1.08),
            margin=dict(t=30,b=50,l=50,r=10), height=360,
        )
        st.plotly_chart(fig_tier, use_container_width=True)

    with seg_r1_r:
        st.markdown("**AI Usage Distribution by Industry — Violin + Box**")
        fig_vio = px.violin(
            dff, x="industry", y="Frequency", color="industry",
            color_discrete_sequence=px.colors.qualitative.Bold,
            box=True, points="outliers",
            labels={"Frequency":"AI Usage (hrs)","industry":"Industry"},
        )
        # Add mean markers
        means = dff.groupby("industry")["Frequency"].mean()
        for i, ind in enumerate(means.index):
            fig_vio.add_trace(go.Scatter(
                x=[ind], y=[means[ind]],
                mode="markers",
                marker=dict(symbol="diamond", size=10, color="white",
                            line=dict(color="#0d1117", width=1)),
                name="Mean", showlegend=(i == 0),
                legendgroup="mean",
            ))
        fig_vio.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", showlegend=False,
            xaxis=dict(gridcolor="#21262d", tickangle=-20),
            yaxis=dict(gridcolor="#21262d", title="AI Usage (hrs)"),
            margin=dict(t=10,b=60,l=50,r=10), height=360,
        )
        st.plotly_chart(fig_vio, use_container_width=True)

    # ── ROW 2: Contract heatmap  +  Treemap ──────────────────────────────────
    st.markdown("---")
    st.markdown("##### Revenue Concentration & Contract Value")
    seg_r2_l, seg_r2_r = st.columns([1, 1])

    with seg_r2_l:
        st.markdown("**Avg Contract Value ($) — Company Size × Subscription Tier**")
        cv_pivot = (
            dff.groupby(["company_size","subscription_tier"])["Monetary"]
            .mean().unstack(fill_value=0).round(0)
        )
        for t in ["Basic","Pro","Enterprise"]:
            if t not in cv_pivot.columns:
                cv_pivot[t] = 0
        cv_pivot = cv_pivot[["Basic","Pro","Enterprise"]]
        for s in ["Small","Medium","Large"]:
            if s not in cv_pivot.index:
                cv_pivot.loc[s] = 0
        cv_pivot = cv_pivot.loc[["Small","Medium","Large"]]

        # Annotate with formatted $ labels
        ann_text = cv_pivot.applymap(lambda v: f"${v/1e3:.0f}k" if v > 0 else "–")
        fig_cv_hm = px.imshow(
            cv_pivot,
            color_continuous_scale=[[0,"#0d1117"],[0.35,"#0e2a47"],[0.7,"#1f6feb"],[1,"#58a6ff"]],
            text_auto=False,
            aspect="auto",
            labels=dict(x="Subscription Tier", y="Company Size", color="Avg ($)"),
        )
        # Manually add annotations
        for r_idx, row_name in enumerate(cv_pivot.index):
            for c_idx, col_name in enumerate(cv_pivot.columns):
                fig_cv_hm.add_annotation(
                    x=c_idx, y=r_idx,
                    text=ann_text.loc[row_name, col_name],
                    showarrow=False,
                    font=dict(color="white", size=14, family="monospace"),
                )
        fig_cv_hm.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9", coloraxis_showscale=True,
            margin=dict(t=10,b=10,l=10,r=10), height=280,
        )
        st.plotly_chart(fig_cv_hm, use_container_width=True)

    with seg_r2_r:
        st.markdown("**Revenue Share — Industry → Company Size → Tier (Treemap)**")
        tree_df = (
            dff.groupby(["industry","company_size","subscription_tier"])["Monetary"]
            .sum().reset_index()
        )
        tree_df["Revenue_M"] = (tree_df["Monetary"] / 1e6).round(2)
        fig_tree = px.treemap(
            tree_df,
            path=["industry","company_size","subscription_tier"],
            values="Monetary",
            color="Revenue_M",
            color_continuous_scale=[[0,"#161b22"],[0.4,"#0e2a47"],[0.75,"#1f6feb"],[1,"#58a6ff"]],
            hover_data={"Revenue_M":":.2f"},
            labels={"Revenue_M":"Revenue ($M)"},
        )
        fig_tree.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",
            margin=dict(t=10,b=5,l=5,r=5), height=280,
            coloraxis_colorbar=dict(title="$M", tickformat=".1f"),
        )
        fig_tree.update_traces(
            textfont=dict(color="white", size=12),
            marker_line_color="#0d1117", marker_line_width=1.5,
        )
        st.plotly_chart(fig_tree, use_container_width=True)

    # ── ROW 3: Churn rate × industry bar  +  Usage × size grouped bar ────────
    st.markdown("---")
    st.markdown("##### Churn & Usage Benchmarks by Segment")
    seg_r3_l, seg_r3_r = st.columns(2)

    with seg_r3_l:
        st.markdown("**Churn & At-Risk Rate by Industry**")
        churn_by_ind = (
            dff.groupby("industry")
            .apply(lambda g: pd.Series({
                "Churned %": (g["churn_status"]=="Churned").mean()*100,
                "At-Risk %": (g["churn_status"]=="At-Risk").mean()*100,
                "Active %":  (g["churn_status"]=="Active").mean()*100,
            }))
            .reset_index()
            .sort_values("Churned %", ascending=True)
        )
        fig_churn_ind = go.Figure()
        for metric, color in [("Active %","#238636"),("At-Risk %","#d29922"),("Churned %","#da3633")]:
            fig_churn_ind.add_trace(go.Bar(
                y=churn_by_ind["industry"],
                x=churn_by_ind[metric],
                name=metric, orientation="h",
                marker_color=color,
                text=churn_by_ind[metric].apply(lambda v: f"{v:.0f}%"),
                textposition="inside", textfont_color="white",
            ))
        fig_churn_ind.update_layout(
            barmode="stack",
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",
            xaxis=dict(gridcolor="#21262d", ticksuffix="%", range=[0,100]),
            yaxis=dict(gridcolor="#21262d"),
            legend=dict(orientation="h", y=1.08),
            margin=dict(t=30,b=20,l=20,r=10), height=300,
        )
        st.plotly_chart(fig_churn_ind, use_container_width=True)

    with seg_r3_r:
        st.markdown("**Avg AI Usage (hrs) by Industry × Company Size**")
        usage_seg = (
            dff.groupby(["industry","company_size"])["Frequency"]
            .mean().round(1).reset_index()
        )
        fig_usage_seg = px.bar(
            usage_seg, x="industry", y="Frequency", color="company_size",
            barmode="group",
            color_discrete_map={"Small":"#30363d","Medium":"#1f6feb","Large":"#58a6ff"},
            text=usage_seg["Frequency"].apply(lambda v: f"{v:.1f}"),
            labels={"industry":"Industry","Frequency":"Avg Usage (hrs)","company_size":"Size"},
        )
        fig_usage_seg.update_traces(textposition="outside", textfont_color="#c9d1d9")
        fig_usage_seg.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",
            xaxis=dict(gridcolor="#21262d", tickangle=-20),
            yaxis=dict(gridcolor="#21262d", title="Avg Usage (hrs)"),
            legend=dict(title="Size", orientation="h", y=1.08),
            margin=dict(t=30,b=50,l=50,r=10), height=300,
        )
        st.plotly_chart(fig_usage_seg, use_container_width=True)

    # ── ROW 4: Full segment summary table ────────────────────────────────────
    st.markdown("---")
    st.markdown("##### Full Segment Summary Table")
    seg_summary = (
        dff.groupby(["industry","company_size","subscription_tier"])
        .agg(
            Clients=("client_id","count"),
            Avg_Usage=("Frequency","mean"),
            Avg_Contract=("Monetary","mean"),
            Total_Revenue=("Monetary","sum"),
            Churn_Rate=("churn_status", lambda x: (x=="Churned").mean()*100),
            AtRisk_Rate=("churn_status", lambda x: (x=="At-Risk").mean()*100),
        )
        .round(1)
        .reset_index()
        .sort_values(["Total_Revenue"], ascending=False)
    )
    seg_summary["Avg_Contract"]   = seg_summary["Avg_Contract"].apply(lambda v: f"${v:,.0f}")
    seg_summary["Total_Revenue"]  = seg_summary["Total_Revenue"].apply(lambda v: f"${v/1e3:.0f}k")
    seg_summary["Avg_Usage"]      = seg_summary["Avg_Usage"].apply(lambda v: f"{v:.1f} hrs")
    seg_summary["Churn_Rate"]     = seg_summary["Churn_Rate"].apply(lambda v: f"{v:.0f}%")
    seg_summary["AtRisk_Rate"]    = seg_summary["AtRisk_Rate"].apply(lambda v: f"{v:.0f}%")
    seg_summary.columns = [
        "Industry","Size","Tier","Clients",
        "Avg Usage","Avg Contract","Total Revenue","Churn %","At-Risk %"
    ]
    st.dataframe(seg_summary, use_container_width=True, height=320)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 — COHORT & TENURE ANALYSIS  (expanded layout)
# ══════════════════════════════════════════════════════════════════════════════
with tab_time:

    dff_t = dff.copy()
    dff_t["cohort_month"]  = dff_t["onboarding_date"].dt.to_period("M").astype(str)
    dff_t["cohort_quarter"]= dff_t["onboarding_date"].dt.to_period("Q").astype(str)

    tenure_bins   = [0, 90, 180, 270, 365, 9999]
    tenure_labels = ["<3 mo", "3–6 mo", "6–9 mo", "9–12 mo", "12+ mo"]
    dff_t["tenure_bucket"] = pd.cut(
        dff_t["tenure_days"], bins=tenure_bins, labels=tenure_labels, right=False
    )

    # ── ROW 0: Cohort-level KPIs ──────────────────────────────────────────────
    st.markdown("##### Cohort & Tenure Snapshot")
    n_cohorts     = dff_t["cohort_month"].nunique()
    newest_cohort = dff_t["cohort_month"].max()
    oldest_cohort = dff_t["cohort_month"].min()
    avg_tenure    = dff_t["tenure_days"].mean()
    best_cohort   = (
        dff_t.groupby("cohort_month")["Frequency"].mean().idxmax()
        if len(dff_t) > 0 else "–"
    )
    coh_k1, coh_k2, coh_k3, coh_k4, coh_k5 = st.columns(5)
    for col_, val_, lbl_ in [
        (coh_k1, n_cohorts,              "Total Cohorts"),
        (coh_k2, oldest_cohort,          "Earliest Cohort"),
        (coh_k3, newest_cohort,          "Latest Cohort"),
        (coh_k4, f"{avg_tenure:.0f} d",  "Avg Tenure"),
        (coh_k5, best_cohort,            "Highest-Usage Cohort"),
    ]:
        with col_:
            st.markdown(
                f"<div class='kpi-card'><p class='kpi-value' style='font-size:1.15rem'>{val_}</p>"
                f"<p class='kpi-label'>{lbl_}</p></div>",
                unsafe_allow_html=True,
            )

    st.markdown("")

    # ── ROW 1: Monthly cohort stacked bar + Churn-rate line ──────────────────
    st.markdown("---")
    st.markdown("##### Monthly Onboarding Cohorts")
    cohort_counts = (
        dff_t.groupby(["cohort_month","churn_status"])
        .size().reset_index(name="Count")
        .sort_values("cohort_month")
    )
    fig_cohort = px.bar(
        cohort_counts, x="cohort_month", y="Count", color="churn_status",
        color_discrete_map={"Active":"#238636","At-Risk":"#d29922","Churned":"#da3633"},
        barmode="stack", text="Count",
        labels={"cohort_month":"Onboarding Month","Count":"Clients","churn_status":"Status"},
    )
    fig_cohort.update_traces(textposition="inside", textfont_color="white", textfont_size=10)
    fig_cohort.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9",
        xaxis=dict(gridcolor="#21262d", tickangle=-40, title="Onboarding Month"),
        yaxis=dict(gridcolor="#21262d", title="Clients"),
        legend=dict(title="Status", orientation="h", y=1.08),
        margin=dict(t=30,b=80,l=50,r=10), height=340,
    )
    st.plotly_chart(fig_cohort, use_container_width=True)

    # ── ROW 2: Churn-rate line  +  Avg usage line per cohort ─────────────────
    cr_l, cr_r = st.columns(2)

    cohort_stats = (
        dff_t.groupby("cohort_month")
        .apply(lambda g: pd.Series({
            "churn_rate":   (g["churn_status"]=="Churned").mean()*100,
            "at_risk_rate": (g["churn_status"]=="At-Risk").mean()*100,
            "avg_usage":    g["Frequency"].mean(),
            "avg_contract": g["Monetary"].mean(),
            "n_clients":    len(g),
        }))
        .reset_index()
        .sort_values("cohort_month")
    )

    with cr_l:
        st.markdown("**Churn & At-Risk Rate by Onboarding Cohort**")
        fig_cr = go.Figure()
        fig_cr.add_trace(go.Scatter(
            x=cohort_stats["cohort_month"], y=cohort_stats["churn_rate"],
            mode="lines+markers", name="Churned %",
            line=dict(color="#da3633", width=2),
            marker=dict(size=7, symbol="circle"),
            fill="tozeroy", fillcolor="rgba(218,54,51,0.08)",
        ))
        fig_cr.add_trace(go.Scatter(
            x=cohort_stats["cohort_month"], y=cohort_stats["at_risk_rate"],
            mode="lines+markers", name="At-Risk %",
            line=dict(color="#d29922", width=2, dash="dot"),
            marker=dict(size=7, symbol="diamond"),
            fill="tozeroy", fillcolor="rgba(210,153,34,0.06)",
        ))
        fig_cr.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",
            xaxis=dict(gridcolor="#21262d", tickangle=-35, title="Cohort Month"),
            yaxis=dict(gridcolor="#21262d", title="Rate (%)", ticksuffix="%"),
            legend=dict(orientation="h", y=1.12),
            margin=dict(t=30,b=70,l=55,r=10), height=320,
        )
        st.plotly_chart(fig_cr, use_container_width=True)

    with cr_r:
        st.markdown("**Avg AI Usage & Avg Contract Value by Cohort**")
        fig_dual = go.Figure()
        fig_dual.add_trace(go.Bar(
            x=cohort_stats["cohort_month"], y=cohort_stats["avg_usage"],
            name="Avg Usage (hrs)",
            marker_color="#1f6feb", opacity=0.75,
            yaxis="y1",
        ))
        fig_dual.add_trace(go.Scatter(
            x=cohort_stats["cohort_month"], y=cohort_stats["avg_contract"],
            name="Avg Contract ($)",
            mode="lines+markers",
            line=dict(color="#ffa657", width=2),
            marker=dict(size=7),
            yaxis="y2",
        ))
        fig_dual.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",
            xaxis=dict(gridcolor="#21262d", tickangle=-35, title="Cohort Month"),
            yaxis=dict(gridcolor="#21262d", title="Avg Usage (hrs)", side="left"),
            yaxis2=dict(gridcolor="rgba(0,0,0,0)", title="Avg Contract ($)",
                        overlaying="y", side="right", tickformat="$,.0f"),
            legend=dict(orientation="h", y=1.12),
            margin=dict(t=30,b=70,l=55,r=65), height=320,
        )
        st.plotly_chart(fig_dual, use_container_width=True)

    # ── ROW 3: Tenure bucket bar  +  Scatter tenure vs usage ─────────────────
    st.markdown("---")
    st.markdown("##### Tenure Deep-Dive")
    ten_l, ten_r = st.columns(2)

    with ten_l:
        st.markdown("**Avg AI Usage & Churn Rate by Tenure Bucket**")
        tenure_stats = (
            dff_t.groupby("tenure_bucket", observed=True)
            .agg(
                avg_usage=("Frequency","mean"),
                churn_rate=("churn_status", lambda x: (x=="Churned").mean()*100),
                n=("client_id","count"),
            )
            .reset_index()
        )
        fig_ten = go.Figure()
        fig_ten.add_trace(go.Bar(
            x=tenure_stats["tenure_bucket"],
            y=tenure_stats["avg_usage"],
            name="Avg Usage (hrs)",
            marker_color="#1f6feb",
            text=tenure_stats["avg_usage"].round(1),
            textposition="outside", textfont_color="#c9d1d9",
            yaxis="y1",
        ))
        fig_ten.add_trace(go.Scatter(
            x=tenure_stats["tenure_bucket"],
            y=tenure_stats["churn_rate"],
            name="Churn Rate %",
            mode="lines+markers",
            line=dict(color="#da3633", width=2),
            marker=dict(size=9, symbol="diamond"),
            yaxis="y2",
        ))
        fig_ten.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",
            xaxis=dict(gridcolor="#21262d", title="Tenure Bucket"),
            yaxis=dict(gridcolor="#21262d", title="Avg Usage (hrs)", side="left"),
            yaxis2=dict(gridcolor="rgba(0,0,0,0)", title="Churn Rate (%)",
                        overlaying="y", side="right", ticksuffix="%"),
            legend=dict(orientation="h", y=1.12),
            margin=dict(t=30,b=30,l=55,r=65), height=320,
        )
        st.plotly_chart(fig_ten, use_container_width=True)

    with ten_r:
        st.markdown("**Tenure vs AI Usage — Bubble sized by Contract Value**")
        fig_scat = px.scatter(
            dff_t, x="tenure_days", y="Frequency",
            color="churn_status", size="Monetary",
            color_discrete_map={"Active":"#238636","At-Risk":"#d29922","Churned":"#da3633"},
            hover_data=["client_id","industry","subscription_tier"],
            opacity=0.72,
            labels={"tenure_days":"Tenure (days)","Frequency":"AI Usage (hrs)"},
            size_max=20,
        )
        # Add a linear trend line per churn group
        for status, color in [("Active","#3fb950"),("At-Risk","#e3b341"),("Churned","#f85149")]:
            sub = dff_t[dff_t["churn_status"]==status]
            if len(sub) > 2:
                m, b = np.polyfit(sub["tenure_days"], sub["Frequency"], 1)
                x_line = np.array([sub["tenure_days"].min(), sub["tenure_days"].max()])
                fig_scat.add_trace(go.Scatter(
                    x=x_line, y=m*x_line+b,
                    mode="lines",
                    line=dict(color=color, width=1.5, dash="dash"),
                    showlegend=False,
                ))
        fig_scat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font_color="#c9d1d9",
            xaxis=dict(gridcolor="#21262d", title="Tenure (days)"),
            yaxis=dict(gridcolor="#21262d", title="AI Usage (hrs)"),
            legend=dict(title="Status", orientation="h", y=1.1),
            margin=dict(t=30,b=20,l=50,r=10), height=320,
        )
        st.plotly_chart(fig_scat, use_container_width=True)

    # ── ROW 4: Quarterly cohort heatmap (cohort retention grid) ──────────────
    st.markdown("---")
    st.markdown("##### Quarterly Cohort Usage Heatmap")
    cohort_q_pivot = (
        dff_t.groupby(["cohort_quarter","tenure_bucket"], observed=True)["Frequency"]
        .mean()
        .unstack(fill_value=0)
        .round(1)
    )
    # Ensure all tenure buckets appear as columns
    for lb in tenure_labels:
        if lb not in cohort_q_pivot.columns:
            cohort_q_pivot[lb] = 0
    cohort_q_pivot = cohort_q_pivot[tenure_labels]

    fig_cohort_hm = px.imshow(
        cohort_q_pivot,
        color_continuous_scale=[[0,"#0d1117"],[0.3,"#0e2a47"],[0.65,"#1f6feb"],[1,"#58a6ff"]],
        text_auto=".1f", aspect="auto",
        labels=dict(x="Tenure Bucket", y="Onboarding Quarter", color="Avg Usage (hrs)"),
    )
    fig_cohort_hm.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font_color="#c9d1d9", coloraxis_showscale=True,
        margin=dict(t=10,b=10,l=10,r=10), height=300,
    )
    fig_cohort_hm.update_traces(textfont=dict(color="white", size=13))
    st.plotly_chart(fig_cohort_hm, use_container_width=True)
    st.markdown(
        "<p style='color:#8b949e;font-size:.78rem'>Each cell shows the average AI usage hours for clients "
        "from that onboarding quarter, measured within a given tenure window. "
        "Empty cells indicate no clients from that cohort in that tenure range.</p>",
        unsafe_allow_html=True,
    )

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
