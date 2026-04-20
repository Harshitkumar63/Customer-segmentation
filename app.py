"""
app.py — Customer Segmentation Studio
A Streamlit web app for interactive customer segmentation using K‑Means,
DBSCAN, and Hierarchical clustering with rich visualisation & insights.
"""

import streamlit as st
import pandas as pd
import numpy as np

from preprocessing import (
    load_mall_data, preprocess_mall,
    load_retail_data, preprocess_retail,
)
from clustering import run_kmeans, run_dbscan, run_hierarchical
from utils import apply_pca, plot_clusters, generate_mall_insights, generate_retail_insights


# ──────────────────────────────────────────────
# Page config & custom CSS
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="Customer Segmentation Studio",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject modern dark‑mode CSS
st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f0c29 0%, #1a1a2e 50%, #16213e 100%);
    color: #e0e0e0;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stSlider label,
section[data-testid="stSidebar"] .stNumberInput label {
    color: #c0c0ff !important;
    font-weight: 600;
}

/* ── Metric cards ── */
div[data-testid="stMetric"] {
    background: linear-gradient(135deg, #1e1e3f 0%, #2a2a5a 100%);
    border: 1px solid rgba(130, 130, 255, 0.15);
    border-radius: 12px;
    padding: 16px 20px;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25);
}
div[data-testid="stMetric"] label { color: #9e9eff !important; }
div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
    color: #ffffff !important;
    font-size: 1.8rem !important;
    font-weight: 700;
}

/* ── Headings ── */
h1 { font-weight: 800 !important; letter-spacing: -0.5px; }
h2, h3 { font-weight: 700 !important; }

/* ── DataFrames ── */
.stDataFrame { border-radius: 8px; overflow: hidden; }

/* ── Download button ── */
.stDownloadButton > button {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    padding: 0.5rem 1.5rem !important;
    transition: transform 0.2s ease, box-shadow 0.2s ease !important;
}
.stDownloadButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 25px rgba(102, 126, 234, 0.4) !important;
}

/* ── Divider ── */
hr { border-color: rgba(130,130,255,0.15) !important; }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Sidebar controls
# ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎯 Control Panel")
    st.markdown("---")

    # Dataset selector
    dataset = st.selectbox(
        "📂 Select Dataset",
        ["Mall Customers", "Online Retail (RFM)"],
        help="Choose a dataset to segment.",
    )

    st.markdown("---")

    # Algorithm selector
    algorithm = st.selectbox(
        "⚙️ Clustering Algorithm",
        ["K-Means", "DBSCAN", "Hierarchical"],
        help="Pick a clustering algorithm.",
    )

    st.markdown("---")
    st.markdown("### 🔧 Parameters")

    # Algorithm‑specific parameters
    if algorithm == "K-Means":
        k = st.slider("Number of clusters (k)", 2, 10, 5)
    elif algorithm == "DBSCAN":
        eps = st.slider("eps (neighbourhood radius)", 0.1, 3.0, 0.5, step=0.05)
        min_samples = st.slider("min_samples", 2, 20, 5)
    else:  # Hierarchical
        n_clusters = st.slider("Number of clusters", 2, 10, 5)

    st.markdown("---")

    # PCA toggle
    use_pca = st.toggle("🔀 Apply PCA (2‑D)", value=False,
                         help="Reduce features to 2 components via PCA before plotting.")

    st.markdown("---")
    run_btn = st.button("🚀 Run Clustering", use_container_width=True, type="primary")


# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────
st.markdown("""
# 🎯 Customer Segmentation Studio
> Explore, cluster, and understand your customers with interactive ML‑powered segmentation.
""")

st.markdown("---")


# ──────────────────────────────────────────────
# Data loading & preview
# ──────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def _load_and_preprocess_mall():
    raw = load_mall_data()
    X_scaled, scaler, feat_names, df_feat = preprocess_mall(raw)
    return raw, X_scaled, scaler, feat_names, df_feat


@st.cache_data(show_spinner=False)
def _load_and_preprocess_retail():
    raw = load_retail_data()
    X_scaled, scaler, feat_names, df_rfm = preprocess_retail(raw)
    return raw, X_scaled, scaler, feat_names, df_rfm


is_mall = dataset == "Mall Customers"

with st.spinner("Loading dataset…"):
    if is_mall:
        raw_df, X_scaled, scaler, feat_names, df_features = _load_and_preprocess_mall()
    else:
        raw_df, X_scaled, scaler, feat_names, df_features = _load_and_preprocess_retail()

# Dataset preview
st.markdown("## 📊 Dataset Preview")
col_info1, col_info2, col_info3 = st.columns(3)
col_info1.metric("Rows", f"{len(raw_df):,}")
col_info2.metric("Columns", f"{len(raw_df.columns)}")
col_info3.metric("Features Used", f"{len(feat_names)}")

with st.expander("🔍 View raw data sample", expanded=False):
    st.dataframe(raw_df.head(50), use_container_width=True)

if not is_mall:
    # Show RFM preview
    with st.expander("📋 Engineered RFM features", expanded=False):
        st.dataframe(df_features.head(50), use_container_width=True)

st.markdown("---")


# ──────────────────────────────────────────────
# Clustering execution
# ──────────────────────────────────────────────
if run_btn:
    with st.spinner("Running clustering — this may take a moment…"):
        # Optionally apply PCA
        if use_pca:
            X_input, pca_model, explained_var = apply_pca(X_scaled, n_components=2)
            x_label = f"PC 1 ({explained_var[0]*100:.1f}%)"
            y_label = f"PC 2 ({explained_var[1]*100:.1f}%)"
        else:
            X_input = X_scaled
            if X_input.shape[1] == 2:
                x_label, y_label = feat_names[0], feat_names[1]
            else:
                # For 3‑D data (RFM) without PCA, auto‑reduce for plotting
                X_plot, _, ev = apply_pca(X_scaled, n_components=2)
                x_label = f"PC 1 ({ev[0]*100:.1f}%)"
                y_label = f"PC 2 ({ev[1]*100:.1f}%)"

        # Run selected algorithm
        if algorithm == "K-Means":
            result = run_kmeans(X_input if use_pca else X_scaled, k)
        elif algorithm == "DBSCAN":
            result = run_dbscan(X_input if use_pca else X_scaled, eps, min_samples)
        else:
            result = run_hierarchical(X_input if use_pca else X_scaled, n_clusters)

        labels = result["labels"]

        # Prepare 2‑D data for plotting
        if use_pca or X_scaled.shape[1] == 2:
            X_2d = X_input if use_pca else X_scaled
        else:
            X_2d = X_plot  # auto‑PCA for plotting only

    # ── Metrics row ──
    st.markdown("## 📈 Clustering Results")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Algorithm", algorithm)
    m2.metric("Clusters Found", result["n_clusters"])
    sil = result["silhouette"]
    m3.metric("Silhouette Score", f"{sil:.4f}" if sil is not None else "N/A")
    if algorithm == "K-Means":
        m4.metric("Inertia", f"{result['inertia']:.0f}")
    elif algorithm == "DBSCAN":
        m4.metric("Noise Points", result["n_noise"])
    else:
        m4.metric("Linkage", "Ward")

    st.markdown("---")

    # ── Cluster visualisation ──
    st.markdown("## 🗺️ Cluster Visualisation")
    title = f"{algorithm} — {dataset}"
    fig = plot_clusters(X_2d, labels, title, x_label, y_label)
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # ── Cluster distribution ──
    st.markdown("## 📊 Cluster Distribution")
    cluster_counts = pd.Series(labels).value_counts().sort_index()
    cluster_counts.index = [f"Cluster {i}" if i != -1 else "Noise" for i in cluster_counts.index]

    import plotly.express as px
    fig_bar = px.bar(
        x=cluster_counts.index,
        y=cluster_counts.values,
        labels={"x": "Cluster", "y": "Count"},
        title="Customers per Cluster",
        template="plotly_dark",
        color=cluster_counts.index,
        color_discrete_sequence=px.colors.qualitative.Bold,
    )
    fig_bar.update_layout(
        showlegend=False,
        height=400,
        margin=dict(l=40, r=20, t=50, b=40),
    )
    st.plotly_chart(fig_bar, use_container_width=True)

    st.markdown("---")

    # ── Insights ──
    st.markdown("## 💡 Auto‑Generated Insights")
    if is_mall:
        insights = generate_mall_insights(df_features, labels)
    else:
        insights = generate_retail_insights(df_features, labels)

    for insight in insights:
        st.markdown(f"- {insight}")

    st.markdown("---")

    # ── Download clustered data ──
    st.markdown("## 📥 Download Clustered Data")
    df_download = df_features.copy()
    df_download["Cluster"] = labels
    csv = df_download.to_csv(index=False)
    st.download_button(
        label="⬇️  Download CSV",
        data=csv,
        file_name=f"clustered_{dataset.lower().replace(' ', '_')}.csv",
        mime="text/csv",
        use_container_width=True,
    )

else:
    # Placeholder when not yet run
    st.info("👈 Configure parameters in the sidebar and click **Run Clustering** to start.")
    st.markdown("""
    ### How it works
    1. **Select a dataset** — Mall Customers (demographic) or Online Retail (RFM-based).
    2. **Pick an algorithm** — K-Means, DBSCAN, or Hierarchical Clustering.
    3. **Tune parameters** — Adjust sliders to control cluster count & density thresholds.
    4. **Run** — Click the button to see interactive cluster plots, metrics, and AI‑generated insights.
    """)
