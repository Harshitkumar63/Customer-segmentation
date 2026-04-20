"""
utils.py — Utility functions for Customer Segmentation Studio.

• Insight generation (Mall & Retail)
• PCA dimensionality reduction
• Plot helpers (Plotly interactive charts)
"""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA


# ──────────────────────────────────────────────
# PCA helper
# ──────────────────────────────────────────────

def apply_pca(X: np.ndarray, n_components: int = 2):
    """
    Reduce X to `n_components` via PCA.

    Returns
    -------
    X_pca : np.ndarray
    pca   : PCA model
    explained_var : list[float]  (per‑component explained variance ratio)
    """
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X)
    explained_var = pca.explained_variance_ratio_.tolist()
    return X_pca, pca, explained_var


# ──────────────────────────────────────────────
# Interactive Plotly scatter
# ──────────────────────────────────────────────

def plot_clusters(X_2d: np.ndarray, labels: np.ndarray, title: str,
                  x_label: str = "Feature 1", y_label: str = "Feature 2") -> go.Figure:
    """
    Create a colour‑coded 2‑D scatter plot of clusters using Plotly.
    Noise points (label == -1) are shown in grey.
    """
    df_plot = pd.DataFrame({
        x_label: X_2d[:, 0],
        y_label: X_2d[:, 1],
        "Cluster": labels.astype(str),
    })

    # Sort so legend order is consistent
    df_plot = df_plot.sort_values("Cluster")

    # Build a colour palette — noise gets grey
    unique_labels = sorted(df_plot["Cluster"].unique(), key=lambda x: int(x))
    palette = px.colors.qualitative.Bold
    color_map = {}
    idx = 0
    for lbl in unique_labels:
        if lbl == "-1":
            color_map[lbl] = "#888888"
        else:
            color_map[lbl] = palette[idx % len(palette)]
            idx += 1

    fig = px.scatter(
        df_plot,
        x=x_label,
        y=y_label,
        color="Cluster",
        color_discrete_map=color_map,
        title=title,
        template="plotly_dark",
    )
    fig.update_traces(marker=dict(size=7, opacity=0.8, line=dict(width=0.5, color="white")))
    fig.update_layout(
        title_font_size=18,
        legend_title_text="Cluster",
        margin=dict(l=40, r=20, t=50, b=40),
        height=500,
    )
    return fig


# ──────────────────────────────────────────────
# Insight generators
# ──────────────────────────────────────────────

def generate_mall_insights(df_features: pd.DataFrame, labels: np.ndarray) -> list[str]:
    """
    Generate human‑readable insights for the Mall dataset.
    Uses cluster centroids of Annual Income & Spending Score.
    """
    df = df_features.copy()
    df["Cluster"] = labels

    insights: list[str] = []
    cluster_ids = sorted(df["Cluster"].unique())

    for cid in cluster_ids:
        if cid == -1:
            n = (df["Cluster"] == -1).sum()
            insights.append(f"🔘 **Noise** — {n} customers could not be assigned to any cluster.")
            continue

        subset = df[df["Cluster"] == cid]
        avg_income = subset["Annual Income (k$)"].mean()
        avg_spend = subset["Spending Score (1-100)"].mean()
        n = len(subset)

        # Classify income level
        if avg_income >= 70:
            income_tag = "high income"
        elif avg_income >= 40:
            income_tag = "medium income"
        else:
            income_tag = "low income"

        # Classify spending level
        if avg_spend >= 60:
            spend_tag = "high spending"
        elif avg_spend >= 35:
            spend_tag = "moderate spending"
        else:
            spend_tag = "low spending"

        # Actionable label
        if avg_income >= 70 and avg_spend >= 60:
            label = "💎 Premium / VIP customers"
        elif avg_income >= 70 and avg_spend < 35:
            label = "💰 High earners with low engagement — upsell opportunity"
        elif avg_income < 40 and avg_spend >= 60:
            label = "🛒 Budget‑conscious big spenders — loyalty programme candidates"
        elif avg_income < 40 and avg_spend < 35:
            label = "⚠️ Low income, low spending — minimal marketing ROI"
        else:
            label = "📊 Average customers — nurture segment"

        insights.append(
            f"**Cluster {cid}** ({n} customers) — {income_tag}, {spend_tag}. "
            f"Avg Income: ${avg_income:.0f}k, Avg Spend Score: {avg_spend:.0f}. ➜ {label}"
        )

    return insights


def generate_retail_insights(df_rfm: pd.DataFrame, labels: np.ndarray) -> list[str]:
    """
    Generate human‑readable insights for the Online Retail RFM dataset.
    """
    df = df_rfm.copy()
    df["Cluster"] = labels

    insights: list[str] = []
    cluster_ids = sorted(df["Cluster"].unique())

    for cid in cluster_ids:
        if cid == -1:
            n = (df["Cluster"] == -1).sum()
            insights.append(f"🔘 **Noise** — {n} customers could not be assigned to any cluster.")
            continue

        subset = df[df["Cluster"] == cid]
        avg_r = subset["Recency"].mean()
        avg_f = subset["Frequency"].mean()
        avg_m = subset["Monetary"].mean()
        n = len(subset)

        # RFM interpretation
        tags: list[str] = []

        if avg_r <= 30:
            tags.append("recently active")
        elif avg_r <= 90:
            tags.append("moderately recent")
        else:
            tags.append("inactive / churned")

        if avg_f >= 10:
            tags.append("highly frequent")
        elif avg_f >= 3:
            tags.append("moderate frequency")
        else:
            tags.append("low frequency")

        if avg_m >= 1000:
            tags.append("high monetary value 💎")
        elif avg_m >= 300:
            tags.append("moderate monetary value")
        else:
            tags.append("low monetary value")

        # Summary label
        if avg_r <= 30 and avg_f >= 10 and avg_m >= 1000:
            label = "🏆 Best customers — retain & reward"
        elif avg_r > 90 and avg_m < 300:
            label = "⚠️ At‑risk / lost customers — re‑engagement campaigns"
        elif avg_r <= 30 and avg_m >= 1000:
            label = "💰 High‑value recent buyers — prioritise"
        elif avg_f >= 10:
            label = "🔄 Loyal repeat buyers — cross‑sell opportunities"
        elif avg_r <= 60 and avg_m >= 300:
            label = "📈 Promising customers — nurture"
        else:
            label = "📊 Standard segment"

        rfm_str = f"Avg Recency: {avg_r:.0f} days, Avg Frequency: {avg_f:.1f}, Avg Monetary: ${avg_m:,.0f}"
        insights.append(
            f"**Cluster {cid}** ({n} customers) — {', '.join(tags)}. "
            f"{rfm_str}. ➜ {label}"
        )

    return insights
