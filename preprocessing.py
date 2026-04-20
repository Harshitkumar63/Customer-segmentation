"""
preprocessing.py — Data loading & preprocessing for Customer Segmentation Studio.

Handles:
  • Mall Customers dataset: selects Annual Income & Spending Score, scales.
  • Online Retail dataset: cleans rows, engineers RFM features, scales.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler


# ──────────────────────────────────────────────
# Mall Customers
# ──────────────────────────────────────────────

def load_mall_data(path: str = "Data/Mall_Customers.csv") -> pd.DataFrame:
    """Load the raw Mall Customers CSV."""
    df = pd.read_csv(path)
    return df


def preprocess_mall(df: pd.DataFrame):
    """
    Extract features and scale.

    Returns
    -------
    X_scaled : np.ndarray   – Scaled feature matrix
    scaler   : StandardScaler
    feature_names : list[str]
    df_features : pd.DataFrame – Original (un‑scaled) feature columns
    """
    feature_cols = ["Annual Income (k$)", "Spending Score (1-100)"]
    df_features = df[feature_cols].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_features)

    return X_scaled, scaler, feature_cols, df_features


# ──────────────────────────────────────────────
# Online Retail  (RFM engineering)
# ──────────────────────────────────────────────

def load_retail_data(path: str = "Data/online_retail.csv") -> pd.DataFrame:
    """Load the raw Online Retail CSV (latin‑1 encoded)."""
    df = pd.read_csv(path, encoding="latin1")
    return df


def preprocess_retail(df: pd.DataFrame):
    """
    Clean data → build RFM features → scale.

    Cleaning rules
    • Drop rows where CustomerID is null
    • Remove duplicate rows
    • Remove rows with Quantity ≤ 0

    RFM features (grouped by CustomerID)
    • Recency   – days since last purchase (relative to max date in data)
    • Frequency – number of unique invoices
    • Monetary  – total revenue (Quantity × UnitPrice)

    Returns
    -------
    X_scaled : np.ndarray
    scaler   : StandardScaler
    feature_names : list[str]
    df_rfm : pd.DataFrame – un‑scaled RFM table indexed by CustomerID
    """
    # --- cleaning ---
    df = df.dropna(subset=["CustomerID"])
    df = df.drop_duplicates()
    df = df[df["Quantity"] > 0].copy()

    # Parse dates
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], format="mixed", dayfirst=True)
    df["TotalPrice"] = df["Quantity"] * df["UnitPrice"]

    # Reference point: one day after the last invoice date
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)

    # --- RFM aggregation ---
    rfm = df.groupby("CustomerID").agg(
        Recency=("InvoiceDate", lambda x: (snapshot_date - x.max()).days),
        Frequency=("InvoiceNo", "nunique"),
        Monetary=("TotalPrice", "sum"),
    ).reset_index()

    # Remove outliers (above 99th percentile) for cleaner clusters
    for col in ["Recency", "Frequency", "Monetary"]:
        q99 = rfm[col].quantile(0.99)
        rfm = rfm[rfm[col] <= q99]

    df_rfm = rfm[["Recency", "Frequency", "Monetary"]].copy()
    feature_cols = ["Recency", "Frequency", "Monetary"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_rfm)

    return X_scaled, scaler, feature_cols, rfm
