"""
clustering.py — Clustering algorithms for Customer Segmentation Studio.

Supported algorithms:
  • K‑Means
  • DBSCAN
  • Agglomerative (Hierarchical) Clustering

Each function returns a dict with keys:
  labels, model, n_clusters, silhouette
"""

import numpy as np
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.metrics import silhouette_score


def _safe_silhouette(X: np.ndarray, labels: np.ndarray) -> float | None:
    """Compute silhouette score only when there are ≥ 2 clusters
    and not all points belong to noise (label == -1)."""
    unique = set(labels)
    unique.discard(-1)  # ignore noise label from DBSCAN
    if len(unique) < 2:
        return None
    # Need at least 2 non‑noise samples per cluster for a valid score
    mask = labels != -1
    if mask.sum() < 2:
        return None
    return round(silhouette_score(X[mask], labels[mask]), 4)


# ──────────────────────────────────────────────
# K‑Means
# ──────────────────────────────────────────────

def run_kmeans(X: np.ndarray, k: int = 5) -> dict:
    """
    Run K‑Means clustering.

    Parameters
    ----------
    X : scaled feature matrix
    k : number of clusters

    Returns
    -------
    dict with keys: labels, model, n_clusters, silhouette, inertia
    """
    model = KMeans(n_clusters=k, n_init=10, random_state=42)
    labels = model.fit_predict(X)
    return {
        "labels": labels,
        "model": model,
        "n_clusters": k,
        "silhouette": _safe_silhouette(X, labels),
        "inertia": round(model.inertia_, 2),
    }


# ──────────────────────────────────────────────
# DBSCAN
# ──────────────────────────────────────────────

def run_dbscan(X: np.ndarray, eps: float = 0.5, min_samples: int = 5) -> dict:
    """
    Run DBSCAN clustering.

    Parameters
    ----------
    X : scaled feature matrix
    eps : maximum distance between neighbours
    min_samples : minimum samples to form a dense region

    Returns
    -------
    dict with keys: labels, model, n_clusters, silhouette, n_noise
    """
    model = DBSCAN(eps=eps, min_samples=min_samples)
    labels = model.fit_predict(X)
    unique = set(labels)
    unique.discard(-1)
    return {
        "labels": labels,
        "model": model,
        "n_clusters": len(unique),
        "silhouette": _safe_silhouette(X, labels),
        "n_noise": int((labels == -1).sum()),
    }


# ──────────────────────────────────────────────
# Hierarchical (Agglomerative)
# ──────────────────────────────────────────────

def run_hierarchical(X: np.ndarray, n_clusters: int = 5) -> dict:
    """
    Run Agglomerative Clustering.

    Parameters
    ----------
    X : scaled feature matrix
    n_clusters : number of clusters

    Returns
    -------
    dict with keys: labels, model, n_clusters, silhouette
    """
    model = AgglomerativeClustering(n_clusters=n_clusters)
    labels = model.fit_predict(X)
    return {
        "labels": labels,
        "model": model,
        "n_clusters": n_clusters,
        "silhouette": _safe_silhouette(X, labels),
    }
