"""Clustering analytics integrating saved K-Means, DBSCAN, and StandardScaler."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

from src.config import CLUSTER_METADATA, MODEL_FEATURES
from src.data_loader import load_model
from src.feature_engineering import get_model_features


def load_clustering_models() -> dict[str, Any]:
    return {
        "kmeans": load_model("kmeans.pkl"),
        "dbscan": load_model("dbscan.pkl"),
        "scaler": load_model("scaler.pkl"),
    }


def assign_dbscan_nearest_core(
    dbscan_model: Any,
    Xs_fitted: np.ndarray,
    Xs_new: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Assign unseen/simulated standardized points to DBSCAN clusters via nearest core point.

    Ordinary DBSCAN has no predict() method. A point is assigned to the cluster of its
    nearest core sample if Euclidean distance <= eps; otherwise it is labeled -1 (noise).
    """
    if dbscan_model is None or not hasattr(dbscan_model, "core_sample_indices_"):
        raise ValueError("DBSCAN model with fitted core_sample_indices_ is required.")

    core_idx = dbscan_model.core_sample_indices_
    if len(core_idx) == 0:
        return np.full(len(Xs_new), -1, dtype=int), np.full(len(Xs_new), np.inf)

    core_points = (
        dbscan_model.components_
        if hasattr(dbscan_model, "components_") and len(dbscan_model.components_) == len(core_idx)
        else Xs_fitted[core_idx]
    )
    core_labels = dbscan_model.labels_[core_idx]

    dists = cdist(Xs_new, core_points, metric="euclidean")
    nearest_pos = dists.argmin(axis=1)
    min_dist = dists[np.arange(len(Xs_new)), nearest_pos]
    assigned = np.where(min_dist <= float(dbscan_model.eps), core_labels[nearest_pos], -1)
    return assigned.astype(int), min_dist


def build_clustering_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Compute PCA 2D projection, centroids, DBSCAN labels, and comparison tables."""
    models = load_clustering_models()
    scaler = models["scaler"]
    kmeans = models["kmeans"]
    dbscan = models["dbscan"]

    if df.empty or scaler is None or kmeans is None or dbscan is None:
        return {}

    X = get_model_features(df)
    Xs = scaler.transform(X)

    km_labels = kmeans.predict(Xs)
    if len(dbscan.labels_) == len(Xs):
        db_labels = dbscan.labels_.astype(int)
    else:
        db_labels, _ = assign_dbscan_nearest_core(dbscan, Xs, Xs)

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(Xs)

    out = df[["route_id", "route_short_name", "route_long_name"] + MODEL_FEATURES].copy()
    out["kmeans_cluster"] = km_labels
    out["kmeans_label"] = out["kmeans_cluster"].map(
        lambda c: CLUSTER_METADATA.get(int(c), {}).get("name", f"Cluster {c}")
    )
    out["dbscan_cluster"] = db_labels
    out["dbscan_label"] = np.where(
        out["dbscan_cluster"] == -1,
        "Noise / Outlier (-1)",
        "Density Cluster " + out["dbscan_cluster"].astype(str),
    )
    out["pca_1"] = coords[:, 0]
    out["pca_2"] = coords[:, 1]

    # Centroids in original feature units
    centroids_orig = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=MODEL_FEATURES,
    )
    centroids_orig.insert(0, "cluster_id", range(len(centroids_orig)))
    centroids_orig.insert(
        1,
        "cluster_label",
        centroids_orig["cluster_id"].map(lambda c: CLUSTER_METADATA.get(int(c), {}).get("name", f"Cluster {c}")),
    )

    # Cluster feature medians
    cluster_summary = (
        out.groupby(["kmeans_cluster", "kmeans_label"])[MODEL_FEATURES]
        .median()
        .reset_index()
    )
    sizes = out["kmeans_cluster"].value_counts().rename("route_count")
    cluster_summary["route_count"] = cluster_summary["kmeans_cluster"].map(sizes)

    km_sil = float(silhouette_score(Xs, km_labels)) if len(set(km_labels)) > 1 else float("nan")
    km_db = float(davies_bouldin_score(Xs, km_labels)) if len(set(km_labels)) > 1 else float("nan")
    km_ch = float(calinski_harabasz_score(Xs, km_labels)) if len(set(km_labels)) > 1 else float("nan")

    non_noise = db_labels != -1
    db_clusters_set = set(db_labels) - {-1}
    db_sil = (
        float(silhouette_score(Xs[non_noise], db_labels[non_noise]))
        if len(db_clusters_set) >= 2 and non_noise.sum() > len(db_clusters_set)
        else float("nan")
    )

    crosstab = pd.crosstab(
        out["kmeans_label"],
        out["dbscan_label"],
        margins=True,
        margins_name="Total",
    )

    return {
        "data": out,
        "Xs": Xs,
        "pca_explained_variance": pca.explained_variance_ratio_.tolist(),
        "centroids": centroids_orig,
        "cluster_summary": cluster_summary,
        "kmeans_scores": {
            "n_clusters": int(kmeans.n_clusters),
            "silhouette": km_sil,
            "davies_bouldin": km_db,
            "calinski_harabasz": km_ch,
        },
        "dbscan_info": {
            "eps": float(dbscan.eps),
            "min_samples": int(dbscan.min_samples),
            "n_clusters": int(len(db_clusters_set)),
            "n_noise": int((db_labels == -1).sum()),
            "noise_pct": float(100.0 * (db_labels == -1).mean()),
            "core_points": int(len(dbscan.core_sample_indices_)),
            "silhouette_non_noise": db_sil,
        },
        "crosstab": crosstab,
    }
