"""K-means clustering of the admission table, compared with the stay-band classes."""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)

import config as cfg
import data_prep as dp
import features as ft
import pca as pca_task


def fit_kmeans(scaled: np.ndarray, k: int) -> KMeans:
    """K-means with several random starts; the run with the lowest SSE is kept."""
    return KMeans(n_clusters=k, n_init=cfg.KMEANS_N_INIT, random_state=cfg.RANDOM_STATE).fit(scaled)


def sse_table(scaled: np.ndarray) -> pd.DataFrame:
    """SSE (inertia) and silhouette for every k in the sweep.

    SSE falls every time k grows, so the smallest SSE always belongs to the largest k. The
    silhouette score is reported beside it because it falls when extra clusters add no structure.
    """
    rows = []
    for k in cfg.K_SWEEP:
        model = fit_kmeans(scaled, k)
        rows.append(
            {
                "k": k,
                "sse": round(float(model.inertia_), 2),
                "silhouette": round(float(silhouette_score(scaled, model.labels_)), 4),
                "required_k": k in cfg.K_VALUES,
            }
        )
    return pd.DataFrame(rows)


def purity(labels: pd.Series, clusters: np.ndarray) -> float:
    """Share of admissions in the majority class of their cluster."""
    crosstab = pd.crosstab(clusters, labels)
    return float(crosstab.max(axis=1).sum() / crosstab.to_numpy().sum())


def compare_with_classes(labels: pd.Series, clusters: np.ndarray) -> dict:
    """Agreement between one clustering and the three stay-band classes."""
    return {
        "ari": round(float(adjusted_rand_score(labels, clusters)), 4),
        "nmi": round(float(normalized_mutual_info_score(labels, clusters)), 4),
        "purity": round(purity(labels, clusters), 4),
    }


def cluster_profile(imputed: pd.DataFrame, assignment: np.ndarray) -> pd.DataFrame:
    """Mean and standard deviation of every dimension in each cluster, with the cluster size."""
    grouped = imputed[list(cfg.PCA_DIMS)].assign(cluster=assignment + 1).groupby("cluster")
    means = grouped.mean().round(2)
    sds = grouped.std().round(2).add_suffix("_sd")
    sizes = pd.Series(assignment + 1).value_counts().sort_index().rename("n")
    return pd.concat([means, sds], axis=1).assign(n=sizes)


def imputed_by_cluster(imputed: pd.DataFrame, assignment: np.ndarray) -> pd.DataFrame:
    """How many admissions with an imputed APR-DRG fall in each cluster."""
    flag = imputed["drg_missing"].astype(int).to_numpy()
    counts = pd.DataFrame({"cluster": assignment + 1, "imputed": flag}).groupby("cluster")
    return counts["imputed"].agg(n_imputed="sum", n="size").assign(
        share=lambda f: (f["n_imputed"] / f["n"]).round(2)
    )


def run(table: pd.DataFrame) -> dict:
    """Cluster the seven standardised dimensions for k = 3, 4, 5 and compare with the classes.

    Clustering uses all seven dimensions, hospital_los_days included. It never sees the class
    label, so there is no leakage to guard against here.
    """
    imputed = ft.impute_drg(table)
    scaled = pca_task.standardize(ft.preprocess_dims(imputed, cfg.PCA_DIMS))
    labels = pd.Series(imputed[cfg.CLASS_LABEL].astype(str).to_numpy(), name=cfg.CLASS_LABEL)

    sweep = sse_table(scaled)
    required = sweep[sweep["required_k"]]
    lowest = int(required.loc[required["sse"].idxmin(), "k"])
    dp.check(lowest == max(cfg.K_VALUES), "SSE did not fall as k grew; check the k-means runs")

    assignments, comparison = {}, []
    for k in cfg.K_VALUES:
        model = fit_kmeans(scaled, k)
        assignments[k] = model.labels_
        comparison.append(
            {"k": k, "sse": round(float(model.inertia_), 2), **compare_with_classes(labels, model.labels_)}
        )

    return {
        "sweep": sweep,
        "comparison": pd.DataFrame(comparison),
        "assignments": assignments,
        "profiles": {k: cluster_profile(imputed, assignments[k]) for k in cfg.K_VALUES},
        "imputed_share": {k: imputed_by_cluster(imputed, assignments[k]) for k in cfg.K_VALUES},
        "crosstabs": {k: pd.crosstab(assignments[k] + 1, labels) for k in cfg.K_VALUES},
    }
