"""Principal component analysis of the seven admission dimensions."""

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

import config as cfg
import data_prep as dp
import features as ft

PC_NAMES = tuple(f"PC{i + 1}" for i in range(len(cfg.PCA_DIMS)))


def standardize(values: pd.DataFrame) -> np.ndarray:
    """Centre each dimension on zero and scale it to unit variance.

    The dimensions are measured in years, days, hours, counts and ordinal levels. Without this
    step PCA would follow whichever column has the largest raw numbers.
    """
    return StandardScaler().fit_transform(values)


def fit_pca(scaled: np.ndarray) -> PCA:
    """Fit PCA with one component per dimension, so the scree plot shows all of them."""
    return PCA(n_components=scaled.shape[1], random_state=cfg.RANDOM_STATE).fit(scaled)


def align_signs(model: PCA) -> None:
    """Flip every component whose weights are mostly negative, in place.

    The sign of a component is arbitrary. Fixing it keeps the figures and tables the same
    from run to run and makes each axis read in the intuitive direction.
    """
    for i, row in enumerate(model.components_):
        if row.sum() < 0:
            model.components_[i] = -row


def variance_table(model: PCA) -> pd.DataFrame:
    """Eigenvalue, share of variance and cumulative share for every component."""
    share = model.explained_variance_ratio_
    return pd.DataFrame(
        {
            "component": PC_NAMES,
            "eigenvalue": model.explained_variance_.round(4),
            "variance_explained_pct": (share * 100).round(2),
            "cumulative_pct": (share.cumsum() * 100).round(2),
        }
    )


def loadings_table(model: PCA, n_pcs: int) -> pd.DataFrame:
    """Weight of each dimension in each of the first `n_pcs` components.

    Rows are dimensions and columns are components. A large absolute weight means the dimension
    drives the component. The sign shows which end of the axis it points to.
    """
    weights = model.components_[:n_pcs].T
    return pd.DataFrame(weights, index=list(cfg.PCA_DIMS), columns=list(PC_NAMES[:n_pcs])).round(4)


def scores_table(scores: np.ndarray, table: pd.DataFrame, n_pcs: int) -> pd.DataFrame:
    """The first `n_pcs` component scores per admission, keyed by hadm_id and labelled."""
    frame = pd.DataFrame(scores[:, :n_pcs], columns=list(PC_NAMES[:n_pcs])).round(4)
    keys = table[["hadm_id", "subject_id", cfg.CLASS_LABEL]].reset_index(drop=True)
    return pd.concat([keys, frame], axis=1)


def complete_case_check(table: pd.DataFrame, n_pcs: int) -> pd.DataFrame:
    """Variance shares when PCA is refitted without the admissions whose APR-DRG was imputed.

    If the shares barely move, the median imputation has not created the structure.
    """
    complete = table[table["drg_missing"] == 0]
    model = fit_pca(standardize(ft.preprocess_dims(complete, cfg.PCA_DIMS)))
    share = model.explained_variance_ratio_[:n_pcs]
    return pd.DataFrame(
        {
            "component": list(PC_NAMES[:n_pcs]),
            "variance_explained_pct_complete_cases": (share * 100).round(2),
            "n_rows": len(complete),
        }
    )


def run(table: pd.DataFrame) -> dict:
    """Run the whole PCA task and return its tables."""
    imputed = ft.impute_drg(table)
    values = ft.preprocess_dims(imputed, cfg.PCA_DIMS)
    scaled = standardize(values)
    model = fit_pca(scaled)
    align_signs(model)
    scores = scaled @ model.components_.T  # recomputed so the sign flips carry through

    variance = variance_table(model)
    cumulative = float(variance.loc[cfg.N_PCS - 1, "cumulative_pct"])
    dp.check(0 < cumulative <= 100, f"cumulative variance {cumulative} is out of range")
    return {
        "input": values.assign(hadm_id=imputed["hadm_id"].to_numpy()),
        "variance": variance,
        "loadings": loadings_table(model, cfg.N_PCS),
        "scores": scores_table(scores, imputed, cfg.N_PCS),
        "complete_case": complete_case_check(imputed, cfg.N_PCS),
    }
