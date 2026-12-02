"""Build the admission-level table shared by the PCA, classification and clustering steps.

One row is one hospital admission (275 rows). The seven numeric dimensions of
config.PCA_DIMS are gathered here by joining patients, icustays and drgcodes onto admissions,
together with the nominal features and the class label used by the classification task.
"""

import numpy as np
import pandas as pd

import config as cfg
import data_prep as dp

SECONDS_PER_HOUR = 3600


def total_icu_per_admission(icustays: pd.DataFrame) -> pd.DataFrame:
    """Total ICU days and number of ICU stays per admission."""
    return (
        icustays.groupby("hadm_id")
        .agg(icu_los_days_total=("los", "sum"), n_icu_stays=("stay_id", "size"))
        .reset_index()
    )


def worst_apr_per_admission(apr: pd.DataFrame) -> pd.DataFrame:
    """One APR-DRG row per admission: the one with the highest severity.

    An admission has one or more APR codes. The most severe code describes the admission, so
    this function keeps the row. A mean of ordinal levels would assume equal gaps.
    """
    ordered = apr.sort_values(["drg_severity", "drg_mortality"], ascending=False)
    kept = ordered.drop_duplicates(subset="hadm_id", keep="first")
    return kept[["hadm_id", "drg_severity", "drg_mortality"]].astype(
        {"drg_severity": float, "drg_mortality": float}
    )


def ed_hours(admissions: pd.DataFrame) -> pd.Series:
    """Hours spent in the emergency department, 0 when the admission did not come through it.

    93 of the 275 admissions have no ED timestamps because the patient came in directly.
    These are structural zeros, so the function fills them with 0. The flag had_ed_visit
    keeps the two cases apart.
    """
    span = admissions["edouttime"] - admissions["edregtime"]
    hours = span.dt.total_seconds() / SECONDS_PER_HOUR
    dp.check(bool((hours.dropna() >= 0).all()), "an ED stay ends before it starts")
    return hours.fillna(0.0)


def build_analysis_table(frames: dp.Frames) -> pd.DataFrame:
    """Join the tables into one row per admission, with the seven dimensions and the label."""
    admissions, patients = frames["admissions"], frames["patients"]
    table = admissions.merge(
        patients[["subject_id", "anchor_age", "gender"]], on="subject_id", how="left"
    )
    table = table.merge(total_icu_per_admission(frames["icustays"]), on="hadm_id", how="left")
    table = table.merge(worst_apr_per_admission(frames["apr"]), on="hadm_id", how="left")

    # No ICU stay means zero ICU days and zero stays: a structural zero.
    table[["icu_los_days_total", "n_icu_stays"]] = table[
        ["icu_los_days_total", "n_icu_stays"]
    ].fillna(0.0)
    table["ed_los_hours"] = ed_hours(admissions)
    table["had_ed_visit"] = admissions["edregtime"].notna().astype(int)
    table["had_icu_stay"] = (table["n_icu_stays"] > 0).astype(int)
    table["drg_missing"] = table["drg_severity"].isna().astype(int)

    dp.check(len(table) == len(admissions), "the joins changed the number of admissions")
    dp.check(table["hadm_id"].is_unique, "hadm_id is not unique after the joins")
    for column in cfg.PCA_DIMS:
        if column not in cfg.IMPUTE_DIMS:
            n_missing = int(table[column].isna().sum())
            dp.check(n_missing == 0, f"{column} has {n_missing} missing values after the joins")
    return table


def impute_drg(table: pd.DataFrame) -> pd.DataFrame:
    """Fill the missing APR-DRG levels with the median level.

    54 of the 275 admissions carry only HCFA codes, which do not grade severity or mortality.
    These are missing, so they are filled with the median observed level. The levels are ordinal,
    so the median is used and not the mean. The drg_missing flag added in
    build_analysis_table records which rows were filled.
    """
    filled = table.copy()
    for column in cfg.IMPUTE_DIMS:
        median = filled[column].median()
        filled[column] = filled[column].fillna(median)
    return filled


def preprocess_dims(table: pd.DataFrame, dims: tuple[str, ...]) -> pd.DataFrame:
    """Apply log1p to the skewed dimensions and return the named dimensions as a numeric frame.

    Standardising happens later, inside the pipelines, and fits on training data only.
    """
    out = table[list(dims)].astype(float).copy()
    for column in dims:
        if column in cfg.LOG1P_DIMS:
            dp.check(bool((out[column] >= 0).all()), f"{column} is negative; log1p needs >= 0")
            out[column] = np.log1p(out[column])
    return out


def drop_leaky_dims(dims: tuple[str, ...]) -> tuple[str, ...]:
    """Remove the dimensions the class label comes from.

    los_band comes directly from hospital_los_days. With the column in the feature matrix, both
    classifiers recover the label exactly and report a meaningless accuracy.
    """
    return tuple(dim for dim in dims if dim not in cfg.LEAKY_DIMS)
