"""Load, clean and derive the tables, compute the statistics and write the output files."""

from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, Side
from openpyxl.utils import get_column_letter

import config as cfg
import dictionary

Frames = dict[str, pd.DataFrame]


def check(ok: bool, message: str) -> None:
    """Raise ValueError with `message` when a check fails."""
    if not ok:
        raise ValueError(message)


def load_tables(data_dir: Path) -> Frames:
    """Read the four source tables from `data_dir` (.csv, or .csv.gz when there is no .csv)."""
    raw = {}
    for name in (*cfg.ENTITIES, cfg.SUPPORT_TABLE):
        path = data_dir / f"{name}.csv"
        if not path.exists():
            path = data_dir / f"{name}.csv.gz"
        check(path.exists(), f"missing {name}.csv or {name}.csv.gz in {data_dir}")
        raw[name] = pd.read_csv(path)
    return raw


def parse_dates(raw: Frames) -> Frames:
    """Copy the tables and convert the date columns to datetime."""
    frames = {name: df.copy() for name, df in raw.items()}
    for name, columns in cfg.DATE_COLS.items():
        for column in columns:
            frames[name][column] = pd.to_datetime(frames[name][column], errors="coerce")
    return frames


ENTITY_KEYS = {"patients": "subject_id", "admissions": "hadm_id", "icustays": "stay_id"}


def drop_duplicates(frames: Frames) -> None:
    """Drop exact duplicate rows everywhere, then repeated keys in the entity tables, in place.

    drgcodes keeps several codes per admission, so only its exact duplicates are removed.
    """
    for name in (*cfg.ENTITIES, cfg.SUPPORT_TABLE):
        frames[name] = frames[name].drop_duplicates()
    for name, key in ENTITY_KEYS.items():
        frames[name] = frames[name].drop_duplicates(subset=key, keep="first")


def add_derived(frames: Frames) -> None:
    """Add the derived columns to patients, admissions and icustays in place."""
    patients, admissions, icustays = frames["patients"], frames["admissions"], frames["icustays"]
    patients["age_group"] = pd.cut(
        patients["anchor_age"], cfg.AGE_BINS, right=False, labels=cfg.AGE_LABELS
    )
    admission_counts = admissions["subject_id"].value_counts()
    patients["n_admissions"] = patients["subject_id"].map(admission_counts).fillna(0).astype(int)
    patients["anchor_year_group"] = pd.Categorical(
        patients["anchor_year_group"],
        categories=sorted(patients["anchor_year_group"].unique()),
        ordered=True,
    )
    stay = admissions["dischtime"] - admissions["admittime"]
    admissions["hospital_los_days"] = stay.dt.total_seconds() / cfg.SECONDS_PER_DAY
    admissions["admit_hour"] = admissions["admittime"].dt.hour
    admissions["los_band"] = pd.cut(
        admissions["hospital_los_days"],
        [0, *cfg.HOSP_CUTS, float("inf")],
        right=False,
        labels=cfg.HOSP_LABELS,
    )
    icustays["icu_los_band"] = pd.cut(
        icustays["los"], [0, *cfg.ICU_CUTS, float("inf")], right=False, labels=cfg.ICU_LABELS
    )


def validate(frames: Frames) -> None:
    """Fail when a row has no band."""
    for name, column in [
        ("patients", "age_group"),
        ("admissions", "los_band"),
        ("icustays", "icu_los_band"),
    ]:
        n_missing = int(frames[name][column].isna().sum())
        check(n_missing == 0, f"{n_missing} {name} rows have no {column}")


def select_apr_rows(drgcodes: pd.DataFrame) -> pd.DataFrame:
    """Keep the APR-DRG rows and recode severity and mortality as ordered levels 1 to 4."""
    apr = drgcodes[drgcodes["drg_type"] == cfg.DRG_TYPE_APR].copy()
    for column in ["drg_severity", "drg_mortality"]:
        n_blank = int(apr[column].isna().sum())
        check(n_blank == 0, f"{n_blank} {cfg.DRG_TYPE_APR} rows have no {column}")
    for column in ["drg_severity", "drg_mortality"]:
        apr[column] = pd.Categorical(apr[column].astype(int), categories=[1, 2, 3, 4], ordered=True)
    return apr


def sum_icu_days_per_admission(icustays: pd.DataFrame, admissions: pd.DataFrame) -> pd.DataFrame:
    """Total ICU days per admission, joined to hospital days and the death flag."""
    total = (
        icustays.groupby("hadm_id", as_index=False)["los"]
        .sum()
        .rename(columns={"los": "icu_los_days_total"})
    )
    columns = ["hadm_id", "hospital_los_days", "hospital_expire_flag"]
    return total.merge(admissions[columns], on="hadm_id", how="inner")


def prepare(raw: Frames) -> Frames:
    """Clean and derive what the analysis needs."""
    frames = parse_dates(raw)
    drop_duplicates(frames)
    add_derived(frames)
    frames["apr"] = select_apr_rows(frames[cfg.SUPPORT_TABLE])
    frames["scatter"] = sum_icu_days_per_admission(frames["icustays"], frames["admissions"])
    return frames


def summarize_entities(frames: Frames, raw: Frames) -> pd.DataFrame:
    """Check each entity against the entity rules and return one summary row per entity."""
    rows = {}
    for name in cfg.ENTITIES:
        frame, types = frames[name], cfg.SCHEMA[name]
        check(set(types) == set(frame.columns), f"SCHEMA for {name} does not match its columns")
        counts = pd.Series(list(types.values())).value_counts()
        all_types = (cfg.NOMINAL, cfg.ORDINAL, cfg.INTERVAL, cfg.RATIO)
        passed = (
            len(frame) >= cfg.ENTITY_MIN_ROWS
            and frame.shape[1] >= cfg.ENTITY_MIN_COLS
            and all(kind in counts for kind in all_types)
        )
        check(passed, f"{name} fails the entity rules")
        rows[name] = {
            "rows": len(frame),
            "cols": frame.shape[1],
            "derived": sum(column not in raw[name].columns for column in frame.columns),
            **{kind: int(counts.get(kind, 0)) for kind in all_types},
        }
    return pd.DataFrame(rows).T


def compute_circular_hour_stats(hours: pd.Series) -> tuple[float, float]:
    """Circular mean hour (0 to 24) and mean resultant length R (0 = spread out, 1 = one hour)."""
    angles = 2 * np.pi * hours.to_numpy() / cfg.HOURS_PER_DAY
    mean_cos, mean_sin = np.cos(angles).mean(), np.sin(angles).mean()
    mean_hour = (
        np.arctan2(mean_sin, mean_cos) * cfg.HOURS_PER_DAY / (2 * np.pi)
    ) % cfg.HOURS_PER_DAY
    return float(mean_hour), float(np.hypot(mean_cos, mean_sin))


def compute_tukey_whiskers(values: pd.Series) -> tuple[float, float, int]:
    """Whisker ends (most extreme points within 1.5 x IQR of the box) and the count beyond them."""
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    spread = cfg.TUKEY_IQR_FACTOR * (q3 - q1)
    inside = values[(values >= q1 - spread) & (values <= q3 + spread)]
    return inside.min(), inside.max(), int(len(values) - len(inside))


def _nominal_rows(admissions: pd.DataFrame) -> list[tuple]:
    type_counts = admissions["admission_type"].value_counts()
    frequency = "; ".join(f"{name}={count}" for name, count in type_counts.items())
    n = len(admissions)
    return [
        ("Nominal", "admission_type", n, "Mode", type_counts.index[0]),
        ("Nominal", "admission_type", n, "Frequency counts", frequency),
    ]


def compute_ordinal_and_circular_stats(
    apr: pd.DataFrame, hours: pd.Series
) -> tuple[int, int, float, float]:
    """Median and mode of drg_mortality, then the circular mean hour and resultant length R."""
    median_level = apr["drg_mortality"].astype(int).median()
    check(
        median_level == int(median_level),
        f"drg_mortality median {median_level} falls between two levels; no single median level",
    )
    mode_level = int(apr["drg_mortality"].mode()[0])
    circular_mean, resultant_length = compute_circular_hour_stats(hours)
    return int(median_level), mode_level, circular_mean, resultant_length


def _ordinal_rows(apr: pd.DataFrame, median_level: int, mode_level: int) -> list[tuple]:
    attribute, n = "drg_mortality (APR only)", len(apr)
    return [
        ("Ordinal", attribute, n, "Median", cfg.LEVEL_LABELS[median_level]),
        ("Ordinal", attribute, n, "Mode", cfg.LEVEL_LABELS[mode_level]),
    ]


def _hour_rows(
    hours: pd.Series, circular_mean: float, resultant_length: float
) -> tuple[list[tuple], list[tuple]]:
    hour_counts = hours.value_counts()
    n_tied = int((hour_counts == hour_counts.max()).sum())
    check(n_tied == 1, f"admit_hour has {n_tied} tied modal hours; the peak hour is not unique")
    peak = int(hour_counts.index[0])
    attribute, n = "admit_hour (0-23)", len(hours)
    peak_text = f"{peak}:00-{peak}:59 ({hour_counts.max()} admissions)"
    basic = [
        ("Interval", attribute, n, "Mean", f"{hours.mean():.2f}"),
        ("Interval", attribute, n, "Mode (peak hour)", peak_text),
    ]
    circular = [
        ("Interval", attribute, n, "Circular mean hour", f"{circular_mean:.2f}"),
        ("Interval", attribute, n, "Mean resultant length R", f"{resultant_length:.3f}"),
    ]
    return basic, circular


def _los_rows(los: pd.Series) -> tuple[list[tuple], list[tuple]]:
    whisker_low, whisker_high, _ = compute_tukey_whiskers(los)
    attribute, n = "icustays.los (days)", len(los)
    basic = [
        ("Ratio", attribute, n, "Mean", f"{los.mean():.3f}"),
        ("Ratio", attribute, n, "Standard deviation", f"{los.std():.3f}"),
        ("Ratio", attribute, n, "Median (extra, for skew)", f"{los.median():.3f}"),
    ]
    whiskers = [
        ("Ratio", attribute, n, "Tukey whisker low (extra)", f"{whisker_low:.3f}"),
        ("Ratio", attribute, n, "Tukey whisker high (extra)", f"{whisker_high:.3f}"),
    ]
    return basic, whiskers


def dimension_stats(
    admissions: pd.DataFrame,
    icustays: pd.DataFrame,
    apr: pd.DataFrame,
    ordinal_and_circular: tuple[int, int, float, float],
) -> pd.DataFrame:
    """Two statistics per dimension, then the extra rows at the end."""
    hours = admissions["admit_hour"]
    median_level, mode_level, circular_mean, resultant_length = ordinal_and_circular
    hour_rows, circular_rows = _hour_rows(hours, circular_mean, resultant_length)
    los_rows, whisker_rows = _los_rows(icustays["los"])
    rows = (
        _nominal_rows(admissions)
        + _ordinal_rows(apr, median_level, mode_level)
        + hour_rows
        + los_rows
        + circular_rows
        + whisker_rows
    )
    return pd.DataFrame(rows, columns=["type", "attribute", "n", "statistic", "value"])


def age_by_gender_stats(patients: pd.DataFrame) -> pd.DataFrame:
    """Summary of anchor_age per gender, including the Tukey whiskers (the age box plot data)."""
    ages = patients.groupby("gender")["anchor_age"]
    summary = ages.agg(
        n="count",
        min="min",
        Q1=lambda s: s.quantile(0.25),
        median="median",
        Q3=lambda s: s.quantile(0.75),
        max="max",
        mean="mean",
    )
    whiskers = pd.DataFrame(
        [(gender, *compute_tukey_whiskers(values)) for gender, values in ages],
        columns=["gender", "whisker_low", "whisker_high", "n_outliers_beyond_whiskers"],
    )
    return summary.round(2).reset_index().merge(whiskers, on="gender")


def build_dimension_frames(frames: Frames) -> Frames:
    """The data behind each dimension, keyed by workbook sheet name."""
    admissions, icustays, apr = frames["admissions"], frames["icustays"], frames["apr"]
    ordinal = apr[["hadm_id", "drg_code", "description", "drg_mortality"]].assign(
        drg_mortality=lambda frame: frame["drg_mortality"].astype(int)
    )
    return {
        "Nominal_admission_type": admissions[["hadm_id", "admission_type"]],
        "Ordinal_drg_mortality": ordinal,
        "Interval_admit_hour": admissions[["hadm_id", "admittime", "admit_hour"]],
        "Ratio_icu_los": icustays[["stay_id", "hadm_id", "los"]].rename(
            columns={"los": "icu_los_days"}
        ),
    }


def format_sheet(sheet) -> None:
    """Bold header, thin border on every cell and column widths to fit the longest value."""
    side = Side(style="thin")
    border = Border(left=side, right=side, top=side, bottom=side)
    for row in sheet.iter_rows():
        for cell in row:
            cell.border = border
            cell.font = Font(bold=cell.row == 1)
            cell.alignment = Alignment(horizontal="left")
    for column in sheet.columns:
        longest = max(len(str(cell.value)) if cell.value is not None else 0 for cell in column)
        sheet.column_dimensions[get_column_letter(column[0].column)].width = longest + 3


def write_workbook(path: Path, frames: Frames) -> None:
    """Write the entity sheets, the drgcodes sheet and the four dimension sheets."""
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name in cfg.ENTITIES:
            frames[name].to_excel(writer, sheet_name=name, index=False)
            for cell in writer.sheets[name][1]:
                if cell.value in dictionary.DERIVED_DEF:
                    kind = cfg.SCHEMA[name][cell.value]
                    note = f"DERIVED ({kind}): {dictionary.DERIVED_DEF[cell.value]}"
                    cell.comment = Comment(note, "explore.py")
        frames[cfg.SUPPORT_TABLE].to_excel(writer, sheet_name=cfg.SUPPORT_TABLE, index=False)
        for sheet, frame in build_dimension_frames(frames).items():
            frame.to_excel(writer, sheet_name=sheet, index=False)
        for sheet in writer.book.worksheets:
            format_sheet(sheet)


def build_data_dictionary(raw: Frames) -> pd.DataFrame:
    """One row per attribute: entity, attribute, type, origin and meaning."""
    rows = []
    for name in (*cfg.ENTITIES, cfg.SUPPORT_TABLE):
        for attribute, kind in cfg.SCHEMA[name].items():
            if attribute in raw[name].columns:
                origin, source = "original", "documentation (adapted)"
                meaning = dictionary.MEANINGS[(name, attribute)]
            else:
                origin, source = "derived", "project definition"
                meaning = f"Derived in this project: {dictionary.DERIVED_DEF[attribute]}"
            entity = name if name in cfg.ENTITIES else f"{name} (supporting)"
            rows.append([entity, attribute, kind, origin, meaning, source])
    return pd.DataFrame(
        rows, columns=["entity", "attribute", "type", "origin", "meaning", "source"]
    )
