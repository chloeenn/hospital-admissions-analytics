"""Figure style and one drawing function per figure for the exploratory charts.

Each figure is saved as PDF and 300 dpi PNG at FIG_FULL or FIG_HALF inches wide.
"""

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # write files without a display; must run before pyplot is imported

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text

import config as cfg
from data_prep import check, compute_tukey_whiskers

FIG_FULL = 6.5  # inches; every figure is saved at FIG_FULL or FIG_HALF
FIG_HALF = 3.6
FIG_HEIGHT = {  # inches, tuned per figure so the text stays legible
    "fig01_bar_admission_type": 3.0,
    "fig02_histogram_icu_los": 2.1,
    "fig03_box_age_by_gender": 2.7,
    "fig04_heatmap_severity_vs_mortality": 4.1,
    "fig05_scatter_icu_vs_hospital_los": 3.7,
    "fig06_pareto_admission_type": 2.8,
    "fig07_bar_drg_mortality": 2.9,
    "fig08_bar_admit_hour": 3.0,
    "fig09_box_icu_los": 2.6,
}
DPI = 300
FONT_BASE, FONT_TICK, FONT_LEGEND, FONT_NOTE = 9, 8, 8, 8  # pt: axis labels, ticks, legend, notes
FONT_MIN = 7.5  # pt, save_fig refuses any figure with smaller text
OKABE_ITO = {  # color-blind-safe palette
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
BASE_COLOR, HIGHLIGHT = OKABE_ITO["blue"], OKABE_ITO["orange"]

RNG_SEED = 0  # fixed seed, so the point jitter is the same on every run
JITTER = 0.4  # half-width of the point jitter as a fraction of the box width
POINT_SIZE = 10  # jittered points in the box plots
SCATTER_SIZE = 14  # survivor markers in the scatter plot; deaths are drawn twice as large
INSET_SIZE = 10  # markers in the scatter inset, smaller because it is a zoom
FLIER_SIZE = 4  # open circles for points beyond the whiskers
MEAN_MARKER_SIZE = 6  # diamond for the ICU mean
MEDIAN_MARKER_SIZE = 7  # triangle above the median bar
BAR_LABEL_GAP = 1.5  # count labels above bars, in count units
PARETO_LABEL_GAP = 3  # larger gap because the Pareto axis runs to the total
MEDIAN_LABEL_GAP = 0.25  # age box plot: median label is right of the box
MEDIAN_MARKER_GAP = 0.15  # triangle is this far above the median bar, as a fraction of the tallest
AGE_BOX_WIDTH = 0.4  # narrow enough for the median labels to fit between the two boxes
ICU_BOX_WIDTH = 0.5
AGE_AXIS_PAD = 4  # years of room beyond the extreme ages before rounding
AGE_AXIS_STEP = 5  # age axis limits are multiples of this many years
ICU_X_PAD = 0.5  # days of room beyond the largest stay and beyond mean minus SD
ICU_MEAN_ROW = -0.8  # y position of the mean and SD row under the box
ICU_MEAN_LABEL_GAP = 0.5  # days between the SD bar and its label
ICU_MEDIAN_TICK = (0.26, 0.42)  # tick from above the box up to the median label
ICU_MEDIAN_LABEL_Y = 0.46
ICU_YLIM = (-1.25, 1.0)  # room for the median label above and the mean row below
SCATTER_PAD = 1.05
ZOOM_DAYS = 10
INSET_BOUNDS = (0.17, 0.47, 0.33, 0.32)  # axes fractions, placed below the legend
PARETO_HEADROOM = 1.05  # 5% headroom on both Pareto axes, keeps them aligned
CATEGORY_WRAP = 14
HOUR_LINE_HEIGHT = 0.72  # mean lines stop below the legend (axes fraction)
HOUR_HEADROOM = 1.55  # y limit as a multiple of the tallest hour bar, leaves room for the legend
ORDINAL_HEADROOM = 1.3  # y limit of the mortality level bars, as a multiple of the tallest bar

APR_COUNT_LABEL = "Admissions with an APR-DRG\nassignment (count)"
PathList = list[Path]


def setup_style() -> None:
    """Set the matplotlib defaults shared by all figures."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.size": FONT_BASE,
            "axes.labelsize": FONT_BASE,
            "xtick.labelsize": FONT_TICK,
            "ytick.labelsize": FONT_TICK,
            "legend.fontsize": FONT_LEGEND,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": DPI,
            "figure.constrained_layout.use": True,
        }
    )


def new_fig(width: float, height: float) -> tuple[plt.Figure, plt.Axes]:
    """Create a figure at one of the two allowed widths."""
    check(width in (FIG_FULL, FIG_HALF), f"figure width {width} is not an allowed width")
    return plt.subplots(figsize=(width, height))


def save_fig(fig: plt.Figure, stem: str) -> PathList:
    """Check the text size, save the figure as PDF and PNG, and close it."""
    fig.canvas.draw()  # tick labels exist only after a draw
    small = [
        text.get_text()
        for text in fig.findobj(Text)
        if text.get_visible() and text.get_text().strip() and text.get_fontsize() < FONT_MIN
    ]
    check(not small, f"{stem}: text under {FONT_MIN} pt: {small[:3]}")
    paths = [cfg.CHARTS_DIR / f"{stem}.pdf", cfg.CHARTS_DIR / f"{stem}.png"]
    for path in paths:
        fig.savefig(path)  # no tight bounding box: the saved size equals the figure size
    plt.close(fig)
    return paths


def _los_hist(ax: plt.Axes, los: pd.Series) -> None:
    ax.hist(
        los,
        bins=list(range(int(np.ceil(los.max())) + 1)),
        color=BASE_COLOR,
        edgecolor="white",
        linewidth=0.6,
    )
    ax.set_ylabel("ICU stays (count)")


def _box_with_points(
    ax: plt.Axes,
    values: pd.Series,
    position: float,
    rng: np.random.Generator,
    vertical: bool,
    width: float,
) -> None:
    q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
    whisker_low, whisker_high, _ = compute_tukey_whiskers(values)
    stats = {
        "q1": q1,
        "med": median,
        "q3": q3,
        "whislo": whisker_low,
        "whishi": whisker_high,
        "fliers": values[(values < whisker_low) | (values > whisker_high)].to_numpy(),
    }
    # Points beyond the whiskers are drawn only as open circles, so each value appears once.
    inside = values[(values >= whisker_low) & (values <= whisker_high)]
    jitter = position + rng.uniform(-JITTER * width, JITTER * width, len(inside))
    xs, ys = (jitter, inside) if vertical else (inside, jitter)
    ax.scatter(xs, ys, s=POINT_SIZE, color=BASE_COLOR, alpha=0.45, edgecolor="none", zorder=2)
    line = {"color": "black", "lw": 1}
    ax.bxp(
        [stats],
        positions=[position],
        widths=width,
        orientation="vertical" if vertical else "horizontal",
        showfliers=True,
        manage_ticks=False,
        zorder=3,
        boxprops=line,
        whiskerprops=line,
        capprops=line,
        medianprops={"color": "black", "lw": 2},
        flierprops={"marker": "o", "mfc": "none", "mec": "black", "ms": FLIER_SIZE},
    )


def _text_color(rgba: tuple) -> str:
    # White or black, whichever has the higher contrast ratio against the cell color.
    linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    luminance = 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]
    return "white" if 1.05 / (luminance + 0.05) > (luminance + 0.05) / 0.05 else "black"


def _scatter_groups(
    ax: plt.Axes,
    x: pd.Series,
    y: pd.Series,
    died: pd.Series,
    size: float,
    survived_label: str | None = None,
    died_label: str | None = None,
) -> None:
    ax.scatter(
        x[~died],
        y[~died],
        s=size,
        color=BASE_COLOR,
        alpha=0.75,
        edgecolor="white",
        linewidth=0.4,
        label=survived_label,
    )
    ax.scatter(
        x[died],
        y[died],
        s=size * 2,
        marker="X",
        color=OKABE_ITO["vermillion"],
        edgecolor="black",
        linewidth=0.5,
        label=died_label,
    )


def draw_bar_admission_type(admissions: pd.DataFrame) -> PathList:
    """Sorted horizontal bars of admission_type with counts and percentages."""
    stem = "fig01_bar_admission_type"
    counts = admissions["admission_type"].value_counts().sort_values()
    fig, ax = new_fig(FIG_FULL, FIG_HEIGHT[stem])
    ax.barh(counts.index, counts.values, color=BASE_COLOR, height=0.7)
    for y, count in enumerate(counts.values):
        label = f"{count} ({count / counts.sum():.1%})"
        ax.text(count + BAR_LABEL_GAP, y, label, va="center", fontsize=FONT_NOTE)
    ax.set(xlabel="Admissions (count)", xlim=(0, counts.max() * 1.22))
    return save_fig(fig, stem)


def draw_histogram_icu_los(icustays: pd.DataFrame) -> PathList:
    """Histogram of ICU length of stay."""
    stem = "fig02_histogram_icu_los"
    fig, ax = new_fig(FIG_HALF, FIG_HEIGHT[stem])
    _los_hist(ax, icustays["los"])
    ax.set_xlabel("ICU length of stay (days, 1-day bins)")
    return save_fig(fig, stem)


def draw_box_age_by_gender(patients: pd.DataFrame) -> PathList:
    """Vertical Tukey box plot of anchor_age by gender, with n in the labels."""
    stem = "fig03_box_age_by_gender"
    groups = [(gender, frame["anchor_age"]) for gender, frame in patients.groupby("gender")]
    ages = patients["anchor_age"]
    age_axis = (
        AGE_AXIS_STEP * np.floor((ages.min() - AGE_AXIS_PAD) / AGE_AXIS_STEP),
        AGE_AXIS_STEP * np.ceil((ages.max() + AGE_AXIS_PAD) / AGE_AXIS_STEP),
    )
    rng = np.random.default_rng(RNG_SEED)
    fig, ax = new_fig(FIG_HALF, FIG_HEIGHT[stem])
    for position, (_, group_ages) in enumerate(groups):
        _box_with_points(ax, group_ages, position, rng, vertical=True, width=AGE_BOX_WIDTH)
        ax.text(
            position + MEDIAN_LABEL_GAP,
            group_ages.median(),
            f"median {group_ages.median():g}",
            va="center",
            ha="left",
            fontsize=FONT_NOTE,
        )
    labels = [f"{gender} (n = {len(group_ages)})" for gender, group_ages in groups]
    ax.set_xticks(range(len(groups)), labels)
    ax.set(
        xlabel="Gender",
        ylabel="Age in anchor year (years)",
        xlim=(-0.6, len(groups) - 0.1),
        ylim=age_axis,
    )
    return save_fig(fig, stem)


def draw_heatmap_severity_vs_mortality(apr: pd.DataFrame) -> PathList:
    """Square-cell heatmap of APR severity by mortality risk, with counts."""
    stem = "fig04_heatmap_severity_vs_mortality"
    levels = list(apr["drg_mortality"].cat.categories)
    counts = (
        pd.crosstab(apr["drg_severity"], apr["drg_mortality"])
        .reindex(index=levels, columns=levels, fill_value=0)
        .sort_index(ascending=False)
    )
    n_levels = len(levels)
    fig, ax = new_fig(FIG_HALF, FIG_HEIGHT[stem])
    image = ax.imshow(counts.values, cmap="Blues", aspect="equal")
    ax.set_xticks(
        range(n_levels), [f"{level}\n{cfg.LEVEL_NAMES[level]}" for level in counts.columns]
    )
    ax.set_yticks(range(n_levels), [cfg.LEVEL_LABELS[level] for level in counts.index])
    for (row, column), value in np.ndenumerate(counts.values):
        color = _text_color(image.cmap(image.norm(value)))
        ax.text(column, row, value, ha="center", va="center", fontsize=FONT_BASE, color=color)
    ax.set_xticks(np.arange(-0.5, n_levels, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, n_levels, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.8)
    ax.tick_params(which="minor", length=0)
    ax.set(xlabel="Risk of mortality (APR-DRG level)", ylabel="Severity of illness (APR-DRG level)")
    ax.spines[:].set_color("0.6")
    fig.colorbar(
        image, ax=ax, label=APR_COUNT_LABEL, location="bottom", shrink=0.9, aspect=25, pad=0.04
    )
    return save_fig(fig, stem)


def draw_scatter_icu_vs_hospital_los(scatter: pd.DataFrame) -> PathList:
    """ICU days against hospital days with a 45-degree line and a zoom inset."""
    stem = "fig05_scatter_icu_vs_hospital_los"
    x, y = scatter["hospital_los_days"], scatter["icu_los_days_total"]
    died = scatter["hospital_expire_flag"] == 1
    rho = x.corr(y, method="spearman")
    limit = max(x.max(), y.max()) * SCATTER_PAD
    fig, ax = new_fig(FIG_HALF, FIG_HEIGHT[stem])
    ax.plot([0, limit], [0, limit], ls="--", color="gray", lw=1, label="ICU days = hospital days")
    _scatter_groups(
        ax, x, y, died, SCATTER_SIZE, survived_label="Survived", died_label="Died in hospital"
    )
    ax.set(
        xlim=(0, limit),
        ylim=(0, limit),
        aspect="equal",
        xlabel="Hospital length of stay (days)",
        ylabel="Total ICU length of stay (days)",
    )
    ax.legend(loc="upper left", frameon=False)
    ax.text(
        0.97,
        0.1,
        f"Spearman $\\rho$ = {rho:.2f}\n$n$ = {len(scatter)}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=FONT_NOTE,
    )
    inset = ax.inset_axes(INSET_BOUNDS)
    inset.plot([0, ZOOM_DAYS], [0, ZOOM_DAYS], ls="--", color="gray", lw=0.8)
    _scatter_groups(inset, x, y, died, INSET_SIZE)
    ticks = [0, ZOOM_DAYS // 2, ZOOM_DAYS]
    inset.set(xlim=(0, ZOOM_DAYS), ylim=(0, ZOOM_DAYS), xticks=ticks, yticks=ticks)
    inset.spines[["top", "right"]].set_visible(True)
    ax.indicate_inset_zoom(inset, edgecolor="0.35", alpha=0.8)
    return save_fig(fig, stem)


def draw_pareto_admission_type(admissions: pd.DataFrame) -> PathList:
    """Pareto chart whose line starts at the top of the first bar."""
    stem = "fig06_pareto_admission_type"
    counts = admissions["admission_type"].value_counts()
    total = int(counts.sum())
    cumulative_share = counts.cumsum() / total * 100
    fig, ax = new_fig(FIG_FULL, FIG_HEIGHT[stem])
    colors = [HIGHLIGHT] + [BASE_COLOR] * (len(counts) - 1)
    ax.bar(range(len(counts)), counts.values, width=0.7, color=colors)
    for x, count in enumerate(counts.values):
        if x == 0:  # the line starts at the top of this bar, so its count goes inside the bar
            ax.text(x, count / 2, str(count), ha="center", va="center", fontsize=FONT_NOTE)
        else:
            y = count + PARETO_LABEL_GAP
            ax.text(x, y, str(count), ha="center", va="bottom", fontsize=FONT_NOTE)
    labels = [textwrap.fill(name, CATEGORY_WRAP) for name in counts.index]
    ax.set_xticks(range(len(counts)), labels, rotation=30, ha="right", rotation_mode="anchor")
    ax.set(ylabel="Admissions (count)", ylim=(0, PARETO_HEADROOM * total))
    share_ax = ax.twinx()
    share_ax.spines["right"].set_visible(True)
    share_ax.plot(range(len(counts)), cumulative_share.values, color="black", marker="o", ms=3.5)
    share_ax.set(ylabel="Cumulative share (%)", ylim=(0, 100 * PARETO_HEADROOM))
    ax.legend(
        [Patch(color=HIGHLIGHT), Line2D([], [], color="black", marker="o", ms=3.5)],
        [f"Mode ({counts.index[0]})", "Cumulative share"],
        loc="center right",
        frameon=False,
    )
    return save_fig(fig, stem)


def draw_bar_drg_mortality(apr: pd.DataFrame, median: int, mode: int) -> PathList:
    """Ordered bars of drg_mortality with the mode in orange and a median marker."""
    stem = "fig07_bar_drg_mortality"
    level_counts = apr["drg_mortality"].value_counts().sort_index()
    fig, ax = new_fig(FIG_HALF, FIG_HEIGHT[stem])
    colors = [HIGHLIGHT if level == mode else BASE_COLOR for level in level_counts.index]
    ax.bar(
        [cfg.LEVEL_LABELS[level] for level in level_counts.index],
        level_counts.values,
        width=0.65,
        color=colors,
    )
    for x, count in enumerate(level_counts.values):
        ax.text(x, count + BAR_LABEL_GAP, str(count), ha="center", fontsize=FONT_NOTE)
    marker_y = level_counts[median] + MEDIAN_MARKER_GAP * level_counts.max()
    # Levels start at 1, so level n is the bar at position n - 1.
    ax.plot(median - 1, marker_y, marker="v", color="black", ms=MEDIAN_MARKER_SIZE, ls="")
    ax.set(
        xlabel="Risk of mortality (APR-DRG level)",
        ylabel=APR_COUNT_LABEL,
        ylim=(0, ORDINAL_HEADROOM * level_counts.max()),
    )
    marker = Line2D([], [], color="black", marker="v", ls="", ms=MEDIAN_MARKER_SIZE)
    fig.legend(
        [Patch(color=HIGHLIGHT), marker],
        [f"Mode ({cfg.LEVEL_LABELS[mode]})", f"Median ({cfg.LEVEL_LABELS[median]})"],
        loc="outside upper center",
        ncol=2,
        frameon=False,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    ax.tick_params(axis="x", labelrotation=20)
    return save_fig(fig, stem)


def draw_bar_admit_hour(
    admissions: pd.DataFrame, circular_mean: float, resultant_length: float
) -> PathList:
    """Bars for hours 0 to 23 with the plain and circular mean lines."""
    stem = "fig08_bar_admit_hour"
    hours = admissions["admit_hour"]
    hour_counts = hours.value_counts().reindex(range(cfg.HOURS_PER_DAY), fill_value=0)
    peak = int(hour_counts.idxmax())
    fig, ax = new_fig(FIG_FULL, FIG_HEIGHT[stem])
    for low, high in [(-0.5, 0.5), (cfg.HOURS_PER_DAY - 1.5, cfg.HOURS_PER_DAY - 0.5)]:
        ax.axvspan(low, high, color="0.88", zorder=0)  # hours 23 and 0 touch across midnight
    colors = [HIGHLIGHT if hour == peak else BASE_COLOR for hour in hour_counts.index]
    ax.bar(hour_counts.index, hour_counts.values, width=0.8, zorder=2, color=colors)
    line_style = {"ymax": HOUR_LINE_HEIGHT, "color": "black", "lw": 1.5, "zorder": 3}
    ax.axvline(hours.mean(), ls="--", **line_style)
    ax.axvline(circular_mean, ls="-", **line_style)
    ax.set(
        xlabel="Hour of admission (h; 0 = midnight)",
        ylabel="Admissions (count)",
        xlim=(-0.5, cfg.HOURS_PER_DAY - 0.5),
        xticks=range(cfg.HOURS_PER_DAY),
        ylim=(0, hour_counts.max() * HOUR_HEADROOM),
    )
    handles = [
        Patch(color=HIGHLIGHT),
        Line2D([], [], color="black", ls="--", lw=1.5),
        Line2D([], [], color="black", lw=1.5),
        Patch(color="0.88"),
    ]
    labels = [
        f"Peak hour ({peak}:00, {hour_counts.max()} admissions)",
        f"Plain mean ({hours.mean():.2f} h)",
        f"Circular mean ({circular_mean:.2f} h, R = {resultant_length:.2f})",
        "Hours 23 and 0 are adjacent",
    ]
    ax.legend(handles, labels, ncol=2, loc="upper center", frameon=False)
    return save_fig(fig, stem)


def draw_box_icu_los(icustays: pd.DataFrame) -> PathList:
    """Horizontal Tukey box plot with all points, median and mean +/- 1 SD."""
    stem = "fig09_box_icu_los"
    los = icustays["los"]
    mean, sd, median = los.mean(), los.std(), los.median()
    x_limits = (np.floor(mean - sd) - ICU_X_PAD, np.ceil(los.max()) + ICU_X_PAD)
    fig, ax = new_fig(FIG_HALF, FIG_HEIGHT[stem])
    rng = np.random.default_rng(RNG_SEED)
    _box_with_points(ax, los, 0, rng, vertical=False, width=ICU_BOX_WIDTH)
    ax.errorbar(
        mean,
        ICU_MEAN_ROW,
        xerr=sd,
        fmt="D",
        color=HIGHLIGHT,
        ms=MEAN_MARKER_SIZE,
        capsize=3,
        lw=1.6,
    )
    note = f"mean {mean:.2f} d\nSD {sd:.2f} d"
    ax.text(mean + sd + ICU_MEAN_LABEL_GAP, ICU_MEAN_ROW, note, va="center", fontsize=FONT_NOTE)
    ax.plot([median, median], ICU_MEDIAN_TICK, color="black", lw=1)
    label = f"median {median:.2f} d"
    ax.text(median, ICU_MEDIAN_LABEL_Y, label, ha="center", va="bottom", fontsize=FONT_NOTE)
    ax.set_yticks([0, ICU_MEAN_ROW], ["ICU stays", "Mean ± 1 SD"])
    ax.set(xlabel="ICU length of stay (days)", xlim=x_limits, ylim=ICU_YLIM)
    return save_fig(fig, stem)
