"""Modeling figures (fig10 to fig18) in a print-ready style.

Serif type, a fixed colour-blind-safe palette, horizontal grids only,
no figure titles (the reader adds captions) and PDF output with a 300 dpi PNG copy.
"""

import functools
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.patches import Rectangle
from matplotlib.text import Text
from sklearn.tree import plot_tree

import classify
import config as cfg

# ---------- Palette, sizes and style ----------
BLUE, ORANGE, GREEN, RED, PURPLE = "#0077BB", "#EE7733", "#009988", "#CC3311", "#AA3377"
GREY, INK, GRID = "#BBBBBB", "#222222", "#EEEEEE"
SERIES = [BLUE, ORANGE, GREEN, RED, PURPLE]  # cluster colours, largest cluster first
FULL_WIDTH, SINGLE_WIDTH = 7.0, 3.5  # inches
FONT_TICK, FONT_LABEL, FONT_LEGEND, FONT_NOTE, FONT_SMALL = 8, 9, 8, 8, 7  # pt
FONT_MIN, FONT_MAX = 7, 10  # save() refuses text outside this range

CLASS_COLORS = {"short": GREEN, "medium": ORANGE, "long": BLUE}  # keyed by first word of band
MODEL_COLORS = {"Decision tree": BLUE, "Naive Bayes": ORANGE}
DIVERGING = LinearSegmentedColormap.from_list("loading", [RED, "#FFFFFF", BLUE])
SEQUENTIAL = LinearSegmentedColormap.from_list("count", ["#FFFFFF", BLUE])
DIM_LABELS = {
    "anchor_age": "Age",
    "hospital_los_days": "Hospital days",
    "icu_los_days_total": "ICU days",
    "n_icu_stays": "ICU stays",
    "ed_los_hours": "ED hours",
    "drg_severity": "DRG severity",
    "drg_mortality": "DRG mortality",
}
STYLE = {
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman", "CMU Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "stix",
    "font.size": FONT_TICK,
    "axes.labelsize": FONT_LABEL,
    "axes.titlesize": FONT_LABEL,
    "axes.titleweight": "bold",
    "axes.labelweight": "normal",
    "xtick.labelsize": FONT_TICK,
    "ytick.labelsize": FONT_TICK,
    "legend.fontsize": FONT_LEGEND,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.3,
    "text.color": INK,
    "axes.edgecolor": INK,
    "axes.labelcolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.top": False,
    "ytick.right": False,
    "axes.facecolor": "#FFFFFF",
    "figure.facecolor": "#FFFFFF",
    "axes.axisbelow": True,
    "lines.linewidth": 1.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": True,
}


# ---------- Shared helpers ----------
def styled(draw):
    """Run one figure function under the shared style."""

    @functools.wraps(draw)
    def wrapper(*args, **kwargs):
        with plt.rc_context(STYLE):
            return draw(*args, **kwargs)

    return wrapper


def new_fig(width: float, height: float, nrows: int = 1, ncols: int = 1, **kwargs):
    """Figure with constrained layout and the panel spacing used throughout."""
    fig, axes = plt.subplots(nrows, ncols, figsize=(width, height), constrained_layout=True, **kwargs)
    fig.get_layout_engine().set(hspace=0.35, wspace=0.30, w_pad=0.04, h_pad=0.04)
    return fig, axes


def save(fig: plt.Figure, stem: str) -> list[Path]:
    """Check the text sizes, then write the PDF and a 300 dpi PNG with a tight bounding box."""
    fig.canvas.draw()
    sizes = [
        (t.get_text(), t.get_fontsize())
        for t in fig.findobj(Text)
        if t.get_visible() and t.get_text().strip()
    ]
    bad = [s for s in sizes if not FONT_MIN <= s[1] <= FONT_MAX]
    if bad:
        raise ValueError(f"{stem}: text outside {FONT_MIN}-{FONT_MAX} pt: {bad[:3]}")
    paths = [cfg.CHARTS_DIR / f"{stem}.pdf", cfg.CHARTS_DIR / f"{stem}.png"]
    fig.savefig(paths[0], dpi=300, bbox_inches="tight", backend="pdf", transparent=False)
    fig.savefig(paths[1], dpi=300, bbox_inches="tight", transparent=False)
    plt.close(fig)
    return paths


def h_grid(ax: plt.Axes) -> None:
    """Horizontal grid behind the data."""
    ax.yaxis.grid(True, color=GRID, linewidth=0.5, zorder=0)
    ax.xaxis.grid(False)


def short_band(label: str) -> str:
    """'short (<3 d)' -> 'short'."""
    return str(label).split(" ")[0]


def size_ranked_colors(assignment: np.ndarray, k: int) -> list[str]:
    """Colour of each cluster id, by size: largest blue, then orange, then green, and so on."""
    order = np.argsort(-np.bincount(assignment, minlength=k), kind="stable")
    colors = [GREY] * k
    for rank, cluster_id in enumerate(order):
        colors[cluster_id] = SERIES[rank]
    return colors


# ---------- PCA figures ----------
@styled
def fig10_scree(variance: pd.DataFrame) -> list[Path]:
    """Variance per component (left) and cumulative variance (right), in two panels."""
    fig, (bars, line) = new_fig(FULL_WIDTH, 2.4, ncols=2)
    x = np.arange(1, len(variance) + 1)
    pct = variance["variance_explained_pct"].to_numpy()
    kept = x <= cfg.N_PCS
    bars.bar(x, pct, width=0.65, color=[BLUE if k else GREY for k in kept], edgecolor="none", zorder=3)
    for xi, value in zip(x, pct):
        bars.annotate(f"{value:.1f}", (xi, value), textcoords="offset points", xytext=(0, 2),
                      ha="center", va="bottom", fontsize=FONT_SMALL)
    bars.set_ylabel("Variance explained (%)")
    bars.set_ylim(0, pct.max() * 1.15)
    cumulative = variance["cumulative_pct"].to_numpy()
    line.plot(x, cumulative, color=ORANGE, marker="o", markersize=5, linewidth=1.5, zorder=3)
    for xi, value in zip(x, cumulative):
        line.annotate(f"{value:.0f}", (xi, value), textcoords="offset points", xytext=(0, 5),
                      ha="center", va="bottom", fontsize=FONT_SMALL)
    line.set_ylabel("Cumulative variance (%)")
    line.set_ylim(0, 108)
    for ax in (bars, line):
        ax.set_xticks(x)
        ax.set_xlabel("Principal component")
        h_grid(ax)
    return save(fig, "fig10_scree_cumulative_variance")


@styled
def fig11_loadings(loadings: pd.DataFrame, variance: pd.DataFrame) -> list[Path]:
    """Heatmap of the weight of each dimension in each kept component."""
    fig, ax = new_fig(SINGLE_WIDTH, 2.9)
    values = loadings.to_numpy()
    mesh = ax.pcolormesh(values, cmap=DIVERGING, vmin=-1, vmax=1, edgecolors="white", linewidth=0.5)
    ax.set_xlim(0, values.shape[1])
    ax.set_ylim(values.shape[0], 0)
    ax.set_xticks(np.arange(values.shape[1]) + 0.5)
    ax.set_xticklabels([f"{pc}\n({variance.loc[i, 'variance_explained_pct']:.1f}%)"
                        for i, pc in enumerate(loadings.columns)], rotation=0)
    ax.set_yticks(np.arange(values.shape[0]) + 0.5)
    ax.set_yticklabels([DIM_LABELS[d] for d in loadings.index])
    ax.tick_params(length=0)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            ax.text(j + 0.5, i + 0.5, f"{values[i, j]:.2f}".replace("-", "\u2212"), ha="center", va="center",
                    fontsize=FONT_SMALL, color="white" if abs(values[i, j]) > 0.6 else INK)
            if abs(values[i, j]) >= 0.4:  # outline the dominant loadings
                ax.add_patch(Rectangle((j, i), 1, 1, fill=False, edgecolor=INK, linewidth=1.3))
    for side in ax.spines.values():
        side.set_visible(False)
    bar = fig.colorbar(mesh, ax=ax, shrink=0.6, label="Loading")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2)
    return save(fig, "fig11_heatmap_pca_loadings")


@styled
def fig12_biplot(pca_result: dict) -> list[Path]:
    """All three PC pairs as scatters by stay band, with loading arrows and labels in a column."""
    scores, loadings, variance = pca_result["scores"], pca_result["loadings"], pca_result["variance"]
    fig, axes = new_fig(FULL_WIDTH, 5.6, nrows=2, ncols=2)
    fig.get_layout_engine().set(wspace=0.30, hspace=0.05)
    pairs = [("PC1", "PC2"), ("PC1", "PC3"), ("PC2", "PC3")]
    for ax, (px, py) in zip(axes.ravel(), pairs):
        for label in classify.CLASS_ORDER:
            part = scores[scores[cfg.CLASS_LABEL] == label]
            ax.scatter(part[px], part[py], s=20, alpha=0.6, color=CLASS_COLORS[short_band(label)],
                       edgecolors=INK, linewidths=0.3, label=short_band(label), zorder=2)
        ax.axhline(0, color="#DDDDDD", lw=0.5, zorder=1)
        ax.axvline(0, color="#DDDDDD", lw=0.5, zorder=1)
        scale = 0.55 * max(scores[px].abs().max(), scores[py].abs().max()) / loadings.abs().to_numpy().max()
        tips = {d: (loadings.loc[d, px] * scale, loadings.loc[d, py] * scale) for d in loadings.index}
        for dx, dy in tips.values():
            ax.annotate("", xy=(dx, dy), xytext=(0, 0), zorder=4,
                        arrowprops={"arrowstyle": "-|>,head_width=0.18,head_length=0.35",
                                    "color": RED, "lw": 1.2, "shrinkA": 0, "shrinkB": 0})
        reach = max(max(abs(x) for x, _ in tips.values()), max(abs(y) for _, y in tips.values()))
        xmin = min(scores[px].min(), -reach * 1.5) - 0.2
        xmax = max(scores[px].max(), reach * 1.5) + 0.2
        ymin = min(scores[py].min(), -reach * 1.3) - 0.2
        ymax = max(scores[py].max(), reach * 1.3) + 0.2
        # labels in an evenly spaced column at the right edge, joined to the tips by thin lines
        order = sorted(tips, key=lambda d: tips[d][1])
        slots = np.linspace(ymin + 0.1 * (ymax - ymin), ymax - 0.1 * (ymax - ymin), len(order))
        for dim, slot in zip(order, slots):
            dx, dy = tips[dim]
            ax.plot([dx * 1.05, xmax], [dy * 1.05, slot], color=GREY, lw=0.5, zorder=3)
            ax.text(xmax + 0.03 * (xmax - xmin), slot, DIM_LABELS[dim], fontsize=FONT_SMALL + 0.5,
                    ha="left", va="center", color=RED)
        ax.set_xlim(xmin, xmax)
        ax.set_ylim(ymin, ymax)
        ix, iy = int(px[2:]) - 1, int(py[2:]) - 1
        ax.set_xlabel(f"{px} score ({variance.loc[ix, 'variance_explained_pct']:.1f}% of variance)")
        ax.set_ylabel(f"{py} score ({variance.loc[iy, 'variance_explained_pct']:.1f}% of variance)")
    key = axes[1, 1]
    key.axis("off")
    handles, names = axes[0, 0].get_legend_handles_labels()
    key.legend(handles, names, loc="center", title="Stay band", title_fontsize=FONT_LEGEND, markerscale=1.5)
    return save(fig, "fig12_biplot_pc1_pc2_pc3")


# ---------- Classification figures ----------
def _short_feature(name: str) -> str:
    """Compact feature names so the tree nodes stay narrow."""
    names = {"icu_los_days_total": "ICU days", "drg_severity": "DRG sev", "drg_mortality": "DRG mort",
             "drg_missing": "No APR-DRG", "ed_los_hours": "ED hours", "anchor_age": "Age",
             "n_icu_stays": "ICU stays", "had_ed_visit": "ED visit", "had_icu_stay": "ICU stay"}
    if name in names:
        return names[name]
    return name.replace("admission_type_", "type=").replace("insurance_", "ins=").replace("OBSERVATION", "OBS")


def _blend(color: str, strength: float) -> tuple:
    """White at strength 0, the full colour at strength 1."""
    return tuple(1 - strength * (1 - c) for c in to_rgb(color))


@styled
def fig13_tree(result: dict, features: pd.DataFrame) -> list[Path]:
    """The fitted tree: square nodes tinted by majority class, darker where the node is purer."""
    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]  # sans type fits the narrow nodes
    fig, ax = new_fig(FULL_WIDTH, 4.6)
    classes = [short_band(c) for c in result["model"].classes_]
    artists = plot_tree(
        result["model"],
        feature_names=[_short_feature(c) for c in features.columns],
        class_names=classes,
        filled=False,
        rounded=False,
        impurity=False,
        proportion=False,
        precision=1,
        fontsize=FONT_NOTE,
        ax=ax,
    )
    gini_max = 1 - 1 / len(classes)
    for node in (a for a in artists if "samples" in a.get_text()):
        text = node.get_text()
        counts = [float(v) for v in re.search(r"value = \[([^\]]*)\]", text).group(1).split(",")]
        shares = np.array(counts) / sum(counts)
        strength = 0.12 + 0.88 * (1 - (1 - (shares**2).sum()) / gini_max)
        fill = _blend(CLASS_COLORS[classes[int(np.argmax(counts))]], strength)
        dark = 0.299 * fill[0] + 0.587 * fill[1] + 0.114 * fill[2] < 0.5
        node.set_color("white" if dark else INK)
        patch = node.get_bbox_patch()
        patch.set_facecolor(fill)
        patch.set_edgecolor(INK)
        patch.set_linewidth(0.6)
        if node.arrow_patch is not None:
            node.arrow_patch.set_color(INK)
            node.arrow_patch.set_linewidth(0.6)
        text = text.replace("samples = ", "n = ").replace("class = ", "").replace("value = ", "")
        node.set_text(re.sub(r"(?<=\d)\.0(?=[,\]])", "", text))
    return save(fig, "fig13_decision_tree")


@styled
def fig14_confusion(results: list[dict]) -> list[Path]:
    """Confusion matrices on the test rows: count and share of the true class in each cell."""
    fig, axes = new_fig(FULL_WIDTH, 3.0, ncols=2)
    names = [short_band(c) for c in classify.CLASS_ORDER]
    vmax = max(r["confusion"].to_numpy().max() for r in results)
    mesh = None
    for ax, result in zip(axes, results):
        matrix = result["confusion"].to_numpy()
        shares = matrix / matrix.sum(axis=1, keepdims=True)
        mesh = ax.pcolormesh(matrix, cmap=SEQUENTIAL, vmin=0, vmax=vmax, edgecolors="white", linewidth=0.5)
        ax.set_xlim(0, 3)
        ax.set_ylim(3, 0)
        ax.set_aspect("equal")
        for i in range(3):
            for j in range(3):
                dark = matrix[i, j] > vmax * 0.55
                color = "white" if dark else INK
                ax.text(j + 0.5, i + 0.43, str(matrix[i, j]), ha="center", va="center", fontsize=9,
                        fontweight="bold", color=color)
                ax.text(j + 0.5, i + 0.68, f"{shares[i, j]:.0%}", ha="center", va="center",
                        fontsize=FONT_SMALL, color=color)
        for d in range(3):  # box the correct predictions
            ax.add_patch(Rectangle((d, d), 1, 1, fill=False, edgecolor=INK, linewidth=1.2))
        ax.set_xticks(np.arange(3) + 0.5, names)
        ax.set_yticks(np.arange(3) + 0.5, names)
        ax.tick_params(length=0)
        ax.set_xlabel("Predicted label")
        ax.set_ylabel("True label")
        ax.set_title(f"{result['name']} (accuracy {result['accuracy']:.1%})")
        for side in ax.spines.values():
            side.set_visible(False)
    bar = fig.colorbar(mesh, ax=list(axes), shrink=0.8, label="Admissions")
    bar.outline.set_visible(False)
    bar.locator = matplotlib.ticker.MaxNLocator(integer=True)
    bar.update_ticks()
    return save(fig, "fig14_confusion_matrices")


@styled
def fig15_roc(results: list[dict]) -> list[Path]:
    """One-vs-rest ROC curves of both classifiers, one panel per band plus the macro average."""
    panels = [*classify.CLASS_ORDER, "macro"]
    fig, axes = new_fig(6.4, 6.0, nrows=2, ncols=2)
    fig.get_layout_engine().set(hspace=0.12, wspace=0.12)
    for ax, key in zip(axes.ravel(), panels):
        ax.plot([0, 1], [0, 1], color=GREY, lw=0.8, dashes=(2, 2), zorder=1)
        for result in results:
            curve = result["roc"][key]
            color = MODEL_COLORS[result["name"]]
            ax.fill_between(curve["fpr"], curve["tpr"], curve["fpr"], color=color, alpha=0.08, linewidth=0)
            ax.plot(curve["fpr"], curve["tpr"], color=color, lw=1.5, zorder=3,
                    label=f"{result['name']} (AUC = {curve['auc']:.3f})" if key == "macro" else f"{result['name']} (AUC = {curve['auc']:.2f})")
        ax.set_title("Macro average" if key == "macro" else f"Class: {short_band(key)}")
        ax.set_aspect("equal")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.legend(loc="lower right")
    fig.supxlabel("False positive rate", fontsize=FONT_LABEL)
    fig.supylabel("True positive rate", fontsize=FONT_LABEL)
    return save(fig, "fig15_roc_curves")


# ---------- Clustering figures ----------
@styled
def fig16_elbow(sweep: pd.DataFrame) -> list[Path]:
    """SSE (left) and silhouette (right) against k; the required k are orange."""
    fig, axes = new_fig(FULL_WIDTH, 2.5, ncols=2)
    needed = sweep[sweep["required_k"]]
    for ax, column, label in (
        (axes[0], "sse", "Within-cluster SSE (std. units)"),
        (axes[1], "silhouette", "Silhouette score"),
    ):
        ax.plot(sweep["k"], sweep[column], color=BLUE, marker="o", markersize=5, lw=1.5, zorder=3)
        ax.scatter(needed["k"], needed[column], s=30, color=ORANGE, edgecolors=INK, linewidths=0.3,
                   zorder=4, label="Required k (3, 4, 5)")
        ax.set_xticks(sweep["k"])
        ax.set_xlabel("Number of clusters k")
        ax.set_ylabel(label)
        h_grid(ax)
    for _, row in needed.iterrows():
        axes[0].annotate(f"{row['sse']:.0f}", (row["k"], row["sse"]), textcoords="offset points",
                         xytext=(5, 5), fontsize=FONT_SMALL)
    best = sweep.loc[sweep["silhouette"].idxmax()]
    axes[1].annotate(f"k = {int(best['k'])}: {best['silhouette']:.2f}", (best["k"], best["silhouette"]),
                     textcoords="offset points", xytext=(8, -3), fontsize=FONT_SMALL)
    axes[0].legend(loc="upper right")
    return save(fig, "fig16_elbow_silhouette")


@styled
def fig17_cluster_scatter(cluster_result: dict, scores: pd.DataFrame) -> list[Path]:
    """The three clusterings on the PC1-PC2 plane; colours follow cluster size, + marks the centre."""
    fig, axes = new_fig(FULL_WIDTH, 2.8, ncols=3, sharey=True, sharex=True)
    for ax, k in zip(axes, cfg.K_VALUES):
        assign = cluster_result["assignments"][k]
        colors = size_ranked_colors(assign, k)
        for c in range(k):
            mask = assign == c
            ax.scatter(scores.loc[mask, "PC1"], scores.loc[mask, "PC2"], s=18, alpha=0.7, color=colors[c],
                       edgecolors=INK, linewidths=0.3, label=f"C{c + 1}", zorder=2)
            ax.scatter(scores.loc[mask, "PC1"].mean(), scores.loc[mask, "PC2"].mean(), marker="+", s=80,
                       linewidths=1.5, color=INK, zorder=5)  # cluster centre
        ax.text(0.03, 0.96, f"k = {k}", transform=ax.transAxes, ha="left", va="top",
                fontsize=FONT_LABEL, fontweight="bold")
        ax.set_xlabel("PC1 score (std. units)")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=k, handletextpad=0.1,
                  columnspacing=0.8, markerscale=1.3)
    axes[0].set_ylabel("PC2 score (std. units)")
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)
    return save(fig, "fig17_kmeans_on_pc_plane")


@styled
def fig18_contingency(cluster_result: dict) -> list[Path]:
    """Cluster against stay band: shade is the share of the cluster, the number is the count."""
    fig, axes = new_fig(FULL_WIDTH, 3.0, ncols=3)
    names = [short_band(c) for c in classify.CLASS_ORDER]
    mesh = None
    for ax, k in zip(axes, cfg.K_VALUES):
        counts = cluster_result["crosstabs"][k].reindex(columns=classify.CLASS_ORDER).to_numpy()
        shares = counts / counts.sum(axis=1, keepdims=True)
        mesh = ax.pcolormesh(shares, cmap=SEQUENTIAL, vmin=0, vmax=1, edgecolors="white", linewidth=0.5)
        ax.set_xlim(0, 3)
        ax.set_ylim(k, 0)
        for i in range(k):
            for j in range(3):
                ax.text(j + 0.5, i + 0.5, str(counts[i, j]), ha="center", va="center", fontsize=FONT_NOTE,
                        color="white" if shares[i, j] > 0.55 else INK)
        ax.hlines(np.arange(1, k), 0, 3, color="white", lw=1.5)
        for i in range(k):  # outline each cluster's most common band (none if tied)
            if (counts[i] == counts[i].max()).sum() > 1:
                continue
            ax.add_patch(Rectangle((int(np.argmax(shares[i])), i), 1, 1, fill=False, edgecolor=INK, linewidth=1.3))
        ax.set_xticks(np.arange(3) + 0.5, names)
        ax.set_yticks(np.arange(k) + 0.5, [f"C{i + 1}" for i in range(k)])
        ax.tick_params(length=0)
        ax.set_xlabel("Stay band")
        ax.set_title(f"k = {k}")
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_ylabel("Cluster")
    bar = fig.colorbar(mesh, ax=list(axes), shrink=0.7, label="Share of cluster")
    bar.outline.set_visible(False)
    return save(fig, "fig18_cluster_vs_class")
