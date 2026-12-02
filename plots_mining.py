"""Pattern-mining figures (fig19 to fig22), in the modeling-figure style.

The palette, style context, figure sizes and the font-size check all come from plots_modeling, so the
all figures print identically.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from plots_modeling import (
    BLUE,
    FONT_LEGEND,
    FONT_SMALL,
    FULL_WIDTH,
    GREY,
    INK,
    SEQUENTIAL,
    h_grid,
    new_fig,
    save,
    styled,
)

N_SEQ_PATTERNS_SHOWN = 8
MIN_ROUTE_ADMISSIONS = 5  # arrival routes below this are left out of the heatmap
HIGHLIGHT_EDGE = "#E69F00"  # amber outline, visible on the blue heatmap


ARROW = r"$\rightarrow$"  # mathtext, renders the same arrow in every figure


def item_label(items: str) -> str:
    """`src=ED, urg=Emergency` -> `src=ED + urg=Emergency`, which reads better on an axis."""
    return " + ".join(part.strip() for part in items.split(","))


def pattern_label(pattern: str) -> str:
    """`<(a)(b)>` -> mathtext angle brackets with an arrow between the elements."""
    inner = pattern.strip("<>").replace(")(", f") {ARROW} (")
    return rf"$\langle${inner}$\rangle$"


# ---------- Association figures ----------
@styled
def fig19_itemsets(top: pd.DataFrame) -> list[Path]:
    """Support of the five reported item-sets."""
    fig, sets = new_fig(FULL_WIDTH * 0.75, 2.1)

    labels = [item_label(s) for s in top["items"]]
    y = np.arange(len(labels))[::-1]
    sets.barh(y, top["support"] * 100, height=0.62, color=BLUE, edgecolor="none", zorder=3)
    for yi, support, count in zip(y, top["support"], top["count"]):
        sets.annotate(
            f"{support * 100:.1f}% ({count})",
            (support * 100, yi),
            textcoords="offset points",
            xytext=(4, 0),
            va="center",
            fontsize=FONT_SMALL,
        )
    sets.set_yticks(y, labels, fontsize=FONT_SMALL)
    sets.set_xlabel("Support (% of 275 admissions)")
    sets.set_xlim(0, top["support"].max() * 100 * 1.25)
    sets.xaxis.grid(True, color="#EEEEEE", linewidth=0.5, zorder=0)
    sets.yaxis.grid(False)
    return save(fig, "fig19_itemset_support")


@styled
def fig20_confidence_lift(rules: pd.DataFrame, selected: pd.DataFrame) -> list[Path]:
    """Confidence against lift for every rule from the five item-sets.

    The line at lift 1 marks independence: a rule on it says nothing, even with high
    confidence, so confidence alone cannot rank rules.
    """
    fig, ax = new_fig(FULL_WIDTH, 3.0)
    chosen = set(zip(selected["antecedent"], selected["consequent"]))
    is_chosen = [(a, c) in chosen for a, c in zip(rules["antecedent"], rules["consequent"])]

    ax.axhline(1.0, color=INK, linewidth=0.9, linestyle="--", zorder=2)
    ax.scatter(
        rules.loc[[not c for c in is_chosen], "confidence"] * 100,
        rules.loc[[not c for c in is_chosen], "lift"],
        s=26, color=GREY, edgecolors="none", zorder=3, label="Other rules from the five item-sets",
    )
    ax.scatter(
        rules.loc[is_chosen, "confidence"] * 100,
        rules.loc[is_chosen, "lift"],
        s=46, color=BLUE, edgecolors=INK, linewidths=0.4, zorder=4, label="Reported rules",
    )
    # Only the short rule id is on the point; the four rules are spelled out in the key below,
    # which keeps the labels from colliding where two rules have almost the same confidence.
    # R3 is immediately left of another rule's marker, so its label goes below the point.
    offsets = {"R1": (8, 3), "R2": (8, -10), "R3": (-4, -12), "R4": (8, -10)}
    for rule in selected.itertuples():
        ax.annotate(
            rule.rule_id,
            (rule.confidence * 100, rule.lift),
            textcoords="offset points",
            xytext=offsets.get(rule.rule_id, (8, 3)),
            fontsize=FONT_SMALL,
            fontweight="bold",
        )
    ax.set_xlabel("Confidence (%)")
    ax.set_ylabel("Lift")
    ax.set_xlim(rules["confidence"].min() * 100 - 5, 100)
    ax.set_ylim(rules["lift"].min() - 0.12, rules["lift"].max() + 0.12)
    ax.annotate(
        "lift = 1: antecedent and consequent are independent",
        (ax.get_xlim()[1], 1.0),
        textcoords="offset points",
        xytext=(-4, 4),
        ha="right",
        fontsize=FONT_SMALL,
        color=INK,
    )
    ax.legend(loc="upper left", fontsize=FONT_LEGEND)
    h_grid(ax)
    return save(fig, "fig20_confidence_vs_lift")


@styled
def fig21_arrival_destination(q4: pd.DataFrame) -> list[Path]:
    """Confidence of every arrival-route to discharge-destination rule: the question 4 answer."""
    grid = q4.pivot(index="antecedent", columns="consequent", values="confidence")
    counts = q4.pivot(index="antecedent", columns="consequent", values="count")
    # A route used by a handful of admissions reaches 100% confidence on a single case and would
    # set the colour scale for the whole grid. The full table is in Assoc_Arrival_Destination.
    keep = counts.sum(axis=1) >= MIN_ROUTE_ADMISSIONS
    grid, counts = grid[keep], counts[keep]
    order = counts.sum(axis=1).sort_values(ascending=False).index
    grid, counts = grid.loc[order], counts.loc[order]
    column_order = counts.sum().sort_values(ascending=False).index
    grid, counts = grid[column_order], counts[column_order]

    fig, ax = new_fig(FULL_WIDTH, 2.9)
    values = grid.to_numpy(dtype=float) * 100
    image = ax.imshow(values, cmap=SEQUENTIAL, vmin=0, vmax=np.nanmax(values), aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            count = counts.to_numpy()[i, j]
            if np.isnan(values[i, j]):
                continue
            shade = "white" if values[i, j] > np.nanmax(values) * 0.6 else INK
            ax.annotate(
                f"{values[i, j]:.0f}%\n({int(count)})",
                (j, i),
                ha="center",
                va="center",
                fontsize=FONT_SMALL,
                color=shade,
            )
    ax.set_xticks(range(len(column_order)), [c.replace("dest=", "") for c in column_order], fontsize=FONT_SMALL)
    ax.set_yticks(range(len(order)), [r.replace("src=", "") for r in order], fontsize=FONT_SMALL)
    # Outline the most confident rule with at least 5% support.
    best = q4[q4["reportable"]].sort_values("confidence", ascending=False).iloc[0]
    column = list(column_order).index(best["consequent"])
    row = list(order).index(best["antecedent"])
    ax.add_patch(
        Rectangle((column - 0.47, row - 0.46), 0.94, 0.92, fill=False,
                  edgecolor=HIGHLIGHT_EDGE, linewidth=2.2, zorder=4)
    )
    ax.set_xlabel("Discharge destination")
    ax.set_ylabel("Arrival route")
    ax.grid(False)
    bar = fig.colorbar(image, ax=ax, pad=0.02, fraction=0.045)
    bar.set_label("Confidence (%)", fontsize=FONT_SMALL)
    bar.ax.tick_params(labelsize=FONT_SMALL)
    return save(fig, "fig21_arrival_to_destination")


# ---------- Sequential figure ----------
@styled
def fig22_sequences(patterns: pd.DataFrame, top: pd.DataFrame, n_sequences: int) -> list[Path]:
    """Support of the most frequent multi-admission patterns, with the top two highlighted."""
    sequential = patterns[patterns["n_elements"] >= 2].head(N_SEQ_PATTERNS_SHOWN)
    reported = set(top["pattern"])

    fig, ax = new_fig(FULL_WIDTH, 3.0)
    y = np.arange(len(sequential))[::-1]
    colors = [BLUE if p in reported else GREY for p in sequential["pattern"]]
    ax.barh(y, sequential["support"] * 100, height=0.64, color=colors, edgecolor="none", zorder=3)
    for yi, support, count in zip(y, sequential["support"], sequential["count"]):
        ax.annotate(
            f"{support * 100:.1f}% ({count})",
            (support * 100, yi),
            textcoords="offset points",
            xytext=(4, 0),
            va="center",
            fontsize=FONT_SMALL,
        )
    ax.set_yticks(y, [pattern_label(p) for p in sequential["pattern"]], fontsize=FONT_SMALL)
    ax.set_xlabel(f"Support (% of the {n_sequences} patients with two or more admissions)")
    ax.set_xlim(0, sequential["support"].max() * 100 * 1.30)
    ax.xaxis.grid(True, color="#EEEEEE", linewidth=0.5, zorder=0)
    ax.yaxis.grid(False)
    handles = [
        plt.Line2D([], [], marker="s", linestyle="", markersize=7, color=BLUE, label="Reported patterns"),
        plt.Line2D([], [], marker="s", linestyle="", markersize=7, color=GREY, label="Other frequent patterns"),
    ]
    ax.legend(handles=handles, loc="lower right", fontsize=FONT_LEGEND)
    return save(fig, "fig22_sequential_patterns")


# ---------- Images of the console output ----------
CONSOLE_BG = "#F6F7F9"
CONSOLE_HI = "#FFE9A8"  # amber band behind the key lines
CONSOLE_LINE_PT = 1.55  # line spacing, in multiples of the font size


@styled
def console_figure(text: str, highlights: tuple, stem: str, caption: str) -> list[Path]:
    """Render captured console output as a figure, with the named lines highlighted.

    The text is the real output of the run, with nothing retyped. A line is
    highlighted when it contains any of the `highlights` substrings.
    """
    lines = text.rstrip("\n").split("\n")
    width = FULL_WIDTH
    height = 0.42 + len(lines) * FONT_SMALL * CONSOLE_LINE_PT / 72

    fig, ax = new_fig(width, height)
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(lines) + 1.4)
    ax.add_patch(
        Rectangle((0, 0), 1, len(lines) + 1.4, facecolor=CONSOLE_BG, edgecolor=GREY,
                  linewidth=0.6, zorder=0)
    )
    ax.text(0.012, len(lines) + 0.72, caption, fontsize=FONT_SMALL, fontweight="bold",
            family="sans-serif", va="center", zorder=3)

    for index, line in enumerate(lines):
        y = len(lines) - index - 0.1
        marked = any(key in line for key in highlights)
        if marked:
            ax.add_patch(
                Rectangle((0.008, y - 0.34), 0.984, 0.92, facecolor=CONSOLE_HI,
                          edgecolor="none", zorder=1)
            )
        ax.text(0.016, y, line, fontsize=FONT_SMALL, family="monospace", va="center",
                color=INK, fontweight="bold" if marked else "normal", zorder=2)
    return save(fig, stem)
