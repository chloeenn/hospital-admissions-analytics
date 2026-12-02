"""Exploratory analysis pipeline: workbook, statistics and figures for the MIMIC-IV demo tables.

Usage: python3 explore.py [--data-dir dataset]
"""

import argparse
from pathlib import Path

import pandas as pd

import config as cfg
import data_prep as dp
import plots_explore


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Run the Exploratory analysis pipeline.")
    parser.add_argument(
        "--data-dir", type=Path, default=cfg.DATA_DIR, help="folder with the CSV files"
    )
    return parser.parse_args(argv)


def draw_overview_figures(frames: dp.Frames) -> list[Path]:
    """Draw the five overview figures."""
    return [
        *plots_explore.draw_bar_admission_type(frames["admissions"]),
        *plots_explore.draw_histogram_icu_los(frames["icustays"]),
        *plots_explore.draw_box_age_by_gender(frames["patients"]),
        *plots_explore.draw_heatmap_severity_vs_mortality(frames["apr"]),
        *plots_explore.draw_scatter_icu_vs_hospital_los(frames["scatter"]),
    ]


def draw_dimension_figures(
    frames: dp.Frames, ordinal_and_circular: tuple[int, int, float, float]
) -> list[Path]:
    """Draw the four dimension figures, one per dimension."""
    median_level, mode_level, circular_mean, resultant_length = ordinal_and_circular
    return [
        *plots_explore.draw_pareto_admission_type(frames["admissions"]),
        *plots_explore.draw_bar_drg_mortality(frames["apr"], median_level, mode_level),
        *plots_explore.draw_bar_admit_hour(frames["admissions"], circular_mean, resultant_length),
        *plots_explore.draw_box_icu_los(frames["icustays"]),
    ]


def print_summary(summary: pd.DataFrame, files: list[Path]) -> None:
    """Print the entity summary table and the list of output files."""
    print(summary.to_string())
    print("All entities pass the entity checks.")
    print("\nOutput files:")
    for path in files:
        print(f"  {path.relative_to(cfg.BASE)}")


def main(argv: list[str] | None = None) -> None:
    """Run the whole pipeline."""
    args = parse_args(argv)
    cfg.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plots_explore.setup_style()

    raw = dp.load_tables(args.data_dir)
    frames = dp.prepare(raw)
    dp.validate(frames)
    summary = dp.summarize_entities(frames, raw)

    workbook = cfg.WORKBOOK_FILE
    dp.write_workbook(workbook, frames)
    ordinal_and_circular = dp.compute_ordinal_and_circular_stats(
        frames["apr"], frames["admissions"]["admit_hour"]
    )
    stats = dp.dimension_stats(
        frames["admissions"], frames["icustays"], frames["apr"], ordinal_and_circular
    )
    stats.to_csv(cfg.DIMENSION_STATS_FILE, index=False)
    dp.age_by_gender_stats(frames["patients"]).to_csv(cfg.FIG3_STATS_FILE, index=False)
    dp.build_data_dictionary(raw).to_csv(cfg.DICTIONARY_FILE, index=False)

    figures = draw_overview_figures(frames) + draw_dimension_figures(frames, ordinal_and_circular)
    files = [
        workbook,
        cfg.DIMENSION_STATS_FILE,
        cfg.DICTIONARY_FILE,
        cfg.FIG3_STATS_FILE,
        *figures,
    ]
    print_summary(summary, files)


if __name__ == "__main__":
    main()
