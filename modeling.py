"""Modeling pipeline: PCA, classification and clustering of the MIMIC-IV demo admissions.

Usage: python3 modeling.py

Reads the exploratory-analysis sheets from the workbook, adds the modeling sheets, and writes the figures and
supporting tables to outputs/.
"""

import argparse
from pathlib import Path

import pandas as pd

import classify
import cluster
import config as cfg
import data_prep as dp
import features as ft
import pca as pca_task
import plots_explore
import plots_modeling


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Run the Modeling pipeline.")
    parser.add_argument("--data-dir", type=Path, default=cfg.DATA_DIR)
    return parser.parse_args(argv)


def write_modeling_sheets(path: Path, pca_r: dict, cls_r: dict, clu_r: dict) -> None:
    """Rewrite the workbook with the exploratory-analysis sheets plus the modeling sheets."""
    sheets = {
        "PCA_Input_7dims": pca_r["input"],
        "PCA_Variance": pca_r["variance"],
        "PCA_Loadings": pca_r["loadings"].reset_index(names="dimension"),
        "PCA_Scores_3PCs": pca_r["scores"],
        "PCA_CompleteCaseCheck": pca_r["complete_case"],
        "Classification_Data": cls_r["labelled"],
        "Classification_Metrics": cls_r["metrics"],
        "Classification_PerClass": cls_r["per_class"],
        "Classification_Importance": cls_r["importances"],
        "Classification_DepthSweep": cls_r["depth_sweep"],
        "Classification_AUCGap": cls_r["auc_gap"],
        "Classification_Boundary": cls_r["boundary"],
        "Clustering_SSE": clu_r["sweep"],
        "Clustering_vs_Classes": clu_r["comparison"],
    }
    for k in cfg.K_VALUES:
        sheets[f"Cluster_Profile_k{k}"] = clu_r["profiles"][k].reset_index()
        sheets[f"Cluster_Imputed_k{k}"] = clu_r["imputed_share"][k].reset_index()
    assignments = pd.DataFrame({f"cluster_k{k}": clu_r["assignments"][k] + 1 for k in cfg.K_VALUES})
    sheets["Clustering_Assignments"] = pd.concat(
        [pca_r["scores"][["hadm_id", cfg.CLASS_LABEL]], assignments], axis=1
    )
    with pd.ExcelWriter(path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
        for name in sheets:
            dp.format_sheet(writer.book[name])


def main(argv: list[str] | None = None) -> None:
    """Run the whole Modeling pipeline."""
    args = parse_args(argv)
    workbook = cfg.WORKBOOK_FILE
    dp.check(workbook.exists(), f"{workbook.name} not found; run explore.py first")
    cfg.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plots_explore.setup_style()

    frames = dp.prepare(dp.load_tables(args.data_dir))
    dp.validate(frames)
    table = ft.build_analysis_table(frames)

    pca_r = pca_task.run(table)
    cls_r = classify.run(table)
    clu_r = cluster.run(table)

    pca_r["input"].to_csv(cfg.PCA_INPUT_FILE, index=False)
    pca_r["loadings"].to_csv(cfg.PCA_LOADINGS_FILE)
    pca_r["scores"].to_csv(cfg.PCA_SCORES_FILE, index=False)
    cls_r["metrics"].to_csv(cfg.CLASSIFY_METRICS_FILE, index=False)
    clu_r["sweep"].to_csv(cfg.CLUSTER_SSE_FILE, index=False)
    write_modeling_sheets(workbook, pca_r, cls_r, clu_r)

    tree = next(r for r in cls_r["results"] if r["name"] == classify.TREE)
    figures = [
        *plots_modeling.fig10_scree(pca_r["variance"]),
        *plots_modeling.fig11_loadings(pca_r["loadings"], pca_r["variance"]),
        *plots_modeling.fig12_biplot(pca_r),
        *plots_modeling.fig13_tree(tree, cls_r["features"]),
        *plots_modeling.fig14_confusion(cls_r["results"]),
        *plots_modeling.fig15_roc(cls_r["results"]),
        *plots_modeling.fig16_elbow(clu_r["sweep"]),
        *plots_modeling.fig17_cluster_scatter(clu_r, pca_r["scores"]),
        *plots_modeling.fig18_contingency(clu_r),
    ]

    pd.set_option("display.width", 200)
    print("PCA variance:\n", pca_r["variance"].head(cfg.N_PCS).to_string(index=False))
    print("\nClassification:\n", cls_r["metrics"].to_string(index=False))
    print("\nClustering:\n", clu_r["comparison"].to_string(index=False))
    print(f"\n{len(figures)} figure files written; workbook updated: {workbook.name}")


if __name__ == "__main__":
    main()
