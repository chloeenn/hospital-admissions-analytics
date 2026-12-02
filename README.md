# Hospital Admissions Analytics and Pattern Mining

Python analysis of the [MIMIC-IV Clinical Database Demo (v2.2)](https://physionet.org/content/mimic-iv-demo/2.2/),
which holds 275 hospital admissions. Three scripts clean, describe, model and mine the data, and
write the results to one Excel workbook, CSV files and 24 figures.

**Stack:** Python 3.10+, pandas, NumPy, scikit-learn, mlxtend, matplotlib, openpyxl.

<p align="center">
  <img src="outputs/charts/fig12_biplot_pc1_pc2_pc3.png" width="45%" alt="PCA biplot">
  <img src="outputs/charts/fig17_kmeans_on_pc_plane.png" width="45%" alt="k-means clusters on the PCA plane">
</p>
<p align="center"><em>Left: PCA biplot of seven admission dimensions. Right: k-means clusters on the first two components.</em></p>

## Results

- **Stay length:** Naive Bayes and a decision tree sort admissions into short, medium and long
  stays with 63% and 60% test accuracy. Always guessing the most common class gives 35%.
- **Hypotheses:** nine hypotheses get a valid or invalid verdict with evidence. Five are invalid.
  For example, data known at admission predicts the stay band with only 51% accuracy.
- **Patterns:** Apriori finds 92 item-sets with at least 10% support. Sequential mining finds
  no common order of care across repeat admissions.
- **Checks:** an exhaustive search and the `prefixspan` package confirm the mining results.

<p align="center">
  <img src="outputs/charts/fig15_roc_curves.png" width="45%" alt="ROC curves">
  <img src="outputs/charts/fig20_confidence_vs_lift.png" width="45%" alt="Association rules: confidence versus lift">
</p>
<p align="center"><em>Left: ROC curves for both classifiers. Right: confidence and lift of the association rules.</em></p>

## Run it

    pip install -r requirements.txt
    python3 explore.py     # exploratory analysis, creates the workbook
    python3 modeling.py    # PCA, classification, clustering
    python3 mining.py      # association and sequential mining

Run the scripts in this order. Each one reads `dataset/` and adds its sheets and figures to
`outputs/mimic_analysis.xlsx`. To print one mining step with key lines highlighted and write no
files, run `python3 mining.py --show apriori` or `python3 mining.py --show sequence`.

## Scripts

| Script | Methods | Core modules |
|--------|---------|--------------|
| `explore.py` | Validation, summary statistics, outlier rules, nine charts | `data_prep.py`, `dictionary.py`, `plots_explore.py` |
| `modeling.py` | PCA, decision tree, Naive Bayes, k-means | `features.py`, `pca.py`, `classify.py`, `cluster.py` |
| `mining.py` | Apriori, sequential patterns, hypothesis tests | `assoc.py`, `sequence.py`, `objectives.py` |

`config.py` holds paths, thresholds and settings for all three.

## Outputs

`outputs/` holds the workbook, CSV tables for each step, and `charts/` with every figure as PDF and PNG.

## Data

The MIMIC-IV Clinical Database Demo is an open, de-identified subset of MIMIC-IV under the
Open Database License. Cite the data as: Johnson, A. et al., *MIMIC-IV Clinical Database Demo* (v2.2), PhysioNet.
