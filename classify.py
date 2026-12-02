"""Decision tree and Naive Bayes classifiers for the three hospital stay bands."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

import config as cfg
import data_prep as dp
import features as ft

CLASS_ORDER = list(cfg.HOSP_LABELS)  # short, medium, long: the natural order of the bands
TREE, BAYES = "Decision tree", "Naive Bayes"


def build_design_matrix(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Feature matrix and class label for the 275 admissions.

    The numeric block is the six PCA dimensions left after drop_leaky_dims. It omits
    hospital_los_days because los_band comes straight from it. The nominal block is one-hot encoded.
    Values keep their original units (days, hours, years, levels), so the thresholds in the
    decision tree figure read directly.
    """
    imputed = ft.impute_drg(table)
    dims = ft.drop_leaky_dims(cfg.PCA_DIMS)
    dp.check(
        "hospital_los_days" not in dims, "hospital_los_days leaked into the classifier features"
    )
    numeric = imputed[list(dims)].astype(float)
    extra = imputed[["had_ed_visit", "had_icu_stay", "drg_missing"]].astype(int)
    nominal = pd.get_dummies(
        imputed[list(cfg.NOMINAL_FEATURES)].astype("string").fillna("MISSING"),
        prefix=list(cfg.NOMINAL_FEATURES),
        dtype=int,
    )
    features = pd.concat([numeric, extra, nominal], axis=1)
    labels = pd.Categorical(imputed[cfg.CLASS_LABEL], categories=CLASS_ORDER, ordered=True)
    target = pd.Series(labels, name=cfg.CLASS_LABEL)
    dp.check(not target.isna().any(), "an admission has no stay band")
    dp.check(features.notna().all().all(), "the design matrix still has missing values")
    return features, target


def split(features: pd.DataFrame, target: pd.Series) -> tuple:
    """Stratified train/test split, so all three bands keep their share in both groups."""
    return train_test_split(
        features,
        target,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=target,
    )


def make_models() -> dict:
    """The two classifiers: a decision tree and Gaussian Naive Bayes.

    The tree is kept shallow and its leaves are kept above a floor: with only 192 training rows a
    fully grown tree memorises the training set and reports a misleading accuracy.
    """
    tree = DecisionTreeClassifier(
        max_depth=cfg.TREE_MAX_DEPTH,
        min_samples_leaf=cfg.TREE_MIN_LEAF,
        random_state=cfg.RANDOM_STATE,
    )
    return {TREE: tree, BAYES: GaussianNB()}


def one_vs_rest_roc(y_true: pd.Series, proba: np.ndarray) -> dict:
    """One ROC curve per class, plus the macro and micro averages.

    ROC is defined for two classes. With three bands each class is taken in turn as the positive
    one and the other two as negative, which gives three curves; the macro average is the mean of
    their rates on a common grid and the micro average pools every one-vs-rest decision.
    """
    codes = pd.Categorical(y_true, categories=CLASS_ORDER).codes
    curves = {}
    for i, name in enumerate(CLASS_ORDER):
        binary = (codes == i).astype(int)
        fpr, tpr, _ = roc_curve(binary, proba[:, i])
        curves[name] = {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)}

    grid = np.unique(np.concatenate([curves[n]["fpr"] for n in CLASS_ORDER]))
    mean_tpr = np.mean([np.interp(grid, curves[n]["fpr"], curves[n]["tpr"]) for n in CLASS_ORDER], 0)
    curves["macro"] = {"fpr": grid, "tpr": mean_tpr, "auc": auc(grid, mean_tpr)}

    onehot = np.eye(len(CLASS_ORDER), dtype=int)[codes]
    fpr, tpr, _ = roc_curve(onehot.ravel(), proba.ravel())
    curves["micro"] = {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)}
    return curves


def evaluate(model, name: str, data: tuple) -> dict:
    """Fit on the training rows, then score and build the ROC curves on the test rows."""
    x_train, x_test, y_train, y_test = data
    model.fit(x_train, y_train)
    predicted = model.predict(x_test)
    # predict_proba columns follow model.classes_ (alphabetical order), so realign them to CLASS_ORDER.
    column_of = {label: i for i, label in enumerate(model.classes_)}
    dp.check(set(column_of) == set(CLASS_ORDER), "model classes do not match CLASS_ORDER")
    proba = model.predict_proba(x_test)[:, [column_of[c] for c in CLASS_ORDER]]
    report = classification_report(
        y_test, predicted, labels=CLASS_ORDER, output_dict=True, zero_division=0
    )
    return {
        "name": name,
        "model": model,
        "accuracy": accuracy_score(y_test, predicted),
        "train_accuracy": accuracy_score(y_train, model.predict(x_train)),
        "confusion": pd.DataFrame(
            confusion_matrix(y_test, predicted, labels=CLASS_ORDER),
            index=[f"actual {c}" for c in CLASS_ORDER],
            columns=[f"predicted {c}" for c in CLASS_ORDER],
        ),
        "report": report,
        "roc": one_vs_rest_roc(y_test, proba),
        "predicted": predicted,
        "proba": proba,
        "y_test": y_test,
    }


def cross_validate(model, features: pd.DataFrame, target: pd.Series) -> tuple[float, float]:
    """Mean and standard deviation of stratified k-fold accuracy over all 275 rows.

    A single 83-row test set is noisy, so cross-validation is reported beside it.
    """
    folds = StratifiedKFold(n_splits=cfg.CV_FOLDS, shuffle=True, random_state=cfg.RANDOM_STATE)
    scores = cross_val_score(model, features, target, cv=folds, scoring="accuracy")
    return float(scores.mean()), float(scores.std())


def sweep_row(label: str, model, features: pd.DataFrame, target: pd.Series) -> dict:
    """Cross-validated and training accuracy of one model, as a row of the depth sweep."""
    cv_mean, cv_std = cross_validate(model, features, target)
    return {
        "model": label,
        "cv_accuracy": round(cv_mean, 4),
        "cv_std": round(cv_std, 4),
        "train_accuracy": round(float(model.fit(features, target).score(features, target)), 4),
    }


def metrics_table(results: list[dict], baseline: float) -> pd.DataFrame:
    """One row per classifier with the headline metrics."""
    rows = []
    for result in results:
        report, roc = result["report"], result["roc"]
        rows.append(
            {
                "classifier": result["name"],
                "test_accuracy": round(result["accuracy"], 4),
                "train_accuracy": round(result["train_accuracy"], 4),
                "cv_mean_accuracy": round(result["cv_mean"], 4),
                "cv_std": round(result["cv_std"], 4),
                "macro_f1": round(report["macro avg"]["f1-score"], 4),
                "weighted_f1": round(report["weighted avg"]["f1-score"], 4),
                "macro_auc": round(roc["macro"]["auc"], 4),
                "micro_auc": round(roc["micro"]["auc"], 4),
                **{
                    f"auc_{name.split(' ')[0]}": round(roc[name]["auc"], 4) for name in CLASS_ORDER
                },
                "baseline_accuracy": round(baseline, 4),
            }
        )
    return pd.DataFrame(rows)


def per_class_table(results: list[dict]) -> pd.DataFrame:
    """Precision, recall, F1 and support for every class and classifier."""
    rows = []
    for result in results:
        for name in CLASS_ORDER:
            entry = result["report"][name]
            rows.append(
                {
                    "classifier": result["name"],
                    "class": name,
                    "precision": round(entry["precision"], 4),
                    "recall": round(entry["recall"], 4),
                    "f1": round(entry["f1-score"], 4),
                    "support": int(entry["support"]),
                    "auc": round(result["roc"][name]["auc"], 4),
                }
            )
    return pd.DataFrame(rows)


def importance_table(tree: DecisionTreeClassifier, columns: pd.Index) -> pd.DataFrame:
    """Features the tree split on, strongest first."""
    frame = pd.DataFrame({"feature": columns, "importance": tree.feature_importances_.round(4)})
    return frame[frame["importance"] > 0].sort_values("importance", ascending=False, ignore_index=True)


def depth_sweep(features: pd.DataFrame, target: pd.Series) -> pd.DataFrame:
    """Accuracy of trees of growing depth, plus a random forest as a rough ceiling.

    If accuracy stays flat as the tree grows, depth is not what limits the classifier.
    """
    rows = []
    for depth in (1, 2, 3, 4, 5, 6, 8, None):
        tree = DecisionTreeClassifier(
            max_depth=depth, min_samples_leaf=cfg.TREE_MIN_LEAF, random_state=cfg.RANDOM_STATE
        )
        label = f"tree, max depth {depth}" if depth else "tree, no depth limit"
        rows.append(sweep_row(label, tree, features, target))
    forest = RandomForestClassifier(n_estimators=500, random_state=cfg.RANDOM_STATE)
    rows.append(sweep_row("random forest, 500 trees", forest, features, target))
    return pd.DataFrame(rows)


def bootstrap_auc_gap(results: list[dict], draws: int = 2000) -> pd.DataFrame:
    """Naive Bayes minus decision tree AUC per class, with a 95% bootstrap interval.

    The 83 test admissions are resampled with replacement; each draw scores both models on the
    same resample, so the interval reflects the paired difference.
    """
    tree, bayes = (next(r for r in results if r["name"] == name) for name in (TREE, BAYES))
    codes = pd.Categorical(tree["y_test"], categories=CLASS_ORDER).codes
    rng = np.random.default_rng(cfg.RANDOM_STATE)
    gaps = []
    for _ in range(draws):
        pick = rng.integers(0, len(codes), len(codes))
        row = []
        for i in range(len(CLASS_ORDER)):
            truth = (codes[pick] == i).astype(int)
            if truth.min() == truth.max():
                row.append(np.nan)
                continue
            gap = roc_auc_score(truth, bayes["proba"][pick, i]) - roc_auc_score(
                truth, tree["proba"][pick, i]
            )
            row.append(gap)
        gaps.append(row)
    gaps = np.array(gaps)
    rows = []
    for i, name in enumerate(CLASS_ORDER):
        point = tree["roc"][name]["auc"], bayes["roc"][name]["auc"]
        low, high = np.nanpercentile(gaps[:, i], [2.5, 97.5])
        rows.append(
            {
                "class": name,
                "tree_auc": round(point[0], 4),
                "bayes_auc": round(point[1], 4),
                "gap_bayes_minus_tree": round(point[1] - point[0], 4),
                "ci_low": round(float(low), 4),
                "ci_high": round(float(high), 4),
            }
        )
    return pd.DataFrame(rows)


def boundary_errors(results: list[dict], table: pd.DataFrame, x_test: pd.DataFrame) -> pd.DataFrame:
    """Share of test errors, and of all test admissions, within one day of a 3- or 7-day cut-off."""
    days = table.loc[x_test.index, "hospital_los_days"].to_numpy()
    near = (np.abs(days - 3) <= 1) | (np.abs(days - 7) <= 1)
    rows = []
    for result in results:
        wrong = np.asarray(result["predicted"]) != np.asarray(result["y_test"])
        rows.append(
            {
                "classifier": result["name"],
                "n_errors": int(wrong.sum()),
                "errors_near_cutoff": int((wrong & near).sum()),
                "share_of_errors_near": round(float((wrong & near).sum() / wrong.sum()), 4),
                "share_of_test_near": round(float(near.mean()), 4),
                "n_test_near": int(near.sum()),
            }
        )
    return pd.DataFrame(rows)


def run(table: pd.DataFrame) -> dict:
    """Run the whole classification task and return its tables and results."""
    features, target = build_design_matrix(table)
    x_train, x_test, y_train, y_test = split(features, target)
    data = (x_train, x_test, y_train, y_test)

    # Always predicting the biggest class is the bar any classifier has to clear.
    baseline = float(pd.Series(y_test).value_counts(normalize=True).max())

    results = []
    for name, model in make_models().items():
        result = evaluate(model, name, data)
        result["cv_mean"], result["cv_std"] = cross_validate(
            make_models()[name], features, target
        )
        results.append(result)

    tree = next(r["model"] for r in results if r["name"] == TREE)
    labelled = features.assign(
        **{cfg.CLASS_LABEL: pd.Series(target).astype(str).to_numpy()},
        split=np.where(features.index.isin(x_train.index), "train", "test"),
        hadm_id=table["hadm_id"].to_numpy(),
    )
    return {
        "features": features,
        "results": results,
        "metrics": metrics_table(results, baseline),
        "per_class": per_class_table(results),
        "importances": importance_table(tree, features.columns),
        "depth_sweep": depth_sweep(features, target),
        "auc_gap": bootstrap_auc_gap(results),
        "boundary": boundary_errors(results, table, x_test),
        "labelled": labelled,
    }
