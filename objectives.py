"""A verdict on every data-mining question raised in the project.

Modeling left two questions untested: 2a (recover the stay band from attributes known at
admission) and 5 (unusually long ICU stays). Both are settled here, together with a descriptive
check on question 1, so every hypothesis gets a verdict. It also runs the severity
comparison proposed in the revision of question 3.
"""

import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import train_test_split

import classify
import cluster
import config as cfg
import data_prep as dp
import features as ft

# Valid: the data support every claim in the hypothesis. Invalid: at least one claim is not
# supported by this data, which does not prove the opposite.
# "Valid (weak)" still counts as valid: the claims hold, but the test says little.
VALID, INVALID = "Valid", "Invalid"
WEAK = "Valid (weak)"

NURSING_FACILITY = "TRANSFER FROM SKILLED NURSING FACILITY"


# ---------- Question 1: do deaths concentrate in severe emergency admissions? ----------
def test_q1(table: pd.DataFrame) -> dict:
    """Death rate by urgency and by DRG severity level.

    Modeling skipped death (15 of 275 admissions) because 15 cases are too few for a
    classifier. This function checks the hypothesis by description. If older, severe,
    emergency admissions carry the deaths, the death rate rises across those groups.
    """
    frame = table.copy()
    frame["urgency"] = frame["admission_type"].map(cfg.URGENCY_MAP)
    frame["died"] = frame["hospital_expire_flag"].astype(int)

    by_urgency = (
        frame.groupby("urgency")["died"].agg(admissions="size", deaths="sum").reset_index()
    )
    by_urgency["death_rate"] = by_urgency["deaths"] / by_urgency["admissions"]

    severity = frame.dropna(subset=["drg_severity"]).copy()
    severity["drg_severity"] = severity["drg_severity"].astype(int)
    by_severity = (
        severity.groupby("drg_severity")["died"].agg(admissions="size", deaths="sum").reset_index()
    )
    by_severity["death_rate"] = by_severity["deaths"] / by_severity["admissions"]

    died, survived = frame[frame["died"] == 1], frame[frame["died"] == 0]
    profile = pd.DataFrame(
        {
            "group": ["died", "survived"],
            "n": [len(died), len(survived)],
            "mean_age": [died["anchor_age"].mean(), survived["anchor_age"].mean()],
            "share_icu": [died["had_icu_stay"].mean(), survived["had_icu_stay"].mean()],
            "mean_drg_severity": [
                died["drg_severity"].astype(float).mean(),
                survived["drg_severity"].astype(float).mean(),
            ],
        }
    )
    urgency = frame["urgency"]
    grade = frame["drg_severity"].astype(float)  # missing grades never count as high severity
    older = frame["anchor_age"] >= cfg.Q1_OLDER_AGE
    emergency = urgency == "Emergency"
    high = grade >= cfg.Q1_HIGH_SEVERITY
    extreme = grade == grade.max()
    groups = {
        "older, emergency, severity 3-4": older & emergency & high,
        "older, emergency, severity 4": older & emergency & extreme,
        "emergency": emergency,
        "severity 4, emergency": extreme & emergency,
        "severity 4, not emergency": extreme & ~emergency,
    }
    joint = pd.DataFrame(
        [
            {
                "group": name,
                "admissions": int(mask.sum()),
                "deaths": int(frame.loc[mask, "died"].sum()),
                "death_rate": frame.loc[mask, "died"].mean(),
                "all_other_admissions": int((~mask).sum()),
                "all_other_deaths": int(frame.loc[~mask, "died"].sum()),
                "all_other_death_rate": frame.loc[~mask, "died"].mean(),
            }
            for name, mask in groups.items()
        ]
    )
    # One-sided Fisher exact test of a higher death rate in the group. It does not allow for the
    # group having been chosen after earlier results.
    joint["fisher_p_higher"] = [
        fisher_exact(
            [
                [row.deaths, row.admissions - row.deaths],
                [row.all_other_deaths, row.all_other_admissions - row.all_other_deaths],
            ],
            alternative="greater",
        ).pvalue
        for row in joint.itertuples()
    ]
    top_severity = by_severity.loc[by_severity["drg_severity"].idxmax()]
    return {
        "by_urgency": by_urgency,
        "by_severity": by_severity,
        "profile": profile,
        "joint": joint,
        "n_deaths": int(frame["died"].sum()),
        "rate_at_top_severity": float(top_severity["death_rate"]),
        "rate_overall": float(frame["died"].mean()),
        "severity_monotone": bool(by_severity["death_rate"].is_monotonic_increasing),
    }


# ---------- Question 2a: stay band from attributes known at admission ----------
def admission_time_matrix(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Design matrix restricted to what the hospital knows when the patient is admitted.

    Modeling reached 60 to 63% accuracy using ICU days, ICU stays and the two DRG levels, none of
    which exist yet at admission. They are dropped here, along with hospital_los_days, which the
    label is cut from.
    """
    imputed = ft.impute_drg(table)
    numeric = imputed[list(cfg.ADMIT_TIME_FEATURES)].astype(float)
    extra = imputed[["had_ed_visit"]].astype(int)
    nominal = pd.get_dummies(
        imputed[list(cfg.ADMIT_TIME_NOMINAL)].astype("string").fillna("MISSING"),
        prefix=list(cfg.ADMIT_TIME_NOMINAL),
        dtype=int,
    )
    features = pd.concat([numeric, extra, nominal], axis=1)

    banned = ("icu", "drg", "hospital_los")
    leaked = [c for c in features.columns if any(b in c.lower() for b in banned)]
    dp.check(not leaked, f"post-admission columns leaked into the question 2a matrix: {leaked}")

    labels = pd.Categorical(
        imputed[cfg.CLASS_LABEL], categories=classify.CLASS_ORDER, ordered=True
    )
    return features, pd.Series(labels, name=cfg.CLASS_LABEL)


def test_q2a(table: pd.DataFrame) -> dict:
    """Train the modeling classifiers on admission-time attributes only."""
    features, target = admission_time_matrix(table)
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=cfg.TEST_SIZE,
        random_state=cfg.RANDOM_STATE,
        stratify=target,
    )
    data = (x_train, x_test, y_train, y_test)
    baseline = float(pd.Series(y_test).value_counts(normalize=True).max())

    results = []
    for name, model in classify.make_models().items():
        result = classify.evaluate(model, name, data)
        result["cv_mean"], result["cv_std"] = classify.cross_validate(
            classify.make_models()[name], features, target
        )
        results.append(result)

    metrics = classify.metrics_table(results, baseline)
    metrics.insert(1, "feature_set", "admission-time only")
    return {
        "features": list(features.columns),
        "metrics": metrics,
        "best_accuracy": float(metrics["test_accuracy"].max()),
        "best_auc": float(metrics["macro_auc"].max()),
        "baseline": baseline,
    }


# ---------- Question 3 (revised after modeling): severity or stay length? ----------
def test_q3(table: pd.DataFrame) -> pd.DataFrame:
    """Agreement of the modeling clusterings with DRG severity and with the stay bands.

    Severity (median-filled, as in modeling) and hospital days are both clustering inputs, so
    neither comparison is independent of the clusters.
    """
    imputed = ft.impute_drg(table)
    assignments = cluster.run(table)["assignments"]
    targets = {
        "DRG severity": imputed["drg_severity"].astype(int).to_numpy(),
        "stay band": imputed[cfg.CLASS_LABEL].astype(str).to_numpy(),
    }
    return pd.DataFrame(
        [
            {
                "k": k,
                "compared_with": name,
                "ari": float(adjusted_rand_score(target, labels)),
                "nmi": float(normalized_mutual_info_score(target, labels)),
            }
            for k, labels in assignments.items()
            for name, target in targets.items()
        ]
    )


# ---------- Question 4: does the arrival route determine the discharge destination? ----------
def test_q4(table: pd.DataFrame, q4_rules: pd.DataFrame) -> dict:
    """The nursing-facility hypothesis and the strongest arrival-to-discharge rule overall."""
    from_nursing = table[table["admission_location"] == NURSING_FACILITY]
    returned = from_nursing["discharge_location"].map(
        lambda v: cfg.DISCHARGE_MAP.get(v) == "Facility" if pd.notna(v) else False
    )
    back_to_nursing = from_nursing["discharge_location"] == "SKILLED NURSING FACILITY"
    reportable = q4_rules[q4_rules["reportable"]]
    best = reportable.iloc[0]
    return {
        "n_from_nursing": len(from_nursing),
        "n_returned_to_facility": int(returned.sum()),
        "n_returned_to_nursing": int(back_to_nursing.sum()),
        "nursing_destinations": from_nursing["discharge_location"].value_counts(dropna=False),
        "best_rule": f"{best['antecedent']} -> {best['consequent']}",
        "best_confidence": float(best["confidence"]),
        "best_lift": float(best["lift"]),
        "max_lift": float(reportable["lift"].max()),
    }


# ---------- Question 5: which ICU stays are unusually long, and what do they share? ----------
def test_q5(frames: dict, table: pd.DataFrame) -> dict:
    """Tukey outliers on ICU length of stay, with a profile of the stays they single out."""
    icustays = frames["icustays"].copy()
    los = icustays["los"].dropna()
    q1, q3 = los.quantile(0.25), los.quantile(0.75)
    threshold = q3 + cfg.TUKEY_IQR_FACTOR * (q3 - q1)
    icustays["is_outlier"] = icustays["los"] > threshold

    admission = table.set_index("hadm_id")
    icustays["anchor_age"] = icustays["hadm_id"].map(admission["anchor_age"])
    icustays["died"] = icustays["hadm_id"].map(admission["hospital_expire_flag"])
    icustays["drg_severity"] = icustays["hadm_id"].map(admission["drg_severity"]).astype(float)

    grouped = icustays.groupby("is_outlier")
    profile = pd.DataFrame(
        {
            "group": ["long stays (outliers)", "other stays"],
            "n": [int(grouped.size().get(True, 0)), int(grouped.size().get(False, 0))],
            "mean_los_days": [grouped["los"].mean().get(True), grouped["los"].mean().get(False)],
            "mean_age": [
                grouped["anchor_age"].mean().get(True),
                grouped["anchor_age"].mean().get(False),
            ],
            "death_rate": [grouped["died"].mean().get(True), grouped["died"].mean().get(False)],
            "mean_drg_severity": [
                grouped["drg_severity"].mean().get(True),
                grouped["drg_severity"].mean().get(False),
            ],
        }
    )
    units = (
        icustays.groupby(["first_careunit", "is_outlier"])
        .size()
        .unstack(fill_value=0)
        .rename(columns={True: "long_stays", False: "other_stays"})
    )
    units["share_long"] = units["long_stays"] / (units["long_stays"] + units["other_stays"])
    units = units.sort_values("long_stays", ascending=False).reset_index()

    outliers = icustays[icustays["is_outlier"]]
    with_long = units[units["long_stays"] > 0]
    return {
        "threshold_days": float(threshold),
        "n_outliers": int(icustays["is_outlier"].sum()),
        "n_stays": len(icustays),
        "profile": profile,
        "units": units,
        "detail": outliers[
            ["hadm_id", "stay_id", "first_careunit", "los", "anchor_age", "drg_severity", "died"]
        ].sort_values("los", ascending=False),
        "age_gap": float(profile.loc[0, "mean_age"] - profile.loc[1, "mean_age"]),
        "n_units_with_long": len(with_long),
        "max_per_unit": int(with_long["long_stays"].max()),
        "max_unit_share": float(with_long["long_stays"].max() / len(outliers)),
    }


# ---------- The complete question list ----------
def test_q6(table: pd.DataFrame) -> dict:
    """Share of admissions with no APR-DRG grade, observation against the other urgency levels."""
    share = table["drg_missing"].groupby(table["admission_type"].map(cfg.URGENCY_MAP)).mean()
    return {
        "observation": float(share["Observation"]),
        "other_max": float(share.drop("Observation").max()),
    }


def question_table(
    q1: dict, q2a: dict, q3: pd.DataFrame, q4: dict, q5: dict, q6: dict, assoc_r: dict, seq_r: dict
) -> pd.DataFrame:
    """Every question the project raised, with its verdict and the evidence behind it."""
    top_itemset = assoc_r["top"].iloc[0]
    baskets = assoc_r["onehot"]
    observation = baskets[baskets["urg=Observation"]]
    obs_short = observation["los=short"].mean()
    obs_no_icu = observation["icu=no"].mean()
    other_short = baskets.loc[~baskets["urg=Observation"], "los=short"].mean()
    other_no_icu = baskets.loc[~baskets["urg=Observation"], "icu=no"].mean()
    large_itemsets = int((assoc_r["frequent"]["size"] >= cfg.ASSOC_MIN_ITEMSET_SIZE).sum())
    best_rule = assoc_r["selected"].iloc[0]
    escalation = seq_r["order_test"].set_index("pattern").loc["<(icu=no)(icu=yes)>"]

    joint, same = q1["joint"].iloc[0], q1["joint"].set_index("group")
    at_four_em = same.loc["severity 4, emergency", "death_rate"]
    at_four_other = same.loc["severity 4, not emergency", "death_rate"]
    ari = q3.pivot(index="compared_with", columns="k", values="ari")
    long_stays, other_stays = q5["profile"].iloc[0], q5["profile"].iloc[1]

    rows = [
        {
            "id": "1",
            "origin": "Exploration, revised after modeling",
            "question": "Does age, admission type, ICU stay and illness severity predict in-hospital death? Revised question: which characteristics separate deaths from survivors?",
            "technique": "Classification",
            "hypothesis": "Older emergency patients with high severity have higher risk.",
            "verdict": WEAK,
            "evidence": (
                f"Age {cfg.Q1_OLDER_AGE}+, emergency, severity 3-4: {joint['death_rate']:.1%} died "
                f"({joint['deaths']}/{joint['admissions']}), against {joint['all_other_death_rate']:.1%} "
                f"of all others. Only {joint['deaths']} deaths, and the group was tested after the "
                f"Modeling results. At severity 4, emergency adds no risk ({at_four_em:.1%} against "
                f"{at_four_other:.1%})."
            ),
        },
        {
            "id": "2a",
            "origin": "Modeling, split from an earlier question",
            "question": "Does data known at admission recover the stay band?",
            "technique": "Classification",
            "hypothesis": "Planned stays are short and emergency stays long, so admission data should suffice.",
            "verdict": INVALID,
            "evidence": (
                f"Best test accuracy is {q2a['best_accuracy']:.1%} (baseline {q2a['baseline']:.1%}), "
                "below the 62.7% reached with ICU and DRG features."
            ),
        },
        {
            "id": "2b",
            "origin": "Modeling, split from an earlier question",
            "question": "Which stay features separate short, medium and long stays?",
            "technique": "Classification",
            "hypothesis": "ICU use and severity separate the bands.",
            "verdict": VALID,
            "evidence": (
                "Modeling: 60.2% and 62.7% test accuracy against a 34.9% baseline (macro AUC 0.795 "
                "and 0.796), using ICU, DRG and other features."
            ),
        },
        {
            "id": "3",
            "origin": "Exploration, revised after modeling",
            "question": "Which admissions are similar in stay, ICU use, age and severity? Revised question: are the groups distinct, and do they match severity better than stay length?",
            "technique": "Clustering",
            "hypothesis": "Short planned stays separate from long emergency stays with ICU care.",
            "verdict": INVALID,
            "evidence": (
                "Weak groups: silhouette 0.256 at k = 3. At k = 3, agreement (ARI) is "
                f"{ari.loc['DRG severity', 3]:.2f} with severity and {ari.loc['stay band', 3]:.2f} "
                "with stay band."
            ),
        },
        {
            "id": "4",
            "origin": "Exploration",
            "question": "Which admission locations lead to which discharge locations?",
            "technique": "Association rules",
            "hypothesis": "Patients admitted from a nursing facility usually return to one.",
            "verdict": f"{INVALID} (n = {q4['n_from_nursing']})",
            "evidence": (
                f"Only {q4['n_returned_to_nursing']} of {q4['n_from_nursing']} return to skilled "
                f"nursing, which is not a majority. {q4['n_returned_to_facility']} of {q4['n_from_nursing']} go "
                "to some facility type. Four cases are too few to conclude."
            ),
        },
        {
            "id": "5",
            "origin": "Exploration",
            "question": "Which ICU stays are unusually long, and what do they share?",
            "technique": "Outlier detection",
            "hypothesis": "They share older age or a specific care unit.",
            "verdict": INVALID,
            "evidence": (
                f"The {q5['n_outliers']} long stays average {q5['age_gap']:.1f} years older, with at "
                f"most {q5['max_per_unit']} per care unit. Severity is higher "
                f"({long_stays['mean_drg_severity']:.2f} against {other_stays['mean_drg_severity']:.2f})."
            ),
        },
        {
            "id": "6",
            "origin": "Modeling",
            "question": "How do observation stays differ from other admissions?",
            "technique": "Clustering and association",
            "hypothesis": "They are short, avoid the ICU and lack a DRG grade.",
            "verdict": VALID,
            "evidence": (
                f"Observation against other admissions: short {obs_short:.1%} against "
                f"{other_short:.1%}; no ICU {obs_no_icu:.1%} against {other_no_icu:.1%}; no APR-DRG "
                f"grade {q6['observation']:.1%} against at most {q6['other_max']:.1%} at any other level."
            ),
        },
        {
            "id": "7",
            "origin": "Pattern mining",
            "question": "Which admission details occur together between arrival and discharge?",
            "technique": "Association rules",
            "hypothesis": f"Some combinations occur often (at least {cfg.ASSOC_MIN_SUPPORT:.0%} support).",
            "verdict": WEAK,
            "evidence": (
                f"{large_itemsets} item-sets of two or more items reach {cfg.ASSOC_MIN_SUPPORT:.0%} "
                f"support; the top one has {top_itemset['support']:.1%}. The top reported rule has "
                f"{best_rule['confidence']:.1%} confidence."
            ),
        },
        {
            "id": "8",
            "origin": "Pattern mining",
            "question": "Do a patient's repeat admissions follow a common order?",
            "technique": "Sequential patterns",
            "hypothesis": "Care escalates: lighter admissions first, intensive care later.",
            "verdict": INVALID,
            "evidence": (
                f"No-ICU then ICU holds for {int(escalation['observed_count'])} of "
                f"{seq_r['n_sequences']} patients. Random orders average "
                f"{escalation['shuffled_mean_count']:.1f}, and "
                f"{escalation['share_shuffles_at_least_observed']:.0%} of shuffles reach "
                f"{int(escalation['observed_count'])} or more."
            ),
        },
    ]
    return pd.DataFrame(rows)


def run(frames: dict, table: pd.DataFrame, assoc_r: dict, seq_r: dict) -> dict:
    """Settle the open questions and assemble the question list."""
    q1 = test_q1(table)
    q2a = test_q2a(table)
    q3 = test_q3(table)
    q4 = test_q4(table, assoc_r["q4"])
    q5 = test_q5(frames, table)
    questions = question_table(q1, q2a, q3, q4, q5, test_q6(table), assoc_r, seq_r)

    # Count by the first word, so a qualifier in brackets does not make a separate verdict.
    counts = questions["verdict"].str.split().str[0].value_counts()
    return {
        "q1": q1,
        "q2a": q2a,
        "q3": q3,
        "q4": q4,
        "q5": q5,
        "questions": questions,
        "verdict_counts": counts.rename_axis("verdict").reset_index(name="n_questions"),
    }
