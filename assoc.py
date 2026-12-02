"""Association analysis of the admissions table.

One transaction per admission, items written as attribute=value. Frequent item-sets come from
Apriori (mlxtend); the five most frequent item-sets of size two or more yield the rules, and the
two most confident rules are scored with standard interest measures (lift, correlation, cosine and others).
"""

import itertools
import math

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

import config as cfg
import data_prep as dp

# Item families, in basket order. Each contributes at most one item to a transaction.
FAMILIES = ("src", "urg", "dest", "ins", "age", "los", "icu", "marital")

RAW_COLUMNS = (
    "hadm_id",
    "subject_id",
    "admission_location",
    "admission_type",
    "discharge_location",
    "insurance",
    "marital_status",
    "anchor_age",
    "hospital_los_days",
    "n_icu_stays",
    "hospital_expire_flag",
)


def band_word(label) -> str:
    """First word of a band label: `short (<3 d)` becomes the item value `short`."""
    return str(label).split(" ")[0]


def age_band(ages: pd.Series) -> pd.Series:
    """Exploratory-analysis age bands, reused to cut age the same way in mining."""
    return pd.cut(ages, cfg.AGE_BINS, right=False, labels=cfg.AGE_LABELS).astype(str)


def item_columns(table: pd.DataFrame) -> pd.DataFrame:
    """One column per item family, holding the item string or NA when the value is missing."""
    marital = table["marital_status"].map(lambda v: str(v).title() if pd.notna(v) else None)
    discharge = table["discharge_location"].map(
        lambda v: cfg.DISCHARGE_MAP[v] if pd.notna(v) else cfg.DISCHARGE_NOT_RECORDED
    )
    values = {
        "src": table["admission_location"].map(cfg.ADMIT_SOURCE_MAP),
        "urg": table["admission_type"].map(cfg.URGENCY_MAP),
        "dest": discharge,
        "ins": table["insurance"],
        "age": age_band(table["anchor_age"]),
        "los": table[cfg.CLASS_LABEL].map(band_word),
        "icu": table["had_icu_stay"].map({1: "yes", 0: "no"}),
        "marital": marital,
    }
    items = pd.DataFrame(index=table.index)
    for family in FAMILIES:
        column = pd.Series(values[family], index=table.index)
        items[family] = column.map(
            lambda v, name=family: f"{name}={v}" if pd.notna(v) else None
        )
    for family in ("src", "urg", "dest", "ins", "age", "los", "icu"):
        n_missing = int(items[family].isna().sum())
        dp.check(n_missing == 0, f"{family} is missing for {n_missing} admissions")
    return items


def build_transactions(table: pd.DataFrame) -> dict:
    """Build the raw, item and one-hot views of the transaction data."""
    raw = table[list(RAW_COLUMNS)].copy()
    items = item_columns(table)
    baskets = items.apply(lambda row: [v for v in row if pd.notna(v)], axis=1)

    transactions = pd.concat([table[["hadm_id"]], items], axis=1)
    transactions["n_items"] = baskets.map(len)
    transactions["basket"] = baskets.map(lambda b: ", ".join(b))

    vocabulary = sorted({item for basket in baskets for item in basket})
    onehot_all = pd.DataFrame(
        {item: baskets.map(lambda b, i=item: i in b) for item in vocabulary},
        index=table.index,
    )
    dp.check(len(onehot_all) == len(table), "the one-hot table lost admissions")

    # The mined item space drops the two patient families; see ASSOC_MINE_FAMILIES in config.
    mined = [item for item in vocabulary if item.split("=")[0] in cfg.ASSOC_MINE_FAMILIES]
    onehot = onehot_all[mined]

    # Items in nearly every transaction carry no information. Check for none.
    item_support = onehot_all.mean().sort_values(ascending=False)
    universal = item_support[item_support >= cfg.ASSOC_UNIVERSAL_SUPPORT]
    dp.check(
        universal.empty,
        f"items above {cfg.ASSOC_UNIVERSAL_SUPPORT:.0%} support: {list(universal.index)}",
    )

    support_frame = item_support.rename_axis("item").reset_index(name="support")
    support_frame["family"] = support_frame["item"].map(lambda i: i.split("=")[0])
    support_frame["mined"] = support_frame["family"].isin(cfg.ASSOC_MINE_FAMILIES)
    return {
        "raw": raw,
        "transactions": transactions,
        "onehot": onehot,
        "onehot_all": onehot_all,
        "baskets": list(baskets),
        "item_support": support_frame,
    }


def mine_itemsets(onehot: pd.DataFrame) -> pd.DataFrame:
    """Run Apriori and return every frequent item-set with its size, sorted by support."""
    frequent = apriori(onehot, min_support=cfg.ASSOC_MIN_SUPPORT, use_colnames=True)
    frequent["size"] = frequent["itemsets"].map(len)
    frequent["items"] = frequent["itemsets"].map(lambda s: ", ".join(sorted(s)))
    return frequent.sort_values(["support", "items"], ascending=[False, True]).reset_index(drop=True)


def top_itemsets(frequent: pd.DataFrame) -> pd.DataFrame:
    """The ASSOC_N_ITEMSETS most frequent item-sets of at least ASSOC_MIN_ITEMSET_SIZE items."""
    big = frequent[frequent["size"] >= cfg.ASSOC_MIN_ITEMSET_SIZE]
    dp.check(
        len(big) >= cfg.ASSOC_N_ITEMSETS,
        f"only {len(big)} item-sets of size >= {cfg.ASSOC_MIN_ITEMSET_SIZE} at "
        f"minsup {cfg.ASSOC_MIN_SUPPORT}",
    )
    top = big.head(cfg.ASSOC_N_ITEMSETS).copy()
    top.insert(0, "rank", range(1, len(top) + 1))
    return top


def support_of(onehot: pd.DataFrame, items) -> float:
    """Fraction of transactions containing every item in `items`."""
    columns = list(items)
    dp.check(bool(columns), "support of the empty item-set is undefined here")
    return float(onehot[columns].all(axis=1).mean())


def rules_from_itemsets(onehot: pd.DataFrame, top: pd.DataFrame) -> pd.DataFrame:
    """Every rule from splitting a top item-set into antecedent and consequent."""
    rows = []
    for itemset in top.itertuples():
        members = sorted(itemset.itemsets)
        for size in range(1, len(members)):
            for antecedent in itertools.combinations(members, size):
                consequent = tuple(i for i in members if i not in antecedent)
                support = support_of(onehot, members)
                support_a = support_of(onehot, antecedent)
                support_c = support_of(onehot, consequent)
                rows.append(
                    {
                        "from_itemset_rank": itemset.rank,
                        "antecedent": ", ".join(antecedent),
                        "consequent": ", ".join(consequent),
                        "support": support,
                        "support_antecedent": support_a,
                        "support_consequent": support_c,
                        "confidence": support / support_a,
                        "lift": (support / support_a) / support_c,
                    }
                )
    rules = pd.DataFrame(rows)
    return rules.sort_values(
        ["confidence", "antecedent", "consequent"], ascending=[False, True, True]
    ).reset_index(drop=True)


def select_rules(rules: pd.DataFrame) -> pd.DataFrame:
    """The two most and two least confident rules, labelled."""
    n = cfg.ASSOC_N_RULES
    most = rules.head(n).copy()
    most["selection"] = "most confident"
    least = rules.tail(n).iloc[::-1].copy()
    least["selection"] = "least confident"
    dp.check(
        most.index.intersection(least.index).empty,
        "the most and least confident rules overlap; lower the number of rules",
    )
    selected = pd.concat([most, least]).reset_index(drop=True)
    selected.insert(0, "rule_id", [f"R{i}" for i in range(1, len(selected) + 1)])
    return selected


def confidence_ties(rules: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    """Rules with the same confidence as a reported rule, left out of the report.

    When two rules have the same confidence, the sort order picks the one in the report. The sort
    is deterministic (confidence descending, then antecedent and consequent alphabetically), so
    the choice is reproducible, but the reader needs to know a tie was broken.
    """
    chosen = set(zip(selected["antecedent"], selected["consequent"]))
    rows = []
    for rule in selected.itertuples():
        for other in rules.itertuples():
            same = (other.antecedent, other.consequent)
            if same in chosen or abs(other.confidence - rule.confidence) > 1e-12:
                continue
            rows.append(
                {
                    "reported_rule_id": rule.rule_id,
                    "reported_rule": f"{{{rule.antecedent}}} -> {{{rule.consequent}}}",
                    "tied_rule": f"{{{other.antecedent}}} -> {{{other.consequent}}}",
                    "confidence": other.confidence,
                    "reported_lift": rule.lift,
                    "tied_lift": other.lift,
                }
            )
    return pd.DataFrame(rows)


def contingency(onehot: pd.DataFrame, antecedent, consequent) -> dict:
    """The 2x2 contingency table for one rule, in counts."""
    n = len(onehot)
    in_x = onehot[list(antecedent)].all(axis=1)
    in_y = onehot[list(consequent)].all(axis=1)
    f11 = int((in_x & in_y).sum())
    f10 = int((in_x & ~in_y).sum())
    f01 = int((~in_x & in_y).sum())
    f00 = int((~in_x & ~in_y).sum())
    dp.check(f11 + f10 + f01 + f00 == n, "the contingency table does not sum to N")
    return {"N": n, "f11": f11, "f10": f10, "f01": f01, "f00": f00}


def interest_measures(onehot: pd.DataFrame, antecedent, consequent) -> dict:
    """The interest measures for one rule, plus the counts behind them.

    Reported: Interest, Piatetsky-Shapiro, Correlation (the phi-coefficient), Cosine (IS) and
    All-confidence (h-confidence). Jaccard and the cross-support ratio are computed as supporting
    numbers.

    Lift and Interest are the same ratio. Lift is the usual name for a rule and interest for an
    item-set, so both are computed. Cosine and Jaccard do not change when f00, the number of
    admissions with neither side, changes.
    """
    cells = contingency(onehot, antecedent, consequent)
    n = cells["N"]
    items = [*antecedent, *consequent]
    p_x = cells["f11"] / n + cells["f10"] / n
    p_y = cells["f11"] / n + cells["f01"] / n
    p_xy = cells["f11"] / n
    singles = [float(onehot[item].mean()) for item in items]

    confidence = p_xy / p_x
    lift = confidence / p_y
    phi_denominator = math.sqrt(p_x * (1 - p_x) * p_y * (1 - p_y))
    return {
        **cells,
        "support_XY": p_xy,
        "support_X": p_x,
        "support_Y": p_y,
        "confidence": confidence,
        "lift": lift,
        "interest": p_xy / (p_x * p_y),
        "PS": p_xy - p_x * p_y,
        "phi_coefficient": (p_xy - p_x * p_y) / phi_denominator if phi_denominator else float("nan"),
        "cosine_IS": p_xy / math.sqrt(p_x * p_y),
        "all_confidence": p_xy / max(singles),
        "jaccard": p_xy / (p_x + p_y - p_xy),
        "cross_support_ratio": min(singles) / max(singles),
    }


def measure_table(onehot: pd.DataFrame, selected: pd.DataFrame) -> pd.DataFrame:
    """Measures of interest for the two most confident rules, one row per rule."""
    rows = []
    for rule in selected[selected["selection"] == "most confident"].itertuples():
        antecedent = rule.antecedent.split(", ")
        consequent = rule.consequent.split(", ")
        rows.append(
            {
                "rule_id": rule.rule_id,
                "rule": f"{{{rule.antecedent}}} -> {{{rule.consequent}}}",
                **interest_measures(onehot, antecedent, consequent),
            }
        )
    return pd.DataFrame(rows)


def verify(baskets: list, frequent: pd.DataFrame, rules: pd.DataFrame) -> pd.DataFrame:
    """Independent check of the Apriori output by counting baskets directly.

    mlxtend mines the item-sets; this recounts the support of every frequent item-set straight
    from the basket lists, and recomputes the rule confidences with mlxtend's own
    association_rules, so a disagreement in either direction fails the run.
    """
    sets = [set(b) for b in baskets]
    n = len(sets)
    rows = []
    for itemset in frequent.itertuples():
        members = set(itemset.itemsets)
        brute = sum(1 for basket in sets if members <= basket) / n
        dp.check(
            abs(brute - itemset.support) < 1e-9,
            f"support disagreement for {itemset.items}: apriori {itemset.support}, count {brute}",
        )
        rows.append({"check": "itemset support", "subject": itemset.items, "apriori": itemset.support, "recount": brute})

    mlx = association_rules(frequent, metric="confidence", min_threshold=0.0)
    mlx["key"] = mlx.apply(
        lambda r: (", ".join(sorted(r["antecedents"])), ", ".join(sorted(r["consequents"]))), axis=1
    )
    lookup = dict(zip(mlx["key"], mlx["confidence"]))
    for rule in rules.itertuples():
        key = (rule.antecedent, rule.consequent)
        dp.check(key in lookup, f"mlxtend did not generate the rule {key}")
        dp.check(
            abs(lookup[key] - rule.confidence) < 1e-9,
            f"confidence disagreement for {key}: ours {rule.confidence}, mlxtend {lookup[key]}",
        )
        rows.append(
            {
                "check": "rule confidence",
                "subject": f"{{{rule.antecedent}}} -> {{{rule.consequent}}}",
                "apriori": lookup[key],
                "recount": rule.confidence,
            }
        )
    return pd.DataFrame(rows)


def q4_rules(onehot: pd.DataFrame) -> pd.DataFrame:
    """Every arrival-route to discharge-destination rule: the answer to the arrival-to-destination question."""
    sources = [c for c in onehot.columns if c.startswith("src=")]
    destinations = [c for c in onehot.columns if c.startswith("dest=")]
    rows = []
    for source in sources:
        for destination in destinations:
            support = support_of(onehot, [source, destination])
            support_s = support_of(onehot, [source])
            support_d = support_of(onehot, [destination])
            rows.append(
                {
                    "antecedent": source,
                    "consequent": destination,
                    "support": support,
                    "count": round(support * len(onehot)),
                    "confidence": support / support_s if support_s else float("nan"),
                    "lift": (support / support_s) / support_d if support_s and support_d else float("nan"),
                    "reportable": support >= cfg.Q4_REPORT_MIN_SUPPORT,
                }
            )
    return pd.DataFrame(rows).sort_values("confidence", ascending=False).reset_index(drop=True)


def missing_discharge_sensitivity(onehot: pd.DataFrame) -> pd.DataFrame:
    """Re-run the item-sets and rules without the item built from missing discharge locations.

    Two alternatives to the reported encoding: leave the item out and keep every admission, or
    drop every admission with no discharge location.
    """
    item = f"dest={cfg.DISCHARGE_NOT_RECORDED}"
    scenarios = (
        ("reported encoding", onehot),
        ("item removed", onehot.drop(columns=item)),
        ("admissions dropped", onehot[~onehot[item]]),
    )
    rows = []
    for name, data in scenarios:
        frequent = mine_itemsets(data)
        top = top_itemsets(frequent)
        selected = select_rules(rules_from_itemsets(data, top))
        if name == "reported encoding":
            reported = selected
        base = {"scenario": name, "n_transactions": len(data), "n_frequent_itemsets": len(frequent)}
        for row in top.itertuples():
            rows.append(
                {**base, "result": "item-set", "id": str(row.rank), "content": row.items,
                 "support": row.support}
            )
        for rule in selected.itertuples():
            rows.append(
                {**base, "result": "rule", "id": rule.rule_id,
                 "content": f"{{{rule.antecedent}}} -> {{{rule.consequent}}}",
                 "support": rule.support, "confidence": rule.confidence, "lift": rule.lift}
            )
    # R1 to R4 scored again on the smaller data, whether or not they would still be selected.
    kept = onehot[~onehot[item]]
    n_frequent = len(mine_itemsets(kept))
    for rule in reported.itertuples():
        antecedent, consequent = rule.antecedent.split(", "), rule.consequent.split(", ")
        support = support_of(kept, antecedent + consequent)
        confidence = support / support_of(kept, antecedent)
        rows.append(
            {"scenario": "admissions dropped", "n_transactions": len(kept),
             "n_frequent_itemsets": n_frequent, "result": "reported rule re-scored",
             "id": rule.rule_id, "content": f"{{{rule.antecedent}}} -> {{{rule.consequent}}}",
             "support": support, "confidence": confidence,
             "lift": confidence / support_of(kept, consequent)}
        )
    return pd.DataFrame(rows)


def pair_rules(onehot: pd.DataFrame, frequent: pd.DataFrame) -> pd.DataFrame:
    """Both rules from every frequent item-set of size two, strongest lift first.

    This looks beyond the five most frequent item-sets, whose common items limit their lift.
    """
    pairs = frequent[frequent["size"] == 2].copy()
    pairs.insert(0, "rank", range(1, len(pairs) + 1))
    rules = rules_from_itemsets(onehot, pairs)
    rules["count"] = (rules["support"] * len(onehot)).round().astype(int)
    return rules.sort_values(
        ["lift", "confidence", "antecedent"], ascending=[False, False, True]
    ).reset_index(drop=True)


def family_comparison(data: dict) -> pd.DataFrame:
    """Top item-sets under the mined and the all-family encodings, to justify the exclusion."""
    frames = []
    for label, onehot in (("mined (6 families)", data["onehot"]), ("all (8 families)", data["onehot_all"])):
        top = top_itemsets(mine_itemsets(onehot))
        top["encoding"] = label
        frames.append(top[["encoding", "rank", "items", "size", "support"]])
    return pd.concat(frames, ignore_index=True)


def run(table: pd.DataFrame) -> dict:
    """Mine the admissions transactions and return every association result."""
    data = build_transactions(table)
    onehot = data["onehot"]
    frequent = mine_itemsets(onehot)
    top = top_itemsets(frequent)
    rules = rules_from_itemsets(onehot, top)
    selected = select_rules(rules)
    measures = measure_table(onehot, selected)
    checks = verify(data["baskets"], frequent, rules)

    n = len(onehot)
    for frame in (frequent, top):
        frame["count"] = (frame["support"] * n).round().astype(int)
    for frame in (rules, selected):
        frame["count"] = (frame["support"] * n).round().astype(int)

    return {
        **data,
        "n_transactions": n,
        "frequent": frequent,
        "top": top,
        "rules": rules,
        "selected": selected,
        "measures": measures,
        "checks": checks,
        "ties": confidence_ties(rules, selected),
        "q4": q4_rules(onehot),
        "comparison": family_comparison(data),
        "sensitivity": missing_discharge_sensitivity(onehot),
        "pair_rules": pair_rules(onehot, frequent),
    }
