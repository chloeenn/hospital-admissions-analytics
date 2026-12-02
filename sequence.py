"""Sequential analysis of each patient's admission history.

One sequence per patient, ordered by admission time. One element of a sequence is one admission,
described by the urgency, ICU and destination items of the association analysis. Patterns are found by
pattern-growth enumeration with Apriori pruning: every frequent pattern is extended one item at
a time, and support is counted by subsequence containment over the sequence database. Removing
the last item of a frequent pattern leaves a frequent pattern, so growing only frequent patterns
reaches all of them.
"""

import itertools
import math
import random

import pandas as pd

import assoc
import config as cfg
import data_prep as dp

Element = frozenset
Pattern = tuple  # tuple[frozenset[str], ...]


def event_items(table: pd.DataFrame) -> pd.DataFrame:
    """Per-admission event items, reusing the association encoding for the chosen families."""
    items = assoc.item_columns(table)
    columns = list(cfg.SEQ_EVENT_FAMILIES)
    events = pd.concat([table[["subject_id", "hadm_id", "admittime"]], items[columns]], axis=1)
    return events.sort_values(["subject_id", "admittime"]).reset_index(drop=True)


def build_sequences(table: pd.DataFrame) -> dict:
    """Sequence database: the patients with at least SEQ_MIN_ADMISSIONS admissions."""
    events = event_items(table)
    events["position"] = events.groupby("subject_id").cumcount() + 1
    events["event"] = events[list(cfg.SEQ_EVENT_FAMILIES)].apply(
        lambda row: "(" + ", ".join(v for v in row if pd.notna(v)) + ")", axis=1
    )

    all_sequences = {}
    for subject, group in events.groupby("subject_id", sort=True):
        elements = [
            Element(v for v in row if pd.notna(v))
            for row in group[list(cfg.SEQ_EVENT_FAMILIES)].itertuples(index=False)
        ]
        all_sequences[int(subject)] = tuple(elements)

    database = {s: seq for s, seq in all_sequences.items() if len(seq) >= cfg.SEQ_MIN_ADMISSIONS}
    dp.check(bool(database), "no patient has enough admissions to form a sequence")

    summary = (
        events.groupby("subject_id")
        .agg(n_admissions=("hadm_id", "size"), first_admission=("admittime", "min"),
             last_admission=("admittime", "max"))
        .reset_index()
    )
    summary["in_sequence_db"] = summary["subject_id"].isin(database)
    summary["sequence"] = summary["subject_id"].map(
        lambda s: " -> ".join(
            events.loc[events["subject_id"] == s].sort_values("admittime")["event"]
        )
    )
    return {
        "events": events,
        "all_sequences": all_sequences,
        "database": database,
        "summary": summary.sort_values(["in_sequence_db", "n_admissions"], ascending=False),
    }


# ---------- Containment and support ----------
def contains(sequence: Pattern, pattern: Pattern) -> bool:
    """True when `pattern` is a subsequence of `sequence`, matching elements by subset.

    Greedy left-to-right matching: the earliest element covering the current pattern element
    never rules out a later match, so one pass decides containment.
    """
    index = 0
    for element in pattern:
        while index < len(sequence) and not element <= sequence[index]:
            index += 1
        if index == len(sequence):
            return False
        index += 1
    return True


def contains_bruteforce(sequence: Pattern, pattern: Pattern) -> bool:
    """Containment by trying every choice of positions: an independent check of `contains`."""
    if len(pattern) > len(sequence):
        return False
    positions = range(len(sequence))
    return any(
        all(element <= sequence[position] for element, position in zip(pattern, choice))
        for choice in itertools.combinations(positions, len(pattern))
    )


def support_count(database: dict, pattern: Pattern) -> int:
    """Number of sequences in the database containing the pattern."""
    return sum(1 for sequence in database.values() if contains(sequence, pattern))


def n_items(pattern: Pattern) -> int:
    """Total items in a pattern, which is the level used for Apriori pruning."""
    return sum(len(element) for element in pattern)


def format_pattern(pattern: Pattern) -> str:
    """`<(urg=Emergency)(urg=Observation, icu=no)>` used as the printed form of a pattern."""
    return "<" + "".join("(" + ", ".join(sorted(e)) + ")" for e in pattern) + ">"


# ---------- Pattern growth ----------
def extensions(pattern: Pattern, vocabulary: list) -> list:
    """Every one-item extension: a new element (s-extension) or the last element (i-extension)."""
    grown = [(*pattern, Element([item])) for item in vocabulary]
    if pattern:
        largest = max(pattern[-1])
        grown += [
            (*pattern[:-1], pattern[-1] | {item}) for item in vocabulary if item > largest
        ]
    return grown


def mine_patterns(database: dict) -> pd.DataFrame:
    """All frequent sequential patterns up to SEQ_MAX_ITEMS items, with support."""
    n = len(database)
    minimum = cfg.SEQ_MIN_SUPPORT * n
    vocabulary = sorted({item for sequence in database.values() for element in sequence for item in element})

    frontier = [()]
    found = {}
    while frontier:
        nxt = []
        for pattern in frontier:
            for candidate in extensions(pattern, vocabulary):
                if candidate in found or n_items(candidate) > cfg.SEQ_MAX_ITEMS:
                    continue
                count = support_count(database, candidate)
                if count >= minimum:
                    found[candidate] = count
                    nxt.append(candidate)
        frontier = nxt

    rows = [
        {
            "pattern": format_pattern(pattern),
            "n_elements": len(pattern),
            "n_items": n_items(pattern),
            "count": count,
            "support": count / n,
            "_pattern": pattern,
        }
        for pattern, count in found.items()
    ]
    frame = pd.DataFrame(rows)
    return frame.sort_values(["support", "pattern"], ascending=[False, True]).reset_index(drop=True)


def top_patterns(patterns: pd.DataFrame) -> pd.DataFrame:
    """The patterns in the top SEQ_N_PATTERNS ranks among those spanning two or more admissions.

    Patterns tied with the last rank are all kept, so no tie is broken by name. Tied patterns
    share a rank.

    A one-element pattern is a frequent item-set and has no order, so only patterns of
    at least two elements are ranked.
    """
    sequential = patterns[patterns["n_elements"] >= 2]
    dp.check(
        len(sequential) >= cfg.SEQ_N_PATTERNS,
        f"only {len(sequential)} patterns span two admissions at minsup {cfg.SEQ_MIN_SUPPORT}",
    )
    cutoff = sequential["count"].iloc[cfg.SEQ_N_PATTERNS - 1]
    top = sequential[sequential["count"] >= cutoff].copy()
    top.insert(0, "rank", top["count"].rank(method="min", ascending=False).astype(int))
    return top


def detailed_patterns(patterns: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """Frequent patterns with more than one item per admission.

    Support falls as an element gains items, so the two most frequent patterns always have
    single-item elements. These richer patterns say more about what the admissions looked like.
    """
    rich = patterns[(patterns["n_elements"] >= 2) & (patterns["n_items"] >= 3)]
    return rich.head(limit).copy()


# ---------- Sequential rules ----------
def sequential_rules(database: dict, patterns: pd.DataFrame) -> pd.DataFrame:
    """Split every multi-element pattern into an earlier part and a later part.

    The rule `antecedent -> consequent` means: a patient whose history contains the antecedent
    goes on to show the consequent. Its confidence is support(whole) / support(antecedent).
    """
    lookup = dict(zip(patterns["_pattern"], patterns["count"]))
    n = len(database)
    rows = []
    for pattern in patterns["_pattern"]:
        for split in range(1, len(pattern)):
            antecedent, consequent = pattern[:split], pattern[split:]
            count_a = lookup.get(antecedent) or support_count(database, antecedent)
            whole = lookup[pattern]
            rows.append(
                {
                    "pattern": format_pattern(pattern),
                    "antecedent": format_pattern(antecedent),
                    "consequent": format_pattern(consequent),
                    "count": whole,
                    "support": whole / n,
                    "support_antecedent": count_a / n,
                    "confidence": whole / count_a,
                }
            )
    rules = pd.DataFrame(rows)
    return rules.sort_values(
        ["confidence", "support", "pattern"], ascending=[False, False, True]
    ).reset_index(drop=True)


def top_rules(rules: pd.DataFrame, top: pd.DataFrame) -> pd.DataFrame:
    """The SEQ_N_RULES most confident rules drawn from the reported patterns.

    Only rules built from the top patterns are eligible; all others are excluded before ranking
    by confidence.
    """
    from_top = rules[rules["pattern"].isin(set(top["pattern"]))]
    dp.check(
        len(from_top) >= cfg.SEQ_N_RULES,
        f"the reported patterns yield only {len(from_top)} rules",
    )
    best = from_top.head(cfg.SEQ_N_RULES).copy()
    best.insert(0, "rule_id", [f"S{i}" for i in range(1, len(best) + 1)])
    return best


def order_test(database: dict, top: pd.DataFrame) -> pd.DataFrame:
    """Compare each reported pattern's support with its support when admission order is random.

    Each shuffle re-orders the admissions inside every patient's history, so each patient keeps
    the same admissions and only the order changes. If an order were typical of the data, few
    shuffles would reach the observed count.
    """
    rng = random.Random(cfg.RANDOM_STATE)
    patterns = list(top["_pattern"])
    counts = [[] for _ in patterns]
    histories = [list(sequence) for sequence in database.values()]
    for _ in range(cfg.SEQ_N_SHUFFLES):
        for history in histories:
            rng.shuffle(history)
        for index, pattern in enumerate(patterns):
            counts[index].append(sum(contains(h, pattern) for h in histories))

    rows = []
    for pattern, shuffled in zip(patterns, counts):
        observed = support_count(database, pattern)
        rows.append(
            {
                "pattern": format_pattern(pattern),
                "observed_count": observed,
                "reverse_pattern": format_pattern(pattern[::-1]),
                "reverse_count": support_count(database, pattern[::-1]),
                "shuffles": cfg.SEQ_N_SHUFFLES,
                "shuffled_mean_count": sum(shuffled) / len(shuffled),
                "share_shuffles_at_least_observed": sum(c >= observed for c in shuffled)
                / len(shuffled),
            }
        )
    return pd.DataFrame(rows)


def verify(database: dict, all_sequences: dict, patterns: pd.DataFrame) -> pd.DataFrame:
    """Recount every reported pattern with the brute-force containment test.

    `contains` matches greedily in one pass; `contains_bruteforce` tries every choice of
    positions. They must agree on every sequence, which checks the greedy shortcut.
    """
    rows = []
    for label, pattern in zip(patterns["pattern"], patterns["_pattern"]):
        greedy = [contains(s, pattern) for s in database.values()]
        brute = [contains_bruteforce(s, pattern) for s in database.values()]
        dp.check(greedy == brute, f"greedy and brute-force containment disagree on {label}")
        in_all = sum(1 for s in all_sequences.values() if contains(s, pattern))
        rows.append(
            {
                "pattern": label,
                "count_sequence_db": sum(greedy),
                "support_sequence_db": sum(greedy) / len(database),
                "count_all_patients": in_all,
                "support_all_patients": in_all / len(all_sequences),
            }
        )
    return pd.DataFrame(rows)


def check_completeness(database: dict, patterns: pd.DataFrame) -> dict:
    """Confirm the miner found every frequent pattern, by enumerating the search space directly.

    The containment check in `verify` shows the support counts are correct. It does not show
    the pattern-growth search reached every frequent pattern. This function builds every pattern
    of at most two elements and four items from the item vocabulary, keeps the frequent ones,
    and compares them with the miner output over the same range.
    """
    n = len(database)
    minimum = cfg.SEQ_MIN_SUPPORT * n
    vocabulary = sorted({i for s in database.values() for element in s for i in element})

    # Every element the search space allows: any subset of the vocabulary up to SEQ_MAX_ITEMS,
    # since one element holds several items from the same admission.
    elements = [
        Element(combination)
        for size in range(1, cfg.SEQ_MAX_ITEMS + 1)
        for combination in itertools.combinations(vocabulary, size)
    ]
    candidates = [(e,) for e in elements]
    candidates += [
        (a, b) for a in elements for b in elements if len(a) + len(b) <= cfg.SEQ_MAX_ITEMS
    ]
    found = {
        format_pattern(c) for c in candidates if support_count(database, c) >= minimum
    }
    mined = set(
        patterns.loc[
            (patterns["n_elements"] <= 2) & (patterns["n_items"] <= cfg.SEQ_MAX_ITEMS), "pattern"
        ]
    )
    dp.check(
        found == mined,
        f"the miner and the exhaustive search disagree: "
        f"{len(found - mined)} missed, {len(mined - found)} extra",
    )
    return {"candidates": len(candidates), "frequent": len(found), "agree": True}


def crosscheck_prefixspan(database: dict) -> pd.DataFrame:
    """Recount single-family patterns with the third-party PrefixSpan implementation.

    `prefixspan` works on sequences of single items, so each admission is projected onto one
    item family at a time, which turns the database into single-item sequences with the same
    order. Both the package and this module count every pattern from one family, and the two
    counts must agree.
    """
    try:
        from prefixspan import PrefixSpan
    except ImportError:
        return pd.DataFrame([{"family": "(prefixspan not installed)", "checked": 0, "agree": None}])

    rows = []
    for family in cfg.SEQ_EVENT_FAMILIES:
        prefix = f"{family}="
        projected = [
            [next(i for i in element if i.startswith(prefix)) for element in s]
            for s in database.values()
        ]
        miner = PrefixSpan(projected)
        miner.minlen, miner.maxlen = 2, 2
        for count, pattern in miner.frequent(math.ceil(cfg.SEQ_MIN_SUPPORT * len(database))):
            ours = support_count(database, tuple(Element([i]) for i in pattern))
            dp.check(
                ours == count,
                f"prefixspan counts {format_pattern(tuple(Element([i]) for i in pattern))} as "
                f"{count}, this module as {ours}",
            )
            rows.append(
                {
                    "family": family,
                    "pattern": format_pattern(tuple(Element([i]) for i in pattern)),
                    "prefixspan_count": count,
                    "our_count": ours,
                    "agree": True,
                }
            )
    return pd.DataFrame(rows)


def run(table: pd.DataFrame) -> dict:
    """Mine the patient admission sequences and return every sequential result."""
    data = build_sequences(table)
    patterns = mine_patterns(data["database"])
    top = top_patterns(patterns)
    rules = sequential_rules(data["database"], patterns)
    best = top_rules(rules, top)
    sample = pd.concat([patterns.head(cfg.SEQ_VERIFY_N), top.drop(columns="rank")])
    checks = verify(data["database"], data["all_sequences"], sample.drop_duplicates(subset="pattern"))

    order = order_test(data["database"], top)
    completeness = check_completeness(data["database"], patterns)
    crosscheck = crosscheck_prefixspan(data["database"])

    public = patterns.drop(columns="_pattern")
    return {
        "completeness": completeness,
        "order_test": order,
        "crosscheck": crosscheck,
        **data,
        "n_sequences": len(data["database"]),
        "n_patients": len(data["all_sequences"]),
        "patterns": public,
        "top": top.drop(columns="_pattern"),
        "detailed": detailed_patterns(patterns).drop(columns="_pattern"),
        "rules": rules,
        "best": best,
        "checks": checks,
    }
