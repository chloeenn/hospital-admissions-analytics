"""Pattern mining pipeline: association mining, sequential mining and the final question verdicts.

Usage: python3 mining.py [--show apriori|sequence]

Adds the pattern-mining sheets to the workbook built by explore.py and modeling.py, and writes the figures and
supporting tables to outputs/.
"""

import argparse
from pathlib import Path

import pandas as pd

import assoc
import config as cfg
import data_prep as dp
import features as ft
import objectives
import plots_explore
import plots_mining
import sequence as seq

APRIORI_KEYS = ("src=ED, urg=Emergency", "R1", "R2", "Verification")
SEQUENCE_KEYS = ("(icu=no)(icu=yes)", "S1", "S2", "Order test", "prefixspan", "Exhaustive")
HIGHLIGHT, RESET = "\033[1;30;103m", "\033[0m"  # bold black on bright yellow


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command-line options."""
    parser = argparse.ArgumentParser(description="Run the Pattern mining pipeline.")
    parser.add_argument("--data-dir", type=Path, default=cfg.DATA_DIR)
    parser.add_argument(
        "--show",
        choices=("apriori", "sequence"),
        help="print one step's output with key lines highlighted, without writing any files",
    )
    return parser.parse_args(argv)


def show(text: str, keys: tuple) -> None:
    """Print `text` to the terminal, highlighting each line with one of `keys`."""
    for line in text.split("\n"):
        print(f"{HIGHLIGHT}{line}{RESET}" if any(key in line for key in keys) else line)


def mining_sheets(assoc_r: dict, seq_r: dict, obj_r: dict) -> dict:
    """Every sheet pattern mining adds, in reading order: raw data, processed data, then results."""
    return {
        # --- Association ---
        "Assoc_Raw_Admissions": assoc_r["raw"],
        "Assoc_Transactions": assoc_r["transactions"],
        "Assoc_OneHot": pd.concat(
            [assoc_r["raw"][["hadm_id"]], assoc_r["onehot"].astype(int)], axis=1
        ),
        "Assoc_Item_Support": assoc_r["item_support"],
        "Assoc_Frequent_Itemsets": assoc_r["frequent"].drop(columns="itemsets"),
        "Assoc_Top5_Itemsets": assoc_r["top"].drop(columns="itemsets"),
        "Assoc_Rules_All": assoc_r["rules"],
        "Assoc_Rules_Reported": assoc_r["selected"],
        "Assoc_Interest_Measures": assoc_r["measures"],
        "Assoc_Confidence_Ties": assoc_r["ties"],
        "Assoc_Arrival_Destination": assoc_r["q4"],
        "Assoc_FamilyComparison": assoc_r["comparison"],
        "Assoc_Pair_Rules": assoc_r["pair_rules"],
        "Assoc_Sensitivity": assoc_r["sensitivity"],
        "Assoc_Verification": assoc_r["checks"],
        # --- Sequential ---
        "Seq_Raw_Events": seq_r["events"],
        "Seq_Sequences": seq_r["summary"],
        "Seq_Patterns": seq_r["patterns"],
        "Seq_Top2_Patterns": seq_r["top"],
        "Seq_Order_Test": seq_r["order_test"],
        "Seq_Patterns_Detailed": seq_r["detailed"],
        "Seq_Rules_All": seq_r["rules"],
        "Seq_Rules_Reported": seq_r["best"],
        "Seq_Verification": seq_r["checks"],
        "Seq_CrossCheck_PrefixSpan": seq_r["crosscheck"],
        # --- Objectives ---
        "Objectives_Questions": obj_r["questions"],
        "Objectives_Verdicts": obj_r["verdict_counts"],
        "Objectives_Q1_Severity": obj_r["q1"]["by_severity"],
        "Objectives_Q1_Urgency": obj_r["q1"]["by_urgency"],
        "Objectives_Q1_Profile": obj_r["q1"]["profile"],
        "Objectives_Q1_Joint": obj_r["q1"]["joint"],
        "Objectives_Q2a_Metrics": obj_r["q2a"]["metrics"],
        "Objectives_Q3_Agreement": obj_r["q3"],
        "Objectives_Q5_Profile": obj_r["q5"]["profile"],
        "Objectives_Q5_Units": obj_r["q5"]["units"],
        "Objectives_Q5_LongStays": obj_r["q5"]["detail"],
    }


def write_sheets(path: Path, sheets: dict) -> None:
    """Append the pattern-mining sheets to the workbook, replacing any earlier copy of each."""
    for name in sheets:
        dp.check(len(name) <= 31, f"sheet name '{name}' is longer than Excel allows")
    with pd.ExcelWriter(path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
        for name, frame in sheets.items():
            frame.to_excel(writer, sheet_name=name, index=False)
        for name in sheets:
            dp.format_sheet(writer.book[name])
        # Move the pattern-mining sheets to the end in reading order.
        book = writer.book
        for name in sheets:
            book.move_sheet(name, offset=len(book.sheetnames) - 1 - book.sheetnames.index(name))


def write_csvs(assoc_r: dict, seq_r: dict, obj_r: dict) -> None:
    """Save the main pattern-mining tables as CSV next to the earlier result files."""
    assoc_r["transactions"].to_csv(cfg.ASSOC_TRANSACTIONS_FILE, index=False)
    assoc_r["top"].drop(columns="itemsets").to_csv(cfg.ASSOC_ITEMSETS_FILE, index=False)
    assoc_r["selected"].to_csv(cfg.ASSOC_RULES_FILE, index=False)
    assoc_r["measures"].to_csv(cfg.ASSOC_MEASURES_FILE, index=False)
    seq_r["summary"].to_csv(cfg.SEQ_SEQUENCES_FILE, index=False)
    seq_r["top"].to_csv(cfg.SEQ_PATTERNS_FILE, index=False)
    seq_r["best"].to_csv(cfg.SEQ_RULES_FILE, index=False)
    obj_r["questions"].to_csv(cfg.OBJECTIVES_FILE, index=False)


def apriori_console(assoc_r: dict) -> str:
    """Summary of the Apriori results, formatted as console output."""
    top = assoc_r["top"][["rank", "items", "size", "count", "support"]]
    rules = assoc_r["selected"][
        ["rule_id", "selection", "antecedent", "consequent", "confidence", "lift"]
    ]
    return (
        f"Association: {assoc_r['n_transactions']} transactions, "
        f"{len(assoc_r['onehot'].columns)} mined items, "
        f"{len(assoc_r['frequent'])} frequent item-sets at minsup "
        f"{cfg.ASSOC_MIN_SUPPORT:.0%}\n\n"
        "Five most frequent item-sets:\n"
        f"{top.to_string(index=False)}\n\n"
        "Reported rules:\n"
        f"{rules.round(4).to_string(index=False)}\n\n"
        f"Verification: {len(assoc_r['checks'])} Apriori checks passed "
        "(recount + mlxtend association_rules)"
    )


def sequence_console(seq_r: dict) -> str:
    """Summary of the sequential-miner results, formatted as console output."""
    top = seq_r["top"][["rank", "pattern", "n_elements", "count", "support"]]
    rules = seq_r["best"][["rule_id", "antecedent", "consequent", "count", "confidence"]]
    # Show the ICU family. It holds the top pattern, so the rows cross-check the count.
    columns = ["family", "pattern", "prefixspan_count", "our_count"]
    order = seq_r["order_test"][
        ["pattern", "observed_count", "shuffled_mean_count", "share_shuffles_at_least_observed"]
    ].set_axis(["pattern", "observed", "shuffled_mean", "share_>=_observed"], axis=1)
    cross = seq_r["crosscheck"]
    cross = cross[cross["family"] == "icu"][columns].head(4)
    return (
        f"Sequential: {seq_r['n_sequences']} of {seq_r['n_patients']} patients have "
        f"{cfg.SEQ_MIN_ADMISSIONS}+ admissions; {len(seq_r['patterns'])} frequent patterns "
        f"at minsup {cfg.SEQ_MIN_SUPPORT:.0%}\n\n"
        "Sequential patterns in the top two ranks (ties kept):\n"
        f"{top.to_string(index=False)}\n\n"
        "Most confident sequential rules:\n"
        f"{rules.round(4).to_string(index=False)}\n\n"
        f"Order test, {cfg.SEQ_N_SHUFFLES} shuffles of each patient's admission order:\n"
        f"{order.round(3).to_string(index=False)}\n\n"
        "Cross-check against the prefixspan package (first rows):\n"
        f"{cross.to_string(index=False)}\n\n"
        f"Exhaustive search over {seq_r['completeness']['candidates']} candidates found the "
        f"same {seq_r['completeness']['frequent']} frequent patterns"
    )


def draw_figures(assoc_r: dict, seq_r: dict) -> list[Path]:
    """Draw the four pattern-mining figures and the two images of the console output."""
    return [
        *plots_mining.fig19_itemsets(assoc_r["top"]),
        *plots_mining.fig20_confidence_lift(assoc_r["rules"], assoc_r["selected"]),
        *plots_mining.fig21_arrival_destination(assoc_r["q4"]),
        *plots_mining.fig22_sequences(seq_r["patterns"], seq_r["top"], seq_r["n_sequences"]),
        *plots_mining.console_figure(
            apriori_console(assoc_r),
            APRIORI_KEYS,
            "fig23_apriori_output",
            "Apriori (mlxtend): console output",
        ),
        *plots_mining.console_figure(
            sequence_console(seq_r),
            SEQUENCE_KEYS,
            "fig24_sequence_output",
            "Sequential miner: console output",
        ),
    ]


def report(assoc_r: dict, seq_r: dict, obj_r: dict) -> None:
    """Print the main results and the verification summary."""
    pd.set_option("display.width", 200)
    print("\n" + apriori_console(assoc_r))
    print("\n" + sequence_console(seq_r))
    print("\nInterest measures:\n", assoc_r["measures"].T.to_string())
    print(
        "\nVerdicts:\n",
        obj_r["questions"][["id", "technique", "verdict"]].to_string(index=False),
    )
    print("\n", obj_r["verdict_counts"].to_string(index=False))
    if not assoc_r["ties"].empty:
        print("\nConfidence ties broken by the sort order:\n", assoc_r["ties"].to_string(index=False))
    print(
        f"\nVerification: {len(assoc_r['checks'])} association checks passed; "
        f"{len(seq_r['checks'])} sequential containment checks passed; "
        f"exhaustive search over {seq_r['completeness']['candidates']} candidate patterns found "
        f"the same {seq_r['completeness']['frequent']} frequent patterns as the miner; "
        f"{len(seq_r['crosscheck'])} patterns matched the prefixspan package"
    )


def main(argv: list[str] | None = None) -> None:
    """Run the whole Pattern mining pipeline."""
    args = parse_args(argv)
    workbook = cfg.WORKBOOK_FILE
    dp.check(
        workbook.exists(),
        f"{workbook.name} not found; run explore.py and modeling.py first",
    )
    cfg.CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    plots_explore.setup_style()

    frames = dp.prepare(dp.load_tables(args.data_dir))
    dp.validate(frames)
    table = ft.build_analysis_table(frames)

    assoc_r = assoc.run(table)
    seq_r = seq.run(table)
    if args.show == "apriori":
        show(apriori_console(assoc_r), APRIORI_KEYS)
        return
    if args.show == "sequence":
        show(sequence_console(seq_r), SEQUENCE_KEYS)
        return
    obj_r = objectives.run(frames, table, assoc_r, seq_r)

    sheets = mining_sheets(assoc_r, seq_r, obj_r)
    write_sheets(workbook, sheets)
    write_csvs(assoc_r, seq_r, obj_r)
    figures = draw_figures(assoc_r, seq_r)

    report(assoc_r, seq_r, obj_r)
    print(
        f"\n{len(figures)} figure files written, "
        f"{len(sheets)} sheets added or replaced in {workbook.name}"
    )


if __name__ == "__main__":
    main()
