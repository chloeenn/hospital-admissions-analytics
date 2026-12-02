"""Paths, entity names, thresholds, bands, the attribute-type schema and the date columns."""

from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "dataset"
OUTPUT_DIR = BASE / "outputs"
WORKBOOK_FILE = OUTPUT_DIR / "mimic_analysis.xlsx"
CHARTS_DIR = OUTPUT_DIR / "charts"
DIMENSION_STATS_FILE = OUTPUT_DIR / "dimension_stats.csv"
FIG3_STATS_FILE = OUTPUT_DIR / "fig3_stats.csv"
DICTIONARY_FILE = OUTPUT_DIR / "data_dictionary.csv"

ENTITIES = ("patients", "admissions", "icustays")
SUPPORT_TABLE = "drgcodes"  # joined on hadm_id for DRG analyses
DRG_TYPE_APR = "APR"

ENTITY_MIN_ROWS = 50
ENTITY_MIN_COLS = 7
SECONDS_PER_DAY = 86400
HOURS_PER_DAY = 24
TUKEY_IQR_FACTOR = 1.5

AGE_BINS = (0, 40, 65, 80, 200)
AGE_LABELS = (
    f"<{AGE_BINS[1]}",
    f"{AGE_BINS[1]}-{AGE_BINS[2] - 1}",
    f"{AGE_BINS[2]}-{AGE_BINS[3] - 1}",
    f"{AGE_BINS[3]}+",
)
HOSP_CUTS = (3, 7)  # hospital stay tertiles are about 3.28 and 6.99 days
ICU_CUTS = (1.5, 3.5)  # ICU stay tertiles are about 1.35 and 3.42 days


def band_labels(cuts: tuple[float, float]) -> tuple[str, str, str]:
    """Labels for the short, medium and long stay bands between two cutoffs in days."""
    low, high = cuts
    return f"short (<{low} d)", f"medium ({low}-{high} d)", f"long (>={high} d)"


HOSP_LABELS = band_labels(HOSP_CUTS)
ICU_LABELS = band_labels(ICU_CUTS)

LEVEL_NAMES = {1: "Minor", 2: "Moderate", 3: "Major", 4: "Extreme"}
LEVEL_LABELS = {level: f"{level} {name}" for level, name in LEVEL_NAMES.items()}

NOMINAL, ORDINAL, INTERVAL, RATIO = "nominal", "ordinal", "interval", "ratio"
SCHEMA: dict[str, dict[str, str]] = {
    "patients": {
        "subject_id": NOMINAL,
        "gender": NOMINAL,
        "anchor_age": RATIO,
        "anchor_year": INTERVAL,
        "anchor_year_group": ORDINAL,
        "dod": INTERVAL,
        "age_group": ORDINAL,
        "n_admissions": RATIO,
    },
    "admissions": {
        "subject_id": NOMINAL,
        "hadm_id": NOMINAL,
        "admittime": INTERVAL,
        "dischtime": INTERVAL,
        "deathtime": INTERVAL,
        "admission_type": NOMINAL,
        "admit_provider_id": NOMINAL,
        "admission_location": NOMINAL,
        "discharge_location": NOMINAL,
        "insurance": NOMINAL,
        "language": NOMINAL,
        "marital_status": NOMINAL,
        "race": NOMINAL,
        "edregtime": INTERVAL,
        "edouttime": INTERVAL,
        "hospital_expire_flag": NOMINAL,
        "hospital_los_days": RATIO,
        "admit_hour": INTERVAL,
        "los_band": ORDINAL,
    },
    "icustays": {
        "subject_id": NOMINAL,
        "hadm_id": NOMINAL,
        "stay_id": NOMINAL,
        "first_careunit": NOMINAL,
        "last_careunit": NOMINAL,
        "intime": INTERVAL,
        "outtime": INTERVAL,
        "los": RATIO,
        "icu_los_band": ORDINAL,
    },
    "drgcodes": {
        "subject_id": NOMINAL,
        "hadm_id": NOMINAL,
        "drg_type": NOMINAL,
        "drg_code": NOMINAL,
        "description": NOMINAL,
        "drg_severity": ORDINAL,
        "drg_mortality": ORDINAL,
    },
}
DATE_COLS = {
    "patients": ("dod",),
    "admissions": ("admittime", "dischtime", "deathtime", "edregtime", "edouttime"),
    "icustays": ("intime", "outtime"),
}


# ============================================================
# Modeling: PCA, classification and clustering
# ============================================================

PCA_INPUT_FILE = OUTPUT_DIR / "pca_input.csv"
PCA_LOADINGS_FILE = OUTPUT_DIR / "pca_loadings.csv"
PCA_SCORES_FILE = OUTPUT_DIR / "pca_scores.csv"
CLASSIFY_METRICS_FILE = OUTPUT_DIR / "classification_metrics.csv"
CLUSTER_SSE_FILE = OUTPUT_DIR / "cluster_sse.csv"

# --- PCA: the seven dimensions of the admission object ---
# admissions carries the most dimensions (19, against 8 for patients, 9 for icustays and 7 for
# drgcodes), so it is the object type used here. Seven numeric dimensions are kept; the
# rest are identifiers, free text or dates. admit_hour is left out on purpose: exploration showed it
# is circular (hour 23 is next to hour 0), so it cannot be a linear PCA axis.
PCA_DIMS = (
    "anchor_age",
    "hospital_los_days",
    "icu_los_days_total",
    "n_icu_stays",
    "ed_los_hours",
    "drg_severity",
    "drg_mortality",
)
# Right-skewed counts and durations; log1p makes them closer to symmetric before standardising.
LOG1P_DIMS = ("hospital_los_days", "icu_los_days_total", "ed_los_hours")
IMPUTE_DIMS = ("drg_severity", "drg_mortality")  # only these carry genuinely missing values
N_PCS = 3

# --- Classification ---
CLASS_LABEL = "los_band"
# los_band is cut straight from hospital_los_days, so the column gives the classifier the
# answer. Every feature matrix drops it; see drop_leaky_dims().
LEAKY_DIMS = ("hospital_los_days",)
NOMINAL_FEATURES = ("admission_type", "insurance", "gender", "marital_status")
TEST_SIZE = 0.30
RANDOM_STATE = 42
CV_FOLDS = 5
TREE_MAX_DEPTH = 4  # shallow enough to print and read
TREE_MIN_LEAF = 10  # guards against leaves fitted to one or two of the 192 training rows

# --- Clustering ---
K_VALUES = (3, 4, 5)  # k=3 matches the three classes
K_SWEEP = tuple(range(2, 9))  # elbow and silhouette need a wider sweep than K_VALUES
KMEANS_N_INIT = 10


# ============================================================
# Pattern mining: association and sequential mining
# ============================================================

ASSOC_TRANSACTIONS_FILE = OUTPUT_DIR / "assoc_transactions.csv"
ASSOC_ITEMSETS_FILE = OUTPUT_DIR / "assoc_itemsets.csv"
ASSOC_RULES_FILE = OUTPUT_DIR / "assoc_rules.csv"
ASSOC_MEASURES_FILE = OUTPUT_DIR / "assoc_measures.csv"
SEQ_SEQUENCES_FILE = OUTPUT_DIR / "seq_sequences.csv"
SEQ_PATTERNS_FILE = OUTPUT_DIR / "seq_patterns.csv"
SEQ_RULES_FILE = OUTPUT_DIR / "seq_rules.csv"
OBJECTIVES_FILE = OUTPUT_DIR / "objectives.csv"

# --- Association analysis ---
# One transaction per admission. Items are attribute=value pairs, so every item family below
# contributes exactly one item to a basket (or none, when the value is missing).

# The nine MIMIC-IV admission types collapse to four urgency levels. Nine levels over 275
# admissions leave the rarest (ambulatory observation, 5 rows) far below any usable support.
URGENCY_MAP = {
    "EW EMER.": "Emergency",
    "DIRECT EMER.": "Emergency",
    "URGENT": "Urgent",
    "OBSERVATION ADMIT": "Observation",
    "EU OBSERVATION": "Observation",
    "DIRECT OBSERVATION": "Observation",
    "AMBULATORY OBSERVATION": "Observation",
    "ELECTIVE": "Elective",
    "SURGICAL SAME DAY ADMISSION": "Elective",
}

# Ten admission locations collapse to five arrival routes. This is the antecedent side of the
# exploratory association question (which admission locations lead to which discharge locations).
ADMIT_SOURCE_MAP = {
    "EMERGENCY ROOM": "ED",
    "PHYSICIAN REFERRAL": "Referral",
    "CLINIC REFERRAL": "Referral",
    "WALK-IN/SELF REFERRAL": "Referral",
    "TRANSFER FROM HOSPITAL": "Transfer",
    "TRANSFER FROM SKILLED NURSING FACILITY": "Transfer",
    "INTERNAL TRANSFER TO OR FROM PSYCH": "Transfer",
    "PROCEDURE SITE": "Procedure",
    "PACU": "Procedure",
    "INFORMATION NOT AVAILABLE": "Unknown",
}

# Ten discharge locations collapse to seven destination classes: the consequent side of the
# same question. Raw, the ten levels cap rule confidence at 0.40 and no pair clears 14% support.
DISCHARGE_MAP = {
    "HOME": "Home",
    "HOME HEALTH CARE": "HomeCare",
    "SKILLED NURSING FACILITY": "Facility",
    "REHAB": "Facility",
    "CHRONIC/LONG TERM ACUTE CARE": "Facility",
    "PSYCH FACILITY": "Facility",
    "ACUTE HOSPITAL": "Facility",
    "HOSPICE": "Hospice",
    "DIED": "Died",
    "AGAINST ADVICE": "AgainstAdvice",
}
# All 42 admissions with no discharge_location are observation types and none of them died, so
# the blank is structural, so it is not a lost value. It becomes its own item and no row is dropped.
DISCHARGE_NOT_RECORDED = "NotRecorded"

# hospital_expire_flag is left out of the basket on purpose: flag == 1 holds for exactly the
# 15 admissions with discharge_location == DIED, so the two are the same item under two names and
# would produce the tautology {dest=Died} -> {died=yes} at confidence 1.00 and lift 18.33.
ASSOC_MIN_SUPPORT = 0.10  # 27.5 of 275 admissions
ASSOC_MIN_ITEMSET_SIZE = 2  # smallest item-set to form a rule
ASSOC_N_ITEMSETS = 5  # number of most frequent item-sets kept
ASSOC_N_RULES = 2  # 2 highest-confidence and 2 lowest-confidence rules
ASSOC_UNIVERSAL_SUPPORT = 0.90  # an item this frequent carries no information; none remain

# --- Sequential analysis ---
# One sequence per patient, elements ordered by admission time. An element is one admission,
# described by the same urgency, ICU and destination items used in the association analysis.
SEQ_EVENT_FAMILIES = ("urg", "icu", "dest")
SEQ_MIN_ADMISSIONS = 2  # a sequence of one admission cannot support a pattern of length 2
SEQ_MIN_SUPPORT = 0.20  # of the 48 patients with at least two admissions
SEQ_MAX_ITEMS = 4  # longest pattern searched, counted in items
SEQ_N_PATTERNS = 2  # most frequent sequential patterns kept; ties with the last one stay in
SEQ_N_RULES = 2  # the two highest-confidence sequential rules
SEQ_N_SHUFFLES = 10_000  # random re-orderings of each history in the order test

# --- Objectives ---
# Modeling left question 2a (stay band from admission-time attributes only) and question 5
# (unusually long ICU stays) untested. Both are settled here so every hypothesis gets a verdict.
# Question 1 joint group: older, emergency and high severity, taken together.
Q1_OLDER_AGE = AGE_BINS[2]  # 65, the age band limit used in exploration
Q1_HIGH_SEVERITY = 3  # APR-DRG Major (3) or Extreme (4)
ADMIT_TIME_FEATURES = ("anchor_age", "ed_los_hours")
ADMIT_TIME_NOMINAL = ("admission_type", "insurance", "gender", "marital_status")

# Item families mined. Age and marital status appear in the transaction sheet but not in
# mining. They describe the patient and say little about the care pathway, and at 56.7% and 40.0% item support
# they dominate the frequent item-sets. Mining all eight families puts age=40-64 in three of the
# five most frequent item-sets, leaving two pathway item-sets. assoc.py records the comparison
# in Assoc_FamilyComparison.
ASSOC_MINE_FAMILIES = ("src", "urg", "dest", "ins", "los", "icu")
Q4_REPORT_MIN_SUPPORT = 0.05  # a single-admission coincidence reaches confidence 1.0 otherwise
SEQ_VERIFY_N = 25  # patterns recounted with the brute-force containment test
