"""Attribute meanings and derived-column definitions for the data dictionary and the workbook."""

import config as cfg


_HOSP_LOW, _HOSP_HIGH = cfg.HOSP_CUTS
_ICU_LOW, _ICU_HIGH = cfg.ICU_CUTS
DERIVED_DEF = {
    "age_group": f"anchor_age banded {', '.join(cfg.AGE_LABELS)}",
    "n_admissions": "number of admissions for this subject_id",
    "hospital_los_days": "dischtime - admittime, in days",
    "admit_hour": "hour of day (0-23) of admittime",
    "los_band": f"hospital_los_days <{_HOSP_LOW} short, {_HOSP_LOW}-{_HOSP_HIGH} medium, "
    f">={_HOSP_HIGH} long",
    "icu_los_band": f"los <{_ICU_LOW} short, {_ICU_LOW}-{_ICU_HIGH} medium, >={_ICU_HIGH} long",
}

# Wording adapted from the MIMIC-IV documentation (mimic.mit.edu/docs/iv/modules/).
MEANINGS = {
    ("patients", "subject_id"): "identifier of a single patient",
    ("patients", "gender"): "sex of the patient",
    ("patients", "anchor_age"): "age in the anchor year",
    ("patients", "anchor_year"): "year assigned to the patient after date shifting",
    ("patients", "anchor_year_group"): "range of years holding the patient's anchor year",
    ("patients", "dod"): "date of death after de-identification",
    ("admissions", "subject_id"): (
        "identifier of the admitted patient; a patient has one or more admissions"
    ),
    ("admissions", "hadm_id"): "identifier of one hospital admission",
    ("admissions", "admittime"): "date and time of admission to the hospital",
    ("admissions", "dischtime"): "date and time of discharge from the hospital",
    ("admissions", "deathtime"): "time of death during the admission",
    ("admissions", "admission_type"): "urgency category of the admission",
    ("admissions", "admit_provider_id"): "anonymous code of the provider who admitted the patient",
    ("admissions", "admission_location"): "where the patient was before reaching the hospital",
    ("admissions", "discharge_location"): "where the patient went after leaving the hospital",
    ("admissions", "insurance"): "insurance type recorded for the admission",
    ("admissions", "language"): "language recorded for the patient",
    ("admissions", "marital_status"): "marital status recorded for the patient",
    ("admissions", "race"): "race or ethnicity recorded for the patient",
    ("admissions", "edregtime"): "date and time the patient registered in the emergency department",
    ("admissions", "edouttime"): "date and time the patient left the emergency department",
    (
        "admissions",
        "hospital_expire_flag",
    ): "flag showing whether the patient died during the admission",
    ("icustays", "subject_id"): "identifier of the patient",
    ("icustays", "hadm_id"): "identifier of the hospital admission with the ICU stay",
    ("icustays", "stay_id"): "identifier of one ICU stay",
    ("icustays", "first_careunit"): "ICU unit where the stay began",
    ("icustays", "last_careunit"): "ICU unit where the stay ended",
    ("icustays", "intime"): "date and time the patient entered the ICU",
    ("icustays", "outtime"): "date and time the patient left the ICU",
    ("icustays", "los"): "length of the ICU stay in days",
    ("drgcodes", "subject_id"): "identifier of the patient",
    ("drgcodes", "hadm_id"): "identifier of the hospital admission",
    ("drgcodes", "drg_type"): "coding system of the DRG code",
    ("drgcodes", "drg_code"): "diagnosis related group code",
    ("drgcodes", "description"): "text description of the DRG code",
    (
        "drgcodes",
        "drg_severity",
    ): "severity of illness level, given only by coding systems with a grade",
    (
        "drgcodes",
        "drg_mortality",
    ): "mortality risk level, given only by coding systems with a grade",
}
