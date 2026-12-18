"""Shared data loading, feature lists, and the train-only preprocessor.

The modeling table (`diabetes_model.csv`) is Claire's handoff. We use the
`split` column exactly as given (patient-level, no leakage) and fit every
encoder/scaler on the TRAIN fold only, per the handoff schema rules.
"""
import os
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder

# Point this at the handoff CSV. Override with the DIABETES_CSV env var.
DATA_PATH = os.environ.get(
    "DIABETES_CSV",
    "/Users/olivia/Downloads/Data_Preprocessing_and_EDA_Handoff/diabetes_model.csv",
)

# Columns that must never enter the feature matrix (schema rules 5 and 6).
ID_COLS = ["encounter_id", "patient_nbr"]
NON_FEATURES = ID_COLS + ["split", "y", "race"]

# ---- numeric features -------------------------------------------------------
# For prior utilization we keep ONLY the log1p-winsorized form and drop the raw
# and winsor-only duplicates (number_inpatient, *_w). Keeping all three forms of
# the same variable would be collinear and distort the logistic coefficients.
NUM_FEATURES = [
    "age_mid",
    "time_in_hospital",
    "num_lab_procedures",
    "num_procedures",
    "num_medications",
    "number_diagnoses",
    "number_inpatient_log",
    "number_emergency_log",
    "number_outpatient_log",
    "prior_total",
    "prior_inpatient_5plus",   # 0/1 flag, left unscaled-in-spirit but scaled is fine
    "stay_intensity",
    "meds_per_day",
    "n_drugs_active",
    "n_dose_changes",
    "insulin_changed",         # 0/1
    "weight_missing",          # 0/1
]

# ---- categorical features ---------------------------------------------------
# 21 drug-state columns (No / Steady / Up / Down), insulin included.
DRUG_COLS = [
    "insulin", "metformin", "repaglinide", "nateglinide", "chlorpropamide",
    "glimepiride", "acetohexamide", "glipizide", "glyburide", "tolbutamide",
    "pioglitazone", "rosiglitazone", "acarbose", "miglitol", "troglitazone",
    "tolazamide", "glyburide-metformin", "glipizide-metformin",
    "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone",
]

CAT_FEATURES = [
    "gender", "max_glu_serum", "A1Cresult", "diabetesMed", "change",
    "specialty_grp",
    "diag_1_chapter", "diag_2_chapter", "diag_3_chapter",
    "admission_type_id", "admission_source_id", "discharge_disposition_id",
] + DRUG_COLS

# payer_code is excluded by default: ~40% missing and, as an insurance code, a
# fairness liability for a clinical follow-up tool (race is already audit-only).
# Flip to True to study its effect; Ziling's Section 5 audit can compare.
INCLUDE_PAYER_CODE = False


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    assert "split" in df.columns, "expected the handoff table with a split column"
    return df


def feature_lists(include_payer: bool = INCLUDE_PAYER_CODE):
    num = list(NUM_FEATURES)
    cat = list(CAT_FEATURES)
    if include_payer:
        cat = cat + ["payer_code"]
    return num, cat


def split_xy(df: pd.DataFrame, include_payer: bool = INCLUDE_PAYER_CODE):
    """Return train/val/test frames plus the ordered feature column list."""
    num, cat = feature_lists(include_payer)
    cols = num + cat
    missing = [c for c in cols if c not in df.columns]
    assert not missing, f"missing feature columns: {missing}"

    folds = {}
    for name in ["train", "val", "test"]:
        sub = df[df.split == name]
        folds[name] = (sub[cols].copy(), sub["y"].values, sub)
    return folds, num, cat


def build_preprocessor(num, cat) -> ColumnTransformer:
    """StandardScaler on numerics, one-hot on categoricals.

    Fit happens inside a Pipeline on the TRAIN fold only, so val/test never
    leak into the scaler means or the encoder vocabulary. handle_unknown=ignore
    protects against any category only seen in val/test.
    """
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
        ],
        remainder="drop",
    )


def make_pipeline(estimator, num, cat) -> Pipeline:
    return Pipeline([("pre", build_preprocessor(num, cat)), ("clf", estimator)])
