"""Per-encounter risk explanation for the dashboard's patient view.

HANDOFF FOR SERENA
------------------
This is the "why is this patient flagged" helper. It returns, for one encounter:
  - the calibrated 30-day readmission probability (same number the dashboard shows)
  - the top features pushing that risk up or down, in plain labels

How it works: the logistic model is linear, so each feature's push on the risk
is exactly coef * standardized_value. That makes the explanation exact and cheap
(no SHAP, no extra packages). We report the logistic contributions for the
patient view because logistic is our interpretable model and its ranking tracks
the risk drivers; the probability shown is the calibrated one.

Typical dashboard use:
    from explain import PatientExplainer
    ex = PatientExplainer()                     # loads the saved model once
    result = ex.explain(encounter_id=14824206)  # or ex.explain(row=<DataFrame row>)
    result["probability"]    -> 0.07
    result["top_factors"]    -> [{"label": "...", "direction": "raises", ...}, ...]

If you later want contributions for the GBM (the chosen model) instead of the
logistic one, use the `shap` package on the saved GBM pipeline — the structure
here (probability + ranked factors) stays the same.
"""
import os
import joblib
import numpy as np
import pandas as pd

import features as F

OUT = os.path.join(os.path.dirname(__file__), "outputs")

# readable names for the patient view (extend as needed)
PRETTY = {
    "number_inpatient_log": "Prior inpatient visits",
    "number_emergency_log": "Prior emergency visits",
    "number_outpatient_log": "Prior outpatient visits",
    "prior_total": "Total prior visits",
    "prior_inpatient_5plus": "5+ prior inpatient visits",
    "number_diagnoses": "Number of diagnoses",
    "num_medications": "Number of medications",
    "num_procedures": "Number of procedures",
    "num_lab_procedures": "Number of lab procedures",
    "time_in_hospital": "Length of stay (days)",
    "stay_intensity": "Stay intensity",
    "meds_per_day": "Medications per day",
    "n_drugs_active": "Active diabetes drugs",
    "n_dose_changes": "Diabetes dose changes",
    "insulin_changed": "Insulin dose changed",
    "age_mid": "Age",
    "discharge_disposition_id": "Discharge disposition",
    "admission_type_id": "Admission type",
    "admission_source_id": "Admission source",
    "specialty_grp": "Admitting specialty",
    "diag_1_chapter": "Primary diagnosis group",
    "diag_2_chapter": "Secondary diagnosis group",
    "diag_3_chapter": "Tertiary diagnosis group",
    "A1Cresult": "A1C result",
    "max_glu_serum": "Glucose serum test",
    "diabetesMed": "On diabetes medication",
    "change": "Medication changed",
    "gender": "Gender",
    "weight_missing": "Weight not recorded",
    "insulin": "Insulin",
}


def _prettify(transformed_name: str):
    """'cat__discharge_disposition_id_dispo_3' -> ('Discharge disposition', 'dispo_3')
       'num__number_inpatient_log'             -> ('Prior inpatient visits', None)"""
    name = transformed_name.split("__", 1)[-1]
    for raw in sorted(PRETTY, key=len, reverse=True):
        if name == raw:
            return PRETTY[raw], None
        if name.startswith(raw + "_"):
            return PRETTY[raw], name[len(raw) + 1:]
    return name, None


class PatientExplainer:
    def __init__(self, model_name: str = "logreg"):
        cal = joblib.load(os.path.join(OUT, f"model_{model_name}.joblib"))
        self.calibrated = cal
        # the prefit base pipeline lives inside the calibrated wrapper
        self.pipe = cal.calibrated_classifiers_[0].estimator
        self.pre = self.pipe.named_steps["pre"]
        self.clf = self.pipe.named_steps["clf"]
        self.out_names = self.pre.get_feature_names_out()
        self.coef = self.clf.coef_[0]
        self.num, self.cat = F.feature_lists()
        self.cols = self.num + self.cat
        self._df = None  # lazy-loaded test/full table for encounter lookup

    def _lookup(self, encounter_id):
        if self._df is None:
            self._df = F.load_data().set_index("encounter_id")
        return self._df.loc[[encounter_id]]

    def explain(self, encounter_id=None, row=None, top_k: int = 6):
        if row is None:
            row = self._lookup(encounter_id)
        X = row[self.cols]

        prob = float(self.calibrated.predict_proba(X)[:, 1][0])
        z = self.pre.transform(X)[0]                 # standardized / one-hot row
        contrib = self.coef * z                      # exact logit contribution

        order = np.argsort(np.abs(contrib))[::-1]
        factors = []
        for j in order:
            if abs(contrib[j]) < 1e-9:
                continue
            label, level = _prettify(self.out_names[j])
            text = f"{label} = {level}" if level is not None else label
            factors.append({
                "label": text,
                "direction": "raises" if contrib[j] > 0 else "lowers",
                "contribution": round(float(contrib[j]), 4),
            })
            if len(factors) >= top_k:
                break

        return {"encounter_id": encounter_id, "probability": round(prob, 4),
                "top_factors": factors}


if __name__ == "__main__":
    # demo on a few of the highest-risk test encounters
    ex = PatientExplainer()
    preds = pd.read_csv(os.path.join(OUT, "test_predictions.csv"))
    sample = preds.sort_values("p_gbm", ascending=False).head(3)["encounter_id"].tolist()
    sample += preds.sort_values("p_gbm").head(1)["encounter_id"].tolist()  # one low-risk

    for enc in sample:
        r = ex.explain(encounter_id=int(enc), top_k=5)
        print(f"\nEncounter {r['encounter_id']}  —  risk {r['probability']:.0%}")
        for f in r["top_factors"]:
            arrow = "↑" if f["direction"] == "raises" else "↓"
            print(f"   {arrow} {f['label']}  ({f['contribution']:+.3f})")
