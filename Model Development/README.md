# Diabetes 30-Day Readmission — Predictive Modeling

Predictive-modeling component of the *Diabetes Readmission Prediction and Care
Prioritization* project (owner: **Olivia Huang**, Section 3.1). Trains, tunes,
and compares three classifiers that estimate the probability of a 30-day
readmission at discharge, and produces the artifacts the decision-analysis
(Justin) and dashboard (Serena) components consume.

## What this does

- Trains **logistic regression**, **random forest**, and **gradient boosting**
  (plus a constant base-rate baseline).
- Tunes each model on the validation fold and reports once on the test fold.
- Calibrates probabilities (isotonic) so they are usable for cost-benefit analysis.
- Compares models with AUROC, AUPRC, Brier, and precision/recall at follow-up
  capacity, with **bootstrap confidence intervals** and pairwise significance.
- Produces global **feature importance** and a per-patient **risk explainer**.

## Setup

Requires Python 3 with `scikit-learn`, `pandas`, `numpy`, `matplotlib`, `joblib`
(tested on scikit-learn 1.4.2).

Input is Claire's cleaned modeling table `diabetes_model.csv`. The path is set in
`features.py` and can be overridden:

```bash
export DIABETES_CSV=/path/to/diabetes_model.csv
```

## How to run

Run in this order (each later script reads the previous ones' outputs):

```bash
python3 train_models.py        # train/tune/evaluate -> metrics, models, figures, predictions
python3 bootstrap_ci.py        # 95% CIs + model-vs-model significance
python3 feature_importance.py  # global permutation importance (report)
python3 explain.py             # demo: per-patient risk explanation (dashboard helper)
```

`train_models.py` takes a few minutes (grid search + random forest); the other
three are fast and reuse its saved outputs.

## Files

| File | Purpose |
|---|---|
| `features.py` | Data loading, feature lists, train-only preprocessing pipeline. Imported by the others. |
| `train_models.py` | Train, tune, calibrate, evaluate the three models; writes all core outputs. |
| `bootstrap_ci.py` | Paired bootstrap confidence intervals and pairwise model significance. |
| `feature_importance.py` | Permutation importance across all three models. |
| `explain.py` | `PatientExplainer` — per-encounter risk + top contributing factors (for the dashboard). |

## Outputs (`outputs/`)

| File | For | Contents |
|---|---|---|
| `metrics.csv` | report | All metrics, each model (raw + calibrated) + baseline. |
| `bootstrap_ci.csv` | report | Per-model 95% CI for AUROC / AUPRC / precision@10%. |
| `bootstrap_pairwise.csv` | report | Model-vs-model differences with significance flag. |
| `feature_importance.csv` | report | Permutation importance per feature per model. |
| `best_params.json` | report | Winning hyperparameters per model. |
| `test_predictions.csv` | **Justin, Serena** | Per-encounter calibrated risk (`p_logreg`, `p_rf`, `p_gbm`). |
| `model_*.joblib` | **Serena** | Fitted, calibrated pipelines. Load with `joblib.load`. |
| `figures/*.png` | report | ROC, precision-recall, calibration, feature-importance plots. |

## Key results (test set, calibrated)

| Model | AUROC | AUPRC | Brier | Precision@10% |
|---|---|---|---|---|
| Baseline (constant) | 0.500 | 0.113 | 0.100 | 0.086 |
| Logistic regression | 0.672 | 0.205 | 0.096 | 0.258 |
| Random forest | 0.676 | 0.209 | 0.096 | 0.262 |
| **Gradient boosting** | **0.681** | **0.227** | **0.095** | **0.275** |

Gradient boosting is selected as the primary model (significant AUPRC advantage
over both others). Logistic regression is kept as the interpretable model; it is
not significantly worse than the random forest. Discharge disposition and prior
inpatient visits are the dominant risk drivers across all models.

## For the dashboard (Serena)

```python
from explain import PatientExplainer
ex = PatientExplainer()                       # loads the saved logistic model
ex.explain(encounter_id=216417426, top_k=5)
# {'probability': 0.41,
#  'top_factors': [{'label': 'Prior inpatient visits', 'direction': 'raises', ...}, ...]}
```

Use `test_predictions.csv` for the population view and `model_*.joblib` to score
new encounters. Note: discharge/admission IDs appear as raw codes (e.g. `dispo_2`)
and should be mapped to labels in the UI using the dataset's `IDs_mapping.csv`.

## Notes

- Split is patient-level and used as given; no patient crosses folds.
- Every scaler/encoder is fit on train only.
- Payer code is excluded (high missingness + fairness); race is audit-only, never a feature.
- Evaluate with AUROC/AUPRC/Brier/precision-at-K, not accuracy (positive rate ≈ 11.3%).
