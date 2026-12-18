"""Train and compare three models for 30-day readmission.

Models: regularized logistic regression, random forest, gradient boosting
(HistGradientBoosting). A constant base rate is carried as the floor baseline.

Protocol:
  - fit on TRAIN, tune hyperparameters by AUROC on VAL, report once on TEST
  - probabilities are calibrated on VAL (isotonic) because the decision-analysis
    step needs trustworthy probabilities, not just a good ranking
  - metrics: AUROC, AUPRC, Brier, plus precision@K / recall@K at the capacity
    fractions the follow-up allocation will actually use

Outputs (./outputs):
  metrics.csv            one row per model, raw and calibrated
  best_params.json       the winning hyperparameters per model
  test_predictions.csv   per-encounter calibrated risk -> decision analysis / dashboard
  model_<name>.joblib    fitted, calibrated pipelines for the dashboard
  figures/*.png          ROC, PR, calibration curves
"""
import json
import os
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, roc_auc_score,
    roc_curve, precision_recall_curve,
)

import features as F

warnings.filterwarnings("ignore")
OUT = os.path.join(os.path.dirname(__file__), "outputs")
FIG = os.path.join(OUT, "figures")
CAPACITY_FRACTIONS = [0.05, 0.10, 0.20]   # follow-up slots as a share of discharges


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def precision_recall_at_k(y, p, frac):
    """Among the top `frac` highest-risk encounters, precision and recall."""
    k = max(1, int(round(frac * len(y))))
    order = np.argsort(p)[::-1][:k]
    hits = y[order].sum()
    total_pos = y.sum()
    return hits / k, (hits / total_pos if total_pos else 0.0), k


def evaluate(y, p):
    m = {
        "auroc": roc_auc_score(y, p),
        "auprc": average_precision_score(y, p),
        "brier": brier_score_loss(y, p),
        "base_rate": float(np.mean(y)),
    }
    for frac in CAPACITY_FRACTIONS:
        prec, rec, k = precision_recall_at_k(y, p, frac)
        m[f"precision@{int(frac*100)}%"] = prec
        m[f"recall@{int(frac*100)}%"] = rec
        m[f"lift@{int(frac*100)}%"] = prec / m["base_rate"] if m["base_rate"] else float("nan")
    return m


# --------------------------------------------------------------------------- #
# model zoo: estimator + a small val-tuned grid
# --------------------------------------------------------------------------- #
def candidate_grids():
    return {
        "logreg": {
            "estimator": lambda **kw: LogisticRegression(max_iter=3000, **kw),
            "grid": [
                {"penalty": "l2", "C": c, "solver": "lbfgs", "class_weight": cw}
                for c in [0.03, 0.1, 0.3, 1.0] for cw in [None, "balanced"]
            ] + [
                {"penalty": "l1", "C": c, "solver": "liblinear", "class_weight": cw}
                for c in [0.1, 0.3, 1.0] for cw in [None, "balanced"]
            ],
        },
        "rf": {
            "estimator": lambda **kw: RandomForestClassifier(
                n_estimators=400, n_jobs=-1, random_state=42, **kw),
            "grid": [
                {"max_depth": md, "min_samples_leaf": msl, "class_weight": cw}
                for md in [12, 20] for msl in [20, 50]
                for cw in [None, "balanced_subsample"]
            ],
        },
        "gbm": {
            "estimator": lambda **kw: HistGradientBoostingClassifier(
                max_iter=400, random_state=42, early_stopping=False, **kw),
            "grid": [
                {"learning_rate": lr, "max_leaf_nodes": ml, "l2_regularization": l2}
                for lr in [0.05, 0.1] for ml in [31, 63] for l2 in [0.0, 1.0]
            ],
        },
    }


def tune(name, spec, Xtr, ytr, Xva, yva, num, cat):
    """Fit every grid point on train, pick the best AUROC on val."""
    best = None
    for params in spec["grid"]:
        pipe = F.make_pipeline(spec["estimator"](**params), num, cat)
        pipe.fit(Xtr, ytr)
        auc = roc_auc_score(yva, pipe.predict_proba(Xva)[:, 1])
        if best is None or auc > best["val_auroc"]:
            best = {"params": params, "val_auroc": auc, "pipe": pipe}
    print(f"  [{name}] best val AUROC={best['val_auroc']:.4f}  params={best['params']}")
    return best


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def plot_curves(curves, yte):
    # ROC
    plt.figure(figsize=(6, 5))
    for name, p in curves.items():
        fpr, tpr, _ = roc_curve(yte, p)
        plt.plot(fpr, tpr, label=f"{name} (AUROC={roc_auc_score(yte, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
    plt.title("ROC — test set"); plt.legend(loc="lower right"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "roc_curves.png"), dpi=130); plt.close()

    # PR
    base = float(np.mean(yte))
    plt.figure(figsize=(6, 5))
    for name, p in curves.items():
        prec, rec, _ = precision_recall_curve(yte, p)
        plt.plot(rec, prec, label=f"{name} (AUPRC={average_precision_score(yte, p):.3f})")
    plt.axhline(base, color="k", ls="--", lw=0.8, label=f"base rate={base:.3f}")
    plt.xlabel("Recall"); plt.ylabel("Precision")
    plt.title("Precision-Recall — test set"); plt.legend(loc="upper right"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "pr_curves.png"), dpi=130); plt.close()

    # calibration
    plt.figure(figsize=(6, 5))
    for name, p in curves.items():
        frac_pos, mean_pred = calibration_curve(yte, p, n_bins=10, strategy="quantile")
        plt.plot(mean_pred, frac_pos, "o-", label=f"{name} (Brier={brier_score_loss(yte, p):.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8)
    plt.xlabel("Mean predicted risk"); plt.ylabel("Observed readmission rate")
    plt.title("Calibration — test set (quantile bins)")
    plt.legend(loc="upper left"); plt.tight_layout()
    plt.savefig(os.path.join(FIG, "calibration_curves.png"), dpi=130); plt.close()


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main():
    os.makedirs(FIG, exist_ok=True)
    df = F.load_data()
    folds, num, cat = F.split_xy(df)
    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, te_df) = (
        folds["train"], folds["val"], folds["test"])
    print(f"train={len(ytr)}  val={len(yva)}  test={len(yte)}  "
          f"features: {len(num)} numeric + {len(cat)} categorical  "
          f"test base rate={np.mean(yte):.4f}")

    rows, curves, best_params, fitted = [], {}, {}, {}

    # constant baseline: everyone gets the train base rate
    const_p = np.full(len(yte), ytr.mean())
    base_m = evaluate(yte, const_p)
    base_m.update(model="baseline_constant", variant="-")
    rows.append(base_m)

    grids = candidate_grids()
    for name, spec in grids.items():
        print(f"tuning {name} ...")
        best = tune(name, spec, Xtr, ytr, Xva, yva, num, cat)
        best_params[name] = {"params": best["params"], "val_auroc": round(best["val_auroc"], 4)}

        # raw (uncalibrated) test metrics
        p_raw = best["pipe"].predict_proba(Xte)[:, 1]
        r = evaluate(yte, p_raw); r.update(model=name, variant="raw"); rows.append(r)

        # calibrate on val (isotonic), the probabilities decision analysis will use
        cal = CalibratedClassifierCV(best["pipe"], method="isotonic", cv="prefit")
        cal.fit(Xva, yva)
        p_cal = cal.predict_proba(Xte)[:, 1]
        rc = evaluate(yte, p_cal); rc.update(model=name, variant="calibrated"); rows.append(rc)

        curves[name] = p_cal
        fitted[name] = cal
        te_df = te_df.assign(**{f"p_{name}": p_cal})

    # ---- save everything ----
    metrics = pd.DataFrame(rows)
    front = ["model", "variant", "auroc", "auprc", "brier",
             "precision@10%", "recall@10%", "lift@10%", "base_rate"]
    metrics = metrics[front + [c for c in metrics.columns if c not in front]]
    metrics.to_csv(os.path.join(OUT, "metrics.csv"), index=False)

    with open(os.path.join(OUT, "best_params.json"), "w") as fh:
        json.dump(best_params, fh, indent=2)

    pred_cols = ["encounter_id", "patient_nbr", "y"] + [f"p_{n}" for n in grids]
    te_df[pred_cols].to_csv(os.path.join(OUT, "test_predictions.csv"), index=False)

    for name, model in fitted.items():
        joblib.dump(model, os.path.join(OUT, f"model_{name}.joblib"))

    plot_curves(curves, yte)

    # ---- console summary ----
    show = metrics[metrics.variant != "raw"].copy()
    pd.set_option("display.width", 160, "display.max_columns", 20)
    print("\n=== TEST SET (calibrated models + baseline) ===")
    print(show[["model", "variant", "auroc", "auprc", "brier",
                "precision@10%", "recall@10%", "lift@10%"]]
          .round(4).to_string(index=False))
    print(f"\nwrote: {OUT}/metrics.csv, best_params.json, test_predictions.csv, "
          f"model_*.joblib, figures/*.png")


if __name__ == "__main__":
    main()
