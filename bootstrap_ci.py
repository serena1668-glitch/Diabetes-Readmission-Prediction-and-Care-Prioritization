"""Bootstrap 95% confidence intervals for the model comparison.

Reads the frozen test predictions (no retraining) and resamples the test set
with replacement. Because every model is scored on the SAME resampled indices
each round (a paired bootstrap), we also get a CI on the pairwise difference
between models — which tells us whether GBM's edge is real or within noise.

Outputs:
  outputs/bootstrap_ci.csv        per-model metric with 2.5 / 50 / 97.5 pct
  outputs/bootstrap_pairwise.csv  metric differences with CI and significance
"""
import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

OUT = os.path.join(os.path.dirname(__file__), "outputs")
MODELS = ["logreg", "rf", "gbm"]
N_BOOT = 2000
CAPACITY = 0.10          # precision@10% — the follow-up-capacity operating point
SEED = 42


def precision_at_k(y, p, frac):
    k = max(1, int(round(frac * len(y))))
    top = np.argsort(p)[::-1][:k]
    return y[top].sum() / k


def metrics(y, p):
    return {
        "auroc": roc_auc_score(y, p),
        "auprc": average_precision_score(y, p),
        f"precision@{int(CAPACITY*100)}%": precision_at_k(y, p, CAPACITY),
    }


def ci(values):
    lo, med, hi = np.percentile(values, [2.5, 50, 97.5])
    return lo, med, hi


def main():
    df = pd.read_csv(os.path.join(OUT, "test_predictions.csv"))
    y = df["y"].values
    preds = {m: df[f"p_{m}"].values for m in MODELS}
    n = len(y)
    rng = np.random.RandomState(SEED)

    metric_names = list(metrics(y, preds[MODELS[0]]).keys())
    # boot[model][metric] -> list of bootstrap values
    boot = {m: {k: np.empty(N_BOOT) for k in metric_names} for m in MODELS}

    for b in range(N_BOOT):
        idx = rng.randint(0, n, n)          # same resample for all models (paired)
        yb = y[idx]
        if yb.sum() == 0:                    # degenerate draw, skip
            continue
        for m in MODELS:
            mm = metrics(yb, preds[m][idx])
            for k in metric_names:
                boot[m][k][b] = mm[k]

    # ---- point estimate + CI per model ----
    rows = []
    for m in MODELS:
        full = metrics(y, preds[m])
        for k in metric_names:
            lo, med, hi = ci(boot[m][k])
            rows.append({"model": m, "metric": k,
                         "estimate": round(full[k], 4),
                         "ci_low": round(lo, 4), "ci_high": round(hi, 4)})
    per_model = pd.DataFrame(rows)
    per_model.to_csv(os.path.join(OUT, "bootstrap_ci.csv"), index=False)

    # ---- pairwise differences (paired bootstrap) ----
    pairs = [("gbm", "logreg"), ("gbm", "rf"), ("rf", "logreg")]
    prows = []
    for a, c in pairs:
        for k in metric_names:
            diff = boot[a][k] - boot[c][k]
            lo, med, hi = ci(diff)
            point = metrics(y, preds[a])[k] - metrics(y, preds[c])[k]
            sig = (lo > 0) or (hi < 0)        # CI excludes 0 -> difference is real
            prows.append({"comparison": f"{a} - {c}", "metric": k,
                          "diff": round(point, 4),
                          "ci_low": round(lo, 4), "ci_high": round(hi, 4),
                          "significant_95%": sig})
    pairwise = pd.DataFrame(prows)
    pairwise.to_csv(os.path.join(OUT, "bootstrap_pairwise.csv"), index=False)

    pd.set_option("display.width", 160)
    print(f"Bootstrap: {N_BOOT} resamples, test n={n}\n")
    print("=== Per-model 95% CI ===")
    print(per_model.to_string(index=False))
    print("\n=== Pairwise differences (paired bootstrap) ===")
    print("significant_95% = True means the CI excludes 0, i.e. a real gap")
    print(pairwise.to_string(index=False))
    print(f"\nwrote: {OUT}/bootstrap_ci.csv, bootstrap_pairwise.csv")


if __name__ == "__main__":
    main()
