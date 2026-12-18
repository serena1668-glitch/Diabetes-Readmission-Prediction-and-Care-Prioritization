"""Global feature importance for the report (Section 3.1).

Permutation importance = how much test AUROC drops when one feature column is
shuffled. Computed on the ORIGINAL feature columns (before one-hot), so every
dummy of a categorical is permuted together and the score reflects the whole
variable. Model-agnostic, so logreg / rf / gbm are directly comparable, and it
runs on the saved calibrated pipelines.

Outputs:
  outputs/feature_importance.csv        importance per feature per model
  outputs/figures/feature_importance.png top features, GBM (the chosen model)
"""
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

import features as F

OUT = os.path.join(os.path.dirname(__file__), "outputs")
FIG = os.path.join(OUT, "figures")
MODELS = ["logreg", "rf", "gbm"]
N_REPEATS = 10
SAMPLE = 5000          # subsample test for speed; importance ranking is stable
SEED = 42


def main():
    df = F.load_data()
    folds, num, cat = F.split_xy(df)
    Xte, yte, _ = folds["test"]

    # subsample for a faster permutation pass (keeps class balance well enough)
    rng = np.random.RandomState(SEED)
    idx = rng.choice(len(yte), size=min(SAMPLE, len(yte)), replace=False)
    Xs, ys = Xte.iloc[idx], yte[idx]

    feats = num + cat
    table = pd.DataFrame({"feature": feats})

    for name in MODELS:
        model = joblib.load(os.path.join(OUT, f"model_{name}.joblib"))
        r = permutation_importance(
            model, Xs, ys, scoring="roc_auc",
            n_repeats=N_REPEATS, random_state=SEED, n_jobs=-1)
        table[f"{name}_mean"] = r.importances_mean
        table[f"{name}_std"] = r.importances_std
        print(f"[{name}] permutation importance done")

    table = table.sort_values("gbm_mean", ascending=False).reset_index(drop=True)
    table.round(5).to_csv(os.path.join(OUT, "feature_importance.csv"), index=False)

    # figure: top 15 by the chosen model (GBM)
    top = table.head(15).iloc[::-1]
    plt.figure(figsize=(7, 6))
    plt.barh(top.feature, top.gbm_mean, xerr=top.gbm_std, color="#2a7", alpha=0.85)
    plt.xlabel("Drop in test AUROC when permuted")
    plt.title("Top 15 features — GBM (permutation importance)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "feature_importance.png"), dpi=130)
    plt.close()

    pd.set_option("display.width", 160)
    print("\n=== Top 15 features (ranked by GBM) ===")
    print(table.head(15)[["feature", "logreg_mean", "rf_mean", "gbm_mean"]]
          .round(4).to_string(index=False))
    print(f"\nwrote: {OUT}/feature_importance.csv, figures/feature_importance.png")


if __name__ == "__main__":
    main()
