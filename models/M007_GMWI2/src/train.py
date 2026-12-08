#!/usr/bin/env python3
"""
GMWI2 — retrain from the authors' pooled dataset (FAIReR step 1 + 3 + 4).

Extracted from manuscript/GMWI2_manuscript.ipynb (Chang et al. 2024, Nat Commun,
https://github.com/danielchang2002/GMWI2, MIT licence). Plotting cells dropped;
model logic unchanged.

Usage:
    python src/train.py --data data/training_set.csv --out weights/ [--tune] [--isv]

Outputs:
    weights/gmwi2_retrained.joblib   trained LogisticRegression
    results/metrics.json            balanced accuracy (training, 10-fold, [ISV]) + hyperparameter table
"""
import argparse, json, platform, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.preprocessing import OrdinalEncoder

PRESENCE_CUTOFF = 0.00001          # notebook cell 5
SEED = 42                          # notebook uses random_state=42 for the model
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3]   # notebook cell 29
C_PAPER = 0.03                     # value the notebook selects (cell 31)


def make_model(C):
    # notebook cell 35
    return LogisticRegression(random_state=SEED, penalty="l1", solver="liblinear",
                              C=C, class_weight="balanced")


def load_xy(path):
    df = pd.read_csv(path, index_col=[0, 1], low_memory=False)
    X = df[[c for c in df.columns if c.startswith("UNK") or c.startswith("k__")]]   # cell 20
    y = df["is_healthy"].astype(bool).values                                         # cell 21
    groups = OrdinalEncoder().fit_transform(
        np.array(X.index.get_level_values(0)).reshape(-1, 1)).flatten()             # cell 28
    return X > PRESENCE_CUTOFF, y, groups


def isv_scores(Xb, y, groups, C):
    # inter-study validation = leave-one-study-out (cells 29, 72)
    return cross_val_predict(make_model(C), Xb, y, method="decision_function",
                             groups=groups, cv=LeaveOneGroupOut(), n_jobs=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/training_set.csv")
    ap.add_argument("--out", default="weights")
    ap.add_argument("--results", default="results")
    ap.add_argument("--tune", action="store_true", help="re-run the C grid search (slow)")
    ap.add_argument("--isv", action="store_true", help="compute inter-study validation (slow)")
    a = ap.parse_args()
    t0 = time.time()

    Xb, y, groups = load_xy(a.data)
    print(f"samples={Xb.shape[0]} features={Xb.shape[1]} healthy={y.sum()} nonhealthy={(~y).sum()}")
    metrics = {"n_samples": int(Xb.shape[0]), "n_features": int(Xb.shape[1]),
               "n_healthy": int(y.sum()), "n_nonhealthy": int((~y).sum())}

    C = C_PAPER
    if a.tune:
        grid = {}
        for c in C_GRID:
            grid[c] = balanced_accuracy_score(y, isv_scores(Xb, y, groups, c) > 0)
            print(f"  C={c:<6} ISV balanced accuracy={grid[c]:.4f}")
        C = max(grid, key=grid.get)
        metrics["hyperparameter_tuning_isv_bal_acc"] = {str(k): v for k, v in grid.items()}
    metrics["C"] = C

    # final model on all data (cell 35)
    model = make_model(C).fit(Xb, y)
    train_scores = model.decision_function(Xb)
    metrics["training_balanced_accuracy"] = balanced_accuracy_score(y, train_scores > 0)
    metrics["training_auc"] = roc_auc_score(y, train_scores)
    metrics["nonzero_coefficients"] = int((model.coef_ != 0).sum())
    print(f"training balanced accuracy = {metrics['training_balanced_accuracy']:.4f}  (paper target 0.7989)")

    # 10-fold CV (cell 67). FINDING: the notebook seeds the split with np.random.randint,
    # so its 10-fold numbers change every run. We fix the split seed.
    kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    kf_scores = cross_val_predict(make_model(C), Xb, y, method="decision_function", cv=kf, n_jobs=-1)
    metrics["10fold_balanced_accuracy_seed42"] = balanced_accuracy_score(y, kf_scores > 0)
    print(f"10-fold balanced accuracy (seed 42) = {metrics['10fold_balanced_accuracy_seed42']:.4f}")

    if a.isv:
        s = isv_scores(Xb, y, groups, C)
        metrics["isv_balanced_accuracy"] = balanced_accuracy_score(y, s > 0)
        metrics["isv_auc"] = roc_auc_score(y, s)
        print(f"ISV balanced accuracy = {metrics['isv_balanced_accuracy']:.4f}")

    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.results).mkdir(parents=True, exist_ok=True)
    joblib.dump(model, Path(a.out) / "gmwi2_retrained.joblib")
    metrics["environment"] = {"python": platform.python_version(), "sklearn": sklearn.__version__,
                              "numpy": np.__version__, "pandas": pd.__version__}
    metrics["runtime_s"] = round(time.time() - t0, 1)
    (Path(a.results) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved model -> {a.out}/gmwi2_retrained.joblib, metrics -> {a.results}/metrics.json")


if __name__ == "__main__":
    main()
