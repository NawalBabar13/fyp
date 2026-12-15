#!/usr/bin/env python3
"""
AMR-EnsembleNet — predict antimicrobial resistance from an E. coli SNP matrix
(FAIReR step 5/6).

Same inference path as the authors' own
`AMR Ensemble Models/AMR_Project_Ensemble_Soft_Voting.ipynb`
(https://github.com/Saiful185/AMR-EnsembleNet, MIT licence), extended to take a
file of samples and write a CSV. Plotting cells dropped; model logic unchanged.

The ensemble decision is the UNWEIGHTED MEAN of two probabilities,
  p = 0.5 * p_cnn + 0.5 * p_xgb,
thresholded at a per-antibiotic value (see THRESHOLDS). The Random Forest
artefact is a published BASELINE, not an ensemble member; it is loaded and
scored here for completeness and reported in a separate column, and it never
affects `prediction`. See README finding 1.

Input : SNP matrix CSV, first column `prename`, then 60,936 integer SNP columns
        (0=N, 1=A, 2=G, 3=C, 4=T), as in ML-iAMR `cip_ctx_ctz_gen_multi_data.csv`.
Output: CSV with sample, per-model probabilities, ensemble probability, prediction.

Usage:
    python src/predict.py --antibiotic CIP --weights weights \
        --input examples/example_input.csv --output out/predictions.csv

    # reproduce the published test-set metrics (needs the full 809-row matrix)
    python src/predict.py --antibiotic CIP --weights weights \
        --input data/Giessen_dataset/cip_ctx_ctz_gen_multi_data.csv \
        --labels data/Giessen_dataset/cip_ctx_ctz_gen_pheno.csv \
        --split test --output out/predictions_CIP.csv --metrics out/metrics_CIP.json
"""
import argparse, json, os, platform, time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("PYTHONHASHSEED", "42")

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SPLIT = 0.2          # authors' notebooks: TEST_SPLIT = 0.2
ENSEMBLE_WEIGHTS = (0.5, 0.5)   # cnn_weight, xgb_weight — ensemble notebook, every antibiotic cell

# Per-antibiotic ensemble decision thresholds.
# NOT documented in the paper or the repo README. Recovered by reading the
# authors' AMR_Project_Ensemble_Soft_Voting.ipynb (repo commit 7d7ed36), where
# each antibiotic's evaluation cell contains an unlabelled literal:
#   CIP  cell 11  y_pred_ensemble_tuned = (y_pred_probs_ensemble >= 0.55)
#   CTX  cell 20  ... >= 0.48
#   CTZ  cell 29  ... >= 0.55
#   GEN  cell 38  ... >= 0.48
# commented only as "Applying the OPTIMAL THRESHOLD". Using 0.5 does not
# reproduce the published numbers. See README findings 2 and 3.
THRESHOLDS = {"CIP": 0.55, "CTX": 0.48, "CTZ": 0.55, "GEN": 0.48}

# Published MCC, arXiv:2509.23552 / doi:10.1145/3773656.3773682, Tables 2-5
PUBLISHED_MCC = {"CIP": 0.9260, "CTX": 0.6241, "CTZ": 0.5715, "GEN": 0.4030}


def load_matrix(path):
    """SNP matrix CSV -> (index of sample names, int32 feature array)."""
    df = pd.read_csv(path, low_memory=False).set_index("prename")
    df = df.fillna(0)                                   # authors: merged_df.fillna(0)
    return df.index, df.values.astype(np.int32)


def select_test_split(names, X, labels):
    """Rebuild the authors' held-out test set: stratified, 20%, random_state=42.

    The authors split the feature matrix only, so we split an index array
    alongside it to recover which samples landed in the test fold.
    """
    idx = np.arange(len(labels))
    _, idx_test, _, _ = train_test_split(
        idx, labels, test_size=TEST_SPLIT, random_state=SEED, stratify=labels)
    return names[idx_test], X[idx_test], labels[idx_test]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--antibiotic", default="CIP", choices=sorted(THRESHOLDS))
    ap.add_argument("--weights", default="weights", help="folder holding the release artefacts")
    ap.add_argument("--input", required=True, help="SNP matrix CSV (prename + 60,936 SNP columns)")
    ap.add_argument("--output", default="out/predictions.csv")
    ap.add_argument("--labels", help="phenotype CSV (prename, CIP, CTX, CTZ, GEN) — enables metrics")
    ap.add_argument("--split", choices=["all", "test"], default="all",
                    help="'test' rebuilds the authors' held-out 20%% split (requires --labels "
                         "and the full 809-row matrix)")
    ap.add_argument("--metrics", help="write metrics JSON here (requires --labels)")
    ap.add_argument("--threshold", type=float,
                    help="override the per-antibiotic ensemble threshold (default: see THRESHOLDS)")
    a = ap.parse_args()
    t0 = time.time()
    ab = a.antibiotic
    threshold = a.threshold if a.threshold is not None else THRESHOLDS[ab]

    # Keras is imported late so that --help does not pay for TensorFlow start-up
    import tensorflow as tf
    from tensorflow import keras
    tf.keras.utils.set_random_seed(SEED)

    names, X = load_matrix(a.input)
    print(f"input: {X.shape[0]} samples x {X.shape[1]} SNP columns")

    y = None
    if a.labels:
        pheno = pd.read_csv(a.labels).set_index("prename")
        y = pheno.loc[names, ab].values.astype(np.int32)
    if a.split == "test":
        if y is None:
            raise SystemExit("--split test needs --labels")
        names, X, y = select_test_split(names, X, y)
        print(f"authors' held-out test split: {len(y)} samples, {int(y.sum())} resistant "
              f"({100 * y.mean():.1f}%)")

    w = Path(a.weights)
    cnn = keras.models.load_model(w / f"AMR_cnn1d_model_{ab}.keras")
    booster = xgb.XGBClassifier()
    booster.load_model(w / f"AMR_xgboost_model_{ab}.json")
    # NOTE: a joblib pickle. Loaded here only because this script runs inside the
    # container, where the file came from a checksum-verified release asset.
    rf = joblib.load(w / f"AMR_RF_model_{ab}.pkl")
    print(f"loaded CNN (.keras), XGBoost (.json) and Random Forest baseline (.pkl) for {ab}")

    p_cnn = cnn.predict(X, verbose=0).ravel()
    p_xgb = booster.predict_proba(X)[:, 1]
    p_rf = rf.predict_proba(X)[:, 1]
    p_ens = ENSEMBLE_WEIGHTS[0] * p_cnn + ENSEMBLE_WEIGHTS[1] * p_xgb
    y_pred = (p_ens >= threshold).astype(int)

    out = pd.DataFrame({
        "sample": names, "antibiotic": ab,
        "p_cnn": p_cnn, "p_xgb": p_xgb, "p_ensemble": p_ens,
        "threshold": threshold,
        "prediction": np.where(y_pred == 1, "resistant", "susceptible"),
        "p_rf_baseline": p_rf,
    })
    if y is not None:
        out["true_label"] = np.where(y == 1, "resistant", "susceptible")
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, index=False)
    print(f"wrote {a.output}")

    if y is None:
        return

    m = {
        "antibiotic": ab, "n_samples": int(len(y)), "n_resistant": int(y.sum()),
        "split": a.split, "threshold": threshold,
        "ensemble_weights": {"cnn": ENSEMBLE_WEIGHTS[0], "xgboost": ENSEMBLE_WEIGHTS[1]},
        "accuracy": accuracy_score(y, y_pred),
        "auc": roc_auc_score(y, p_ens),
        "cohen_kappa": cohen_kappa_score(y, y_pred),
        "mcc": matthews_corrcoef(y, y_pred),
        "f1_resistant": f1_score(y, y_pred, pos_label=1),
        "f1_macro": f1_score(y, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        "published_mcc": PUBLISHED_MCC[ab],
        "mcc_minus_published": matthews_corrcoef(y, y_pred) - PUBLISHED_MCC[ab],
        "baselines_single_model_mcc": {
            "cnn_at_0.5": matthews_corrcoef(y, (p_cnn >= 0.5).astype(int)),
            "xgboost_at_0.5": matthews_corrcoef(y, (p_xgb >= 0.5).astype(int)),
            "random_forest_at_0.5": matthews_corrcoef(y, (p_rf >= 0.5).astype(int)),
            "ensemble_at_0.5": matthews_corrcoef(y, (p_ens >= 0.5).astype(int)),
        },
        "environment": {"python": platform.python_version(), "tensorflow": tf.__version__,
                        "xgboost": xgb.__version__, "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__},
        "runtime_s": round(time.time() - t0, 1),
    }
    print(f"\n{ab}: accuracy {m['accuracy']:.4f} | AUC {m['auc']:.4f} | "
          f"kappa {m['cohen_kappa']:.4f} | MCC {m['mcc']:.4f}")
    print(f"published MCC {PUBLISHED_MCC[ab]:.4f} | delta {m['mcc_minus_published']:+.4f}")
    print(classification_report(y, y_pred, target_names=["Susceptible (0)", "Resistant (1)"],
                                digits=4))
    print("MCC at the conventional 0.5 threshold (not the published setting): "
          f"{m['baselines_single_model_mcc']['ensemble_at_0.5']:.4f}")
    if a.metrics:
        Path(a.metrics).parent.mkdir(parents=True, exist_ok=True)
        Path(a.metrics).write_text(json.dumps(m, indent=2))
        print(f"wrote {a.metrics}")


if __name__ == "__main__":
    main()
