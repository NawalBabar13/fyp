#!/usr/bin/env python3
"""
Macrel AMP classifier — retrain and evaluate on the Xiao et al. (2013) benchmark
(FAIReR step 1 + 3 + 4).

Extracted from our Colab notebook src/M009_Macrel_AMP_Reproduction-2.ipynb, which
follows the authors' train/train-models.py (Santos-Junior et al. 2020, PeerJ,
https://github.com/BigDataBiology/macrel, MIT licence). Plotting cells dropped;
model logic unchanged.

Two evaluation paths, as in the notebook:
  Path A  retrain RF (101 trees, oob_score=True, random_state=12345) and, for test
          sequences that also occur in the training set, use their out-of-bag
          prediction (the authors' method for Table 1).
  Path B  the shipped artifact AMP.onnx.gz, plain inference on the test set
          (no OOB correction is possible from a saved model).
Added check (not in the notebook, no effect on A or B):
  Path B' the retrained RF without OOB correction, to test whether the shipped ONNX
          is the same forest as the one we retrain.

Usage:
    python src/train.py --data data --onnx weights/AMP.onnx.gz --out weights --results results

Outputs:
    weights/macrel_AMP_retrained.joblib   retrained RandomForestClassifier
    results/metrics.json                  metrics for Paths A, B, B' + environment
"""
import argparse, gzip, json, platform, time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, matthews_corrcoef, confusion_matrix,
                             recall_score, precision_score)

from macrel.AMP_features import fasta_features

SEED = 12345            # notebook cell 8 / train-models.py
N_TREES = 101
PUBLISHED = dict(Accuracy=0.95, Sensitivity=0.90, Specificity=0.998, Precision=0.998, MCC=0.90)  # Table 1, Macrel row


def load(path):
    # notebook cell 6
    f = fasta_features(str(path))
    f["group"] = f.index.map(lambda ix: ix.split("_")[0])
    return f


def compute_metrics(y_true, y_pred, positive_label="AMP"):
    # notebook cell 8
    cm = confusion_matrix(y_true, y_pred, labels=["AMP", "NAMP"])
    return dict(Accuracy=accuracy_score(y_true, y_pred),
                Sensitivity=recall_score(y_true, y_pred, pos_label=positive_label),
                Specificity=recall_score(y_true, y_pred, pos_label="NAMP"),
                Precision=precision_score(y_true, y_pred, pos_label=positive_label),
                MCC=matthews_corrcoef(y_true, y_pred),
                confusion_matrix_AMP_NAMP=cm.tolist())


def onnx_predict(onnx_path, X):
    # notebook cell 10
    import onnxruntime as rt
    with gzip.open(onnx_path, "rb") as f:
        session = rt.InferenceSession(f.read(), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    label_name, prob_name = session.get_outputs()[0].name, session.get_outputs()[1].name
    _, prob = session.run([label_name, prob_name], {input_name: X.astype(np.float32)})
    amp_prob = np.array([p["AMP"] for p in prob]) if isinstance(prob, list) else prob[:, 0]
    return amp_prob


def report(name, m):
    print(f"\n=== {name} ===")
    for k, v in m.items():
        print(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", help="folder with AMP.train.faa.gz, AMP.test.faa.gz")
    ap.add_argument("--onnx", default="weights/AMP.onnx.gz", help="shipped model (Path B); skip if missing")
    ap.add_argument("--out", default="weights")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    t0 = time.time()

    train = load(Path(a.data) / "AMP.train.faa.gz")
    test = load(Path(a.data) / "AMP.test.faa.gz")
    counts = lambda d: (int((d.group == "AMP").sum()), int((d.group == "NAMP").sum()))
    print("train AMP/NAMP:", counts(train), " test AMP/NAMP:", counts(test))
    assert counts(train) == (3268, 165138), "training set counts do not match the paper"   # cell 4
    assert counts(test) == (920, 920), "test set counts do not match the paper"
    metrics = {"n_train_AMP": counts(train)[0], "n_train_NAMP": counts(train)[1],
               "n_test_AMP": counts(test)[0], "n_test_NAMP": counts(test)[1],
               "n_features": int(train.shape[1] - 2), "published_table1": PUBLISHED}

    # ---- Path A: faithful retrain + OOB correction (cell 8) ----
    rf = RandomForestClassifier(n_estimators=N_TREES, oob_score=True, random_state=SEED, n_jobs=-1)
    rf.fit(train.iloc[:, 2:], train["group"])
    oob_pred = rf.classes_[(rf.oob_decision_function_.T[1] > .5).astype(int)]
    oob_pred_by_seq = pd.Series(oob_pred, index=train.sequence).to_dict()
    direct = rf.predict(test.iloc[:, 2:])
    direct_by_seq = pd.Series(direct, index=test.sequence).to_dict()
    overlap = test.sequence.isin(oob_pred_by_seq)
    metrics["test_in_train_overlap"] = int(overlap.sum())
    print(f"{overlap.sum()} / {len(test)} test sequences ({100 * overlap.mean():.1f}%) also in training set")

    y = test["group"]
    pred_A = test.sequence.map(lambda s: oob_pred_by_seq.get(s, direct_by_seq[s]))
    metrics["pathA_retrain_oob"] = compute_metrics(y, pred_A)
    metrics["pathA_oob_score"] = float(rf.oob_score_)
    report("Path A: faithful retrain + OOB correction", metrics["pathA_retrain_oob"])

    # ---- Path B': same retrained forest, no OOB correction (added check) ----
    metrics["pathB_prime_retrain_no_oob"] = compute_metrics(y, direct)
    report("Path B': retrained RF, plain inference (no OOB)", metrics["pathB_prime_retrain_no_oob"])

    # ---- Path B: shipped ONNX, plain inference (cell 10) ----
    if Path(a.onnx).exists():
        amp_prob = onnx_predict(a.onnx, test.iloc[:, 2:].values)
        pred_B = np.where(amp_prob > 0.5, "AMP", "NAMP")
        metrics["pathB_shipped_onnx"] = compute_metrics(y, pred_B)
        report("Path B: shipped ONNX, plain inference", metrics["pathB_shipped_onnx"])
        native_prob = rf.predict_proba(test.iloc[:, 2:])[:, list(rf.classes_).index("AMP")]
        metrics["onnx_vs_retrained"] = {
            "label_agreement": float((pred_B == direct).mean()),
            "max_abs_prob_diff": float(np.abs(amp_prob - native_prob).max()),
        }
        print("ONNX vs retrained RF:", metrics["onnx_vs_retrained"])
    else:
        print(f"no ONNX at {a.onnx}: Path B skipped")

    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.results).mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, Path(a.out) / "macrel_AMP_retrained.joblib", compress=3)
    import onnxruntime
    from macrel.macrel_version import __version__ as macrel_version
    metrics["environment"] = {"python": platform.python_version(), "sklearn": sklearn.__version__,
                              "numpy": np.__version__, "pandas": pd.__version__,
                              "macrel": macrel_version, "onnxruntime": onnxruntime.__version__}
    metrics["runtime_s"] = round(time.time() - t0, 1)
    (Path(a.results) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"saved model -> {a.out}/macrel_AMP_retrained.joblib, metrics -> {a.results}/metrics.json")


if __name__ == "__main__":
    main()
