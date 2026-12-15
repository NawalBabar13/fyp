#!/usr/bin/env python3
"""
AMR-EnsembleNet — retrain the three published artefacts (FAIReR step 1 + 3 + 4).

Extracted from the authors' notebooks
(https://github.com/Saiful185/AMR-EnsembleNet, MIT licence, repo commit 7d7ed36):
  * 1D CNN   — `Final Custom 1D CNN Implementations/AMR_Project_1D_CNN_v1_<AB>.ipynb`
  * XGBoost  — `XGBoost Implementations/AMR_Project_XGBoost_Baseline_ALL.ipynb`
  * RF       — `Random Forest Implementations/AMR_Project_RF_Baseline_All.ipynb`
Plotting cells dropped; model logic, hyperparameters and seeds unchanged.

Two things the authors' code does are preserved here deliberately, because
rewriting them would change the published numbers. Both are findings, not bugs
we fixed (README findings 4 and 5):
  * the CNN uses the held-out TEST set as its Keras `validation_data`, with
    EarlyStopping/ModelCheckpoint on `val_auc` and `restore_best_weights=True`;
  * XGBoost early-stops on the same test set (`eval_set`, 50 rounds).
`--val-from-train` opts out of the first one; it is OFF by default and no
reported number uses it.

Usage:
    python src/train.py --data data/Giessen_dataset/cip_ctx_ctz_gen_multi_data.csv \
        --pheno data/Giessen_dataset/cip_ctx_ctz_gen_pheno.csv \
        --antibiotics CIP GEN --out weights --results results

    # smoke test (minutes, not hours, on CPU)
    python src/train.py ... --epochs 2

Outputs:
    <out>/AMR_cnn1d_model_<AB>.keras      retrained CNN
    <out>/AMR_xgboost_model_<AB>.json     retrained XGBoost
    <out>/AMR_RF_model_<AB>.pkl           retrained Random Forest baseline
    <results>/metrics_retrained.json      test-split metrics + environment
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, matthews_corrcoef, roc_auc_score)
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SPLIT = 0.2

# --- 1D CNN hyperparameters (CNN notebook, cell 4) ---
VOCAB_SIZE = 5            # N:0, A:1, G:2, C:3, T:4
EMBEDDING_DIM = 64
DROPOUT_RATE = 0.45       # dense
CONV_DROPOUT_RATE = 0.15  # conv
EPOCHS = 150
BATCH_SIZE = 32
LEARNING_RATE = 1e-3

# --- XGBoost hyperparameters (XGBoost notebook, cell 11) ---
XGB_PARAMS = dict(objective="binary:logistic", eval_metric="auc", n_estimators=1000,
                  learning_rate=0.05, max_depth=6, subsample=0.7, colsample_bytree=0.7,
                  n_jobs=-1, random_state=SEED, early_stopping_rounds=50)

# --- Random Forest baseline hyperparameters (RF notebook, cell 12) ---
RF_PARAMS = dict(n_estimators=400, max_depth=15, max_features="sqrt",
                 class_weight="balanced", n_jobs=-1, random_state=SEED, oob_score=True)

# see src/predict.py for where these come from
THRESHOLDS = {"CIP": 0.55, "CTX": 0.48, "CTZ": 0.55, "GEN": 0.48}
PUBLISHED_MCC = {"CIP": 0.9260, "CTX": 0.6241, "CTZ": 0.5715, "GEN": 0.4030}


def build_cnn1d_model_extended(maxlen, vocab_size, embed_dim, num_classes_binary,
                               conv_dropout_rate, dense_dropout_rate):
    """Authors' `build_cnn1d_model_extended`, CNN notebook cell 10, verbatim apart
    from `input_length=` (removed: Keras 3 dropped the argument)."""
    from tensorflow import keras
    from tensorflow.keras import layers, regularizers

    inputs = keras.Input(shape=(maxlen,), name="snp_input_sequence")
    x = layers.Embedding(input_dim=vocab_size, output_dim=embed_dim,
                         name="embedding_layer")(inputs)
    for i, (filters, kernel) in enumerate([(128, 7), (128, 7), (64, 5), (64, 5)], start=1):
        x = layers.Conv1D(filters=filters, kernel_size=kernel, padding="same",
                          kernel_regularizer=regularizers.l2(0.001), name=f"conv1d_{i}")(x)
        x = layers.BatchNormalization(name=f"batchnorm_{i}")(x)
        x = layers.Activation("relu", name=f"relu_{i}")(x)
        x = layers.MaxPooling1D(pool_size=2, name=f"maxpool_{i}")(x)
    for i in (5, 6):
        x = layers.Conv1D(filters=32, kernel_size=3, padding="same",
                          kernel_regularizer=regularizers.l2(0.001), name=f"conv1d_{i}")(x)
        x = layers.BatchNormalization(name=f"batchnorm_{i}")(x)
        x = layers.Activation("relu", name=f"relu_{i}")(x)
        x = layers.Dropout(conv_dropout_rate, name=f"conv_dropout_{i}")(x)
    x = layers.GlobalMaxPooling1D(name="global_max_pooling")(x)
    x = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(0.001),
                     name="dense_1")(x)
    x = layers.Dropout(dense_dropout_rate, name="dense_dropout_1")(x)
    outputs = layers.Dense(num_classes_binary, activation="sigmoid", name="output_layer")(x)
    return keras.Model(inputs, outputs, name="Extended_CNN1D_AMR_Model")


def load_xy(data, pheno, antibiotic):
    """Authors' preprocessing (every notebook, 'Loading Data' cell)."""
    snp_df = pd.read_csv(data, low_memory=False).set_index("prename")
    pheno_df = pd.read_csv(pheno).set_index("prename")
    merged = snp_df.join(pheno_df[antibiotic], how="inner")
    merged = merged.dropna(subset=[antibiotic]).fillna(0)
    labels = merged[antibiotic].values.astype(np.int32)
    X = merged.drop(columns=[antibiotic]).values.astype(np.int32)
    return X, labels


def train_one(ab, X, labels, outdir, epochs, batch_size, val_from_train):
    from tensorflow import keras
    import tensorflow as tf
    tf.keras.utils.set_random_seed(SEED)

    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=TEST_SPLIT, random_state=SEED, stratify=labels)
    print(f"[{ab}] train={len(y_train)} test={len(y_test)} "
          f"resistant={int(labels.sum())}/{len(labels)}")

    # ---- 1D CNN ----
    cnn = build_cnn1d_model_extended(X.shape[1], VOCAB_SIZE, EMBEDDING_DIM, 1,
                                     CONV_DROPOUT_RATE, DROPOUT_RATE)
    cnn.compile(optimizer=keras.optimizers.AdamW(learning_rate=LEARNING_RATE),
                loss="binary_crossentropy",
                metrics=["accuracy", keras.metrics.AUC(name="auc"),
                         keras.metrics.Precision(name="precision"),
                         keras.metrics.Recall(name="recall")])
    neg_total, pos_total = np.bincount(labels)
    total = neg_total + pos_total
    class_weight_cnn = {0: (1 / neg_total) * (total / 2.0), 1: (1 / pos_total) * (total / 2.0)}

    cnn_path = outdir / f"AMR_cnn1d_model_{ab}.keras"
    if val_from_train:   # DEVIATION, off by default — see module docstring
        X_fit, X_val, y_fit, y_val = train_test_split(
            X_train, y_train, test_size=0.15, random_state=SEED, stratify=y_train)
    else:                # authors: validation_data=(X_test, y_test)
        X_fit, y_fit, X_val, y_val = X_train, y_train, X_test, y_test
    callbacks = [
        keras.callbacks.ModelCheckpoint(filepath=str(cnn_path), save_best_only=True,
                                        monitor="val_auc", mode="max"),
        keras.callbacks.EarlyStopping(monitor="val_auc", patience=60, mode="max",
                                      restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=4,
                                          min_lr=5e-6),
    ]
    t = time.time()
    cnn.fit(X_fit, y_fit, batch_size=batch_size, epochs=epochs,
            validation_data=(X_val, y_val), callbacks=callbacks,
            class_weight=class_weight_cnn, verbose=2)
    cnn_s = round(time.time() - t, 1)
    cnn.save(cnn_path)
    print(f"[{ab}] CNN trained in {cnn_s}s -> {cnn_path}")

    # ---- XGBoost ----
    neg_count, pos_count = np.bincount(y_train)
    params = dict(XGB_PARAMS, scale_pos_weight=neg_count / pos_count if pos_count else 1)
    booster = xgb.XGBClassifier(**params)
    t = time.time()
    booster.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
    xgb_s = round(time.time() - t, 1)
    xgb_path = outdir / f"AMR_xgboost_model_{ab}.json"
    booster.save_model(xgb_path)
    print(f"[{ab}] XGBoost trained in {xgb_s}s, best_iteration={booster.best_iteration} "
          f"-> {xgb_path}")

    # ---- Random Forest (published baseline, not an ensemble member) ----
    rf = RandomForestClassifier(**RF_PARAMS)
    t = time.time()
    rf.fit(X_train, y_train)
    rf_s = round(time.time() - t, 1)
    rf_path = outdir / f"AMR_RF_model_{ab}.pkl"
    joblib.dump(rf, rf_path)      # authors use joblib.dump despite the .pkl suffix
    print(f"[{ab}] RF trained in {rf_s}s, oob_score={rf.oob_score_:.4f} -> {rf_path}")

    # ---- evaluate the retrained ensemble on the same held-out split ----
    p_cnn = cnn.predict(X_test, verbose=0).ravel()
    p_xgb = booster.predict_proba(X_test)[:, 1]
    p_rf = rf.predict_proba(X_test)[:, 1]
    p_ens = 0.5 * p_cnn + 0.5 * p_xgb
    y_pred = (p_ens >= THRESHOLDS[ab]).astype(int)
    m = {
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "n_test_resistant": int(y_test.sum()), "threshold": THRESHOLDS[ab],
        "epochs_requested": epochs, "val_from_train": bool(val_from_train),
        "accuracy": accuracy_score(y_test, y_pred),
        "auc": roc_auc_score(y_test, p_ens),
        "cohen_kappa": cohen_kappa_score(y_test, y_pred),
        "mcc": matthews_corrcoef(y_test, y_pred),
        "f1_resistant": f1_score(y_test, y_pred, pos_label=1),
        "f1_macro": f1_score(y_test, y_pred, average="macro"),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        "component_mcc_at_0.5": {
            "cnn": matthews_corrcoef(y_test, (p_cnn >= 0.5).astype(int)),
            "xgboost": matthews_corrcoef(y_test, (p_xgb >= 0.5).astype(int)),
            "random_forest": matthews_corrcoef(y_test, (p_rf >= 0.5).astype(int)),
        },
        "rf_oob_score": float(rf.oob_score_),
        "xgb_best_iteration": int(booster.best_iteration),
        "published_mcc": PUBLISHED_MCC[ab],
        "runtime_s": {"cnn": cnn_s, "xgboost": xgb_s, "random_forest": rf_s},
    }
    print(f"[{ab}] retrained ensemble: accuracy {m['accuracy']:.4f} | AUC {m['auc']:.4f} | "
          f"MCC {m['mcc']:.4f} (published {PUBLISHED_MCC[ab]:.4f})")
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/Giessen_dataset/cip_ctx_ctz_gen_multi_data.csv")
    ap.add_argument("--pheno", default="data/Giessen_dataset/cip_ctx_ctz_gen_pheno.csv")
    ap.add_argument("--antibiotics", nargs="+", default=["CIP", "GEN"], choices=sorted(THRESHOLDS))
    ap.add_argument("--out", default="weights")
    ap.add_argument("--results", default="results")
    ap.add_argument("--epochs", type=int, default=EPOCHS, help="CNN epochs (authors: 150)")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    ap.add_argument("--val-from-train", action="store_true",
                    help="DEVIATION: carve the CNN validation set out of the training "
                         "fold instead of using the test set (off by default)")
    a = ap.parse_args()
    t0 = time.time()

    import tensorflow as tf
    outdir, resdir = Path(a.out), Path(a.results)
    outdir.mkdir(parents=True, exist_ok=True)
    resdir.mkdir(parents=True, exist_ok=True)

    all_metrics = {"seed": SEED, "antibiotics": {}}
    for ab in a.antibiotics:
        X, labels = load_xy(a.data, a.pheno, ab)
        print(f"[{ab}] data: {X.shape[0]} samples x {X.shape[1]} SNP columns")
        all_metrics["antibiotics"][ab] = train_one(ab, X, labels, outdir, a.epochs,
                                                   a.batch_size, a.val_from_train)
        del X, labels

    all_metrics["environment"] = {
        "python": platform.python_version(), "tensorflow": tf.__version__,
        "xgboost": xgb.__version__, "sklearn": sklearn.__version__,
        "numpy": np.__version__, "pandas": pd.__version__}
    all_metrics["runtime_s"] = round(time.time() - t0, 1)
    (resdir / "metrics_retrained.json").write_text(json.dumps(all_metrics, indent=2))
    print(f"saved artefacts -> {outdir}/, metrics -> {resdir}/metrics_retrained.json")


if __name__ == "__main__":
    main()
