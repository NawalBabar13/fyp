#!/usr/bin/env python3
"""
Macrel AMP classifier — predict antimicrobial peptides from a peptide FASTA (FAIReR step 5/6).

Same features and scoring as the authors' `macrel peptides` (macrel/AMP_features.py,
macrel/AMP_predict.py; https://github.com/BigDataBiology/macrel, MIT licence) and as
Path B of our notebook: 22 macrel features -> AMP.onnx.gz -> AMP_probability,
is_AMP = probability > 0.5. Only the AMP model is packaged; the hemolysis model and
the contig/read modes of macrel are out of scope.

--model accepts the shipped ONNX (default) or our retrained native model
(weights/macrel_AMP_retrained.joblib, written by train.py). Note: no out-of-bag
correction is possible here, whichever model is used (see README finding 1).

Usage:
    python src/predict.py --model weights/AMP.onnx.gz \
        --input examples/expep.faa.gz --output out/predictions.csv
"""
import argparse, gzip
from pathlib import Path

import numpy as np
import pandas as pd

from macrel.AMP_features import fasta_features


def amp_probability(model_path, X):
    if str(model_path).endswith((".onnx", ".onnx.gz")):
        import onnxruntime as rt
        opener = gzip.open if str(model_path).endswith(".gz") else open
        with opener(model_path, "rb") as f:
            session = rt.InferenceSession(f.read(), providers=["CPUExecutionProvider"])
        [prob] = session.run(["output_probability"], {"input_features": X.values.astype(np.float32)})
        return np.array([p["AMP"] for p in prob])
    import joblib                       # our own retrained model (trusted, made by train.py)
    rf = joblib.load(model_path)
    return rf.predict_proba(X)[:, list(rf.classes_).index("AMP")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/AMP.onnx.gz")
    ap.add_argument("--input", required=True, help="peptide FASTA (.faa or .faa.gz)")
    ap.add_argument("--output", default="out/predictions.csv")
    a = ap.parse_args()

    feats = fasta_features(a.input)
    if feats.sequence.map(len).max() >= 110:
        print("warning: some sequences are > 100 aa; Macrel was developed for short peptides")
    prob = amp_probability(a.model, feats.iloc[:, 2:]) if len(feats) else np.array([])
    out = pd.DataFrame({"Access": feats.index, "Sequence": feats.sequence.values,
                        "AMP_probability": prob, "is_AMP": prob > 0.5})

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.output, index=False)
    print(f"{len(out)} peptides, {int(out.is_AMP.sum())} predicted AMP -> {a.output}")


if __name__ == "__main__":
    main()
