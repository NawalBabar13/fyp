#!/usr/bin/env python3
"""
GMWI2 — score stool metagenomes from MetaPhlAn3 taxonomic profiles (FAIReR step 5/6).

Same scoring as the authors' src/gmwi2_metaphlan_output.py
(https://github.com/danielchang2002/GMWI2, MIT licence), extended to many samples.

Input : one or more MetaPhlAn3 output files (run with --unknown_estimation,
        mpa_v30_CHOCOPhlAn_201901 database), or a folder of them.
Output: CSV with sample, GMWI2 score, predicted label (score > 0 = healthy).

Usage:
    python src/predict.py --model weights/GMWI2_model.joblib \
        --input examples/SRR1761667_metaphlan.txt --output out/predictions.csv
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

PRESENCE_CUTOFF = 0.00001


def read_profile(path, features):
    df = pd.read_csv(path, sep="\t", skiprows=3, usecols=[0, 2], index_col=0).T
    missing = [f for f in features if f not in df.columns]
    df = pd.concat([pd.DataFrame(np.zeros((1, len(missing))), columns=missing, index=df.index), df], axis=1)
    if "UNKNOWN" not in df.columns:
        raise ValueError(f"{path}: no UNKNOWN row — run MetaPhlAn3 with --unknown_estimation")
    df = df[["UNKNOWN"] + list(features)]
    df = df.divide(100 - df["UNKNOWN"], axis="rows").drop(columns="UNKNOWN")   # % of known -> fraction
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="weights/GMWI2_model.joblib")
    ap.add_argument("--input", nargs="+", required=True, help="MetaPhlAn file(s) or a folder")
    ap.add_argument("--output", default="out/predictions.csv")
    a = ap.parse_args()

    model = joblib.load(a.model)
    features = list(model.feature_names_in_)

    def is_metaphlan(f):
        with open(f, encoding="utf-8", errors="ignore") as fh:
            return fh.readline().startswith("#mpa")

    files = []
    for p in map(Path, a.input):
        if p.is_dir():
            found = sorted(f for f in p.glob("*.txt") if is_metaphlan(f))
            skipped = len(list(p.glob("*.txt"))) - len(found)
            if skipped:
                print(f"skipped {skipped} non-MetaPhlAn .txt file(s) in {p}")
            files += found
        else:
            files.append(p)
    if not files:
        raise SystemExit("no MetaPhlAn3 profiles found")

    rows = []
    for f in files:
        X = read_profile(f, features)
        score = float(model.decision_function(X > PRESENCE_CUTOFF)[0])
        rows.append({"sample": f.name.split("_metaphlan")[0], "GMWI2": score,
                     "prediction": "healthy" if score > 0 else "nonhealthy"})
        print(f"{rows[-1]['sample']}: GMWI2 = {score:.6f} ({rows[-1]['prediction']})")

    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(a.output, index=False)
    print(f"wrote {a.output}")


if __name__ == "__main__":
    main()
