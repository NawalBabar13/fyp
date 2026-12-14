# M009 — Macrel AMP classifier (antimicrobial peptide prediction): FAIReR curation package

Santos-Junior, Pan, Zhao & Coelho 2020, *PeerJ* 8:e10555, doi:10.7717/peerj.10555 ·
original code: https://github.com/BigDataBiology/macrel (MIT), pinned to commit `1904626` (release v1.6.1).
Curated by Nawal Babar & Washma Sajjad (SINES, NUST), 2026-12-14.

**Reproduction status: deviation.** The shipped ONNX model reproduces the authors' own
example output exactly (897 of 897 peptides called AMP, every probability equal to three
decimals). The published **Table 1** headline (accuracy 0.95, sensitivity 0.90, MCC 0.90)
is *not* reproduced by the authors' own evaluation method (0.935 / 0.872 / 0.877), and
cannot be reproduced from the shipped artifact at all — see findings. This is the ONNX /
out-of-bag mismatch the registry note flagged, confirmed and quantified here rather than
assumed.

## What's here

| Path | FAIReR step | What it is |
|---|---|---|
| `src/predict.py` | 5, 6 | Classify a peptide FASTA (Macrel 22 features → model → `AMP_probability`, `is_AMP`) |
| `src/train.py` | 1, 3, 4 | Retrain the RF and evaluate both the authors' path and the shipped ONNX |
| `src/M009_Macrel_AMP_Reproduction-2.ipynb` | 1, 3 | Our Colab run, with outputs |
| `data/` (downloaded by Docker) | 2 | `AMP.train.faa.gz` (3,268 AMP + 165,138 non-AMP), `AMP.test.faa.gz` (920 + 920) |
| `weights/AMP.onnx.gz` (downloaded by Docker) | 5 | Authors' shipped model |
| `weights/macrel_AMP_retrained.joblib` | 5 | Our retrained RF (written by `train.py`) |
| `results/metrics.json` | 3, 4 | Reproduced metrics (both paths) + environment |
| `Dockerfile.train`, `Dockerfile.predict` | 6 | Retrain + evaluate; load the shipped model and predict |
| `examples/` | 6 | Authors' example peptides `expep.faa.gz`, their `expected.prediction`, and our `expected_output.csv` |
| `metadata.yaml` → `metadata.ttl`, `metadata.json` | 7 | DOME fields + RDF ontology annotation |

## Run

```bash
# predict (about 1 min to build)
docker build -f Dockerfile.predict -t m009-macrel-predict .
docker run --rm -v "$PWD/out:/out" m009-macrel-predict
diff out/predictions.csv examples/expected_output.csv   # identical

# retrain + evaluate both paths (about 90 s to run, < 0.5 GB RAM)
docker build -f Dockerfile.train -t m009-macrel-train .
docker run --rm -v "$PWD/weights:/model/weights" -v "$PWD/results:/model/results" m009-macrel-train
```

Our environment (verified 2026-12-14): built and run on Linux/amd64, Docker 29.9. On an
Apple Silicon Mac add `--platform linux/amd64` to both `docker build` and `docker run`
(see the handover's troubleshooting table); the result is unchanged, only slower.

## Metrics

Published figures are **Table 1, Macrel row**, on the Xiao et al. (2013) benchmark (920 AMP + 920 non-AMP).

| Metric | Published (Table 1) | Path A: retrain + OOB | Path B: shipped ONNX |
|---|---|---|---|
| Accuracy | 0.95 | 0.9348 | 0.9875 |
| Sensitivity | 0.90 | 0.8717 | 0.9750 |
| Specificity | 0.998 | 0.9978 | 1.0000 |
| Precision | 0.998 | 0.9975 | 1.0000 |
| MCC | 0.90 | 0.8766 | 0.9753 |

- **Path A** retrains the forest (101 trees, seed 12345, `oob_score=True`) and, for the
  90.9% of test sequences that also appear in the training set, uses their out-of-bag
  training prediction — the authors' exact method in `train/train-models.py`.
- **Path B** is plain inference with the distributed `AMP.onnx.gz`, which is what any user
  of the released model actually gets. It has no access to out-of-bag information.
- On the authors' own example (`examples/expep.faa.gz`), Path B reproduces their shipped
  output (`examples/expected.prediction`, macrel v1.6.1) exactly: 897 of 897 sequences
  called AMP, every `AMP_probability` equal to three decimal places.

## Findings (for the failure-mode catalogue)

1. **Table 1 is not reproduced by the authors' own method.** Re-running their
   retrain-plus-OOB evaluation gives accuracy 0.935 (not 0.95), sensitivity 0.872 (not
   0.90), MCC 0.877 (not 0.90). The gap is small and the direction is consistent, but the
   exact published number is not recovered. The authors' own later re-run, recorded in
   `macrel/data/models/README.txt` (Jan 2023, scikit-learn 1.1.2), gives yet a third set
   (accuracy 0.926, MCC 0.862), so the figure is sensitive to the scikit-learn version.
2. **The shipped ONNX cannot reproduce Table 1, by construction.** Table 1 depends on
   out-of-bag predictions, which exist only inside a live, just-trained forest; a saved
   ONNX graph has no such notion. A naïve evaluation of `AMP.onnx.gz` instead scores 0.9875
   — but 90.9% of the benchmark test sequences are in its training set, so that number is
   largely a training-set fit, not held-out performance. Reporting it as "the model
   reproduces the paper" would be wrong in both directions.
3. **The shipped ONNX is not the forest a fresh retrain produces.** Our retrained RF, run
   without OOB correction (Path B′ in `metrics.json`), scores 0.9886 and agrees with the
   ONNX on 99.9% of labels, but individual AMP probabilities differ by up to 0.25 — the two
   forests are close but not identical, as expected when training-time library versions
   differ from ours.
4. **The benchmark data is fragile to obtain.** The authors' `train/README.md` says the
   test set must be extracted by hand from two PDF supplements of a third party's paper
   (Xiao et al. 2013). We avoided that by using a pre-extracted copy that still exists in
   the authors' own `macrel2020benchmark` repository (`homology_effects/old_files/`, not the
   location the current README points to). Row counts match the paper exactly, which is
   strong evidence it is the right data, but if that copy ever disappears the reproduction
   stops being push-button.

## Scope

AMP classifier only, on peptide sequences. Macrel's hemolysis model (`Hemo.onnx.gz`) and
its genome / metagenome modes (gene calling with pyrodigal, read trimming, assembly with
MEGAHIT, abundance profiling) are not repackaged here. Ontology annotation covers EDAM
terms only; GO / NCIT / NCBITaxon / UBERON / CL were left empty pending an OLS lookup with
Dr Sheriff, per the no-guessing rule.
