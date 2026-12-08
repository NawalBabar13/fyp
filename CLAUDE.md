# FYP — FAIReR-AIML curation of ML models for BioModels

Team: Nawal Babar, Washma Sajjad (SINES, NUST). Protocol: FAIReR 8 steps
(Tiwari, Hoffmann, Didi et al., bioRxiv 2023). Goal per model: defensible,
reproducible package for submission to biomodels.org. Honest findings > polish.

## Layout
```
models/
  M007_GMWI2/        <- REFERENCE PACKAGE. Copy its structure and style exactly.
  M009_macrel/       one folder per model, Colab notebook inside
  ...
biomodels_kit/       templates + tools (nb_to_scripts.py, make_metadata.py)
```

## Per-model package (must match M007_GMWI2)
- `src/train.py`, `src/predict.py` — extracted from the Colab notebook; model logic
  unchanged, plotting dropped, argparse `--input/--output`, fixed seeds. Keep the
  original notebook in `src/`.
- `requirements.txt` — exact `==` versions from the Colab run (pip output in the notebook).
- `Dockerfile.train`, `Dockerfile.predict` — `python:<colab version>-slim`; data and
  weights downloaded from the ORIGINAL source, pinned to a commit/release and verified
  with `sha256sum -c`. Only Dockerfiles are submitted, never images.
- `examples/` — tiny input + `expected_output.csv` (prefer the authors' own example).
- `results/metrics.json` — reproduced metrics + environment.
- `metadata.yaml` → `python tools/make_metadata.py metadata.yaml` → `.ttl` + `.json`.
- `README.md` — status (match | deviation | partial | pending), metrics table
  (published vs reproduced), numbered findings, scope limits.

## Rules
1. **Build and run both Docker images** before calling a model done:
   `docker build -f Dockerfile.predict -t <id>-predict .` then
   `docker run --rm -v "$PWD/out:/out" <id>-predict` and diff against
   `examples/expected_output.csv`. Same for train; compare metrics with the notebook.
2. **Never patch code to make numbers match the paper.** A mismatch is a finding:
   record it, with a hypothesis, in README findings. Log every code change you make.
3. **Ontology IDs**: never guess. Look each up on OLS (https://www.ebi.ac.uk/ols4)
   or the official release file; leave the list empty if nothing fits.
4. Report "reproduced" only within the stated categories; training-set metrics
   are labelled as such.
5. Don't load untrusted pickles/joblib from the internet outside Docker.
6. Ask before deleting files or changing anything outside `models/<id>/`.

## Known model notes
- M002 BloodMNIST, M019 SC-CNN: imaging — scope under omics-only rule unconfirmed; ask first.
- M003 AMR-EnsembleNet: per-antibiotic thresholds only in the eval notebook (finding).
- M009 Macrel: shipped ONNX lacks out-of-bag correction; reproduce native AND ONNX paths.
- M013 MHCflurry: 92 vs 236 alleles — partial.
