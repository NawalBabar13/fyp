# BioModels packaging kit (FAIReR steps 6–8)

One folder per model. Target layout:

```
M009_macrel/
├── src/            train.py, predict.py  (from the Colab notebook)
├── data/           test set (or download script if licence forbids copying)
├── weights/        trained model (native and/or ONNX)
├── examples/       tiny input + expected_output.csv
├── results/        metrics table, reproduced figures
├── requirements.txt   pinned ==versions
├── Dockerfile.train
├── Dockerfile.predict
├── metadata.yaml / metadata.ttl / metadata.json
└── README.md       how to run, findings, reproduction status
```

## Per-model steps

1. **Export pinned versions from Colab** (last cell of the working notebook):
   `!pip freeze > requirements_full.txt` and `!python --version` — download both.
   Keep only packages the code imports; keep their `==` versions.
2. **Notebook → scripts:** `python tools/nb_to_scripts.py notebook.ipynb --out src/predict.py`
   Fix flagged `/content/` paths → relative paths. Split into `train.py` / `predict.py`
   with `--input/--output` args (argparse).
3. **Dockerfiles:** copy `docker/` templates into the model folder, fill `<...>`.
4. **Test locally** (Docker Desktop or GitHub Codespaces — Colab can't run Docker):
   ```
   docker build -f Dockerfile.predict -t m009-predict .
   docker run --rm -v "$PWD/out:/out" m009-predict
   diff out/predictions.csv examples/expected_output.csv
   ```
   Predict container must reproduce your Colab metrics. Train container: at least
   confirm it starts and runs an epoch/fold if full training is too heavy — say so in README.
5. **Metadata:** fill `metadata.yaml` (IDs from https://www.ebi.ac.uk/ols4), then
   `python tools/make_metadata.py metadata.yaml`
6. **Submit** at https://www.biomodels.org (the old ebi.ac.uk instance is read-only),
   with Dr. Sheriff: upload code, weights, Dockerfiles (not images), metrics,
   figures, metadata. Human sign-off = checkpoint 3.
