# M007 — GMWI2 (Gut Microbiome Wellness Index 2): FAIReR curation package

Chang, Gupta et al. 2024, *Nat Commun*, doi:10.1038/s41467-024-51651-9 ·
original code: https://github.com/danielchang2002/GMWI2 (MIT), pinned to commit `9850ec7`.
Curated by Nawal Babar & Washma Sajjad (SINES, NUST), 2026-11-29.

**Reproduction status: match.** The retrained model gives the published training balanced
accuracy (0.7989) and scores the authors' example sample SRR1761667 as **1.401777**,
the same as their released model (difference 6e-15).

## What's here

| Path | FAIReR step | What it is |
|---|---|---|
| `src/train.py` | 1 | Training code taken from the manuscript notebook (seed 42) |
| `src/GMWI2_manuscript_colab.ipynb` | 1, 3 | Our Colab run of the authors' notebook, with outputs |
| `data/` (downloaded by Docker) | 2 | `training_set.csv`, 8,069 metagenomes from 54 studies |
| `results/metrics.json` | 3, 4 | Reproduced metrics + environment |
| `weights/gmwi2_retrained.joblib` | 5 | Our retrained model. The authors' released model is downloaded by `Dockerfile.predict` |
| `Dockerfile.train`, `Dockerfile.predict` | 6 | Retrain; load the model and predict |
| `examples/` | 6 | Authors' example profile + expected output |
| `metadata.yaml` → `metadata.ttl`, `metadata.json` | 7 | DOME fields + RDF ontology annotation |

## Run

```bash
# predict (about 1 min to build)
docker build -f Dockerfile.predict -t m007-gmwi2-predict .
docker run --rm -v "$PWD/out:/out" m007-gmwi2-predict
cat out/predictions.csv        # SRR1761667,1.40177...,healthy

# retrain + metrics (about 1 min to run, 2 GB RAM)
docker build -f Dockerfile.train -t m007-gmwi2-train .
docker run --rm -v "$PWD/weights:/model/weights" -v "$PWD/results:/model/results" m007-gmwi2-train
```

## Metrics

| Metric | Published / authors | Reproduced |
|---|---|---|
| Training balanced accuracy | 0.7989 | 0.7989 |
| Inter-study validation (leave-one-study-out) bal. acc. | 0.7576 (notebook tuning table, C=0.03) | 0.7576 |
| 10-fold CV bal. acc. | changes every run (unseeded) | 0.7873 (seed 42) |
| Example score SRR1761667 | 1.4017773651306447 | 1.4017773651306509 |

## Findings (for the failure-mode catalogue)

1. **The headline 0.799 is a training-set figure.** The honest generalisation estimate is ISV 0.758.
2. **A version pin can't be installed.** `scipy==1.11.1` does not install on Python 3.13 (Colab). The run fell back to 1.16.3, with no effect on results.
3. **An unseeded split.** The 10-fold CV uses `random_state=np.random.randint(...)`, so its numbers can't be reproduced. Fixed here.
4. **The weights are not produced by the notebook.** The manuscript notebook never saves the model. The released weights are stored separately (`src/GMWI2/GMWI2_databases/`).

## Scope

Prediction starts from MetaPhlAn3 profiles. The raw-FASTQ steps (QC, human-read removal, MetaPhlAn3 with its database of several GB)
are the authors' bioconda tool `gmwi2=1.6`. They are not repackaged here.
