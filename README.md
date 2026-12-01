# Does Conformal Coverage Survive Distribution Shift in Binding-Affinity Models?

CAP 6545 final project (UCF, Fall 2026). Author: Taiwo Olabamipe.
Code: <https://github.com/olabamipetaiwo/conformalPrediction>

Split conformal prediction wraps any regressor in intervals with a finite-sample
marginal coverage guarantee — **but only under exchangeability**, which distribution
shift breaks. This project asks whether that guarantee survives shift for
structure-based protein–ligand binding-affinity models, across three questions:

- **Q1 — calibration-set choice.** Does calibrating on a training hold-out vs. the
  official validation split change coverage on shifted test sets?
- **Q2 — uncertainty-normalized scores.** Does normalizing the conformal score by a
  per-point uncertainty restore coverage under shift?
- **Q3 — weighted conformal.** Does density-ratio reweighting recover the coverage
  plain split conformal loses?

Every experiment is run on **two base models** — a reproduced FFNN on ECIF features
and a gradient-boosted-tree ensemble on the same features — so the findings separate
*conformal behavior under shift* from any one architecture.

**All results are summarized in [`docs/results_summary.md`](docs/results_summary.md);
the manuscript is in [`report/`](report/); the figures are in
[`report/figures/`](report/figures/).**

---

## Repository layout

```
src/cap6545/            installable package
  data/                 ECIF featurizer, split loaders, structure index, BDB/peptides
  models/               ffnn.py (FFNN-ECIF), gbt.py (GBT second base model)
  conformal/            split.py (split/normalized), weighted.py, domain.py (density ratios)
  evaluation/           coverage.py (coverage, width, bootstrap CI, Clopper–Pearson)
  training/             config (pydantic), dataset assembly, train loop
scripts/                CLI entry points (see "Reproduce" below)
  slurm/                SLURM submission scripts (HiPerGator)
configs/                YAML run configs (deterministic, Q1 hold-out, smoke)
tests/                  unit + dataset-count integration tests
docs/results_summary.md all Q1/Q2/Q3 + robustness numbers, with reproduce commands
report/                 NAR-styled manuscript (modular LaTeX) + figures
```

## Environment

```bash
module load python/3.11          # HiPerGator; otherwise any Python >= 3.10
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## Data

External datasets are **not** bundled (licensing + size). Links and steps:

| Dataset | Source | Notes |
|---|---|---|
| LP-PDBBind splits | https://github.com/THGLab/LP-PDBBind | leak-free CL1/CL2 split table |
| PDBbind v2020 structures | https://www.pdbbind-plus.org.cn | academic registration required |
| Peptides-Holdout | Zenodo record 8410136 | `python scripts/download_peptides.py` |
| BDB2020+ | in the LP-PDBBind repository | independent shift benchmark |

```bash
git clone https://github.com/THGLab/LP-PDBBind external/LP-PDBBind
python scripts/download_pdbbind.py       # needs PDBBIND_COOKIE in .env (see script header)
python scripts/download_peptides.py
```

**Documented deviation (important).** Structures come from the reprocessed PDBbind
**v2020.R1 "P-L"** package, which drops ~400 deprecated v2020 complexes; 134 fall in
our splits (128 train, 6 test, 0 val). The operational *trainable* counts are
therefore **7,131 / 947 / 2,160** (train/val/test), not the split-label counts
7,259 / 947 / 2,166. This is a deliberate, documented approximation — not a
bit-for-bit reproduction of Rayka & Naghavi (2025). Missing IDs are logged in
`data/raw/pdbbind/missing_from_R1.tsv`.

## Reproduce

Base models and prediction dumps run on GPU/CPU SLURM nodes; the conformal analyses
are CPU-only and read the cached dumps.

```bash
# 1. Features (CPU) -> data/processed/ecif/*.npy
sbatch scripts/slurm/featurize.sh

# 2. Base models
sbatch --array=0-9 scripts/slurm/train_ensemble.sh     # FFNN deep ensemble (GPU)
sbatch --array=0-9 scripts/slurm/train_q1_holdout.sh   # FFNN Q1 hold-out ensemble (GPU)
sbatch scripts/slurm/train_gbt.sh                       # GBT ensemble + dumps (CPU)

# 3. FFNN prediction dumps (GPU)
SPLITS="val test peptides_nc bdb" sbatch scripts/slurm/predict.sh   # adds per-seed 'members'
sbatch scripts/slurm/predict_q1.sh

# 4. Conformal experiments (CPU) — write runs/results/*.json
python scripts/experiment_calibration.py --pred-dir runs/q1_holdout/predictions --repeats 50   # Q1
python scripts/experiment_normalized.py  --cal val --eval test peptides_nc bdb --repeats 200    # Q2
python scripts/experiment_weighted.py    --cal val --eval test peptides_nc bdb --repeats 500    # Q3
#   GBT arm: add --pred-dir runs/gbt/predictions (and runs/gbt/q1_holdout/predictions for Q1)

# 5. Robustness
python scripts/experiment_seed_variance.py --cal val --eval test --repeats 500                  # seed variance
python scripts/experiment_weighted.py --cal val --eval test --alpha 0.1 --repeats 50 \
    --refit-classifier --out runs/results/weighted_refit_valtest.json                           # classifier refit
python scripts/experiment_bdb_binomial.py --cal val --eval bdb --alpha 0.1 0.2                  # exact binomial

# 6. Figures -> report/figures/*.pdf
python scripts/make_figures.py
```

Full per-experiment commands and the exact numbers are in `docs/results_summary.md`.

## Results in brief

- **Q1:** coverage tracks the calibration set's *distribution*, not its size
  (train-holdout < val < oracle), with disjoint CIs, on both models.
- **Q2:** ensemble-std normalization recovers coverage under moderate shift, decays
  under severe shift, never reaching nominal on BDB2020+.
- **Q3:** weighted conformal gives no distinguishable gain under mild shift and,
  under severe shift, "recovers" coverage only via 83–99% infinite-width intervals.

Caveats to keep in mind: BDB2020+ has only n=115 (coverage reported with exact
Clopper–Pearson intervals, point estimates directional only); the Q3 infinite widths
are correct behavior (diverging density ratios), not a bug.

## Tests

```bash
pytest -q          # unit tests (conformal, evaluation, GBT) always run
```

Dataset-count integration tests assert the split-label counts and skip gracefully
when the data is absent (e.g. on a laptop with no structures).

## Report

The manuscript (NAR format, modular LaTeX) is in `report/`:

```bash
cd report && module load texlive/2023 && make   # -> main.pdf
```

Edit the per-section files in `report/sections/`; `make words` tracks the word count.
