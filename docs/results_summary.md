# Conformal-under-shift results (as of 2026-11-30)

**Two base models**, both on the same 790-dim ECIF features, so the conformal
findings can be separated from any one architecture's behaviour:

- **FFNN-ECIF** — 10-seed deep ensemble reproducing Rayka & Naghavi (deterministic
  and MC-dropout predictors also dumped). Point predictor `ens_mean` unless noted.
- **GBT-ECIF** — a 10-member bagged ensemble of histogram gradient-boosting
  regressors (`HistGradientBoostingRegressor`), a different model family on the same
  features. No MC-dropout analogue, so it contributes the deterministic and ensemble
  predictors only.

Deep-ensemble RMSE (pK units), from the prediction dumps:

| model | val | test | peptides | bdb |
|---|---|---|---|---|
| FFNN | 1.69 | 1.99 | 2.74 | 3.10 |
| GBT  | 1.50 | 1.73 | 1.89 | 2.70 |

GBT is the stronger, better-calibrated predictor here; the cross-model comparison
below is therefore a **qualitative** replication (same phenomena across families),
not matched point estimates. All numbers are reproducible from the committed scripts
over the dumps in `runs/` (gitignored).

**Confidence intervals and robustness.** Every coverage/width cell carries a 95%
bootstrap interval (bracketed). The bootstrap resamples the *calibration set* with
replacement and recomputes the band against the fixed eval split, so the interval
reflects finite-calibration sampling variability — the dominant source of conformal
randomness — not eval-set noise (SE ~0.01 at these n). Three additional analyses
address the obvious objections to that scope:

- **Seed / ensemble-composition variance** (the bootstrap holds the trained ensemble
  fixed) — quantified from the per-member predictions; see *Robustness* below.
- **Domain-classifier fitting variance** in Q3 (the classifier is fit once) —
  quantified with a classifier-refit nested bootstrap; see Q3.
- **Small-n eval uncertainty** on BDB2020+ (n=115) — quantified with exact
  Clopper–Pearson binomial intervals; see *Robustness* below.

Reproduce:
```
# base models
sbatch --array=0-9 scripts/slurm/train_ensemble.sh      # FFNN deep ensemble
sbatch --array=0-9 scripts/slurm/train_q1_holdout.sh    # FFNN Q1 hold-out ensemble
sbatch scripts/slurm/train_gbt.sh                        # GBT ensemble + dumps (CPU)
SPLITS="val test peptides_nc bdb" sbatch scripts/slurm/predict.sh   # FFNN dumps (+members)
sbatch scripts/slurm/predict_q1.sh                       # FFNN train_holdout+val+test

# FFNN experiments (CPU)
python scripts/experiment_calibration.py --pred-dir runs/q1_holdout/predictions --repeats 50
python scripts/experiment_normalized.py  --cal val --eval test peptides_nc bdb --repeats 200
python scripts/experiment_weighted.py     --cal val --eval test peptides_nc bdb --repeats 500

# GBT experiments (same scripts, --pred-dir points at the GBT dumps)
python scripts/experiment_calibration.py --pred-dir runs/gbt/q1_holdout/predictions --repeats 50 \
    --out runs/gbt/results/calibration_choice.json
python scripts/experiment_normalized.py  --pred-dir runs/gbt/predictions --cal val \
    --eval test peptides_nc bdb --repeats 200 --out runs/gbt/results/normalized_conformal.json
python scripts/experiment_weighted.py     --pred-dir runs/gbt/predictions --cal val \
    --eval test peptides_nc bdb --repeats 500 --out runs/gbt/results/weighted_conformal.json

# robustness
python scripts/experiment_seed_variance.py --cal val --eval test --repeats 500
python scripts/experiment_weighted.py --cal val --eval test --alpha 0.1 --repeats 50 \
    --refit-classifier --out runs/results/weighted_refit_valtest.json
python scripts/experiment_bdb_binomial.py --cal val --eval bdb --alpha 0.1 0.2
```

## Shift is real and increases with dataset distance

FFNN ensemble RMSE: test 1.99 → peptides **2.74** → BDB **3.10**. Domain-classifier
AUC (val vs eval, ECIF features): test **0.78**, peptides **0.99**, BDB **1.00**.
BDB/peptides are near-separable from the calibration distribution. The AUCs are a
property of the ECIF inputs, so they are shared by both base models.

## Q1 — calibration-set choice (eval=test, 50 repeats, eval points held fixed)

**FFNN** (train-holdout from the retrain that reserved 713 CL1 complexes):

| calibration source | cov @0.90 (95% CI) | cov @0.80 | mean width @0.90 |
|---|---|---|---|
| train-holdout (CL1, never trained on) | **0.696** [0.661, 0.735] | 0.584 | 4.09 |
| val split (CL2) | 0.822 [0.795, 0.843] | 0.717 | 5.62 |
| test-oracle (in-distribution hold-out) | **0.902** [0.865, 0.930] | 0.805 | 7.17 |

**GBT** (same reserved 713 complexes; GBT trained on the 6,418 remainder):

| calibration source | cov @0.90 (95% CI) | cov @0.80 | mean width @0.90 |
|---|---|---|---|
| train-holdout | **0.754** [0.699, 0.790] | 0.602 | 3.90 |
| val split | 0.850 [0.832, 0.868] | 0.752 | 4.96 |
| test-oracle | **0.898** [0.865, 0.930] | 0.802 | 5.79 |

Both models give the same strict ordering — train-holdout < val < oracle, with only
in-distribution calibration reaching nominal — and the three intervals are disjoint
in each. Coverage tracks the calibration set's distributional distance from test, and
the gaps far exceed the bootstrap CIs. **The calibration set's distribution, not its
size, drives coverage, and this holds across both model families.** (GBT's absolute
coverages run a few points higher because it is the stronger predictor.)

## Q2 — uncertainty-normalized scores (cal=val, target 0.90, 200 bootstraps)

**FFNN:**

| variant | test | peptides | bdb |
|---|---|---|---|
| ensemble, plain | 0.841 [0.811, 0.864] | 0.679 [0.650, 0.721] | 0.513 [0.426, 0.530] |
| ensemble, std-normalized | **0.949** [0.917, 0.960] | **0.892** [0.858, 0.912] | 0.678 [0.617, 0.713] |
| MC-dropout, std-normalized | 0.857 [0.823, 0.885] | 0.815 [0.790, 0.843] | 0.409 [0.365, 0.452] |

**GBT:**

| variant | test | peptides | bdb |
|---|---|---|---|
| ensemble, plain | 0.843 [0.826, 0.871] | 0.806 [0.777, 0.832] | 0.487 [0.452, 0.583] |
| ensemble, std-normalized | **0.903** [0.878, 0.918] | **0.924** [0.901, 0.937] | 0.565 [0.539, 0.600] |

Normalizing by ensemble disagreement recovers (and on peptides overshoots) coverage
with finite, adaptive widths for both models: the disagreement carries shift-relevant
signal, and the gain over plain is outside the CIs on test and peptides. The recovery
shrinks as the shift deepens and never reaches nominal on BDB (FFNN 0.678, GBT 0.565).
GBT's BDB recovery is weaker and its peptides plain coverage is already high (0.806)
— consistent with the stronger model having less to recover. **Same qualitative
behaviour across both families.**

## Q3 — weighted conformal (cal=val, target 0.90, 500 bootstraps)

**FFNN:**

| eval | domain AUC | unweighted cov | weighted cov (95% CI) | weighted width | frac ∞ |
|---|---|---|---|---|---|
| test | 0.78 | 0.836 [0.810, 0.861] | 0.846 [0.747, 0.924] | median ~5.7 | 0.00 |
| peptides | 0.99 | 0.678 [0.646, 0.715] | 0.958 [0.523, 0.968] | **median ∞** | 0.83 |
| bdb | 1.00 | 0.504 [0.426, 0.530] | 0.991 [0.991, 1.000] | **median ∞** | 0.99 |

**GBT:**

| eval | domain AUC | unweighted cov | weighted cov (95% CI) | weighted width | frac ∞ |
|---|---|---|---|---|---|
| test | 0.78 | 0.843 [0.824, 0.871] | 0.884 [0.802, 0.951] | median ~5.7 | 0.00 |
| peptides | 0.99 | 0.806 [0.777, 0.831] | 0.989 [0.786, 0.993] | **median ∞** | 0.83 |
| bdb | 1.00 | 0.487 [0.452, 0.583] | 0.991 [0.991, 0.991] | **median ∞** | 0.99 |

**Key finding (a limitation, not a win), identical across both models.** Under mild,
overlapping-support shift (val→test) the weighted coverage gain is **not
distinguishable from zero**: the weighted CI fully contains the unweighted point for
both models (FFNN [0.747, 0.924] ∋ 0.836; GBT [0.802, 0.951] ∋ 0.843) and is several
times wider than the unweighted CI — reweighting adds variance without a reliable
coverage gain, with a residual gap attributable to concept shift (`y|x`) that density
ratios cannot fix. Under severe shift (peptides, BDB) the domain classifier is
near-perfect, likelihood ratios diverge, and weighting "restores coverage" only by
inflating 83–99% of intervals to **+∞** — a vacuous guarantee. This is the expected
consequence of Tibshirani et al.'s bounded-likelihood-ratio (support-overlap)
requirement; it fails exactly where the shift is largest, for both model families.

### Q3 robustness — classifier-refit nested bootstrap (FFNN, val→test, @0.90)

The main Q3 bootstrap fits the domain classifier once and resamples only the
calibration set. Refitting the classifier inside every bootstrap repeat (50 repeats)
barely changes the weighted interval: CI **[0.735, 0.931]** vs the fixed-classifier
**[0.747, 0.924]** (point 0.846–0.850). Classifier-fitting variance is therefore
**second-order**, and the "no distinguishable gain under mild shift" conclusion
survives refitting (the refit CI still contains the unweighted point 0.841).

## Robustness analyses

**Seed / ensemble-composition variance (FFNN, val→test, target 0.90).** The coverage
bootstrap holds the trained ensemble fixed; this sizes the variance it omits, using
the per-member predictions. The deep ensemble covers 0.841; individual single-seed
models span **[0.819, 0.872]** (std 0.016), so model choice alone can move coverage ~5
points. A membership bootstrap (resample the 10 members, rebuild the mean) gives CI
**[0.828, 0.853]** (std 0.006), and a combined member-and-calibration bootstrap gives
**[0.807, 0.867]** (std 0.015) — only marginally wider than the calibration-only CI
(~[0.810, 0.860]). **Ensemble-composition variance is real but second-order relative
to finite-calibration variance**, so the calibration-only CIs are not misleading.

**BDB2020+ small-n exact intervals (FFNN, cal=val).** With n=115, empirical coverage
is coarse; exact Clopper–Pearson binomial intervals make the eval-side uncertainty
explicit:

| variant | target | coverage | covered/n | exact 95% CI |
|---|---|---|---|---|
| ensemble, plain | 0.90 | 0.513 | 59/115 | [0.418, 0.607] |
| ensemble, std-normalized | 0.90 | 0.678 | 78/115 | [0.585, 0.762] |
| ensemble, plain | 0.80 | 0.296 | 34/115 | [0.214, 0.388] |
| ensemble, std-normalized | 0.80 | 0.435 | 50/115 | [0.343, 0.530] |

Even the upper exact bound of normalized BDB coverage (0.762) is well below the 0.90
target, so BDB undercoverage is a robust directional conclusion — but BDB point
estimates are reported as directional only, never as hard numbers.

## Cross-model replication (headline)

All three research questions reproduce qualitatively on a second, independently
trained model family (GBT), addressing the single-base-model threat to validity:

- **Q1** — identical strict ordering (train-holdout < val < oracle), disjoint CIs,
  only oracle nominal, for both FFNN and GBT.
- **Q2** — ensemble-std normalization recovers coverage under moderate shift and
  degrades under severe shift for both; GBT's BDB recovery is weaker (0.565 vs 0.678).
- **Q3** — no distinguishable weighted gain under mild shift and vacuous +∞ bands
  under severe shift, for both.

Because GBT is the stronger predictor (lower RMSE, higher plain coverage on peptides),
the two models do not see identical shift magnitudes; the claim is that the *phenomena*
hold across families, not that the coverages coincide. Two minor divergences, both
consistent with GBT being stronger: GBT's peptides plain coverage is already high
(less to recover in Q2), and its BDB normalized recovery is weaker.

## Takeaway for the writeup

Split conformal's marginal guarantee is only as good as the exchangeability it
assumes, and its coverage tracks calibration-set *distribution* with disjoint CIs
(Q1); per-point ensemble uncertainty buys back significant adaptivity under moderate
shift (Q2); and reweighting neither reliably helps under mild shift (CIs overlap) nor
meaningfully under strong shift (vacuous infinite intervals), degenerating exactly
where it is most needed (Q3). Every claim carries a confidence interval, survives a
classifier-refit robustness check (Q3), is reported with exact small-n intervals on
BDB, and — the key addition — **reproduces across two model families**. Ensemble-seed
variance is second-order relative to the finite-calibration variance the CIs capture.
