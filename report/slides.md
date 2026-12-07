Slide 1 — Title

Does Conformal Coverage Survive Distribution Shift in Binding-Affinity Models?
Taiwo Olabamipe · CAP 6545 · Fall 2026 · Dr. Haiyan Hu

Speaker notes (~10s): "My project asks whether conformal prediction's coverage guarantee holds up when the test data drifts away from training — in the setting of structure-based protein–ligand binding-affinity prediction."

---

QUESTION 1 — Problem & what I did (≈2 min, 2 pts)

Slide 2 — The problem

- Models predict binding affinity (pK), but a point prediction gives no honest error bar.
- Split conformal wraps any regressor in prediction intervals with a finite-sample 90% coverage guarantee — but only under exchangeability (calibration and test drawn from the same distribution).
- Real deployment violates this: new chemotypes, peptides, newer complexes — distribution shift breaks the assumption.
- Question: does the coverage guarantee survive the shift, and can we repair it when it doesn't?

Speaker notes (~45s): "Conformal prediction is attractive because it's model-agnostic and has a distribution-free guarantee: for a 90% target, 90% of true values fall in the interval. The catch is that guarantee assumes calibration and test data are exchangeable — essentially from the same distribution. In drug discovery that's exactly what fails: you calibrate on one chemical space and deploy on another. So the question is whether coverage degrades under realistic shift, and whether two standard fixes actually recover it."

Slide 3 — What I did

- Base models (×2, same 790-dim ECIF features): a reproduced FFNN (10-seed deep ensemble; MC-dropout also dumped) and a gradient-boosted-tree ensemble — so findings aren't tied to one architecture.
- A shift ladder of 5 datasets: CL1 train (7,131) → CL2 val (947) → CL2 test (2,160) → Peptides-Holdout (2,498) → BDB2020+ (115). Leak-free LP-PDBBind splits.
- Three research questions / conformal methods:
  - Q1 — does the calibration set choice change coverage under shift?
  - Q2 — do uncertainty-normalized scores restore coverage?
  - Q3 — does weighted (density-ratio) conformal recover it?
- Every number carries a 95% bootstrap CI; small-n BDB uses exact Clopper–Pearson.

Speaker notes (~60s): "I built two independent base models on the same features — an FFNN deep ensemble reproducing Rayka & Naghavi, and a gradient-boosted-tree ensemble — so I can separate conformal behavior from any one architecture. I evaluate on a ladder of datasets with increasing shift, from in-distribution test out to peptides and the BDB2020+ benchmark. Then I test three things: whether the calibration set matters, whether normalizing by per-point uncertainty helps, and whether density-ratio reweighting — the textbook fix for covariate shift — actually works. Everything is reported with bootstrap confidence intervals so the comparisons are honest."

---

QUESTION 2 — Results (≈4 min, 4 pts)

Slide 4 — The shift is real, and it grows

┌──────────────────────────────────────┬──────┬──────────┬──────────┐
│                                      │ test │ peptides │ BDB2020+ │
├──────────────────────────────────────┼──────┼──────────┼──────────┤
│ FFNN RMSE (pK)                       │ 1.99 │ 2.74     │ 3.10     │
├──────────────────────────────────────┼──────┼──────────┼──────────┤
│ Domain-classifier AUC (val vs. eval) │ 0.78 │ 0.99     │ 1.00     │
└──────────────────────────────────────┴──────┴──────────┴──────────┘

- Error climbs down the ladder; the domain classifier shows peptides/BDB are near-separable from the calibration distribution.
- AUC is a property of the ECIF inputs → shared by both models.

Speaker notes (~40s): "First, confirming the shift is real. RMSE rises from 2.0 on test to 3.1 on BDB. And a domain classifier trained to tell calibration from eval data gets AUC 0.99 on peptides and 1.00 on BDB — meaning those distributions barely overlap the calibration set. That near-separability matters a lot for Q3. This is a property of the inputs, so both base models face the same shift."

Slide 5 — Q1: Coverage tracks the calibration distribution, not its size

Target = 0.90. FFNN, eval = test:

┌────────────────────────┬─────────────────────────┬────────────┐
│   Calibration source   │ Coverage @0.90 (95% CI) │ Mean width │
├────────────────────────┼─────────────────────────┼────────────┤
│ Train-holdout (CL1)    │ 0.696 [0.661, 0.735]    │ 4.09       │
├────────────────────────┼─────────────────────────┼────────────┤
│ Val split (CL2)        │ 0.822 [0.795, 0.843]    │ 5.62       │
├────────────────────────┼─────────────────────────┼────────────┤
│ Test-oracle (in-dist.) │ 0.902 [0.865, 0.930]    │ 7.17       │
└────────────────────────┴─────────────────────────┴────────────┘

- Strict ordering train-holdout < val < oracle, disjoint CIs — only in-distribution calibration hits nominal.
- Same ordering on GBT (0.754 / 0.850 / 0.898).

Speaker notes (~55s): "Q1: where you calibrate matters more than how much data you have. Even though the train-holdout is the largest calibration set, it gives the worst coverage — 0.70 — because it's distributionally farthest from the shifted test points. Validation does better, and only a true in-distribution hold-out reaches the 0.90 target. The confidence intervals are disjoint, so this isn't noise, and the exact same ordering shows up on the gradient-boosted model. Takeaway: coverage tracks the calibration set's distribution, not its size."

Slide 6 — Q2: Uncertainty normalization buys back coverage — until it doesn't

Coverage @0.90, cal = val, FFNN:

┌──────────────────────────┬───────┬──────────┬───────┐
│         Variant          │ test  │ peptides │  BDB  │
├──────────────────────────┼───────┼──────────┼───────┤
│ Ensemble, plain          │ 0.841 │ 0.679    │ 0.513 │
├──────────────────────────┼───────┼──────────┼───────┤
│ Ensemble, std-normalized │ 0.949 │ 0.892    │ 0.678 │
└──────────────────────────┴───────┴──────────┴───────┘

- Normalizing the score by ensemble disagreement recovers (even overshoots) coverage under moderate shift — gain is outside the CIs on test & peptides, with finite, adaptive widths.
- Decays with deeper shift; never reaches nominal on BDB. Same pattern on GBT.

Speaker notes (~60s): "Q2 is the one method that genuinely helps. If I rescale the conformal score by how much the ensemble members disagree at each point, coverage on test jumps from 0.84 to 0.95, and on peptides from 0.68 to 0.89 — and crucially the intervals stay finite and adapt per point. The ensemble's disagreement carries real shift-relevant signal. But the recovery shrinks as shift deepens: on BDB it only reaches 0.68, still well short of 0.90. The same qualitative behavior holds on the GBT model. So uncertainty normalization is a partial, moderate-shift fix."

Slide 7 — Q3: Weighted conformal "recovers" coverage vacuously

Coverage @0.90, cal = val, FFNN:

┌──────────┬──────┬────────────┬──────────────────────┬──────────────┬────────┐
│   eval   │ AUC  │ unweighted │    weighted (CI)     │ median width │ frac ∞ │
├──────────┼──────┼────────────┼──────────────────────┼──────────────┼────────┤
│ test     │ 0.78 │ 0.841      │ 0.850 [0.747, 0.924] │ ~5.7         │ 0.00   │
├──────────┼──────┼────────────┼──────────────────────┼──────────────┼────────┤
│ peptides │ 0.99 │ 0.679      │ 0.960                │ ∞            │ 0.83   │
├──────────┼──────┼────────────┼──────────────────────┼──────────────┼────────┤
│ BDB      │ 1.00 │ 0.513      │ 0.991                │ ∞            │ 0.99   │
└──────────┴──────┴────────────┴──────────────────────┴──────────────┴────────┘

- Mild shift (test): weighted CI contains the unweighted point → no distinguishable gain, just added variance.
- Severe shift: density ratios diverge → coverage "restored" only by inflating 83–99% of intervals to +∞ — a vacuous guarantee. Same on GBT.

Speaker notes (~60s): "Q3 is the negative result, and it's the important one. Density-ratio reweighting is the standard theoretical fix for covariate shift. Under mild shift — val to test — it gives no distinguishable improvement: its confidence interval fully contains the unweighted estimate and is several times wider, so you're just adding variance. Under severe shift it looks like it restores coverage to 0.96 or 0.99 — but only because 83 to 99 percent of the intervals become infinitely wide. That's a vacuous guarantee. This is exactly Tibshirani's bounded-likelihood-ratio condition failing: reweighting breaks down precisely where the shift is largest. Both models show it."

Slide 8 — Robustness & cross-model replication

- Cross-model: all three findings reproduce qualitatively on the independently trained GBT ensemble — not tied to one architecture.
- Classifier-refit nested bootstrap (Q3): CI [0.735, 0.931] vs. [0.747, 0.924] — fitting variance is second-order.
- Seed variance: single-seed models span [0.819, 0.872] (std 0.016) — real but smaller than finite-calibration variance.
- BDB small-n: exact Clopper–Pearson; even the upper bound of normalized BDB coverage (0.762) is below 0.90 → undercoverage is robust.

Speaker notes (~45s): "I stress-tested the conclusions. Everything reproduces on the second model family, so it's not an FFNN artifact. In Q3, refitting the domain classifier inside every bootstrap barely moves the interval. Seed choice can shift coverage a few points but less than calibration sampling does. And on the tiny BDB set, exact binomial intervals show that even the optimistic upper bound is below target — so BDB undercoverage is a solid directional conclusion, not a sampling fluke."

---

QUESTION 3 — Remaining work & plan (≈1 min, 1 pt)

Slide 9 — What remains & plan to finish

- Experiments: complete. Q1/Q2/Q3 + robustness done on both base models; all numbers frozen in results_summary.md.
- Remaining — writeup only:
  a. Finish the NAR-format manuscript (report/sections/) — Results & Discussion prose around the frozen tables/figures.
  b. Finalize the figures (make_figures.py → report/figures/).
  c. Final proofread + tag the submission commit; submit by Dec 8, 3:00 PM.
- Explicitly out of scope (per proposal cut list): Bayes-by-Backprop and selective-prediction analysis — dropped to protect the Q1/Q3 core.

Speaker notes (~45s): "Where I stand: the experimental work is done — all three questions and the robustness checks are complete on both models, and the numbers are locked. What's left is writing: finishing the manuscript around the results, finalizing the figures, and submitting by the Dec 8 deadline. Two stretch items — Bayesian-by-backprop uncertainty and selective prediction — I deliberately cut to keep the core calibration and weighted-conformal questions rigorous rather than spread thin. The headline: conformal coverage does not survive this shift; uncertainty normalization partially repairs it; and the textbook reweighting fix fails exactly where you need it most."

---

A note on content accuracy: I presented the FFNN numbers on the results slides to keep them readable in 7 minutes, with GBT as "same pattern" confirmation. If you'd rather lead with GBT (it's the stronger model) or show both side-by-side, say so. I also did not claim Bayes-by-Backprop anywhere, since it's not in the results and was on the cut list — flag if that's wrong.