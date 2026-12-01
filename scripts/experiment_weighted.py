"""Q3 -- weighted conformal recovery under distribution shift (with bootstrap CIs).

Plain split conformal calibrated on the LP-PDBBind val split undercovers the
shifted test split. This runs weighted split conformal (Tibshirani et al. 2019):
a domain classifier on ECIF features estimates the likelihood ratio between the
calibration and evaluation inputs, and those weights are fed to the weighted
conformal quantile. The table contrasts unweighted vs weighted coverage/width.

Each cell reports a point estimate (full calibration split) plus a confidence
interval from ``--repeats`` calibration bootstraps: the domain classifier is fit
once per eval (fitting a near-separable classifier 100x is prohibitive and adds only
second-order noise), and each repeat resamples the calibration set -- its conformal
scores and the paired density-ratio weights -- feeding them through the (unweighted
and weighted) quantile against the fixed eval split. The interval therefore reflects
the finite-calibration variability conditional on the fitted density-ratio model. The
infinite-width atoms under severe shift are tracked per repeat via ``frac_infinite``,
so the "recovery" is reported honestly.

Reads the per-split prediction dumps (``runs/predictions``) plus the cached ECIF
features (``data/processed/ecif``); CPU only, no GPU needed.

  python scripts/experiment_weighted.py --cal val --eval test peptides_nc bdb --repeats 100
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cap6545.conformal import (
    absolute_residual_scores,
    conformal_quantile,
    domain_density_ratios,
    weighted_conformal_quantile,
)
from cap6545.data.features import select_features
from cap6545.evaluation import bootstrap_summary, empirical_coverage

PRED_DIR = Path("runs/predictions")
CACHE = Path("data/processed/ecif")
RESULTS_DIR = Path("runs/results")
PREDICTORS = ("det", "ens_mean")


def load_pred(split: str, pred_dir: Path = PRED_DIR) -> dict[str, np.ndarray]:
    path = pred_dir / f"{split}.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}; run scripts/predict.py (SLURM) first.")
    return dict(np.load(path, allow_pickle=True))


def load_features(ids: np.ndarray) -> np.ndarray:
    """Selected 790-dim ECIF features for ``ids``, in order, from the cache."""
    vecs = []
    for pdbid in ids:
        path = CACHE / f"{pdbid}.npy"
        if not path.exists():
            raise SystemExit(f"missing cached features {path}; featurize first.")
        vecs.append(np.load(path))
    return select_features(np.stack(vecs))


def width_summary(half: np.ndarray) -> dict[str, float]:
    """Full-width stats tolerant of infinite bands (robust median + inf fraction)."""
    w = 2.0 * half
    finite = w[np.isfinite(w)]
    return {
        "mean_width": float(np.mean(w)),  # inf if any band is infinite
        "median_width": float(np.median(w)),
        "finite_mean_width": float(np.mean(finite)) if finite.size else float("inf"),
        "frac_infinite": float(np.mean(~np.isfinite(w))),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cal", default="val")
    parser.add_argument("--eval", nargs="+", default=["test"])
    parser.add_argument("--alpha", nargs="+", type=float, default=[0.1, 0.2])
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--refit-classifier",
        action="store_true",
        help="refit the domain classifier inside every bootstrap repeat, so the CI "
        "also captures density-ratio-fitting variance (slower; use a smaller "
        "--repeats, and typically only on the mild val->test cell).",
    )
    parser.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "weighted_conformal.json")
    args = parser.parse_args()

    cal = load_pred(args.cal, args.pred_dir)
    x_cal = load_features(cal["ids"])
    n_cal = cal["y"].size
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    rows = []
    header = (
        f"{'predictor':10} {'eval':10} {'method':10} {'alpha':>5} {'target':>7} "
        f"{'cov(point)':>10} {'cov 95% CI':>18} {'med_w':>7} {'f_inf':>6}"
    )
    boot_idx = [rng.integers(0, n_cal, size=n_cal) for _ in range(args.repeats)]
    # When refitting per repeat, each bootstrap gets its own classifier seed so the
    # density-ratio model actually varies; cache the refits so all predictor/alpha
    # cells of one eval share them (the classifier does not depend on y or alpha).
    refit_cache: dict[int, object] = {}

    def ratios_for(bs: np.ndarray, j: int, x_ev: np.ndarray):
        """(cal_weights aligned to bs rows, test_weights) for repeat ``j``."""
        if not args.refit_classifier:
            return ratios.cal_weights[bs], ratios.test_weights
        if j not in refit_cache:
            refit_cache[j] = domain_density_ratios(x_cal[bs], x_ev, seed=args.seed + 1 + j)
        r = refit_cache[j]
        return r.cal_weights, r.test_weights

    for eval_name in args.eval:
        ev = load_pred(eval_name, args.pred_dir)
        x_ev = load_features(ev["ids"])
        # Point-estimate classifier is always fit once on the full calibration split.
        ratios = domain_density_ratios(x_cal, x_ev, seed=args.seed)
        refit_cache.clear()
        print(
            f"\n== cal={args.cal} eval={eval_name}  domain-classifier AUC={ratios.auc:.3f}"
            f"  repeats={args.repeats}  refit_classifier={args.refit_classifier} =="
        )
        print(header)
        print("-" * len(header))
        for predictor in PREDICTORS:
            for alpha in args.alpha:
                # --- point estimate on the full calibration split ---
                scores0 = absolute_residual_scores(cal["y"], cal[predictor])
                half0 = {
                    "unweighted": np.full(ev["y"].size, conformal_quantile(scores0, alpha)),
                    "weighted": weighted_conformal_quantile(
                        scores0, ratios.cal_weights, ratios.test_weights, alpha
                    ),
                }
                # --- calibration bootstrap (density-ratio model held at its point fit) ---
                boot_cov = {m: [] for m in half0}
                boot_medw = {m: [] for m in half0}
                boot_finf = {m: [] for m in half0}
                for j, bs in enumerate(boot_idx):
                    scores = absolute_residual_scores(cal["y"][bs], cal[predictor][bs])
                    cal_w, test_w = ratios_for(bs, j, x_ev)
                    halves = {
                        "unweighted": np.full(ev["y"].size, conformal_quantile(scores, alpha)),
                        "weighted": weighted_conformal_quantile(
                            scores, cal_w, test_w, alpha
                        ),
                    }
                    for method, half in halves.items():
                        lo, hi = ev[predictor] - half, ev[predictor] + half
                        boot_cov[method].append(empirical_coverage(ev["y"], lo, hi))
                        ws = width_summary(half)
                        boot_medw[method].append(ws["median_width"])
                        boot_finf[method].append(ws["frac_infinite"])

                for method, half in half0.items():
                    lo, hi = ev[predictor] - half, ev[predictor] + half
                    cov = empirical_coverage(ev["y"], lo, hi)
                    ws = width_summary(half)
                    cov_ci = bootstrap_summary(boot_cov[method])
                    medw_ci = bootstrap_summary(boot_medw[method])
                    finf_ci = bootstrap_summary(boot_finf[method])
                    print(
                        f"{predictor:10} {eval_name:10} {method:10} {alpha:5.2f} "
                        f"{1 - alpha:7.2f} {cov:10.4f} "
                        f"[{cov_ci['ci_lo']:6.4f}, {cov_ci['ci_hi']:6.4f}] "
                        f"{ws['median_width']:7.3f} {ws['frac_infinite']:6.2f}"
                    )
                    rows.append(
                        {
                            "predictor": predictor,
                            "cal": args.cal,
                            "eval": eval_name,
                            "method": method,
                            "alpha": alpha,
                            "target_coverage": 1 - alpha,
                            "empirical_coverage": cov,
                            "domain_auc": ratios.auc,
                            "n": int(ev["y"].size),
                            "repeats": args.repeats,
                            "refit_classifier": args.refit_classifier,
                            **ws,
                            "coverage_boot_mean": cov_ci["mean"],
                            "coverage_boot_std": cov_ci["std"],
                            "coverage_ci_lo": cov_ci["ci_lo"],
                            "coverage_ci_hi": cov_ci["ci_hi"],
                            "median_width_boot_mean": medw_ci["mean"],
                            "median_width_ci_lo": medw_ci["ci_lo"],
                            "median_width_ci_hi": medw_ci["ci_hi"],
                            "frac_infinite_boot_mean": finf_ci["mean"],
                            "frac_infinite_ci_lo": finf_ci["ci_lo"],
                            "frac_infinite_ci_hi": finf_ci["ci_hi"],
                        }
                    )

    args.out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
