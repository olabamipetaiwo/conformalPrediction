"""Seed / ensemble-composition variance of conformal coverage (caveat #2).

The Q1/Q2/Q3 bootstraps resample only the *calibration set*, so their CIs capture
finite-calibration sampling but hold the trained ensemble fixed. This quantifies the
variance that bootstrap omits -- the one that comes from *which models* you trained --
using the per-member predictions dumped by ``scripts/predict.py`` (``members`` array):

  single-seed arm     -- calibrate and evaluate with each individual member as the
                         point predictor; the spread across the 10 seeds shows how
                         much coverage wobbles if you used one model, not the ensemble.
  membership bootstrap -- resample the 10 members with replacement, rebuild the
                         ensemble mean, recalibrate on the (fixed) calibration split,
                         and recompute test coverage; its CI isolates ensemble-
                         composition variance.
  combined bootstrap   -- resample members AND calibration rows together: a CI that
                         folds training variance into the finite-calibration one.

Compare the calibration-only CI (from ``experiment_normalized``, ens_plain) against
these to show seed variance is second-order (or to size it honestly if it is not).

  python scripts/experiment_seed_variance.py --cal val --eval test --repeats 500
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cap6545.conformal import SplitConformal
from cap6545.evaluation import bootstrap_summary, empirical_coverage

PRED_DIR = Path("runs/predictions")
RESULTS_DIR = Path("runs/results")


def load(pred_dir: Path, split: str) -> dict[str, np.ndarray]:
    path = pred_dir / f"{split}.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}; run scripts/predict.py (SLURM) first.")
    d = dict(np.load(path, allow_pickle=True))
    if "members" not in d:
        raise SystemExit(
            f"{path} has no per-member 'members' array; re-run scripts/predict.py "
            "with the updated dumper."
        )
    return d


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cal", default="val")
    parser.add_argument("--eval", default="test")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "seed_variance.json")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    cal = load(args.pred_dir, args.cal)
    ev = load(args.pred_dir, args.eval)
    alpha = args.alpha
    cal_m, ev_m = cal["members"], ev["members"]  # (n_seeds, n_cal/n_eval)
    n_seeds = cal_m.shape[0]
    n_cal = cal["y"].size
    rng = np.random.default_rng(args.seed)

    # --- reference: the full deep-ensemble mean, calibration held fixed ---
    sc = SplitConformal.calibrate(cal["y"], cal["ens_mean"], alpha=alpha)
    lo, hi = sc.intervals(ev["ens_mean"])
    ens_cov = empirical_coverage(ev["y"], lo, hi)

    # --- single-seed arm: each member as its own point predictor ---
    per_seed_cov = []
    for s in range(n_seeds):
        sc_s = SplitConformal.calibrate(cal["y"], cal_m[s], alpha=alpha)
        lo, hi = sc_s.intervals(ev_m[s])
        per_seed_cov.append(empirical_coverage(ev["y"], lo, hi))
    per_seed_cov = np.array(per_seed_cov)

    # --- membership bootstrap: resample members, rebuild ensemble, fixed calibration ---
    memb_cov = []
    for _ in range(args.repeats):
        pick = rng.integers(0, n_seeds, size=n_seeds)
        cal_mean = cal_m[pick].mean(axis=0)
        ev_mean = ev_m[pick].mean(axis=0)
        sc_b = SplitConformal.calibrate(cal["y"], cal_mean, alpha=alpha)
        lo, hi = sc_b.intervals(ev_mean)
        memb_cov.append(empirical_coverage(ev["y"], lo, hi))

    # --- combined bootstrap: resample members AND calibration rows ---
    comb_cov = []
    for _ in range(args.repeats):
        pick = rng.integers(0, n_seeds, size=n_seeds)
        bs = rng.integers(0, n_cal, size=n_cal)
        cal_mean = cal_m[pick].mean(axis=0)
        ev_mean = ev_m[pick].mean(axis=0)
        sc_c = SplitConformal.calibrate(cal["y"][bs], cal_mean[bs], alpha=alpha)
        lo, hi = sc_c.intervals(ev_mean)
        comb_cov.append(empirical_coverage(ev["y"], lo, hi))

    memb = bootstrap_summary(memb_cov)
    comb = bootstrap_summary(comb_cov)
    summary = {
        "cal": args.cal,
        "eval": args.eval,
        "alpha": alpha,
        "target_coverage": 1 - alpha,
        "n_seeds": int(n_seeds),
        "repeats": args.repeats,
        "ensemble_coverage": ens_cov,
        "single_seed_coverage_min": float(per_seed_cov.min()),
        "single_seed_coverage_max": float(per_seed_cov.max()),
        "single_seed_coverage_mean": float(per_seed_cov.mean()),
        "single_seed_coverage_std": float(per_seed_cov.std(ddof=1)),
        "membership_ci_lo": memb["ci_lo"],
        "membership_ci_hi": memb["ci_hi"],
        "membership_std": memb["std"],
        "combined_ci_lo": comb["ci_lo"],
        "combined_ci_hi": comb["ci_hi"],
        "combined_std": comb["std"],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2))

    print(f"cal={args.cal} eval={args.eval} target={1 - alpha:.2f} seeds={n_seeds}")
    print(f"  deep-ensemble coverage (fixed)      : {ens_cov:.4f}")
    print(f"  single-seed coverage  [min, max]    : "
          f"[{per_seed_cov.min():.4f}, {per_seed_cov.max():.4f}]  "
          f"(std {per_seed_cov.std(ddof=1):.4f})")
    print(f"  membership-bootstrap 95% CI         : "
          f"[{memb['ci_lo']:.4f}, {memb['ci_hi']:.4f}]  (std {memb['std']:.4f})")
    print(f"  combined (member+calib) 95% CI      : "
          f"[{comb['ci_lo']:.4f}, {comb['ci_hi']:.4f}]  (std {comb['std']:.4f})")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
