"""BDB2020+ coverage with exact (Clopper--Pearson) binomial intervals (caveat #4).

BDB2020+ has only n=115 points, so an empirical coverage at target 0.90 is a coarse
measurement and the calibration bootstrap says nothing about that eval-side
uncertainty. This reports, for the plain and ensemble-std-normalized split-conformal
bands calibrated on val, the BDB coverage together with its exact binomial interval,
so BDB is quoted as a directional result with honest bounds -- never a hard point.

  python scripts/experiment_bdb_binomial.py --cal val --eval bdb --alpha 0.1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cap6545.conformal import SplitConformal
from cap6545.evaluation import coverage_with_exact_ci

PRED_DIR = Path("runs/predictions")
RESULTS_DIR = Path("runs/results")


def load(pred_dir: Path, split: str) -> dict[str, np.ndarray]:
    path = pred_dir / f"{split}.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}; run scripts/predict.py (SLURM) first.")
    return dict(np.load(path, allow_pickle=True))


def positive_scale(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    floor = max(1e-6, 1e-3 * float(np.median(v[v > 0])) if np.any(v > 0) else 1e-6)
    return np.maximum(v, floor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cal", default="val")
    parser.add_argument("--eval", default="bdb")
    parser.add_argument("--alpha", nargs="+", type=float, default=[0.1, 0.2])
    parser.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "bdb_binomial.json")
    args = parser.parse_args()

    cal = load(args.pred_dir, args.cal)
    ev = load(args.pred_dir, args.eval)
    variants = [("ens_plain", "ens_mean", None), ("ens_norm", "ens_mean", "ens_std")]

    rows = []
    print(f"cal={args.cal} eval={args.eval} (n={ev['y'].size})  exact binomial 95% CI")
    print(f"{'variant':10} {'alpha':>5} {'target':>7} {'coverage':>9} {'covered/n':>10} "
          f"{'exact 95% CI':>18}")
    print("-" * 64)
    for label, pred_key, scale_key in variants:
        if scale_key is not None and scale_key not in cal:
            continue
        sc_cal = positive_scale(cal[scale_key]) if scale_key else None
        sc_ev = positive_scale(ev[scale_key]) if scale_key else None
        for alpha in args.alpha:
            band = SplitConformal.calibrate(
                cal["y"], cal[pred_key], alpha=alpha, scale_cal=sc_cal
            )
            lo, hi = band.intervals(ev[pred_key], scale=sc_ev)
            res = coverage_with_exact_ci(ev["y"], lo, hi)
            print(f"{label:10} {alpha:5.2f} {1 - alpha:7.2f} {res['coverage']:9.4f} "
                  f"{res['covered']:>5}/{res['n']:<4} "
                  f"[{res['exact_ci_lo']:6.4f}, {res['exact_ci_hi']:6.4f}]")
            rows.append({"variant": label, "cal": args.cal, "eval": args.eval,
                         "alpha": alpha, "target_coverage": 1 - alpha, **res})

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
