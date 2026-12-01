"""Q2 -- uncertainty-normalized conformal scores (with bootstrap confidence intervals).

Plain split conformal gives every test point the same band width. Normalizing the
nonconformity score by a per-point uncertainty (ensemble disagreement or MC-dropout
spread) lets the band widen where the model is unsure and tighten where it is
confident -- same marginal coverage, but adaptive width. This contrasts plain vs
ensemble-std-normalized vs MC-dropout-std-normalized bands, calibrating on val.

Each cell reports a point estimate (calibrate on the full val split) plus a
confidence interval from ``--repeats`` calibration bootstraps: each repeat resamples
the calibration set with replacement, recalibrates, and re-scores the *full* eval
split, so the interval reflects how much the coverage/width depend on the particular
finite calibration draw -- the method's sampling variability, not eval-set noise.

Reads the per-split prediction dumps (``runs/predictions``); CPU only.

  python scripts/experiment_normalized.py --cal val --eval test peptides_nc bdb --repeats 200
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cap6545.conformal import SplitConformal
from cap6545.evaluation import bootstrap_summary, coverage_report

PRED_DIR = Path("runs/predictions")
RESULTS_DIR = Path("runs/results")

# (label, prediction key, scale key or None for plain)
VARIANTS = (
    ("ens_plain", "ens_mean", None),
    ("ens_norm", "ens_mean", "ens_std"),
    ("mc_plain", "mc_mean", None),
    ("mc_norm", "mc_mean", "mc_std"),
)


def load(split: str, pred_dir: Path = PRED_DIR) -> dict[str, np.ndarray]:
    path = pred_dir / f"{split}.npz"
    if not path.exists():
        raise SystemExit(f"missing {path}; run scripts/predict.py (SLURM) first.")
    return dict(np.load(path, allow_pickle=True))


def positive_scale(values: np.ndarray) -> np.ndarray:
    """Guard a std column against zeros so normalized scores stay finite."""
    v = np.asarray(values, dtype=float)
    floor = max(1e-6, 1e-3 * float(np.median(v[v > 0])) if np.any(v > 0) else 1e-6)
    return np.maximum(v, floor)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cal", default="val")
    parser.add_argument("--eval", nargs="+", default=["test"])
    parser.add_argument("--alpha", nargs="+", type=float, default=[0.1, 0.2])
    parser.add_argument("--repeats", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--pred-dir", type=Path, default=PRED_DIR)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "normalized_conformal.json")
    args = parser.parse_args()

    cal = load(args.cal, args.pred_dir)
    eval_sets = {name: load(name, args.pred_dir) for name in args.eval}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    n_cal = cal["y"].size

    rows = []
    header = (
        f"{'variant':10} {'eval':10} {'alpha':>5} {'target':>7} "
        f"{'cov(point)':>10} {'cov 95% CI':>18} {'mean_w':>7}"
    )
    print(f"calibration split: {args.cal} (n={n_cal})  repeats={args.repeats}")
    print(header)
    print("-" * len(header))
    for label, pred_key, scale_key in VARIANTS:
        # Skip variants whose columns a dump does not carry (e.g. GBT dumps have no
        # MC-dropout analogue), so the same script serves FFNN and GBT predictions.
        if pred_key not in cal or (scale_key is not None and scale_key not in cal):
            print(f"{label:10} (skipped: {pred_key}/{scale_key} absent from dump)")
            continue
        scale_cal = positive_scale(cal[scale_key]) if scale_key else None
        for alpha in args.alpha:
            # Point estimate: calibrate once on the full calibration split.
            point = SplitConformal.calibrate(
                cal["y"], cal[pred_key], alpha=alpha, scale_cal=scale_cal
            )
            for name, ev in eval_sets.items():
                scale_ev = positive_scale(ev[scale_key]) if scale_key else None
                rep = coverage_report(
                    ev["y"], *point.intervals(ev[pred_key], scale=scale_ev), alpha
                )
                # Bootstrap the calibration set to get a CI on coverage and width.
                boot_cov, boot_w = [], []
                for _ in range(args.repeats):
                    bs = rng.integers(0, n_cal, size=n_cal)
                    s_cal = scale_cal[bs] if scale_cal is not None else None
                    sc = SplitConformal.calibrate(
                        cal["y"][bs], cal[pred_key][bs], alpha=alpha, scale_cal=s_cal
                    )
                    r = coverage_report(ev["y"], *sc.intervals(ev[pred_key], scale=scale_ev), alpha)
                    boot_cov.append(r.empirical_coverage)
                    boot_w.append(r.mean_width)
                cov_ci = bootstrap_summary(boot_cov)
                wid_ci = bootstrap_summary(boot_w)
                print(
                    f"{label:10} {name:10} {alpha:5.2f} {rep.target_coverage:7.2f} "
                    f"{rep.empirical_coverage:10.4f} "
                    f"[{cov_ci['ci_lo']:6.4f}, {cov_ci['ci_hi']:6.4f}] {rep.mean_width:7.3f}"
                )
                rows.append(
                    {
                        "variant": label,
                        "cal": args.cal,
                        "eval": name,
                        **rep.as_dict(),
                        "repeats": args.repeats,
                        "coverage_boot_mean": cov_ci["mean"],
                        "coverage_boot_std": cov_ci["std"],
                        "coverage_ci_lo": cov_ci["ci_lo"],
                        "coverage_ci_hi": cov_ci["ci_hi"],
                        "mean_width_boot_mean": wid_ci["mean"],
                        "mean_width_ci_lo": wid_ci["ci_lo"],
                        "mean_width_ci_hi": wid_ci["ci_hi"],
                    }
                )

    args.out.write_text(json.dumps(rows, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
