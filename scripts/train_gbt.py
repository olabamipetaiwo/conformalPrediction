"""Train the GBT second base model and dump its predictions per split.

A second base model (gradient-boosted trees) on the *same* 790-dim ECIF features
as the FFNN, so the conformal-under-shift questions can be re-run on a different
model family. GBT inference is instant, so this one script both fits the ensemble
and writes the per-split prediction dumps the conformal experiments consume --
there is no separate predict step.

Outputs mirror the FFNN dumps (``ids, y, det, ens_mean, ens_std`` plus a
per-member ``members`` matrix); there is no MC-dropout analogue for trees.

  # main dumps (val/test/peptides_nc/bdb), 10-member ensemble on full CL1 train
  python scripts/train_gbt.py --splits val test peptides_nc bdb --out-dir runs/gbt/predictions

  # Q1 train-holdout arm: reserve the same 10% of CL1 train the FFNN arm used
  python scripts/train_gbt.py --splits val test --cal-holdout-frac 0.10 \
      --out-dir runs/gbt/q1_holdout/predictions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cap6545.data.structures import index_structures
from cap6545.models.gbt import GBTEnsemble
from cap6545.training.dataset import SplitArrays, build_split_arrays

PDBBIND_ROOT = Path("data/raw/pdbbind")
CACHE = Path("data/processed/ecif")


def carve_calibration_holdout(
    train: SplitArrays, frac: float, seed: int
) -> tuple[SplitArrays, list[str]]:
    """Reserve a fixed fraction of the train ids as a calibration partition.

    Identical partitioning to ``scripts/train.py`` (same seed, sorted-id draw), so
    the GBT Q1 hold-out is the same set of complexes the FFNN arm reserved.
    """
    ids_sorted = sorted(train.ids)
    rng = np.random.default_rng(seed)
    n_hold = round(frac * len(ids_sorted))
    hold = set(rng.choice(ids_sorted, size=n_hold, replace=False).tolist())
    keep_mask = np.array([i not in hold for i in train.ids])
    kept = SplitArrays(
        ids=[i for i, m in zip(train.ids, keep_mask, strict=True) if m],
        x=train.x[keep_mask],
        y=train.y[keep_mask],
        missing=train.missing,
    )
    return kept, sorted(hold)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=["val", "test", "peptides_nc", "bdb"])
    parser.add_argument("--n-members", type=int, default=10)
    parser.add_argument("--base-seed", type=int, default=0)
    parser.add_argument("--cal-holdout-frac", type=float, default=0.0)
    parser.add_argument("--cal-holdout-seed", type=int, default=12345)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/gbt/predictions"))
    args = parser.parse_args()

    # Local import: scripts/ is on sys.path only when run as a script, and this keeps
    # scripts/ from needing to be a package.
    from predict import resolve_splits

    from cap6545.data.splits import load_lp_pdbbind_splits

    index = index_structures(PDBBIND_ROOT)

    # resolve_splits does not know "train"; pull it from the LP loader directly.
    lp, _ = load_lp_pdbbind_splits()
    train = build_split_arrays(lp["train"], index, cache_dir=CACHE)
    if not train.ids:
        raise SystemExit(f"no train structures under {PDBBIND_ROOT}; download first.")

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    extra_splits: dict[str, pd.DataFrame] = {}
    if args.cal_holdout_frac > 0.0:
        train, holdout_ids = carve_calibration_holdout(
            train, args.cal_holdout_frac, args.cal_holdout_seed
        )
        (out_dir / "cal_holdout_ids.json").write_text(json.dumps(holdout_ids, indent=2))
        extra_splits["train_holdout"] = lp["train"].loc[
            lp["train"].index.str.lower().isin({i.lower() for i in holdout_ids})
        ]
        # The reserved complexes are the whole point of the hold-out arm, so always
        # dump them even if the caller forgot to list "train_holdout" in --splits.
        if "train_holdout" not in args.splits:
            args.splits.append("train_holdout")
        print(f"Q1 hold-out: reserved {len(holdout_ids)} train complexes "
              f"(training GBT on {len(train.ids)})")

    print(f"fitting GBT ensemble: {args.n_members} members on n={len(train.ids)} ...")
    ensemble = GBTEnsemble.fit(
        train.x, train.y, n_members=args.n_members, base_seed=args.base_seed
    )

    eval_frames = resolve_splits([s for s in args.splits if s != "train_holdout"]) | extra_splits
    for name in args.splits:
        arrays = build_split_arrays(eval_frames[name], index, cache_dir=CACHE)
        members, ens_mean, ens_std = ensemble.predict(arrays.x)
        out = out_dir / f"{name}.npz"
        np.savez(
            out,
            ids=np.array(arrays.ids),
            y=arrays.y,
            det=members[0],
            ens_mean=ens_mean,
            ens_std=ens_std,
            members=members,
        )
        rmse = float(np.sqrt(np.mean((ens_mean - arrays.y) ** 2)))
        if arrays.missing:
            print(f"  [{name}] {len(arrays.missing)} ids lack structures.")
        print(f"[{name:12}] n={len(arrays.ids):5} ensemble_rmse={rmse:.4f} -> {out}")


if __name__ == "__main__":
    main()
