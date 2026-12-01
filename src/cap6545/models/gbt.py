"""Gradient-boosted-tree baseline: a second base model on the same ECIF features.

The FFNN reproduction and this GBT share the 790-feature ECIF input but belong to
different model families, so running the conformal-under-shift questions on both
separates *conformal behaviour under shift* from *one architecture's behaviour* --
the single-base-model threat to validity.

Uncertainty mirrors the FFNN deep ensemble: an ensemble of
:class:`~sklearn.ensemble.HistGradientBoostingRegressor` members, each fit on an
independent bootstrap resample of the training set. The spread across members is a
genuine disagreement signal (bagging diversity), so ``ens_std`` is usable by the
normalized-conformal variant exactly as the FFNN's ensemble std is. No MC-dropout
analogue exists for trees, so this model contributes the deterministic and
ensemble predictors only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor

# Defaults: a mid-size histogram GBT with early stopping on an internal validation
# slice. Kept modest so a 10-member ensemble trains in minutes on CPU.
DEFAULT_PARAMS: dict[str, object] = {
    "max_iter": 600,
    "learning_rate": 0.05,
    "max_leaf_nodes": 31,
    "min_samples_leaf": 20,
    "l2_regularization": 1.0,
    "early_stopping": True,
    "validation_fraction": 0.1,
    "n_iter_no_change": 20,
}


def _member(seed: int, params: dict[str, object]) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(random_state=seed, **params)


@dataclass
class GBTEnsemble:
    """A bagged ensemble of histogram gradient-boosting regressors.

    ``members[i]`` is trained on a bootstrap resample of the training set drawn with
    ``base_seed + i``; its ``random_state`` is the same seed, so each member is
    independently reproducible. Predictions return the per-member matrix alongside
    the ensemble mean/std, matching the FFNN prediction dump's columns.
    """

    members: list[HistGradientBoostingRegressor]
    base_seed: int

    @classmethod
    def fit(
        cls,
        x_train: np.ndarray,
        y_train: np.ndarray,
        *,
        n_members: int = 10,
        base_seed: int = 0,
        params: dict[str, object] | None = None,
    ) -> GBTEnsemble:
        params = {**DEFAULT_PARAMS, **(params or {})}
        x = np.asarray(x_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64)
        n = x.shape[0]
        members: list[HistGradientBoostingRegressor] = []
        for i in range(n_members):
            seed = base_seed + i
            rng = np.random.default_rng(seed)
            idx = rng.integers(0, n, size=n)  # bootstrap resample for bagging diversity
            model = _member(seed, params)
            model.fit(x[idx], y[idx])
            members.append(model)
        return cls(members=members, base_seed=base_seed)

    def member_predictions(self, x: np.ndarray) -> np.ndarray:
        """Per-member predictions, shape ``(n_members, n_samples)``."""
        x = np.asarray(x, dtype=np.float64)
        return np.stack([m.predict(x) for m in self.members])

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(members, ens_mean, ens_std)`` for inputs ``x``."""
        members = self.member_predictions(x)
        return members, members.mean(axis=0), members.std(axis=0)
