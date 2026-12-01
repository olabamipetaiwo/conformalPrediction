"""Unit tests for the GBT second base model (shapes, diversity, reproducibility)."""

from __future__ import annotations

import numpy as np

from cap6545.models import GBTEnsemble

_FAST = {"max_iter": 40, "early_stopping": False}


def _toy_data(n: int = 200, d: int = 8, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, d))
    y = x[:, 0] * 2.0 - x[:, 1] + 0.1 * rng.normal(size=n)
    return x, y


def test_predict_shapes_and_mean_std() -> None:
    x, y = _toy_data()
    ens = GBTEnsemble.fit(x, y, n_members=4, base_seed=0, params=_FAST)
    members, mean, std = ens.predict(x)
    assert members.shape == (4, x.shape[0])
    assert mean.shape == (x.shape[0],)
    np.testing.assert_allclose(mean, members.mean(axis=0))
    np.testing.assert_allclose(std, members.std(axis=0))


def test_bagging_gives_nonzero_disagreement() -> None:
    # Bootstrap-bagged members must actually disagree, or ens_std is useless for Q2.
    x, y = _toy_data()
    ens = GBTEnsemble.fit(x, y, n_members=5, base_seed=0, params=_FAST)
    _, _, std = ens.predict(x)
    assert float(np.mean(std)) > 0.0


def test_fit_is_reproducible() -> None:
    x, y = _toy_data()
    a = GBTEnsemble.fit(x, y, n_members=3, base_seed=7, params=_FAST)
    b = GBTEnsemble.fit(x, y, n_members=3, base_seed=7, params=_FAST)
    np.testing.assert_allclose(a.predict(x)[1], b.predict(x)[1])
