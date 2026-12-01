"""Unit tests for evaluation metrics (coverage/width summaries)."""

from __future__ import annotations

import numpy as np

from cap6545.evaluation import (
    bootstrap_summary,
    clopper_pearson_interval,
    coverage_with_exact_ci,
)


def test_bootstrap_summary_basic_stats() -> None:
    values = [0.90, 0.92, 0.88, 0.91, 0.89]
    s = bootstrap_summary(values)
    assert s["repeats"] == 5
    assert abs(s["mean"] - float(np.mean(values))) < 1e-12
    assert abs(s["std"] - float(np.std(values, ddof=1))) < 1e-12
    assert s["ci_lo"] <= s["mean"] <= s["ci_hi"]


def test_bootstrap_summary_percentile_interval_width() -> None:
    # A 95% percentile interval must bracket almost all of a large sample.
    rng = np.random.default_rng(0)
    vals = rng.normal(0.9, 0.02, size=2000)
    s = bootstrap_summary(vals, ci=0.95)
    inside = np.mean((vals >= s["ci_lo"]) & (vals <= s["ci_hi"]))
    assert 0.93 <= inside <= 0.97


def test_bootstrap_summary_tolerates_infinite_width() -> None:
    # Weighted conformal can emit infinite bands: the mean carries the infinities,
    # but std and the percentile bounds stay finite (computed over the finite part).
    vals = [4.0, 5.0, float("inf"), 6.0, float("inf")]
    s = bootstrap_summary(vals)
    assert s["mean"] == float("inf")
    assert np.isfinite(s["std"])
    assert np.isfinite(s["ci_lo"]) and np.isfinite(s["ci_hi"])


def test_bootstrap_summary_all_infinite() -> None:
    s = bootstrap_summary([float("inf")] * 10)
    assert s["mean"] == float("inf")
    assert s["ci_lo"] == float("inf") and s["ci_hi"] == float("inf")
    assert s["std"] == 0.0


def test_clopper_pearson_brackets_point_and_narrows_with_n() -> None:
    # The interval must contain the point estimate, and more data must shrink it.
    lo_s, hi_s = clopper_pearson_interval(90, 100)
    assert lo_s < 0.90 < hi_s
    lo_l, hi_l = clopper_pearson_interval(900, 1000)
    assert (hi_l - lo_l) < (hi_s - lo_s)


def test_clopper_pearson_edges() -> None:
    # Boundary counts give one-sided intervals pinned at 0 or 1.
    assert clopper_pearson_interval(0, 20)[0] == 0.0
    assert clopper_pearson_interval(20, 20)[1] == 1.0


def test_coverage_with_exact_ci_counts_and_brackets() -> None:
    y = np.array([0.0, 1.0, 2.0, 3.0, 10.0])  # last point falls outside the band
    lo = np.array([-1.0, 0.0, 1.0, 2.0, 0.0])
    hi = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    res = coverage_with_exact_ci(y, lo, hi)
    assert res["covered"] == 4 and res["n"] == 5
    assert abs(res["coverage"] - 0.8) < 1e-12
    assert res["exact_ci_lo"] < 0.8 < res["exact_ci_hi"]
