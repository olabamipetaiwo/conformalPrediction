"""Coverage and interval-width metrics for conformal prediction.

The two quantities every conformal experiment reports: did the intervals cover
the truth at the target rate (coverage), and how wide were they (efficiency).
``coverage_report`` bundles both for a split so Q1/Q3 tables are one call away.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.stats import beta

ArrayLike = np.ndarray | list[float]


def empirical_coverage(y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Fraction of targets falling within ``[lower, upper]`` (inclusive)."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    return float(np.mean((y >= lo) & (y <= hi)))


def mean_width(lower: ArrayLike, upper: ArrayLike) -> float:
    return float(np.mean(np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)))


def median_width(lower: ArrayLike, upper: ArrayLike) -> float:
    return float(np.median(np.asarray(upper, dtype=float) - np.asarray(lower, dtype=float)))


@dataclass(frozen=True)
class CoverageReport:
    n: int
    alpha: float
    target_coverage: float
    empirical_coverage: float
    mean_width: float
    median_width: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def coverage_report(
    y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float
) -> CoverageReport:
    """Coverage + width summary for one set of intervals at miscoverage ``alpha``."""
    return CoverageReport(
        n=int(np.asarray(y_true).size),
        alpha=alpha,
        target_coverage=1.0 - alpha,
        empirical_coverage=empirical_coverage(y_true, lower, upper),
        mean_width=mean_width(lower, upper),
        median_width=median_width(lower, upper),
    )


def clopper_pearson_interval(
    successes: int, n: int, *, ci: float = 0.95
) -> tuple[float, float]:
    """Exact (Clopper--Pearson) binomial confidence interval for a coverage rate.

    For small evaluation splits (notably BDB2020+, n=115) an empirical coverage is a
    coarse measurement of the true coverage probability, and a bootstrap of the
    *calibration* set does not convey that eval-side sampling uncertainty. This gives
    the exact binomial interval for ``successes`` covered out of ``n`` points, so BDB
    coverage can be reported with honest bounds rather than a bare point estimate.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must be in [0, n]")
    tail = (1.0 - ci) / 2.0
    lo = 0.0 if successes == 0 else float(beta.ppf(tail, successes, n - successes + 1))
    hi = 1.0 if successes == n else float(beta.ppf(1.0 - tail, successes + 1, n - successes))
    return lo, hi


def coverage_with_exact_ci(
    y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, ci: float = 0.95
) -> dict[str, float]:
    """Empirical coverage plus its exact Clopper--Pearson interval and count."""
    y = np.asarray(y_true, dtype=float)
    lo = np.asarray(lower, dtype=float)
    hi = np.asarray(upper, dtype=float)
    covered = int(np.sum((y >= lo) & (y <= hi)))
    n = int(y.size)
    ci_lo, ci_hi = clopper_pearson_interval(covered, n, ci=ci)
    return {
        "coverage": covered / n if n else float("nan"),
        "covered": covered,
        "n": n,
        "exact_ci_lo": ci_lo,
        "exact_ci_hi": ci_hi,
    }


def bootstrap_summary(values: ArrayLike, *, ci: float = 0.95) -> dict[str, float]:
    """Mean, sample std, and a percentile CI for a collection of repeat statistics.

    Used to attach confidence intervals to conformal coverage/width tables: pass the
    per-repeat values (one coverage or width per calibration bootstrap) and report
    ``mean`` with the ``[ci_lo, ci_hi]`` percentile interval. Non-finite entries (an
    infinite weighted-conformal width) are kept in ``mean``/``std`` but dropped from
    the percentile bounds, which would otherwise saturate to ``inf``.
    """
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        raise ValueError("need at least one value to summarize")
    tail = (1.0 - ci) / 2.0 * 100.0
    finite = arr[np.isfinite(arr)]
    # std and the percentile bounds are taken over finite entries only: a spread that
    # includes an infinite weighted-conformal width is undefined, so we report the
    # dispersion of the finite part while ``mean`` still carries the infinities.
    return {
        "mean": float(arr.mean()),
        "std": float(finite.std(ddof=1)) if finite.size > 1 else 0.0,
        "ci_lo": float(np.percentile(finite, tail)) if finite.size else float("inf"),
        "ci_hi": float(np.percentile(finite, 100.0 - tail)) if finite.size else float("inf"),
        "repeats": int(arr.size),
    }
