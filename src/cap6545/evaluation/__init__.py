"""Evaluation metrics for conformal prediction: coverage and interval width."""

from cap6545.evaluation.coverage import (
    CoverageReport,
    bootstrap_summary,
    clopper_pearson_interval,
    coverage_report,
    coverage_with_exact_ci,
    empirical_coverage,
    mean_width,
    median_width,
)

__all__ = [
    "CoverageReport",
    "bootstrap_summary",
    "clopper_pearson_interval",
    "coverage_report",
    "coverage_with_exact_ci",
    "empirical_coverage",
    "mean_width",
    "median_width",
]
