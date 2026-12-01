"""Build the paper figures (Q1/Q2/Q3) from the result JSONs into report/figures/.

Publication PDFs (+ PNG previews), Okabe--Ito colourblind-safe palette, 95% CI
whiskers, a dashed line at the 0.90 target. Reads runs/results (FFNN) and
runs/gbt/results (GBT); CPU only.

  python scripts/make_figures.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

FFNN = Path("runs/results")
GBT = Path("runs/gbt/results")
OUT = Path("report/figures")
ALPHA = 0.1
TARGET = 1.0 - ALPHA

# Okabe--Ito: colourblind-safe. Two series per figure/panel.
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#555555"

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#DDDDDD",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

EVAL_LABEL = {"test": "test", "peptides_nc": "peptides", "bdb": "BDB"}
EVAL_ORDER = ["test", "peptides_nc", "bdb"]


def load(path: Path) -> list[dict]:
    return json.load(open(path))


def yerr(point: float, lo: float, hi: float) -> list[float]:
    """Asymmetric error-bar half-lengths, clamped non-negative."""
    return [max(0.0, point - lo), max(0.0, hi - point)]


def target_line(ax, side: str = "right") -> None:
    ax.axhline(TARGET, ls="--", lw=1.0, color=GREY, zorder=1)
    xpos, ha = (0.995, "right") if side == "right" else (0.01, "left")
    ax.text(xpos, TARGET + 0.006, "0.90 target", color=GREY, fontsize=7.5,
            ha=ha, va="bottom", transform=ax.get_yaxis_transform())


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}")
    plt.close(fig)
    print(f"wrote {OUT / name}.pdf (+.png)")


# --------------------------------------------------------------------------- Q1
def figure_q1() -> None:
    arms = ["train-holdout", "val-calib", "test-oracle"]
    labels = ["train\nhold-out", "val", "test\noracle"]
    models = [("FFNN", BLUE, load(FFNN / "calibration_choice.json")),
              ("GBT", ORANGE, load(GBT / "calibration_choice.json"))]
    x = range(len(arms))
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    target_line(ax, side="left")
    for i, (name, color, rows) in enumerate(models):
        by = {r["calib"]: r for r in rows if abs(r["alpha"] - ALPHA) < 1e-9}
        off = (i - 0.5) * 0.16
        pts = [by[a]["coverage_mean"] for a in arms]
        err = list(zip(*[yerr(by[a]["coverage_mean"], by[a]["coverage_ci_lo"],
                              by[a]["coverage_ci_hi"]) for a in arms], strict=True))
        ax.errorbar([xi + off for xi in x], pts, yerr=err, fmt="o", color=color,
                    ms=6, lw=1.6, capsize=3, label=name, zorder=3)
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels)
    ax.set_xlabel("calibration source")
    ax.set_ylabel("coverage @ 0.90")
    ax.set_ylim(0.60, 0.95)
    ax.set_xlim(-0.5, len(arms) - 0.5)
    ax.legend(loc="lower right", frameon=False)
    ax.set_title("Q1  calibration-set choice (eval = test)")
    save(fig, "q1_calibration_source")


# ----------------------------------------------------------------- Q2 / Q3 panels
def panel_two_series(ax, rows, key_cov, series, title):
    """Grouped dot+CI over EVAL_ORDER; `series` = [(label,color,filter_fn)]."""
    x = range(len(EVAL_ORDER))
    target_line(ax)
    for i, (label, color, keep) in enumerate(series):
        sel = {r["eval"]: r for r in rows if keep(r) and abs(r["alpha"] - ALPHA) < 1e-9}
        off = (i - 0.5) * 0.16
        xs, pts, los, his, inf = [], [], [], [], []
        for j, ev in enumerate(EVAL_ORDER):
            if ev not in sel:
                continue
            r = sel[ev]
            xs.append(j + off)
            pts.append(r[key_cov])
            los.append(r["coverage_ci_lo"])
            his.append(r["coverage_ci_hi"])
            inf.append(r.get("frac_infinite"))
        err = list(zip(*[yerr(p, lo, hi) for p, lo, hi in zip(pts, los, his, strict=True)],
                       strict=True))
        ax.errorbar(xs, pts, yerr=err, fmt="o", color=color, ms=6, lw=1.6,
                    capsize=3, label=label, zorder=3)
        # annotate the infinite-width fraction where it is non-trivial (Q3 weighted)
        for xi, p, fr in zip(xs, pts, inf, strict=True):
            if fr and fr > 0.01:
                ax.annotate(f"{fr:.0%} ∞", (xi, p), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=7, color=color)
    ax.set_xticks(list(x))
    ax.set_xticklabels([EVAL_LABEL[e] for e in EVAL_ORDER])
    ax.set_xlim(-0.5, len(EVAL_ORDER) - 0.5)
    ax.set_title(title)


def figure_q2() -> None:
    panels = [("FFNN", load(FFNN / "normalized_conformal.json")),
              ("GBT", load(GBT / "normalized_conformal.json"))]
    series = [("plain", BLUE, lambda r: r["variant"] == "ens_plain"),
              ("ens-std normalized", ORANGE, lambda r: r["variant"] == "ens_norm")]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9), sharey=True)
    for ax, (name, rows) in zip(axes, panels, strict=True):
        panel_two_series(ax, rows, "empirical_coverage", series, name)
    axes[0].set_ylabel("coverage @ 0.90")
    axes[0].set_ylim(0.30, 1.0)
    axes[1].legend(loc="lower left", frameon=False)
    fig.suptitle("Q2  uncertainty-normalized scores recover coverage under moderate shift",
                 fontsize=10, y=1.02)
    save(fig, "q2_normalized_recovery")


def figure_q3() -> None:
    panels = [("FFNN", load(FFNN / "weighted_conformal.json")),
              ("GBT", load(GBT / "weighted_conformal.json"))]
    series = [("unweighted", BLUE,
               lambda r: r["method"] == "unweighted" and r["predictor"] == "ens_mean"),
              ("weighted", ORANGE,
               lambda r: r["method"] == "weighted" and r["predictor"] == "ens_mean")]
    fig, axes = plt.subplots(1, 2, figsize=(6.9, 2.9), sharey=True)
    for ax, (name, rows) in zip(axes, panels, strict=True):
        auc = {r["eval"]: r["domain_auc"] for r in rows}
        panel_two_series(ax, rows, "empirical_coverage", series, name)
        # domain-classifier AUC just below each eval tick label (axis-fraction y)
        for j, ev in enumerate(EVAL_ORDER):
            if ev in auc:
                ax.annotate(f"AUC {auc[ev]:.2f}", (j, -0.135), ha="center",
                            va="top", fontsize=6.5, color=GREY,
                            xycoords=ax.get_xaxis_transform(), annotation_clip=False)
    axes[0].set_ylabel("coverage @ 0.90")
    axes[0].set_ylim(0.30, 1.03)
    axes[1].legend(loc="center right", frameon=False)
    fig.suptitle("Q3  weighted conformal 'recovers' coverage only via infinite bands",
                 fontsize=10, y=1.02)
    save(fig, "q3_weighted_vs_unweighted")


def main() -> None:
    figure_q1()
    figure_q2()
    figure_q3()


if __name__ == "__main__":
    main()
