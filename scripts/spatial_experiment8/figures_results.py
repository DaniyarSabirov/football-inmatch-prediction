r"""Result figures of experiment 8 (reads the CSVs written by evaluate.py; no model is loaded).

- results_model_overview.png     strict OOF log loss of every configuration, per family
- results_delta_spatial.png      Delta_spatial with 95 % match-bootstrap intervals (C1-C3, D1-D4)
- results_group_ablation.png     gain of each single group on top of H1 (and LOGO, if available)
- results_per_class_change.png   per-class change of the log-loss contribution, H5 -> H5+S-GEO
- results_calibration.png        top-class reliability, H5 vs H5+S-GEO
- results_fold_consistency.png   per-fold Delta_spatial for C1-C3
Missing inputs are skipped (the script can be re-run while training is in progress).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.spatial_experiment8.data import OUT_DIR  # noqa: E402

FIG, TAB = OUT_DIR / "figures", OUT_DIR / "tables"
COL = {"XGB": "#257de0", "MLR": "#f47230"}
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def overview(comp):
    c = comp[comp.arm == "primary"]
    if c.empty:
        return
    order = list(dict.fromkeys(c.sort_values("strict_nll", ascending=False).configuration))
    fig, ax = plt.subplots(figsize=(7.5, 0.32 * len(order) + 1.4))
    for i, fam in enumerate(("XGB", "MLR")):
        s = c[c.family == fam].set_index("configuration").reindex(order)
        ax.scatter(s.strict_nll, np.arange(len(order)) + (i - 0.5) * 0.18, s=40, c=COL[fam], ec="white", lw=1.5,
                   label=fam, zorder=3)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set_xlabel("strict out-of-fold log loss (nats; lower is better)", fontsize=8, color=MUTED)
    ax.set_title("Experiment 8: all configurations (690,147 rows, 5 match-grouped folds)", fontsize=9, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "results_model_overview.png", dpi=170)
    plt.close(fig)


def delta_ci(bt):
    b = bt[bt.question.isin(["C1", "C2", "C3", "D1", "D2", "D3", "D4"]) & (bt.arm == "primary")
           & bt.family.isin(["XGB", "MLR"])]
    if b.empty:
        return
    b = b.assign(label=b.question + "  " + b.reference.str.split(":").str[2] + " → " + b.comparison.str.split(":").str[2])
    labels = list(dict.fromkeys(b.label))
    fig, ax = plt.subplots(figsize=(8, 0.34 * len(labels) + 1.5))
    for i, fam in enumerate(("XGB", "MLR")):
        s = b[b.family == fam].set_index("label").reindex(labels)
        y = np.arange(len(labels)) + (i - 0.5) * 0.22
        ax.errorbar(s.strict_nll_diff, y, xerr=[s.strict_nll_diff - s.strict_nll_diff_ci_low,
                                                 s.strict_nll_diff_ci_high - s.strict_nll_diff],
                    fmt="o", ms=5, c=COL[fam], ecolor=COL[fam], elinewidth=1.4, capsize=0, label=fam, mec="white")
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(labels)), labels, fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlabel("Δ = L(reference) − L(comparison), nats; > 0: comparison better (95 % match bootstrap)",
                  fontsize=8, color=MUTED)
    ax.set_title("Spatial gain over history-only baselines", fontsize=9, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "results_delta_spatial.png", dpi=170)
    plt.close(fig)


def ablation(ab):
    if ab.empty:
        return
    kinds = list(dict.fromkeys(ab.kind))
    fig, axes = plt.subplots(1, len(kinds), figsize=(5.2 * len(kinds), 3.4), squeeze=False)
    for ax, k in zip(axes[0], kinds):
        s = ab[ab.kind == k]
        groups = list(dict.fromkeys(s.group))
        w = 0.38
        for i, fam in enumerate(("XGB", "MLR")):
            v = s[s.family == fam].set_index("group").reindex(groups).gain_vs_reference
            ax.barh(np.arange(len(groups)) + (i - 0.5) * w, v, height=w - 0.04, color=COL[fam], label=fam)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.set_yticks(range(len(groups)), groups, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("log-loss gain vs reference (nats)" if "add" in k else
                      "loss increase when the group is removed (nats)", fontsize=8, color=MUTED)
        ax.set_title(k, fontsize=8.5, loc="left")
        style(ax)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "results_group_ablation.png", dpi=170)
    plt.close(fig)


def per_class(pc):
    p = pc[pc.arm == "primary"]
    rows = []
    for fam in ("XGB", "MLR"):
        a = p[(p.family == fam) & (p.configuration == "H5")].set_index("class")
        b = p[(p.family == fam) & (p.configuration == "H5+S-GEO")].set_index("class")
        if len(a) and len(b):
            rows.append(pd.DataFrame({"family": fam, "class": a.index,
                                      "gain": (a.nll_contribution - b.nll_contribution.reindex(a.index)).to_numpy()}))
    if not rows:
        return
    d = pd.concat(rows)
    order = d[d.family == d.family.iloc[0]].sort_values("gain", ascending=False)["class"].tolist()
    fig, ax = plt.subplots(figsize=(7.5, 5))
    w = 0.38
    for i, fam in enumerate(d.family.unique()):
        v = d[d.family == fam].set_index("class").reindex(order).gain
        ax.barh(np.arange(len(order)) + (i - 0.5) * w, v, height=w - 0.04, color=COL[fam], label=fam)
    ax.axvline(0, color=MUTED, lw=0.8)
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("reduction of the class's contribution to the mean log loss (nats), H5 → H5+S-GEO",
                  fontsize=8, color=MUTED)
    ax.set_title("Which target classes benefit from spatial information?", fontsize=9, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIG / "results_per_class_change.png", dpi=170)
    plt.close(fig)


def calibration(bins):
    b = bins[(bins.kind == "top") & (bins.arm == "primary") & bins.configuration.isin(["H5", "H5+S-GEO"])]
    if b.empty:
        return
    fams = [f for f in ("XGB", "MLR") if f in set(b.family)]
    fig, axes = plt.subplots(1, len(fams), figsize=(4.4 * len(fams), 4), squeeze=False)
    for ax, fam in zip(axes[0], fams):
        ax.plot([0, 1], [0, 1], color=MUTED, lw=0.8, ls="--")
        for cfg, ls in (("H5", ":"), ("H5+S-GEO", "-")):
            s = b[(b.family == fam) & (b.configuration == cfg)]
            s = s[s.n >= 200]
            ax.plot(s.mean_predicted, s.observed, ls=ls, lw=2, marker="o", ms=4, c=COL[fam], label=cfg)
        ax.set_xlabel("mean top-class probability (bin)", fontsize=8, color=MUTED)
        ax.set_ylabel("observed accuracy", fontsize=8, color=MUTED)
        ax.set_title(f"{fam}: top-class reliability (bins with ≥ 200 rows)", fontsize=8.5, loc="left")
        style(ax)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "results_calibration.png", dpi=170)
    plt.close(fig)


def folds(fd):
    rows = []
    for fam in ("XGB", "MLR"):
        for w in ("H1", "H2", "H5"):
            a = fd[(fd.arm == "primary") & (fd.family == fam) & (fd.configuration == w)].set_index("fold")
            b = fd[(fd.arm == "primary") & (fd.family == fam) & (fd.configuration == f"{w}+S-GEO")].set_index("fold")
            if len(a) == 5 and len(b) == 5:
                rows += [{"family": fam, "window": w, "fold": k, "delta": a.strict_nll[k] - b.strict_nll[k]} for k in range(5)]
    if not rows:
        return
    d = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 3.4))
    xs = {("XGB", "H1"): 0, ("XGB", "H2"): 1, ("XGB", "H5"): 2, ("MLR", "H1"): 3.5, ("MLR", "H2"): 4.5, ("MLR", "H5"): 5.5}
    for (fam, w), g in d.groupby(["family", "window"]):
        x = xs[(fam, w)]
        ax.scatter(np.full(len(g), x) + np.linspace(-0.15, 0.15, len(g)), g.delta, c=COL[fam], s=26, ec="white", lw=1)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(list(xs.values()), [f"{f}\n{w}→{w}+S-GEO" for f, w in xs], fontsize=7.5)
    ax.set_ylabel("Δ per outer fold (nats)", fontsize=8, color=MUTED)
    ax.set_title("Fold-level consistency of the confirmatory comparisons C1–C3", fontsize=9, loc="left")
    style(ax)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "results_fold_consistency.png", dpi=170)
    plt.close(fig)


def main():
    read = lambda p: pd.read_csv(p) if p.exists() and p.stat().st_size > 2 else pd.DataFrame()  # noqa: E731
    comp, bt = read(OUT_DIR / "model_comparison.csv"), read(OUT_DIR / "bootstrap_comparisons.csv")
    ab, pc = read(OUT_DIR / "feature_group_ablation.csv"), read(OUT_DIR / "per_class_metrics.csv")
    bins, fd = read(TAB / "calibration_bins.csv"), read(TAB / "model_comparison_by_fold.csv")
    if len(comp):
        overview(comp)
    if len(bt):
        delta_ci(bt)
    ablation(ab)
    if len(pc):
        per_class(pc)
    if len(bins):
        calibration(bins)
    if len(fd):
        folds(fd)
    print("result figures written:", sorted(p.name for p in FIG.glob("results_*.png")))


if __name__ == "__main__":
    main()
