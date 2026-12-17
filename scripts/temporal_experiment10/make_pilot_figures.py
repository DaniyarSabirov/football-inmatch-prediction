"""Figures for the Experiment 10B pilot report (reads pilot/*.csv only; no model is trained or loaded).

Writes results/temporal_features_experiment10_2026-12-15/report/figures/*.png.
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
from src.temporal_experiment10 import data as D  # noqa: E402

PILOT = D.OUT_DIR / "pilot"
FIG = D.OUT_DIR / "report" / "figures"
POS, NEG, INK, INK2, GRID, BAND = "#257de0", "#e0494b", "#191919", "#666666", "#e7e7e7", "#efefef"
DELTA = 0.002
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})


def forest() -> None:
    c = pd.read_csv(PILOT / "pilot_paired_comparisons.csv")
    c = c[c["metric"] == "strict_nll"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(6.2, 0.62 * len(c) + 1.0))
    ax.axvspan(-DELTA, DELTA, color=BAND, zorder=0, label=f"equivalence band ±{DELTA} nats")
    ax.axvline(0, color=INK2, lw=0.8)
    for i, r in c.iterrows():
        y = len(c) - 1 - i
        ax.plot([r.ci95_lo, r.ci95_hi], [y, y], color=POS, lw=1.2, solid_capstyle="round")
        ax.plot([r.ci90_lo, r.ci90_hi], [y, y], color=POS, lw=3.5, solid_capstyle="round")
        ax.plot(r.delta, y, "o", ms=7, color=POS, mec="white", mew=1.5, zorder=3)
        ax.annotate(f"{r.delta:+.4f}", (r.ci95_hi, y), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK)
    ax.set_yticks(range(len(c)))
    ax.set_yticklabels([f"{r.comparison}\n{r.family}|{r.baseline} → {r.temporal}" for r in c.itertuples()][::-1])
    ax.set_xlabel("Δ strict log loss (nats per row); > 0: T helps")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    xmax = max(c.ci95_hi.max(), DELTA) * 1.35
    ax.set_xlim(min(c.ci95_lo.min(), -DELTA) * 1.3, xmax)
    fig.tight_layout()
    fig.savefig(FIG / "pilot_forest_strict_nll.png", dpi=200)
    plt.close(fig)


def per_class() -> None:
    d = pd.read_csv(PILOT / "pilot_per_class_delta.csv")
    comps = list(dict.fromkeys(d["comparison"]))
    order = d[d.comparison == comps[0]].sort_values("support", ascending=False)["class"].tolist()
    fig, axes = plt.subplots(1, len(comps), figsize=(2.6 * len(comps) + 1.2, 4.2), sharey=True)
    for ax, cid in zip(np.atleast_1d(axes), comps):
        s = d[d.comparison == cid].set_index("class").loc[order]
        v = s["nll_contribution_delta"].to_numpy() * 1000
        ax.barh(range(len(order)), v, color=[POS if x >= 0 else NEG for x in v], height=0.7)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(cid, fontsize=9, loc="left", color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("contribution to Δ (millinats)")
    ax0 = np.atleast_1d(axes)[0]
    ax0.set_yticks(range(len(order)))
    ax0.set_yticklabels(order)
    ax0.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "pilot_per_class_delta.png", dpi=200)
    plt.close(fig)


def subgroups() -> None:
    d = pd.read_csv(PILOT / "pilot_subgroup_delta_descriptive.csv")
    comps = list(dict.fromkeys(d["comparison"]))
    labs = [x for x in dict.fromkeys(d["subgroup"])]
    fig, axes = plt.subplots(1, len(comps), figsize=(2.6 * len(comps) + 1.8, 3.2), sharey=True)
    for ax, cid in zip(np.atleast_1d(axes), comps):
        s = d[d.comparison == cid].set_index("subgroup").loc[labs]
        v = s["delta_within"].to_numpy()
        ax.barh(range(len(labs)), v, color=[POS if x >= 0 else NEG for x in v], height=0.7)
        ax.axvline(0, color=INK2, lw=0.8)
        ax.set_title(cid, fontsize=9, loc="left", color=INK)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Δ within subgroup (nats)")
    ax0 = np.atleast_1d(axes)[0]
    n = d[d.comparison == comps[0]].set_index("subgroup").loc[labs, "n_rows"]
    ax0.set_yticks(range(len(labs)))
    ax0.set_yticklabels([f"{lab} (n={k:,})" for lab, k in zip(labs, n)])
    ax0.invert_yaxis()
    fig.tight_layout()
    fig.savefig(FIG / "pilot_subgroup_delta.png", dpi=200)
    plt.close(fig)


def per_fold_and_match() -> None:
    f = pd.read_csv(PILOT / "pilot_per_fold.csv")
    m = pd.read_csv(PILOT / "pilot_per_match_delta.csv")
    comps = list(dict.fromkeys(f["comparison"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    for j, cid in enumerate(comps):
        s = f[f.comparison == cid]
        axes[0].plot(s["fold"] + (j - 1) * 0.12, s["delta"], "o", ms=6, mec="white", mew=1,
                     color=["#257de0", "#f47230", "#00b894"][j], label=cid)
    axes[0].axhline(0, color=INK2, lw=0.8)
    axes[0].set_xticks(range(5))
    axes[0].set_xlabel("outer fold v")
    axes[0].set_ylabel("Δ strict log loss (nats)")
    axes[0].legend(frameon=False, fontsize=7)
    axes[0].set_title("Per fold", fontsize=9, loc="left", color=INK)
    data = [m[m.comparison == c]["delta"].to_numpy() for c in comps]
    bp = axes[1].boxplot(data, orientation="horizontal", widths=0.5, patch_artist=True, showfliers=True,
                         flierprops={"ms": 2, "mfc": INK2, "mec": "none"}, medianprops={"color": INK})
    for b, col in zip(bp["boxes"], ["#257de0", "#f47230", "#00b894"]):
        b.set_facecolor(col)
        b.set_alpha(0.35)
        b.set_edgecolor(col)
    axes[1].axvline(0, color=INK2, lw=0.8)
    axes[1].set_yticks(range(1, len(comps) + 1))
    axes[1].set_yticklabels(comps)
    axes[1].set_xlabel("per-match Δ (nats; 304 matches)")
    axes[1].set_title("Per match", fontsize=9, loc="left", color=INK)
    axes[1].grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG / "pilot_per_fold_match.png", dpi=200)
    plt.close(fig)


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    forest()
    per_class()
    subgroups()
    per_fold_and_match()
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
