"""Figures for the complete Experiment 10 report (reads results/.../final/*.csv only; no model is loaded).

Writes results/temporal_features_experiment10_2026-12-15/report_final/figures/*.png.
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

FIN = D.OUT_DIR / "final"
FIG = D.OUT_DIR / "report_final" / "figures"
INK, INK2, GRID, BAND = "#191919", "#666666", "#e7e7e7", "#efefef"
POS, NEG = "#257de0", "#e0494b"
FAM_COL = {"MLR": "#257de0", "XGB": "#f47230", "MLP": "#00b894", "LSTM": "#6a4ce2", "MARKOV": "#666666",
           "T-MARKOV": "#666666"}
FAMS = ["MLR", "XGB", "MLP", "LSTM"]
DELTA = 0.002
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)


def forest() -> None:
    c = pd.read_csv(FIN / "confirmatory_comparisons.csv").dropna(subset=["delta"]).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.0, 0.5 * len(c) + 1.0))
    ax.axvspan(-DELTA, DELTA, color=BAND, zorder=0, label=f"equivalence margin ±{DELTA}")
    ax.axvline(0, color=INK2, lw=0.8)
    n = len(c)
    for i, r in c.iterrows():
        yy = n - 1 - i
        col = FAM_COL[r.family]
        ax.plot([r.ci95_lo, r.ci95_hi], [yy, yy], color=col, lw=1.2)
        ax.plot([r.ci90_lo, r.ci90_hi], [yy, yy], color=col, lw=3.5, solid_capstyle="round")
        ax.plot(r.delta, yy, "o", ms=7, color=col, mec="white", mew=1.5, zorder=3)
        ph = r.get("p_holm", np.nan)
        ax.annotate(f"{r.delta:+.4f}  (Holm p={ph:.3f})" if pd.notna(ph) else f"{r.delta:+.4f}",
                    (r.ci95_hi, yy), xytext=(6, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(c["comparison"])[::-1])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ strict log loss (nats per row); > 0: temporal features help")
    ax.set_xlim(min(c.ci95_lo.min(), -DELTA) * 1.3 - 0.001, c.ci95_hi.max() * 1.55)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    save(fig, "confirmatory_forest.png")


def by_window() -> None:
    conf = pd.read_csv(FIN / "confirmatory_comparisons.csv")
    desc = pd.read_csv(FIN / "descriptive_comparisons.csv")
    rows = []
    for m in FAMS:
        for w in (1, 2, 5):
            for tag, lab in (("T", "Δ_T (no S)"), ("T|S", "Δ_T|S (with S-GEO)")):
                cid = f"C{1 if tag == 'T' else 2}({m})" if w == 5 else f"D_{tag}({m},H{w})"
                src = conf if w == 5 else desc
                r = src[src.comparison == cid]
                if len(r) and pd.notna(r.iloc[0].get("delta")):
                    r = r.iloc[0]
                    rows.append({"family": m, "w": w, "panel": lab, "delta": r.delta, "lo": r.ci95_lo, "hi": r.ci95_hi})
    d = pd.DataFrame(rows)
    if d.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), sharey=True)
    for ax, lab in zip(axes, ("Δ_T (no S)", "Δ_T|S (with S-GEO)")):
        for j, m in enumerate(FAMS):
            s = d[(d.panel == lab) & (d.family == m)].sort_values("w")
            if s.empty:
                continue
            x = np.array([{1: 0, 2: 1, 5: 2}[w] for w in s.w]) + (j - 1.5) * 0.09
            ax.errorbar(x, s.delta, yerr=[s.delta - s.lo, s.hi - s.delta], fmt="o-", ms=5, lw=1.4, capsize=0,
                        color=FAM_COL[m], mec="white", label=m)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axhspan(-DELTA, DELTA, color=BAND, zorder=0)
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["H1", "H2", "H5"])
        ax.set_title(lab, fontsize=9, loc="left", color=INK)
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Δ strict log loss (nats)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    save(fig, "delta_by_window.png")


def per_class_heat() -> None:
    d = pd.read_csv(FIN / "per_class_delta_confirmatory.csv")
    if d.empty:
        return
    piv = d.pivot(index="class", columns="comparison", values="nll_contribution_delta") * 1000
    order = d.drop_duplicates("class").sort_values("support", ascending=False)["class"]
    cols = [c for c in [f"C{i}({m})" for m in FAMS for i in (1, 2)] if c in piv.columns]
    piv = piv.loc[order, cols]
    v = np.nanmax(np.abs(piv.to_numpy()))
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 2.2, 5.2))
    im = ax.imshow(piv.to_numpy(), cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=40, ha="right")
    ax.set_yticks(range(len(piv)))
    ax.set_yticklabels(piv.index)
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            x = piv.iat[i, j]
            ax.text(j, i, f"{x:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if abs(x) > 0.6 * v else INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("contribution to Δ (millinats); blue: T helps")
    save(fig, "per_class_contribution_heatmap.png")


def subgroups() -> None:
    d = pd.read_csv(FIN / "subgroup_delta_descriptive.csv")
    if d.empty:
        return
    labs = list(dict.fromkeys(d["subgroup"]))
    cols = [c for c in [f"C{i}({m})" for m in FAMS for i in (1, 2)] if c in set(d.comparison)]
    piv = d.pivot(index="subgroup", columns="comparison", values="delta_within").loc[labs, cols]
    n = d[d.comparison == cols[0]].set_index("subgroup").loc[labs, "n_rows"]
    v = np.nanmax(np.abs(piv.to_numpy()))
    fig, ax = plt.subplots(figsize=(1.0 * len(cols) + 3.6, 3.6))
    im = ax.imshow(piv.to_numpy(), cmap="RdBu", vmin=-v, vmax=v, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=40, ha="right")
    ax.set_yticks(range(len(labs)))
    ax.set_yticklabels([f"{lab} (n={k:,})" for lab, k in zip(labs, n)])
    ax.grid(False)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            x = piv.iat[i, j]
            ax.text(j, i, f"{x:.3f}", ha="center", va="center", fontsize=6.5, color="white" if abs(x) > 0.6 * v else INK)
    cb = fig.colorbar(im, ax=ax, shrink=0.8)
    cb.set_label("Δ within subgroup (nats)")
    save(fig, "subgroup_heatmap.png")


def per_match() -> None:
    m = pd.read_csv(FIN / "per_match_delta_confirmatory.csv")
    if m.empty:
        return
    cols = [c for c in [f"C{i}({f})" for f in FAMS for i in (1, 2)] if c in set(m.comparison)]
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    data = [m[m.comparison == c]["delta"].to_numpy() for c in cols]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.55, patch_artist=True,
                    flierprops={"ms": 2, "mfc": INK2, "mec": "none"}, medianprops={"color": INK})
    for b, c in zip(bp["boxes"], cols):
        col = FAM_COL[c.split("(")[1][:-1]]
        b.set_facecolor(col)
        b.set_alpha(0.35)
        b.set_edgecolor(col)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(1, len(cols) + 1))
    ax.set_yticklabels(cols)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("per-match Δ strict log loss (nats; 304 matches)")
    save(fig, "per_match_boxplots.png")


def reliability() -> None:
    b = pd.read_csv(FIN / "calibration_bins.csv")
    b = b[(b.kind == "top") & (b.replicate == 0)]
    cfgs = ["H5", "H5+T", "H5+S-GEO", "H5+S+T"]
    for fam in ("XGB", "MLR"):
        s = b[b.family == fam]
        if s.empty:
            continue
        fig, axes = plt.subplots(2, 4, figsize=(10.0, 4.6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
        for j, cfg in enumerate(cfgs):
            t = s[s.configuration == cfg]
            ax, axh = axes[0, j], axes[1, j]
            if t.empty:
                ax.set_visible(False)
                axh.set_visible(False)
                continue
            ax.plot([0, 1], [0, 1], color=INK2, lw=0.8, ls="--")
            ax.plot(t.mean_predicted, t.observed, "o-", ms=4, lw=1.4, color=FAM_COL[fam], mec="white")
            ece = float((t.n / t.n.sum() * (t.observed - t.mean_predicted).abs()).sum())
            ax.set_title(f"{fam}|{cfg}\nECE {ece:.4f}", fontsize=8.5, loc="left", color=INK)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            axh.bar(t.mean_predicted, t.n / t.n.sum(), width=0.05, color=FAM_COL[fam], alpha=0.6)
            axh.set_xlabel("top-class confidence")
            if j == 0:
                ax.set_ylabel("observed accuracy")
                axh.set_ylabel("share of rows")
        save(fig, f"reliability_{fam}.png")
        # gap plot: observed - predicted per bin (where differences are visible)
        fig, ax = plt.subplots(figsize=(6.6, 3.0))
        for cfg, mk, col in zip(cfgs, ["o", "s", "D", "^"], ["#257de0", "#f47230", "#00b894", "#6a4ce2"]):
            t = s[(s.configuration == cfg) & (s.n >= 200)]
            if len(t):
                ax.plot(t.mean_predicted, t.observed - t.mean_predicted, marker=mk, ms=4, lw=1.2, label=cfg,
                        color=col, mec="white")
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xlabel("top-class confidence (bin mean)")
        ax.set_ylabel("observed − predicted")
        ax.legend(frameon=False, fontsize=8)
        save(fig, f"reliability_gap_{fam}.png")


def seeds() -> None:
    s = pd.read_csv(FIN / "neural_seed_variability.csv")
    s = s[s.replicate.astype(str).isin(["0", "1", "2"])]
    if s.empty:
        return
    comps = list(dict.fromkeys(s.comparison))
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(comps) + 1.0))
    for i, c in enumerate(comps):
        t = s[s.comparison == c]
        col = FAM_COL[c.split("(")[1][:-1]]
        ax.plot(t.delta, [len(comps) - 1 - i] * len(t), "o", ms=6, color=col, mec="white", alpha=0.9)
        for _, r in t.iterrows():
            ax.annotate(f"r{r.replicate}", (r.delta, len(comps) - 1 - i), xytext=(0, 6), textcoords="offset points",
                        ha="center", fontsize=6.5, color=INK2)
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels(comps[::-1])
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ strict log loss per matched seed replicate (nats)")
    save(fig, "neural_seed_variability.png")


def e3_designc_tmarkov() -> None:
    d = pd.read_csv(FIN / "descriptive_comparisons.csv")
    d = d[d.kind.isin(["E3", "design C", "T-MARKOV"]) & d["delta"].notna()] if "delta" in d else d.iloc[0:0]
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(7.0, 0.42 * len(d) + 1.0))
    for i, r in enumerate(d.itertuples()):
        yy = len(d) - 1 - i
        ax.plot([r.ci95_lo, r.ci95_hi], [yy, yy], color=INK2, lw=1.2)
        ax.plot(r.delta, yy, "o", ms=6, color=POS if r.delta >= 0 else NEG, mec="white")
        ax.annotate(f"{r.delta:+.4f}", (max(r.ci95_hi, r.delta), yy), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=7.5)
    ax.set_yticks(range(len(d)))
    ax.set_yticklabels(list(d.comparison)[::-1], fontsize=8)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Δ strict log loss (nats); descriptive, uncorrected")
    save(fig, "e3_designc_tmarkov.png")


def unified() -> None:
    u = D.OUT_DIR / "final" / "unified_comparison.csv"
    if not u.exists():
        return
    d = pd.read_csv(u)
    d = d[d.window == 5]
    cfgs = ["H5", "H5+T", "H5+S", "H5+S+T"]
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    for j, m in enumerate(FAMS):
        s = d[d.family == m].set_index("input")
        xs = [i for i, c in enumerate(cfgs) if c in s.index]
        ax.plot(xs, [s.loc[cfgs[i], "strict_nll"] for i in xs], "o-", color=FAM_COL[m], label=m, mec="white", ms=6)
    ax.set_xticks(range(4))
    ax.set_xticklabels(cfgs)
    ax.set_ylabel("strict log loss (nats per row)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "unified_h5_inputs.png")


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (forest, by_window, per_class_heat, subgroups, per_match, reliability, seeds, e3_designc_tmarkov, unified):
        try:
            f()
        except Exception as exc:                       # report and continue: figures must not hide missing data
            print(f"figure {f.__name__} skipped: {type(exc).__name__}: {exc}")
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
