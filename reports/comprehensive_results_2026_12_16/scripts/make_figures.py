"""Figures for the comprehensive results report (read-only; generated from verified result artefacts).

Run after build_master_results.py. Writes reports/comprehensive_results_2026_12_16/figures/*.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1]
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)
E9 = ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09"
E10 = ROOT / "results/temporal_features_experiment10_2026-12-15"
PAL = {"MLR": "#257de0", "XGB": "#f47230", "MLP": "#00b894", "LSTM-fusion": "#6a4ce2", "LSTM": "#6a4ce2",
       "MARKOV": "#6b7280", "RF-mix": "#c2410c", "HNB-hist-T": "#a16207", "NB": "#a16207", "T-MARKOV": "#334155",
       "HMM": "#9ca3af", "FREQ": "#111827"}
INK, MUTED, GRID = "#1f2937", "#6b7280", "#e5e7eb"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 200, "savefig.bbox": "tight"})
LL = r"strict log loss $\mathcal{L}$ (nats per row)"


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)


umc = pd.read_csv(OUT / "unified_main_comparison.csv").set_index("variant")
master = pd.read_csv(OUT / "master_results_all_models_all_variants.csv")
A = master[master.comparability_group.str.startswith("A") & master.is_unique_result]

# 1 ---------------------------------------------------------------- best configuration per variant (main protocol)
best = []
for v in umc.index:
    r = umc.loc[v].drop("family").astype(float)
    fin = r[np.isfinite(r)]
    if len(fin):
        best.append((v, fin.idxmin(), fin.min()))
best = sorted(best, key=lambda x: x[2])
fig, ax = plt.subplots(figsize=(7.2, 4.6))
y = np.arange(len(best))[::-1]
ax.hlines(y, 0.9, [b[2] for b in best], color=GRID, lw=2)
ax.scatter([b[2] for b in best], y, s=36, color=[PAL.get(b[0], "#475569") for b in best], zorder=3,
           edgecolor="white", linewidth=1.5)
for yi, (v, c, val) in zip(y, best):
    ax.text(min(val, 1.95) + 0.012, yi, f"{val:.4f}  ({c})", va="center", fontsize=7.5, color=INK)
ax.set_yticks(y, [b[0] for b in best])
ax.set_xlim(0.9, 1.78)
ax.set_xlabel(LL + r"; best finite configuration of each variant, $\downarrow$ better")
ax.axvline(umc.loc["FREQ", "none"], color=MUTED, ls=":", lw=1)
ax.text(umc.loc["FREQ", "none"] + 0.005, y[0] + 0.6, "FREQ", fontsize=7, color=MUTED)
save(fig, "fig01_best_per_variant.png")

# 2 ---------------------------------------------------------------- heatmap variant x configuration
cols = ["H1", "H2", "H5", "H1+S-GEO", "H2+S-GEO", "H5+S-GEO", "H5+S-GEO+S-VIS", "H1+T", "H2+T", "H5+T", "H1+S+T", "H2+S+T", "H5+S+T"]
rowsv = ["MARKOV", "T-MARKOV", "HMM", "NB", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T", "MLR", "RF-orig", "RF-mix",
         "XGB", "MLP", "LSTM-fusion"]
M = umc.loc[rowsv, cols].astype(float)
fig, ax = plt.subplots(figsize=(9.6, 5.0))
vals = M.to_numpy()
disp = np.where(np.isfinite(vals), np.clip(vals, 0.92, 1.30), np.nan)
im = ax.imshow(disp, cmap="Blues_r", vmin=0.92, vmax=1.30, aspect="auto")
for i in range(vals.shape[0]):
    for j in range(vals.shape[1]):
        v = vals[i, j]
        if np.isnan(v):
            txt, col = "–", MUTED
        elif np.isinf(v):
            txt, col = "∞", "#b91c1c"
        else:
            txt, col = f"{v:.3f}", ("white" if v < 1.0 else INK)
        ax.text(j, i, txt, ha="center", va="center", fontsize=6.8, color=col)
ax.set_xticks(range(len(cols)), cols, rotation=40, ha="right")
ax.set_yticks(range(len(rowsv)), rowsv)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
cb.set_label(LL + " (clipped at 1.30 for colour)")
save(fig, "fig02_heatmap_variant_configuration.png")

# 3 ---------------------------------------------------------------- history window (history only)
fig, ax = plt.subplots(figsize=(6.4, 3.8))
for v in ["MARKOV", "HMM", "NB", "MLR", "RF-mix", "XGB", "MLP", "LSTM-fusion"]:
    r = umc.loc[v, ["H1", "H2", "H5"]].astype(float)
    ax.plot([1, 2, 5], r.values, marker="o", ms=5, lw=2, color=PAL.get(v, "#475569"), label=v,
            markeredgecolor="white", markeredgewidth=1)
ax.set_xticks([1, 2, 5], ["H1", "H2", "H5"])
ax.set_xlabel("event-history window $w$ (sequential information only)")
ax.set_ylabel(LL)
ax.legend(ncol=2, fontsize=7.5, frameon=False)
save(fig, "fig03_history_window.png")

# 4 ---------------------------------------------------------------- spatial improvement with CI (exp 9 tests)
st = pd.read_csv(E9 / "tables/statistical_tests.csv")
sp = st[st.question.str.startswith("D_spatial")].copy()
sp["variant"] = sp.reference.str.split("|").str[0]
sp["w"] = sp.reference.str.split("|").str[1]
fig, ax = plt.subplots(figsize=(6.8, 3.8))
order = ["MLR", "XGB", "MLP", "LSTM", "RF-mix"]  # HNB-hist (negative, -2.83 to -2.85 nats) reported in text
off = {"H1": -0.25, "H2": 0, "H5": 0.25}
shade = {"H1": 0.45, "H2": 0.7, "H5": 1.0}
for i, v in enumerate(order):
    for w in ("H1", "H2", "H5"):
        r = sp[(sp.variant == v) & (sp.w == w)]
        if not len(r):
            continue
        r = r.iloc[0]
        c = PAL.get(v if v != "LSTM" else "LSTM-fusion", "#475569")
        ax.bar(i + off[w], r.strict_nll_diff, width=0.23, color=c, alpha=shade[w], edgecolor="white", linewidth=1)
        ax.errorbar(i + off[w], r.strict_nll_diff, yerr=[[r.strict_nll_diff - r.strict_nll_ci_low], [r.strict_nll_ci_high - r.strict_nll_diff]],
                    color=INK, lw=0.8, capsize=1.5)
ax.axhline(0, color=INK, lw=0.8)
ax.set_xticks(range(len(order)), order)
ax.set_ylabel(r"$\Delta\mathcal{L}_S = \mathcal{L}(H_w)-\mathcal{L}(H_w{+}S)$ (nats)")
ax.set_title("bars left→right: $w$ = 1, 2, 5; 95% match-bootstrap CI", fontsize=8, color=MUTED, loc="left")
ax.set_ylim(0, 0.18)
save(fig, "fig04_spatial_improvement.png")

# 5 ---------------------------------------------------------------- temporal confirmatory forest (+ bonferroni sens.)
cf = pd.read_csv(E10 / "final/confirmatory_comparisons.csv")
a6 = pd.read_csv(OUT / "tables/a6_inference_reproduction.csv").set_index("comparison")
fig, ax = plt.subplots(figsize=(6.6, 3.8))
yy = np.arange(len(cf))[::-1]
ax.axvspan(-0.002, 0.002, color="#f3f4f6", zorder=0)
for yi, (_, r) in zip(yy, cf.iterrows()):
    c = PAL[r["family"] if r["family"] != "LSTM" else "LSTM-fusion"]
    ax.hlines(yi, r.ci95_lo, r.ci95_hi, color=c, lw=1.2)
    ax.hlines(yi, r.ci90_lo, r.ci90_hi, color=c, lw=3.2)
    ax.plot(a6.loc[r.comparison, "posthoc_bonferroni_two_sided_lo"], yi, marker="|", ms=9, color=INK)
    ax.plot(r.delta, yi, "o", color=c, ms=6, markeredgecolor="white", markeredgewidth=1.2)
    ax.text(r.ci95_hi + 0.0005, yi, f"{r.delta:+.4f}", va="center", fontsize=7.5)
ax.axvline(0, color=INK, lw=0.8)
ax.axvline(0.002, color=MUTED, lw=0.8, ls=":")
ax.set_yticks(yy, cf.comparison)
ax.set_xlabel(r"$\Delta\mathcal{L}_T$ (C1) / $\Delta\mathcal{L}_{T|S}$ (C2), nats; thick 90% CI, thin 95% CI, | Bonferroni lower bound (post hoc)")
save(fig, "fig05_temporal_confirmatory.png")

# 6 ---------------------------------------------------------------- H, H+T, H+S, H+S+T per window
fig, axs = plt.subplots(1, 3, figsize=(9.6, 3.4), sharey=True)
for ax, w in zip(axs, ("H1", "H2", "H5")):
    for v in ["MLR", "XGB", "MLP", "LSTM-fusion"]:
        r = umc.loc[v, [w, f"{w}+T", f"{w}+S-GEO", f"{w}+S+T"]].astype(float)
        ax.plot(range(4), r.values, marker="o", ms=5, lw=2, color=PAL[v], label=v, markeredgecolor="white", markeredgewidth=1)
    ax.set_xticks(range(4), [w, f"{w}+T", f"{w}+S", f"{w}+S+T"], rotation=20)
    ax.set_title(f"$w$ = {w[1]}", fontsize=9, loc="left")
axs[0].set_ylabel(LL)
axs[-1].legend(frameon=False, fontsize=7.5)
save(fig, "fig06_sequential_spatial_temporal.png")

# 7 ---------------------------------------------------------------- feature groups: single-group gain at H5
fg = pd.read_csv(E9 / "tables/feature_group_comparison.csv")
fg = fg[(fg.window == 5) & fg.variant.isin(["MLR", "XGB", "MLP", "LSTM"])]
groups = ["S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS", "S-GEO", "S-GEO+S-VIS"]
fig, ax = plt.subplots(figsize=(7.6, 3.6))
for k, v in enumerate(["MLR", "XGB", "MLP", "LSTM"]):
    sub = fg[fg.variant == v].set_index("added")
    xs = np.arange(len(groups)) + (k - 1.5) * 0.2
    vals = [sub.loc[g, "strict_nll_diff"] if g in sub.index else np.nan for g in groups]
    ax.bar(xs, vals, width=0.19, color=PAL[v if v != "LSTM" else "LSTM-fusion"], label=v, edgecolor="white", linewidth=0.8)
ax.set_xticks(range(len(groups)), groups, rotation=15)
ax.set_ylabel(r"$\mathcal{L}(H_5)-\mathcal{L}(H_5{+}G)$ (nats)")
ax.legend(frameon=False, ncol=4, fontsize=7.5)
save(fig, "fig07_spatial_feature_groups.png")

# 8 ---------------------------------------------------------------- per-class F1 and AP (XGB path + Markov)
pc = pd.read_csv(E10 / "final/per_class_metrics.csv")
sel = [("MARKOV", "H5"), ("XGB", "H5"), ("XGB", "H5+T"), ("XGB", "H5+S-GEO"), ("XGB", "H5+S+T")]
classes = pc[(pc.family == "XGB") & (pc.configuration == "H5") & (pc.replicate == 0)].sort_values("class_id")["class"].tolist()
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
colors = ["#9ca3af", "#fdba74", "#fb923c", "#ea580c", "#9a3412"]
for k, (f, c) in enumerate(sel):
    s = pc[(pc.family == f) & (pc.configuration == c) & (pc.replicate == 0)].sort_values("class_id")
    yy = np.arange(len(classes))[::-1] + (2 - k) * 0.15
    axs[0].scatter(s["f1"], yy, s=16, color=colors[k], label=f"{f}|{c}", zorder=3)
    axs[1].scatter(s["average_precision"], yy, s=16, color=colors[k], zorder=3)
axs[0].set_yticks(np.arange(len(classes))[::-1], classes)
axs[0].set_xlabel("per-class F1 (argmax decision)")
axs[1].set_xlabel("per-class average precision (one-vs-rest)")
axs[0].legend(frameon=False, fontsize=7, loc="lower right")
save(fig, "fig08_per_class_f1_ap.png")

# 9 ---------------------------------------------------------------- shot AP by input set
fig, ax = plt.subplots(figsize=(6.4, 3.4))
m10 = pd.read_csv(E10 / "final/model_metrics.csv")
for v in ["MLR", "XGB", "MLP", "LSTM"]:
    s = m10[(m10.family == v) & (m10.replicate == 0)].set_index("configuration")
    vals = [s.loc[c, "shot_ap"] for c in ("H5", "H5+T", "H5+S-GEO", "H5+S+T")]
    ax.plot(range(4), vals, marker="o", lw=2, ms=5, color=PAL[v if v != "LSTM" else "LSTM-fusion"], label=v,
            markeredgecolor="white", markeredgewidth=1)
ax.axhline(0.01045, color=MUTED, ls=":", lw=1)
ax.text(3.05, 0.02, "Shot prevalence 0.0104", fontsize=7, color=MUTED, ha="right")
ax.set_xticks(range(4), ["H5", "H5+T", "H5+S", "H5+S+T"])
ax.set_ylabel("Shot average precision")
ax.legend(frameon=False, fontsize=7.5)
save(fig, "fig09_shot_ap.png")

# 10 ---------------------------------------------------------------- calibration: NB over-confidence vs XGB
cb9 = pd.read_csv(E9 / "tables/calibration_bins.csv")
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
panels = [("XGB", "H5+S-GEO"), ("HNB-hist", "H5+S-GEO"), ("HNB-hist-T", "H5+S-GEO")]
for ax, (v, c) in zip(axs, panels):
    s = cb9[(cb9.variant == v) & (cb9.configuration == c) & (cb9.kind == "top")]
    ax.plot([0, 1], [0, 1], color=MUTED, ls="--", lw=0.8)
    ax.plot(s.mean_predicted, s.observed, marker="o", ms=4, lw=1.6, color=PAL.get(v, "#a16207"))
    ax.set_title(f"{v}|{c}", fontsize=8.5, loc="left")
    ax.set_xlabel("top-class confidence")
axs[0].set_ylabel("observed accuracy")
save(fig, "fig10_calibration_examples.png")
print("figures:", sorted(p.name for p in FIG.glob("*.png")))
