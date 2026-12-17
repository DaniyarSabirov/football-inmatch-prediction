"""Build the figures and LaTeX result tables of the 2026-12-15 progress report.

Read-only with respect to the repository: it only READS existing result CSV files under
results/ and WRITES into reports/progress_2026_12_15/{figures,tables}/. No model is trained,
no dataset is rebuilt, no final-test data is touched.

Usage (from the repository root):
    .venv/bin/python reports/progress_2026_12_15/build_report_assets.py
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
TAB = OUT / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

R = ROOT / "results"
UNI = R / "unified_benchmark_audit_2026-12-07"
E8 = R / "spatial_features_experiment8_2026-12-08"
E9 = R / "unified_spatial_benchmark_experiment9_2026-12-09"
BASE = R / "canonical_baselines_actions15_360current_v1_2026-11-19"

CLASSES = ["Pass", "Carry", "Ball Recovery", "Clearance", "Dribble", "Shot", "Miscontrol",
           "Dispossessed", "Pressure", "Duel", "Interception", "Block", "Goal Keeper",
           "Foul Committed", "50/50"]

# Reference categorical palette (light mode), fixed order; text stays in neutral inks.
C1, C2, C3, C4, C5, C6, C7, C8 = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac",
                                  "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e5e5e5"
WIN_COL = {"H1": C1, "H2": C2, "H5": C3}
WIN_MARK = {"H1": "o", "H2": "s", "H5": "D"}

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "text.color": INK, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "savefig.bbox": "tight",
    "font.family": "serif",
})


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=170)
    plt.close(fig)


def f(x, d=4):
    if isinstance(x, str):
        return x
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "--"
    if math.isinf(x):
        return r"$+\infty$"
    return f"{x:.{d}f}"


# ---------------------------------------------------------------- data
uni = pd.read_csv(UNI / "model_comparison.csv")
e8 = pd.read_csv(E8 / "model_comparison.csv")
e8grp = pd.read_csv(E8 / "feature_group_ablation.csv")
e9 = pd.read_csv(E9 / "model_comparison.csv")
e9cmp = pd.read_csv(E9 / "comparisons.csv")
e9pc = pd.read_csv(E9 / "per_class_metrics.csv")
e9cm = pd.read_csv(E9 / "tables" / "confusion_matrices.csv")
e9time = pd.read_csv(E9 / "tables" / "training_time_summary.csv")
folds = pd.read_csv(BASE / "fold_counts.csv")

FAM_SHORT = {"Empirical Frequency": "FREQ", "Markov Chain": "MARKOV",
             "Multinomial Logistic Regression": "MLR", "XGBoost": "XGB",
             "Multilayer Perceptron": "MLP", "Long Short-Term Memory": "LSTM",
             "Random Forest": "RF", "Naive Bayes": "NB"}
uni["fam"] = uni.model_family.map(FAM_SHORT)

# ---------------------------------------------------------------- T1 class distribution
val_cols = [f"validation_n_{c}" for c in CLASSES]
counts = folds[val_cols].sum().to_numpy()
N = int(counts.sum())
assert N == 690147, N
dist = pd.DataFrame({"cls": CLASSES, "n": counts, "share": counts / N})
dist.to_csv(TAB / "class_distribution.csv", index=False)
lines = [r"\begin{tabular}{rlrr}", r"\toprule", r"Id & Class & Rows (targets) & Share (\%) \\",
         r"\midrule"]
for i, r in dist.iterrows():
    lines.append(f"{i} & {r.cls} & {int(r.n):,} & {100 * r.share:.2f} \\\\".replace("50/50", "50/50"))
lines += [r"\midrule", f" & Total & {N:,} & 100.00 \\\\", r"\bottomrule", r"\end{tabular}"]
(TAB / "class_distribution.tex").write_text("\n".join(lines))

# fold sizes
lines = [r"\begin{tabular}{crrrr}", r"\toprule",
         r"Outer fold & Train matches & Validation matches & Train rows & Validation rows \\",
         r"\midrule"]
for _, r in folds.iterrows():
    lines.append(f"{int(r.fold_id)} & {int(r.train_matches)} & {int(r.validation_matches)} & "
                 f"{int(r.train_rows):,} & {int(r.validation_rows):,} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "fold_sizes.tex").write_text("\n".join(lines))

fig, ax = plt.subplots(figsize=(6.4, 3.0))
order = np.argsort(-counts)
ax.barh([CLASSES[i] for i in order][::-1], (100 * counts / N)[order][::-1], color=C1, height=0.7)
for y, v in enumerate((100 * counts / N)[order][::-1]):
    ax.text(v + 0.4, y, f"{v:.2f}%", va="center", fontsize=7.5, color=INK2)
ax.set_xlabel("Share of the 690,147 canonical rows (target class $e_{t+1}$), %")
ax.set_xlim(0, 46)
ax.grid(axis="y", visible=False)
save(fig, "fig01_class_distribution")

# ---------------------------------------------------------------- T2 unified benchmark
fam_order = ["FREQ", "MARKOV", "MLR", "XGB", "MLP", "LSTM", "RF", "NB"]
fam_name = {"FREQ": "Empirical frequency", "MARKOV": "Markov chain (back-off)",
            "MLR": "Multinomial logistic regression", "XGB": "XGBoost", "MLP": "MLP",
            "LSTM": "LSTM", "RF": "Random forest (primary)", "NB": "Categorical naive Bayes"}
lines = [r"\begin{tabular}{llrrrrrrr}", r"\toprule",
         r"Family & Config. & Strict LL & Clipped LL & Brier & Acc. & Macro-F1 & Weighted-F1 & Shot AP \\",
         r"\midrule"]
for fam in fam_order:
    sub = uni[uni.fam == fam]
    for _, r in sub.iterrows():
        cfg = "--" if r.feature_configuration == "-" else r.feature_configuration
        lines.append(f"{fam_name[fam]} & {cfg} & {f(r.strict_nll)} & {f(r.clipped_nll)} & "
                     f"{f(r.brier)} & {f(r.accuracy)} & {f(r.macro_f1)} & {f(r.weighted_f1)} & "
                     f"{f(r.shot_ap)} \\\\")
    if fam != fam_order[-1]:
        lines.append(r"\addlinespace[2pt]")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "unified_benchmark.tex").write_text("\n".join(lines))

# history gains table
lines = [r"\begin{tabular}{lrrrrr}", r"\toprule",
         r"Family & $L(\mathrm{H1})$ & $L(\mathrm{H2})$ & $L(\mathrm{H5})$ & "
         r"$\Delta_{1\to2}$ & $\Delta_{2\to5}$ \\", r"\midrule"]
for fam in ["MARKOV", "MLR", "XGB", "MLP", "LSTM", "RF", "NB"]:
    s = uni[uni.fam == fam].set_index("feature_configuration").strict_nll
    d12 = s["H1"] - s["H2"]
    d25 = s["H2"] - s["H5"]
    lines.append(f"{fam_name[fam]} & {f(s['H1'])} & {f(s['H2'])} & {f(s['H5'])} & "
                 f"{f(d12)} & {f(d25) if np.isfinite(d25) else '--'} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "history_gains.tex").write_text("\n".join(lines))


def window_dotplot(metric, xlabel, name, logx=False):
    fams = ["MARKOV", "MLR", "XGB", "MLP", "LSTM", "RF", "NB"]
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    ys = np.arange(len(fams))[::-1]
    for w in ["H1", "H2", "H5"]:
        xs, yy, inf_y = [], [], []
        for y, fam in zip(ys, fams):
            v = uni[(uni.fam == fam) & (uni.feature_configuration == w)][metric].iloc[0]
            if np.isfinite(v):
                xs.append(v)
                yy.append(y + {"H1": 0.18, "H2": 0, "H5": -0.18}[w])
            else:
                inf_y.append(y + {"H1": 0.18, "H2": 0, "H5": -0.18}[w])
        ax.scatter(xs, yy, s=34, color=WIN_COL[w], marker=WIN_MARK[w], label=w, zorder=3,
                   edgecolor="white", linewidth=0.8)
        for y in inf_y:
            ax.annotate(r"$+\infty$ (2 zero rows)", xy=(ax.get_xlim()[1], y), fontsize=7,
                        color=INK2, va="center")
    fr = uni[uni.fam == "FREQ"][metric].iloc[0]
    ax.axvline(fr, color=INK2, lw=1, ls="--")
    ax.text(fr, len(fams) - 0.35, " FREQ", color=INK2, fontsize=7.5, va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels(fams)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)
    ax.legend(title="History window", ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0),
              fontsize=8, title_fontsize=8)
    return fig, ax


fig, ax = window_dotplot("strict_nll", "Strict out-of-fold log loss (nats; lower is better)", "x")
ax.set_xlim(1.03, 1.30)
# re-place infinity note for RF H5 at right edge
for t in list(ax.texts):
    if "zero rows" in t.get_text():
        t.remove()
ax.annotate(r"RF H5: $+\infty$ (2 rows with $p_{i,y_i}=0$)", xy=(1.215, 1 - 0.18), fontsize=7,
            color=INK2, va="center")
ax.texts  # FREQ line at 1.596 is outside this range -> note
for t in list(ax.texts):
    if t.get_text().strip() == "FREQ":
        t.remove()
ax.lines[0].remove() if ax.lines else None
ax.text(1.295, 6.45, "FREQ = 1.5962 (off scale)", ha="right", fontsize=7, color=INK2)
save(fig, "fig02_unified_logloss")

fig, ax = window_dotplot("macro_f1", "Macro-F1 over the fixed 15-class universe (higher is better)", "x")
for t in list(ax.texts):
    if "zero rows" in t.get_text():
        t.remove()
save(fig, "fig03_unified_macro_f1")

fig, ax = window_dotplot("shot_ap", "Shot average precision (higher is better; prevalence 0.0104)", "x")
for t in list(ax.texts):
    if "zero rows" in t.get_text():
        t.remove()
save(fig, "fig04_unified_shot_ap")

# ---------------------------------------------------------------- Experiment 8 tables
e8p = e8[e8.arm == "primary"].set_index(["family", "configuration"])
cfgs8 = ["H1", "H2", "H5", "S-GEO", "H1+S-ACTOR", "H1+S-LOCAL", "H1+S-DIRECTIONAL", "H1+S-SHAPE",
         "H1+S-VIS", "H1+S-GEO", "H2+S-GEO", "H5+S-GEO", "H5+S-VIS", "H5+S-GEO+S-VIS"]
lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & \multicolumn{4}{c}{XGBoost} & \multicolumn{4}{c}{MLR} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Configuration & LL & Acc. & Macro-F1 & Shot AP & LL & Acc. & Macro-F1 & Shot AP \\",
         r"\midrule"]
for c in cfgs8:
    x = e8p.loc[("XGB", c)]
    m = e8p.loc[("MLR", c)]
    lines.append(f"{c} & {f(x.strict_nll)} & {f(x.accuracy)} & {f(x.macro_f1)} & {f(x.shot_ap)} & "
                 f"{f(m.strict_nll)} & {f(m.accuracy)} & {f(m.macro_f1)} & {f(m.shot_ap)} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "exp8_models.tex").write_text("\n".join(lines))

# ---------------------------------------------------------------- Experiment 9 tables
e9p = e9[e9.arm == "primary"]
var_order = ["LSTM", "MLP", "XGB", "RF-mix", "RF-orig", "MLR", "MARKOV", "SMARKOV", "HMM", "NB",
             "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T", "FusionHead"]


def e9val(v, c, col="strict_nll"):
    s = e9p[(e9p.variant == v) & (e9p.configuration == c)]
    return s[col].iloc[0] if len(s) else float("nan")


cols9 = ["H1", "H5", "S-GEO", "H1+S-GEO", "H5+S-GEO", "H5+S-GEO+S-VIS"]
lines = [r"\begin{tabular}{l" + "r" * len(cols9) + "}", r"\toprule",
         "Variant & " + " & ".join(cols9) + r" \\", r"\midrule"]
for v in ["LSTM", "MLP", "XGB", "RF-mix", "RF-orig", "MLR", "MARKOV", "HMM", "NB", "HNB-hist",
          "HNB-hist-T", "FusionHead"]:
    lines.append(v + " & " + " & ".join(f(e9val(v, c)) for c in cols9) + r" \\")
lines += [r"\midrule", "FREQ (no input) & \\multicolumn{" + str(len(cols9)) + "}{l}{" +
          f(e9val("FREQ", "none")) + "}" + r" \\", r"\bottomrule", r"\end{tabular}"]
(TAB / "exp9_nll.tex").write_text("\n".join(lines))

# full metrics, H5 and H5+S-GEO
lines = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
         r"Variant & Config. & Strict LL & Brier & Acc. & Macro-F1 & W-F1 & Shot AP & Shot rec. & ECE \\",
         r"\midrule"]
for c in ["H5", "H5+S-GEO"]:
    sub = e9p[(e9p.configuration == c) & e9p.variant.isin(
        ["LSTM", "MLP", "XGB", "RF-mix", "MLR", "MARKOV", "HMM", "NB", "HNB-hist-T"])]
    sub = sub.sort_values("strict_nll")
    for _, r in sub.iterrows():
        lines.append(f"{r.variant} & {c} & {f(r.strict_nll)} & {f(r.brier)} & {f(r.accuracy)} & "
                     f"{f(r.macro_f1)} & {f(r.weighted_f1)} & {f(r.shot_ap)} & {f(r.shot_recall)} & "
                     f"{f(r.ece_top)} \\\\")
    if c == "H5":
        lines.append(r"\midrule")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "exp9_h5_full.tex").write_text("\n".join(lines))

# Delta_spatial table
ds = e9cmp[e9cmp.question.str.startswith("D_spatial")].copy()
ds["var"] = ds.reference.str.split("|").str[0]
ds["win"] = ds.reference.str.split("|").str[1]
keep = ["XGB", "MLR", "MLP", "LSTM", "RF-mix", "HNB-hist", "HNB-hist-T"]
lines = [r"\begin{tabular}{llrrrrrl}", r"\toprule",
         r"Variant & $w$ & $L(\mathrm{H}_w)$ & $L(\mathrm{H}_w{+}\text{S-GEO})$ & $\Delta_{\mathrm{spatial}}$ & "
         r"95\% CI & Rel. (\%) & Matches improved \\", r"\midrule"]
for v in keep:
    for w in ["H1", "H2", "H5"]:
        r = ds[(ds["var"] == v) & (ds.win == w)].iloc[0]
        lines.append(f"{v} & {w} & {f(r.reference_strict_nll)} & {f(r.comparison_strict_nll)} & "
                     f"{f(r.strict_nll_diff)} & [{f(r.strict_nll_ci_low)}, {f(r.strict_nll_ci_high)}] & "
                     f"{r.relative_improvement_pct:.1f} & {int(r.n_matches_improved)}/{int(r.n_matches)} \\\\")
    if v != keep[-1]:
        lines.append(r"\addlinespace[2pt]")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "exp9_delta_spatial.tex").write_text("\n".join(lines))

# fig: delta spatial
fig, ax = plt.subplots(figsize=(6.4, 3.0))
vs = ["XGB", "MLP", "LSTM", "RF-mix", "MLR"]
xpos = np.arange(len(vs))
for k, w in enumerate(["H1", "H2", "H5"]):
    vals, lo, hi = [], [], []
    for v in vs:
        r = ds[(ds["var"] == v) & (ds.win == w)].iloc[0]
        vals.append(r.strict_nll_diff)
        lo.append(r.strict_nll_diff - r.strict_nll_ci_low)
        hi.append(r.strict_nll_ci_high - r.strict_nll_diff)
    ax.bar(xpos + (k - 1) * 0.26, vals, width=0.24, color=WIN_COL[w], label=f"{w} → {w}+S-GEO",
           yerr=[lo, hi], ecolor=INK2, capsize=2, error_kw={"lw": 0.8})
ax.set_xticks(xpos)
ax.set_xticklabels(vs)
ax.set_ylabel(r"$\Delta_{\mathrm{spatial}}$ (nats; > 0 favours spatial)")
ax.grid(axis="x", visible=False)
ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8)
save(fig, "fig05_delta_spatial")

# fig: heatmap variant x configuration (strict NLL), Experiment 9
hm_cfg = ["H1", "H2", "H5", "S-GEO", "H1+S-GEO", "H2+S-GEO", "H5+S-GEO", "H5+S-GEO+S-VIS"]
hm_var = ["LSTM", "MLP", "XGB", "RF-mix", "RF-orig", "MLR", "MARKOV", "HMM", "NB", "HNB-hist-T"]
M = np.array([[e9val(v, c) for c in hm_cfg] for v in hm_var], dtype=float)
fig, ax = plt.subplots(figsize=(6.6, 3.9))
disp = np.where(np.isfinite(M), M, np.nan)
cmap = matplotlib.colormaps["Blues_r"].copy()
cmap.set_bad("#f2f2f2")
im = ax.imshow(np.clip(disp, 0.93, 1.30), cmap=cmap, vmin=0.93, vmax=1.30, aspect="auto")
for i in range(len(hm_var)):
    for j in range(len(hm_cfg)):
        v = M[i, j]
        if np.isnan(v):
            t = "n/a"
        elif np.isinf(v):
            t = "+inf"
        else:
            t = f"{v:.3f}"
        col = "white" if (np.isfinite(v) and v < 1.02) else INK
        ax.text(j, i, t, ha="center", va="center", fontsize=6.8, color=col)
ax.set_xticks(range(len(hm_cfg)))
ax.set_xticklabels(hm_cfg, rotation=30, ha="right")
ax.set_yticks(range(len(hm_var)))
ax.set_yticklabels(hm_var)
ax.grid(False)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("Strict log loss (clipped colour scale 0.93–1.30)", fontsize=7.5)
save(fig, "fig06_heatmap_exp9")

# fig: feature-group gains (Experiment 8)
g = e8grp[e8grp.kind == "add-one-group to H1"]
groups = ["S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS", "S-GEO"]
fig, ax = plt.subplots(figsize=(6.4, 2.8))
xp = np.arange(len(groups))
for k, (fam, col) in enumerate([("XGB", C1), ("MLR", C2)]):
    vals = [g[(g.family == fam) & (g.group == gr)].gain_vs_reference.iloc[0] for gr in groups]
    ax.bar(xp + (k - 0.5) * 0.36, vals, width=0.34, color=col, label=fam)
    for x, v in zip(xp + (k - 0.5) * 0.36, vals):
        ax.text(x, v + 0.002, f"{v:.3f}", ha="center", fontsize=6.8, color=INK2)
ax.set_xticks(xp)
ax.set_xticklabels([f"H1+{gr}" for gr in groups], rotation=20, ha="right")
ax.set_ylabel("Log-loss gain vs H1 (nats)")
ax.grid(axis="x", visible=False)
ax.legend(ncol=2, loc="upper left")
save(fig, "fig07_feature_groups_exp8")

# fig: confusion matrices XGB H5 vs XGB H5+S-GEO (row-normalised)
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.6))
for ax, cfg in zip(axes, ["H5", "H5+S-GEO"]):
    s = e9cm[(e9cm.variant == "XGB") & (e9cm.configuration == cfg)]
    C = np.zeros((15, 15))
    for _, r in s.iterrows():
        C[int(r.true_class_id), int(r.pred_class_id)] = r["count"]
    assert int(C.sum()) == 690147
    Rn = C / C.sum(axis=1, keepdims=True)
    ax.imshow(Rn, cmap="Blues", vmin=0, vmax=1)
    ax.set_title(f"XGBoost, {cfg}", fontsize=9)
    ax.set_xticks(range(15))
    ax.set_yticks(range(15))
    ax.set_xticklabels(range(15), fontsize=6.5)
    ax.set_yticklabels([f"{i} {c}" for i, c in enumerate(CLASSES)] if cfg == "H5" else [],
                       fontsize=6.5)
    ax.set_xlabel("Predicted class id (argmax)", fontsize=7.5)
    ax.grid(False)
    for i in range(15):
        for j in range(15):
            if Rn[i, j] >= 0.05:
                ax.text(j, i, f"{Rn[i, j]:.2f}"[1:] if Rn[i, j] < 1 else "1.0", ha="center",
                        va="center", fontsize=4.6, color="white" if Rn[i, j] > 0.5 else INK)
axes[0].set_ylabel("True class (row-normalised)", fontsize=7.5)
save(fig, "fig08_confusion_xgb")

# fig: per-class recall and AP XGB H5 vs H5+S-GEO
pc = e9pc[(e9pc.variant == "XGB") & e9pc.configuration.isin(["H5", "H5+S-GEO"])]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.4), sharey=True)
yp = np.arange(15)[::-1]
for ax, met, lab in zip(axes, ["f1", "average_precision"], ["F1 (argmax decisions)",
                                                              "Average precision (one-vs-rest)"]):
    for k, (cfg, col) in enumerate([("H5", C1), ("H5+S-GEO", C2)]):
        s = pc[pc.configuration == cfg].sort_values("class_id")
        ax.barh(yp + (0.5 - k) * 0.38, s[met], height=0.36, color=col, label=cfg)
    ax.set_xlabel(lab)
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(yp)
axes[0].set_yticklabels(CLASSES, fontsize=7.5)
axes[0].legend(loc="lower right", fontsize=7.5, title="XGBoost", title_fontsize=7.5)
save(fig, "fig09_per_class_xgb")

# per-class table for XGB H5 vs H5+S-GEO
lines = [r"\begin{tabular}{lrrrrrrrr}", r"\toprule",
         r" & & \multicolumn{3}{c}{XGBoost H5} & \multicolumn{3}{c}{XGBoost H5+S-GEO} & \\",
         r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
         r"Class & Support & Recall & F1 & AP & Recall & F1 & AP & $\Delta$NLL contr. \\", r"\midrule"]
a = pc[pc.configuration == "H5"].sort_values("class_id").reset_index(drop=True)
b = pc[pc.configuration == "H5+S-GEO"].sort_values("class_id").reset_index(drop=True)
for i in range(15):
    lines.append(f"{CLASSES[i]} & {int(a.support[i]):,} & {f(a.recall[i], 3)} & {f(a.f1[i], 3)} & "
                 f"{f(a.average_precision[i], 3)} & {f(b.recall[i], 3)} & {f(b.f1[i], 3)} & "
                 f"{f(b.average_precision[i], 3)} & {f(a.nll_contribution[i] - b.nll_contribution[i], 4)} \\\\")
lines += [r"\bottomrule", r"\end{tabular}"]
(TAB / "per_class_xgb.tex").write_text("\n".join(lines))

# fig: training time (Experiment 9, CPU wall-clock under contention)
t9 = e9time[e9time.source == "exp9"].copy()
t9 = t9.sort_values("mean_seconds_per_fold")
fig, ax = plt.subplots(figsize=(6.4, 2.9))
ax.barh(t9.variant, t9.mean_seconds_per_fold / 60, color=C1, height=0.65)
for y, v in enumerate(t9.mean_seconds_per_fold / 60):
    ax.text(v * 1.08, y, f"{v:.1f} min", va="center", fontsize=7, color=INK2)
ax.set_xscale("log")
ax.set_xlabel("Mean wall-clock per outer-fold task, Experiment 9 (minutes, log scale)")
ax.grid(axis="y", visible=False)
save(fig, "fig10_training_time_exp9")

# ---------------------------------------------------------------- Selected verified scalars
sc = {}
s = uni.set_index(["fam", "feature_configuration"]).strict_nll
sc["LSTM_H5"] = s[("LSTM", "H5")]
sc["XGB_H5"] = s[("XGB", "H5")]
sc["MLP_H5"] = s[("MLP", "H5")]
sc["MARKOV_H1"] = s[("MARKOV", "H1")]
sc["MLR_H1"] = s[("MLR", "H1")]
sc["FREQ"] = s[("FREQ", "-")]
pd.Series(sc).to_csv(TAB / "selected_scalars.csv")
print("assets written:", sorted(p.name for p in FIG.glob("*.pdf")), sorted(p.name for p in TAB.glob("*.tex")))
