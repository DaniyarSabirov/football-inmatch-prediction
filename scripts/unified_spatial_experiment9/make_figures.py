"""Experiment-9 figures (static PNG + PDF for the report), generated ONLY from the verified evaluation tables.

Colour: one fixed categorical slot per model family (never cycled, never re-assigned by rank); magnitudes use a
single-hue sequential ramp; signed improvements use a two-hue diverging ramp with a neutral grey midpoint at 0.
Every multi-series figure has a legend; numbers are in nats unless stated.

Usage: python scripts/unified_spatial_experiment9/make_figures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

RES = ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09"
FIG = RES / "figures"
TAB = RES / "tables"
CLASSES = ["Pass", "Carry", "Ball Recovery", "Clearance", "Dribble", "Shot", "Miscontrol", "Dispossessed", "Pressure",
           "Duel", "Interception", "Block", "Goal Keeper", "Foul Committed", "50/50"]
# fixed family -> categorical slot (reference palette, light mode)
COL = {"XGB": "#257de0", "MLR": "#f47230", "MLP": "#00b894", "LSTM": "#f2a600", "RF-mix": "#ee7fac",
       "HNB-hist-T": "#008a17", "SMARKOV": "#6a4ce2", "HMM": "#ec4647", "RF-orig": "#ee7fac", "HNB-hist": "#008a17",
       "FusionHead": "#f2a600", "MARKOV": "#6a4ce2", "NB": "#008a17", "FREQ": "#666666", "HNB-gauss": "#008a17",
       "HNB-gauss-T": "#008a17"}
MARK = {"XGB": "o", "MLR": "s", "MLP": "D", "LSTM": "^", "RF-mix": "v", "HNB-hist-T": "P", "SMARKOV": "X", "HMM": "*"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#f4f8fd", "#257de0", "#0b3a73"])
DIV = LinearSegmentedColormap.from_list("div", ["#f47230", "#ededed", "#257de0"])
MAIN = ["XGB", "MLR", "MLP", "LSTM", "RF-mix", "HNB-hist-T"]

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
                     "lines.linewidth": 2, "savefig.dpi": 200, "savefig.bbox": "tight"})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    fig.savefig(FIG / f"{name}.pdf")
    plt.close(fig)
    print("figure", name)


def get(mc, v, c, m="strict_nll"):
    s = mc[(mc.variant == v) & (mc.configuration == c)][m]
    return float(s.iloc[0]) if len(s) else np.nan


def fig_families_by_window(mc):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for ax, suffix, title in ((axes[0], "", "history only: $H_w$"), (axes[1], "+S-GEO", "history + space: $H_w$+S-GEO")):
        for v in MAIN:
            ys = [get(mc, v, f"H{w}{suffix}") for w in (1, 2, 5)]
            if np.isfinite(ys).any():
                ax.plot([1, 2, 5], ys, marker=MARK[v], color=COL[v], label=v, markersize=6)
        if not suffix:
            for v, ls in (("MARKOV", "--"), ("NB", ":")):
                ys = [get(mc, v, f"H{w}") for w in (1, 2, 5)]
                ax.plot([1, 2, 5], ys, ls, color=COL[v], lw=1.5, label=f"{v} (original)")
        else:
            ys = [get(mc, "SMARKOV", f"H{w}+S-DISC-ZP") for w in (1, 2, 5)]
            ax.plot([1, 2, 5], ys, "--", marker=MARK["SMARKOV"], color=COL["SMARKOV"], lw=1.5, label="SMARKOV (+S-DISC-ZP)")
        ax.set_xticks([1, 2, 5], ["H1", "H2", "H5"])
        ax.set_title(title, color=TEXT)
        ax.set_xlabel("history window")
    axes[0].set_ylabel("strict out-of-fold log loss (nats)")
    ymax = np.nanmax([get(mc, v, f"H{w}") for v in MAIN for w in (1, 2, 5)])
    axes[0].set_ylim(0.9, min(1.35, ymax + 0.05))
    handles, labels = [], []
    for ax in axes:
        h, lab = ax.get_legend_handles_labels()
        for a, b in zip(h, lab):
            if b not in labels:
                handles.append(a)
                labels.append(b)
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.12))
    fig.text(0.5, 1.0, "Lower is better. HNB curves above the axis limit are listed in the tables.", ha="center", color=TEXT2, fontsize=8)
    save(fig, "fig01_families_by_window")


def fig_delta(imp):
    d = imp[imp.comparison.str.split("|").str[0].isin(MAIN)].copy()
    if d.empty:
        return
    d["variant"] = d.comparison.str.split("|").str[0]
    d["w"] = d.reference.str.extract(r"\|H(\d)")[0].astype(int)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9))
    # HNB is an order of magnitude worse (negative) and would compress every other family: reported as text
    off = [v for v in MAIN if v in set(d.variant) and v.startswith("HNB")]
    order = [v for v in MAIN if v in set(d.variant) and v not in off]
    for i, v in enumerate(order):
        for j, w in enumerate((1, 2, 5)):
            r = d[(d.variant == v) & (d.w == w)]
            if r.empty:
                continue
            r = r.iloc[0]
            x = i + (j - 1) * 0.25
            axes[0].errorbar(x, r.strict_nll_diff, yerr=[[r.strict_nll_diff - r.strict_nll_ci_low], [r.strict_nll_ci_high - r.strict_nll_diff]],
                             fmt=["o", "s", "^"][j], color=COL[v], ms=5, capsize=2, lw=1.2)
            axes[1].bar(x, r.relative_improvement_pct, width=0.22, color=COL[v], alpha=[0.45, 0.7, 1.0][j])
    for ax in axes:
        ax.set_xticks(range(len(order)), order)
        ax.axhline(0, color=TEXT2, lw=0.8)
    axes[0].set_ylim(0, None)
    axes[1].set_ylim(0, None)
    axes[0].set_ylabel(r"$\Delta L_{m,w}=L(H_w)-L(H_w$+S-GEO$)$ (nats)")
    axes[0].set_title("absolute improvement, 95 % match-bootstrap CI", color=TEXT)
    axes[1].set_ylabel(r"$R_{m,w}$ (%)")
    axes[1].set_title("relative improvement", color=TEXT)
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], marker=m, ls="", color=TEXT2) for m in "os^"] +
               [Rectangle((0, 0), 1, 1, color=TEXT2, alpha=a) for a in (0.45, 0.7, 1.0)],
               ["H1 (CI)", "H2 (CI)", "H5 (CI)", "H1 (%)", "H2 (%)", "H5 (%)"], loc="lower center", ncol=6,
               frameon=False, bbox_to_anchor=(0.5, -0.02))
    notes = []
    for v in off:
        rr = d[d.variant == v].sort_values("w")
        notes.append(f"{v} (off scale, worse with S-GEO): " + ", ".join(
            f"H{int(r.w)} {r.strict_nll_diff:+.3f} nats ({r.relative_improvement_pct:+.0f} %)" for r in rr.itertuples()))
    if notes:
        fig.text(0.5, 0.075, "; ".join(notes), ha="center", fontsize=7.5, color=TEXT2)
    fig.tight_layout(rect=(0, 0.11, 1, 1))
    save(fig, "fig02_spatial_improvement_by_family")


def fig_ranking(mc):
    cfgs = ["H5", "H5+S-GEO", "H5+S-GEO+S-VIS"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    vs = [v for v in ["XGB", "LSTM", "MLP", "RF-mix", "MLR", "HNB-hist-T", "RF-orig", "HNB-hist"] if np.isfinite(get(mc, v, "H5+S-GEO"))]
    vs = sorted(vs, key=lambda v: get(mc, v, "H5+S-GEO"))
    for j, c in enumerate(cfgs):
        vals = [get(mc, v, c) for v in vs]
        ax.scatter(vals, np.arange(len(vs)) + (j - 1) * 0.22, marker=["o", "s", "^"][j], color=[TEXT2, "#257de0", "#0b3a73"][j],
                   label=c, s=28, zorder=3)
    ax.set_yticks(range(len(vs)), vs)
    ax.invert_yaxis()
    ax.set_xlabel("strict log loss (nats); +inf values are not drawn")
    ax.legend(loc="upper right")
    ax.set_title("model ranking at H5 (sorted by H5+S-GEO)", color=TEXT)
    save(fig, "fig03_ranking_h5")


def fig_groups(cp):
    d = cp[cp.question.str.startswith("single group")].copy()
    if d.empty:
        return
    d["variant"] = d.comparison.str.split("|").str[0]
    d["group"] = d.comparison.str.split("+").str[-1]
    d["w"] = d.reference.str.extract(r"\|H(\d)")[0]
    vs = [v for v in MAIN if v in set(d.variant)]
    groups = ["S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=True)
    # colour range clipped at +-0.15 nats so the positive families are legible; HNB cells (down to about
    # -0.41) saturate, and every cell prints its exact value
    vmax = 0.15
    for ax, w in zip(axes, ("1", "2", "5")):
        M = np.full((len(vs), len(groups)), np.nan)
        for i, v in enumerate(vs):
            for j, g in enumerate(groups):
                r = d[(d.variant == v) & (d.group == g) & (d.w == w)]
                if len(r):
                    M[i, j] = r.strict_nll_diff.iloc[0]
        im = ax.imshow(M, cmap=DIV, vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(len(vs)):
            for j in range(len(groups)):
                if np.isfinite(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:+.3f}", ha="center", va="center", fontsize=7, color=TEXT)
        ax.set_xticks(range(len(groups)), [g.replace("S-", "").replace("DIRECTIONAL", "DIR.") for g in groups], rotation=30, ha="right")
        ax.set_title(f"$H_{w}$ $\\to$ $H_{w}$+group", color=TEXT)
        ax.grid(False)
    axes[0].set_yticks(range(len(vs)), vs)
    fig.colorbar(im, ax=axes, shrink=0.8, extend="both", label="improvement in strict log loss (nats)\n(colour clipped at $\\pm$0.15)")
    save(fig, "fig04_feature_groups")


def fig_ablation():
    p = RES / "exploratory_logo.csv"
    if not p.exists():
        return
    d = pd.read_csv(p)
    if "cost_nats" not in d:
        return
    d = d[d.status == "completed"]
    vs = [v for v in ["MLP", "LSTM", "RF-mix", "HNB-hist-T"] if v in set(d.variant)]
    if not vs:
        return
    groups = ["S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS"]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, v in enumerate(vs):
        r = d[d.variant == v].set_index("removed_group").reindex(groups)
        ax.bar(np.arange(len(groups)) + (i - len(vs) / 2 + 0.5) * 0.16, r.cost_nats, width=0.15, color=COL[v], label=v)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(range(len(groups)), groups)
    ax.set_ylabel("cost of removing the group (nats)")
    ax.set_title("leave-one-group-out from H5+S-GEO+S-VIS (exploratory)", color=TEXT)
    ax.legend(ncol=len(vs), loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    save(fig, "fig05_leave_one_group_out")


def fig_per_class(pc):
    vs = [v for v in MAIN if len(pc[(pc.variant == v) & (pc.configuration == "H5+S-GEO")])]
    if not vs:
        return
    M = np.full((len(vs), 15), np.nan)
    for i, v in enumerate(vs):
        a = pc[(pc.variant == v) & (pc.configuration == "H5")].sort_values("class_id").nll_contribution.to_numpy()
        b = pc[(pc.variant == v) & (pc.configuration == "H5+S-GEO")].sort_values("class_id").nll_contribution.to_numpy()
        if len(a) == 15 and len(b) == 15:
            M[i] = a - b
    vmax = np.nanmax(np.abs(M))
    fig, ax = plt.subplots(figsize=(10, 2.9))
    im = ax.imshow(M, cmap=DIV, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(15), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(vs)), vs)
    ax.grid(False)
    for i in range(len(vs)):
        for j in range(15):
            if np.isfinite(M[i, j]) and abs(M[i, j]) >= 0.004:
                ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=6.5, color=TEXT)
    fig.colorbar(im, ax=ax, label="NLL contribution reduction (nats)")
    ax.set_title("per-class contribution to the H5 $\\to$ H5+S-GEO improvement (sums to $\\Delta L_{m,5}$)", color=TEXT)
    save(fig, "fig06_per_class_improvement")


def fig_shot_pr(pr):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, c in zip(axes, ("H5", "H5+S-GEO")):
        for v in MAIN:
            r = pr[(pr.variant == v) & (pr.configuration == c)]
            if len(r):
                ax.plot(r.recall, r.precision, color=COL[v], label=v, lw=1.5)
        ax.set_title(c, color=TEXT)
        ax.set_xlabel("Shot recall")
    axes[0].set_ylabel("Shot precision")
    axes[1].legend(loc="upper right")
    save(fig, "fig07_shot_precision_recall")


def fig_calibration(bins):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, c in zip(axes, ("H5", "H5+S-GEO")):
        ax.plot([0, 1], [0, 1], color=TEXT2, lw=1, ls="--", label="perfect calibration")
        for v in MAIN + ["HNB-hist"]:
            r = bins[(bins.variant == v) & (bins.configuration == c) & (bins.kind == "top")]
            if len(r):
                ax.plot(r.mean_predicted, r.observed, marker="o", ms=3, color=COL[v], ls="-" if v != "HNB-hist" else ":",
                        label=v + (" (uncalibrated)" if v == "HNB-hist" else ""), lw=1.3)
        ax.set_title(f"top-class reliability, {c}", color=TEXT)
        ax.set_xlabel("mean predicted top-class probability")
    axes[0].set_ylabel("observed accuracy")
    axes[1].legend(loc="upper left", fontsize=7)
    save(fig, "fig08_calibration")


def fig_match_dist(pm):
    vs = [v for v in MAIN if len(pm[(pm.variant == v) & (pm.configuration == "H5+S-GEO")])]
    data = []
    for v in vs:
        a = pm[(pm.variant == v) & (pm.configuration == "H5")].set_index("match_id").strict_nll
        b = pm[(pm.variant == v) & (pm.configuration == "H5+S-GEO")].set_index("match_id").strict_nll
        data.append((a - b).dropna().to_numpy())
    if not data:
        return
    fig, ax = plt.subplots(figsize=(8, 3.4))
    parts = ax.violinplot(data, showmedians=True)
    for body, v in zip(parts["bodies"], vs):
        body.set_facecolor(COL[v])
        body.set_alpha(0.6)
    for k in ("cbars", "cmins", "cmaxes", "cmedians"):
        parts[k].set_color(TEXT2)
    ax.axhline(0, color=TEXT2, lw=0.8)
    ax.set_xticks(range(1, len(vs) + 1), [f"{v}\n{(d > 0).sum()}/{len(d)} improved" for v, d in zip(vs, data)])
    ax.set_ylabel("per-match improvement (nats)")
    ax.set_title("match-level improvement H5 $\\to$ H5+S-GEO (304 matches)", color=TEXT)
    save(fig, "fig09_match_level_improvement")


def fig_time(tt):
    if tt.empty:
        return
    g = tt.groupby(["variant"]).seconds.sum().sort_values() / 3600
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(g.index, g.values, color=[COL.get(v, TEXT2) for v in g.index])
    for i, v in enumerate(g.values):
        ax.text(v, i, f" {v:.1f} h", va="center", fontsize=7, color=TEXT)
    ax.set_xscale("log")
    ax.set_xlabel("total fold training time (hours, log scale; all configurations, all folds)")
    ax.set_title("training time by variant (re-used experiment-8 times included)", color=TEXT)
    save(fig, "fig10_training_time")


def fig_coverage(cov):
    d = cov[cov.matrix == "continuous"]
    piv = d.pivot(index="feature_configuration", columns="variant", values="status")
    order_v = [v for v in ["FREQ", "MARKOV", "NB", "MLR", "XGB", "MLP", "LSTM", "FusionHead", "RF-orig", "RF-mix",
                           "HNB-hist", "HNB-gauss", "HNB-hist-T", "HNB-gauss-T", "SMARKOV", "HMM"] if v in piv.columns]
    piv = piv[order_v]
    piv = piv.reindex([c for c in pd.read_csv(TAB / "feature_configuration_registry.csv").name if c in piv.index])
    code = {"completed": 3, "reused (experiment 8)": 2, "reused (unified benchmark)": 2, "pending": 1, "not_applicable": 0}
    M = piv.apply(lambda col: col.map(lambda s: code.get(s, 4 if str(s).startswith("failed") else 1))).to_numpy(float)
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#f2f2f2", "#f2a600", "#9cc3ef", "#257de0", "#ec4647"])
    fig, ax = plt.subplots(figsize=(8.5, 8))
    ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=4.5, aspect="auto")
    ax.set_xticks(range(len(order_v)), order_v, rotation=60, ha="right")
    ax.set_yticks(range(len(piv)), piv.index, fontsize=7)
    ax.grid(False)
    for x in np.arange(-0.5, len(order_v)):
        ax.axvline(x, color="white", lw=1.5)
    for yy in np.arange(-0.5, len(piv)):
        ax.axhline(yy, color="white", lw=1.5)
    labels = ["not applicable", "pending", "re-used (verified)", "trained in experiment 9", "failed"]
    ax.legend([Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(5)], labels, loc="upper center",
              bbox_to_anchor=(0.5, -0.12), ncol=3)
    ax.set_title("coverage of the continuous model x feature matrix", color=TEXT)
    save(fig, "fig11_coverage_matrix")


def box(ax, x, y, w, h, text, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=color, ec=TEXT2, lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7.5, color=TEXT)


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops={"arrowstyle": "->", "color": TEXT2, "lw": 1.2})


def fig_architectures():
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax in axes:
        ax.set_xlim(0, 12)
        ax.set_ylim(0, 6.4)
        ax.axis("off")
    a = axes[0]
    box(a, 0.1, 4.3, 3.6, 1.1, "one-hot($H_w$)\n15 + 16(w-1) columns", "#e8f1fc")
    box(a, 0.1, 2.2, 3.6, 1.1, "$\\phi(s_t)$: impute, missing\nindicators, standardise", "#e6f7f2")
    box(a, 4.6, 3.3, 2.9, 1.1, "Linear 128\nReLU, dropout 0.1", "#f2f2f2")
    box(a, 4.6, 1.5, 2.9, 1.1, "Linear 64\nReLU, dropout 0.1", "#f2f2f2")
    box(a, 8.4, 1.5, 3.4, 1.1, "Linear 15 logits\nsoftmax (inference)", "#fdf0e8")
    arrow(a, 3.7, 4.85, 4.6, 4.0)
    arrow(a, 3.7, 2.75, 4.6, 3.6)
    arrow(a, 6.05, 3.3, 6.05, 2.6)
    arrow(a, 7.5, 2.05, 8.4, 2.05)
    a.text(0.1, 6.0, "MLP: input $x_t=[\\mathrm{onehot}(H_w);\\,\\phi(s_t)]$", fontsize=10, color=TEXT)
    b = axes[1]
    box(b, 0.1, 4.3, 3.6, 1.1, "$e_{t-w+1},\\dots,e_t$\none-hot over 16 symbols", "#e8f1fc")
    box(b, 4.4, 4.3, 3.4, 1.1, "2-layer LSTM, 64 units\n$h_0=c_0=0$ per window", "#fdf5e0")
    box(b, 0.1, 2.2, 3.6, 1.1, "$\\phi(s_t)$\n(current snapshot only)", "#e6f7f2")
    box(b, 4.4, 2.2, 3.4, 1.1, "$u_t=[h_t;\\,\\phi(s_t)]$", "#f2f2f2")
    box(b, 8.5, 2.2, 3.4, 1.1, "Linear 64, ReLU, dropout\nLinear 15 logits", "#fdf0e8")
    arrow(b, 3.7, 4.85, 4.4, 4.85)
    arrow(b, 6.1, 4.3, 6.1, 3.3)
    arrow(b, 3.7, 2.75, 4.4, 2.75)
    arrow(b, 7.8, 2.75, 8.5, 2.75)
    b.text(0.1, 6.0, "LSTM late fusion ($h_t$ = top-layer state after $e_t$)", fontsize=10, color=TEXT)
    b.text(0.1, 1.2, "FusionHead (spatial-only cells): the same head on $\\phi(s_t)$ alone (not an LSTM).", fontsize=8, color=TEXT2)
    save(fig, "fig12_architectures")


def fig_pitch():
    feats = pd.read_parquet(ROOT / "data/interim/spatial_features_experiment8/spatial_features.parquet",
                            columns=["actor_x", "actor_y", "actor_pitch_zone", "opponents_within_5m"])
    rng = np.random.default_rng(13)
    s = feats.iloc[rng.choice(len(feats), 4000, replace=False)]
    fig, ax = plt.subplots(figsize=(8, 5.4))
    ax.add_patch(Rectangle((0, 0), 105, 68, fc="#f7fbf5", ec=TEXT2, lw=1.2))
    for x in (35, 70):
        ax.axvline(x, color=TEXT2, lw=1, ls="--")
    for y in (15.3, 52.7):
        ax.axhline(y, color=TEXT2, lw=1, ls="--")
    q = np.where(s.opponents_within_5m.isna(), 3, np.minimum(s.opponents_within_5m.fillna(0), 2)).astype(int)
    cols = ["#9cc3ef", "#257de0", "#0b3a73", "#bbbbbb"]
    names = ["0 opponents within 5 m", "1 opponent", ">= 2 opponents", "missing (orientation unresolved)"]
    for lv in range(4):
        m = q == lv
        ax.scatter(s.actor_x[m], s.actor_y[m], s=4, color=cols[lv], label=names[lv], alpha=0.7)
    for z in range(9):
        t, c = divmod(z, 3)
        ax.text([17.5, 52.5, 87.5][t], [7.6, 34, 60.4][c], f"zone {z}", ha="center", va="center", fontsize=8,
                color=TEXT, bbox={"fc": "white", "ec": "none", "alpha": 0.7})
    ax.set_xlim(-2, 107)
    ax.set_ylim(-2, 70)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x (m), actor team attacks to the right")
    ax.set_ylabel("y (m)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, markerscale=3)
    ax.set_title("S-DISC: 3 x 3 zones (S-DISC-ZONE) and local pressure levels (S-DISC-PRESS); 4,000 random rows", color=TEXT)
    save(fig, "fig13_pitch_sdisc")


def safe(fn, *a):
    try:
        fn(*a)
    except Exception as exc:                                   # noqa: BLE001
        print(f"figure {fn.__name__} FAILED: {type(exc).__name__}: {exc}")
        FAILED.append(fn.__name__)


FAILED: list[str] = []


def main():
    mc = pd.read_csv(RES / "model_comparison.csv")
    cp = pd.read_csv(RES / "comparisons.csv")
    imp = cp[cp.question == "D_spatial (H_w -> H_w+S-GEO)"]
    pc = pd.read_csv(RES / "per_class_metrics.csv")
    safe(fig_families_by_window, mc)
    safe(fig_delta, imp)
    safe(fig_ranking, mc)
    safe(fig_groups, cp)
    safe(fig_ablation)
    safe(fig_per_class, pc)
    safe(fig_shot_pr, pd.read_csv(TAB / "shot_pr_curves.csv"))
    safe(fig_calibration, pd.read_csv(TAB / "calibration_bins.csv"))
    safe(fig_match_dist, pd.read_csv(TAB / "per_match_nll.csv"))
    safe(fig_time, pd.read_csv(TAB / "training_time.csv"))
    safe(fig_coverage, pd.read_csv(TAB / "coverage_matrix_final.csv"))
    safe(fig_architectures)
    safe(fig_pitch)
    for src in ("pitch_snapshot_examples.png", "pitch_local_radii.png", "pitch_directional_geometry.png", "pitch_hulls.png"):
        p = ROOT / "results/spatial_features_experiment8_2026-12-08/figures" / src
        if p.exists():
            (FIG / f"exp8_{src}").write_bytes(p.read_bytes())


if __name__ == "__main__":
    main()
    if FAILED:
        sys.exit(f"failed figures: {FAILED}")
