"""Figures of the unified benchmark (static PDF + PNG for the report; light print theme).

Palette: validated reference categorical slots 1-3 (blue, orange, aqua) for the three window
configurations H1/H2/H5 (three series = all-pairs-safe set); one-hue blue ramp for magnitudes;
neutral grey for references. Thin marks, recessive grid, direct labels where few, legend always
present for >= 2 series. Every figure reads its numbers from the result CSVs.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.unified_benchmark.data import OUT_DIR  # noqa: E402

FIG = OUT_DIR / "figures"
SER = {"H1": "#257de0", "H2": "#f47230", "H5": "#00b894"}
MARK = {"H1": "o", "H2": "s", "H5": "D"}
TXT, TXT2, GRID, REF = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
FAM_ORDER = ["Empirical Frequency", "Naive Bayes", "Multinomial Logistic Regression", "Markov Chain", "Random Forest", "XGBoost",
             "Multilayer Perceptron", "Long Short-Term Memory"]
SHORT = {"Empirical Frequency": "Frequency", "Naive Bayes": "Naive Bayes", "Multinomial Logistic Regression": "MLR",
         "Markov Chain": "Markov chain", "Random Forest": "Random forest", "XGBoost": "XGBoost", "Multilayer Perceptron": "MLP",
         "Long Short-Term Memory": "LSTM"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": REF, "axes.labelcolor": TXT, "xtick.color": TXT2,
                     "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200})


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(FIG / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


XMAX = 1.17


def fig_logloss(mc):
    fams = [f for f in FAM_ORDER if f in set(mc.model_family)]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    y = {f: i for i, f in enumerate(fams[::-1])}
    off = {}
    inf_fams = set()                                                # families with a +inf note (drawn in the H5 slot)
    dy = {"H1": 0.18, "H2": 0.0, "H5": -0.18, "-": 0.0}          # small vertical offsets keep overlapping windows visible
    for h in ("H1", "H2", "H5"):
        s = mc[mc.feature_configuration == h]
        fin = s[np.isfinite(s.strict_nll) & (s.strict_nll <= XMAX)]
        ax.scatter(fin.strict_nll, [y[f] + dy[h] for f in fin.model_family], s=34, marker=MARK[h], color=SER[h], edgecolor="white",
                   linewidth=1.2, zorder=3, label=h)
        for _, r in s[np.isfinite(s.strict_nll) & (s.strict_nll > XMAX)].iterrows():
            off.setdefault(r.model_family, []).append(f"{h} {r.strict_nll:.3f}")
        for _, r in s[~np.isfinite(s.strict_nll)].iterrows():   # strict +inf: hollow marker at clipped value, labelled
            ax.scatter([r.clipped_nll], [y[r.model_family] + dy[h]], s=34, marker=MARK[h], facecolor="white", edgecolor=SER[h],
                       linewidth=1.4, zorder=3)
            ax.annotate(f"{h}: strict +∞ (hollow = clipped value)", (r.clipped_nll, y[r.model_family] + dy[h]),
                        xytext=(6, -3), textcoords="offset points", fontsize=7, color=TXT2)
            inf_fams.add(r.model_family)
    fr = mc[mc.model_family == "Empirical Frequency"]
    for _, r in fr.iterrows():
        off.setdefault(r.model_family, []).append(f"{r.strict_nll:.3f}")
    for fam, labels in off.items():
        ax.annotate(f"{SHORT[fam]} off scale: " + ", ".join(labels) + " →", (XMAX, y[fam] + (0.2 if fam in inf_fams else -0.2)), xytext=(-4, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=7, color=TXT2)   # family named: no row ambiguity
    ax.set_yticks(list(y.values()), [SHORT[f] for f in y])
    ax.set_xlabel("Strict out-of-fold log loss (nats, lower is better)")
    ax.set_xlim(1.04, XMAX)
    ax.legend(title="Window", ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.13), fontsize=8, title_fontsize=8)
    save(fig, "fig1_strict_log_loss_by_family_and_window")


def fig_paired(sc):
    s = sc[(sc.metric == "strict_nll") & (sc.purpose == "family vs XGBoost, same window")].copy()
    s["fam"] = s.model.str.split("|").str[0]
    s["h"] = s.model.str.split("|").str[1]
    order = ["MARKOV", "MLR", "NB", "RF", "MLP", "LSTM"]
    s["o"] = s.fam.map({f: i for i, f in enumerate(order)}) * 3 + s.h.map({"H1": 0, "H2": 1, "H5": 2})
    s = s.sort_values("o")
    lo_lim, hi_lim = -0.004, 0.012
    fig, ax = plt.subplots(figsize=(6.4, 0.26 * len(s) + 0.9))
    yy = np.arange(len(s))[::-1]
    ax.axvline(0, color=REF, lw=1)
    for yv, (_, r) in zip(yy, s.iterrows()):
        c = SER[r.h]
        if not np.isfinite(r.difference) or r.difference > hi_lim:
            txt = "+∞ (zero-probability rows)" if not np.isfinite(r.difference) else f"{r.difference:+.4f}"
            ax.annotate(f"{txt} →", (hi_lim, yv), xytext=(-4, 0), textcoords="offset points", ha="right", va="center", fontsize=7,
                        color=TXT2)
            continue
        hi = r.ci95_high if np.isfinite(r.ci95_high) else hi_lim
        ax.hlines(yv, max(r.ci95_low, lo_lim), min(hi, hi_lim), color=c, lw=2)
        ax.scatter([r.difference], [yv], s=28, marker=MARK[r.h], color=c, edgecolor="white", lw=1.2, zorder=3)
    ax.set_yticks(yy, [f"{r.fam} {r.h}" for _, r in s.iterrows()], fontsize=7.5)
    ax.set_xlim(lo_lim, hi_lim)
    ax.set_xlabel("Δ strict log loss vs XGBoost with the same window (nats; negative = better than XGBoost)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=SER[h], marker=MARK[h], lw=2, label=h) for h in ("H1", "H2", "H5")], title="Window",
              ncol=3, loc="lower right", fontsize=7.5, title_fontsize=7.5)
    ax.set_title("Paired match-level bootstrap: point estimate and 95 % interval", fontsize=8.5, color=TXT2)
    save(fig, "fig2_paired_differences_vs_xgboost")


def fig_reconciliation():
    r = pd.read_csv(OUT_DIR / "tables/row_count_reconciliation.csv")
    st = r.stage.astype(str)
    is_seq = st.str.contains("sequences", regex=False) & ~st.str.contains("transitions", regex=False)
    keep = r[~st.str.startswith("...") & ~is_seq & ~st.str.contains("removed", regex=False)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    yy = np.arange(len(keep))[::-1]
    ax.barh(yy, keep["count"], height=0.6, color="#338ced", edgecolor="white", lw=2)
    for yv, (_, row) in zip(yy, keep.iterrows()):
        ax.text(row["count"], yv, f" {row['count']:,}", va="center", fontsize=7.5, color=TXT)
    ax.set_yticks(yy, [s[:62] for s in keep.stage], fontsize=7.5)
    ax.set_xlabel("Count (Tier B, 304 development matches); companion records removed: 17,574")
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1e3:,.0f}k"))
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, keep["count"].max() * 1.18)
    save(fig, "fig3_row_count_reconciliation")


def fig_clipping():
    c = pd.read_csv(OUT_DIR / "tables/clipping_sensitivity.csv")
    c = c[c.config_id == "RF|H5"]
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    for (rule, g), col, mk in zip(c.groupby("rule"), ("#257de0", "#f47230"), ("o", "s")):
        g = g.sort_values("epsilon")
        ax.plot(g.epsilon, g.strict_nll, color=col, lw=2, marker=mk, ms=6, mec="white", mew=1.2, label=rule)
    ax.set_xscale("log")
    ax.set_xlabel("Clipping threshold ε")
    ax.set_ylabel("Log loss of RF H5 (nats)")
    ax.legend(fontsize=7.5, loc="lower left")   # upper left covered the eps = 1e-15 point
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.5f"))
    ax.set_title("Strict log loss = +∞ (2 zero rows); any finite value depends on the arbitrary ε", fontsize=8.5, color=TXT2)
    save(fig, "fig4_rf_clipping_sensitivity")


def fig_perclass():
    pc = pd.read_csv(OUT_DIR / "per_class_metrics.csv")
    cfg = [c for c in ["FREQ|-", "MARKOV|H1", "MARKOV|H2", "MARKOV|H5", "MLR|H5", "NB|H5", "XGB|H5", "MLP|H5", "LSTM|H5", "RF|H5"]
           if c in set(pc.config_id)]
    m = pc[pc.config_id.isin(cfg)].pivot_table(index="config_id", columns="class", values="f1", sort=False).reindex(cfg)
    cls = pc[pc.config_id == cfg[0]].sort_values("support", ascending=False)["class"].tolist()
    m = m[cls]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue", ["#f7fbff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    im = ax.imshow(m.to_numpy(), cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cls)), cls, rotation=50, ha="right", fontsize=7.5)
    ax.set_yticks(range(len(cfg)), cfg, fontsize=7.5)
    ax.grid(False)
    for i in range(len(cfg)):
        for j in range(len(cls)):
            v = m.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6, color="white" if v > 0.55 else TXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("F1 (argmax)", fontsize=8)
    ax.set_xlabel("True class (ordered by support)")
    save(fig, "fig5_per_class_f1")


def fig_reliability():
    r = pd.read_csv(OUT_DIR / "tables/reliability_shot.csv")
    cfg = [c for c in ["MARKOV|H5", "NB|H5", "XGB|H5", "LSTM|H5"] if c in set(r.config_id)]
    fig, axes = plt.subplots(1, len(cfg), figsize=(7.4, 2.4), sharey=True)
    sub = r[r.config_id.isin(cfg) & (r.n_rows >= 50)]
    lim = max(0.6, float(np.ceil(max(sub.mean_predicted_shot.max(), sub.observed_shot_rate.max()) * 10) / 10))   # no bin is clipped
    for ax, c in zip(np.atleast_1d(axes), cfg):
        g = r[(r.config_id == c) & (r.n_rows >= 50)]
        ax.plot([0, 1], [0, 1], color=REF, lw=1)
        ax.plot(g.mean_predicted_shot, g.observed_shot_rate, color="#257de0", lw=2, marker="o", ms=5, mec="white", mew=1.2)
        ax.set_title(c, fontsize=8.5)
        ax.set_xlabel("mean p(Shot)", fontsize=8)
        ax.set_xlim(0, lim)
        ax.set_ylim(0, lim)
    np.atleast_1d(axes)[0].set_ylabel("observed Shot rate", fontsize=8)
    fig.suptitle("Reliability of the Shot probability (bins with ≥ 50 rows; diagonal = perfect calibration)", fontsize=8.5, color=TXT2, y=1.04)
    save(fig, "fig6_shot_reliability")


def fig_match_diff():
    pm = pd.read_csv(OUT_DIR / "tables/per_match_paired_nll.csv")
    g = pm[(pm.model == "LSTM|H5") & (pm.reference == "XGB|H5")]
    if g.empty:
        return
    d = g.nll_model - g.nll_reference
    fig, ax = plt.subplots(figsize=(5.2, 2.8))
    d = d * 1e3                                    # milli-nats: readable tick labels
    ax.hist(d, bins=40, color="#338ced", edgecolor="white", lw=1)
    ax.axvline(0, color=REF, lw=1)
    mean = float(np.average(d, weights=g.n_rows))
    ax.axvline(mean, color="#f47230", lw=2, label=f"row-weighted mean {mean:+.2f} × 10⁻³")
    ax.set_xlabel("Per-match log loss, LSTM H5 − XGBoost H5 (10⁻³ nats)")
    ax.set_ylabel("Matches")
    ax.legend(fontsize=7.5)
    save(fig, "fig7_per_match_difference_lstm_vs_xgb_h5")


def main():
    mc = pd.read_csv(OUT_DIR / "model_comparison.csv")
    sc = pd.read_csv(OUT_DIR / "statistical_comparison.csv")
    fig_logloss(mc)
    fig_paired(sc)
    fig_reconciliation()
    fig_clipping()
    fig_perclass()
    if (OUT_DIR / "tables/reliability_shot.csv").exists():
        fig_reliability()
    fig_match_diff()
    print(sorted(p.name for p in FIG.glob("*.pdf")))


if __name__ == "__main__":
    main()
