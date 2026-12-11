r"""Builds the professor report of experiment 8: writes LaTeX tables generated from the result CSVs to
results/.../report/generated/ and compiles report/experiment8_report.tex with latexmk (pdflatex).
Every number in the tables comes from the CSV files; the prose in the .tex file cites them."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/spatial_features_experiment8_2026-12-08"
REP = OUT / "report"
GEN = REP / "generated"


def tex(s):
    return str(s).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def table(df, cols, header, fmt, caption, label, align=None):
    align = align or "l" * 2 + "r" * (len(cols) - 2)
    lines = [r"\begin{table}[htbp]\centering\small", rf"\caption{{{caption}}}\label{{{label}}}",
             rf"\begin{{tabular}}{{{align}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            f = fmt.get(c)
            if f is None:
                cells.append(tex(v))
            elif isinstance(v, float) and np.isnan(v):
                cells.append("--")
            else:
                cells.append(f.format(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def pval(p):
    return r"$<0.001$" if p < 0.001 else f"{p:.3f}"


def main():
    GEN.mkdir(parents=True, exist_ok=True)
    comp = pd.read_csv(OUT / "model_comparison.csv")
    bt = pd.read_csv(OUT / "bootstrap_comparisons.csv")
    ab = pd.read_csv(OUT / "feature_group_ablation.csv")
    fi = pd.read_csv(OUT / "feature_importance_results.csv")

    c = bt[bt.status == "confirmatory"].copy()
    c["cmp"] = c.reference.str.split(":").str[2] + r" $\to$ " + c.comparison.str.split(":").str[2]
    c["ci"] = c.apply(lambda r: f"[{r.strict_nll_diff_ci_low:.4f}, {r.strict_nll_diff_ci_high:.4f}]", axis=1)
    c["holm"] = c.holm_adjusted_p.map(pval)
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Confirmatory comparisons: $\Delta_{\mathrm{spatial}}=L(H_w)-L(H_w+\text{S-GEO})$ "
             r"(strict OOF log loss, nats), 95\% paired match-bootstrap interval (1{,}000 replicates), "
             r"Holm-adjusted $p$ over C1--C3 within family, share of the 304 matches improved.}\label{tab:conf}",
             r"\begin{tabular}{llrcrr}", r"\toprule",
             r"ID & Family / comparison & $\Delta$ & 95\% CI & Holm $p$ & matches improved \\", r"\midrule"]
    for _, r in c.iterrows():
        lines.append(f"{r.question} & {r.family}: {r.cmp} & {r.strict_nll_diff:+.4f} & {r.ci} & {r.holm} & "
                     f"{r.share_matches_improved:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (GEN / "confirmatory.tex").write_text("\n".join(lines) + "\n")

    m = comp[comp.arm.isin(["primary"])].copy()
    order = ["H1", "H2", "H5", "S-GEO", "H1+S-ACTOR", "H1+S-LOCAL", "H1+S-DIRECTIONAL", "H1+S-SHAPE", "H1+S-VIS",
             "H1+S-GEO", "H2+S-GEO", "H5+S-VIS", "H5+S-GEO", "H5+S-GEO+S-VIS"]
    m["o"] = m.configuration.map({k: i for i, k in enumerate(order)})
    m = m.sort_values(["family", "o"], ascending=[False, True])
    (GEN / "models.tex").write_text(table(
        m, ["family", "configuration", "strict_nll", "brier", "accuracy", "macro_f1", "shot_ap", "ece_top"],
        ["Family", "Configuration", "Strict LL", "Brier", "Acc.", "Macro-F1", "Shot AP", "ECE"],
        {"family": None, "configuration": None, "strict_nll": "{:.4f}", "brier": "{:.4f}", "accuracy": "{:.4f}",
         "macro_f1": "{:.4f}", "shot_ap": "{:.3f}", "ece_top": "{:.4f}"},
        "All primary models (out-of-fold, 690{,}147 rows). Brier is the unscaled multiclass score; ECE is "
        "the top-class expected calibration error (15 bins). No model assigns zero probability to an observed event.",
        "tab:models"))

    d = bt[bt.question.isin(["D1", "D2", "D3", "D4"]) & (bt.arm == "primary")].copy()
    d["cmp"] = d.reference.str.split(":").str[2] + r" $\to$ " + d.comparison.str.split(":").str[2]
    d["ci"] = d.apply(lambda r: f"[{r.strict_nll_diff_ci_low:+.4f}, {r.strict_nll_diff_ci_high:+.4f}]", axis=1)
    lines = [r"\begin{table}[htbp]\centering\small",
             r"\caption{Descriptive comparisons (unadjusted 95\% match-bootstrap intervals). "
             r"$\Delta = L(\text{reference}) - L(\text{comparison})$.}\label{tab:desc}",
             r"\begin{tabular}{lllrc}", r"\toprule", r"Q & Family & Comparison & $\Delta$ & 95\% CI \\", r"\midrule"]
    for _, r in d.iterrows():
        lines.append(f"{r.question} & {r.family} & {r.cmp} & {r.strict_nll_diff:+.4f} & {r.ci} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (GEN / "descriptive.tex").write_text("\n".join(lines) + "\n")

    p = fi[fi.method.str.startswith("grouped")][["configuration", "feature_or_group", "value", "sd_over_repeats"]]
    (GEN / "permutation.tex").write_text(table(
        p, ["configuration", "feature_or_group", "value", "sd_over_repeats"],
        ["XGB model", "Permuted group", r"$\Delta$ LL", "SD (3 repeats)"],
        {"configuration": None, "feature_or_group": None, "value": "{:.4f}", "sd_over_repeats": "{:.5f}"},
        "Grouped permutation importance: increase in strict log loss when one group is permuted jointly "
        "within each outer validation fold (fold models; pooled over the 5 folds).", "tab:perm"))

    s = fi[fi.method.str.startswith("TreeSHAP mean")].sort_values("value", ascending=False)
    s = s[~s.feature_or_group.str.contains("=")].head(12)
    (GEN / "shap.tex").write_text(table(
        s, ["feature_or_group", "value"], ["Spatial feature", r"mean $|\phi|$"],
        {"feature_or_group": None, "value": "{:.3f}"},
        "TreeSHAP: the 12 spatial features with the largest mean absolute contribution (summed over the 15 "
        "class margins), fold-0 XGB-H5+S-GEO+S-VIS model, 20{,}000 fold-0 validation rows.", "tab:shap", align="lr"))

    tg = pd.read_csv(OUT / "tables/diagnostic_gain_by_time_gap.csv")
    tg = tg[tg.comparison.isin(["H1 -> H1+S-GEO", "H5 -> H5+S-GEO"])].copy()
    tg["comparison"] = tg.comparison.str.replace("->", r"$\to$", regex=False)
    tg["subset"] = tg.subset.str.replace("<=", r"$\le$", regex=False)
    (GEN / "timing.tex").write_text(table(
        tg, ["family", "comparison", "subset", "rows", "mean_gain", "share_of_total_gain"],
        ["Family", "Comparison", "Subset", "Rows", "Mean gain", "Share of gain"],
        {"family": None, "comparison": None, "subset": None, "rows": "{:,}", "mean_gain": "{:.4f}",
         "share_of_total_gain": "{:.3f}"},
        "Offline diagnostic: per-row spatial gain by the time gap to the next event and by annotated "
        "relatedness (fields used for this breakdown only, never as model inputs).", "tab:timing"))

    tun = comp[comp.arm == "tuning_sensitivity"]
    tb = bt[bt.question == "D6"]
    if len(tun):
        rows = []
        for fam in ("XGB", "MLR"):
            for cfg in ("H5", "H5+S-GEO"):
                a = comp[(comp.arm == "primary") & (comp.family == fam) & (comp.configuration == cfg)]
                b = tun[(tun.family == fam) & (tun.configuration == cfg)]
                rows.append({"family": fam, "configuration": cfg, "primary": a.strict_nll.iloc[0] if len(a) else np.nan,
                             "tuned": b.strict_nll.iloc[0] if len(b) else np.nan})
        tdf = pd.DataFrame(rows)
        txt = table(tdf, ["family", "configuration", "primary", "tuned"],
                    ["Family", "Configuration", "Primary protocol", "Tuning-sensitivity arm"],
                    {"family": None, "configuration": None, "primary": "{:.4f}", "tuned": "{:.4f}"},
                    "Tuning sensitivity: strict OOF log loss under the primary protocol and with nested selection "
                    "over 3 XGBoost candidates / $C\\in\\{1,10,100\\}$.", "tab:tuning")
        if len(tb):
            txt += "\n\\noindent Within the tuning-sensitivity arm: " + "; ".join(
                f"{r.family} H5 $\\to$ H5+S-GEO $\\Delta={r.strict_nll_diff:+.4f}$ "
                f"[{r.strict_nll_diff_ci_low:+.4f}, {r.strict_nll_diff_ci_high:+.4f}]" for _, r in tb.iterrows()) + ".\n"
    else:
        txt = "The tuning-sensitivity arm had not completed when this report was built.\n"
    (GEN / "tuning.tex").write_text(txt)

    ex = ab[ab.kind.str.contains("leave-one")]
    eb = bt[bt.question == "E2"]
    txt = ""
    if len(ex):
        txt += table(ex, ["family", "group", "L_configuration", "gain_vs_reference"],
                     ["Family", "Group removed", "LL without group", r"$\Delta$ vs full"],
                     {"family": None, "group": None, "L_configuration": "{:.4f}", "gain_vs_reference": "{:+.4f}"},
                     "Exploratory leave-one-group-out of H5+S-GEO+S-VIS ($\\Delta<0$: removing the group hurts).",
                     "tab:logo")
    if len(eb):
        r = eb.iloc[0]
        txt += (f"\n\\noindent Goalkeeper sensitivity (exploratory, {r.family}): H1+S-LOCAL with opponent goalkeepers "
                f"excluded vs included, $\\Delta={r.strict_nll_diff:+.5f}$ "
                f"[{r.strict_nll_diff_ci_low:+.5f}, {r.strict_nll_diff_ci_high:+.5f}].\n")
    (GEN / "exploratory.tex").write_text(txt or "The exploratory arm had not completed when this report was built.\n")

    r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "experiment8_report.tex"],
                       cwd=REP, capture_output=True, text=True)
    (REP / "build.log").write_text(r.stdout + r.stderr)
    print("latexmk exit", r.returncode)
    sys.exit(r.returncode)


if __name__ == "__main__":
    main()
