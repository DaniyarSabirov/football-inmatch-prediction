r"""Builds the professor report of experiment 9.

1. Writes LaTeX tables generated from the verified result CSVs to report/generated/ (every number in a table comes
   from a CSV; nothing is typed by hand) and report/generated/numbers.tex (\newcommand macros for the numbers
   quoted in the prose).
2. Compiles report/experiment9_report.tex with latexmk (pdflatex).
Usage: python scripts/unified_spatial_experiment9/build_report.py [--no-compile]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09"
TAB = RES / "tables"
REP = RES / "report"
GEN = REP / "generated"
WIDE_A = ["FREQ", "MARKOV", "NB", "SMARKOV", "HMM", "MLR", "XGB", "MLP", "LSTM", "FusionHead"]
WIDE_B = ["RF-orig", "RF-mix", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T"]
MAIN = ["XGB", "MLR", "MLP", "LSTM", "RF-mix", "HNB-hist-T"]


def tex(s):
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return "--"
    return (str(s).replace("\u221d", "PROPTO").replace("~", "SIMTILDE").replace("\\", r"\textbackslash{}").replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")
            .replace("#", r"\#").replace("->", r"$\to$").replace(">=", r"$\geq$").replace("PROPTO", r"$\propto$").replace("SIMTILDE", r"$\sim$"))


def num(v, f="{:.4f}"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, (float, np.floating)) and np.isinf(v):
        return r"$+\infty$" if v > 0 else r"$-\infty$"
    return f.format(v)


def pval(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "--"
    return r"$<0.001$" if p < 0.001 else f"{p:.3f}"


def longtable(df, cols, header, fmt, caption, label, align=None, size=r"\scriptsize"):
    align = align or "l" + "r" * (len(cols) - 1)
    align = align.replace("p{", r">{\raggedright\arraybackslash}p{")
    header = [h if ("$" in h or "\\" in h) else tex(h) for h in header]
    out = [r"{" + size + (r"\setlength{\tabcolsep}{2.5pt}" if size == r"\tiny" else r"\setlength{\tabcolsep}{4pt}"), rf"\begin{{longtable}}{{{align}}}", rf"\caption{{{caption}}}\label{{{label}}}\\", r"\toprule",
           " & ".join(header) + r" \\", r"\midrule", r"\endfirsthead", r"\toprule", " & ".join(header) + r" \\",
           r"\midrule", r"\endhead", r"\bottomrule", r"\endfoot"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            f = fmt.get(c)
            v = r[c]
            raw_math = isinstance(v, str) and len(v) > 1 and v.startswith("$") and v.endswith("$")   # e.g. $\cdot$
            cells.append(v if raw_math else tex(v) if f is None else (f(v) if callable(f) else num(v, f)))
        out.append(" & ".join(cells) + r" \\")
    out += [r"\end{longtable}", "}"]
    return "\n".join(out) + "\n"


def rd(path):
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


def write(name, s):
    (GEN / name).write_text(s, encoding="utf-8")


def macro(name, value):
    return rf"\newcommand{{\{name}}}{{{value}}}" + "\n"


def main(compile_pdf: bool):
    GEN.mkdir(parents=True, exist_ok=True)
    mc = pd.read_csv(RES / "model_comparison.csv")
    cp = pd.read_csv(RES / "comparisons.csv")
    cov = pd.read_csv(TAB / "coverage_matrix_final.csv")
    order = pd.read_csv(TAB / "feature_configuration_registry.csv").name.tolist()
    disc = [c for c in mc.configuration.unique() if "S-DISC" in c]
    # the registry already lists "none" and the S-DISC configurations: de-duplicate, keep first occurrence
    cfg_order = list(dict.fromkeys(["none"] + order + sorted(disc, key=lambda c: (c.split("+")[0], c))))

    def get(v, c, m="strict_nll"):
        s = mc[(mc.variant == v) & (mc.configuration == c)][m]
        return float(s.iloc[0]) if len(s) else np.nan

    # ---------------- T1, T2 inventories
    fam = pd.read_csv(TAB / "model_family_inventory.csv")
    write("t01_families.tex", longtable(fam, ["family", "status", "variants", "notes"], ["family", "status", "variants", "notes"],
                                        {}, "Model-family inventory (table 1).", "tab:families", "p{2.4cm}p{2.7cm}p{2.4cm}p{6.4cm}"))
    var = pd.read_csv(TAB / "model_variant_inventory.csv")
    write("t02_variants.tex", longtable(var, ["code", "family", "description", "status"], ["variant", "family", "definition", "status"],
                                        {}, "Model-variant inventory (table 2).", "tab:variants", "lp{2.2cm}p{7.4cm}p{2.7cm}"))
    # ---------------- T3 feature configurations
    reg = pd.read_csv(TAB / "feature_configuration_registry.csv")
    rc = ["name", "category", "window", "spatial_groups", "n_spatial_columns"]
    write("t03_configurations.tex", longtable(reg, rc, rc, {}, "Registered feature configurations (table 3; the 50 spatial "
                                              "columns are listed in spatial\\_feature\\_registry\\_exp9.csv).", "tab:configs"))
    # ---------------- T4/T5 compatibility + coverage (status per variant x configuration)
    cont = cov[cov.matrix == "continuous"]
    piv = cont.pivot(index="feature_configuration", columns="variant", values="status").reindex(
        [c for c in cfg_order if c in set(cont.feature_configuration)])
    vv = [v for v in WIDE_A + WIDE_B if v in piv.columns]
    code = lambda s: {"completed": "T", "reused (experiment 8)": "R8", "reused (unified benchmark)": "RU",  # noqa: E731
                      "not_applicable": r"$\cdot$", "pending": "P"}.get(s, "F")
    pv = piv[vv].apply(lambda col: col.map(code)).reset_index()
    write("t05_coverage.tex", longtable(pv, ["feature_configuration"] + vv, ["configuration"] + [rf"\rotatebox{{90}}{{{tex(v)}}}" for v in vv], {},
                                        r"Coverage of the continuous matrix (tables 4--5): T trained in experiment 9, R8 re-used "
                                        r"from experiment 8, RU re-used from the unified benchmark, P pending, F failed, $\cdot$ not "
                                        r"applicable (reasons in model\_feature\_compatibility.csv).", "tab:coverage",
                                        "l" + "c" * len(vv), r"\tiny"))
    dcov = cov[cov.matrix != "continuous"]
    dpiv = dcov.pivot(index="feature_configuration", columns="variant", values="status")
    dpiv = dpiv.loc[:, (dpiv != "not_applicable").any()]
    dpv = dpiv.apply(lambda col: col.map(code)).reset_index()
    write("t05b_coverage_discrete.tex", longtable(dpv, list(dpv.columns), ["configuration"] + [rf"\rotatebox{{90}}{{{tex(v)}}}" for v in dpv.columns[1:]], {},
                                                  "Coverage of the discrete (S-DISC) matrix.", "tab:coverage_disc",
                                                  "l" + "c" * (len(dpv.columns) - 1)))
    # ---------------- T6-T12 unified wide tables
    for metric, label, f in (("strict_nll", "strict log loss (nats)", "{:.4f}"), ("clipped_nll", "clipped log loss (nats)", "{:.4f}"),
                             ("brier", "Brier score", "{:.4f}"), ("accuracy", "accuracy", "{:.4f}"),
                             ("macro_f1", "macro-F1", "{:.4f}"), ("weighted_f1", "weighted-F1", "{:.4f}"),
                             ("shot_ap", "Shot average precision", "{:.4f}")):
        w = mc.pivot(index="configuration", columns="variant", values=metric).reindex([c for c in cfg_order if c in set(mc.configuration)])
        for part, cols in (("a", WIDE_A), ("b", WIDE_B)):
            cc = [c for c in cols if c in w.columns]
            if not cc:
                continue
            d = w[cc].reset_index()
            write(f"t_{metric}_{part}.tex", longtable(d, ["configuration"] + cc, ["configuration"] + cc, {c: f for c in cc},
                                                      f"Unified {label}, all evaluated cells ({'part 1' if part == 'a' else 'part 2'}); -- = not applicable or pending.",
                                                      f"tab:{metric}_{part}", "l" + "r" * len(cc), r"\tiny"))
    # ---------------- T13 per-class (main cells)
    pc = pd.read_csv(RES / "per_class_metrics.csv")
    sub = pc[pc.variant.isin(MAIN) & pc.configuration.isin(["H5", "H5+S-GEO"])]
    if len(sub):
        cls_col = "class_name" if "class_name" in sub.columns else ("class" if "class" in sub.columns else "class_id")
        piv = sub.pivot_table(index=cls_col, columns=["variant", "configuration"], values="nll_contribution", sort=False)
        rows = []
        for cl in piv.index:
            r = {"class": cl}
            for v in MAIN:
                if (v, "H5") in piv.columns and (v, "H5+S-GEO") in piv.columns:
                    r[v] = piv.loc[cl, (v, "H5")] - piv.loc[cl, (v, "H5+S-GEO")]
            rows.append(r)
        d = pd.DataFrame(rows)
        cc = [c for c in MAIN if c in d.columns]
        write("t13_per_class.tex", longtable(d, ["class"] + cc, ["class"] + cc, {c: "{:+.4f}" for c in cc},
                                             r"Per-class contribution to $\Delta_{m,5}$ (NLL contribution of H5 minus H5+S-GEO; the 15 rows sum to $\Delta_{m,5}$). Full per-class P/R/F1/AP for every cell: per\_class\_metrics.csv.",
                                             "tab:perclass"))
    # ---------------- T14 Delta table
    imp = cp[cp.question == "D_spatial (H_w -> H_w+S-GEO)"].copy()
    imp["variant"] = imp.reference.str.split("|").str[0]
    imp["w"] = imp.reference.str.extract(r"\|H(\d)")[0]
    imp["ci"] = imp.apply(lambda r: f"[{num(r.strict_nll_ci_low)}, {num(r.strict_nll_ci_high)}]", axis=1)
    imp["holm"] = imp.holm_adjusted_p.map(pval)
    imp["p"] = imp.strict_nll_p_two_sided.map(pval)
    imp["matches"] = imp.apply(lambda r: f"{int(r.n_matches_improved)}/{int(r.n_matches)}", axis=1)
    order_v = ["MLR", "XGB", "MLP", "LSTM", "RF-orig", "RF-mix", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T"]
    imp["o"] = imp.variant.map({v: i for i, v in enumerate(order_v)})
    imp = imp.sort_values(["o", "w"])
    write("t14_delta.tex", longtable(imp, ["variant", "w", "reference_strict_nll", "comparison_strict_nll", "strict_nll_diff", "ci",
                                           "relative_improvement_pct", "p", "holm", "kind", "matches"],
                                     ["variant", "$w$", r"$L(H_w)$", r"$L(H_w$+S-GEO$)$", r"$\Delta_{m,w}$", "95\\% CI", r"$R_{m,w}$ (\%)",
                                      "$p$", "Holm $p$", "status", "matches"],
                                     {"reference_strict_nll": "{:.4f}", "comparison_strict_nll": "{:.4f}", "strict_nll_diff": "{:+.4f}",
                                      "ci": None, "relative_improvement_pct": "{:.2f}", "p": lambda s: s, "holm": lambda s: s},
                                     r"History-only versus spatial: $\Delta_{m,w}=L_m(H_w)-L_m(H_w$+S-GEO$)$ for every family and window "
                                     r"(table 14). Match bootstrap, 1000 replicates; Holm over the registered family of 12.",
                                     "tab:delta", "lrrrrrrrrlr"))
    # ---------------- T15 spatial only
    so = pd.read_csv(TAB / "spatial_only_comparison.csv")
    sop = so.pivot(index="configuration", columns="variant", values="strict_nll").reset_index()
    cc = [c for c in ["XGB", "MLR", "MLP", "FusionHead", "RF-mix", "HNB-hist-T", "HNB-gauss-T", "SMARKOV (conditional frequency)"] if c in sop.columns]
    write("t15_spatial_only.tex", longtable(sop, ["configuration"] + cc, ["configuration"] + [c.replace(" (conditional frequency)", "") for c in cc],
                                            {c: "{:.4f}" for c in cc},
                                            rf"Spatial-only models (no history; table 15), strict log loss. Frequency baseline: {get('FREQ', 'none'):.4f}.",
                                            "tab:spatialonly", "l" + "r" * len(cc)))
    # ---------------- T16 feature groups
    fg = pd.read_csv(TAB / "feature_group_comparison.csv")
    fgp = fg[fg.variant.isin(MAIN)].pivot_table(index=["variant", "window"], columns="added", values="strict_nll_diff").reset_index()
    gc = [c for c in ["S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS", "S-GEO", "S-GEO+S-VIS"] if c in fgp.columns]
    write("t16_groups.tex", longtable(fgp, ["variant", "window"] + gc, ["variant", "$w$"] + gc, {"window": "{:.0f}", **{c: "{:+.4f}" for c in gc}},
                                      r"Feature-group comparison (table 16): improvement $L(H_w)-L(H_w+G)$ in nats for each single group $G$ and the complete sets.",
                                      "tab:groups", "lr" + "r" * len(gc)))
    # ---------------- T17 LOGO
    lg = pd.read_csv(RES / "exploratory_logo.csv")
    lg = lg[lg.status == "completed"] if "status" in lg else lg
    if len(lg):
        lg["ci"] = lg.apply(lambda r: f"[{num(r.cost_ci_low)}, {num(r.cost_ci_high)}]", axis=1)
        write("t17_logo.tex", longtable(lg, ["variant", "removed_group", "strict_nll_full", "strict_nll_without_group", "cost_nats", "ci"],
                                        ["variant", "removed group", "$L$(full)", "$L$(without)", "cost", "95\\% CI"],
                                        {"strict_nll_full": "{:.4f}", "strict_nll_without_group": "{:.4f}", "cost_nats": "{:+.4f}", "ci": None},
                                        "Leave-one-group-out from H5+S-GEO+S-VIS (table 17, exploratory): cost = $L$(without group) $-$ $L$(full).",
                                        "tab:logo"))
    # ---------------- T18 calibration
    cal = pd.read_csv(RES / "calibration_results.csv")
    cal = cal[cal.configuration.isin(["H1", "H5", "H1+S-GEO", "H5+S-GEO", "H5+S-GEO+S-VIS"])]
    cal["o"] = cal.variant.map({v: i for i, v in enumerate(WIDE_A + WIDE_B)})
    cal = cal.sort_values(["o", "configuration"])
    write("t18_calibration.tex", longtable(cal, ["variant", "configuration", "ece_top", "mce_top", "classwise_ece_mean"],
                                           ["variant", "configuration", "top-label ECE", "MCE", "class-wise ECE"],
                                           {"ece_top": "{:.4f}", "mce_top": "{:.4f}", "classwise_ece_mean": "{:.5f}"},
                                           "Calibration (table 18; 15 equal-width bins).", "tab:calibration"))
    # ---------------- T19 per-fold
    pf = rd(TAB / "per_fold_delta_spatial.csv")
    if len(pf):
        s = pf.groupby(["variant", "window"]).delta_spatial.agg(["mean", "std", "min", "max", lambda x: int((x > 0).sum())]).reset_index()
        s.columns = ["variant", "window", "mean", "sd", "min", "max", "folds_positive"]
        write("t19_per_fold.tex", longtable(s, list(s.columns), ["variant", "$w$", r"mean $\Delta$", "SD", "min", "max", "folds $>0$"],
                                            {"window": "{:.0f}", "mean": "{:+.4f}", "sd": "{:.4f}", "min": "{:+.4f}", "max": "{:+.4f}", "folds_positive": "{:.0f}"},
                                            r"Per-fold $\Delta_{m,w}$ (table 19).", "tab:perfold"))
    # ---------------- T20 per-match
    pm = rd(TAB / "per_match_summary.csv")
    if len(pm):
        write("t20_per_match.tex", longtable(pm, ["variant", "window", "n_matches_finite", "median_delta", "q25", "q75", "share_matches_improved"],
                                             ["variant", "$w$", "matches", "median", "Q1", "Q3", "share improved"],
                                             {"window": "{:.0f}", "n_matches_finite": "{:.0f}", "median_delta": "{:+.4f}", "q25": "{:+.4f}",
                                              "q75": "{:+.4f}", "share_matches_improved": "{:.3f}"},
                                             r"Per-match $\Delta_{m,w}$ (table 20; matches with an infinite per-match loss excluded).", "tab:permatch"))
    # ---------------- T21 tests of other questions
    oth = cp[cp.kind.isin(["adapted", "exploratory"]) | cp.question.str.startswith("family vs XGB")
             | cp.question.str.contains("smoothing|calibration|NB ->|S-VIS increment")].copy()
    oth["ci"] = oth.apply(lambda r: f"[{num(r.strict_nll_ci_low)}, {num(r.strict_nll_ci_high)}]", axis=1)
    write("t21_tests.tex", longtable(oth, ["question", "reference", "comparison", "strict_nll_diff", "ci", "kind"],
                                     ["question", "reference", "comparison", r"$L_{\mathrm{ref}}-L_{\mathrm{comp}}$", "95\\% CI", "status"],
                                     {"strict_nll_diff": "{:+.4f}", "ci": None},
                                     "Further paired comparisons (table 21; descriptive unless marked).", "tab:tests",
                                     "p{4.0cm}p{2.5cm}p{2.9cm}rp{2.1cm}l", r"\tiny"))
    # ---------------- T22-T25 diagnostics
    hp = rd(TAB / "hyperparameter_selection.csv")
    if len(hp):
        keys = [c for c in ("selected_alpha", "temperature", "selected_lambda", "best_epoch", "selected_C", "n_estimators") if c in hp.columns]
        def distinct(x):
            u = sorted(set(x.dropna().astype(float)))
            if len(u) > 6:                       # long lists (epochs, trees): range and count instead of a cut list
                return f"{u[0]:g}--{u[-1]:g} ({len(u)} values)"
            return ", ".join(f"{v:g}" for v in u)
        s = hp.groupby("variant")[keys].agg(distinct).reset_index()
        write("t22_hyper.tex", longtable(s, ["variant"] + keys, ["variant"] + [k.replace("selected_", "") for k in keys], {},
                                         "Selected hyper-parameters (table 22; distinct values over configurations and folds; full table hyperparameter\\_selection.csv).",
                                         "tab:hyper", "l" + "p{2.2cm}" * len(keys), r"\tiny"))
    cv = rd(TAB / "convergence_diagnostics.csv")
    if len(cv):
        s = cv.groupby(["variant", "kind"]).agg(n=("fold", "size"), converged=("converged", "sum"), max_value=("value", "max")).reset_index()
        write("t23_convergence.tex", longtable(s, ["variant", "kind", "n", "converged", "max_value"],
                                               ["variant", "diagnostic", "fold fits", "converged", "max value"],
                                               {"n": "{:.0f}", "converged": "{:.0f}", "max_value": "{:.3g}"},
                                               "Solver convergence (table 23): MLR float64 gradient, early stopping (best epoch), HMM EM iterations.",
                                               "tab:convergence"))
    rz = rd(TAB / "rf_zero_probability_diagnostics.csv")
    if len(rz):
        s = rz.groupby("configuration").agg(zero_entries=("n_zero_entries", "sum"), true_class_zero=("n_true_class_zero", "sum"),
                                            lam=("selected_lambda_for_RF-mix", lambda x: ", ".join(f"{v:g}" for v in sorted(set(x))))).reset_index()
        s["o"] = s.configuration.map({c: i for i, c in enumerate(cfg_order)})
        s = s.sort_values("o")
        write("t24_rf_zero.tex", longtable(s, ["configuration", "zero_entries", "true_class_zero", "lam"],
                                           ["configuration", "zero probabilities", "true class zero", r"$\lambda$ (folds)"],
                                           {"zero_entries": "{:.0f}", "true_class_zero": "{:.0f}"},
                                           "Random-forest zero probabilities (table 24; summed over folds).", "tab:rfzero", "lrrl"))
    ts = rd(TAB / "training_time_summary.csv")
    if len(ts):
        write("t25_time.tex", longtable(ts, ["variant", "source", "n_folds", "total_seconds", "mean_seconds_per_fold"],
                                        ["variant", "source", "fold fits", "total (s)", "mean per fold (s)"],
                                        {"n_folds": "{:.0f}", "total_seconds": "{:,.0f}", "mean_seconds_per_fold": "{:,.0f}"},
                                        "Training time (table 25; wall-clock seconds per fold fit, includes inner CV).", "tab:time"))
    # ---------------- T26 reuse, T27 historical mapping
    ru = pd.read_csv(TAB / "artifact_reuse_compatibility.csv")
    rcols = ["variant", "configuration", "source", "rows_targets_folds_match", "probabilities_valid", "strict_nll_recomputed",
             "abs_difference", "compatible"]
    write("t26_reuse.tex", longtable(ru, rcols, ["variant", "configuration", "source", "rows/targets/folds", "valid", "strict NLL",
                                                 "|diff|", "compatible"], {"strict_nll_recomputed": "{:.6f}", "abs_difference": "{:.1e}"},
                                     "Re-used artefacts and their exact verification (table 26).", "tab:reuse", "lllccrrc", r"\tiny"))
    hm = pd.read_csv(TAB / "historical_vs_canonical_mapping.csv")
    write("t27_historical.tex", longtable(hm, ["family", "configuration", "unified_benchmark_strict_nll", "experiment9_strict_nll",
                                               "difference_exp9_minus_unified", "experiment9_source"],
                                          ["family", "config.", "unified benchmark", "experiment 9", "difference", "experiment-9 source"],
                                          {"unified_benchmark_strict_nll": "{:.4f}", "experiment9_strict_nll": "{:.4f}",
                                           "difference_exp9_minus_unified": "{:+.4f}"},
                                          "Historical (unified benchmark, family-specific tuning) versus experiment-9 matched-protocol strict log loss (table 27). Same 690,147 rows.",
                                          "tab:historical"))
    # ---------------- sensitivity tables
    for fn, cap, lab in (("neural_tuning_sensitivity.csv", "Neural tuning sensitivity (candidate 1 = primary).", "tab:tuning"),
                         ("neural_seed_sensitivity.csv", "Neural seed sensitivity (replicate 0 = primary).", "tab:seeds"),
                         ("goalkeeper_exclusion_sensitivity.csv", "Goalkeeper-excluded local counts (H1+S-LOCAL).", "tab:gk"),
                         ("rf_lambda_sensitivity.csv", r"RF-mix $\lambda$ by OOB (primary) versus inner CV.", "tab:rflambda"),
                         ("complete_case_analysis.csv", r"Complete-case re-analysis of $\Delta_{m,w}$.", "tab:cc")):
        p = TAB / fn
        if not p.exists():
            continue
        d = pd.read_csv(p)
        d = d.drop(columns=[c for c in ("settings", "status") if c in d.columns and fn != "neural_tuning_sensitivity.csv"], errors="ignore")
        d = d.drop(columns=[c for c in d.columns if c.endswith(("_p_two_sided", "_n_matches"))], errors="ignore")
        cols = list(d.columns)
        f = {c: "{:.4f}" for c in cols if d[c].dtype.kind == "f"}
        write("s_" + fn.replace(".csv", ".tex"), longtable(d, cols, [c.replace("_", " ") for c in cols], f, cap, lab,
                                                           "l" * len(cols), r"\tiny"))
    # ---------------- importance
    imp_rows = []
    for p in sorted((RES / "interpretability").glob("permutation_importance_*.csv")):
        imp_rows.append(pd.read_csv(p))
    if imp_rows:
        d = pd.concat(imp_rows)
        pv = d.pivot(index="group", columns="variant", values="increase_strict_nll").reset_index()
        cc = list(pv.columns[1:])
        write("t_importance.tex", longtable(pv, ["group"] + cc, ["group"] + cc, {c: "{:.4f}" for c in cc},
                                            "Grouped permutation importance on H5+S-GEO+S-VIS (increase in strict log loss, nats; seed 11, 3 repeats, outer folds pooled).",
                                            "tab:importance"))
    # ---------------- numbers for the prose
    m = ""
    for v in MAIN + ["RF-orig", "HNB-hist"]:
        key = v.replace("-", "").replace("T", "Tc") if v.endswith("-T") else v.replace("-", "")
        for w in (1, 2, 5):
            r = imp[(imp.variant == v) & (imp.w == str(w))]
            if len(r):
                m += macro(f"D{key}{'abc'[[1, 2, 5].index(w)]}", num(r.strict_nll_diff.iloc[0], "{:+.4f}"))
                m += macro(f"R{key}{'abc'[[1, 2, 5].index(w)]}", num(r.relative_improvement_pct.iloc[0], "{:.2f}"))
            m += macro(f"L{key}{'abc'[[1, 2, 5].index(w)]}", num(get(v, f"H{w}")))
            m += macro(f"LS{key}{'abc'[[1, 2, 5].index(w)]}", num(get(v, f"H{w}+S-GEO")))
    st = json.loads((TAB / "evaluation_status.json").read_text())
    m += macro("NCellsEvaluated", st["cells_evaluated"])
    m += macro("NComparisons", st["comparisons"])
    write("numbers.tex", m)
    import re
    for frag in re.findall(r"\\input\{generated/([^}]+)\}", (REP / "experiment9_report.tex").read_text()):
        if not (GEN / frag).exists():
            write(frag, "% not generated: no evaluated cells for this table yet\n")
            print("EMPTY fragment", frag)
    print(f"generated {len(list(GEN.glob('*.tex')))} LaTeX fragments in {GEN}")
    if compile_pdf:
        r = subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error", "experiment9_report.tex"],
                           cwd=REP, capture_output=True, text=True)
        (REP / "build.log").write_text(r.stdout + r.stderr)
        print("latexmk exit", r.returncode)
        if r.returncode:
            print(r.stdout[-3000:])
            sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-compile", action="store_true")
    main(not ap.parse_args().no_compile)
