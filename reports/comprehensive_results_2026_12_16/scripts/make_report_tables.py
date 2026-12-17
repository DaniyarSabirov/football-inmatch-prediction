"""LaTeX table fragments for the comprehensive results report, generated from the CSV deliverables (read-only).

Run after build_master_results.py. Writes reports/comprehensive_results_2026_12_16/tables/tex/*.tex
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1]
TEX = OUT / "tables" / "tex"
TEX.mkdir(parents=True, exist_ok=True)
master = pd.read_csv(OUT / "master_results_all_models_all_variants.csv")
umc = pd.read_csv(OUT / "unified_main_comparison.csv").set_index("variant")


def esc(s) -> str:
    s = "" if pd.isna(s) else str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"),
                 ("{", r"\{"), ("}", r"\}"), ("^", r"\^{}"), ("~", r"\~{}"), ("<", r"$<$"), (">", r"$>$"),
                 ("λ", r"$\lambda$"), ("θ", r"$\theta$"), ("≥", r"$\geq$"), ("≤", r"$\leq$"), ("×", r"$\times$"),
                 ("→", r"$\to$"), ("α", r"$\alpha$"), ("κ", r"$\kappa$"), ("−", "-"), ("φ", r"$\varphi$")]:
        s = s.replace(a, b)
    return s


def num(v, d=4) -> str:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if np.isinf(v):
        return r"$\infty$"
    return f"{v:.{d}f}"


# ------------------------------------------------------------------ compact matrices
def compact(cols, rows, name, caption, label):
    best = {c: np.nanmin(umc.loc[rows, c].replace(np.inf, np.nan).astype(float)) for c in cols}
    lines = [r"\begin{table}[H]\centering\scriptsize", rf"\caption{{{caption}}}\label{{{label}}}",
             r"\begin{adjustbox}{max width=\textwidth}", r"\begin{tabular}{@{}l" + "r" * len(cols) + "@{}}\\toprule",
             "Variant & " + " & ".join(esc(c) for c in cols) + r" \\\midrule"]
    for v in rows:
        cells = []
        for c in cols:
            x = float(umc.loc[v, c]) if not pd.isna(umc.loc[v, c]) else np.nan
            t = num(x)
            if np.isfinite(x) and abs(x - best[c]) < 5e-5:
                t = r"\textbf{" + t + "}"
            cells.append(t)
        lines.append(esc(v) + " & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule\end{tabular}\end{adjustbox}", r"\end{table}"]
    (TEX / name).write_text("\n".join(lines) + "\n")


ROWS = ["MARKOV", "T-MARKOV", "HMM", "NB", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T", "MLR", "RF-orig",
        "RF-mix", "XGB", "MLP", "LSTM-fusion"]
compact(["H1", "H2", "H5", "H1+S-GEO", "H2+S-GEO", "H5+S-GEO", "H5+S-GEO+S-VIS"], ROWS, "compact_hs.tex",
        r"Unified comparison I: strict log loss $\LL$ (nats per row) on the canonical population (690{,}147 rows), "
        r"matched protocol of Experiments 8--10, replicate 0. Bold: lowest finite value per column. "
        r"$\infty$: at least one exact zero on a true class. --: not evaluated or not applicable "
        r"(Table~\ref{tab:coverage}). FREQ $=1.5962$.", "tab:compact1")
compact(["H1+T", "H2+T", "H5+T", "H1+S+T", "H2+S+T", "H5+S+T"], ["T-MARKOV", "MLR", "XGB", "MLP", "LSTM-fusion"],
        "compact_t.tex",
        r"Unified comparison II: temporal configurations (Experiment 10; S = S-GEO, T = aligned $T_w$). "
        r"Strict $\LL$, replicate 0. T-MARKOV uses a discrete temporal state, not $T_w$.", "tab:compact2")

# ------------------------------------------------------------------ condensed coverage matrix
A = master[master.comparability_group.str.startswith("A")]
blocks = {
    "no input": lambda c: c == "none",
    "H only": lambda c: c in ("H1", "H2", "H5"),
    "S only": lambda c: c.startswith("S-") and "DISC" not in c,
    "+S-GEO": lambda c: c in ("H1+S-GEO", "H2+S-GEO", "H5+S-GEO"),
    "+S groups": lambda c: any(c.endswith(g) for g in ("+S-ACTOR", "+S-LOCAL", "+S-DIRECTIONAL", "+S-SHAPE")),
    "+S-VIS": lambda c: c.startswith("H") and "S-VIS" in c and "minus" not in c,
    "LOGO": lambda c: "minus" in c,
    "+S-DISC": lambda c: "S-DISC" in c,
    "+T": lambda c: c.endswith("+T") or "T^(5)" in c,
    "+S+T": lambda c: "+S+T" in c,
}
cov_rows = []
for v in sorted(A.variant.unique()):
    cfgs = set(A.loc[A.variant == v, "configuration"])
    r = {"variant": v}
    for b, f in blocks.items():
        n = sum(f(c) for c in cfgs)
        r[b] = str(n) if n else "--"
    cov_rows.append(r)
cov = pd.DataFrame(cov_rows)
cov.to_csv(OUT / "tables" / "coverage_condensed.csv", index=False)
lines = [r"\begin{table}[H]\centering\scriptsize",
         r"\caption{Model $\times$ feature coverage (group A, canonical population): number of distinct evaluated "
         r"configurations per block. --: not evaluated or not applicable; the reason for every cell is given in "
         r"\texttt{model\_feature\_coverage\_matrix.csv}.}\label{tab:coverage}",
         r"\begin{tabular}{@{}l" + "c" * len(blocks) + "@{}}\\toprule",
         "Variant & " + " & ".join(esc(b) for b in blocks) + r" \\\midrule"]
for _, r in cov.iterrows():
    lines.append(esc(r.variant) + " & " + " & ".join(r[b] for b in blocks) + r" \\")
lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
(TEX / "coverage.tex").write_text("\n".join(lines) + "\n")


# ------------------------------------------------------------------ appendix longtables
def short_exp(s):
    return s.replace("Unified history-only benchmark", "Unified").replace("canonical baselines", "Canon.")


def longtable(df, name, caption, with_group=False):
    hdr = (r"ID & Src & Variant & Configuration & r & Designation & $\LL$ strict & $\LL$ clipped & Brier & Acc. & "
           r"mF1 & Shot AP & $n_0$ \\")
    lines = [r"{\tiny\setlength{\tabcolsep}{2.0pt}",
             r"\begin{longtable}{@{}lllp{2.9cm}rp{2.35cm}rrrrrrr@{}}",
             rf"\caption{{{caption}}}\\\toprule", hdr + r"\midrule\endfirsthead",
             r"\toprule " + hdr + r"\midrule\endhead", r"\bottomrule\endfoot"]
    prev = None
    for _, r in df.iterrows():
        if with_group and r.comparability_group != prev:
            lines.append(r"\midrule\multicolumn{13}{@{}l}{\textbf{" + esc(r.comparability_group) + r"}}\\\midrule")
            prev = r.comparability_group
        n0 = "--" if pd.isna(r.n_true_class_zero) else str(int(r.n_true_class_zero))
        lines.append(" & ".join([r.record_id, esc(short_exp(r.source_experiment)), esc(r.variant), esc(r.configuration),
                                 str(int(r.replicate)) if not pd.isna(r.replicate) else "", esc(r.designation),
                                 num(r.strict_nll), num(r.clipped_nll), num(r.brier), num(r.accuracy), num(r.macro_f1),
                                 num(r.shot_ap), n0]) + r" \\")
    lines += [r"\end{longtable}}"]
    (TEX / name).write_text("\n".join(lines) + "\n")


Au = A[A.is_unique_result].sort_values(["family", "variant", "history_window", "configuration", "source_experiment",
                                         "replicate"], na_position="first")
longtable(Au, "appendix_groupA.tex",
          rf"Group A: all {len(Au)} unique results on the canonical population (690{{,}}147 rows, 304 development "
          r"matches). $n_0$: rows with an exact zero probability on the true class. Duplicate records (same "
          r"variant, configuration, replicate and population, log loss equal within $10^{-9}$; Section~1) are listed "
          r"in the CSV with \texttt{duplicate\_of}. ECE is in the CSV with its binning convention.")
B = master[master.comparability_group.str.startswith("B")].sort_values(["population", "variant", "configuration"])
B = B.assign(comparability_group="B: " + B.population)
longtable(B, "appendix_groupB.tex",
          rf"Group B: {len(B)} results on canonical row subsets (not comparable with group A).", with_group=True)
Hh = master[master.comparability_group.str.startswith("H")].sort_values(["comparability_group", "record_id"])
longtable(Hh, "appendix_hist.tex",
          rf"Historical experiments 1--4: {len(Hh)} results on different tasks, taxonomies or row sets. "
          r"Not comparable with groups A/B or with each other across task headings.", with_group=True)
print("written:", sorted(p.name for p in TEX.glob("*.tex")), "| A unique", len(Au), "| B", len(B), "| H", len(Hh))
