"""Generate the LaTeX tables of the professor report directly from the result CSVs.

No number in the report tables is typed by hand: every table is produced here from
results/unified_benchmark_audit_2026-12-07/*.csv. Output: report/tables/*.tex.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.unified_benchmark.data import OUT_DIR  # noqa: E402

T = OUT_DIR / "report/tables"


def esc(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("$", r"\$"),
                 ("<", r"\textless{}"), (">", r"\textgreater{}"), ("|", r"\textbar{}"), ("~", r"\textasciitilde{}")):
        s = s.replace(a, b)
    return s


def num(v, d=5, inf_text=r"$+\infty$") -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "--"
    if isinstance(v, (bool, np.bool_)):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    v = float(v)
    if math.isinf(v):
        return inf_text if v > 0 else r"$-\infty$"
    return f"{v:.{d}f}"


def table(name: str, df: pd.DataFrame, header: list[str], fmt: list, spec: str, caption: str, label: str, size: str = r"\small") -> None:
    lines = [r"\begin{table}[htbp]", r"\centering", size, r"\begin{adjustbox}{max width=\textwidth}", rf"\begin{{tabular}}{{{spec}}}", r"\toprule",
             " & ".join(header) + r" \\", r"\midrule"]
    for _, r in df.iterrows():
        cells = []
        for c, f in zip(df.columns, fmt):
            v = r[c]
            cells.append(f(v) if callable(f) else esc(v))
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{adjustbox}", rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\end{table}"]
    T.mkdir(parents=True, exist_ok=True)
    (T / f"{name}.tex").write_text("\n".join(lines) + "\n")


def main() -> None:
    mc = pd.read_csv(OUT_DIR / "model_comparison.csv")
    mc["config"] = mc.apply(lambda r: f"{r.model_family} {r.feature_configuration}", axis=1)
    # T1 main comparison
    d = mc[["config", "strict_nll", "n_true_class_zero", "clipped_nll", "brier", "accuracy", "macro_f1", "shot_ap"]]
    # labelled diagnostic rows (not primary): RF re-selected under an a-priori mixture (Section RF)
    al = pd.read_csv(OUT_DIR / "tables/all_configurations_metrics.csv")
    dg = al[al.config_id.str.endswith("reselect_mix1e-6")].copy()
    dg["config"] = "Diagnostic: Random Forest " + dg.feature_configuration + " re-selected"
    d = pd.concat([d, dg[d.columns]], ignore_index=True)
    table("t_main", d, ["Configuration", "Strict LL", "Zero rows", "Clipped LL", "Brier", "Acc.", "Macro-F1", "Shot AP"],
          [None, lambda v: num(v, 5), num, lambda v: num(v, 5), lambda v: num(v, 4), lambda v: num(v, 4), lambda v: num(v, 4), lambda v: num(v, 4)],
          "lrrrrrrr", r"Out-of-fold results of all model--feature configurations (690{,}147 rows, 304 development matches). "
          r"Strict LL: mean negative log-likelihood in nats, $+\infty$ if any true class has probability 0. "
          r"Clipped LL: scikit-learn convention ($\varepsilon=2.2\times10^{-16}$), descriptive only. Brier unscaled (range $[0,2]$). "
          r"The three diagnostic rows (random forest re-selected under a mixture $\lambda=10^{-6}$ fixed a priori, "
          r"Section~\ref{sec:rf}) are not primary results.",
          "tab:main", r"\footnotesize")
    tm = T / "t_main.tex"                                                      # rule above the diagnostic rows
    lines = tm.read_text().split("\n")
    i = next(j for j, l in enumerate(lines) if l.startswith("Diagnostic"))
    tm.write_text("\n".join(lines[:i] + [r"\midrule"] + lines[i:]))
    # T2 historical vs recomputed
    h = pd.read_csv(OUT_DIR / "historical_vs_corrected_results.csv")
    h = h[h.metric.isin(["strict_nll", "brier", "accuracy", "macro_f1", "shot_ap"])]
    piv = h.pivot_table(index="historical_label", columns="metric", values="recomputed_from_stored_predictions", aggfunc="first")
    ok = h.groupby("historical_label")["rounding_consistent"].all()
    uni = h[h.metric == "strict_nll"].set_index("historical_label")["unified_benchmark_value"]
    order = [k for k in ["frequency", "markov1", "logistic_F0", "XGB-F0", "markov2", "XGB-H2", "MLR-H5", "XGB-H5", "MLP-H5", "LSTM-H5", "RF-H5"] if k in piv.index]
    d = pd.DataFrame({"label": order, "nll": piv.loc[order, "strict_nll"].values, "brier": piv.loc[order, "brier"].values,
                      "acc": piv.loc[order, "accuracy"].values, "f1": piv.loc[order, "macro_f1"].values, "ap": piv.loc[order, "shot_ap"].values,
                      "ok": ok.loc[order].values, "uni": uni.reindex(order).values})
    table("t_historical", d, ["Historical label", "Strict LL", "Brier", "Acc.", "Macro-F1", "Shot AP", "Matches report", "Unified LL"],
          [None, lambda v: num(v, 5), lambda v: num(v, 4), lambda v: num(v, 4), lambda v: num(v, 4), lambda v: num(v, 4), num, lambda v: num(v, 5)],
          "lrrrrrcr", "Historical results recomputed with the centralized evaluator from the stored out-of-fold predictions "
          "(`Matches report': all reported values reproduced to the reported rounding). `Unified LL': strict log loss of the same "
          "family--window cell in the unified benchmark.", "tab:historical", r"\footnotesize")
    # T3 statistical comparison (strict NLL)
    s = pd.read_csv(OUT_DIR / "statistical_comparison.csv")
    s = s[(s.metric == "strict_nll") & ~s.model.str.contains("mix_uniform|mix_prior|leaf_dirichlet|leaf_laplace")]
    s = s.drop_duplicates(["model", "reference"])           # remedy rows and repeated pairs: full list in the CSV
    d = s[["model", "reference", "difference", "ci95_low", "ci95_high", "folds_model_better", "share_matches_model_better_strict_nll"]]
    table("t_stats", d, ["Model", "Reference", r"$\Delta$LL", "95\\% low", "95\\% high", "Folds better", "Matches better"],
          [None, None, lambda v: num(v, 5), lambda v: num(v, 5), lambda v: num(v, 5), num, lambda v: num(v, 3)],
          "llrrrrr", r"Paired match-level bootstrap (1{,}000 replicates, seed 7) of the strict log-loss difference model $-$ reference "
          r"(negative = model better); RF remedy rows are in \texttt{statistical\_comparison.csv}. $+\infty$ bounds arise from replicates that draw a match with a zero true-class probability.",
          "tab:stats", r"\scriptsize")
    # T4 per-class F1 for H5 configs
    pc = pd.read_csv(OUT_DIR / "per_class_metrics.csv")
    sel = [c for c in ["MARKOV|H5", "MLR|H5", "XGB|H5", "MLP|H5", "LSTM|H5", "RF|H5", "NB|H5"] if c in set(pc.config_id)]
    piv = pc[pc.config_id.isin(sel)].pivot_table(index="class", columns="config_id", values="f1", sort=False)[sel]
    sup = pc[pc.config_id == sel[0]].set_index("class")["support"]
    d = piv.reset_index()
    d.insert(1, "support", sup.reindex(d["class"]).values)
    table("t_perclass", d, ["Class", "Support"] + [esc(c) for c in sel], [None, num] + [lambda v: num(v, 3)] * len(sel),
          "lr" + "r" * len(sel), "Per-class F1 (argmax decisions) of the H5 configurations.", "tab:perclass", r"\scriptsize")
    # T5 RF zero probability
    z = pd.read_csv(OUT_DIR / "tables/zero_probability_investigation.csv")
    d = z[["config_id", "n_zero_entries", "rows_with_any_zero", "true_class_zero_rows", "true_class_lt_1e-6"]]
    table("t_zero", d, ["Configuration", "Zero entries", "Rows with a zero", "True class $=0$", r"True class $<10^{-6}$"],
          [None, num, num, num, num], "lrrrr", "Exact zero probabilities in out-of-fold predictions.", "tab:zero", r"\footnotesize")
    # T6 clipping sensitivity
    c = pd.read_csv(OUT_DIR / "tables/clipping_sensitivity.csv")
    c = c[c.config_id == "RF|H5"]
    d = c.pivot_table(index="epsilon", columns="rule", values="strict_nll").reset_index()
    table("t_clip", d, ["$\\varepsilon$"] + [esc(x) for x in d.columns[1:]], [lambda v: f"{v:.0e}"] + [lambda v: num(v, 5)] * (len(d.columns) - 1),
          "l" + "r" * (len(d.columns) - 1), r"RF H5: log loss after clipping at $\varepsilon$ (with and without renormalisation). "
          r"The value depends on the arbitrary $\varepsilon$; the strict log loss is $+\infty$.", "tab:clip", r"\footnotesize")
    # T7 hyperparameters (compact)
    hp = pd.read_csv(OUT_DIR / "hyperparameters.csv")
    hp = hp[~hp.config_id.str.contains(" ")]
    short = lambda v: v.split(":")[0] if v.startswith("cand ") else v   # noqa: E731  candidate name only; parameters in hyperparameters.csv
    d = hp.groupby("config_id").agg(selected=("selected", lambda x: ", ".join(dict.fromkeys(short(v) for v in x))),
                                    edge=("at_grid_edge", "sum")).reset_index()
    table("t_hyper", d, ["Configuration", "Selected (distinct over folds)", "Folds at grid edge"], [None, None, num], "lp{10cm}r",
          "Hyperparameters selected by nested inner cross-validation, folds 0--4 (distinct values in order of first occurrence; "
          "candidate definitions and per-fold details in \\texttt{hyperparameters.csv}).", "tab:hyper",
          r"\scriptsize")
    # row reconciliation body (rows of a table defined in main.tex)
    r = pd.read_csv(OUT_DIR / "tables/row_count_reconciliation.csv")
    G = OUT_DIR / "report/generated"
    G.mkdir(parents=True, exist_ok=True)
    body = "\n".join(f"{esc(a)} & {int(b):,} \\\\" for a, b in zip(r.stage, r["count"]))
    (G / "rows.tex").write_text("\\begin{table}[H]\\centering\\small\n\\begin{tabular}{lr}\\toprule\nStage & Count\\\\\\midrule\n"
                                + body + "\n\\bottomrule\\end{tabular}\n\\caption{From raw records to evaluation rows (Tier B, 304 matches).}"
                                "\\label{tab:rows}\n\\end{table}\n")
    print("tables written:", sorted(p.name for p in T.glob("*.tex")))


if __name__ == "__main__":
    main()
