"""Builds the tables of the follow-up supervisor summary (tables/tex/*.tex) and examples_r0_r1.md from the CSVs written by
followup_analysis.py. Every number in the summary's tables comes from those CSVs; nothing is computed from predictions."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[2] / "results/experiment11_followup_2026-12-29"
T, X = D / "tables", D / "tables/tex"
CL = ["Pass", "Carry", "Ball Recovery", "Clearance", "Dribble", "Shot", "Miscontrol", "Dispossessed", "Pressure", "Duel", "Interception", "Block",
      "Goal Keeper", "Foul Committed", "50/50"]


def sg(v, d=4):
    return f"${v:+.{d}f}$"


def iv(r, d=4):
    return f"{sg(r.difference, d)} [{sg(r.ci95_low, d)}, {sg(r.ci95_high, d)}]"


def write(name, spec, head, rows):
    X.mkdir(parents=True, exist_ok=True)
    esc = lambda s: str(s).replace("%", r"\%").replace("|", "$|$")  # noqa: E731
    (X / f"{name}.tex").write_text(f"\\begin{{tabular}}{{@{{}}{spec}@{{}}}}\\toprule\n" + " & ".join(head) + " \\\\\\midrule\n"
                                   + "".join(" & ".join(esc(c) for c in r) + " \\\\\n" for r in rows) + "\\bottomrule\\end{tabular}\n")


def main():
    a = pd.read_csv(T / "xgb_vs_mlp_paired.csv")
    nm = {"log_loss_strict": r"Log loss (strict, nats) $\downarrow$", "brier": r"Brier $\downarrow$", "macro_ap": r"Macro-AP $\uparrow$", "accuracy [R0]": r"Accuracy, R0 $\uparrow$",
          "macro_f1 [R0]": r"Macro-F1, R0 $\uparrow$", "macro_f1 [R1]": r"Macro-F1, R1 $\uparrow$", "macro_f1 [R4]": r"Macro-F1, R4 $\uparrow$"}
    rows = []
    for m, lab in nm.items():
        q = a[a.metric == m]
        p = q[q.scope == "pooled"].set_index("second")
        f = q[q.scope.str.startswith("fold") & (q.second == "MLP mean of 3 seeds")].difference
        worse = (f > 0) if "downarrow" in lab else (f < 0)
        r, s = p.loc["MLP mean of 3 seeds"], p.loc[[f"MLP seed {i}" for i in range(3)]].value_second
        rows.append([lab, f"{r.value_first:.4f}", f"{r.value_second:.4f}", f"{s.min():.4f}--{s.max():.4f}", iv(r), f"{worse.sum()}/5"])
    write("xgb_mlp", "lrrlll", ["Metric", "XGB", "MLP", "MLP seed range", "MLP $-$ XGB [95\\% CI]", "Folds XGB better"], rows)
    f = a[a.scope.str.startswith("fold") & (a.second == "MLP mean of 3 seeds")].pivot(index="scope", columns="metric", values="difference")
    write("xgb_mlp_folds", "lrrrrr", ["Outer fold", "Log loss", "Brier", "Macro-AP", "Accuracy (R0)", "Macro-F1 (R0)"],
          [[i, *(sg(f.at[i, m]) for m in ("log_loss_strict", "brier", "macro_ap", "accuracy [R0]", "macro_f1 [R0]"))] for i in f.index])

    b = pd.read_csv(T / "r1_vs_r4_metrics.csv")
    rows = []
    for c in ("XGB|H5+S+T", "MLP|H5+S+T", "XGB|H5", "MARKOV|H5", "XGB|H1"):
        p = b[(b.cell == c) & (b.scope == "pooled")].set_index("metric")
        rows.append([c, *(f"{p.value_first[m]:.3f} / {p.value_second[m]:.3f}" for m in ("macro_f1",)), *(iv(p.loc[m], 3) for m in ("macro_f1", "accuracy", "balanced_accuracy"))])
    write("r1_r4", "lllll", ["Cell", "Macro-F1 R1 / R4", "$\\Delta$ macro-F1", "$\\Delta$ accuracy", "$\\Delta$ balanced accuracy"], rows)
    q = pd.read_csv(T / "r1_vs_r4_per_class.csv")
    q = q[q.cell == "XGB|H5+S+T"].set_index(["metric", "class"])
    rows = []
    for c in CL:
        t = [f"{q.at[(m, c), 'value_R0']:.2f} / {q.at[(m, c), 'value_first']:.2f} / {q.at[(m, c), 'value_second']:.2f}" for m in ("precision", "recall")]
        rows.append([c, f"{int(q.at[('f1', c), 'support']):,}".replace(",", "{,}"), *t, iv(q.loc[("f1", c)], 3)])
    write("per_class", "lrlll", ["Class", "Support", "Precision R0 / R1 / R4", "Recall R0 / R1 / R4", "$\\Delta$F1, R4 $-$ R1 [95\\% CI]"], rows)

    n = pd.read_csv(T / "r0_r1_transition_counts.csv")
    k = lambda v: f"{int(v):,}".replace(",", "{,}")  # noqa: E731
    write("transitions", "lrrrrr", ["Actual class", "Both right", "Corrected by R1", "New error by R1", "Both wrong", "Net R1 $-$ R0"],
          [[r["class"], k(r["both right"]), k(r["corrected by R1"]), k(r["new error by R1"]), k(r["both wrong"]), f"${int(r['net correct (R1 - R0)']):+d}$"] for _, r in n.iterrows()])

    e = pd.read_csv(T / "examples_r0_r1.csv")
    L = ["# Real match situations: R1 against R0 (XGB|H5+S+T, development matches only)", "",
         "**Selection (deterministic, no hand-picking).** For each actual class and outcome: take the most frequent (current event, R0 label, R1 label)",
         "pattern, and in it the row with the median p(actual). The examples are typical of that pattern, not of all rows of the class.",
         "`n` = rows with this class and outcome; `pattern` = rows sharing the pattern.", "",
         "**Reading.** R1 decides argmax p_c / π_c^γ with γ = 0.45. *Score ratio* = R1 score of the R1 label over that of the R0 label.",
         "The raw description of the next event is shown for the reader only; the model never sees it. The same holds for pass outcomes and end locations of the current event.", ""]
    for c in CL:
        L += [f"## {c}", ""]
        for _, r in e[e.actual == c].iterrows():
            if r.n_category == 0:
                L += [f"**{r.category}: no such row.**", ""]
                continue
            L += [f"**{r.category}** (n = {int(r.n_category):,}; pattern = {int(r.n_pattern):,}) - {r.match}, period {int(r.period)}, row {int(r.row_id)}, match {int(r.match_id)}",
                  f"- History: {r.history}", f"- Now: {r.current_event_raw}. Next: {r['next_event_raw (not a model input)']}",
                  f"- Snapshot: {r.distance_to_goal:.0f} m to goal, nearest opponent {r.nearest_opponent:.1f} m, {int(r.opponents_within_5m)} opponents within 5 m",
                  f"- Probabilities: {r.top4}; p(actual) = {r.p_actual:.3f}",
                  f"- R0: **{r.R0}**, R1: **{r.R1}**" + (f" (score ratio {r.score_ratio_R1_over_R0:.2f})" if r.R0 != r.R1 else " (no switch)"), ""]
    (D / "examples_r0_r1.md").write_text("\n".join(L))
    pick = [("Pressure", "corrected by R1"), ("Goal Keeper", "corrected by R1"), ("Dispossessed", "corrected by R1"), ("Pass", "new error by R1"),
            ("Carry", "new error by R1"), ("Interception", "both wrong"), ("Ball Recovery", "both wrong")]
    rows = []
    for c, g in pick:
        r = e[(e.actual == c) & (e.category == g)].iloc[0]
        rows.append([g, r.match.replace(" v ", " -- "), f"{r.current_event_raw.split(' ')[0]} {r.current}", c, f"{r.R0} ({r.p_R0:.2f})", f"{r.R1} ({r.p_R1:.2f})", f"{r.p_actual:.2f}"])
    write("examples", "lllllll", ["Outcome", "Match", "Current event", "Actual next", "R0 label ($p$)", "R1 label ($p$)", "$p$(actual)"], rows)
    print(len(e), "category cells,", int((e.n_category > 0).sum()), "examples")
    assert np.isclose(n.iloc[:15]["support"].sum(), 690147)


if __name__ == "__main__":
    main()
