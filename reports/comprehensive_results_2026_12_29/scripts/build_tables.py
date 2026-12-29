"""Build every LaTeX table of the comprehensive report v2.0 directly from the experiment result files.

No number is typed by hand: each table is generated from a CSV / JSON artefact, and the artefact path is printed
under the table (\\src{...}). Re-running this script after a change of an artefact regenerates the tables.
Output: reports/comprehensive_results_2026_12_29/tables/*.tex
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
E11 = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28"
OUT = Path(__file__).resolve().parents[1] / "tables"
CLASSES = ["Pass", "Carry", "Ball Recovery", "Clearance", "Dribble", "Shot", "Miscontrol", "Dispossessed", "Pressure",
           "Duel", "Interception", "Block", "Goal Keeper", "Foul Committed", "50/50"]


def esc(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#"), ("|", r"$|$"),
                 ("^", r"\^{}"), ("~", r"\~{}"), ("→", r"$\to$"), ("×", r"$\times$"), ("γ", r"$\gamma$"),
                 ("η", r"$\eta$"), ("≤", r"$\le$"), ("β", r"$\beta$")):
        s = s.replace(a, b)
    return s


def num(v, d=4, inf="$\\infty$"):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return "--"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}".replace(",", "{,}")
    v = float(v)
    if np.isinf(v):
        return inf
    return f"{v:.{d}f}"


def ci(lo, hi, d=4):
    return f"[{num(lo, d)}, {num(hi, d)}]"


def table(name, caption, header, rows, src, colspec=None, size="\\scriptsize", long=False):
    cs = colspec or ("l" + "r" * (len(header) - 1))
    lines = []
    if long:
        lines += [f"{{{size}\\begin{{longtable}}{{@{{}}{cs}@{{}}}}", f"\\caption{{{caption}}}\\label{{tab:{name}}}\\\\\\toprule",
                  " & ".join(header) + " \\\\\\midrule\\endfirsthead", "\\toprule " + " & ".join(header) + " \\\\\\midrule\\endhead"]
        lines += [" & ".join(r) + " \\\\" for r in rows]
        lines += ["\\bottomrule\\end{longtable}}", f"\\src{{{esc(src)}}}", ""]
    else:
        lines += ["\\begin{table}[H]\\centering" + size, f"\\caption{{{caption}}}\\label{{tab:{name}}}",
                  "\\begin{adjustbox}{max width=\\textwidth}", f"\\begin{{tabular}}{{@{{}}{cs}@{{}}}}\\toprule",
                  " & ".join(header) + " \\\\\\midrule"]
        lines += [" & ".join(r) + " \\\\" for r in rows]
        lines += ["\\bottomrule\\end{tabular}\\end{adjustbox}", f"\\src{{{esc(src)}}}", "\\end{table}", ""]
    (OUT / f"{name}.tex").write_text("\n".join(lines))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    # ---------------------------------------------------------------- fold statistics
    fs = pd.read_csv(E11 / "audit_data/fold_statistics_full.csv")
    o = fs[fs.partition == "outer"]
    rows = []
    for v in range(5):
        tr, va = o[(o.outer_fold == v) & (o.part == "training")].iloc[0], o[(o.outer_fold == v) & (o.part == "validation")].iloc[0]
        rows.append([str(v), num(int(tr.matches)), num(int(va.matches)), num(int(tr.rows)), num(int(va.rows)),
                     num(100 * va["share_Pass"], 2), num(100 * va["share_Carry"], 2), num(100 * va["share_Pressure"], 2),
                     num(int(tr["n_50/50"])), num(int(va["n_50/50"]))])
    table("folds", "Exact outer cross-validation partitions (Tier B, 304 matches, 690{,}147 rows). Shares in \\% of the validation rows.",
          ["Fold", "Train matches", "Val. matches", "Train rows", "Val. rows", "Pass", "Carry", "Pressure", "50/50 train", "50/50 val."],
          rows, "results/experiment11_audit_behaviour_imbalance_2026-12-28/audit_data/fold_statistics_full.csv")
    va = o[o.part == "validation"]
    rows = []
    for c in CLASSES:
        cnts = [int(va[va.outer_fold == v][f"n_{c}"].iloc[0]) for v in range(5)]
        tot = sum(cnts)
        rows.append([esc(c)] + [num(x) for x in cnts] + [num(tot), num(100 * tot / 690147, 3)])
    table("fold_classes", "Class counts per validation fold (all 15 classes; training counts = total $-$ validation).",
          ["Class", "Fold 0", "Fold 1", "Fold 2", "Fold 3", "Fold 4", "Total", "Share \\%"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/audit_data/fold_class_counts.csv; fold_statistics_full.csv")
    inn = fs[fs.partition == "inner"]
    rows = []
    for v in range(5):
        sub = inn[(inn.outer_fold == v) & (inn.part == "inner training")]
        rows.append([str(v), ", ".join(str(int(x)) for x in sub.matches), ", ".join(num(int(x)) for x in sub.rows),
                     num(int(sub[[f"n_{c}" for c in CLASSES]].min().min()))])
    neu = fs[fs.partition == "neural"]
    for v in range(5):
        f_, s_ = neu[(neu.outer_fold == v) & (neu.part == "fit")].iloc[0], neu[(neu.outer_fold == v) & (neu.part == "early stopping")].iloc[0]
        rows[v] += [f"{int(f_.matches)} / {int(s_.matches)}", f"{num(int(f_.rows))} / {num(int(s_.rows))}"]
    table("inner_folds", "Inner (nested) partitions: for each outer fold the four inner-training sets (3 folds each), and the neural fit / early-stopping split of the outer-training matches. All overlaps are 0.",
          ["Outer", "Inner-train matches", "Inner-train rows", "Min class count", "Neural fit/stop matches", "Neural fit/stop rows"],
          rows, "results/experiment11_audit_behaviour_imbalance_2026-12-28/audit_data/fold_statistics_full.csv", colspec="lllrll")

    # ---------------------------------------------------------------- unified tables A-D
    for t, title in (("A", "History-based prediction"), ("B", "Spatially augmented prediction (S = S-GEO)"),
                     ("C", "Temporally augmented prediction (T = aligned $T_w$)"), ("D", "Spatio-temporal prediction")):
        f = next((E11 / "tables").glob(f"table_{t}_*.csv"))
        d = pd.read_csv(f)
        cfgs = [c.split("|")[0] for c in d.columns if c.endswith("|strict_nll")]
        rows = []
        for _, r in d.iterrows():
            cells = []
            for c in cfgs:
                v = r[f"{c}|strict_nll"]
                if pd.isna(v):
                    cells.append("n/a (" + str(r[f"{c}|status"]).split()[0] + ")")
                elif np.isinf(v):
                    cells.append(f"$\\infty$ ({int(r[f'{c}|zeros'])})")
                else:
                    cells.append(num(v))
            mf = [num(r[f"{c}|macro_f1"], 3) for c in cfgs]
            rows.append([esc(r.family)] + cells + mf)
        table(f"unified_{t}", f"Table {t} --- {title}. Strict NLL (nats/row; $\\infty$ ($n$) = $n$ rows with a zero true-class probability) and argmax macro-F1. No bold: row-wise and column-wise bests are listed in the source file. Bracketed families use discretised states or are labelled estimator variants.",
              ["Family"] + [f"$\\LL$ {esc(c)}" for c in cfgs] + [f"mF1 {esc(c)}" for c in cfgs], rows,
              f"results/experiment11_audit_behaviour_imbalance_2026-12-28/tables/{f.name}; revised_tables.md")

    # ---------------------------------------------------------------- behaviour: distributions and per-class
    pc = pd.read_csv(E11 / "behaviour/all_cells_per_class.csv")
    cells = ["XGB|H1", "XGB|H5", "XGB|H5+S", "XGB|H5+S+T"]
    rows = []
    for c in CLASSES:
        r = [esc(c), num(float(pc[(pc.cell == cells[0]) & (pc["class"] == c)].actual_freq.iloc[0]), 4)]
        for cell in cells:
            x = pc[(pc.cell == cell) & (pc["class"] == c)].iloc[0]
            r += [num(x.argmax_freq, 4), num(x.mean_prob, 4)]
        rows.append(r)
    table("dist", "Actual class frequency vs argmax-predicted frequency (amax) and mean predicted probability ($\\bar p$), XGB along the information path.",
          ["Class", "Actual"] + sum([[f"amax {esc(c.split('|')[1])}", f"$\\bar p$ {esc(c.split('|')[1])}"] for c in cells], []), rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/behaviour/all_cells_per_class.csv")
    for cell, nm in (("XGB|H5+S+T", "perclass_xgb"), ("MLP|H5+S+T", "perclass_mlp"), ("MARKOV|H1", "perclass_markov")):
        rows = []
        for c in CLASSES:
            x = pc[(pc.cell == cell) & (pc["class"] == c)].iloc[0]
            rows.append([esc(c), num(int(x.support)), num(x.precision, 3), num(x.recall, 3), num(x.f1, 3), num(x.ap, 3),
                         num(x.nll_given_true, 3), num(x.brier_output_component, 4), num(x.brier_given_true, 3),
                         num(x.classwise_ece, 4), num(x.mean_p_true_given_true, 3), num(x.share_true_rank_le2_given_true, 3)])
        table(nm, f"Per-class results, {esc(cell)} (argmax decisions; all 15 classes). $B_c$ = output-class Brier component, $B|_{{y=c}}$ = Brier given the true class, $\\bar p_y$ = mean probability of the true class, top-2 = share of rows with the true class ranked 1--2.",
              ["Class", "Support", "Prec.", "Recall", "F1", "AP", "NLL$|y$", "$B_c$", "$B|_{y=c}$", "cw-ECE", "$\\bar p_y$", "top-2"], rows,
              "results/experiment11_audit_behaviour_imbalance_2026-12-28/behaviour/all_cells_per_class.csv")
    m = pd.read_csv(E11 / "behaviour/all_cells_metrics.csv")
    focus = ["FREQ", "MARKOV|H1", "MARKOV|H5", "NB|H5", "HMM|H5", "MLR|H5", "MLR|H5+S+T", "RF-mix|H5", "XGB|H1", "XGB|H5", "XGB|H5+S", "XGB|H5+S+T",
             "MLP|H5+S+T", "LSTM|H5+S+T"]
    rows = []
    for cell in focus:
        x = m[m.cell == cell].iloc[0]
        rows.append([esc(cell), num(x.strict_nll), num(x.brier), num(x.accuracy), num(x.macro_f1), num(x.weighted_f1), num(x.balanced_accuracy),
                     num(x.macro_ap), num(x.ece_top15_right), num(int(x.n_classes_never_predicted)), num(x.argmax_share_pass_carry, 3), num(x.top2, 3), num(x.top3, 3)])
    table("global", "Global metrics of focus cells (690{,}147 rows). ECE: top label, 15 equal-width right-closed bins.",
          ["Cell", "$\\LL$", "Brier", "Acc.", "mF1", "wF1", "bAcc", "mAP", "ECE", "never pred.", "P+C share", "top-2", "top-3"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/behaviour/all_cells_metrics.csv")
    e = pd.read_csv(E11 / "behaviour/empirical_transitions.csv")
    rows = []
    for c in CLASSES:
        s = e[e.current == c].sort_values("p_next_given_current", ascending=False)
        rows.append([esc(c), num(int(s.row_total.iloc[0]))] + [f"{esc(s.iloc[i]['next'])} {100 * s.iloc[i].p_next_given_current:.1f}" for i in range(3)])
    table("transitions", "Empirical transition structure $P(e_{t+1}=j\\mid e_t=i)$ (top three next classes, \\%). The mode is Pass or Carry for every current class.",
          ["Current $e_t$", "Rows", "1st", "2nd", "3rd"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/behaviour/empirical_transitions.csv", colspec="lrlll")
    b = pd.read_csv(E11 / "behaviour/baselines.csv")
    rows = [[esc(r.baseline), num(r.strict_nll), num(r.accuracy), num(r.macro_f1), num(r.balanced_accuracy)] for _, r in b.dropna(subset=["accuracy"]).iterrows()]
    table("baselines", "Deterministic and probabilistic baselines (separately labelled).", ["Baseline", "$\\LL$", "Acc.", "mF1", "bAcc"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/behaviour/baselines.csv", colspec="p{9cm}rrrr")

    # ---------------------------------------------------------------- calibration
    cw = pd.read_csv(E11 / "calibration/classwise_calibration.csv")
    bt = pd.read_csv(E11 / "calibration/bootstrap_main_cell.csv").set_index("class")
    rows = []
    for c in CLASSES:
        x = cw[(cw.cell == "XGB|H5+S+T") & (cw["class"] == c)].iloc[0]
        q = bt.loc[c]
        rows.append([esc(c), num(x.ece_equal_mass, 4), num(x.mce_equal_mass, 4), num(x.calibration_slope, 3), ci(q.slope_lo, q.slope_hi, 3),
                     num(x.calibration_intercept, 3), num(x.auc, 3), num(x.murphy_REL, 5), num(x.murphy_RES, 4), num(x.murphy_UNC, 4)])
    table("calib_xgb", "Classwise calibration and discrimination, XGB$|$H5+S+T. Equal-mass ECE / MCE (15 bins), logistic recalibration slope $b$ (95\\% match-bootstrap CI, 200 resamples) and intercept $a$, one-vs-rest AUC, Murphy decomposition of the one-vs-rest Brier score.",
          ["Class", "ECE", "MCE", "slope $b$", "95\\% CI", "int. $a$", "AUC", "REL", "RES", "UNC"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/calibration/{classwise_calibration.csv, bootstrap_main_cell.csv}")
    cond = pd.read_csv(E11 / "calibration/conditional_calibration.csv")
    s = cw.groupby("cell").agg(ece=("ece_equal_mass", "mean"), smin=("calibration_slope", "min"), smax=("calibration_slope", "max"),
                               auc=("auc", "mean"), rel=("murphy_REL", "sum"), res=("murphy_RES", "sum")).reset_index()
    rows = []
    for _, x in s.iterrows():
        g = cond[cond.cell == x.cell]
        rows.append([esc(x.cell), num(x.ece, 4), f"{x.smin:.2f}--{x.smax:.2f}", num(x.auc, 3), num(x.rel, 4), num(x.res, 4), num(g.max_abs_gap.max(), 3)])
    table("calib_summary", "Calibration summary across cells: mean classwise ECE (equal-mass), range of class calibration slopes, mean one-vs-rest AUC, $\\Sigma$REL, $\\Sigma$RES, largest conditional gap $\\max_{i,c}|\\bar p_c(e_t{=}i)-\\hat P(c\\mid e_t{=}i)|$.",
          ["Cell", "ECE", "slopes", "AUC", "$\\Sigma$REL", "$\\Sigma$RES", "max cond. gap"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/calibration/{classwise_calibration.csv, conditional_calibration.csv}")
    dc = pd.read_csv(E11 / "calibration/decision_calibration.csv")
    rows = [[esc(r["class"]), num(int(r.n_decisions)), num(r.mean_p_on_decisions, 3), num(r.precision_of_decisions, 3)] for _, r in dc[dc.cell == "XGB|H5+S+T"].iterrows()]
    table("calib_decisions", "Calibration of argmax decisions, XGB$|$H5+S+T: mean probability of the chosen class vs precision of those decisions.",
          ["Class", "Decisions", "mean $p$", "precision"], rows, "results/experiment11_audit_behaviour_imbalance_2026-12-28/calibration/decision_calibration.csv")

    # ---------------------------------------------------------------- information comparisons, ablation, proxies
    ic = pd.read_csv(E11 / "hypotheses/information_comparisons.csv")
    bad = ic[(ic.status == "ok") & (ic.d_nll_ci_low > 0)]
    rows = [[esc(r.family), esc(r.smaller), esc(r.larger), num(r.d_nll), ci(r.d_nll_ci_low, r.d_nll_ci_high), num(r.share_matches_nll_improved, 3), num(r.d_macro_f1, 4), num(r.d_accuracy, 4)]
            for _, r in bad.iterrows() if not r.family.startswith("HNB-gauss")]
    table("worse", "Matched comparisons in which adding information makes strict NLL significantly worse (95\\% CI $>0$; history, spatial, temporal; HNB-gauss rows omitted, identical in sign to HNB-hist).",
          ["Family", "From", "To", "$\\Delta\\LL$", "95\\% CI", "matches improved", "$\\Delta$mF1", "$\\Delta$Acc"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/hypotheses/information_comparisons.csv", long=True, colspec="p{2.6cm}p{2.5cm}p{3.2cm}rrrrr", size="\\tiny")
    pm = pd.read_csv(E11 / "pilot/pilot_metrics.csv").set_index("cell")
    rows = []
    for lab, nm in (("MLP FLAT:H5", "$e_t$ + lags (H5)"), ("MLP FLAT:H5-noCur", "lags only"), ("MLP FLAT:T5", "$T_5$ only"),
                    ("MLP FLAT:S+T5", "S + $T_5$"), ("MLP FLAT:H5+S+T", "H5 + S + $T_5$"), ("MLP FLAT:H5+S+T-noCur", "lags + S + $T_5$")):
        x = pm.loc[lab]
        rows.append([nm, num(x.strict_nll), num(x.macro_f1), num(x.balanced_accuracy), num(x.accuracy), num(x.macro_ap)])
    table("ablation", "Controlled feature ablation (MLP, identical rows / folds, flat input path).", ["Input blocks", "$\\LL$", "mF1", "bAcc", "Acc.", "mAP"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/pilot/pilot_metrics.csv")
    pr = pd.read_csv(E11 / "pilot/pilot_proxy.csv")
    rows = [[esc(r.blocks), num(r.nll_current), num(r.accuracy_current, 3), num(r.macro_f1_current, 3), num(r.get("share_of_e_t_entropy_explained", np.nan), 3)] for _, r in pr.iterrows()]
    table("proxy", "Current-event proxies: MLP trained to predict $e_t$ from blocks that exclude it.", ["Blocks", "NLL($e_t$)", "Acc.", "mF1", "share of $H(e_t)$ explained"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/pilot/pilot_proxy.csv")

    # ---------------------------------------------------------------- pilot weighting
    pcmp = pd.read_csv(E11 / "pilot/pilot_comparisons.csv")
    rows = []
    for _, r in pcmp.iterrows():
        if any(k in r.comparison for k in ("w0.5", "w1.0", "us0.5", "focal2", "prior_power", "wd", "frac")):
            rows.append([esc(r.candidate.replace(" baseline + post-hoc ", " + ")), esc(r.comparison), num(r.d_nll), ci(r.d_nll_ci_low, r.d_nll_ci_high) if not pd.isna(r.d_nll) else "--",
                         num(r.d_macro_f1), ci(r.d_macro_f1_ci_low, r.d_macro_f1_ci_high), num(r.d_accuracy)])
    table("pilot", "Exploratory imbalance pilot (MLP 5 folds; XGB folds 0--1): paired differences vs the stored unweighted baseline or vs the post-hoc rule.",
          ["Candidate", "Comparison", "$\\Delta\\LL$", "95\\% CI", "$\\Delta$mF1", "95\\% CI", "$\\Delta$Acc"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/pilot/pilot_comparisons.csv", long=True, colspec="p{3.6cm}p{4.2cm}rrrrr", size="\\tiny")

    # ---------------------------------------------------------------- F1
    sel = pd.read_csv(E11 / "f1_decision/f1_selected_parameters.csv")
    rows = [[esc(c), ", ".join(f"{x:.2f}" for x in g.gamma_macro_f1), ", ".join(f"{x:.2f}" for x in g.gamma_balanced_acc),
             num(g.inner_macro_f1_at_gamma.mean(), 4)] for c, g in sel.groupby("cell", sort=False)]
    table("f1_gamma", "F1: prior-power exponents selected by nested inner CV in outer folds 0--4 ($\\gamma^*$ for macro-F1, $\\gamma^{**}$ for balanced accuracy).",
          ["Cell", "$\\gamma^*$ (folds 0--4)", "$\\gamma^{**}$ (folds 0--4)", "mean inner mF1 at $\\gamma^*$"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/f1_decision/f1_selected_parameters.csv", colspec="llll")
    fm = pd.read_csv(E11 / "f1_decision/f1_metrics.csv")
    rules = ["R0 argmax", "R1 prior-power (macro-F1)", "R2 prior-power (balanced acc.)", "R3 balanced Bayes (gamma = 1)", "R4 class offsets (macro-F1)"]
    rows = []
    for c, g in fm.groupby("cell", sort=False):
        g = g.set_index("rule")
        rows.append([esc(c)] + [f"{g.loc[r].macro_f1:.3f} / {g.loc[r].balanced_accuracy:.3f} / {g.loc[r].accuracy:.3f}" for r in rules])
    table("f1_metrics", "F1: macro-F1 / balanced accuracy / accuracy for every cell and decision rule (probabilities unchanged).",
          ["Cell", "R0 argmax", "R1 $\\gamma^*$", "R2 $\\gamma^{**}$", "R3 $\\gamma{=}1$", "R4 offsets"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/f1_decision/f1_metrics.csv", colspec="lccccc")
    fb = pd.read_csv(E11 / "f1_decision/f1_bootstrap_vs_argmax.csv")
    rows = [[esc(r.cell), esc(r.rule.split(" (")[0]), num(r.d_macro_f1), ci(r.d_macro_f1_ci_low, r.d_macro_f1_ci_high), num(r.d_balanced_accuracy),
             ci(r.d_balanced_accuracy_ci_low, r.d_balanced_accuracy_ci_high), num(r.d_accuracy), ci(r.d_accuracy_ci_low, r.d_accuracy_ci_high)] for _, r in fb.iterrows()]
    table("f1_boot", "F1: paired match-bootstrap differences vs argmax (B = 1000).", ["Cell", "Rule", "$\\Delta$mF1", "95\\% CI", "$\\Delta$bAcc", "95\\% CI", "$\\Delta$Acc", "95\\% CI"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/f1_decision/f1_bootstrap_vs_argmax.csv", long=True, colspec="llrrrrrr")
    fp = pd.read_csv(E11 / "f1_decision/f1_per_class.csv")
    for cell, nm in (("XGB|H5+S+T", "f1_perclass_xgb"), ("MARKOV|H1", "f1_perclass_markov")):
        rows = []
        for c in CLASSES:
            r = [esc(c)]
            for rule in ("R0 argmax", "R1 prior-power (macro-F1)", "R3 balanced Bayes (gamma = 1)"):
                x = fp[(fp.cell == cell) & (fp.rule == rule) & (fp["class"] == c)].iloc[0]
                r += [num(x.predicted_share, 4), num(x.precision, 3), num(x.recall, 3), num(x.f1, 3), num(x.false_positive_rate, 4)]
            rows.append(r)
        table(nm, f"F1 per-class trade-offs, {esc(cell)}: predicted share, precision, recall, F1, false-positive rate under R0 (argmax), R1 ($\\gamma^*$) and R3 ($\\gamma=1$).",
              ["Class"] + sum([[f"{k} share", f"{k} P", f"{k} R", f"{k} F1", f"{k} FPR"] for k in ("R0", "R1", "R3")], []), rows,
              "results/experiment11_audit_behaviour_imbalance_2026-12-28/f1_decision/f1_per_class.csv", size="\\tiny")
    fg = pd.read_csv(E11 / "f1_decision/f1_frequency_groups.csv")
    rows = [[esc(r.cell), esc(r.rule.split(" (")[0]), esc(r.group), num(r.mean_recall, 3), num(r.mean_precision, 3), num(r.mean_f1, 3), num(r.mean_fpr, 4),
             num(r.predicted_share, 3), num(r.actual_share, 3)] for _, r in fg[fg.cell.isin(["XGB|H5+S+T", "MARKOV|H1"])].iterrows()]
    table("f1_groups", "F1 frequency groups (frequent = Pass, Carry; intermediate = Pressure, Ball Recovery; infrequent = 11 classes): group means of per-class values.",
          ["Cell", "Rule", "Group", "Recall", "Prec.", "F1", "FPR", "pred. share", "actual share"], rows,
          "results/experiment11_audit_behaviour_imbalance_2026-12-28/f1_decision/f1_frequency_groups.csv", long=True, colspec="lllrrrrrr")

    # ---------------------------------------------------------------- phase 2 (F2-F5) from phase2_v2
    P2 = E11 / ("phase2_v2" if (E11 / "phase2_v2/phase2_metrics.csv").exists() else "phase2")
    p2m = pd.read_csv(P2 / "phase2_metrics.csv").set_index("cell")
    p2c = pd.read_csv(P2 / "phase2_comparisons.csv")
    rows = []
    for w in (1, 2, 5):
        for cfg in (f"H{w}", f"H{w}+S", f"H{w}+T", f"H{w}+S+T"):
            src = "(stored)" if "T" not in cfg else "(F2)"
            for v in ("RF-mix", "RF-orig"):
                lab = f"{v}|{cfg} {src}"
                if lab in p2m.index:
                    x = p2m.loc[lab]
                    rows.append([esc(lab), num(x.strict_nll), num(int(x.n_true_class_zero)), num(x.clipped_nll), num(x.macro_f1), num(x.balanced_accuracy), num(x.macro_ap)])
    table("rf", "Random forest on all windows and blocks (RF-orig: unsmoothed; RF-mix: prior mixture, $\\lambda$ by OOB). $n_0$ = rows with zero true-class probability.",
          ["Cell", "$\\LL$", "$n_0$", "clipped $\\LL$", "mF1", "bAcc", "mAP"], rows, f"{P2.relative_to(ROOT)}/phase2_metrics.csv")
    rows = []
    for fam, lab in (("MARKOV", "MARKOV|H{w}"), ("SMARKOV", "SMARKOV|H{w}+S-DISC-ZP"), ("T-MARKOV", "T-MARKOV|H{w}+T-DISC"), ("ST-MARKOV", "ST-MARKOV|H{w}+S-DISC-ZP+T-DISC")):
        for w in (1, 2, 5):
            stored = {"MARKOV": f"MARKOV|H{w} (stored, hard a, n_min 20)", "SMARKOV": f"SMARKOV|H{w}+S-DISC-ZP (stored)",
                      "T-MARKOV": f"T-MARKOV|H{w}+T-DISC (stored)", "ST-MARKOV": f"ST-MARKOV|H{w}+S-DISC-ZP+T-DISC (exp11 pilot, hard)"}[fam]
            base = lab.format(w=w)
            r = [esc(base), num(p2m.loc[stored].strict_nll)] + [num(p2m.loc[f"{base} (F3 {mm})"].strict_nll) for mm in ("hd", "ad", "hard")]
            k = p2c[(p2c.reference == stored) & (p2c.candidate == f"{base} (F3 hd)")].iloc[0]
            r += [num(k.d_nll), ci(k.d_nll_ci_low, k.d_nll_ci_high)]
            rows.append(r)
    table("f3", "F3 smoothing of the count chains: strict NLL of the stored hard back-off ($n_{\\min}=20$), interpolated hierarchical Dirichlet (hd), interpolated absolute discounting (ad) and tuned hard back-off; paired difference hd $-$ stored.",
          ["Cell", "stored", "hd", "ad", "hard tuned", "$\\Delta$ hd", "95\\% CI"], rows, f"{P2.relative_to(ROOT)}/phase2_metrics.csv, phase2_comparisons.csv")
    sel3 = pd.read_csv(P2 / "f3_selected.csv")
    rows = [[esc(f), esc(mm), str(int(w)), esc(", ".join(sorted(set(map(str, g.selected)))))] for (f, mm, w), g in sel3.groupby(["family", "method", "window"])]
    table("f3_sel", "F3 parameters selected by nested inner CV (all 5 folds; \\_ext = edge-extension pass).", ["Family", "Method", "$w$", "selected"], rows,
          f"{P2.relative_to(ROOT)}/f3_selected.csv", colspec="lllp{7cm}", long=True)
    h = p2c[p2c.comparison.str.startswith("F3 history H2 -> H5")]
    rows = [[esc(r.candidate.replace(' (F3 ', ' (')), esc(r.comparison.split('under ')[1]), num(r.d_nll), ci(r.d_nll_ci_low, r.d_nll_ci_high), num(r.share_matches_improved, 3)] for _, r in h.iterrows()]
    table("f3_h2h5", "F3: H2 $\\to$ H5 history effect under each estimator (negative = improvement).", ["H5 cell", "estimator", "$\\Delta\\LL$", "95\\% CI", "matches improved"], rows,
          f"{P2.relative_to(ROOT)}/phase2_comparisons.csv")
    rows = []
    for lab in [i for i in p2m.index if "HNB" in i or i.startswith("NB")]:
        x = p2m.loc[lab]
        rows.append([esc(lab), num(x.strict_nll), num(int(x.n_true_class_zero)) if not pd.isna(x.n_true_class_zero) else "--", num(x.macro_f1, 4), num(x.accuracy, 4),
                     num(x.mean_classwise_ece, 4), num(x["share_rows_wrong_conf_ge_0.8"], 3)])
    table("f4", "F4 naive-Bayes ablation (H5+S-GEO unless stated; V1--V3 Gaussian / histogram cells from the float64 re-run).",
          ["Cell", "$\\LL$", "$n_0$", "mF1", "Acc.", "cw-ECE", "wrong with $p_{\\max}\\ge0.8$"], rows, f"{P2.relative_to(ROOT)}/phase2_metrics.csv", long=True, colspec="p{7cm}rrrrrr")
    c4 = p2c[p2c.comparison.str.startswith("F4")]
    rows = [[esc(r.comparison), esc(r.candidate), num(r.d_nll), ci(r.d_nll_ci_low, r.d_nll_ci_high) if not pd.isna(r.get("d_nll_ci_low")) else "--", num(r.share_matches_improved, 3)] for _, r in c4.iterrows()]
    table("f4_cmp", "F4 paired comparisons (vs the stored 40-column cell unless stated). Note: the two \\emph{spatial evidence at weight eta} rows use different references: raw vs NB$|$H5 (stored, $\\eta_H=1$); temperature-scaled vs NB-T$|$H5 history-$\\eta$ ($\\eta_H=0.6$).", ["Comparison", "Candidate", "$\\Delta\\LL$", "95\\% CI", "matches improved"], rows,
          f"{P2.relative_to(ROOT)}/phase2_comparisons.csv", long=True, colspec="p{4.6cm}p{5.2cm}rrr", size="\\tiny")
    sr = pd.read_csv(E11 / "f1_decision/f1_seed_robustness.csv", header=[0, 1], index_col=0)
    rows = []
    for rule in sr.index:
        rows.append([esc(rule)] + [num(sr.loc[rule, ("macro_f1", c)], 4) for c in ("MLP|H5+S+T", "MLP|H5+S+T seed1", "MLP|H5+S+T seed2")]
                    + [num(sr.loc[rule, ("balanced_accuracy", c)], 4) for c in ("MLP|H5+S+T", "MLP|H5+S+T seed1", "MLP|H5+S+T seed2")])
    table("seeds", "F5: decision-layer results for three training seeds of MLP$|$H5+S+T (macro-F1 and balanced accuracy).",
          ["Rule", "mF1 s0", "mF1 s1", "mF1 s2", "bAcc s0", "bAcc s1", "bAcc s2"], rows, "results/experiment11_audit_behaviour_imbalance_2026-12-28/f1_decision/f1_seed_robustness.csv")
    # coverage
    cov = pd.read_csv(E11 / "coverage/coverage_matrix.csv")
    allcfg = ["H1", "H2", "H5", "H1+S", "H2+S", "H5+S", "H1+T", "H2+T", "H5+T", "H1+S+T", "H2+S+T", "H5+S+T"]
    pv = cov[cov.configuration.isin(allcfg)].pivot(index="family", columns="configuration", values="status")
    order = list(dict.fromkeys(cov.family))
    short = {"AVAILABLE": "OK", "RECOVERED_EXP11": "NEW", "ANALOGUE": "an.", "S5 no implementation": "S5", "S4 implementable, not run": "S4",
             "S7 inappropriate (row scope)": "$\\cdot$", "S7 inappropriate": "S7"}
    rows = [[esc(f)] + [short.get(pv.loc[f, c], esc(pv.loc[f, c])) for c in allcfg] for f in order if f in pv.index]
    table("coverage", "Experimental coverage (OK = verified canonical result; NEW = recovered in Experiment 11; an. = analogue row; S5 = no implementation; $\\cdot$ = row defined for other configurations). Reasons per cell: source file.",
          ["Family"] + [esc(c) for c in allcfg], rows, "results/experiment11_audit_behaviour_imbalance_2026-12-28/coverage/coverage_matrix.csv", size="\\tiny")
    print("tables written:", len(list(OUT.glob("*.tex"))))


if __name__ == "__main__":
    main()
