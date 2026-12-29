"""Experiment 11, Research Task E and section 14: experimental coverage matrix and revised Tables A-D.

Sources (all verified by experiment 11's loader; numbers recomputed from saved OOF predictions, not copied):
  behaviour/all_cells_metrics.csv (410 stored cells) and pilot/pilot_metrics.csv (ST-MARKOV, recovered here).
Status vocabulary (prompt section 13):
  AVAILABLE                 verified canonical result (690,147 rows, 5 folds), source given
  RECOVERED_EXP11           missing before, run in experiment 11 (registered pilot amendment)
  S1 omitted                experiment exists but was omitted from the earlier unified table
  S4 implementable, not run implementation exists (or needs only registration), never executed
  S5 no implementation      the required implementation does not exist
  S7 inappropriate          mathematically / scientifically inapplicable as defined (reason given)
  ANALOGUE                  the family cannot take the continuous representation; a discretised analogue
                            exists (named) - shown in a separate, labelled row, never as the same representation
Tables: strict NLL (nats/row), plus macro-F1, balanced accuracy, accuracy and macro AP in companion tables.
Formatting rule: NO bold. Each table has two explicit marker columns instead: the best configuration WITHIN
the row (row-wise) and, in a footer row, the best family WITHIN each column (column-wise), so the two cannot
be confused; ties are reported when values agree to 4 decimals.
Outputs: results/.../coverage/coverage_matrix.csv, coverage_matrix.md; results/.../tables/table_{A,B,C,D}_*.csv
and revised_tables.md
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
R = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28"

CONFIGS = {"A": ["H1", "H2", "H5"], "B": ["H1+S", "H2+S", "H5+S"], "C": ["H1+T", "H2+T", "H5+T"],
           "D": ["H1+S+T", "H2+S+T", "H5+S+T"]}
TITLES = {"A": "History-based prediction", "B": "Spatially augmented prediction (S = continuous S-GEO, 40 columns)",
          "C": "Temporally augmented prediction (T = aligned T_w: T-CLOCK + gaps of lags 1..w-1)",
          "D": "Spatio-temporal prediction (S-GEO + aligned T_w)"}


def source_key(row: str, cfg: str):
    """(source, family, stored config) of the canonical cell, or None."""
    w = cfg.split("+")[0]
    has_s, has_t = "+S" in cfg, cfg.endswith("+T") or "+S+T" in cfg
    fam = row
    if fam == "MARKOV" and not has_s and not has_t:
        return ("unified", "MARKOV", w)
    if fam == "NB" and not has_s and not has_t:
        return ("unified", "NB", w)
    if fam in ("MLR", "XGB"):
        if has_t:
            return ("exp10", fam, cfg)
        return ("exp8", fam, w + ("+S-GEO" if has_s else ""))
    if fam in ("MLP", "LSTM"):
        if has_t:
            return ("exp10", fam, cfg)
        return ("exp9", fam, w + ("+S-GEO" if has_s else ""))
    if fam in ("RF-mix", "RF-orig") and has_t:
        return ("exp11", fam, cfg)                                    # F2 (experiment 11)
    if fam in ("RF-mix", "RF-orig", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T"):
        if has_t:
            return None
        return ("exp9", fam, w + ("+S-GEO" if has_s else ""))
    if fam == "HMM" and not has_s and not has_t:
        return ("exp9", "HMM", w)
    # discretised analogues (separate labelled rows)
    if fam == "SMARKOV [S-DISC-ZP]" and has_s and not has_t:
        return ("exp9", "SMARKOV", w + "+S-DISC-ZP")
    if fam == "T-MARKOV [T-DISC]" and has_t and not has_s:
        return ("exp10", "T-MARKOV", w + "+T")
    if fam == "ST-MARKOV [S-DISC-ZP x T-DISC]" and has_s and has_t:
        return ("exp11", "ST-MARKOV", w + "+S-DISC-ZP+T-DISC")
    if fam == "HMM [S-DISC-ZONE emission]" and has_s and not has_t:
        return ("exp9", "HMM", w + "+S-DISC-ZONE")
    # F3: interpolated hierarchical-Dirichlet chains (experiment 11; beta by nested inner CV)
    hd = {"MARKOV-HD [interp. Dirichlet]": ("MARKOV", not has_s and not has_t, ""),
          "SMARKOV-HD [S-DISC-ZP, interp.]": ("SMARKOV", has_s and not has_t, "+S-DISC-ZP"),
          "T-MARKOV-HD [T-DISC, interp.]": ("T-MARKOV", has_t and not has_s, "+T-DISC"),
          "ST-MARKOV-HD [S-DISC-ZP x T-DISC, interp.]": ("ST-MARKOV", has_s and has_t, "+S-DISC-ZP+T-DISC")}
    if fam in hd and hd[fam][1]:
        return ("exp11", fam, f"{hd[fam][0]}|{w}{hd[fam][2]} (F3 hd)")
    # F4 ablation rows (H5+S only)
    if fam == "HNB-hist-T [V3 decorrelated, F4]" and cfg == "H5+S":
        return ("exp11", fam, "HNB-hist-T|H5+S V3 (F4)")
    if fam == "HNB-hist [V4 spatial weight eta, F4]" and cfg == "H5+S":
        return ("exp11", fam, "HNB-hist|H5+S V4ext block eta (F4)")
    return None


REASON = {
    ("MARKOV", "S"): ("ANALOGUE", "a count model has no finite state for 40 continuous S-GEO columns; discretised analogue SMARKOV [S-DISC-ZP] (36 states) is shown in its own row"),
    ("MARKOV", "T"): ("ANALOGUE", "continuous T_w has no count representation; analogue T-MARKOV [T-DISC] (one binned gap / stoppage flag)"),
    ("MARKOV", "ST"): ("ANALOGUE", "analogue ST-MARKOV [S-DISC-ZP x T-DISC] recovered in experiment 11 (exploratory)"),
    ("NB", "S"): ("ANALOGUE", "categorical NB cannot take continuous S; hybrid NB (HNB-*) is the registered adaptation"),
    ("NB", "T"): ("S5 no implementation", "no temporal likelihood factors registered for NB/HNB; small extension (feature types for T columns) needed"),
    ("NB", "ST"): ("S5 no implementation", "as NB+T"),
    ("HNB", "T"): ("S5 no implementation", "HybridNB code exists but temporal columns have no registered feature type; experiment 10 registered only MLR/XGB/MLP/LSTM/T-MARKOV; low scientific priority (H7: NB deteriorates with correlated features)"),
    ("HNB", "ST"): ("S5 no implementation", "as HNB+T"),
    ("HMM", "S"): ("ANALOGUE", "continuous Gaussian emissions not implemented for this task (failed historically in experiment 1, another task); zone emission analogue shown in its own row"),
    ("HMM", "T"): ("S5 no implementation", "no temporal emission model; exploratory family that is worse than MARKOV"),
    ("HMM", "ST"): ("S5 no implementation", "as HMM+T"),
    ("RF", "T"): ("S4 implementable, not run", "experiment-9 RF fold code takes any column list; experiment 10 did not register RF (cost ~10 min/fold for +S+T)"),
    ("RF", "ST"): ("S4 implementable, not run", "as RF+T"),
}


def md_table(df: pd.DataFrame) -> str:
    cols = [df.index.name or ""] + list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, r in df.iterrows():
        out.append("| " + " | ".join([str(i)] + [str(v) for v in r.values]) + " |")
    return "\n".join(out)


def family_group(f: str) -> str:
    if f.startswith("HNB"):
        return "HNB"
    if f.startswith("RF"):
        return "RF"
    return f


def main():
    (R / "coverage").mkdir(exist_ok=True)
    (R / "tables").mkdir(exist_ok=True)
    m = pd.read_csv(R / "behaviour/all_cells_metrics.csv")
    pm = pd.read_csv(R / "pilot/pilot_metrics.csv")
    lookup = {(s, f, c): r for s, f, c, r in zip(m.source, m.family, m.config, m.to_dict("records"))}
    for w in (1, 2, 5):
        r = pm[pm.cell == f"ST-MARKOV|H{w}+S-DISC-ZP+T-DISC"]
        if len(r):
            lookup[("exp11", "ST-MARKOV", f"H{w}+S-DISC-ZP+T-DISC")] = r.iloc[0].to_dict()
    p2 = pd.read_csv(R / "phase2/phase2_metrics.csv").set_index("cell")
    for w in (1, 2, 5):
        for v in ("RF-orig", "RF-mix"):
            for cfg in (f"H{w}+T", f"H{w}+S+T"):
                lab = f"{v}|{cfg} (F2)"
                if lab in p2.index:
                    lookup[("exp11", v, cfg)] = p2.loc[lab].to_dict()
    for fam in ("MARKOV-HD [interp. Dirichlet]", "SMARKOV-HD [S-DISC-ZP, interp.]", "T-MARKOV-HD [T-DISC, interp.]",
                "ST-MARKOV-HD [S-DISC-ZP x T-DISC, interp.]", "HNB-hist-T [V3 decorrelated, F4]", "HNB-hist [V4 spatial weight eta, F4]"):
        for cfg in [c for v in CONFIGS.values() for c in v]:
            key = source_key(fam, cfg)
            if key and key[2] in p2.index:
                lookup[key] = p2.loc[key[2]].to_dict()
    rows_order = ["MARKOV", "SMARKOV [S-DISC-ZP]", "T-MARKOV [T-DISC]", "ST-MARKOV [S-DISC-ZP x T-DISC]", "HMM",
                  "HMM [S-DISC-ZONE emission]", "NB", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T", "MLR",
                  "RF-orig", "RF-mix", "XGB", "MLP", "LSTM", "MARKOV-HD [interp. Dirichlet]", "SMARKOV-HD [S-DISC-ZP, interp.]",
                  "T-MARKOV-HD [T-DISC, interp.]", "ST-MARKOV-HD [S-DISC-ZP x T-DISC, interp.]", "HNB-hist-T [V3 decorrelated, F4]",
                  "HNB-hist [V4 spatial weight eta, F4]"]
    cov = []
    allcfg = [c for v in CONFIGS.values() for c in v]
    for fam in rows_order:
        for cfg in allcfg:
            key = source_key(fam, cfg)
            kind = "ST" if "+S+T" in cfg else ("S" if "+S" in cfg else ("T" if cfg.endswith("+T") else "H"))
            rec = {"family": fam, "configuration": cfg}
            if key is not None and key in lookup:
                rec.update(status="RECOVERED_EXP11" if key[0] == "exp11" else "AVAILABLE",
                           source="|".join(key), strict_nll=lookup[key]["strict_nll"],
                           note="exploratory adapted family" if fam in ("HMM", "HMM [S-DISC-ZONE emission]") or "[" in fam or fam.startswith("HNB") else "")
            elif "F4]" in fam:
                rec.update(status="S7 inappropriate (row scope)", note="F4 ablation row: registered for H5+S only")
            elif "[" in fam:
                base_kind = {"SMARKOV [S-DISC-ZP]": "S", "T-MARKOV [T-DISC]": "T", "ST-MARKOV [S-DISC-ZP x T-DISC]": "ST",
                             "HMM [S-DISC-ZONE emission]": "S", "MARKOV-HD [interp. Dirichlet]": "H",
                             "SMARKOV-HD [S-DISC-ZP, interp.]": "S", "T-MARKOV-HD [T-DISC, interp.]": "T",
                             "ST-MARKOV-HD [S-DISC-ZP x T-DISC, interp.]": "ST"}[fam]
                rec.update(status="S7 inappropriate (row scope)", note=f"analogue row defined only for {base_kind} configurations")
            else:
                st, why = REASON.get((family_group(fam), kind), REASON.get((fam, kind), ("S8 insufficient evidence", "no rule matched")))
                rec.update(status=st, note=why)
            cov.append(rec)
    # extra columns of interest (spatial-only and visibility)
    for fam, key in [("MLR", ("exp8", "MLR", "S-GEO")), ("XGB", ("exp8", "XGB", "S-GEO")), ("MLP", ("exp9", "MLP", "S-GEO")),
                     ("RF-mix", ("exp9", "RF-mix", "S-GEO")), ("LSTM", None), ("FusionHead", ("exp9", "FusionHead", "S-GEO"))]:
        rec = {"family": fam, "configuration": "S (spatial only)"}
        if key and key in lookup:
            rec.update(status="AVAILABLE", source="|".join(key), strict_nll=lookup[key]["strict_nll"],
                       note="FusionHead = the LSTM-fusion head without a sequence branch (not an LSTM)" if fam == "FusionHead" else "")
        else:
            rec.update(status="S7 inappropriate", note="an LSTM needs an event sequence; spatial-only comparator is FusionHead")
        cov.append(rec)
    cov = pd.DataFrame(cov)
    cov.to_csv(R / "coverage/coverage_matrix.csv", index=False)
    piv = cov[cov.configuration.isin(allcfg)].pivot(index="family", columns="configuration", values="status").reindex(rows_order)[allcfg]
    short = piv.replace({"AVAILABLE": "OK", "RECOVERED_EXP11": "NEW", "ANALOGUE": "analogue row", "S4 implementable, not run": "S4",
                         "S5 no implementation": "S5", "S7 inappropriate (row scope)": "·", "S7 inappropriate": "S7"})
    lines = ["# Experimental coverage matrix (experiment 11)", "",
             "OK = verified canonical result; NEW = recovered in experiment 11 (exploratory); analogue row = the family cannot take "
             "the continuous representation, its discretised analogue is a separate row; S4 = implementable, never run; "
             "S5 = implementation does not exist; · = analogue row not defined for this configuration. Reasons per cell: "
             "`coverage_matrix.csv` (column `note`).", "", md_table(short), ""]
    (R / "coverage/coverage_matrix.md").write_text("\n".join(lines))

    # ------------------------------------------------------------------ revised tables
    md = ["# Revised unified comparison tables (experiment 11)", "",
          "All values recomputed from the saved out-of-fold predictions on the identical canonical population "
          "(690,147 rows, 304 matches, 5 match-grouped folds). Strict NLL in nats per row; `inf` = at least one exact "
          "zero probability on a true class (count in column `zeros`). **No bold is used.** `best in row` names the "
          "row-wise best configuration; the `best in column` footer names the column-wise best family. Values that "
          "agree to 4 decimals are reported as ties. Families in square brackets use a DISCRETISED representation "
          "(S-DISC / T-DISC), not S-GEO / T_w, and are not the same model on the same features. Protocol notes: MLR = "
          "experiment 8 L-BFGS, C = 10 fixed (the unified benchmark's nested-C MLR differs by <= 2e-5 nats on H1-H5); "
          "XGB = theta_A fixed, rounds by inner CV; MLP / LSTM-fusion = experiment 9 fixed candidate; LSTM-fusion is "
          "architecturally different from the experiment-6C LSTM. Missing cells: see the coverage matrix.", ""]
    metrics = ["strict_nll", "macro_f1", "balanced_accuracy", "accuracy", "macro_ap"]
    for t, cfgs in CONFIGS.items():
        out = []
        for fam in rows_order:
            rec = {"family": fam}
            for cfg in cfgs:
                key = source_key(fam, cfg)
                r = lookup.get(key) if key else None
                for mt in metrics:
                    rec[f"{cfg}|{mt}"] = None if r is None else r.get(mt)
                rec[f"{cfg}|zeros"] = None if r is None else r.get("n_true_class_zero")
                st = cov[(cov.family == fam) & (cov.configuration == cfg)].status.iloc[0]
                rec[f"{cfg}|status"] = st
            if any(rec[f"{c}|strict_nll"] is not None for c in cfgs):
                out.append(rec)
        df = pd.DataFrame(out)
        df.to_csv(R / f"tables/table_{t}_{TITLES[t].split(' (')[0].lower().replace(' ', '_')}.csv", index=False)
        md += [f"## Table {t} - {TITLES[t]}", ""]
        for mt, lab, better in (("strict_nll", "strict NLL (lower is better)", "min"), ("macro_f1", "macro-F1 (argmax decisions)", "max"),
                                ("balanced_accuracy", "balanced accuracy (argmax)", "max"), ("accuracy", "accuracy (argmax)", "max"),
                                ("macro_ap", "macro average precision", "max")):
            hdr = "| family | " + " | ".join(cfgs) + " | best in row |"
            md += [f"**{lab}**", "", hdr, "|" + "---|" * (len(cfgs) + 2)]
            colvals = {c: [] for c in cfgs}
            for rec in out:
                vals = []
                for c in cfgs:
                    v = rec[f"{c}|{mt}"]
                    if v is None or (isinstance(v, float) and np.isnan(v)):
                        st = rec[f"{c}|status"]
                        vals.append(f"n/a ({st.split()[0]})")
                    else:
                        z = rec[f"{c}|zeros"]
                        vals.append("inf (zeros %d)" % z if mt == "strict_nll" and np.isinf(v) else f"{v:.4f}")
                        if np.isfinite(v):
                            colvals[c].append((round(v, 4), rec["family"]))
                fin = [(round(rec[f"{c}|{mt}"], 4), c) for c in cfgs if rec[f"{c}|{mt}"] is not None and np.isfinite(rec[f"{c}|{mt}"])]
                if fin:
                    best = (min if better == "min" else max)(v for v, _ in fin)
                    br = ", ".join(c for v, c in fin if v == best) + (" (tie)" if sum(v == best for v, _ in fin) > 1 else "")
                else:
                    br = "-"
                md.append(f"| {rec['family']} | " + " | ".join(vals) + f" | {br} |")
            foot = []
            for c in cfgs:
                if colvals[c]:
                    best = (min if better == "min" else max)(v for v, _ in colvals[c])
                    fams = [f for v, f in colvals[c] if v == best]
                    foot.append(", ".join(fams) + (" (tie)" if len(fams) > 1 else ""))
                else:
                    foot.append("-")
            md += [f"| *best in column* | " + " | ".join(foot) + " | |", ""]
    (R / "tables/revised_tables.md").write_text("\n".join(md))
    print(short.to_string())


if __name__ == "__main__":
    main()
