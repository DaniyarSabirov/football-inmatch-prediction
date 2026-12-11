r"""Experiment 8 evaluation: assembles verified out-of-fold predictions and writes

- model_comparison.csv          overall metrics per (arm, family, configuration) + historical baselines
- tables/model_comparison_by_fold.csv
- per_class_metrics.csv         per-class precision / recall / F1 / AP + per-class log-loss contribution
- calibration_results.csv       top-class ECE / MCE and classwise ECE (15 equal-width bins)
- tables/calibration_bins.csv   reliability-diagram bins (for figures)
- bootstrap_comparisons.csv     paired match-level bootstrap (seed 7, 1000 replicates), Holm for C1-C3
- spatial_improvements.csv      Delta_spatial = L(history-only) - L(history+spatial) per window / family
- feature_group_ablation.csv    H1 + single group vs H1; LOGO of H5+S-GEO+S-VIS if available
- tables/training_summary.csv   selected rounds / C, iterations, convergence, timing per fold
- tables/matched_vs_historical.csv  refitted history-only baselines vs the stored historical predictions

Only the 690,147 canonical development rows are used (no final-test match is loaded). Re-runnable
while training is still in progress: configurations without 5 verified folds are skipped and listed.

Usage: .venv/bin/python scripts/spatial_experiment8/evaluate.py [--bootstrap-reps 1000]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.spatial_experiment8 import data as D  # noqa: E402
from src.spatial_experiment8 import evaluation as V  # noqa: E402
from src.spatial_experiment8 import progress  # noqa: E402
from src.unified_benchmark import evaluation as E  # noqa: E402

OUT = D.OUT_DIR
TAB = OUT / "tables"
CONFIGS = ["H1", "H1+S-GEO", "H5", "H5+S-GEO", "H2", "H2+S-GEO", "H1+S-ACTOR", "H1+S-LOCAL",
           "H1+S-DIRECTIONAL", "H1+S-SHAPE", "H1+S-VIS", "S-GEO", "H5+S-VIS", "H5+S-GEO+S-VIS"]
ARMS = {"primary": CONFIGS, "tuning_sensitivity": ["H5", "H5+S-GEO"],
        "exploratory": ["H5+S-GEO+S-VIS-minus-S-ACTOR", "H5+S-GEO+S-VIS-minus-S-LOCAL",
                        "H5+S-GEO+S-VIS-minus-S-DIRECTIONAL", "H5+S-GEO+S-VIS-minus-S-SHAPE",
                        "H5+S-GEO+S-VIS-minus-S-VIS", "H1+S-LOCAL-exclGK"]}
FAMILIES = ["XGB", "MLR"]
N_BINS = 15


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ calibration
def calibration(y: np.ndarray, p: np.ndarray, n_bins: int = N_BINS):
    """Top-class reliability (ECE, MCE) and classwise ECE with equal-width bins on [0, 1]."""
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(float)
    b = np.clip(np.digitize(conf, edges[1:-1], right=True), 0, n_bins - 1)
    rows, ece, mce = [], 0.0, 0.0
    for i in range(n_bins):
        s = b == i
        if s.any():
            gap = abs(correct[s].mean() - conf[s].mean())
            ece += s.mean() * gap
            mce = max(mce, gap)
            rows.append({"kind": "top", "class_id": -1, "bin": i, "n": int(s.sum()),
                         "mean_predicted": float(conf[s].mean()), "observed": float(correct[s].mean())})
    cw = []
    for k in range(p.shape[1]):
        pk, yk = p[:, k], (y == k).astype(float)
        bk = np.clip(np.digitize(pk, edges[1:-1], right=True), 0, n_bins - 1)
        e = 0.0
        for i in range(n_bins):
            s = bk == i
            if s.any():
                e += s.mean() * abs(yk[s].mean() - pk[s].mean())
                rows.append({"kind": "class", "class_id": k, "bin": i, "n": int(s.sum()),
                             "mean_predicted": float(pk[s].mean()), "observed": float(yk[s].mean())})
        cw.append(e)
    return {"ece_top": ece, "mce_top": mce, "classwise_ece_mean": float(np.mean(cw)),
            **{f"classwise_ece_{E.CLASSES[k]}": cw[k] for k in range(len(cw))}}, rows


def per_class_nll(y, p):
    """Per-class contribution to the strict mean log loss: sum_{i: y_i=k} -log p_{i,k} / N."""
    nll = E.nll_rows(y, p)
    return np.array([nll[y == k].sum() / len(y) for k in range(p.shape[1])])


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj, running = np.empty(m), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj.tolist()


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap-reps", type=int, default=1000)
    args = ap.parse_args()
    progress.update("evaluation", "running", "evaluation", "assembling verified checkpoints")
    t0 = time.perf_counter()
    can = D.load_canonical()
    man, y, groups, fold = can.manifest, can.y, can.match, can.fold
    log(f"canonical rows {len(y)}, matches {len(np.unique(groups))}")

    preds, metas, missing = {}, {}, []
    for arm, cfgs in ARMS.items():
        for fam in FAMILIES:
            for c in cfgs:
                if V.available(arm, fam, c):
                    preds[(arm, fam, c)], metas[(arm, fam, c)] = V.assemble(arm, fam, c, man)
                elif arm != "exploratory":
                    missing.append(f"{arm}/{fam}/{c}")
    for fam, w in [(f, w) for f in FAMILIES for w in ("H1", "H2", "H5")]:
        preds[("historical", fam, w)] = V.historical_predictions(fam, w, man)
    # sensitivity: MLR checkpoints that missed the gradient criterion replaced by their Newton-polished
    # predictions (scripts/spatial_experiment8/mlr_solver_validation.py --mode polish); converged folds as stored
    pos = pd.Series(np.arange(len(man)), index=man["row_id"].to_numpy())
    for c in ("H1+S-GEO", "H5+S-GEO"):
        if ("primary", "MLR", c) not in preds:
            continue
        P, used = preds[("primary", "MLR", c)].copy(), 0
        for k, m in enumerate(metas[("primary", "MLR", c)]):
            vd = D.ART_DIR / "solver_validation/polish" / c.replace("+", "_") / f"fold{k}"
            if not m["refit"]["converged"]:
                if not (vd / "proba.npy").exists():
                    used = -1
                    break
                rid = np.load(V.checkpoint_root("primary", "MLR", c) / f"fold{k}" / "row_id.npy")
                P[pos.loc[rid].to_numpy()] = np.load(vd / "proba.npy")
                used += 1
        if used >= 0:
            E.check_probabilities(P)
            preds[("polished", "MLR", c)] = P
            log(f"polished sensitivity set MLR {c}: {used} folds replaced")
    log(f"assembled {len(preds)} prediction sets; missing {len(missing)}")

    # ---- overall, by fold, per class, calibration
    rows, frows, pcrows, calrows, binrows = [], [], [], [], []
    for (arm, fam, c), p in preds.items():
        m, pc = E.evaluate(y, p)
        cal, bins = calibration(y, p)
        key = {"arm": arm, "family": fam, "configuration": c}
        rows.append({**key, **{k: m[k] for k in ("n_rows", "strict_nll", "n_true_class_zero", "clipped_nll", "brier",
                                                 "accuracy", "macro_f1", "weighted_f1", "shot_ap", "macro_ap",
                                                 "n_classes_predicted")},
                     "ece_top": cal["ece_top"], "classwise_ece_mean": cal["classwise_ece_mean"]})
        calrows.append({**key, **cal})
        binrows += [{**key, **b} for b in bins]
        pcn = per_class_nll(y, p)
        for _, r in pc.iterrows():
            pcrows.append({**key, **r.to_dict(), "nll_contribution": pcn[int(r["class_id"])]})
        for k in range(5):
            s = fold == k
            mk, _ = E.evaluate(y[s], p[s])
            frows.append({**key, "fold": k, **{q: mk[q] for q in ("n_rows", "strict_nll", "clipped_nll", "brier",
                                                                   "accuracy", "macro_f1")}})
    comp = pd.DataFrame(rows)
    comp.to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame(frows).to_csv(TAB / "model_comparison_by_fold.csv", index=False)
    pd.DataFrame(pcrows).to_csv(OUT / "per_class_metrics.csv", index=False)
    pd.DataFrame(calrows).to_csv(OUT / "calibration_results.csv", index=False)
    pd.DataFrame(binrows).to_csv(TAB / "calibration_bins.csv", index=False)
    log("overall / fold / class / calibration tables written")

    # ---- matched-protocol vs historical baselines (no bootstrap; identity check of the protocol)
    mv = []
    for fam in FAMILIES:
        for w in ("H1", "H2", "H5"):
            if ("primary", fam, w) in preds:
                a, b = preds[("historical", fam, w)], preds[("primary", fam, w)]
                mv.append({"family": fam, "window": w,
                           "historical_strict_nll": float(E.nll_rows(y, a).mean()),
                           "matched_strict_nll": float(E.nll_rows(y, b).mean()),
                           "difference_matched_minus_historical": float(E.nll_rows(y, b).mean() - E.nll_rows(y, a).mean()),
                           "max_abs_probability_difference": float(np.abs(a - b).max()),
                           "argmax_agreement": float((a.argmax(1) == b.argmax(1)).mean())})
    pd.DataFrame(mv).to_csv(TAB / "matched_vs_historical.csv", index=False)

    # ---- comparisons (reference A, comparison B): positive log-loss diff = B better
    comps = []
    for fam in FAMILIES:
        for i, w in enumerate(("H1", "H2", "H5")):
            comps.append(("primary", fam, w, f"{w}+S-GEO", f"C{i + 1}", "confirmatory"))
        for g in ("S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE"):
            comps.append(("primary", fam, "H1", f"H1+{g}", "D1", "descriptive"))
        comps += [("primary", fam, "H1", "H1+S-VIS", "D2", "descriptive"),
                  ("primary", fam, "H5", "H5+S-VIS", "D2", "descriptive"),
                  ("primary", fam, "H5+S-GEO", "H5+S-GEO+S-VIS", "D3", "descriptive"),
                  ("primary", fam, "H5", "H5+S-GEO+S-VIS", "D3", "descriptive")]
        for w in ("H1", "H2", "H5"):
            comps.append(("primary", fam, w, "S-GEO", "D4", "descriptive"))
        comps += [("primary", fam, "H1", "H2", "D4", "descriptive"), ("primary", fam, "H1", "H5", "D4", "descriptive"),
                  ("primary", fam, "H5", "H1+S-GEO", "D4", "descriptive"),
                  ("tuning_sensitivity", fam, "H5", "H5+S-GEO", "D6", "descriptive")]
        if fam == "MLR":
            comps += [("polished", fam, "H1", "H1+S-GEO", "C1-polished", "sensitivity"),
                      ("polished", fam, "H5", "H5+S-GEO", "C3-polished", "sensitivity")]
        for c in ARMS["exploratory"]:
            ref = "H1+S-LOCAL" if c.endswith("exclGK") else "H5+S-GEO+S-VIS"
            comps.append(("exploratory", fam, ref, c, "E1" if "minus" in c else "E2", "exploratory"))
    for c in CONFIGS:
        comps.append(("primary", "MLR|XGB", c, c, "family", "descriptive"))

    mult_cache = {}
    brows = []
    for arm, fam, a, b, qid, status in comps:
        if fam == "MLR|XGB":
            ka, kb = ("primary", "MLR", a), ("primary", "XGB", b)
        else:
            ka = (arm if arm not in ("exploratory", "polished") else "primary", fam, a)
            kb = (arm, fam, b)
            if arm == "tuning_sensitivity":
                ka = (arm, fam, a)
        if ka not in preds or kb not in preds:
            continue
        r = V.paired_bootstrap(y, preds[ka], preds[kb], groups, n_rep=args.bootstrap_reps, seed=7)
        brows.append({"question": qid, "status": status, "family": fam, "arm": arm,
                      "reference": f"{ka[0]}:{ka[1]}:{ka[2]}", "comparison": f"{kb[0]}:{kb[1]}:{kb[2]}",
                      "reference_strict_nll": float(E.nll_rows(y, preds[ka]).mean()),
                      "comparison_strict_nll": float(E.nll_rows(y, preds[kb]).mean()), **r})
        log(f"bootstrap {qid} {fam} {a} -> {b}: dNLL {r['strict_nll_diff']:+.5f} "
            f"[{r['strict_nll_diff_ci_low']:+.5f}, {r['strict_nll_diff_ci_high']:+.5f}]")
    bt = pd.DataFrame(brows)
    if len(bt):
        bt["holm_adjusted_p"] = np.nan
        for fam in FAMILIES:
            s = (bt["status"] == "confirmatory") & (bt["family"] == fam)
            if s.sum() == 3:
                bt.loc[s, "holm_adjusted_p"] = holm(bt.loc[s, "strict_nll_p_two_sided"].tolist())
        bt["holm_note"] = np.where(bt["status"] == "confirmatory",
                                   "Holm over C1-C3 within family (only when all 3 available)", "")
    bt.to_csv(OUT / "bootstrap_comparisons.csv", index=False)

    # ---- E3: complete-case re-scoring (rows whose snapshot orientation is resolved at prediction time)
    unres = pd.read_parquet(D.FEATURE_TABLE, columns=["row_id", "snapshot_orientation_unresolved"])
    if not np.array_equal(unres["row_id"].to_numpy(), man["row_id"].to_numpy()):
        raise RuntimeError("feature table not aligned")
    cc = unres["snapshot_orientation_unresolved"].to_numpy() == 0
    e3 = []
    for (arm, fam, c), p in preds.items():
        if arm in ("primary", "historical"):
            e3.append({"arm": arm, "family": fam, "configuration": c, "rows_all": len(y), "rows_complete_case": int(cc.sum()),
                       "strict_nll_all": float(E.nll_rows(y, p).mean()),
                       "strict_nll_complete_case": float(E.nll_rows(y[cc], p[cc]).mean())})
    e3 = pd.DataFrame(e3)
    e3["difference"] = e3.strict_nll_complete_case - e3.strict_nll_all
    e3.to_csv(TAB / "exploratory_complete_case.csv", index=False)

    # ---- spatial improvements and ablation
    si = []
    for fam in FAMILIES:
        for base, sp in [("H1", "H1+S-GEO"), ("H2", "H2+S-GEO"), ("H5", "H5+S-GEO"), ("H1", "H1+S-VIS"),
                         ("H5", "H5+S-VIS"), ("H5", "H5+S-GEO+S-VIS")]:
            if ("primary", fam, base) in preds and ("primary", fam, sp) in preds:
                la = float(E.nll_rows(y, preds[("primary", fam, base)]).mean())
                lb = float(E.nll_rows(y, preds[("primary", fam, sp)]).mean())
                row = bt[(bt["family"] == fam) & (bt["reference"] == f"primary:{fam}:{base}")
                         & (bt["comparison"] == f"primary:{fam}:{sp}")] if len(bt) else pd.DataFrame()
                si.append({"family": fam, "history_only": base, "history_plus_spatial": sp, "L_history_only": la,
                           "L_history_plus_spatial": lb, "delta_spatial": la - lb, "relative_improvement": (la - lb) / la,
                           "ci_low": float(row["strict_nll_diff_ci_low"].iloc[0]) if len(row) else np.nan,
                           "ci_high": float(row["strict_nll_diff_ci_high"].iloc[0]) if len(row) else np.nan,
                           "share_matches_improved": float(row["share_matches_improved"].iloc[0]) if len(row) else np.nan})
    pd.DataFrame(si).to_csv(OUT / "spatial_improvements.csv", index=False)

    ab = []
    for fam in FAMILIES:
        if ("primary", fam, "H1") in preds:
            l0 = float(E.nll_rows(y, preds[("primary", fam, "H1")]).mean())
            for g in ("S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS", "S-GEO"):
                k = ("primary", fam, f"H1+{g}")
                if k in preds:
                    l1 = float(E.nll_rows(y, preds[k]).mean())
                    ab.append({"family": fam, "kind": "add-one-group to H1", "group": g, "reference": "H1",
                               "configuration": f"H1+{g}", "L_reference": l0, "L_configuration": l1,
                               "gain_vs_reference": l0 - l1})
        full = ("primary", fam, "H5+S-GEO+S-VIS")
        if full in preds:
            lf = float(E.nll_rows(y, preds[full]).mean())
            for c in ARMS["exploratory"]:
                if "minus" in c and ("exploratory", fam, c) in preds:
                    l1 = float(E.nll_rows(y, preds[("exploratory", fam, c)]).mean())
                    ab.append({"family": fam, "kind": "leave-one-group-out of H5+S-GEO+S-VIS (exploratory)",
                               "group": c.split("minus-")[1], "reference": "H5+S-GEO+S-VIS", "configuration": c,
                               "L_reference": lf, "L_configuration": l1, "gain_vs_reference": lf - l1})
    pd.DataFrame(ab).to_csv(OUT / "feature_group_ablation.csv", index=False)

    # ---- training summary
    ts = []
    for (arm, fam, c), ms in metas.items():
        for m in ms:
            r = {"arm": arm, "family": fam, "configuration": c, "fold": m["fold"], "seconds": m["seconds"],
                 "n_features": m.get("n_features") or (m.get("refit") or {}).get("n_features"),
                 "config_sha256": m["config_sha256"][:12]}
            if fam == "XGB":
                r.update({"selected_candidate": m["selected_candidate"], "n_estimators": m["n_estimators"],
                          "rounds_at_max": m["rounds_at_max"], "selected_inner_log_loss": m["selected_inner_log_loss"],
                          "selected_equals_last_trained": all(cd["best_rounds"] == cd["rounds_trained"]
                                                              for cd in m["candidates"] if cd["candidate"] == m["selected_candidate"])})
            else:
                rf = m["refit"]
                r.update({"selected_C": m["selected_C"], "n_iter_float32": rf["n_iter_float32"],
                          "n_iter_float64": rf["n_iter_float64"], "max_abs_gradient": rf["max_abs_gradient"],
                          "converged": rf.get("converged"),
                          "inner_fits_all_converged": all(f.get("converged", True) for f in m["inner_fits"])})
            ts.append(r)
    pd.DataFrame(ts).to_csv(TAB / "training_summary.csv", index=False)

    (TAB / "evaluation_status.json").write_text(json.dumps(
        {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "prediction_sets": len(preds), "missing": missing,
         "bootstrap_replicates": args.bootstrap_reps, "seconds": time.perf_counter() - t0}, indent=2))
    progress.update("evaluation", "completed" if not missing else "running", "evaluation",
                    f"{len(preds)} prediction sets evaluated; {len(missing)} missing",
                    outputs=["model_comparison.csv", "bootstrap_comparisons.csv", "spatial_improvements.csv"])
    log(f"done in {time.perf_counter() - t0:.0f}s; missing: {missing}")


if __name__ == "__main__":
    main()
