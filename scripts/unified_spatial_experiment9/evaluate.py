"""Experiment-9 evaluation (Phase F/G): every available benchmark cell on the identical 690,147 canonical rows.

Re-runnable at any time: cells whose predictions are not yet complete are listed as pending in the coverage
matrix and skipped. One evaluator for every model (``src/unified_benchmark/evaluation.py``; experiment 8's
calibration / per-class NLL / Holm helpers imported unchanged).

Outputs (results/unified_spatial_benchmark_experiment9_2026-12-09/):
  model_comparison.csv                 one row per (arm, variant, configuration): all headline metrics
  tables/unified_<metric>_wide.csv     strict / clipped NLL, Brier, accuracy, macro-F1, weighted-F1, Shot AP
  per_class_metrics.csv                per class, every cell (precision, recall, F1, AP, NLL contribution)
  tables/model_comparison_by_fold.csv  per outer fold
  tables/per_match_nll.csv             per match strict NLL (all cells)
  calibration_results.csv, tables/calibration_bins.csv
  tables/confusion_matrices.csv        main cells
  tables/shot_pr_curves.csv            Shot precision-recall points, main cells
  comparisons.csv                      paired match-bootstrap comparisons (point, 95 % CI, p, Holm, shares)
  spatial_improvements.csv             Delta_{m,w} and R_{m,w} for every family and window
  tables/coverage_matrix_final.csv     status of every registered cell
  tables/hyperparameter_selection.csv, tables/convergence_diagnostics.csv, tables/training_time.csv,
  tables/rf_zero_probability_diagnostics.csv, tables/evaluation_status.json

Usage: python scripts/unified_spatial_experiment9/evaluate.py [--reps 1000] [--quick]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from scripts.spatial_experiment8.evaluate import calibration, holm, per_class_nll  # noqa: E402
from src.unified_benchmark import evaluation as E  # noqa: E402
from src.unified_spatial_experiment9 import common as C  # noqa: E402
from src.unified_spatial_experiment9 import registry as R  # noqa: E402
from src.unified_spatial_experiment9 import sources as SRC  # noqa: E402

OUT = C.OUT_DIR
TAB = OUT / "tables"
MAIN_WINDOWS = (1, 2, 5)
CONT_VARIANTS = ["MLR", "XGB", "MLP", "LSTM", "RF-orig", "RF-mix", "HNB-hist", "HNB-gauss", "HNB-hist-T", "HNB-gauss-T"]
HOLM_FAMILY = ["MLP", "LSTM", "RF-mix", "HNB-hist"]
GROUPS = ["S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS"]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cell_list(arm: str = "primary") -> list[tuple[str, str]]:
    return [(c["variant"], c["feature_configuration"]) for c in R.coverage_cells() if c["applicable"]]


def comparison_specs(have: set) -> list[dict]:
    """(question, kind, ref cell, comparison cell). kind: holm (registered family) | reanalysis | descriptive."""
    specs = []

    def add(q, kind, a, b):
        if a in have and b in have:
            specs.append({"question": q, "kind": kind, "reference": a, "comparison": b})
    for v in CONT_VARIANTS:
        for w in MAIN_WINDOWS:
            kind = "holm_family" if v in HOLM_FAMILY else ("experiment8_reanalysis" if v in ("XGB", "MLR") else "descriptive")
            add("D_spatial (H_w -> H_w+S-GEO)", kind, (v, f"H{w}"), (v, f"H{w}+S-GEO"))
            add("S-VIS increment (H_w+S-GEO -> +S-VIS)", "descriptive", (v, f"H{w}+S-GEO"), (v, f"H{w}+S-GEO+S-VIS"))
            add("full spatial (H_w -> H_w+S-GEO+S-VIS)", "descriptive", (v, f"H{w}"), (v, f"H{w}+S-GEO+S-VIS"))
            for g in GROUPS:
                add(f"single group (H_w -> H_w+{g})", "descriptive", (v, f"H{w}"), (v, f"H{w}+{g}"))
        add("H5 vs H1+S-GEO", "descriptive", (v, "H5"), (v, "H1+S-GEO"))
        add("H2 -> H5 (history only)", "descriptive", (v, "H2"), (v, "H5"))
        add("H2+S-GEO -> H5+S-GEO", "descriptive", (v, "H2+S-GEO"), (v, "H5+S-GEO"))
        for s in ("S-GEO", "S-GEO+S-VIS", "S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS"):
            vv = "FusionHead" if v == "LSTM" else v
            add(f"spatial-only vs frequency ({s})", "descriptive", ("FREQ", "none"), (vv, s))
    for w in MAIN_WINDOWS:
        for q in ("S-DISC-ZONE", "S-DISC-PRESS", "S-DISC-ZP"):
            add(f"spatial Markov (MARKOV H_w -> SMARKOV H_w+{q})", "adapted", ("MARKOV", f"H{w}"), ("SMARKOV", f"H{w}+{q}"))
        add("HMM zone emission (HMM H_w -> HMM H_w+S-DISC-ZONE)", "exploratory", ("HMM", f"H{w}"), ("HMM", f"H{w}+S-DISC-ZONE"))
        add("HMM vs Markov (MARKOV H_w -> HMM H_w)", "exploratory", ("MARKOV", f"H{w}"), ("HMM", f"H{w}"))
        add("original NB -> HNB-hist (history only)", "descriptive", ("NB", f"H{w}"), ("HNB-hist", f"H{w}"))
        for cfg in (f"H{w}", f"H{w}+S-GEO", f"H{w}+S-GEO+S-VIS"):
            add("RF-orig -> RF-mix (smoothing)", "descriptive", ("RF-orig", cfg), ("RF-mix", cfg))
            add("HNB-hist -> HNB-hist-T (calibration)", "descriptive", ("HNB-hist", cfg), ("HNB-hist-T", cfg))
            add("HNB-gauss -> HNB-gauss-T (calibration)", "descriptive", ("HNB-gauss", cfg), ("HNB-gauss-T", cfg))
    for q in ("S-DISC-ZONE", "S-DISC-PRESS", "S-DISC-ZP"):
        add("conditional frequency (FREQ -> SMARKOV q)", "adapted", ("FREQ", "none"), ("SMARKOV", q))
    for cfg in ("H5", "H5+S-GEO", "H5+S-GEO+S-VIS", "H1+S-GEO", "H2+S-GEO"):
        for v in ("MLR", "MLP", "LSTM", "RF-mix", "HNB-hist-T"):
            add(f"family vs XGB ({cfg})", "descriptive", ("XGB", cfg), (v, cfg))
    return specs


def bootstrap(sa, sb, mult, ones) -> dict:
    ra, rb = E.replicate_metrics(sa, mult), E.replicate_metrics(sb, mult)
    pa, pb = E.replicate_metrics(sa, ones), E.replicate_metrics(sb, ones)
    out = {}
    for m in ("strict_nll", "clipped_nll", "brier", "accuracy", "macro_f1", "weighted_f1"):
        with np.errstate(invalid="ignore"):
            d = ra[m] - rb[m]
            pd_ = float(pa[m][0] - pb[m][0])
        out[f"{m}_diff"] = pd_
        fin = np.isfinite(d).all()
        lo, hi = E.percentile_interval(d) if fin else (np.nan, np.nan)
        out[f"{m}_ci_low"], out[f"{m}_ci_high"] = lo, hi
        out[f"{m}_p_two_sided"] = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean()))) if fin else np.nan
        out[f"{m}_share_replicates_positive"] = float((d > 0).mean()) if fin else np.nan
    per_a, per_b = sa["nll_finite"] / sa["n"], sb["nll_finite"] / sb["n"]
    zero = (sa["n_zero"] > 0) | (sb["n_zero"] > 0)
    out["match_weighted_nll_diff"] = float(np.mean(per_a - per_b)) if not zero.any() else np.nan
    out["n_matches_improved"] = int(((per_a - per_b) > 0)[~zero].sum())
    out["n_matches"] = int(len(per_a))
    out["share_matches_improved"] = out["n_matches_improved"] / len(per_a)
    return out


def main(reps: int, quick: bool) -> None:
    t0 = time.time()
    canon, _ = C.load_inputs(features=False)
    man = canon.manifest
    y, fold, mid = canon.y, canon.fold, canon.match
    TAB.mkdir(parents=True, exist_ok=True)
    cells = cell_list()
    rows, per_class, per_fold, per_match_rows, cal_rows, cal_bins, cms, prs, hyper, conv, timing, rfz = ([] for _ in range(12))
    stats, status = {}, {}
    main_cfg = {f"H{w}" for w in MAIN_WINDOWS} | {f"H{w}+S-GEO" for w in MAIN_WINDOWS} | {"H5+S-GEO+S-VIS", "S-GEO", "none"}
    for variant, cfg in cells:
        if not SRC.available(variant, cfg, man):
            status[(variant, cfg)] = "pending"
            continue
        try:
            P, info = SRC.load(variant, cfg, man)
        except Exception as exc:                                  # noqa: BLE001
            status[(variant, cfg)] = f"failed: {exc}"
            log(f"FAILED {variant}|{cfg}: {exc}")
            continue
        src = info["source"]
        status[(variant, cfg)] = {"exp9": "completed", "exp8": "reused (experiment 8)", "unified": "reused (unified benchmark)"}[src]
        met, pc = E.evaluate(y, P)
        cal, bins = calibration(y, P)
        pcn = per_class_nll(y, P)
        n_invalid = int((~np.isfinite(P)).sum() + (P < 0).sum())
        rows.append({"arm": "primary", "variant": variant, "family": R.VARIANTS[variant].family, "configuration": cfg,
                     "source": src, **met, "ece_top": cal["ece_top"], "mce_top": cal["mce_top"],
                     "classwise_ece_mean": cal["classwise_ece_mean"], "n_invalid_probabilities": n_invalid,
                     "mean_max_probability": float(P.max(axis=1).mean())})
        pc = pc.assign(variant=variant, configuration=cfg, nll_contribution=pcn)
        per_class.append(pc)
        cal_rows.append({"variant": variant, "configuration": cfg, **cal})
        if cfg in main_cfg:
            cal_bins += [{"variant": variant, "configuration": cfg, **b} for b in bins]
            cm = E.confusion(y, E.argmax_decisions(P))
            cms += [{"variant": variant, "configuration": cfg, "true_class_id": i, "pred_class_id": j, "count": int(cm[i, j])}
                    for i in range(C.K) for j in range(C.K) if cm[i, j]]
            pr, rc, _ = precision_recall_curve(y == 5, P[:, 5])
            idx = np.unique(np.linspace(0, len(pr) - 1, 400).astype(int))
            prs += [{"variant": variant, "configuration": cfg, "recall": float(rc[i]), "precision": float(pr[i])} for i in idx]
        for k in range(5):
            s = fold == k
            mk, _ = E.evaluate(y[s], P[s])
            per_fold.append({"variant": variant, "configuration": cfg, "fold": k, "n_rows": int(s.sum()),
                             "strict_nll": mk["strict_nll"], "clipped_nll": mk["clipped_nll"], "brier": mk["brier"],
                             "accuracy": mk["accuracy"], "macro_f1": mk["macro_f1"], "n_true_class_zero": mk["n_true_class_zero"]})
        st = E.per_match(y, P, mid)
        stats[(variant, cfg)] = st
        with np.errstate(invalid="ignore", divide="ignore"):
            pm = np.where(st["n_zero"] > 0, np.inf, st["nll_finite"] / st["n"])
        per_match_rows.append(pd.DataFrame({"variant": variant, "configuration": cfg, "match_id": st["matches"],
                                            "n_rows": st["n"].astype(int), "strict_nll": pm}))
        if src == "exp9":
            for m in info["metas"]:
                h = {"variant": variant, "configuration": cfg, "fold": m["fold"], "seconds": m.get("seconds"),
                     "train_rows": m.get("train_rows")}
                for key in ("selected_alpha", "selected_lambda", "temperature", "best_epoch", "epochs_run", "stop_reason",
                            "n_parameters", "n_estimators", "selected_C", "mean_leaves", "max_depth_reached"):
                    if key in m:
                        h[key] = m[key]
                hyper.append(h)
                timing.append({"variant": variant, "configuration": cfg, "fold": m["fold"], "seconds": m.get("seconds"),
                               "pid": m.get("pid"), "source": "exp9"})
                if "refit" in m:
                    conv.append({"variant": variant, "configuration": cfg, "fold": m["fold"], "kind": "MLR float64 gradient",
                                 "value": m["refit"]["max_abs_gradient"], "converged": m["refit"]["converged"]})
                if "fit_record" in m:
                    conv.append({"variant": variant, "configuration": cfg, "fold": m["fold"], "kind": "HMM Baum-Welch",
                                 "value": m["fit_record"].get("n_iter"), "converged": m["fit_record"].get("converged")})
                if "stop_reason" in m:
                    conv.append({"variant": variant, "configuration": cfg, "fold": m["fold"], "kind": "early stopping",
                                 "value": m["best_epoch"], "converged": m["stop_reason"] == "patience"})
                if variant == "RF-orig":
                    rfz.append({"configuration": cfg, "fold": m["fold"], "n_zero_entries": m["n_zero_entries_orig"],
                                "n_true_class_zero": m["n_true_class_zero_orig"], "selected_lambda_for_RF-mix": m["selected_lambda"],
                                "oob_strict_unsmoothed": m["oob_log_loss_by_lambda"].get("unsmoothed"),
                                "oob_strict_at_lambda": m["oob_log_loss_by_lambda"].get(str(m["selected_lambda"]),
                                                                                        m["oob_log_loss_by_lambda"].get(m["selected_lambda"])),
                                "mean_leaves": m["mean_leaves"]})
        elif src == "exp8":
            for m in info["metas"]:
                hyper.append({"variant": variant, "configuration": cfg, "fold": m["fold"], "seconds": m.get("seconds"),
                              "selected_C": m.get("selected_C"), "n_estimators": m.get("n_estimators"), "source": "exp8"})
                timing.append({"variant": variant, "configuration": cfg, "fold": m["fold"], "seconds": m.get("seconds"),
                               "pid": m.get("pid"), "source": "exp8"})
                if "refit" in m:
                    conv.append({"variant": variant, "configuration": cfg, "fold": m["fold"], "kind": "MLR float64 gradient",
                                 "value": m["refit"]["max_abs_gradient"], "converged": m["refit"]["converged"]})
        log(f"{variant}|{cfg}: strict {met['strict_nll']:.6f} ({src})")
    mc = pd.DataFrame(rows)
    mc.to_csv(OUT / "model_comparison.csv", index=False)
    for metric in ("strict_nll", "clipped_nll", "brier", "accuracy", "macro_f1", "weighted_f1", "shot_ap", "ece_top"):
        if len(mc):
            mc.pivot(index="configuration", columns="variant", values=metric).to_csv(TAB / f"unified_{metric}_wide.csv")
    if per_class:
        pd.concat(per_class).to_csv(OUT / "per_class_metrics.csv", index=False)
    pd.DataFrame(per_fold).to_csv(TAB / "model_comparison_by_fold.csv", index=False)
    if per_match_rows:
        pd.concat(per_match_rows).to_csv(TAB / "per_match_nll.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT / "calibration_results.csv", index=False)
    pd.DataFrame(cal_bins).to_csv(TAB / "calibration_bins.csv", index=False)
    pd.DataFrame(cms).to_csv(TAB / "confusion_matrices.csv", index=False)
    pd.DataFrame(prs).to_csv(TAB / "shot_pr_curves.csv", index=False)
    pd.DataFrame(hyper).to_csv(TAB / "hyperparameter_selection.csv", index=False)
    pd.DataFrame(conv).to_csv(TAB / "convergence_diagnostics.csv", index=False)
    pd.DataFrame(timing).to_csv(TAB / "training_time.csv", index=False)
    pd.DataFrame(rfz).to_csv(TAB / "rf_zero_probability_diagnostics.csv", index=False)
    # ------------------------------------------------------------------ comparisons
    specs = comparison_specs(set(stats))
    nmatch = len(next(iter(stats.values()))["matches"]) if stats else 0
    mult = E.multiplicities(nmatch, reps, 7)
    ones = np.ones((1, nmatch))
    comp = []
    for s in specs:
        a, b = s["reference"], s["comparison"]
        if not np.array_equal(stats[a]["matches"], stats[b]["matches"]):
            raise RuntimeError("different match sets")
        r = bootstrap(stats[a], stats[b], mult, ones)
        La = mc[(mc.variant == a[0]) & (mc.configuration == a[1])].strict_nll.iloc[0]
        Lb = mc[(mc.variant == b[0]) & (mc.configuration == b[1])].strict_nll.iloc[0]
        rel = 100 * (La - Lb) / La if np.isfinite(La) and np.isfinite(Lb) and La > 0 else np.nan
        comp.append({"question": s["question"], "kind": s["kind"], "reference": "|".join(a), "comparison": "|".join(b),
                     "reference_strict_nll": La, "comparison_strict_nll": Lb, "relative_improvement_pct": rel,
                     "replicates": reps, "seed": 7, "estimand": "event-weighted mean strict NLL difference (ref - comp)", **r})
    cdf = pd.DataFrame(comp)
    if len(cdf):
        cdf["holm_adjusted_p"] = np.nan
        hf = cdf.kind == "holm_family"
        if hf.any():
            cdf.loc[hf, "holm_adjusted_p"] = holm(cdf.loc[hf, "strict_nll_p_two_sided"].fillna(1.0).tolist())
        cdf["holm_family_size"] = int(hf.sum())
    cdf.to_csv(OUT / "comparisons.csv", index=False)
    imp = cdf[cdf.question == "D_spatial (H_w -> H_w+S-GEO)"].copy() if len(cdf) else cdf
    imp.to_csv(OUT / "spatial_improvements.csv", index=False)
    # ------------------------------------------------------------------ coverage matrix
    cov = pd.DataFrame(R.coverage_cells())

    def st(r):
        if not r["applicable"]:
            return "not_applicable"
        return status.get((r["variant"], r["feature_configuration"]), "pending")
    cov["status"] = cov.apply(st, axis=1)
    cov.to_csv(TAB / "coverage_matrix_final.csv", index=False)
    cov[cov.matrix == "continuous"].pivot(index="feature_configuration", columns="variant", values="status") \
        .to_csv(TAB / "coverage_matrix_final_wide.csv")
    summ = {"seconds": time.time() - t0, "cells_evaluated": len(mc), "comparisons": len(cdf),
            "status_counts": cov.status.value_counts().to_dict(),
            "pending": [f"{r.variant}|{r.feature_configuration}" for r in cov[cov.status == "pending"].itertuples()],
            "failed": [k for k, v in status.items() if str(v).startswith("failed")]}
    (TAB / "evaluation_status.json").write_text(json.dumps(summ, indent=1, default=str))
    log(json.dumps({k: v for k, v in summ.items() if k != "pending"}, default=str))
    log(f"pending: {len(summ['pending'])}")


# ====================================================================================== sensitivity / exploratory arms
def _strict(y, P):
    with np.errstate(divide="ignore"):
        return float(-np.log(P[np.arange(len(y)), y]).mean())


def _try(variant, cfg, man, arm):
    try:
        if arm == "primary":
            return SRC.load(variant, cfg, man)[0] if SRC.available(variant, cfg, man) else None
        fold = man["fold_id"].to_numpy()
        if not all(C.is_complete(C.ckpt_dir(arm, variant, cfg, k), int((fold == k).sum())) for k in range(5)):
            return None
        return SRC.load_exp9(variant, cfg, man, arm)[0]
    except Exception as exc:                                       # noqa: BLE001
        log(f"FAILED {arm}|{variant}|{cfg}: {exc}")
        return None


def _paired(y, mid, Pa, Pb, mult, ones):
    sa, sb = E.per_match(y, Pa, mid), E.per_match(y, Pb, mid)
    r = bootstrap(sa, sb, mult, ones)
    return {k: r[k] for k in ("strict_nll_diff", "strict_nll_ci_low", "strict_nll_ci_high", "strict_nll_p_two_sided",
                              "n_matches_improved", "n_matches")}


def evaluate_arms(reps: int) -> None:
    """Sensitivity and exploratory arms (not part of the registered Holm family; descriptive)."""
    canon, _ = C.load_inputs(features=False)
    man, y, mid = canon.manifest, canon.y, canon.match
    nmatch = len(np.unique(mid))
    mult, ones = E.multiplicities(nmatch, reps, 7), np.ones((1, nmatch))
    cfgY = R.load_config()
    # ---- neural tuning: candidates 0 and 2 (candidate 1 == the primary model, identical seed and settings)
    rows = []
    for fam in ("MLP", "LSTM"):
        cands = cfgY["sensitivity"]["neural_tuning"][f"{fam}_candidates"]
        for i, cl in enumerate(cands):
            for cfg in ("H5", "H5+S-GEO"):
                arm, v = ("primary", fam) if i == 1 else ("tuning_sensitivity", f"{fam}__cand{i}")
                P = _try(v, cfg, man, arm)
                if P is None:
                    rows.append({"family": fam, "candidate": i, "settings": json.dumps(cl), "configuration": cfg, "status": "pending"})
                    continue
                metas = [json.loads((C.ckpt_dir(arm, v, cfg, k) / "meta.json").read_text()) for k in range(5)]
                rows.append({"family": fam, "candidate": i, "settings": json.dumps(cl), "configuration": cfg, "status": "completed",
                             "strict_nll": _strict(y, P), "mean_best_stop_log_loss": float(np.mean([m["best_stop_log_loss"] for m in metas])),
                             "mean_best_epoch": float(np.mean([m["best_epoch"] for m in metas])),
                             "n_parameters": metas[0]["n_parameters"]})
    tun = pd.DataFrame(rows)
    if len(tun) and "strict_nll" in tun:
        sel = []
        for (fam, cfg), g in tun.dropna(subset=["strict_nll"]).groupby(["family", "configuration"]):
            best = g.loc[g.mean_best_stop_log_loss.idxmin()]
            sel.append({"family": fam, "configuration": cfg, "selected_candidate_by_stopping_loss": int(best.candidate),
                        "primary_candidate": 1, "selected_equals_primary": int(best.candidate) == 1})
        pd.DataFrame(sel).to_csv(TAB / "neural_tuning_selection.csv", index=False)
        dd = []
        for (fam, i), g in tun.dropna(subset=["strict_nll"]).groupby(["family", "candidate"]):
            g = g.set_index("configuration")
            if {"H5", "H5+S-GEO"} <= set(g.index):
                dd.append({"family": fam, "candidate": i, "delta_spatial_H5": g.strict_nll["H5"] - g.strict_nll["H5+S-GEO"]})
        tun = tun.merge(pd.DataFrame(dd), on=["family", "candidate"], how="left") if dd else tun
    tun.to_csv(TAB / "neural_tuning_sensitivity.csv", index=False)
    # ---- neural seeds: replicate 0 == primary
    rows = []
    for fam in ("MLP", "LSTM"):
        for r in (0, 1, 2):
            Ps = {}
            for cfg in ("H5", "H5+S-GEO"):
                arm, v = ("primary", fam) if r == 0 else ("seed_sensitivity", f"{fam}__seed{r}")
                Ps[cfg] = _try(v, cfg, man, arm)
            if any(p is None for p in Ps.values()):
                rows.append({"family": fam, "replicate": r, "status": "pending"})
                continue
            rows.append({"family": fam, "replicate": r, "status": "completed", "strict_nll_H5": _strict(y, Ps["H5"]),
                         "strict_nll_H5+S-GEO": _strict(y, Ps["H5+S-GEO"]),
                         **{f"delta_spatial_H5_{k}": v for k, v in _paired(y, mid, Ps["H5"], Ps["H5+S-GEO"], mult, ones).items()}})
    seeds = pd.DataFrame(rows)
    seeds.to_csv(TAB / "neural_seed_sensitivity.csv", index=False)
    # ---- leave-one-group-out from H5+S-GEO+S-VIS
    rows = []
    for v in ("MLP", "LSTM", "RF-orig", "RF-mix", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T"):
        full = _try(v, "H5+S-GEO+S-VIS", man, "primary")
        for g in GROUPS:
            cfg = f"H5+S-GEO+S-VIS-minus-{g}"
            P = _try(v, cfg, man, "exploratory")
            if full is None or P is None:
                rows.append({"variant": v, "removed_group": g, "status": "pending"})
                continue
            r = _paired(y, mid, P, full, mult, ones)          # ref = without the group; comp = full
            rows.append({"variant": v, "removed_group": g, "status": "completed", "strict_nll_full": _strict(y, full),
                         "strict_nll_without_group": _strict(y, P), "cost_nats": r["strict_nll_diff"],
                         "cost_ci_low": r["strict_nll_ci_low"], "cost_ci_high": r["strict_nll_ci_high"],
                         "p_two_sided": r["strict_nll_p_two_sided"], "n_matches_group_helps": r["n_matches_improved"]})
    pd.DataFrame(rows).to_csv(OUT / "exploratory_logo.csv", index=False)
    # ---- goalkeeper exclusion (H1+S-LOCAL with goalkeeper-excluded local counts)
    rows = []
    for v in ("MLP", "RF-orig", "RF-mix", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T"):
        base, gk = _try(v, "H1+S-LOCAL", man, "primary"), _try(v, "H1+S-LOCAL-exclGK", man, "exploratory")
        h1 = _try(v, "H1", man, "primary")
        if base is None or gk is None:
            rows.append({"variant": v, "status": "pending"})
            continue
        r = _paired(y, mid, base, gk, mult, ones)
        rows.append({"variant": v, "status": "completed", "strict_nll_H1": _strict(y, h1) if h1 is not None else np.nan,
                     "strict_nll_H1+S-LOCAL": _strict(y, base), "strict_nll_H1+S-LOCAL-exclGK": _strict(y, gk),
                     "difference_incl_minus_excl": r["strict_nll_diff"], "ci_low": r["strict_nll_ci_low"],
                     "ci_high": r["strict_nll_ci_high"]})
    pd.DataFrame(rows).to_csv(TAB / "goalkeeper_exclusion_sensitivity.csv", index=False)
    # ---- RF lambda selection rule
    rows = []
    for cfg in ("H5", "H5+S-GEO"):
        a, b = _try("RF-mix", cfg, man, "primary"), _try("RF-mix", cfg, man, "rf_lambda_inner_cv")
        if a is None or b is None:
            rows.append({"configuration": cfg, "status": "pending"})
            continue
        la = [json.loads((C.ckpt_dir("primary", "RF-mix", cfg, k) / "meta.json").read_text())["selected_lambda"] for k in range(5)]
        lb = [json.loads((C.ckpt_dir("rf_lambda_inner_cv", "RF-mix", cfg, k) / "meta.json").read_text())["selected_lambda"] for k in range(5)]
        rows.append({"configuration": cfg, "status": "completed", "strict_nll_oob_lambda": _strict(y, a),
                     "strict_nll_inner_cv_lambda": _strict(y, b), "lambda_oob_by_fold": la, "lambda_inner_cv_by_fold": lb})
    rfl = pd.DataFrame(rows)
    if (rfl.status == "completed").all():
        pa, pb = _try("RF-mix", "H5", man, "rf_lambda_inner_cv"), _try("RF-mix", "H5+S-GEO", man, "rf_lambda_inner_cv")
        rfl["delta_spatial_H5_inner_cv_lambda"] = _strict(y, pa) - _strict(y, pb)
    rfl.to_csv(TAB / "rf_lambda_sensitivity.csv", index=False)
    # ---- complete-case re-analysis of the primary predictions (no re-training)
    from src.spatial_experiment8.registry import columns_of
    feats = pd.read_parquet(C.FEATURE_TABLE, columns=["row_id", *columns_of(("S-GEO",))])
    if not np.array_equal(feats.row_id.to_numpy(), man.row_id.to_numpy()):
        raise RuntimeError("feature rows not aligned")
    cc = ~feats.drop(columns="row_id").isna().any(axis=1).to_numpy()
    rows = []
    for v in ("XGB", "MLR", "MLP", "LSTM", "RF-mix", "HNB-hist-T"):
        for w in MAIN_WINDOWS:
            Pa, Pb = _try(v, f"H{w}", man, "primary"), _try(v, f"H{w}+S-GEO", man, "primary")
            if Pa is None or Pb is None:
                continue
            for name, m in (("complete case (no missing S-GEO value)", cc), ("rows with >= 1 missing S-GEO value", ~cc)):
                rows.append({"variant": v, "window": w, "subset": name, "n_rows": int(m.sum()),
                             "strict_nll_H_w": _strict(y[m], Pa[m]), "strict_nll_H_w+S-GEO": _strict(y[m], Pb[m]),
                             "delta_spatial": _strict(y[m], Pa[m]) - _strict(y[m], Pb[m])})
    pd.DataFrame(rows).to_csv(TAB / "complete_case_analysis.csv", index=False)
    log("arms evaluated")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--arms-only", action="store_true", help="only the sensitivity / exploratory arms")
    a = ap.parse_args()
    if not a.arms_only:
        main(a.reps, a.quick)
    evaluate_arms(a.reps)
