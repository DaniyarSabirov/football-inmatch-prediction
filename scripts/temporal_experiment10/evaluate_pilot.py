r"""Experiment 10B pilot evaluation (3 of the 8 registered confirmatory comparisons).

Comparisons (registration `evaluation.confirmatory_family`; Delta = L(baseline) - L(baseline + T), positive = T helps):
  C1(XGB):  XGB H5          -> XGB H5+T
  C2(XGB):  XGB H5+S-GEO    -> XGB H5+S+T          (S = S-GEO)
  C1(MLR):  MLR H5          -> MLR H5+T
Baselines are the stored experiment-8 predictions, reused only after gate 3 (reproduction) passed.

Inference (registered, unchanged): paired match-level bootstrap (304 matches, B = 1000, seed 7, percentile intervals),
p = min(1, 2 min((1 + #{d_b <= 0})/(B + 1), (1 + #{d_b >= 0})/(B + 1))). Holm needs all 8 p-values (after 10C);
the pilot reports the raw p and the Bonferroni bound min(1, 8 p), which is >= the Holm-adjusted p of every test.
Equivalence: 90% CI inside (-delta, +delta), delta = 0.002 nats (sensitivity 0.001 / 0.005 / 0.010).

Also: secondary metrics (clipped LL, Brier, accuracy, macro-/weighted-F1, Shot AP, ECE), match-weighted Delta,
share of matches improved, per-fold Delta, per-class Delta decomposition (sums to Delta), per-class metrics and a
descriptive split by the registered lag-1 gap bins / stoppage indicator (not a hypothesis test).

Only the 690,147 canonical development rows are used; no final-test match is loaded.
Writes results/temporal_features_experiment10_2026-12-15/pilot/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.spatial_experiment8.evaluate import calibration, per_class_nll  # noqa: E402
from src.spatial_experiment8.data import load_canonical  # noqa: E402
from src.temporal_experiment10 import data as D  # noqa: E402
from src.unified_benchmark import evaluation as E  # noqa: E402
from src.unified_spatial_experiment9 import common as C  # noqa: E402

OUT = D.OUT_DIR / "pilot"
EXP10_CKPT = D.ART_DIR / "checkpoints"
B, SEED, N_CONFIRMATORY = 1000, 7, 8
DELTA, DELTA_SENS = 0.002, (0.001, 0.002, 0.005, 0.010)
COMPARISONS = [  # (id, family, baseline, temporal)
    ("C1(XGB)", "XGB", "H5", "H5+T"),
    ("C2(XGB)", "XGB", "H5+S-GEO", "H5+S+T"),
    ("C1(MLR)", "MLR", "H5", "H5+T"),
]
LOSS = ("strict_nll", "clipped_nll", "brier")                  # lower is better -> d = base - new
GAIN = ("accuracy", "macro_f1", "weighted_f1", "shot_ap")      # higher is better -> d = new - base
GAP_BINS = [(-np.inf, 0.0, "0 s (zero gap)"), (0.0, 1.0, "(0, 1] s"), (1.0, 3.0, "(1, 3] s"),
            (3.0, 10.0, "(3, 10] s"), (10.0, np.inf, "> 10 s")]


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def boot_p(d: np.ndarray) -> float:
    n = len(d)
    return float(min(1.0, 2 * min((1 + (d <= 0).sum()) / (n + 1), (1 + (d >= 0).sum()) / (n + 1))))


def load(family: str, config: str, manifest: pd.DataFrame) -> tuple[np.ndarray, list[dict]]:
    root = C.EXP8_CKPT if "T" not in config.split("+") else EXP10_CKPT
    P, metas, _ = C.assemble("primary", family, config, manifest, root=root)
    if np.isnan(P).any():
        raise ValueError(f"{family}|{config}: incomplete assembly")
    return P, metas


AP_CHECK_REPLICATES = 10      # replicates re-computed with sklearn to verify the fast implementation


def _weighted_ap_sorted(ys: np.ndarray, ws: np.ndarray, last: np.ndarray) -> float:
    """sklearn's step-wise AP (sum over distinct thresholds of (R_k - R_{k-1}) P_k) for rows pre-sorted by
    decreasing score; `last` marks the last row of each block of tied scores."""
    tp = np.cumsum(ws * ys)[last]
    fp = np.cumsum(ws * (1.0 - ys))[last]
    prec = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    rec = tp / tp[-1]
    return float(np.sum(np.diff(np.concatenate([[0.0], rec])) * prec))


def shot_ap_replicates(y: np.ndarray, p: np.ndarray, groups_idx: np.ndarray, mult: np.ndarray) -> tuple[np.ndarray, float]:
    """Shot AP per bootstrap replicate: rows weighted by their match's multiplicity (exact cluster resample).
    Sort once; per replicate O(n). Returns (replicates, max |fast - sklearn| over AP_CHECK_REPLICATES replicates)."""
    yk, pk = (y == E.SHOT).astype(np.float64), p[:, E.SHOT]
    order = np.argsort(-pk, kind="mergesort")
    ys, ps, gs = yk[order], pk[order], groups_idx[order]
    last = np.r_[ps[1:] != ps[:-1], True]
    reps = np.array([_weighted_ap_sorted(ys, mult[b][gs], last) for b in range(len(mult))])
    check = max(abs(reps[b] - average_precision_score(yk, pk, sample_weight=mult[b][groups_idx]))
                for b in range(AP_CHECK_REPLICATES))
    return reps, float(check)


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    canon = load_canonical()
    man = canon.manifest
    y = man["target_class_id"].to_numpy(np.int64)
    groups = man["match_id"].to_numpy()
    fold = man["fold_id"].to_numpy()
    temp = D.load_temporal_table(man)
    gap1 = np.expm1(temp["t_gap_lag1_log"].to_numpy(np.float64))          # NaN = undefined (START)
    stoppage = temp["t_in_stoppage"].to_numpy(np.float64)

    matches, midx = np.unique(groups, return_inverse=True)
    mult = E.multiplicities(len(matches), B, SEED)                       # (B, 304), identical for all comparisons
    log(f"{len(y):,} rows, {len(matches)} matches; bootstrap B={B} seed={SEED}")

    preds, metas = {}, {}
    for _, fam, base, new in COMPARISONS:
        for cfg in (base, new):
            if (fam, cfg) not in preds:
                preds[fam, cfg], metas[fam, cfg] = load(fam, cfg, man)
                log(f"loaded {fam}|{cfg}")

    # ---------------------------------------------------------------- per-model metrics
    model_rows, pc_rows, cal_bins, rep, ap_check = [], [], [], {}, {}
    for (fam, cfg), p in preds.items():
        m, pc = E.evaluate(y, p)
        cal, bins = calibration(y, p)
        pcn = per_class_nll(y, p)
        model_rows.append({"family": fam, "configuration": cfg,
                           "source": "exp8 stored" if "T" not in cfg.split("+") else "exp10 pilot",
                           **{k: m[k] for k in ("n_rows", "strict_nll", "n_true_class_zero", "clipped_nll", "brier",
                                                "accuracy", "macro_f1", "weighted_f1", "shot_ap", "macro_ap",
                                                "n_classes_predicted", "max_row_sum_deviation")},
                           "ece_top": cal["ece_top"], "mce_top": cal["mce_top"],
                           "classwise_ece_mean": cal["classwise_ece_mean"]})
        pc = pc.assign(family=fam, configuration=cfg, nll_contribution=pcn)
        pc_rows.append(pc)
        cal_bins += [{"family": fam, "configuration": cfg, **r} for r in bins]
        s = E.per_match(y, p, groups)
        r = E.replicate_metrics(s, mult)
        r["shot_ap"], ap_check[f"{fam}|{cfg}"] = shot_ap_replicates(y, p, midx, mult)
        if ap_check[f"{fam}|{cfg}"] > 1e-10:
            raise RuntimeError(f"fast Shot AP differs from sklearn by {ap_check[f'{fam}|{cfg}']:.3e}")
        rep[fam, cfg] = (s, r, m)
        log(f"metrics + replicates {fam}|{cfg}: strict NLL {m['strict_nll']:.6f}")
    pd.DataFrame(model_rows).to_csv(OUT / "pilot_model_metrics.csv", index=False)
    pd.concat(pc_rows).to_csv(OUT / "pilot_per_class_metrics.csv", index=False)
    pd.DataFrame(cal_bins).to_csv(OUT / "pilot_calibration_bins.csv", index=False)

    # ---------------------------------------------------------------- paired comparisons
    comp_rows, eq_rows, fold_rows, cls_rows, sub_rows, match_rows = [], [], [], [], [], []
    for cid, fam, base, new in COMPARISONS:
        (sb, rb, mb), (sn, rn, mn) = rep[fam, base], rep[fam, new]
        pb, pn = preds[fam, base], preds[fam, new]
        for metric in LOSS + GAIN:
            sign = 1.0 if metric in LOSS else -1.0
            point = sign * (mb[metric] - mn[metric])
            d = sign * (rb[metric] - rn[metric])
            if not np.isfinite(d).all():
                comp_rows.append({"comparison": cid, "family": fam, "baseline": base, "temporal": new,
                                  "metric": metric, "delta": point, "note": "non-finite replicate (zero probability)"})
                continue
            lo95, hi95 = E.percentile_interval(d, 0.95)
            lo90, hi90 = E.percentile_interval(d, 0.90)
            p = boot_p(d)
            row = {"comparison": cid, "family": fam, "baseline": base, "temporal": new, "metric": metric,
                   "baseline_value": mb[metric], "temporal_value": mn[metric], "delta": point,
                   "boot_mean": float(d.mean()), "boot_se": float(d.std(ddof=1)),
                   "ci95_lo": lo95, "ci95_hi": hi95, "ci90_lo": lo90, "ci90_hi": hi90,
                   "share_replicates_positive": float((d > 0).mean()), "p_raw": p}
            if metric == "strict_nll":
                p_bonf = min(1.0, N_CONFIRMATORY * p)
                improved = p_bonf < 0.05 and point > 0
                deteriorated = p_bonf < 0.05 and point < 0
                equivalent = (-DELTA < lo90) and (hi90 < DELTA)
                row.update({"p_bonferroni_bound_8": p_bonf,
                            "pilot_classification": (
                                "improvement (practically relevant)" if improved and lo95 > DELTA else
                                "improvement (not shown > delta)" if improved else
                                "deterioration" if deteriorated else
                                "equivalent within delta" if equivalent else "inconclusive")})
                for dl in DELTA_SENS:
                    eq_rows.append({"comparison": cid, "delta_margin": dl, "ci90_lo": lo90, "ci90_hi": hi90,
                                    "equivalent": bool(-dl < lo90 and hi90 < dl),
                                    "ci95_lo_above_margin": bool(lo95 > dl)})
            comp_rows.append(row)

        # match-weighted Delta and share of matches improved (strict NLL; per-match means)
        mb_mean = sb["nll_finite"] / sb["n"]
        mn_mean = sn["nll_finite"] / sn["n"]
        dm = mb_mean - mn_mean
        comp_rows.append({"comparison": cid, "family": fam, "baseline": base, "temporal": new,
                          "metric": "strict_nll_match_weighted", "baseline_value": float(mb_mean.mean()),
                          "temporal_value": float(mn_mean.mean()), "delta": float(dm.mean()),
                          "share_matches_improved": float((dm > 0).mean()),
                          "median_match_delta": float(np.median(dm))})
        match_rows += [{"comparison": cid, "match_id": int(mm), "n_rows": int(nn), "nll_baseline": a, "nll_temporal": b,
                        "delta": a - b} for mm, nn, a, b in zip(matches, sb["n"], mb_mean, mn_mean)]

        nb, nn_ = E.nll_rows(y, pb), E.nll_rows(y, pn)
        for k in range(5):
            s = fold == k
            fold_rows.append({"comparison": cid, "fold": k, "n_rows": int(s.sum()), "nll_baseline": float(nb[s].mean()),
                              "nll_temporal": float(nn_[s].mean()), "delta": float(nb[s].mean() - nn_[s].mean()),
                              "seconds_temporal": metas[fam, new][k].get("seconds"),
                              "peak_rss_mib_temporal": metas[fam, new][k].get("peak_rss_mib_process")})
        cb, cn = per_class_nll(y, pb), per_class_nll(y, pn)
        pcb, pcn = E.per_class_table(y, pb), E.per_class_table(y, pn)
        for kk in range(E.K):
            cls_rows.append({"comparison": cid, "class_id": kk, "class": E.CLASSES[kk],
                             "support": int(pcb.at[kk, "support"]),
                             "nll_contribution_delta": float(cb[kk] - cn[kk]),
                             "mean_nll_delta_within_class": float((cb[kk] - cn[kk]) * len(y) / max(1, pcb.at[kk, "support"])),
                             "f1_baseline": pcb.at[kk, "f1"], "f1_temporal": pcn.at[kk, "f1"],
                             "ap_baseline": pcb.at[kk, "average_precision"], "ap_temporal": pcn.at[kk, "average_precision"],
                             "recall_baseline": pcb.at[kk, "recall"], "recall_temporal": pcn.at[kk, "recall"]})
        # descriptive subgroups (not tests): registered lag-1 gap bins, undefined gap, stoppage indicator
        subs = [("lag-1 gap undefined (START)", np.isnan(gap1))]
        subs += [(f"lag-1 gap {lab}", (gap1 > lo) & (gap1 <= hi)) for lo, hi, lab in GAP_BINS]
        subs += [("in stoppage time", stoppage == 1), ("regular time", stoppage == 0)]
        for lab, s in subs:
            sub_rows.append({"comparison": cid, "subgroup": lab, "n_rows": int(s.sum()), "share_rows": float(s.mean()),
                             "nll_baseline": float(nb[s].mean()), "nll_temporal": float(nn_[s].mean()),
                             "delta_within": float(nb[s].mean() - nn_[s].mean()),
                             "contribution_to_delta": float((nb[s] - nn_[s]).sum() / len(y))})
        log(f"{cid}: Delta strict NLL = {mb['strict_nll'] - mn['strict_nll']:+.6f}")

    pd.DataFrame(comp_rows).to_csv(OUT / "pilot_paired_comparisons.csv", index=False)
    pd.DataFrame(eq_rows).to_csv(OUT / "pilot_equivalence_sensitivity.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(OUT / "pilot_per_fold.csv", index=False)
    pd.DataFrame(cls_rows).to_csv(OUT / "pilot_per_class_delta.csv", index=False)
    pd.DataFrame(sub_rows).to_csv(OUT / "pilot_subgroup_delta_descriptive.csv", index=False)
    pd.DataFrame(match_rows).to_csv(OUT / "pilot_per_match_delta.csv", index=False)

    training = []
    for (fam, cfg), ms in metas.items():
        if "T" in cfg.split("+"):
            for k, m in enumerate(ms):
                training.append({"family": fam, "configuration": cfg, "fold": k, "seconds": m.get("seconds"),
                                 "peak_rss_mib": m.get("peak_rss_mib_process"),
                                 "n_features": m.get("n_features", (m.get("refit") or {}).get("n_features")),
                                 "n_estimators": m.get("n_estimators"), "selected_C": m.get("selected_C"),
                                 "converged": (m.get("refit") or {}).get("converged"),
                                 "n_iter_float32": (m.get("refit") or {}).get("n_iter_float32"),
                                 "n_iter_float64": (m.get("refit") or {}).get("n_iter_float64")})
    pd.DataFrame(training).to_csv(OUT / "pilot_training_summary.csv", index=False)

    summary = {"scope": "10B pilot: 3 of 8 registered confirmatory comparisons; NOT the confirmatory analysis",
               "n_rows": int(len(y)), "n_matches": int(len(matches)), "bootstrap": {"B": B, "seed": SEED},
               "holm": "not applied (requires all 8 p-values); Bonferroni bound min(1, 8p) reported",
               "equivalence_margin": DELTA,
               "shot_ap_fast_vs_sklearn_max_abs_diff": ap_check,
               "strict_nll": {r["comparison"]: {k: r.get(k) for k in ("delta", "ci95_lo", "ci95_hi", "ci90_lo", "ci90_hi",
                                                                      "p_raw", "p_bonferroni_bound_8",
                                                                      "pilot_classification")}
                              for r in comp_rows if r["metric"] == "strict_nll"},
               "seconds": round(time.time() - t0, 1)}
    (OUT / "pilot_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log(json.dumps(summary["strict_nll"], indent=1, default=float))


if __name__ == "__main__":
    main()
