"""F1 + G1: unified evaluation of every configuration with ONE evaluator, plus statistics.

Reads stored out-of-fold predictions (historical experiments, verified bit-identical by
re-prediction in B4) and the unified-benchmark predictions; checks row identity against the
canonical evaluation manifest; writes all comparison tables into
results/unified_benchmark_audit_2026-12-07/.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.unified_benchmark import evaluation as ev  # noqa: E402
from src.unified_benchmark import progress as P  # noqa: E402
from src.unified_benchmark.data import ART_DIR, OUT_DIR  # noqa: E402
from src.unified_benchmark.registry import CLASSES, FAMILY_OF_CODE, K, SHOT  # noqa: E402

PRED = ART_DIR / "predictions"
TRAIN = ART_DIR / "training"
H = {
    "exp5": "data/interim/xgboost_experiment5/oof_predictions.parquet",
    "exp5b": "data/interim/xgboost_experiment5b/oof_predictions_h2.parquet",
    "exp6a": "data/interim/logistic_h5_experiment6a/oof_predictions_mlr_h5.parquet",
    "exp6b": "data/interim/mlp_h5_experiment6b/oof_predictions_mlp_h5.parquet",
    "exp6c": "data/interim/lstm_h5_experiment6c/oof_predictions_lstm_h5.parquet",
    "exp7": "data/interim/random_forest_h5_experiment7/oof_predictions_rf_h5.parquet",
}

# config id, family code, feature, variant, source kind, source, column prefix, provenance, in primary table
CONFIGS = [
    ("FREQ|-", "FREQ", "-", "primary", "unified", "FREQ_H1", None, "unified refit (alpha = 1)", True),
    ("MARKOV|H1", "MARKOV", "H1", "primary", "unified", "MARKOV_H1", None, "unified refit (nested alpha)", True),
    ("MARKOV|H2", "MARKOV", "H2", "primary", "unified", "MARKOV_H2", None, "unified refit, <START> as context symbol", True),
    ("MARKOV|H5", "MARKOV", "H5", "primary", "unified", "MARKOV_H5", None, "unified refit, order-4 back-off", True),
    ("MLR|H1", "MLR", "H1", "primary", "unified", "MLR_H1", None, "unified refit (newton-cholesky, nested C)", True),
    ("MLR|H2", "MLR", "H2", "primary", "unified", "MLR_H2", None, "unified refit (NEW combination)", True),
    ("MLR|H5", "MLR", "H5", "primary", "unified", "MLR_H5", None, "unified refit", True),
    ("XGB|H1", "XGB", "H1", "primary", "historical", "exp5", "XGB-F0", "experiment 5 (verified by re-prediction)", True),
    ("XGB|H2", "XGB", "H2", "primary", "historical", "exp5b", "XGB-H2", "experiment 5B (verified by re-prediction)", True),
    ("XGB|H5", "XGB", "H5", "primary", "historical", "exp5", "XGB-H5", "experiment 5 (verified by re-prediction)", True),
    ("MLP|H1", "MLP", "H1", "primary", "training", "MLP_H1", 0, "unified run, protocol of 6B (NEW combination)", True),
    ("MLP|H2", "MLP", "H2", "primary", "training", "MLP_H2", 0, "unified run, protocol of 6B (NEW combination)", True),
    ("MLP|H5", "MLP", "H5", "primary", "historical", "exp6b", "MLP-H5", "experiment 6B (verified by re-prediction)", True),
    ("LSTM|H1", "LSTM", "H1", "primary", "training", "LSTM_H1", 0, "unified run, protocol of 6C (NEW combination)", True),
    ("LSTM|H2", "LSTM", "H2", "primary", "training", "LSTM_H2", 0, "unified run, protocol of 6C (NEW combination)", True),
    ("LSTM|H5", "LSTM", "H5", "primary", "historical", "exp6c", "LSTM-H5", "experiment 6C (verified by re-prediction)", True),
    ("RF|H1", "RF", "H1", "primary", "training", "RF_H1", 0, "unified run, protocol of 7 (NEW combination)", True),
    ("RF|H2", "RF", "H2", "primary", "training", "RF_H2", 0, "unified run, protocol of 7 (NEW combination)", True),
    ("RF|H5", "RF", "H5", "primary", "historical", "exp7", "RF-H5", "experiment 7 (verified by re-prediction)", True),
    ("NB|H1", "NB", "H1", "primary", "unified", "NB_H1", None, "unified (NEW family)", True),
    ("NB|H2", "NB", "H2", "primary", "unified", "NB_H2", None, "unified (NEW family)", True),
    ("NB|H5", "NB", "H5", "primary", "unified", "NB_H5", None, "unified (NEW family)", True),
    # historical references and reproduction checks (not in the primary table)
    ("hist:frequency", "FREQ", "-", "historical", "historical", "exp5", "frequency", "canonical baselines", False),
    ("hist:markov1", "MARKOV", "H1", "historical", "historical", "exp5", "markov1", "canonical baselines", False),
    ("hist:markov2", "MARKOV", "H2", "historical", "historical", "exp5", "markov2", "canonical baselines (no <START> context)", False),
    ("MARKOV|H2 historical rule", "MARKOV", "H2", "historical-rule refit", "unified", "MARKOVHIST_H2", None, "unified refit, no <START> context", False),
    ("hist:logistic_F0", "MLR", "H1", "historical", "historical", "exp5", "logistic_F0", "canonical baselines (lbfgs)", False),
    ("hist:MLR-H5", "MLR", "H5", "historical", "historical", "exp6a", "MLR-H5", "experiment 6A", False),
]
for fam, ft, src in (("MLP", "H5", "exp6b"), ("LSTM", "H5", "exp6c"), ("RF", "H5", "exp7")):
    for r in (1, 2):
        CONFIGS.append((f"{fam}|{ft} seed{r}", fam, ft, f"seed replicate {r}", "historical", src, f"{fam}-{ft}_seed{r}", "refit seed replicate", False))
for fam in ("MLP", "LSTM", "RF"):
    for ft in ("H1", "H2"):
        for r in (1, 2):
            CONFIGS.append((f"{fam}|{ft} seed{r}", fam, ft, f"seed replicate {r}", "training", f"{fam}_{ft}", r, "refit seed replicate", False))
for ft in ("H1", "H2", "H5"):
    for v in ("mix_uniform", "mix_prior", "leaf_dirichlet", "leaf_laplace"):
        CONFIGS.append((f"RF|{ft} {v}", "RF", ft, v, "unified", f"RF_{ft}__{v}", None, "RF remedy variant (inner-CV tuned)", False))
    CONFIGS.append((f"RF|{ft} reselect_mix1e-6", "RF", ft, "reselect_mix1e-6", "unified", f"RF_{ft}__reselect_mix1e-6", None,
                    "RF diagnostic: a-priori mixture 1e-6, candidate re-selected in inner CV", False))

HISTORICAL_TABLE = {  # the table quoted in the assignment (historical, as reported)
    "frequency": ("FREQ|-", 1.59618, 1.59618, 0.7116, 0.4019, 0.0382, 0.2304, 0.0103),
    "markov1": ("MARKOV|H1", 1.15850, 1.15850, 0.5225, 0.6505, 0.1004, 0.5497, 0.0336),
    "logistic_F0": ("MLR|H1", 1.15850, 1.15850, 0.5225, 0.6505, 0.1004, 0.5497, 0.0336),
    "XGB-F0": ("XGB|H1", 1.15850, 1.15850, 0.5225, 0.6505, 0.1004, 0.5497, 0.0337),
    "markov2": ("MARKOV|H2", 1.06807, 1.06807, 0.4937, 0.6659, 0.1204, 0.5731, 0.0527),
    "XGB-H2": ("XGB|H2", 1.06761, 1.06761, 0.4937, 0.6659, 0.1208, 0.5731, 0.0529),
    "MLR-H5": ("MLR|H5", 1.10297, 1.10297, 0.5057, 0.6491, 0.1219, 0.5579, 0.0585),
    "XGB-H5": ("XGB|H5", 1.05185, 1.05185, 0.4880, 0.6668, 0.1325, 0.5778, 0.0769),
    "MLP-H5": ("MLP|H5", 1.05267, 1.05267, 0.4884, 0.6668, 0.1302, 0.5762, 0.0757),
    "LSTM-H5": ("LSTM|H5", 1.05147, 1.05147, 0.4880, 0.6669, 0.1298, 0.5767, 0.0808),
    "RF-H5": ("RF|H5", float("inf"), 1.07189, 0.4906, 0.6659, 0.1081, 0.5644, 0.0753),
}
HIST_SOURCE = {"frequency": "hist:frequency", "markov1": "hist:markov1", "logistic_F0": "hist:logistic_F0", "XGB-F0": "XGB|H1",
               "markov2": "hist:markov2", "XGB-H2": "XGB|H2", "MLR-H5": "hist:MLR-H5", "XGB-H5": "XGB|H5", "MLP-H5": "MLP|H5",
               "LSTM-H5": "LSTM|H5", "RF-H5": "RF|H5"}


IDENTITY_PAIRS = (("hist:logistic_F0", "hist:markov1"), ("MLR|H1", "MARKOV|H1"), ("MLR|H1", "hist:logistic_F0"),
                  ("MARKOV|H1", "hist:markov1"), ("MARKOV|H2 historical rule", "hist:markov2"), ("MLR|H5", "hist:MLR-H5"),
                  ("FREQ|-", "hist:frequency"), ("NB|H1", "MARKOV|H1"), ("XGB|H1", "MARKOV|H1"))
KEEP = {c for pair in IDENTITY_PAIRS for c in pair}          # only these matrices stay in memory (8 GB machine)
ZERO_EXTRA = ("XGB|H5", "LSTM|H5", "MLP|H5", "MLR|H5", "NB|H5", "MARKOV|H5")


def zero_and_clipping(cid, p, y, groups, fold, man, zp, examples, clip_rows) -> None:
    pt = ev.true_class_probability(y, p)
    z = pt == 0
    zp.append({"config_id": cid, "n_entries": p.size, "n_zero_entries": int((p == 0).sum()), "share_zero_entries": float((p == 0).mean()),
               "rows_with_any_zero": int((p == 0).any(1).sum()), "true_class_zero_rows": int(z.sum()), "share_rows": float(z.mean()),
               "true_class_lt_1e-6": int((pt < 1e-6).sum()), "min_positive_true_class_p": float(pt[pt > 0].min()),
               "affected_classes": json.dumps(pd.Series(np.array(CLASSES)[y[z]]).value_counts().to_dict()),
               "affected_matches": json.dumps(sorted(int(m) for m in np.unique(groups[z]))),
               "affected_folds": json.dumps(sorted(int(f) for f in np.unique(fold[z]))),
               "zero_entries_by_class": json.dumps({CLASSES[k]: int((p[:, k] == 0).sum()) for k in range(K) if (p[:, k] == 0).any()})})
    for i in np.flatnonzero(z):
        r = man.iloc[i]
        examples.append({"config_id": cid, "row_id": int(r.row_id), "match_id": int(r.match_id), "fold_id": int(r.fold_id),
                         "period": int(r.period), "seq_pos": int(r.seq_pos), "current_event_id": r.current_event_id,
                         "window": json.dumps([("<START>" if v == 15 else CLASSES[v]) for v in (r.e_tm4, r.e_tm3, r.e_tm2, r.e_tm1, r.e_t)]),
                         "true_next": r.target_class, "p_true": float(pt[i]), "predicted": CLASSES[int(p[i].argmax())],
                         "p_max": float(p[i].max()), "n_zero_classes_in_row": int((p[i] == 0).sum())})
    if (cid.startswith("RF|") and " " not in cid) or cid in ("XGB|H5", "LSTM|H5"):
        for eps in (1e-15, 1e-12, 1e-9, 1e-6, 1e-4):
            q = ev.clip_renormalize(p, eps)
            mq, _ = ev.evaluate(y, q)
            clip_rows.append({"config_id": cid, "epsilon": eps, "rule": "clip + renormalise", "strict_nll": mq["strict_nll"],
                              "brier": mq["brier"], "accuracy": mq["accuracy"], "macro_f1": mq["macro_f1"], "shot_ap": mq["shot_ap"]})
            clip_rows.append({"config_id": cid, "epsilon": eps, "rule": "clip only (sklearn convention, not a distribution)",
                              "strict_nll": float(ev.clipped_nll_rows(y, p, eps).mean()), "brier": np.nan, "accuracy": np.nan,
                              "macro_f1": np.nan, "shot_ap": np.nan})


def load_manifest():
    return pd.read_parquet(OUT_DIR / "canonical_evaluation_manifest.parquet")


_cache: dict = {}


def load_proba(cfg, man) -> np.ndarray | None:
    cid, fam, ft, var, kind, src, col, prov, prim = cfg
    if kind == "historical":
        # read only the alignment keys and this model's 15 columns (bounded memory)
        df = pd.read_parquet(ROOT / H[src], columns=["event_id", "y", "fold_id"] + [f"{col}__p{k}" for k in range(K)])
        if not (np.array_equal(df["event_id"].to_numpy(), man["current_event_id"].to_numpy())
                and np.array_equal(df["y"].to_numpy(), man["target_class_id"].to_numpy())
                and np.array_equal(df["fold_id"].to_numpy(), man["fold_id"].to_numpy())):
            raise RuntimeError(f"{cid}: rows not aligned with the manifest")
        return df[[f"{col}__p{k}" for k in range(K)]].to_numpy()
    if kind == "unified":
        path = PRED / f"{src}.parquet"
        if not path.exists():
            return None
        df = pd.read_parquet(path)
        if not (np.array_equal(df["event_id"].to_numpy(), man["current_event_id"].to_numpy())
                and np.array_equal(df["y"].to_numpy(), man["target_class_id"].to_numpy())):
            raise RuntimeError(f"{cid}: rows not aligned with the manifest")
        return df[[f"p{k}" for k in range(K)]].to_numpy()
    d = TRAIN / src
    if not all((d / f"fold{k}.npz").exists() and (d / f"fold{k}.json").exists() for k in range(5)):
        return None
    p = np.full((len(man), K), np.nan)
    fold = man["fold_id"].to_numpy()
    for k in range(5):
        z = np.load(d / f"fold{k}.npz")
        vi = z["val_index"]
        if not np.array_equal(vi, np.flatnonzero(fold == k)):
            raise RuntimeError(f"{cid}: fold {k} rows differ from the manifest fold")
        p[vi] = z["proba"][col]
    return p


def main() -> None:
    t_start = time.time()
    P.update("F1 unified evaluation of all stored OOF predictions", "running")
    man = load_manifest()
    y, groups, fold = man["target_class_id"].to_numpy(), man["match_id"].to_numpy(), man["fold_id"].to_numpy()
    tdir = OUT_DIR / "tables"
    tdir.mkdir(exist_ok=True)
    summary, by_fold, per_class, conf, missing, stats, probas = [], [], [], [], [], {}, {}
    zp, clip_rows, examples = [], [], []
    for cfg in CONFIGS:
        cid, fam, ft, var, kind, src, col, prov, prim = cfg
        p = load_proba(cfg, man)
        if p is None:
            missing.append(cid)
            continue
        m, pc = ev.evaluate(y, p)
        if cid in KEEP:
            probas[cid] = p
        if cid.startswith("RF|") or cid in ZERO_EXTRA:
            zero_and_clipping(cid, p, y, groups, fold, man, zp, examples, clip_rows)
        summary.append({"config_id": cid, "model_family": FAMILY_OF_CODE[fam], "family_code": fam, "feature_configuration": ft,
                        "variant": var, "primary": prim, "provenance": prov, **m})
        pc.insert(0, "config_id", cid)
        per_class.append(pc)
        for k in range(5):
            s = fold == k
            mk, _ = ev.evaluate(y[s], p[s])
            by_fold.append({"config_id": cid, "fold_id": k, **{c: mk[c] for c in ("n_rows", "strict_nll", "n_true_class_zero", "clipped_nll",
                                                                                   "brier", "accuracy", "macro_f1", "weighted_f1", "shot_ap")}})
        if prim or var.startswith("seed") or kind == "unified":
            stats[cid] = ev.per_match(y, p, groups)
        if prim:
            cm = ev.confusion(y, ev.argmax_decisions(p)).astype(int)
            for i in range(K):
                for j in range(K):
                    conf.append({"config_id": cid, "true_class": CLASSES[i], "predicted_class": CLASSES[j], "count": int(cm[i, j])})
        del p
        print(f"{cid:32s} strict {m['strict_nll']:.6f} clipped {m['clipped_nll']:.6f} zeros {m['n_true_class_zero']}", flush=True)
    S = pd.DataFrame(summary)
    S.to_csv(tdir / "all_configurations_metrics.csv", index=False)
    prim = S[S["primary"]].copy()
    order = {c[0]: i for i, c in enumerate(CONFIGS)}
    prim["o"] = prim["config_id"].map(order)
    prim = prim.sort_values("o").drop(columns="o")
    cols = ["model_family", "feature_configuration", "strict_nll", "strict_total_loglik", "n_true_class_zero", "clipped_nll", "brier",
            "accuracy", "macro_f1", "weighted_f1", "shot_ap", "n_classes_predicted", "provenance", "n_rows"]
    prim[cols].to_csv(OUT_DIR / "model_comparison.csv", index=False)
    pd.DataFrame(by_fold).to_csv(OUT_DIR / "model_comparison_by_fold.csv", index=False)
    pd.concat(per_class).to_csv(OUT_DIR / "per_class_metrics.csv", index=False)
    pd.DataFrame(conf).to_csv(tdir / "confusion_matrices.csv", index=False)
    S[["config_id", "model_family", "feature_configuration", "variant", "strict_nll", "strict_total_loglik", "n_true_class_zero",
       "clipped_nll", "clipped_total_loglik", "n_zero_entries", "min_positive_probability", "n_rows"]].to_csv(
        tdir / "strict_vs_clipped_log_loss.csv", index=False)

    # ---------------- historical vs corrected
    hist = []
    keys = ["strict_nll", "clipped_nll", "brier", "accuracy", "macro_f1", "weighted_f1", "shot_ap"]
    for name, (cid, *vals) in HISTORICAL_TABLE.items():
        rs = S.set_index("config_id")
        rec_src = HIST_SOURCE[name]
        for key, hv in zip(keys, vals):
            recomputed = rs.at[rec_src, key] if rec_src in rs.index else np.nan
            unified = rs.at[cid, key] if cid in rs.index else np.nan
            digits = 5 if "nll" in key else 4
            hist.append({"historical_label": name, "model_family": FAMILY_OF_CODE[cid.split("|")[0]], "feature_configuration": cid.split("|")[1],
                         "metric": key, "historical_reported": hv, "recomputed_from_stored_predictions": recomputed,
                         "rounding_consistent": bool((np.isinf(hv) and np.isinf(recomputed)) or round(recomputed, digits) == hv),
                         "unified_benchmark_value": unified, "unified_minus_historical": unified - recomputed
                         if np.isfinite(unified) and np.isfinite(recomputed) else np.nan})
    pd.DataFrame(hist).to_csv(OUT_DIR / "historical_vs_corrected_results.csv", index=False)

    # ---------------- seed robustness
    seeds = []
    for fam in ("MLP", "LSTM", "RF"):
        for ft in ("H1", "H2", "H5"):
            ids = [f"{fam}|{ft}"] + [f"{fam}|{ft} seed{r}" for r in (1, 2)]
            sub = S.set_index("config_id").reindex(ids)
            if sub["strict_nll"].isna().any():
                continue
            for key in ("strict_nll", "clipped_nll", "brier", "accuracy", "macro_f1", "shot_ap"):
                v = sub[key].to_numpy()
                seeds.append({"model_family": FAMILY_OF_CODE[fam], "feature_configuration": ft, "metric": key, "primary": v[0],
                              "seed1": v[1], "seed2": v[2], "mean": float(np.mean(v)) if np.isfinite(v).all() else np.inf,
                              "sd": float(np.std(v, ddof=1)) if np.isfinite(v).all() else np.nan,
                              "range": float(v.max() - v.min()) if np.isfinite(v).all() else np.nan})
    pd.DataFrame(seeds).to_csv(tdir / "seed_robustness.csv", index=False)

    # ---------------- paired match-level bootstrap
    P.update("G1 match-level bootstrap / paired comparisons", "running")
    mult = ev.multiplicities(len(np.unique(groups)), 1000, 7)
    reps = {cid: ev.replicate_metrics(s, mult) for cid, s in stats.items()}
    pairs = []
    fams = ["MARKOV", "MLR", "XGB", "MLP", "LSTM", "RF", "NB"]
    for f in fams:
        for a, b in (("H2", "H1"), ("H5", "H2"), ("H5", "H1")):
            pairs.append((f"{f}|{a}", f"{f}|{b}", "history effect within family"))
    for ft in ("H1", "H2", "H5"):
        for f in fams:
            if f != "XGB":
                pairs.append((f"{f}|{ft}", f"XGB|{ft}", "family vs XGBoost, same window"))
    pairs += [("RF|H5 reselect_mix1e-6", "MLP|H5", "RF re-selected vs MLP"), ("RF|H1 reselect_mix1e-6", "MARKOV|H1", "RF re-selected vs Markov"),
              ("RF|H2 reselect_mix1e-6", "MARKOV|H2", "RF re-selected vs Markov"), ("LSTM|H1", "MARKOV|H1", "neural vs Markov, H1"),
              ("MLP|H1", "MARKOV|H1", "neural vs Markov, H1"), ("LSTM|H2", "MARKOV|H2", "neural vs Markov, H2"), ("MLP|H2", "MARKOV|H2", "neural vs Markov, H2"),
              ("MARKOV|H5", "MARKOV|H2", "higher-order Markov"), ("LSTM|H5", "MLP|H5", "neural pair"), ("MLR|H1", "MARKOV|H1", "MLR vs Markov, H1"), ("MARKOV|H1", "FREQ|-", "vs frequency"),
              ("NB|H1", "MARKOV|H1", "NB vs Markov, H1"), ("NB|H2", "MLR|H2", "NB vs MLR"), ("NB|H5", "MLR|H5", "NB vs MLR"),
              ("MARKOV|H2", "MARKOV|H2 historical rule", "<START> context effect")]
    for ft in ("H1", "H2", "H5"):
        for v in ("mix_uniform", "mix_prior", "leaf_dirichlet", "leaf_laplace", "reselect_mix1e-6"):
            pairs.append((f"RF|{ft} {v}", f"RF|{ft}", "RF remedy vs unsmoothed RF"))
            pairs.append((f"RF|{ft} {v}", f"XGB|{ft}", "RF remedy vs XGBoost"))
    point = S.set_index("config_id")
    comp = []
    for a, b, why in pairs:
        if a not in reps or b not in reps:
            continue
        sa, sb = stats[a], stats[b]
        with np.errstate(invalid="ignore", divide="ignore"):
            ma = np.where(sa["n_zero"] > 0, np.inf, sa["nll_finite"] / sa["n"])
            mb = np.where(sb["n_zero"] > 0, np.inf, sb["nll_finite"] / sb["n"])
        share_better = float(np.mean(ma < mb))
        for key in ("strict_nll", "clipped_nll", "brier", "accuracy", "macro_f1", "weighted_f1"):
            ra, rb = reps[a][key], reps[b][key]
            with np.errstate(invalid="ignore"):
                d = ra - rb
            d = np.where(np.isinf(ra) & np.isinf(rb), np.nan, d)            # inf - inf undefined
            pa, pb = point.at[a, key], point.at[b, key]
            diff = pa - pb if not (np.isinf(pa) and np.isinf(pb)) else np.nan
            fa = [r for r in by_fold if r["config_id"] == a]
            fb = {r["fold_id"]: r for r in by_fold if r["config_id"] == b}
            better = sum((r[key] < fb[r["fold_id"]][key]) if "nll" in key or key == "brier" else (r[key] > fb[r["fold_id"]][key]) for r in fa)
            fin = d[np.isfinite(d) | np.isinf(d)]
            lo, hi = ev.percentile_interval(fin) if len(fin) == len(d) else (np.nan, np.nan)
            comp.append({"model": a, "reference": b, "purpose": why, "metric": key, "model_value": pa, "reference_value": pb,
                         "difference": diff, "ci95_low": lo, "ci95_high": hi,
                         # errata 2026-12-28 E1: infinite endpoints allowed ((-inf, x<0) excludes 0)
                         "ci_excludes_zero": ev.ci_excludes_zero(lo, hi),
                         "folds_model_better": int(better), "n_replicates_undefined": int(np.isnan(d).sum()),
                         "likelihood_ratio_per_event": float(np.exp(-diff)) if key == "strict_nll" and np.isfinite(diff) else np.nan,
                         "share_matches_model_better_strict_nll": share_better})
    C = pd.DataFrame(comp)
    C.to_csv(OUT_DIR / "statistical_comparison.csv", index=False)
    # per-match paired differences for the figure
    pm = []
    for a, b in (("LSTM|H5", "XGB|H5"), ("MLP|H5", "XGB|H5"), ("LSTM|H5", "MLP|H5"), ("XGB|H5", "XGB|H2"), ("MARKOV|H2", "MARKOV|H1")):
        if a in stats and b in stats:
            sa, sb = stats[a], stats[b]
            pm.append(pd.DataFrame({"model": a, "reference": b, "match_id": sa["matches"], "n_rows": sa["n"],
                                    "nll_model": sa["clipped"] / sa["n"], "nll_reference": sb["clipped"] / sb["n"],
                                    "strict_zero_rows_model": sa["n_zero"]}))
    if pm:
        pd.concat(pm).to_csv(tdir / "per_match_paired_nll.csv", index=False)

    # ---------------- Markov vs MLR (H1) row level
    rows = []
    for a, b in IDENTITY_PAIRS:
        if a in probas and b in probas:
            pa, pb = probas[a], probas[b]
            d = np.abs(pa - pb)
            la, lb = ev.nll_rows(y, pa), ev.nll_rows(y, pb)
            rows.append({"model": a, "reference": b, "max_abs_prob_diff": float(d.max()), "mean_abs_prob_diff": float(d.mean()),
                         "bit_identical": bool(np.array_equal(pa, pb)), "identical_within_1e-12": bool(d.max() <= 1e-12),
                         "argmax_agreement": float((pa.argmax(1) == pb.argmax(1)).mean()),
                         "nll_difference": float(la.mean() - lb.mean()), "max_abs_row_nll_diff": float(np.abs(la - lb).max())})
    pd.DataFrame(rows).to_csv(tdir / "prediction_identity_checks.csv", index=False)

    pd.DataFrame(zp).to_csv(tdir / "zero_probability_investigation.csv", index=False)
    pd.DataFrame(examples).to_csv(tdir / "zero_probability_rows.csv", index=False)
    pd.DataFrame(clip_rows).to_csv(tdir / "clipping_sensitivity.csv", index=False)
    pd.DataFrame({"missing_configurations": missing}).to_csv(tdir / "missing_configurations.csv", index=False)
    note = f"{len(S)} configurations evaluated; missing: {missing}; {time.time() - t_start:.0f}s"
    print(note)
    status = "completed" if not [m for m in missing if "|" in m and " " not in m] else "running"
    P.update("F1 unified evaluation of all stored OOF predictions", status, note=note,
             outputs=["model_comparison.csv", "model_comparison_by_fold.csv", "per_class_metrics.csv", "historical_vs_corrected_results.csv",
                      "tables/all_configurations_metrics.csv", "tables/strict_vs_clipped_log_loss.csv"])
    P.update("G1 match-level bootstrap / paired comparisons", status, note=f"{len(C)} comparison rows",
             outputs=["statistical_comparison.csv", "tables/per_match_paired_nll.csv", "tables/seed_robustness.csv"])


if __name__ == "__main__":
    main()
