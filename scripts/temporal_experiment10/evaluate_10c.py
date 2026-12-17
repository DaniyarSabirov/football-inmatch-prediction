r"""Experiment 10 (complete, 10B pilot + 10C) evaluation.

Registered inference (configs/temporal_features_experiment10_v1.yaml, `evaluation`):
  * Delta = L(baseline) - L(baseline + T); positive = temporal features help.
  * Confirmatory family (8 tests, Holm): C1(m) = Delta_T(m, H5), C2(m) = Delta_{T|S}(m, H5), m in {MLR, XGB, MLP, LSTM};
    neural confirmatory cells use seed replicate 0 (approved rule, concern_resolutions.md section 8).
  * Paired match bootstrap: 304 matches, B = 1000, seed 7, percentile intervals, identical draws for every model;
    p = min(1, 2 min((1 + #{d_b <= 0})/(B + 1), (1 + #{d_b >= 0})/(B + 1))).
  * improvement: Holm p < 0.05 and Delta > 0; practically relevant: and CI95 lower > delta = 0.002;
    deterioration: Holm p < 0.05 and Delta < 0; equivalence: CI90 inside (-delta, delta); otherwise inconclusive.
Descriptive (no multiplicity correction): Delta_T at w = 1, 2; E3 (T-CLOCK vs T-GAP); design C; T-MARKOV vs MARKOV;
neural seed variability (matched replicates r = 0, 1, 2 and seed-averaged probabilities); calibration diagnostics.

Memory: models are loaded one at a time; only row-level NLL, per-match statistics, bootstrap replicates and
small tables are kept. Only the 690,147 canonical development rows are used; no final-test match is loaded.
Writes results/temporal_features_experiment10_2026-12-15/final/.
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

from scripts.spatial_experiment8.evaluate import calibration, holm  # noqa: E402
from scripts.temporal_experiment10.evaluate_pilot import _weighted_ap_sorted, boot_p  # noqa: E402
from src.spatial_experiment8.data import load_canonical  # noqa: E402
from src.temporal_experiment10 import data as D  # noqa: E402
from src.unified_benchmark import evaluation as E  # noqa: E402
from src.unified_spatial_experiment9 import common as C  # noqa: E402

OUT = D.OUT_DIR / "final"
EXP10 = D.ART_DIR / "checkpoints"
MARKOV_DIR = ROOT / "data/interim/unified_benchmark_audit/predictions"
B, SEED, DELTA, DELTA_SENS, ALPHA = 1000, 7, 0.002, (0.001, 0.002, 0.005, 0.010), 0.05
FAMILIES = ["MLR", "XGB", "MLP", "LSTM"]
LOSS = ("strict_nll", "clipped_nll", "brier", "ece_top")
GAIN = ("accuracy", "macro_f1", "weighted_f1", "shot_ap")
GAP_BINS = [(-np.inf, 0.0, "0 s (zero gap)"), (0.0, 1.0, "(0, 1] s"), (1.0, 3.0, "(1, 3] s"),
            (3.0, 10.0, "(3, 10] s"), (10.0, np.inf, "> 10 s")]
N_BINS = 15


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------------------------------ model registry
def is_temporal(cfg: str) -> bool:
    return "T" in cfg.replace("T^(5)", "T").split("+") or cfg.endswith("T-CLOCK") or cfg.endswith("T-GAP")


def source(family: str, cfg: str, rep: int) -> tuple[str, str, Path, str]:
    """(arm, variant directory, root, provenance) of a stored prediction set."""
    if family == "MARKOV":
        return "", "", MARKOV_DIR, "unified audit (MARKOV back-off chain)"
    if is_temporal(cfg) or family == "T-MARKOV":
        return "primary", family + (f"__seed{rep}" if rep else ""), EXP10, "Exp 10"
    if family in ("XGB", "MLR"):
        return "primary", family, C.EXP8_CKPT, "Exp 8"
    if rep:
        return "seed_sensitivity", f"{family}__seed{rep}", C.CKPT, "Exp 9 seed sensitivity"
    return "primary", family, C.CKPT, "Exp 9"


def ckpt_name(cfg: str) -> str:
    return cfg.replace("^", "").replace("(", "").replace(")", "")


def load_proba(family, cfg, rep, man) -> tuple[np.ndarray, list[dict], str]:
    arm, var, root, prov = source(family, cfg, rep)
    if family == "MARKOV":
        d = pd.read_parquet(MARKOV_DIR / f"MARKOV_{cfg}.parquet")
        d = d.set_index("event_id").loc[man["current_event_id"].to_numpy()]
        if not np.array_equal(d["y"].to_numpy(), man["target_class_id"].to_numpy()):
            raise ValueError("MARKOV predictions not aligned with the canonical manifest")
        P = d[[f"p{k}" for k in range(E.K)]].to_numpy(np.float64)
        return P, [], prov
    P, metas, _ = C.assemble(arm, var, ckpt_name(cfg), man, root=root)
    if np.isnan(P).any():
        raise ValueError(f"{family}|{cfg}|r{rep}: incomplete")
    return P, metas, prov


# ------------------------------------------------------------------------------------------ statistics
class Stats:
    """Everything kept per model after its probabilities are released."""

    def __init__(self, key, y, p, groups_idx, mult, fold):
        self.key = key
        self.nll = E.nll_rows(y, p)
        self.brier_rows = E.brier_rows(y, p)
        self.metrics, self.pc = E.evaluate(y, p)
        cal, bins = calibration(y, p, N_BINS)
        self.cal, self.cal_bins = cal, bins
        self.conf = p.max(axis=1).astype(np.float64)
        self.correct = (p.argmax(axis=1) == y)
        self.mean_pred = p.mean(axis=0)
        self.pm = E.per_match(y, p, groups_idx)
        self.rep = E.replicate_metrics(self.pm, mult)
        yk, pk = (y == E.SHOT).astype(np.float64), p[:, E.SHOT]
        order = np.argsort(-pk, kind="mergesort")
        ys, ps, gs = yk[order], pk[order], groups_idx[order]
        last = np.r_[ps[1:] != ps[:-1], True]
        self.rep["shot_ap"] = np.array([_weighted_ap_sorted(ys, mult[b][gs], last) for b in range(len(mult))])
        self.ap_check = abs(self.rep["shot_ap"][0] - average_precision_score(yk, pk, sample_weight=mult[0][groups_idx]))
        self.fold_nll = np.array([self.nll[fold == k].mean() for k in range(5)])
        # top-class ECE (15 equal-width bins, as the evaluator's calibration()) per bootstrap replicate from
        # per-match bin sums: exact cluster resample, paired across models
        edges = np.linspace(0.0, 1.0, N_BINS + 1)
        bi = np.clip(np.digitize(self.conf.astype(np.float64), edges[1:-1], right=True), 0, N_BINS - 1)
        nm = len(mult[0])
        cell = groups_idx * N_BINS + bi
        cnt = np.bincount(cell, minlength=nm * N_BINS).reshape(nm, N_BINS)
        csum = np.bincount(cell, weights=self.conf.astype(np.float64), minlength=nm * N_BINS).reshape(nm, N_BINS)
        asum = np.bincount(cell, weights=self.correct.astype(np.float64), minlength=nm * N_BINS).reshape(nm, N_BINS)
        self.rep["ece_top"] = np.abs(mult @ asum - mult @ csum).sum(axis=1) / (mult @ cnt).sum(axis=1)
        self.metrics["ece_top"] = float(np.abs(asum.sum(0) - csum.sum(0)).sum() / cnt.sum())
        # top-class equal-mass (adaptive) ECE as a bin-sensitivity check
        q = np.quantile(self.conf, np.linspace(0, 1, N_BINS + 1))
        b = np.clip(np.searchsorted(q[1:-1], self.conf, side="right"), 0, N_BINS - 1)
        self.ece_adaptive = float(sum((b == i).mean() * abs(self.correct[b == i].mean() - self.conf[b == i].mean())
                                      for i in range(N_BINS) if (b == i).any()))
        # diagnostic temperature: kappa minimising OOF NLL of softmax(log p / kappa) (not used for any decision)
        self.kappa = diag_temperature(y, p)


def diag_temperature(y, p) -> float:
    from scipy.optimize import minimize_scalar
    lp = np.log(np.clip(p, 1e-300, 1.0))
    idx = np.random.default_rng(0).choice(len(y), size=min(len(y), 200_000), replace=False)
    lp, yy = lp[idx], y[idx]

    def f(lk):
        z = lp / np.exp(lk)
        z = z - z.max(axis=1, keepdims=True)
        return float(-(z[np.arange(len(yy)), yy] - np.log(np.exp(z).sum(axis=1))).mean())
    return float(np.exp(minimize_scalar(f, bounds=(-1.0, 1.0), method="bounded").x))


def compare(cid, kind, base: Stats, new: Stats, y, extra=None) -> tuple[list[dict], dict]:
    rows = []
    out = {}
    for metric in LOSS + GAIN:
        sign = 1.0 if metric in LOSS else -1.0
        point = sign * (base.metrics[metric] - new.metrics[metric])
        d = sign * (base.rep[metric] - new.rep[metric])
        r = {"comparison": cid, "kind": kind, "baseline": base.key, "temporal": new.key, "metric": metric,
             "baseline_value": base.metrics[metric], "temporal_value": new.metrics[metric], "delta": point}
        if np.isfinite(d).all():
            lo95, hi95 = E.percentile_interval(d, 0.95)
            lo90, hi90 = E.percentile_interval(d, 0.90)
            r.update({"boot_se": float(d.std(ddof=1)), "ci95_lo": lo95, "ci95_hi": hi95, "ci90_lo": lo90,
                      "ci90_hi": hi90, "p_raw": boot_p(d)})
        else:
            r["note"] = "non-finite replicate (exact zero probability)"
        if metric == "strict_nll":
            out = r
        rows.append(r)
    mb = base.pm["nll_finite"] / base.pm["n"]
    mn = new.pm["nll_finite"] / new.pm["n"]
    dm = mb - mn
    out.update({"match_weighted_delta": float(dm.mean()), "share_matches_improved": float((dm > 0).mean()),
                "median_match_delta": float(np.median(dm)),
                "fold_deltas": (base.fold_nll - new.fold_nll).tolist(),
                "n_folds_positive": int(((base.fold_nll - new.fold_nll) > 0).sum())})
    if extra:
        out.update(extra)
    return rows, out


def classify(r: dict, p_holm: float | None) -> str:
    if "ci95_lo" not in r:
        return "undefined (infinite strict log loss)"
    p = p_holm if p_holm is not None else r["p_raw"]
    if p < ALPHA and r["delta"] > 0:
        return "practically relevant improvement" if r["ci95_lo"] > DELTA else "improvement (not shown > delta)"
    if p < ALPHA and r["delta"] < 0:
        return "deterioration"
    if -DELTA < r["ci90_lo"] and r["ci90_hi"] < DELTA:
        return "equivalent within delta"
    return "inconclusive"


# ------------------------------------------------------------------------------------------ main
def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    canon = load_canonical()
    man = canon.manifest
    y = man["target_class_id"].to_numpy(np.int64)
    fold = man["fold_id"].to_numpy()
    matches, gidx = np.unique(man["match_id"].to_numpy(), return_inverse=True)
    mult = E.multiplicities(len(matches), B, SEED)
    temp = D.load_temporal_table(man)
    gap1 = temp["t_gap_lag1_s"].to_numpy(np.float64)
    stop = temp["t_in_stoppage"].to_numpy(np.float64)
    log(f"{len(y):,} rows, {len(matches)} matches, B={B}")

    # ---------------------------------------------------------------- comparison plan
    conf = []                                        # (id, family, baseline cfg, temporal cfg)
    for m in FAMILIES:
        conf += [(f"C1({m})", m, "H5", "H5+T"), (f"C2({m})", m, "H5+S-GEO", "H5+S+T")]
    desc = []                                        # (id, kind, (fam, base, rep), (fam, new, rep))
    for m in FAMILIES:
        for w in (1, 2):
            desc.append((f"D_T({m},H{w})", "window", (m, f"H{w}", 0), (m, f"H{w}+T", 0)))
            desc.append((f"D_T|S({m},H{w})", "window", (m, f"H{w}+S-GEO", 0), (m, f"H{w}+S+T", 0)))
    desc += [("E3 T-CLOCK|S (XGB,H5)", "E3", ("XGB", "H5+S-GEO", 0), ("XGB", "H5+S+T-CLOCK", 0)),
             ("E3 T-GAP|S (XGB,H5)", "E3", ("XGB", "H5+S-GEO", 0), ("XGB", "H5+S+T-GAP", 0)),
             ("E3 T-GAP|S+T-CLOCK (XGB,H5)", "E3", ("XGB", "H5+S+T-CLOCK", 0), ("XGB", "H5+S+T", 0)),
             ("E3 T-CLOCK|S+T-GAP (XGB,H5)", "E3", ("XGB", "H5+S+T-GAP", 0), ("XGB", "H5+S+T", 0)),
             ("C: H1 -> H1+T^(5) (XGB)", "design C", ("XGB", "H1", 0), ("XGB", "H1+T^(5)", 0)),
             ("C: H1+T -> H1+T^(5) (XGB)", "design C", ("XGB", "H1+T", 0), ("XGB", "H1+T^(5)", 0)),
             ("C: H2 -> H2+T^(5) (XGB)", "design C", ("XGB", "H2", 0), ("XGB", "H2+T^(5)", 0)),
             ("C: H2+T -> H2+T^(5) (XGB)", "design C", ("XGB", "H2+T", 0), ("XGB", "H2+T^(5)", 0)),
             ("C: H2+T^(5) vs H5 (XGB)", "design C", ("XGB", "H5", 0), ("XGB", "H2+T^(5)", 0))]
    for w in (1, 2, 5):
        desc.append((f"T-MARKOV vs MARKOV (H{w})", "T-MARKOV", ("MARKOV", f"H{w}", 0), ("T-MARKOV", f"H{w}+T", 0)))
    for m in ("MLP", "LSTM"):
        for r in (1, 2):
            desc.append((f"seed r{r}: C1({m})", "seed", (m, "H5", r), (m, "H5+T", r)))
            desc.append((f"seed r{r}: C2({m})", "seed", (m, "H5+S-GEO", r), (m, "H5+S+T", r)))
    needed = {(m, b, 0) for _, m, b, _ in conf} | {(m, n, 0) for _, m, _, n in conf}
    for _, _, a, b in desc:
        needed |= {a, b}

    # ---------------------------------------------------------------- per-model statistics (one model at a time)
    stats, meta_rows, model_rows, pc_rows, cal_rows, missing = {}, [], [], [], [], []
    seed_avg = {}                                     # (fam, cfg) -> running sum of probabilities over r = 0, 1, 2
    for key in sorted(needed):
        fam, cfg, rep = key
        try:
            P, metas, prov = load_proba(fam, cfg, rep, man)
        except (ValueError, FileNotFoundError, KeyError) as exc:
            missing.append({"family": fam, "configuration": cfg, "replicate": rep, "reason": str(exc)[:200]})
            log(f"MISSING {fam}|{cfg}|r{rep}: {exc}")
            continue
        s = Stats(f"{fam}|{cfg}" + (f"|r{rep}" if rep else ""), y, P, gidx, mult, fold)
        stats[key] = s
        if fam in ("MLP", "LSTM") and cfg in ("H5", "H5+T", "H5+S-GEO", "H5+S+T"):
            seed_avg[(fam, cfg)] = seed_avg.get((fam, cfg), 0) + P
        model_rows.append({"family": fam, "configuration": cfg, "replicate": rep, "source": prov,
                           **{k: s.metrics[k] for k in ("n_rows", "strict_nll", "n_true_class_zero", "n_zero_entries",
                                                        "clipped_nll", "brier", "accuracy", "macro_f1", "weighted_f1",
                                                        "shot_ap", "macro_ap", "n_classes_predicted",
                                                        "max_row_sum_deviation")},
                           "ece_top": s.cal["ece_top"], "mce_top": s.cal["mce_top"], "ece_top_adaptive": s.ece_adaptive,
                           "classwise_ece_mean": s.cal["classwise_ece_mean"], "diag_temperature_kappa": s.kappa,
                           "mean_max_probability": float(s.conf.mean()), "shot_ap_fast_check": s.ap_check})
        pc_rows.append(s.pc.assign(family=fam, configuration=cfg, replicate=rep,
                                   nll_contribution=[s.nll[y == k].sum() / len(y) for k in range(E.K)],
                                   mean_predicted_probability=s.mean_pred))
        cal_rows += [{"family": fam, "configuration": cfg, "replicate": rep, **r} for r in s.cal_bins]
        for m in metas:
            meta_rows.append({"family": fam, "configuration": cfg, "replicate": rep, "fold": m.get("fold"),
                              "seconds": m.get("seconds"), "peak_rss_mib": m.get("peak_rss_mib_process"),
                              "n_estimators": m.get("n_estimators"), "selected_C": m.get("selected_C"),
                              "selected_alpha": m.get("selected_alpha"), "best_epoch": m.get("best_epoch"),
                              "seed": m.get("seed"), "converged": (m.get("refit") or {}).get("converged"),
                              "n_iter_float32": (m.get("refit") or {}).get("n_iter_float32"),
                              "n_iter_float64": (m.get("refit") or {}).get("n_iter_float64"),
                              "max_abs_gradient": (m.get("refit") or {}).get("max_abs_gradient"),
                              "float32_message": (m.get("refit") or {}).get("float32_message"),
                              "n_features": m.get("n_features", (m.get("refit") or {}).get("n_features"))})
        del P
        log(f"stats {s.key}: strict NLL {s.metrics['strict_nll']:.6f}")
    pd.DataFrame(model_rows).to_csv(OUT / "model_metrics.csv", index=False)
    pd.concat(pc_rows).to_csv(OUT / "per_class_metrics.csv", index=False)
    pd.DataFrame(cal_rows).to_csv(OUT / "calibration_bins.csv", index=False)
    pd.DataFrame(meta_rows).to_csv(OUT / "training_summary.csv", index=False)
    pd.DataFrame(missing).to_csv(OUT / "missing_cells.csv", index=False)

    # ---------------------------------------------------------------- confirmatory family (Holm over 8)
    all_rows, conf_rows = [], []
    for cid, m, b, n in conf:
        kb, kn = (m, b, 0), (m, n, 0)
        if kb not in stats or kn not in stats:
            conf_rows.append({"comparison": cid, "family": m, "status": "missing"})
            continue
        rows, r = compare(cid, "confirmatory", stats[kb], stats[kn], y)
        all_rows += rows
        conf_rows.append({**r, "family": m, "window": 5})
    cdf = pd.DataFrame(conf_rows)
    complete = "p_raw" in cdf and cdf["p_raw"].notna().sum() == 8
    if complete:
        cdf["p_holm"] = holm(cdf["p_raw"].tolist())
        cdf["classification"] = [classify(r, r["p_holm"]) for r in cdf.to_dict("records")]
    else:
        cdf["p_holm"] = np.nan
        cdf["classification"] = "incomplete family: Holm not applied"
    eq = []
    for r in cdf.to_dict("records"):
        for dl in DELTA_SENS:
            if "ci90_lo" in r and pd.notna(r.get("ci90_lo")):
                eq.append({"comparison": r["comparison"], "delta_margin": dl, "ci90_lo": r["ci90_lo"],
                           "ci90_hi": r["ci90_hi"], "ci95_lo": r["ci95_lo"],
                           "equivalent": bool(-dl < r["ci90_lo"] and r["ci90_hi"] < dl),
                           "practically_relevant_at_margin": bool(r.get("p_holm", 1) < ALPHA and r["ci95_lo"] > dl)})
    cdf.to_csv(OUT / "confirmatory_comparisons.csv", index=False)
    pd.DataFrame(eq).to_csv(OUT / "equivalence_sensitivity.csv", index=False)

    # ---------------------------------------------------------------- descriptive comparisons
    drows = []
    for cid, kind, a, b in desc:
        if a not in stats or b not in stats:
            drows.append({"comparison": cid, "kind": kind, "status": "missing"})
            continue
        rows, r = compare(cid, kind, stats[a], stats[b], y)
        all_rows += rows
        drows.append({**r, "classification_uncorrected": classify(r, None)})
    pd.DataFrame(drows).to_csv(OUT / "descriptive_comparisons.csv", index=False)
    pd.DataFrame(all_rows).to_csv(OUT / "all_comparisons_all_metrics.csv", index=False)

    # ---------------------------------------------------------------- neural seed variability
    seed_rows = []
    for m in ("MLP", "LSTM"):
        for tag, b, n in (("C1", "H5", "H5+T"), ("C2", "H5+S-GEO", "H5+S+T")):
            ds = []
            for r in (0, 1, 2):
                kb, kn = (m, b, r), (m, n, r)
                if kb in stats and kn in stats:
                    d = stats[kb].metrics["strict_nll"] - stats[kn].metrics["strict_nll"]
                    ds.append(d)
                    seed_rows.append({"family": m, "comparison": f"{tag}({m})", "replicate": r,
                                      "baseline_nll": stats[kb].metrics["strict_nll"],
                                      "temporal_nll": stats[kn].metrics["strict_nll"], "delta": d})
            if len(ds) == 3 and (m, b) in seed_avg and (m, n) in seed_avg:
                pb, pn = seed_avg[(m, b)] / 3, seed_avg[(m, n)] / 3
                lb, ln = E.nll_rows(y, pb).mean(), E.nll_rows(y, pn).mean()
                seed_rows.append({"family": m, "comparison": f"{tag}({m})", "replicate": "mean of r=0,1,2",
                                  "delta": float(np.mean(ds)), "delta_min": float(min(ds)), "delta_max": float(max(ds)),
                                  "delta_sd": float(np.std(ds, ddof=1))})
                seed_rows.append({"family": m, "comparison": f"{tag}({m})", "replicate": "seed-averaged probabilities",
                                  "baseline_nll": float(lb), "temporal_nll": float(ln), "delta": float(lb - ln)})
    del seed_avg
    pd.DataFrame(seed_rows).to_csv(OUT / "neural_seed_variability.csv", index=False)

    # ---------------------------------------------------------------- per-class, per-match, per-fold, subgroups (confirmatory)
    cls_rows, match_rows, sub_rows = [], [], []
    subs = [("lag-1 gap undefined (START)", np.isnan(gap1))]
    subs += [(f"lag-1 gap {lab}", (gap1 > lo) & (gap1 <= hi)) for lo, hi, lab in GAP_BINS]
    subs += [("in stoppage time", stop == 1), ("regular time", stop == 0)]
    for cid, m, b, n in conf:
        kb, kn = (m, b, 0), (m, n, 0)
        if kb not in stats or kn not in stats:
            continue
        sb, sn = stats[kb], stats[kn]
        for k in range(E.K):
            yk = y == k
            cls_rows.append({"comparison": cid, "class_id": k, "class": E.CLASSES[k], "support": int(yk.sum()),
                             "nll_contribution_delta": float((sb.nll[yk] - sn.nll[yk]).sum() / len(y)),
                             "mean_nll_delta_within_class": float((sb.nll[yk] - sn.nll[yk]).mean()),
                             "f1_baseline": sb.pc.at[k, "f1"], "f1_temporal": sn.pc.at[k, "f1"],
                             "ap_baseline": sb.pc.at[k, "average_precision"],
                             "ap_temporal": sn.pc.at[k, "average_precision"],
                             "mean_pred_baseline": float(sb.mean_pred[k]), "mean_pred_temporal": float(sn.mean_pred[k]),
                             "observed_frequency": float(yk.mean())})
        mb = sb.pm["nll_finite"] / sb.pm["n"]
        mn = sn.pm["nll_finite"] / sn.pm["n"]
        match_rows += [{"comparison": cid, "match_id": int(mm), "n_rows": int(nn), "nll_baseline": a, "nll_temporal": c,
                        "delta": a - c} for mm, nn, a, c in zip(matches, sb.pm["n"], mb, mn)]
        for lab, s in subs:
            sub_rows.append({"comparison": cid, "subgroup": lab, "n_rows": int(s.sum()), "share_rows": float(s.mean()),
                             "nll_baseline": float(sb.nll[s].mean()), "nll_temporal": float(sn.nll[s].mean()),
                             "delta_within": float(sb.nll[s].mean() - sn.nll[s].mean()),
                             "contribution_to_delta": float((sb.nll[s] - sn.nll[s]).sum() / len(y)),
                             "ece_top_baseline": float(abs(sb.correct[s].mean() - sb.conf[s].mean())),
                             "ece_top_temporal": float(abs(sn.correct[s].mean() - sn.conf[s].mean()))})
    pd.DataFrame(cls_rows).to_csv(OUT / "per_class_delta_confirmatory.csv", index=False)
    pd.DataFrame(match_rows).to_csv(OUT / "per_match_delta_confirmatory.csv", index=False)
    pd.DataFrame(sub_rows).to_csv(OUT / "subgroup_delta_descriptive.csv", index=False)

    # ---------------------------------------------------------------- calibration investigation (XGB, MLR at H5)
    calx = []
    for m in ("XGB", "MLR", "MLP", "LSTM"):
        for cfg in ("H5", "H5+T", "H5+S-GEO", "H5+S+T"):
            k = (m, cfg, 0)
            if k not in stats:
                continue
            s = stats[k]
            hi = s.conf >= 0.9
            calx.append({"family": m, "configuration": cfg, "ece_top": s.cal["ece_top"], "mce_top": s.cal["mce_top"],
                         "ece_top_adaptive": s.ece_adaptive, "classwise_ece_mean": s.cal["classwise_ece_mean"],
                         "mean_confidence": float(s.conf.mean()), "accuracy": float(s.correct.mean()),
                         "overconfidence_gap": float(s.conf.mean() - s.correct.mean()),
                         "share_conf_ge_0.9": float(hi.mean()),
                         "gap_conf_ge_0.9": float(s.conf[hi].mean() - s.correct[hi].mean()) if hi.any() else np.nan,
                         "diag_temperature_kappa": s.kappa,
                         "max_abs_calibration_in_the_large": float(np.abs(s.mean_pred - np.bincount(y, minlength=E.K) / len(y)).max())})
    pd.DataFrame(calx).to_csv(OUT / "calibration_investigation.csv", index=False)

    summary = {"scope": "Experiment 10 complete (pilot + 10C): 8 confirmatory comparisons with Holm",
               "n_rows": int(len(y)), "n_matches": int(len(matches)), "bootstrap": {"B": B, "seed": SEED},
               "holm_applied": bool(complete), "equivalence_margin": DELTA, "missing_cells": missing,
               "max_fast_shot_ap_check": float(max(s.ap_check for s in stats.values())),
               "confirmatory": cdf.to_dict("records"), "seconds": round(time.time() - t0, 1)}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    log(cdf[["comparison", "delta", "ci95_lo", "ci95_hi", "p_raw", "p_holm", "classification"]].to_string()
        if complete else "confirmatory family incomplete")


if __name__ == "__main__":
    main()
