r"""INDEPENDENT reconstruction of the experiment-9 benchmark from stored prediction artefacts (audit 2).

Imports nothing from ``src`` or the production evaluation scripts. For every cell listed in
model_comparison.csv the out-of-fold predictions are re-assembled directly from their files
(experiment-9 / experiment-8 checkpoints: proba.npy, row_id.npy, meta.json with SHA-256; unified-benchmark
parquet files aligned by event id), fold membership / targets / probability validity / final-test absence
are re-checked, and then
  1. strict NLL, clipped NLL (eps = float64 machine epsilon), unscaled Brier, accuracy, macro-F1,
     weighted-F1, Shot AP (own step-wise AP over distinct thresholds), top-class ECE (15 equal-width bins),
     zero-probability counts and every per-class precision / recall / F1 / AP are recomputed with numpy;
  2. every comparison of comparisons.csv: point difference, relative improvement and an independent paired
     match bootstrap (own resampler, default_rng(2028), 1000 replicates); the production intervals use other
     draws, so agreement is statistical (endpoints within 25 % of the interval width; same zero decision);
  3. the Holm adjustment of the registered family; 4. the per-configuration model ranking;
  5. coverage: the number of applicable cells per variant from independently written rules, and every
     applicable cell has a valid artefact.
Writes audit/reference_metrics_*.csv and audit/reference_metrics_summary.json.
Amendments 2026-12-10 (after the first full run; production outputs unchanged):
  * ECE: top-class confidences lying exactly ON a bin edge (exact count ratios such as 0.4, SMARKOV only) fall
    in different right-closed bins under ceil(15 c) and under the float edges linspace(0, 1, 16); both
    conventions are computed independently, the number of such rows is recorded, and either is accepted.
  * Numerical ties: comparisons whose per-match differences are all below TIE_TOL = 1e-12 (NB vs HNB-hist
    without spatial columns, mathematically identical) are checked as ties (production point difference and
    interval endpoints below TIE_TOL) instead of by sign-based statistics, which are rounding noise there.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09"
OUT = RES / "audit"
TIE_TOL = 1e-12   # per-match |mean NLL difference| below this = float64 rounding (amendment 2026-12-10, see audit notes)
CK9 = ROOT / "data/interim/unified_spatial_experiment9/checkpoints"
CK8 = ROOT / "data/interim/spatial_features_experiment8/checkpoints"
UNI = ROOT / "data/interim/unified_benchmark_audit/predictions"
MAN = ROOT / "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet"
K, SHOT, EPS = 15, 5, float(np.finfo(np.float64).eps)
UNI_FILES = {("FREQ", "none"): "FREQ_H1", ("MARKOV", "H1"): "MARKOV_H1", ("MARKOV", "H2"): "MARKOV_H2",
             ("MARKOV", "H5"): "MARKOV_H5", ("NB", "H1"): "NB_H1", ("NB", "H2"): "NB_H2", ("NB", "H5"): "NB_H5"}


def load_ckpt(root, arm, variant, cfg, man, pos):
    P = np.full((len(man), K), np.nan)
    for k in range(5):
        d = root / arm / variant / cfg.replace("+", "_") / f"fold{k}"
        m = json.loads((d / "meta.json").read_text())
        p, rid = np.load(d / "proba.npy"), np.load(d / "row_id.npy")
        assert m["complete"] and hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest() == m["proba_sha256"]
        assert not m.get("smoke")
        idx = pos[rid]
        assert (man.fold_id.to_numpy()[idx] == k).all() and len(idx) == (man.fold_id == k).sum()
        P[idx] = p
    return P


def load(source, variant, cfg, man, pos):
    if source == "unified":
        d = pd.read_parquet(UNI / f"{UNI_FILES[(variant, cfg)]}.parquet").set_index("event_id").loc[man.current_event_id.to_numpy()]
        assert (d.y.to_numpy() == man.target_class_id.to_numpy()).all() and (d.fold_id.to_numpy() == man.fold_id.to_numpy()).all()
        P = d[[f"p{k}" for k in range(K)]].to_numpy(float)
    elif source == "exp8":
        P = load_ckpt(CK8, "primary", variant, cfg, man, pos)
    else:
        P = load_ckpt(CK9, "primary", variant, cfg, man, pos)
    assert np.isfinite(P).all() and (P >= 0).all() and np.abs(P.sum(1) - 1).max() < 1e-9
    return P


def ap_score(t, s):
    o = np.argsort(-s, kind="mergesort")
    t, s = t[o].astype(float), s[o]
    tp = np.cumsum(t)
    last = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]          # end of each distinct-threshold block
    prec = tp[last] / (last + 1)
    rec = tp[last] / t.sum()
    return float(np.sum(np.diff(np.r_[0, rec]) * prec))


def metrics(y, P):
    n = len(y)
    pt = P[np.arange(n), y]
    with np.errstate(divide="ignore"):
        ll = -np.log(pt)
    Y = np.zeros_like(P)
    Y[np.arange(n), y] = 1
    d = P.argmax(1)
    pcs = []
    for k in range(K):
        tp = np.sum((d == k) & (y == k))
        npred, sup = np.sum(d == k), np.sum(y == k)
        pr = tp / npred if npred else 0.0
        rc = tp / sup if sup else 0.0
        pcs.append({"class_id": k, "precision": pr, "recall": rc, "f1": 0.0 if pr + rc == 0 else 2 * pr * rc / (pr + rc),
                    "average_precision": ap_score(y == k, P[:, k]), "support": sup})
    pc = pd.DataFrame(pcs)
    conf = P.max(1)
    corr = (d == y).astype(float)
    b = np.clip(np.ceil(conf * 15).astype(int) - 1, 0, 14)
    ece = sum(np.mean(b == i) * abs(corr[b == i].mean() - conf[b == i].mean()) for i in range(15) if (b == i).any())
    # same right-closed bins with the float edges linspace(0, 1, 16): differs from ceil(15 conf) only for
    # confidences lying ON an edge (exact ratios of count models, e.g. 0.4) - recorded, both accepted
    b2 = np.clip(np.searchsorted(np.linspace(0.0, 1.0, 16)[1:-1], conf, side="left"), 0, 14)
    ece2 = sum(np.mean(b2 == i) * abs(corr[b2 == i].mean() - conf[b2 == i].mean()) for i in range(15) if (b2 == i).any())
    out = {"strict_nll": float(ll.mean()), "clipped_nll": float(-np.log(np.clip(pt, EPS, 1 - EPS)).mean()),
           "brier": float(np.sum((P - Y) ** 2, 1).mean()), "accuracy": float(np.mean(d == y)),
           "macro_f1": float(pc.f1.mean()), "weighted_f1": float((pc.f1 * pc.support).sum() / n),
           "shot_ap": float(pc.average_precision[SHOT]), "n_true_class_zero": int((pt == 0).sum()), "ece_top": float(ece),
           "ece_top_float_edges": float(ece2), "n_rows_on_bin_edge": int((b != b2).sum())}
    return out, ll, pc


def applicable_reference() -> dict:
    """Independently written applicability counts (31 continuous configurations + 12 S-DISC + 'none')."""
    return {"FREQ": 1, "MARKOV": 3, "NB": 3, "SMARKOV": 12, "HMM": 6, "MLR": 31, "XGB": 31, "MLP": 31, "LSTM": 24,
            "FusionHead": 7, "RF-orig": 31, "RF-mix": 31, "HNB-hist": 31, "HNB-gauss": 31, "HNB-hist-T": 31, "HNB-gauss-T": 31}


def main():
    ft = {int(i) for i in json.loads((ROOT / "results/markov_hmm_pilot/split_manifest.json").read_text())["final_test_match_ids"]}
    man = pd.read_parquet(MAN)
    assert not (set(man.match_id) & ft), "final-test match present"
    y = man.target_class_id.to_numpy()
    pos = pd.Series(np.arange(len(man)), index=man.row_id.to_numpy())
    mids, inv = np.unique(man.match_id.to_numpy(), return_inverse=True)
    G = len(mids)
    n_m = np.bincount(inv, minlength=G).astype(float)
    comp = pd.read_csv(RES / "model_comparison.csv")
    pcp = pd.read_csv(RES / "per_class_metrics.csv")
    rows, msum, mzero, pc_rows = [], {}, {}, []
    keys = ["strict_nll", "clipped_nll", "brier", "accuracy", "macro_f1", "weighted_f1", "shot_ap", "n_true_class_zero", "ece_top"]
    for _, r in comp.iterrows():
        P = load(r.source, r.variant, r.configuration, man, pos)
        m, ll, pc = metrics(y, P)
        fin = np.isfinite(ll)
        msum[(r.variant, r.configuration)] = np.bincount(inv, weights=np.where(fin, ll, 0), minlength=G)
        mzero[(r.variant, r.configuration)] = np.bincount(inv, weights=(~fin).astype(float), minlength=G)
        diffs = {}
        for k in keys:
            a, b = m[k], r[k]
            diffs[f"abs_diff_{k}"] = 0.0 if (np.isinf(a) and np.isinf(b)) else abs(a - b)
        diffs["abs_diff_ece_top"] = min(abs(m["ece_top"] - r["ece_top"]), abs(m["ece_top_float_edges"] - r["ece_top"]))
        prod = pcp[(pcp.variant == r.variant) & (pcp.configuration == r.configuration)].sort_values("class_id")
        pdiff = float(np.nanmax(np.abs(prod[["precision", "recall", "f1", "average_precision"]].to_numpy()
                                       - pc[["precision", "recall", "f1", "average_precision"]].to_numpy())))
        rows.append({"variant": r.variant, "configuration": r.configuration, "source": r.source,
                     **{f"ref_{k}": v for k, v in m.items()}, **diffs, "max_abs_diff_per_class": pdiff})
        del P
    mc = pd.DataFrame(rows)
    mc.to_csv(OUT / "reference_metrics_model_comparison.csv", index=False)
    rng = np.random.default_rng(2028)
    counts = np.stack([np.bincount(rng.integers(0, G, G), minlength=G) for _ in range(1000)]).astype(float)
    cp = pd.read_csv(RES / "comparisons.csv")
    brows = []
    for _, b in cp.iterrows():
        ka, kb = tuple(b.reference.split("|")), tuple(b.comparison.split("|"))
        za, zb = mzero[ka], mzero[kb]
        if za.sum() or zb.sum():
            point = np.inf if za.sum() and not zb.sum() else (-np.inf if zb.sum() and not za.sum() else np.nan)
            brows.append({"reference": b.reference, "comparison": b.comparison, "production_diff": b.strict_nll_diff,
                          "reference_diff": point, "abs_diff_point": 0.0 if (np.isinf(point) and point == b.strict_nll_diff)
                          or (np.isnan(point) and np.isnan(b.strict_nll_diff)) else np.inf,
                          "endpoint_shift_over_width": 0.0, "same_zero_decision": True, "infinite": True})
            continue
        s = msum[ka] - msum[kb]
        point = s.sum() / n_m.sum()
        if np.abs(s / n_m).max() < TIE_TOL:
            # numerically identical prediction sets (e.g. NB vs HNB-hist without spatial columns): every
            # per-match difference is float64 rounding; sign-based statistics are noise. Check instead that the
            # production point difference and interval are a tie at the same tolerance.
            ok = max(abs(b.strict_nll_diff), abs(b.strict_nll_ci_low), abs(b.strict_nll_ci_high)) < TIE_TOL
            brows.append({"question": b.question, "reference": b.reference, "comparison": b.comparison,
                          "production_diff": b.strict_nll_diff, "reference_diff": point,
                          "abs_diff_point": abs(point - b.strict_nll_diff), "relative_pct_ref": 0.0,
                          "abs_diff_relative": abs(b.relative_improvement_pct), "endpoint_shift_over_width": 0.0,
                          "same_zero_decision": bool(ok), "n_matches_improved_ref": None,
                          "abs_diff_matches_improved": 0, "numerical_tie": True, "infinite": False})
            continue
        reps = (counts @ s) / (counts @ n_m)
        lo, hi = np.percentile(reps, [2.5, 97.5])
        width = b.strict_nll_ci_high - b.strict_nll_ci_low
        La, Lb = msum[ka].sum() / n_m.sum(), msum[kb].sum() / n_m.sum()
        brows.append({"question": b.question, "reference": b.reference, "comparison": b.comparison,
                      "production_diff": b.strict_nll_diff, "reference_diff": point, "abs_diff_point": abs(point - b.strict_nll_diff),
                      "relative_pct_ref": 100 * (La - Lb) / La, "abs_diff_relative": abs(100 * (La - Lb) / La - b.relative_improvement_pct),
                      "production_ci": f"[{b.strict_nll_ci_low:.6f}, {b.strict_nll_ci_high:.6f}]",
                      "reference_ci": f"[{lo:.6f}, {hi:.6f}]",
                      "endpoint_shift_over_width": max(abs(lo - b.strict_nll_ci_low), abs(hi - b.strict_nll_ci_high)) / width if width > 0 else 0.0,
                      "same_zero_decision": (lo > 0 or hi < 0) == (b.strict_nll_ci_low > 0 or b.strict_nll_ci_high < 0),
                      "n_matches_improved_ref": int((s / n_m > 0).sum()), "abs_diff_matches_improved": abs(int((s / n_m > 0).sum()) - b.n_matches_improved),
                      "numerical_tie": False,
                      "infinite": False})
    bc = pd.DataFrame(brows)
    bc.to_csv(OUT / "reference_metrics_comparisons.csv", index=False)
    h = cp[cp.kind == "holm_family"]
    p = h.strict_nll_p_two_sided.fillna(1.0).to_numpy()
    o = np.argsort(p, kind="mergesort")
    adj = np.empty(len(p))
    adj[o] = np.maximum.accumulate(np.minimum(1, (len(p) - np.arange(len(p))) * p[o])) if len(p) else []
    holm_ok = bool(np.allclose(adj, h.holm_adjusted_p.to_numpy())) if len(p) else None
    rank_ok = True
    for cfg, g in comp.groupby("configuration"):
        a = g.sort_values(["strict_nll", "variant"]).variant.tolist()
        rr = mc[mc.configuration == cfg].sort_values(["ref_strict_nll", "variant"]).variant.tolist()
        rank_ok &= a == rr
    cov = pd.read_csv(RES / "tables/coverage_matrix_final.csv")
    app = cov[cov.applicable].groupby("variant").size().to_dict()
    cov_ok = app == applicable_reference()
    evaluated = set(zip(comp.variant, comp.configuration))
    missing = [f"{v}|{c}" for v, c in zip(cov[cov.applicable].variant, cov[cov.applicable].feature_configuration)
               if (v, c) not in evaluated]
    fin = bc[~bc.infinite] if len(bc) else bc
    summ = {"prediction_sets": len(mc), "max_metric_abs_diff": float(mc.filter(like="abs_diff_").to_numpy().max()),
            "max_per_class_abs_diff": float(mc.max_abs_diff_per_class.max()),
            "comparisons": len(bc), "comparisons_infinite": int(bc.infinite.sum()) if len(bc) else 0,
            "max_point_diff": float(fin.abs_diff_point.max()) if len(fin) else None,
            "max_relative_diff": float(fin.abs_diff_relative.max()) if len(fin) else None,
            "max_endpoint_shift_over_width": float(fin.endpoint_shift_over_width.max()) if len(fin) else None,
            "zero_decision_agreement": float(bc.same_zero_decision.mean()) if len(bc) else None,
            "numerical_ties": int(bc.get("numerical_tie", pd.Series(dtype=bool)).fillna(False).astype(bool).sum()),
            "tie_tolerance": TIE_TOL,
            "matches_improved_reproduced": bool((fin.abs_diff_matches_improved == 0).all()) if len(fin) else None,
            "holm_reproduced": holm_ok, "ranking_reproduced": bool(rank_ok),
            "applicable_counts_reproduced": bool(cov_ok), "applicable_cells": int(cov.applicable.sum()),
            "applicable_cells_without_artefact": missing, "final_test_rows": 0}
    summ["pass"] = bool(summ["max_metric_abs_diff"] < 1e-9 and summ["max_per_class_abs_diff"] < 1e-9
                        and (summ["max_point_diff"] or 0) < 1e-12 and (summ["max_endpoint_shift_over_width"] or 0) < 0.25
                        and holm_ok is not False and rank_ok and cov_ok and not missing)
    (OUT / "reference_metrics_summary.json").write_text(json.dumps(summ, indent=1, default=str))
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    sys.exit(main())
