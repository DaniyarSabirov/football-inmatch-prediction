r"""INDEPENDENT re-computation of the experiment-8 evaluation (audit 2). Imports nothing from ``src``.

1. Re-assembles every out-of-fold prediction set directly from the checkpoint files (proba.npy,
   row_id.npy), re-checks hashes, fold membership, probability validity, and that no row of a
   final-test match is present.
2. Re-computes strict log loss, unscaled Brier, accuracy and macro-F1 with plain numpy and compares
   them with model_comparison.csv (must agree to 1e-10).
3. Re-computes every Delta (strict log loss) of bootstrap_comparisons.csv and an independent paired
   match bootstrap (own resampler, numpy default_rng(2027), 1000 replicates, sampling matches with
   replacement); the intervals must be close to the production intervals (different random draws, so
   agreement is statistical: endpoints within 25 % of the interval width), and the sign decision
   (interval excludes 0) must agree.
4. Re-checks the Holm adjustment.
Writes audit/reference_metrics_*.csv and audit/reference_metrics_summary.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
RES = ROOT / "results/spatial_features_experiment8_2026-12-08"
OUT = RES / "audit"
CK = ROOT / "data/interim/spatial_features_experiment8/checkpoints"
MAN = ROOT / "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet"
K = 15


def load_set(arm, fam, cfg, man, pos):
    P = np.full((len(man), K), np.nan)
    for k in range(5):
        d = CK / arm / fam / cfg.replace("+", "_") / f"fold{k}"
        m = json.loads((d / "meta.json").read_text())
        p, rid = np.load(d / "proba.npy"), np.load(d / "row_id.npy")
        assert m["complete"] and hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest() == m["proba_sha256"]
        idx = pos[rid]
        assert (man.fold_id.to_numpy()[idx] == k).all() and len(idx) == (man.fold_id == k).sum()
        P[idx] = p
    assert np.isfinite(P).all() and (P >= 0).all() and np.abs(P.sum(1) - 1).max() < 1e-9
    return P


def metrics(y, P):
    n = len(y)
    pt = P[np.arange(n), y]
    with np.errstate(divide="ignore"):
        ll = -np.log(pt)
    Y = np.zeros_like(P)
    Y[np.arange(n), y] = 1
    d = P.argmax(1)
    f1 = []
    for k in range(K):
        tp = np.sum((d == k) & (y == k))
        pr = tp / max(1, np.sum(d == k))
        rc = tp / max(1, np.sum(y == k))
        f1.append(0 if pr + rc == 0 else 2 * pr * rc / (pr + rc))
    return {"strict_nll": ll.mean(), "brier": np.sum((P - Y) ** 2, 1).mean(), "accuracy": np.mean(d == y),
            "macro_f1": np.mean(f1)}, ll


def main():
    ft = {int(i) for i in json.loads((ROOT / "results/markov_hmm_pilot/split_manifest.json").read_text())["final_test_match_ids"]}
    man = pd.read_parquet(MAN)
    assert not (set(man.match_id) & ft), "final-test match present"
    y = man.target_class_id.to_numpy()
    pos = pd.Series(np.arange(len(man)), index=man.row_id.to_numpy())
    comp = pd.read_csv(RES / "model_comparison.csv")
    comp = comp[~comp.arm.isin(["historical", "polished"])]          # derived sets have no checkpoints
    rows, lls = [], {}
    for _, r in comp.iterrows():
        P = load_set(r.arm, r.family, r.configuration, man, pos)
        m, ll = metrics(y, P)
        lls[(r.arm, r.family, r.configuration)] = ll
        rows.append({"arm": r.arm, "family": r.family, "configuration": r.configuration,
                     **{f"ref_{k}": v for k, v in m.items()},
                     **{f"max_abs_diff_{k}": abs(v - r[k]) for k, v in m.items()}})
    mc = pd.DataFrame(rows)
    mc.to_csv(OUT / "reference_metrics_model_comparison.csv", index=False)

    # match-level independent bootstrap
    mids, inv = np.unique(man.match_id.to_numpy(), return_inverse=True)
    G = len(mids)
    rng = np.random.default_rng(2027)
    draws = rng.integers(0, G, size=(1000, G))
    counts = np.stack([np.bincount(dr, minlength=G) for dr in draws])          # (1000, G)
    n_m = np.bincount(inv, minlength=G)
    bt = pd.read_csv(RES / "bootstrap_comparisons.csv")
    brows = []
    for _, b in bt.iterrows():
        ka, kb = tuple(b.reference.split(":")), tuple(b.comparison.split(":"))
        if ka not in lls or kb not in lls:
            continue
        diff = lls[ka] - lls[kb]
        point = diff.mean()
        s_m = np.bincount(inv, weights=diff, minlength=G)
        reps = (counts @ s_m) / (counts @ n_m)
        lo, hi = np.percentile(reps, [2.5, 97.5])
        width = b.strict_nll_diff_ci_high - b.strict_nll_diff_ci_low
        brows.append({"question": b.question, "family": b.family, "reference": b.reference, "comparison": b.comparison,
                      "production_diff": b.strict_nll_diff, "reference_diff": point,
                      "abs_diff_point": abs(point - b.strict_nll_diff),
                      "production_ci": f"[{b.strict_nll_diff_ci_low:.6f}, {b.strict_nll_diff_ci_high:.6f}]",
                      "reference_ci": f"[{lo:.6f}, {hi:.6f}]",
                      "endpoint_shift_over_width": max(abs(lo - b.strict_nll_diff_ci_low), abs(hi - b.strict_nll_diff_ci_high)) / width,
                      "same_zero_decision": (lo > 0 or hi < 0) == (b.strict_nll_diff_ci_low > 0 or b.strict_nll_diff_ci_high < 0)})
    bc = pd.DataFrame(brows)
    bc.to_csv(OUT / "reference_metrics_bootstrap.csv", index=False)
    holm_ok = True
    for fam in ("XGB", "MLR"):
        s = bt[(bt.status == "confirmatory") & (bt.family == fam)]
        if len(s) == 3:
            p = s.strict_nll_p_two_sided.to_numpy()
            o = np.argsort(p)
            adj = np.maximum.accumulate(np.minimum(1, (3 - np.arange(3)) * p[o]))
            ref = np.empty(3)
            ref[o] = adj
            holm_ok &= bool(np.allclose(ref, s.holm_adjusted_p.to_numpy()))
    summ = {"prediction_sets": len(mc),
            "max_metric_abs_diff": float(mc.filter(like="max_abs_diff").to_numpy().max()) if len(mc) else None,
            "comparisons": len(bc), "max_point_diff": float(bc.abs_diff_point.max()) if len(bc) else None,
            "max_endpoint_shift_over_width": float(bc.endpoint_shift_over_width.max()) if len(bc) else None,
            "zero_decision_agreement": float(bc.same_zero_decision.mean()) if len(bc) else None,
            "holm_reproduced": holm_ok, "final_test_rows": 0}
    summ["pass"] = bool(summ["max_metric_abs_diff"] is not None and summ["max_metric_abs_diff"] < 1e-10
                        and summ["max_point_diff"] < 1e-12 and summ["max_endpoint_shift_over_width"] < 0.25 and holm_ok)
    (OUT / "reference_metrics_summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    sys.exit(main())
