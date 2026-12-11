r"""Interpretability of experiment 9: grouped permutation importance of the new families.

Protocol identical to experiment 8's XGB analysis (seed 11, 3 repeats, outer-validation rows only): for every
outer fold k, the fold-k model (trained without fold k) predicts fold k with the RAW columns of ONE group permuted
jointly across the fold's rows (the same row permutation for all columns of the group; the fitted preprocessing /
discretisation is then applied unchanged); importance = increase in strict log loss pooled over the 5 folds.
Groups: history (the H_5 window as a whole), S-ACTOR, S-LOCAL, S-DIRECTIONAL, S-SHAPE, S-VIS.
Configuration: H5+S-GEO+S-VIS (all 50 spatial columns), the configuration used by experiment 8.

Before permuting, every reloaded / re-fitted fold model must REPRODUCE the stored out-of-fold predictions
(max |dp| <= 1e-6); otherwise the script stops.
  MLP, LSTM : stored fold models (model.pt) + the preprocessing re-fitted on the outer-training rows (deterministic).
  RF-mix    : forest re-fitted with the stored seeds, mixed with the stored lambda and pi.
  HNB-hist-T: model re-fitted with the stored alpha, scaled with the stored temperature.
One family group per process: --part neural (torch) | count (RF, HNB; no torch).
XGB TreeSHAP / permutation importance and MLR coefficients are experiment 8's (re-used; same models).
Output: results/.../interpretability/permutation_importance_<part>.csv
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.spatial_experiment8.registry import FEATURES  # noqa: E402
from src.unified_spatial_experiment9 import common as C  # noqa: E402
from src.unified_spatial_experiment9 import registry as R  # noqa: E402

CONFIG = "H5+S-GEO+S-VIS"
GROUPS = ("history", "S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE", "S-VIS")
GROUP_OF = {f["name"]: f["group"] for f in FEATURES}
SEED, REPS = 11, 3
OUT = C.OUT_DIR / "interpretability"


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def nll(y, P):
    with np.errstate(divide="ignore"):
        return float(-np.log(P[np.arange(len(y)), y]).mean())


def permuted(H, S, cols, g, perm):
    if g == "history":
        return H[perm], S
    idx = [i for i, c in enumerate(cols) if GROUP_OF[c] == g]
    S2 = S.copy()
    S2[:, idx] = S[perm][:, idx]
    return H, S2


def run(name, predictors, canon, H, S, cols, rows):
    """predictors: fold -> callable(Hv, Sv) -> P (already verified against the stored checkpoint)."""
    rng = np.random.default_rng(SEED)
    y = canon.y
    base, tot = 0.0, {(g, r): 0.0 for g in GROUPS for r in range(REPS)}
    n = 0
    for k in range(5):
        va = np.where(canon.fold == k)[0]
        f = predictors(k)
        Hv, Sv, yv = H[va], S[va], y[va]
        P0 = f(Hv, Sv)
        base += nll(yv, P0) * len(va)
        n += len(va)
        for g in GROUPS:
            for r in range(REPS):
                Hp, Sp = permuted(Hv, Sv, cols, g, rng.permutation(len(va)))
                tot[(g, r)] += nll(yv, f(Hp, Sp)) * len(va)
        log(f"  {name} fold {k} done")
    for g in GROUPS:
        inc = [tot[(g, r)] / n - base / n for r in range(REPS)]
        rows.append({"method": "grouped permutation importance (outer folds, pooled)", "variant": name,
                     "configuration": CONFIG, "group": g, "increase_strict_nll": float(np.mean(inc)),
                     "sd_over_repeats": float(np.std(inc, ddof=1)), "baseline_strict_nll": base / n, "n_rows": n,
                     "seed": SEED, "repeats": REPS})


def check(name, k, P, d):
    stored = np.load(d / "proba.npy")
    dev = float(np.abs(P - stored).max())
    if dev > 1e-6:
        raise RuntimeError(f"{name} fold {k}: re-loaded/re-fitted model does not reproduce the stored predictions ({dev:.2e})")
    log(f"  {name} fold {k}: reproduction max |dp| = {dev:.2e}")
    return dev


def part_neural(canon, feats, rows, repro):
    import torch
    from src.spatial_experiment8.models import SpatialPreprocessor
    from src.unified_spatial_experiment9 import models_neural as NN
    torch.set_num_threads(2)
    fc = R.feature_configurations(R.load_config())[CONFIG]
    cols = fc.spatial_columns
    H = canon.history_ids(fc.window)
    S = feats[cols].to_numpy(np.float64)
    for kind in ("MLP", "LSTM"):
        def predictors(k, kind=kind):
            d = C.ckpt_dir("primary", kind, CONFIG, k)
            meta = json.loads((d / "meta.json").read_text())
            f = next(g for g in canon.inputs.folds if g.fold_id == k)
            tr = np.isin(canon.match, list(f.train_match_ids))
            pre = SpatialPreprocessor(cols).fit(S[tr])
            m = NN.build(kind, fc.window, meta["d_spatial_input"], meta["candidate"], 0)
            m.load_state_dict(torch.load(io.BytesIO((d / "model.pt").read_bytes()), weights_only=True))

            def f_(Hv, Sv):
                return NN.predict_proba(m, NN.model_inputs(kind, Hv), torch.from_numpy(pre.transform(Sv).astype(np.float32)))
            va = canon.fold == k
            repro.append({"variant": kind, "fold": k, "max_abs_dp": check(kind, k, f_(H[va], S[va]), d)})
            return f_
        run(kind, predictors, canon, H, S, cols, rows)


def part_count(canon, feats, rows, repro, variants):
    from src.spatial_experiment8.models import history_onehot
    from src.unified_spatial_experiment9 import models_rf as RFm
    from src.unified_spatial_experiment9.models_count import HybridNB, logsumexp_normalise
    cfg = R.load_config()
    fc = R.feature_configurations(cfg)[CONFIG]
    cols = fc.spatial_columns
    H = canon.history_ids(fc.window)
    S = feats[cols].to_numpy(np.float64)
    y = canon.y
    folds = {g.fold_id: g for g in canon.inputs.folds}
    if "HNB-hist-T" in variants:
        hc = cfg["families"]["HNB"]

        def predictors(k):
            d = C.ckpt_dir("primary", "HNB-hist-T", CONFIG, k)
            meta = json.loads((d / "meta.json").read_text())
            tr = np.isin(canon.match, list(folds[k].train_match_ids))
            m = HybridNB(meta["selected_alpha"], cols, "hist", hc["n_bins"], hc["count_cap"]).fit(H[tr], S[tr], y[tr])
            T = float(meta["temperature"])

            def f_(Hv, Sv):
                return logsumexp_normalise(m.joint_log(Hv, Sv) / T)
            va = canon.fold == k
            repro.append({"variant": "HNB-hist-T", "fold": k, "max_abs_dp": check("HNB-hist-T", k, f_(H[va], S[va]), d)})
            return f_
        run("HNB-hist-T", predictors, canon, H, S, cols, rows)
    if "RF-mix" in variants:
        rc = cfg["families"]["RF"]

        def predictors(k):
            d = C.ckpt_dir("primary", "RF-mix", CONFIG, k)
            meta = json.loads((d / "meta.json").read_text())
            tr = np.isin(canon.match, list(folds[k].train_match_ids))
            va = canon.fold == k
            X = RFm.rf_design(history_onehot(H), S)
            res = RFm.fit_predict_forest(X[tr], y[tr], X[va], meta["candidate"], meta["seeds"], int(rc["n_jobs"]),
                                         log=log, keep_models=True)
            pi, lam = np.asarray(meta["class_prior_pi"]), float(meta["selected_lambda"])
            forests = res["forests"]

            def f_(Hv, Sv):
                Xv = RFm.rf_design(history_onehot(Hv), Sv)
                p = RFm.forest_sum_proba(forests, Xv)             # exactly as fit_predict_forest
                return RFm.mix(p, pi, lam)
            repro.append({"variant": "RF-mix", "fold": k, "max_abs_dp": check("RF-mix", k, f_(H[va], S[va]), d)})
            return f_
        run("RF-mix", predictors, canon, H, S, cols, rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["neural", "count"])
    ap.add_argument("--variants", nargs="+", default=["HNB-hist-T", "RF-mix"])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    canon, feats = C.load_inputs()
    rows, repro = [], []
    if a.part == "neural":
        part_neural(canon, feats, rows, repro)
    else:
        part_count(canon, feats, rows, repro, a.variants)
    tag = a.part if a.part == "neural" else "_".join(v.replace("-", "") for v in a.variants)
    pd.DataFrame(rows).to_csv(OUT / f"permutation_importance_{tag}.csv", index=False)
    pd.DataFrame(repro).to_csv(OUT / f"reproduction_check_{tag}.csv", index=False)
    log(f"wrote {OUT}/permutation_importance_{tag}.csv")


if __name__ == "__main__":
    main()
