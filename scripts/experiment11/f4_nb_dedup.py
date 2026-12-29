"""Experiment 11, F4: naive-Bayes de-duplication / evidence-weighting ablation (tests hypothesis H7 causally).

Base cell: HNB-hist | H5 + S-GEO (experiment 9; stored), HNB-gauss for V1-V3 as a sensitivity. Protocol of every
variant = experiment 9's `fold_hnb` (alpha by nested inner CV on the pooled strict NLL, temperature T fitted on the
inner OOF scores of the selected alpha; unchanged code), only the spatial column set changes:
  V1 dedup-exact   S-GEO minus the two exact affine duplicates (actor_distance_to_goal_line = 105 - actor_x;
                   actor_distance_to_touchline = 34 - |y - 34|)                                     38 columns
  V2 dedup-95      V1 minus one member of every pair with |r| > 0.95 in the experiment-11 audit
                   (actor_distance_to_goal, visible_opponent_centroid_x, actor_pitch_third)          35 columns
  V3 decor-80      greedy, in registry order: keep a column only if |Pearson r| <= 0.8 with every kept
                   column; correlations from the OUTER-TRAINING rows of the fold (training-only selection)
V4 block-tempered (new): z = log pi + sum_hist + eta * sum_spatial, with sum_spatial = z(HNB with S) - z(NB) at the
   SAME alpha (the stored cell's selected alpha of that fold); eta chosen by nested inner CV over
   {1, 0.5, 0.3, 0.2, 0.15, 0.1, 0.05}, then T fitted on the inner OOF scores.
NB-eta (history only): z = log pi + eta * sum_hist on NB | H5 (alpha = the unified NB selection of the fold), eta by
   nested inner CV over {1, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2}.
Output: data/interim/experiment11/f4_nb/<variant>/H5_S-GEO/fold<k>/{proba.npy (float32), row_id.npy, meta.json}.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/interim/experiment11/f4_nb"
EXACT = ["actor_distance_to_goal_line", "actor_distance_to_touchline"]
NEAR95 = ["actor_distance_to_goal", "visible_opponent_centroid_x", "actor_pitch_third"]
ETA_S = [1.0, 0.5, 0.3, 0.2, 0.15, 0.1, 0.05]
# edge extension (amendment 2026-12-28 ~23:05, triggered by inner selections at the lower edge 0.05): variant V4ext
ETA_S_EXT = ETA_S + [0.03, 0.02, 0.01, 0.005]
ETA_H_EXT = None
ETA_H = [1.0, 0.8, 0.6, 0.5, 0.4, 0.3, 0.2]


@dataclass
class FC:
    name: str
    window: int
    spatial_columns: list = field(default_factory=list)


STORAGE = {"prefer": "float32"}        # set by --storage; decision log #23 / errata X3


def save(variant, k, p, rid, meta):
    from src.experiment11.storage import safe_proba_array
    d = OUT / variant / meta.get("cell", "H5_S-GEO") / f"fold{k}"
    tmp = d.with_name(d.name + ".tmp")
    tmp.mkdir(parents=True, exist_ok=True)
    arr, why = safe_proba_array(p, STORAGE["prefer"])     # float32 only if nothing underflows (errata X3, X8)
    meta = {**meta, "storage": why}
    np.save(tmp / "proba.npy", arr)
    np.save(tmp / "row_id.npy", rid)
    (tmp / "meta.json").write_text(json.dumps(meta, indent=1, default=float))
    os.replace(tmp, d)


def lse(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(z, y):
    z = z - z.max(1, keepdims=True)
    return float(-(z[np.arange(len(y)), y] - np.log(np.exp(z).sum(1))).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", nargs="+", default=["V1", "V2", "V3", "V4", "NB-eta"])
    ap.add_argument("--out", default=None, help="output root under data/interim/experiment11 (default f4_nb)")
    ap.add_argument("--storage", default="float32", choices=["float32", "float64"],
                    help="preferred dtype; float32 is used only if no value underflows (src/experiment11/storage.py)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = ROOT / "data/interim/experiment11" / args.out
    STORAGE["prefer"] = args.storage
    from src.spatial_experiment8.registry import columns_of
    from src.temporal_experiment10 import data as D
    from src.unified_spatial_experiment9.models_count import HybridNB
    w9 = importlib.import_module("scripts.unified_spatial_experiment9.run_worker")
    cfg9 = yaml.safe_load((ROOT / "configs/unified_spatial_benchmark_experiment9_v1.yaml").read_text())
    hc = cfg9["families"]["HNB"]
    canon, feats = D.load_all()
    folds = canon.inputs.folds
    y = canon.y
    sgeo = columns_of(["S-GEO"])
    H5 = canon.history_ids(5)
    S_all = feats[sgeo].to_numpy(np.float64)
    for variant in args.variants:
        for f in folds:
            k = f.fold_id
            cell = "H5" if variant == "NB-eta" else "H5_S-GEO"
            if (OUT / variant / cell / f"fold{k}" / "meta.json").exists() or \
                    (variant in ("V1", "V2", "V3") and (OUT / f"{variant}-hist" / cell / f"fold{k}" / "meta.json").exists()):
                continue
            if shutil.disk_usage(ROOT).free / 2 ** 30 < 4.0:
                raise SystemExit("free disk < 4 GiB: stopping (blocker)")
            t0 = time.perf_counter()
            tr = np.isin(canon.match, list(f.train_match_ids))
            va = canon.fold == k
            rid = np.flatnonzero(va)
            if variant in ("V1", "V2", "V3"):
                cols = [c for c in sgeo if c not in EXACT]
                if variant in ("V2", "V3"):
                    cols = [c for c in cols if c not in NEAR95]
                if variant == "V3":
                    num = feats.loc[tr, cols].astype(float)
                    R = num.corr().abs().to_numpy()
                    keep = []
                    for i, c in enumerate(cols):
                        if all(not (R[i, cols.index(kc)] > 0.8) for kc in keep):
                            keep.append(c)
                    cols = keep
                res = w9.fold_hnb(canon, feats, FC("H5+S-GEO", 5, cols), f, folds, cfg9, tr, va)
                for vname, (p, meta, _) in res.items():
                    tag = vname.replace("HNB-", "")                       # hist, hist-T, gauss, gauss-T
                    save(f"{variant}-{tag}", k, p, rid, {**meta, "variant": variant, "model": vname, "fold": k,
                                                          "n_spatial_columns": len(cols), "columns": cols,
                                                          "outer_strict_nll_float64": float(-np.log(np.maximum(p[np.arange(len(rid)), y[rid]], 0)).mean()),
                                                          "seconds": time.perf_counter() - t0})
                print(f"{variant} fold {k}: {len(cols)} columns, {time.perf_counter() - t0:.0f}s", flush=True)
                continue
            splits = w9.inner_splits(canon, f, folds)
            if variant == "NB-joint":
                # consolidation (2026-12-29, exploratory): history AND spatial exponents chosen jointly by nested
                # inner CV, z = log pi + eta_H * sum_hist + eta_S * sum_spatial, then T (resolves the F8 #1 question)
                alpha = float(json.loads((ROOT / f"data/interim/unified_spatial_experiment9/checkpoints/primary/HNB-hist/H5_S-GEO/fold{k}/meta.json").read_text())["selected_alpha"])

                def parts3(a, b):
                    zf = HybridNB(alpha, sgeo, "hist", hc["n_bins"], hc["count_cap"]).fit(H5[a], S_all[a], y[a]).joint_log(H5[b], S_all[b])
                    zh = HybridNB(alpha, [], "hist", hc["n_bins"], hc["count_cap"]).fit(H5[a], np.zeros((int(a.sum()), 0)), y[a]).joint_log(H5[b], np.zeros((int(b.sum()), 0)))
                    lp = np.log(np.bincount(y[a], minlength=15) / a.sum())
                    return np.tile(lp, (len(zh), 1)), zh - lp, zf - zh
                grid2 = [(eh, es) for eh in ETA_H for es in ETA_S_EXT]
                inner = [(parts3(a, b), y[b]) for a, b, _ in splits]
                ntot = sum(len(yy) for _, yy in inner)
                scores = {g2: sum(nll(z0 + g2[0] * z1 + g2[1] * z2, yy) * len(yy) for (z0, z1, z2), yy in inner) / ntot for g2 in grid2}
                eh, es = min(grid2, key=lambda g2: (round(scores[g2], 12), grid2.index(g2)))
                zin = np.concatenate([z0 + eh * z1 + es * z2 for (z0, z1, z2), _ in inner])
                yin = np.concatenate([yy for _, yy in inner])
                T, _ = w9.fit_temperature(zin, yin)
                z0, z1, z2 = parts3(tr, va)
                z = z0 + eh * z1 + es * z2
                for tag, p in (("", lse(z)), ("-T", lse(z / T))):
                    save("NB-joint" + tag, k, p, rid, {"variant": "NB-joint" + tag, "fold": k, "alpha": alpha, "eta_history": eh,
                                                       "eta_spatial": es, "temperature": T if tag else None, "cell": "H5_S-GEO",
                                                       "edge": {"eta_history": eh in (ETA_H[0], ETA_H[-1]), "eta_spatial": es in (ETA_S_EXT[0], ETA_S_EXT[-1])},
                                                       "outer_strict_nll_float64": float(-np.log(p[np.arange(len(rid)), y[rid]]).mean()),
                                                       "seconds": time.perf_counter() - t0})
                print(f"NB-joint fold {k}: alpha {alpha} eta_H {eh} eta_S {es} T {T:.3f} ({time.perf_counter() - t0:.0f}s)", flush=True)
                continue
            if variant in ("V4", "V4ext"):
                alpha = float(json.loads((ROOT / f"data/interim/unified_spatial_experiment9/checkpoints/primary/HNB-hist/H5_S-GEO/fold{k}/meta.json").read_text())["selected_alpha"])

                def parts(a, b):
                    zf = HybridNB(alpha, sgeo, "hist", hc["n_bins"], hc["count_cap"]).fit(H5[a], S_all[a], y[a]).joint_log(H5[b], S_all[b])
                    zh = HybridNB(alpha, [], "hist", hc["n_bins"], hc["count_cap"]).fit(H5[a], np.zeros((int(a.sum()), 0)), y[a]).joint_log(H5[b], np.zeros((int(b.sum()), 0)))
                    return zh, zf - zh
                grid = ETA_S_EXT if variant == "V4ext" else ETA_S
            else:
                alpha = float(pd.read_csv(ROOT / "results/unified_benchmark_audit_2026-12-07/tables/selection/NB_H5.csv").set_index("fold_id").at[k, "chosen"])

                def parts(a, b):
                    zh = HybridNB(alpha, [], "hist", hc["n_bins"], hc["count_cap"]).fit(H5[a], np.zeros((int(a.sum()), 0)), y[a]).joint_log(H5[b], np.zeros((int(b.sum()), 0)))
                    lp = np.log(np.bincount(y[a], minlength=15) / a.sum())
                    return np.tile(lp, (len(zh), 1)), zh - lp
                grid = ETA_H
            inner = [(parts(a, b), y[b]) for a, b, _ in splits]
            scores = {e: sum(nll(z0 + e * z1, yy) * len(yy) for (z0, z1), yy in inner) / sum(len(yy) for _, yy in inner) for e in grid}
            eta = min(grid, key=lambda e: (round(scores[e], 12), grid.index(e)))
            zin = np.concatenate([z0 + eta * z1 for (z0, z1), _ in inner])
            yin = np.concatenate([yy for _, yy in inner])
            T, _ = w9.fit_temperature(zin, yin)
            z0, z1 = parts(tr, va)
            z = z0 + eta * z1
            for tag, p in (("", lse(z)), ("-T", lse(z / T))):
                save(variant + tag, k, p, rid, {"variant": variant + tag, "fold": k, "alpha": alpha, "eta": eta, "temperature": T if tag else None,
                                                "inner_pooled_strict_nll_by_eta": {str(e): s for e, s in scores.items()},
                                                "cell": cell, "outer_strict_nll_float64": float(-np.log(p[np.arange(len(rid)), y[rid]]).mean()),
                                                "seconds": time.perf_counter() - t0})
            print(f"{variant} fold {k}: alpha {alpha} eta {eta} T {T:.3f} ({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
