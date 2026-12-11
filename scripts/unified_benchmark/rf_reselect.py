"""Diagnostic RF variant: candidate RE-SELECTED under an a-priori fixed uniform mixture.

Finding that motivates it: under the primary rule (pooled STRICT inner log loss) every forest that
produces a single zero true-class probability in an inner fold scores +inf, so deep forests
(which isolate rare contexts and therefore produce zeros) can never be selected; on H1 only the
depth-8 candidate is finite.

Variant "reselect_mix1e-6": p' = (1 - lam) p + lam / K with lam = 1e-6 FIXED A PRIORI (the
smallest value of the remedy grid; no tuning), applied to every candidate; the candidate with
the smallest pooled inner log loss of p' is selected (inner folds only, stored inner true-class
probabilities of all 8 candidates); it is refitted on the outer-training matches with the
experiment-7 seed convention derive_seed(base, k, 0, ci, 0) and its mixed probabilities are
scored once on the outer fold. If the re-selected candidate equals the primary one, the stored
primary OOF prediction is reused.
Output: data/interim/unified_benchmark_audit/predictions/RF_<H>__reselect_mix1e-6.parquet and
tables/rf_reselection.csv.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.sequence_models import random_forest_h5_experiment as rf_mod  # noqa: E402
from src.sequence_models.event_history import aggregate_cells, encode  # noqa: E402
from src.sequence_models.mlp_h5_experiment import derive_seed  # noqa: E402
from src.unified_benchmark.data import ART_DIR, OUT_DIR, load_inputs  # noqa: E402
from src.unified_benchmark.registry import K  # noqa: E402

LAM = 1e-6
EXP7 = ROOT / "data/interim/random_forest_h5_experiment7"
CK = ART_DIR / "rf_reselect"


def inner_and_primary(feat, k, cands):
    names = [c["name"] for c in cands]
    if feat == "H5":
        ch = pd.read_csv(ROOT / "results/random_forest_h5_experiment7_actions15_360current_v1_2026-11-26/hyperparameter_choices.csv")
        prim = int(ch.loc[ch.fold_id == k, "candidate_index"].iloc[0])
        inner = {(n, h): np.load(EXP7 / f"checkpoints/fold{k}/f{k}_inner{h}_{n}_r0.done.npz", allow_pickle=True)["p_true"]
                 for n in names for h in range(5) if h != k}
        proba = np.load(EXP7 / f"checkpoints/fold{k}/f{k}_outer_{names[prim]}_r0.done.npz", allow_pickle=True)["proba"]
    else:
        r = json.loads((ART_DIR / f"training/RF_{feat}/fold{k}.json").read_text())
        prim = int(r["selected_index"])
        z = np.load(ART_DIR / f"training/RF_{feat}/fold{k}.npz")
        inner = {(n, h): z[f"inner_ptrue__{n}__{h}"] for n in names for h in range(5) if h != k}
        proba = z["proba"][0]
    return prim, inner, proba


def main(features) -> None:
    rf = yaml.safe_load((ROOT / "configs/random_forest_h5_experiment7_v1.yaml").read_text())
    cands, shared, base = rf["random_forest"]["candidates"], rf["random_forest"]["shared"], int(rf["training"]["seed"])
    n_jobs = int(os.environ.get("UB_THREADS", "4"))
    inp = load_inputs()
    y, mid = inp.rows.y, inp.rows.match_id
    CK.mkdir(parents=True, exist_ok=True)
    recs = []
    for feat in features:
        ids = inp.ids(feat)
        P = np.full((len(y), K), np.nan)
        for k in range(5):
            f = next(g for g in inp.folds if g.fold_id == k)
            va, tr = np.isin(mid, f.validation_match_ids), np.isin(mid, f.train_match_ids)
            prim, inner, proba = inner_and_primary(feat, k, cands)
            scores = {}
            for ci, c in enumerate(cands):
                ll = n = 0
                strict_inf = False
                for h in range(5):
                    if h == k:
                        continue
                    pt = inner[(c["name"], h)]
                    strict_inf |= bool((pt == 0).any())
                    ll += float(-np.log((1 - LAM) * pt + LAM / K).sum())
                    n += len(pt)
                scores[ci] = (ll / n, strict_inf)
            best = min(scores, key=lambda ci: (round(scores[ci][0], 12), ci))
            path = CK / f"{feat}_fold{k}.npz"
            t0 = time.perf_counter()
            if best == prim:
                p = proba
                how = "primary candidate (stored prediction reused)"
            elif path.exists():
                p = np.load(path)["proba"]
                how = "refit (checkpoint)"
            else:
                forest = rf_mod.make_forest(cands[best], shared, derive_seed(base, k, 0, best, 0), n_jobs)
                forest.fit(np.ascontiguousarray(encode(ids[tr])[0], dtype=np.float32), y[tr])
                cells, _, _, inv = aggregate_cells(ids[va])
                p = rf_mod.canonical_proba(forest, np.ascontiguousarray(encode(cells)[0], dtype=np.float32))[inv]
                np.savez_compressed(path, proba=p)
                how = "refit"
                del forest
            P[va] = (1 - LAM) * p + LAM / K
            recs.append({"feature": feat, "fold_id": k, "primary_candidate": cands[prim]["name"], "reselected_candidate": cands[best]["name"],
                         "how": how, "seconds": round(time.perf_counter() - t0, 1),
                         **{f"inner_mixed_ll_{c['name']}": scores[ci][0] for ci, c in enumerate(cands)},
                         **{f"inner_strict_inf_{c['name']}": scores[ci][1] for ci, c in enumerate(cands)}})
            print(time.strftime("%H:%M:%S"), feat, k, cands[prim]["name"], "->", cands[best]["name"], how, flush=True)
        assert not np.isnan(P).any()
        df = pd.DataFrame({"event_id": inp.rows.event_id, "match_id": mid, "fold_id": inp.fold_of_row, "y": y})
        for j in range(K):
            df[f"p{j}"] = P[:, j]
        df.to_parquet(ART_DIR / f"predictions/RF_{feat}__reselect_mix1e-6.parquet", index=False)
    old = OUT_DIR / "tables/rf_reselection.csv"
    d = pd.DataFrame(recs)
    if old.exists():
        prev = pd.read_csv(old)
        d = pd.concat([prev[~prev.feature.isin(features)], d])
    d.sort_values(["feature", "fold_id"]).to_csv(old, index=False)


if __name__ == "__main__":
    main(sys.argv[1:] or ["H1", "H2", "H5"])
