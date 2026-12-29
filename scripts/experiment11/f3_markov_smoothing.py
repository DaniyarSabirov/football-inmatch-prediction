"""Experiment 11, F3: improved smoothing / back-off for the count-based chains (MARKOV, SMARKOV [S-DISC-ZP],
T-MARKOV [T-DISC], ST-MARKOV [S-DISC-ZP x T-DISC]) on H1, H2, H5.

Estimators (src/experiment11/markov_smoothing.py) and grids:
  hd    interpolated hierarchical Dirichlet, beta in {0.5, 1, 2, 5, 10, 20, 50, 100, 200}
  ad    interpolated absolute discounting, d in {0.1, 0.3, 0.5, 0.7, 0.9}
  hard  the historical hard back-off (MarkovBackoff / SpatialMarkov), alpha in {0.1, 0.3} (the stored cells selected 0.1-0.3)
        x n_min in {1, 5, 20, 50, 200}  (the stored cells used n_min = 20 fixed)
Selection: for each outer fold, the pooled strict NLL over the 4 leave-one-inner-fold-out splits of the training
folds (experiment 9's inner_splits / select_by_inner_cv, ties -> first grid value). Refit on all outer-training
rows, predict the outer fold. Outputs (float32, compressed):
  data/interim/experiment11/f3_markov/<family>/<method>/H<w>/fold<k>.npz  (proba, row_id) + meta json.
"""
from __future__ import annotations

import importlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "data/interim/experiment11/f3_markov"
GRID = {"hd": [0.5, 1, 2, 5, 10, 20, 50, 100, 200], "ad": [0.1, 0.3, 0.5, 0.7, 0.9],
        "hard": [(a, n) for a in (0.1, 0.3) for n in (1, 5, 20, 50, 200)]}


GRID_EXT = {"hd": GRID["hd"] + [500, 1000, 2000, 5000], "ad": GRID["ad"] + [0.95, 0.99],
            "hard": GRID["hard"] + [(a, n) for a in (0.1, 0.3) for n in (500, 1000, 2000)]}


def edge_cells():
    """(family, method, window) whose main-pass inner selection hit a grid edge in at least one fold."""
    out = set()
    for p in OUT.glob("*/*/H*/fold*.json"):
        m = json.loads(p.read_text())
        if m["method"] in GRID and m["at_grid_edge"]:
            out.add((m["family"], m["method"], m["window"]))
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--extend", action="store_true",
                    help="edge-extension pass (amendment 2026-12-28): re-select with the extended grid, only for the cells "
                         "whose main-pass inner selection hit a grid edge; stored as method '<m>_ext'")
    args = ap.parse_args()
    todo = edge_cells() if args.extend else None
    from src.experiment11.markov_smoothing import InterpolatedChain
    from src.temporal_experiment10 import data as D
    from src.unified_benchmark.fast_models import MarkovBackoff
    from src.unified_spatial_experiment9.models_count import DISCRETE_LEVELS, SpatialMarkov, discrete_state
    w9 = importlib.import_module("scripts.unified_spatial_experiment9.run_worker")
    w10 = importlib.import_module("scripts.temporal_experiment10.run_worker")
    canon, feats = D.load_all()
    temp = D.load_temporal_table(canon.manifest)
    folds = canon.inputs.folds
    y = canon.y
    qs = discrete_state("S-DISC-ZP", feats)
    for fam in ("MARKOV", "SMARKOV", "T-MARKOV", "ST-MARKOV"):
        for w in (1, 2, 5):
            H = canon.history_ids(w)
            if fam == "MARKOV":
                q, L = None, 1
            elif fam == "SMARKOV":
                q, L = qs, DISCRETE_LEVELS["S-DISC-ZP"]
            else:
                qt, Lt, _ = w10.tmarkov_state(w, temp)
                q, L = (qt, Lt) if fam == "T-MARKOV" else (qs * Lt + qt, DISCRETE_LEVELS["S-DISC-ZP"] * Lt)
            for method0 in ("hd", "ad", "hard"):
                if args.extend and (fam, method0, w) not in todo:
                    continue
                method = method0
                grid = GRID_EXT[method0] if args.extend else GRID[method0]
                tag = method0 + ("_ext" if args.extend else "")

                cache = {}

                def fit(param, a):
                    if method != "hard":                           # counts are parameter-free: fit once per split
                        key = (int(np.flatnonzero(a)[0]), int(a.sum()))
                        if key not in cache:
                            cache.clear()
                            cache[key] = InterpolatedChain(method, param, L).fit(H[a], None if q is None else q[a], y[a])
                        m = cache[key]
                        m.param = float(param)
                        return m
                    if method == "hard":
                        al, nm = param
                        if q is None:
                            return MarkovBackoff(al, nm, True).fit(H[a], y[a])
                        return SpatialMarkov(al, nm, L).fit(H[a], q[a], y[a])
                    return InterpolatedChain(method, param, L).fit(H[a], None if q is None else q[a], y[a])

                def pred(m, b):
                    if method == "hard" and q is None:
                        return m.predict_proba(H[b])
                    return m.predict_proba(H[b], None if q is None else q[b])

                for f in folds:
                    d = OUT / fam / tag / f"H{w}"
                    if (d / f"fold{f.fold_id}.json").exists():
                        continue
                    if shutil.disk_usage(ROOT).free / 2 ** 30 < 4.0:
                        raise SystemExit("free disk < 4 GiB: stopping (blocker)")
                    t0 = time.perf_counter()
                    splits = w9.inner_splits(canon, f, folds)
                    best, scores = w9.select_by_inner_cv(lambda g, a, b: pred(fit(g, a), b), grid, splits, y)
                    tr = np.isin(canon.match, list(f.train_match_ids))
                    va = canon.fold == f.fold_id
                    p = pred(fit(best, tr), va)
                    if not np.isfinite(p).all() or (p <= 0).any() or np.abs(p.sum(1) - 1).max() > 1e-9:
                        raise RuntimeError(f"{fam} {method} H{w}: invalid probabilities")
                    d.mkdir(parents=True, exist_ok=True)
                    from src.experiment11.storage import safe_proba_array
                    arr, why = safe_proba_array(p)                 # float32 only if no underflow (errata X3, X8)
                    np.savez_compressed(d / f"fold{f.fold_id}.npz", proba=arr, row_id=np.flatnonzero(va))
                    yv = y[va]
                    meta = {"family": fam, "method": tag, "window": w, "grid": [str(x) for x in grid], "fold": f.fold_id, "n_states": L,
                            "selected": best, "inner_pooled_strict_nll": {str(k): v for k, v in scores.items()},
                            "at_grid_edge": best in (grid[0], grid[-1]),
                            "outer_strict_nll_float64": float(-np.log(p[np.arange(len(yv)), yv]).mean()),
                            "seconds": time.perf_counter() - t0}
                    (d / f"fold{f.fold_id}.json").write_text(json.dumps(meta, indent=1))
                    print(f"{fam:9s} {tag:8s} H{w} fold {f.fold_id}: best {best} outer NLL {meta['outer_strict_nll_float64']:.5f} "
                          f"({meta['seconds']:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
