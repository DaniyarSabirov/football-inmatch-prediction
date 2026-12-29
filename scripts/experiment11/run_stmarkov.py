"""Experiment 11 coverage completion: spatio-temporal back-off Markov chain (ST-MARKOV), registered in
configs/experiment11_pilot_v1.yaml (count_completion). Reuses experiment 9's SpatialMarkov, inner_splits and
select_by_inner_cv and experiment 10's T-MARKOV state unchanged; the only new element is the product state.
Writes data/interim/experiment11/pilot/ST-MARKOV/H<w>_S-DISC-ZP_T-DISC/fold<k>/.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    from src.temporal_experiment10 import data as D
    from src.unified_spatial_experiment9.models_count import DISCRETE_LEVELS, SpatialMarkov, discrete_state
    w9 = importlib.import_module("scripts.unified_spatial_experiment9.run_worker")
    w10 = importlib.import_module("scripts.temporal_experiment10.run_worker")
    cfg9 = yaml.safe_load((ROOT / "configs/unified_spatial_benchmark_experiment9_v1.yaml").read_text())
    mc = cfg9["families"]["SMARKOV"]
    canon, feats = D.load_all()
    temp = D.load_temporal_table(canon.manifest)
    folds = canon.inputs.folds
    y = canon.y
    qs = discrete_state("S-DISC-ZP", feats)
    Ls = DISCRETE_LEVELS["S-DISC-ZP"]
    for w in (1, 2, 5):
        qt, Lt, qname = w10.tmarkov_state(w, temp)
        q, L = qs * Lt + qt, Ls * Lt
        H = canon.history_ids(w)
        for f in folds:
            d = ROOT / f"data/interim/experiment11/pilot/ST-MARKOV/H{w}_S-DISC-ZP_T-DISC/fold{f.fold_id}"
            if (d / "meta.json").exists():
                continue
            t0 = time.perf_counter()
            va = canon.fold == f.fold_id
            tr = np.isin(canon.match, list(f.train_match_ids))

            def fp(alpha, a, b):
                return SpatialMarkov(alpha, mc["min_context_count"], L).fit(H[a], q[a], y[a]).predict_proba(H[b], q[b])
            best, scores = w9.select_by_inner_cv(fp, list(mc["alpha_grid"]), w9.inner_splits(canon, f, folds), y)
            m = SpatialMarkov(best, mc["min_context_count"], L).fit(H[tr], q[tr], y[tr])
            p = m.predict_proba(H[va], q[va])
            lv = m.level_used
            meta = {"experiment": "experiment11_pilot_v1", "family": "ST-MARKOV", "configuration": f"H{w}+S-DISC-ZP+T-DISC",
                    "fold": f.fold_id, "selected_alpha": best, "inner_pooled_log_loss": {str(k): v for k, v in scores.items()},
                    "n_states": L, "temporal_state": qname, "spatial_state": "S-DISC-ZP",
                    "n_states_observed_train": int(len(np.unique(q[tr]))),
                    "share_rows_by_level": {int(j): float((lv == j).mean()) for j in np.unique(lv)},
                    "seconds": time.perf_counter() - t0, "complete": True,
                    "proba_sha256": hashlib.sha256(np.ascontiguousarray(p).tobytes()).hexdigest()}
            tmp = d.with_name(d.name + ".tmp")
            tmp.mkdir(parents=True, exist_ok=True)
            np.save(tmp / "proba.npy", p)
            np.save(tmp / "row_id.npy", np.flatnonzero(va))
            (tmp / "meta.json").write_text(json.dumps(meta, indent=1))
            os.replace(tmp, d)
            print(f"ST-MARKOV H{w} fold {f.fold_id}: alpha {best}, {meta['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()
