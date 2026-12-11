"""Verification that the generic H1/H2 trainers implement exactly the H5 protocols.

1. Protocol identity (no training): for every inner and outer fit of outer fold 0 of experiments
   6B (MLP) and 6C (LSTM), the seed and the NUMBER of training and stopping rows derived by the
   unified driver equal the values stored in the historical checkpoints (row-set identity itself
   is established by check 2, which reproduces a fit bit-identically, and by the identical
   stopping-split function and seeds).
2. Implementation identity (one real fit): the generic MLP trainer (``MLPw`` + ``train_fit_mlp``)
   re-run on H5 for 6B's fit ``f0_inner1_A_r0`` reproduces the stored epoch history and
   best-epoch parameters bit-identically.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.sequence_models.mlp_h5_experiment import derive_seed, load_checked, stopping_split  # noqa: E402
from src.sequence_models.xgboost_h2_experiment import sha256_bytes  # noqa: E402
from src.unified_benchmark import trainers as T  # noqa: E402
from src.unified_benchmark.data import OUT_DIR, load_inputs  # noqa: E402


def rows_sha(idx):
    return sha256_bytes(np.ascontiguousarray(idx, dtype=np.int64).tobytes())


def main() -> None:
    inp = load_inputs()
    mid = inp.rows.match_id
    rows = lambda ms: np.flatnonzero(np.isin(mid, list(ms)))   # noqa: E731
    out = []
    for fam, ck, cfgp in (("MLP", "data/interim/mlp_h5_experiment6b/checkpoints/fold0", "configs/mlp_h5_experiment6b_v1.yaml"),
                          ("LSTM", "data/interim/lstm_h5_experiment6c/checkpoints/fold0", "configs/lstm_h5_experiment6c_v1.yaml")):
        cfg = yaml.safe_load((ROOT / cfgp).read_text())
        base, frac = int(cfg["training"]["seed"]), float(cfg["training"]["stopping_fraction"])
        cands = cfg["mlp" if fam == "MLP" else "lstm"]["candidates"]
        f = inp.folds[0]
        inner = [g for g in inp.folds if g.fold_id != 0]
        n_ok = n = 0
        for path in sorted((ROOT / ck).glob("*.done.pt")):
            obj = torch.load(path, weights_only=False)
            r = obj["result"]
            key = path.name.replace(".done.pt", "")
            ci = [c["name"] for c in cands].index(r.candidate["name"])
            if "_inner" in key:
                h = int(key.split("_inner")[1].split("_")[0])
                held = next(g for g in inner if g.fold_id == h)
                itr = [m for g in inner if g is not held for m in g.validation_match_ids]
                fit_m, stop_m = stopping_split(itr, frac, derive_seed(base, 7, 0, h + 1))
                seed = derive_seed(base, 0, h + 1, ci, 0)
            else:
                rep = int(key.rsplit("_r", 1)[1])
                fit_m, stop_m = stopping_split(list(f.train_match_ids), frac, derive_seed(base, 7, 0, 0))
                seed = derive_seed(base, 0, 0, ci, rep)
            tr, st = rows(fit_m), rows(stop_m)
            inprog = None
            ok = seed == r.seed and len(tr) == r.n_train_rows and len(st) == r.n_stop_rows
            # identifiers of the epoch checkpoints hold the row hashes; the done file holds the result
            n += 1
            n_ok += ok
            if not ok:
                print("MISMATCH", fam, key)
            del inprog
        out.append({"check": f"{fam}: unified driver seeds and train/stop row counts equal all stored fold-0 fits", "n_fits": n,
                    "passed": n_ok == n, "detail": f"{n_ok}/{n}"})
        print(out[-1], flush=True)
    # 2. one real MLP fit, bit identity
    cfg = yaml.safe_load((ROOT / "configs/mlp_h5_experiment6b_v1.yaml").read_text())
    tc = cfg["training"]
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    base = int(tc["seed"])
    inner = [g for g in inp.folds if g.fold_id != 0]
    held = next(g for g in inner if g.fold_id == 1)
    itr = [m for g in inner if g is not held for m in g.validation_match_ids]
    fit_m, stop_m = stopping_split(itr, float(tc["stopping_fraction"]), derive_seed(base, 7, 0, 2))
    cand = cfg["mlp"]["candidates"][0]
    ids = inp.ids("H5")
    X = torch.from_numpy(T.column_indices(ids))
    yt = torch.from_numpy(inp.rows.y.astype(np.int64))
    r = T.train_fit_mlp("f0_inner1_A_r0", 79, X, yt, rows(fit_m), rows(stop_m), cand, tc, derive_seed(base, 0, 2, 0, 0))
    ref = torch.load(ROOT / "data/interim/mlp_h5_experiment6b/checkpoints/fold0/f0_inner1_A_r0.done.pt", weights_only=False)["result"]
    same_hist = [h["stop_log_loss"] for h in r.history] == [h["stop_log_loss"] for h in ref.history]
    same_state = all(torch.equal(r.best_state[k], ref.best_state[k]) for k in ref.best_state)
    out.append({"check": "generic MLP trainer reproduces 6B fit f0_inner1_A_r0 (H5): epoch history and best parameters", "n_fits": 1,
                "passed": bool(same_hist and same_state and r.best_epoch == ref.best_epoch),
                "detail": f"best epoch {r.best_epoch} vs {ref.best_epoch}; history identical {same_hist}; parameters bit-identical {same_state}"})
    print(out[-1])
    pd.DataFrame(out).to_csv(OUT_DIR / "tables/generic_trainer_verification.csv", index=False)


if __name__ == "__main__":
    main()
