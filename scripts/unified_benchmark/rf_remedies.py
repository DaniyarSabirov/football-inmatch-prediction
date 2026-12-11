r"""E7: Random Forest zero-probability remedies (explicitly documented MODEL VARIANTS).

For window H in {H1, H2, H5} and every outer fold k, with the candidate selected by the primary
(unsmoothed, strict) nested CV:

  R2 uniform mixture      p' = (1 - lam) p + lam / K
  R3 prior mixture        p' = (1 - lam) p + lam * pi_train          (pi = class shares of the fit's training rows)
  R4 leaf Dirichlet       per tree, leaf with bootstrap-weighted class counts c_lk (n_l = sum_k c_lk):
                          q_lk = (c_lk + a pi_k) / (n_l + a),  forest p = mean over trees
  R5 leaf Laplace         R4 with uniform centre and a = K (add one pseudo-count per class), no tuning

lam and a are chosen by the pooled STRICT inner-validation log loss over the 4 inner splits of
the outer-training folds (ties -> smaller value); the outer fold is used once, for prediction.
R2/R3 inner scores need only the stored inner true-class probabilities; R4/R5 need the inner
forests, which are re-grown with the recorded seeds (deterministic). The outer forest of R4/R5 is
the stored primary forest (H5: stored tree arrays) or re-grown with its seed (H1/H2); its
unsmoothed prediction is checked to equal the stored primary OOF prediction.

The unsmoothed primary Random Forest remains the reference; nothing here replaces it.
Output: data/interim/unified_benchmark_audit/rf_remedies/<H>_fold<k>.npz (+ .json), then
predictions/RF_<H>__<variant>.parquet once all folds exist.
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
from src.unified_benchmark import progress as P  # noqa: E402
from src.unified_benchmark.data import ART_DIR, load_inputs  # noqa: E402
from src.unified_benchmark.registry import K  # noqa: E402

TASK = "E7 RF zero-probability remedies"
EXP7 = ROOT / "data/interim/random_forest_h5_experiment7"
OUT = ART_DIR / "rf_remedies"
VARIANTS = ("mix_uniform", "mix_prior", "leaf_dirichlet", "leaf_laplace")


def cfgs():
    ub = yaml.safe_load((ROOT / "configs/unified_benchmark_audit_v1.yaml").read_text())
    rf = yaml.safe_load((ROOT / "configs/random_forest_h5_experiment7_v1.yaml").read_text())
    return ub, rf


def selection(feature: str, k: int, rf_cfg: dict) -> tuple[dict, int, dict, np.ndarray]:
    """(candidate, candidate index, inner true-class probabilities {held: p}, primary OOF proba of fold k)."""
    cands = rf_cfg["random_forest"]["candidates"]
    if feature == "H5":
        ch = pd.read_csv(ROOT / "results/random_forest_h5_experiment7_actions15_360current_v1_2026-11-26/hyperparameter_choices.csv")
        ci = int(ch.loc[ch.fold_id == k, "candidate_index"].iloc[0])
        name = cands[ci]["name"]
        inner = {h: np.load(EXP7 / f"checkpoints/fold{k}/f{k}_inner{h}_{name}_r0.done.npz", allow_pickle=True)["p_true"]
                 for h in range(5) if h != k}
        proba = np.load(EXP7 / f"checkpoints/fold{k}/f{k}_outer_{name}_r0.done.npz", allow_pickle=True)["proba"]
    else:
        rec = json.loads((ART_DIR / f"training/RF_{feature}/fold{k}.json").read_text())
        ci, name = int(rec["selected_index"]), rec["selected"]["name"]
        z = np.load(ART_DIR / f"training/RF_{feature}/fold{k}.npz")
        inner = {h: z[f"inner_ptrue__{name}__{h}"] for h in range(5) if h != k}
        proba = z["proba"][0]
    return cands[ci], ci, inner, proba


def leaf_smoothed(model_or_arrays, X_cells: np.ndarray, centres: dict[str, np.ndarray], alphas: list[float]) -> dict:
    """{(centre, a): (n_cells, K) forest probabilities with per-leaf Dirichlet smoothing}."""
    if isinstance(model_or_arrays, rf_mod.ForestArrays):
        fa = model_or_arrays
        leaves = fa.leaves(X_cells)
        trees = [(fa.value[leaves[:, b]], fa.weighted_n_node_samples[leaves[:, b]]) for b in range(fa.n_trees)]
    else:
        m = model_or_arrays
        leaves = m.apply(X_cells)
        trees = []
        for b, est in enumerate(m.estimators_):
            t = est.tree_
            v = np.zeros((t.node_count, K))
            v[:, m.classes_] = t.value[:, 0, :]
            trees.append((v[leaves[:, b]], t.weighted_n_node_samples[leaves[:, b]]))
    out = {key: np.zeros((len(X_cells), K)) for key in [(c, a) for c in centres for a in alphas]}
    raw = np.zeros((len(X_cells), K))
    for frac, wn in trees:
        if not np.allclose(frac.sum(axis=1), 1.0, atol=1e-9):
            raise RuntimeError("leaf values are not class fractions")
        counts = frac * wn[:, None]
        raw += frac
        for c, pi in centres.items():
            for a in alphas:
                out[(c, a)] += (counts + a * pi) / (wn[:, None] + a)
    n = len(trees)
    return {k: v / n for k, v in out.items()}, raw / n


def run_fold(feature: str, k: int, inp, ub: dict, rf_cfg: dict, n_jobs: int, log) -> None:
    path = OUT / f"{feature}_fold{k}.npz"
    if path.exists():
        log(f"{feature} fold {k}: exists")
        return
    rem = ub["rf_remedies"]
    lams, alphas = rem["mixture_lambda_grid"], rem["leaf_dirichlet_alpha_grid"]
    base = int(rf_cfg["training"]["seed"])
    shared = rf_cfg["random_forest"]["shared"]
    cand, ci, inner_pt, outer_p = selection(feature, k, rf_cfg)
    ids = inp.ids(feature)
    y, mid, folds = inp.rows.y, inp.rows.match_id, inp.folds
    f = next(g for g in folds if g.fold_id == k)
    va = np.isin(mid, f.validation_match_ids)
    tr = np.isin(mid, f.train_match_ids)
    inner = [g for g in folds if g.fold_id != k]
    unif = np.full(K, 1.0 / K)
    # ---- inner scores
    s_mix = {("mix_uniform", l): 0.0 for l in lams} | {("mix_prior", l): 0.0 for l in lams}
    s_leaf = {("leaf_dirichlet", a): 0.0 for a in alphas} | {("leaf_laplace", float(K)): 0.0}
    n_inner, zeros_inner = 0, 0
    for held in inner:
        itr_m = [m for g in inner if g is not held for m in g.validation_match_ids]
        if (set(itr_m) | set(held.validation_match_ids)) & set(f.validation_match_ids):
            raise RuntimeError("leakage")
        itr, hv = np.isin(mid, itr_m), np.isin(mid, held.validation_match_ids)
        pi = np.bincount(y[itr], minlength=K) / itr.sum()
        pt = inner_pt[held.fold_id]
        yh = y[hv]
        zeros_inner += int((pt == 0).sum())
        with np.errstate(divide="ignore"):
            for l in lams:
                s_mix[("mix_uniform", l)] += float(-np.log((1 - l) * pt + l / K).sum())
                s_mix[("mix_prior", l)] += float(-np.log((1 - l) * pt + l * pi[yh]).sum())
        t0 = time.perf_counter()
        model = rf_mod.make_forest(cand, shared, derive_seed(base, k, held.fold_id + 1, ci, 0), n_jobs)
        Xtr = np.ascontiguousarray(encode(ids[itr])[0], dtype=np.float32)
        model.fit(Xtr, y[itr])
        cells, _, _, inv = aggregate_cells(ids[hv])
        Xc = np.ascontiguousarray(encode(cells)[0], dtype=np.float32)
        sm, raw = leaf_smoothed(model, Xc, {"prior": pi, "uniform": unif}, alphas + [float(K)])
        if not np.allclose(raw[inv][np.arange(hv.sum()), yh], pt, rtol=0, atol=1e-12):
            raise RuntimeError(f"{feature} fold {k} inner {held.fold_id}: regrown forest differs from the stored inner fit")
        with np.errstate(divide="ignore"):
            for a in alphas:
                s_leaf[("leaf_dirichlet", a)] += float(-np.log(sm[("prior", a)][inv][np.arange(hv.sum()), yh]).sum())
            s_leaf[("leaf_laplace", float(K))] += float(-np.log(sm[("uniform", float(K))][inv][np.arange(hv.sum()), yh]).sum())
        n_inner += int(hv.sum())
        del model
        log(f"{feature} fold {k} inner {held.fold_id}: regrown forest identical; {time.perf_counter() - t0:.0f}s")
    scores = {**s_mix, **s_leaf}
    chosen = {}
    for v in VARIANTS:
        opts = sorted((key[1], s / n_inner) for key, s in scores.items() if key[0] == v)
        chosen[v] = min(opts, key=lambda t: (round(t[1], 12), t[0]))[0]
    # ---- outer predictions
    pi_o = np.bincount(y[tr], minlength=K) / tr.sum()
    if feature == "H5":
        fa = rf_mod.ForestArrays.from_arrays(np.load(EXP7 / f"checkpoints/fold{k}/f{k}_outer_{cand['name']}_r0.done.npz",
                                                     allow_pickle=True), "forest__")
        forest = fa
    else:
        forest = rf_mod.make_forest(cand, shared, derive_seed(base, k, 0, ci, 0), n_jobs)
        forest.fit(np.ascontiguousarray(encode(ids[tr])[0], dtype=np.float32), y[tr])
    cells, _, _, inv = aggregate_cells(ids[va])
    Xc = np.ascontiguousarray(encode(cells)[0], dtype=np.float32)
    sm, raw = leaf_smoothed(forest, Xc, {"prior": pi_o, "uniform": unif}, [chosen["leaf_dirichlet"], float(K)])
    if not np.allclose(raw[inv], outer_p, rtol=0, atol=1e-12):
        raise RuntimeError(f"{feature} fold {k}: outer forest differs from the stored primary prediction")
    out = {"mix_uniform": (1 - chosen["mix_uniform"]) * outer_p + chosen["mix_uniform"] / K,
           "mix_prior": (1 - chosen["mix_prior"]) * outer_p + chosen["mix_prior"] * pi_o,
           "leaf_dirichlet": sm[("prior", chosen["leaf_dirichlet"])][inv],
           "leaf_laplace": sm[("uniform", float(K))][inv]}
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, val_index=np.flatnonzero(va), **out)
    os.replace(tmp, path)
    rec = {"feature": feature, "fold_id": k, "selected_candidate": cand["name"], "chosen": chosen,
           "inner_rows": n_inner, "inner_true_class_zero_rows_unsmoothed": zeros_inner,
           "inner_scores": [{"variant": key[0], "value": key[1], "pooled_inner_strict_nll": s / n_inner} for key, s in scores.items()]}
    path.with_suffix(".json").write_text(json.dumps(rec, indent=1))
    log(f"{feature} fold {k}: chosen {chosen}")


def assemble(feature: str, inp) -> None:
    for v in VARIANTS:
        proba = np.full((len(inp.rows.y), K), np.nan)
        for k in range(5):
            z = np.load(OUT / f"{feature}_fold{k}.npz")
            proba[z["val_index"]] = z[v]
        df = pd.DataFrame({"event_id": inp.rows.event_id, "match_id": inp.rows.match_id, "fold_id": inp.fold_of_row, "y": inp.rows.y})
        for c in range(K):
            df[f"p{c}"] = proba[:, c]
        df.to_parquet(ART_DIR / f"predictions/RF_{feature}__{v}.parquet", index=False)


def main() -> None:
    features = sys.argv[1:] or ["H5"]
    ub, rf_cfg = cfgs()
    inp = load_inputs()
    n_jobs = int(os.environ.get("UB_THREADS", "2"))

    def log(m):
        print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {m}", flush=True)

    P.update(TASK, "running", note=f"features {features}")
    for feat in features:
        for k in range(5):
            run_fold(feat, k, inp, ub, rf_cfg, n_jobs, log)
        assemble(feat, inp)
        P.update(TASK, "running", note=f"{feat} complete")
    log("done")


if __name__ == "__main__":
    main()
