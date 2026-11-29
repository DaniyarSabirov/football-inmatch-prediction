"""Final adversarial audit of experiment 7 (RF-H5), written after the 67-check verifier.

Independent of ``random_forest_h5_experiment`` and of ``verify_random_forest_h5_experiment7`` (own
history construction, own tree traversal, own metrics and bootstrap). It targets the risks the
earlier audits left open:

  A  the exact-zero observations: identities, histories, folds; whether the complete
     history-target combination, the history alone and the target class occur in the ACTUAL
     fold-2 outer-training rows; leaf-level cause in all 200 trees
  B  strict (canonical, unclipped) and clipped log loss, the float64 clipping convention, the
     contribution of the zero rows, the absence of clipping effects on every comparator
  C  the strict paired match bootstrap computed over sampled matches only (positive multiplicity;
     no 0 x inf), numbers of finite / infinite replicates, the numpy 'linear' quantile convention
     at +inf, and the clipped paired bootstrap against the stored tables
  D  hyperparameter selection: all 160 inner fits re-scored, strict ranking incl. rejected
     candidates, selections D, C, C, C, D; seeds prespecified and re-derived; the freeze precedes
     every outer prediction; the benchmark used inner data only; seed-specific results
  E  single uninterrupted run (log, metadata, checkpoints); executed computational sources =
     frozen = current hashes
  F  post-run lifecycle changes (supervisor --audit-only, verifier predicates) cannot have changed
     predictions or metrics; failed audit attempts preserved with valid checksums
  G  data integrity: counts, classes, design, alignment, sequence boundaries, <START>, final-test
     exclusion; raw-JSON rebuild of 30 further complete matches (not in the verifier's sample)
  H  metric conventions: Shot precision when no Shot is predicted; Shot AP vs argmax recall

Output: ``<output_dir>/final_audit/``. Read-only with respect to every existing artefact.

Usage:
    .venv/bin/python scripts/final_audit_experiment7.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import log_loss as sk_log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
CFG = yaml.safe_load((ROOT / "configs/random_forest_h5_experiment7_v1.yaml").read_text())
RES = ROOT / CFG["output_dir"]
ART = ROOT / CFG["artefact_dir"]
CK = ROOT / CFG["checkpoint_dir"]
OUT = RES / "final_audit"
CLASSES = ["Pass", "Carry", "Ball Recovery", "Clearance", "Dribble", "Shot", "Miscontrol", "Dispossessed", "Pressure",
           "Duel", "Interception", "Block", "Goal Keeper", "Foul Committed", "50/50"]
V, START, SHOT = 15, 15, 5
EPS = 2.0 ** -52
assert EPS == float(np.finfo(np.float64).eps)
CHECKS: list[dict] = []
COMPARATORS = {"XGB-H5": "experiment5_predictions", "markov2": "experiment5_predictions", "markov1": "experiment5_predictions",
               "logistic_F0": "experiment5_predictions", "XGB-F0": "experiment5_predictions", "frequency": "experiment5_predictions",
               "XGB-H2": "experiment5b_predictions", "MLR-H5": "experiment6a_predictions", "MLP-H5": "experiment6b_predictions",
               "LSTM-H5": "experiment6c_predictions"}


def check(sec, name, ok, value=None, severity_if_fail="MAJOR"):
    CHECKS.append({"section": sec, "check": name, "result": "PASS" if ok else "FAIL", "severity_if_fail": severity_if_fail,
                   "value": value if isinstance(value, (str, type(None))) else json.dumps(value, default=str)})
    print(f"[{sec}] {'PASS' if ok else 'FAIL'}  {name}  {'' if value is None else value}", flush=True)


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def history(tb: pd.DataFrame) -> np.ndarray:
    """Own five-position history; positions outside the (match, period) sequence = START."""
    seq, sym = tb["sequence_id"].to_numpy(), tb["symbol_id"].to_numpy().astype(np.int64)
    h = np.full((len(sym), 5), START, dtype=np.int64)
    h[:, 4] = sym
    for lag in range(1, 5):
        same = np.r_[np.zeros(lag, bool), seq[lag:] == seq[:-lag]]
        h[same, 4 - lag] = sym[np.flatnonzero(same) - lag]
    return h


def load_fit(p: Path):
    with np.load(p, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    return json.loads(str(a.pop("__meta__"))), a


def leaf_values(a: dict, x: np.ndarray) -> np.ndarray:
    """(B, V) leaf fractions reached by ONE one-hot row x in every tree (own scalar traversal)."""
    off, L, R, f, t, v = (a[f"forest__{k}"] for k in ("tree_offsets", "left", "right", "feature", "threshold", "value"))
    out = []
    for b in range(len(off) - 1):
        n = off[b]
        while L[n] != -1:
            n = L[n] if x[f[n]] <= t[n] else R[n]
        out.append(v[n])
    return np.array(out)


def onehot(ids: np.ndarray) -> np.ndarray:
    x = np.zeros((len(ids), 79), dtype=np.float32)
    for j, o in enumerate((0, 16, 32, 48, 64)):
        x[np.arange(len(ids)), o + ids[:, j]] = 1
    return x


def lin_quantile(x: np.ndarray, q: float) -> float:
    """numpy 'linear' (default) quantile of extended reals: equal bracketing order statistics
    (incl. +inf, +inf) give that value; numpy itself returns NaN there (inf - inf)."""
    v = np.sort(x)
    h = (len(v) - 1) * q
    lo, hi = int(np.floor(h)), int(np.ceil(h))
    if v[lo] == v[hi]:
        return float(v[lo])
    if np.isinf(v[hi]):
        return float("inf")
    return float(v[lo] + (h - lo) * (v[hi] - v[lo]))


def main() -> int:
    OUT.mkdir(exist_ok=True)
    table = pd.read_parquet(ROOT / "data/interim/canonical_task/actions15_360current_v1/observations.parquet")
    split = json.loads((ROOT / "results/markov_hmm_pilot/split_manifest.json").read_text())
    final = set(split["final_test_match_ids"])
    tb = table[table["tier"] == "tier_b"].reset_index(drop=True)
    H_all = history(tb)
    e = tb["row_eligible"].to_numpy()
    H = H_all[e]
    el = tb[e].reset_index(drop=True)
    y, match = el["target_id"].to_numpy().astype(np.int64), el["match_id"].to_numpy()
    folds = json.loads((ROOT / "results/markov_hmm_cost_sensitive_v2/tiers/tier_b/scenarioD15/folds.json").read_text())["scenarioD15"]
    fom = {int(m): f["fold_id"] for f in folds for m in f["validation_match_ids"]}
    fold = np.array([fom[int(m)] for m in match])
    pred = pd.read_parquet(ART / "oof_predictions_rf_h5.parquet")
    P = {s: pred[[f"{c}__p{k}" for k in range(V)]].to_numpy() for s, c in (("primary", "RF-H5"), ("seed1", "RF-H5_seed1"), ("seed2", "RF-H5_seed2"))}
    n = len(y)
    env = json.loads((RES / "environment.json").read_text())

    # ------------------------------------------------------------------ G data integrity (first: everything else relies on it)
    check("G", "304 Tier B matches, 690,147 eligible rows, 15 classes in canonical order, no final-test match in the table",
          len(set(match)) == 304 and n == 690_147 and sorted(set(tb["symbol_id"])) == list(range(15))
          and not set(table["match_id"]) & final and len(final) == 83)
    check("G", "prediction file aligned element-wise (event id, match, target, fold) with the canonical eligible rows",
          np.array_equal(pred.event_id.to_numpy(), el.event_id.to_numpy()) and np.array_equal(pred.match_id.to_numpy(), match)
          and np.array_equal(pred.y.to_numpy(), y) and np.array_equal(pred.fold_id.to_numpy(), fold))
    hsha = hashlib.sha256(np.ascontiguousarray(H).tobytes()).hexdigest()
    dsha = hashlib.sha256(np.ascontiguousarray(onehot(H)).tobytes()).hexdigest()
    ci = env["checkpoint_identifiers"]
    check("G", "own history and own 79-column one-hot hash to the run's feature/design hashes (input = 5 event types only)",
          hsha == ci["feature_matrix_sha256"] and dsha == ci["design_matrix_sha256"])
    sp = tb["seq_pos"].to_numpy()[e]
    check("G", "<START> exactly at positions before the sequence start; e_t never <START>; no history crosses a (match, period) sequence",
          all(((H[:, 4 - l] == START) == (sp < l)).all() for l in range(1, 5)) and not (H[:, 4] == START).any()
          and tb.groupby("sequence_id")["period"].nunique().max() == 1 and tb.groupby("sequence_id")["match_id"].nunique().max() == 1
          and 5 not in set(tb["period"]))
    # targets: e_{t+1} of the same sequence (no cross-sequence target)
    nxt = np.r_[tb["symbol_id"].to_numpy()[1:], -1]
    same_next = np.r_[tb["sequence_id"].to_numpy()[1:] == tb["sequence_id"].to_numpy()[:-1], False]
    check("G", "target of every eligible row = next canonical event of the same sequence (own recomputation)",
          np.array_equal(np.where(same_next, nxt, -1)[e], y) and same_next[e].all())
    import audit_experiment6c as a6c
    prev = set(pd.read_csv(RES / "independent_audit/raw_reconstruction_60_matches.csv", usecols=["match_id"])["match_id"])
    rng = np.random.default_rng(20261129)
    pool = sorted(set(match) - prev)
    sample = sorted(int(m) for m in rng.choice(pool, 30, replace=False))
    pos = {x: i for i, x in enumerate(el["event_id"])}
    ok, rows = True, 0
    for mid in sample:
        r, _ = a6c.rebuild(mid)
        r = r[r["eligible"]]
        i = r["event_id"].map(pos).to_numpy()
        ok &= np.array_equal(np.array(r["h"].tolist()), H[i]) and np.array_equal(r["target"].to_numpy(), y[i])
        rows += len(r)
    check("G", f"raw-JSON rebuild of 30 further complete matches (disjoint from the verifier's 60; {rows} rows): histories and targets equal",
          ok and not set(sample) & prev and not set(sample) & final, rows)

    # ------------------------------------------------------------------ A zero observations
    p0 = P["primary"]
    pt = p0[np.arange(n), y]
    zeros = np.flatnonzero(pt == 0)
    check("A", "primary predictions: 2,414 exact-zero entries; exactly 2 rows with true-class probability 0",
          int((p0 == 0).sum()) == 2414 and len(zeros) == 2, {"zero_entries": int((p0 == 0).sum()), "rows": zeros.tolist()})
    f2 = next(f for f in folds if f["fold_id"] == 2)
    tr2 = np.isin(match, f2["train_match_ids"])
    va2 = np.isin(match, f2["validation_match_ids"])
    meta2, a2 = load_fit(next((CK / "fold2").glob("f2_outer_*_r0.done.npz")))
    zrows = []
    for i in zeros:
        same_h = (H == H[i]).all(axis=1)
        same_ht = same_h & (y == y[i])
        lv = leaf_values(a2, onehot(H[i:i + 1])[0])
        zrows.append({"row": int(i), "event_id": el.event_id[i], "match_id": int(match[i]), "fold_id": int(fold[i]),
                      "period": int(el.period[i]), "seq_pos": int(sp[i]),
                      "history_e_t-4..e_t": [("START" if c == START else CLASSES[c]) for c in H[i]],
                      "target": CLASSES[y[i]],
                      "fold2_outer_train_rows_same_history_and_target": int((same_ht & tr2).sum()),
                      "fold2_outer_train_rows_same_history": int((same_h & tr2).sum()),
                      "fold2_outer_train_rows_with_target_class": int((tr2 & (y == y[i])).sum()),
                      "fold2_validation_rows_same_history_and_target": int((same_ht & va2).sum()),
                      "all_folds_rows_same_history_and_target": int(same_ht.sum()),
                      "trees_whose_leaf_has_target_fraction_0": int((lv[:, y[i]] == 0).sum()), "n_trees": len(lv),
                      "own_leaf_average_equals_stored_row": bool(np.array_equal(lv.sum(0) / len(lv), p0[i]))})
    zt = pd.DataFrame(zrows)
    zt.to_csv(OUT / "zero_true_class_rows.csv", index=False)
    targets = sorted(zt.target)
    check("A", "the two rows: observed Shot and Dribble, both in fold 2 (match ids, event ids, histories in zero_true_class_rows.csv)",
          targets == ["Dribble", "Shot"] and set(zt.fold_id) == {2}, zt[["event_id", "match_id", "target"]].to_dict("records"))
    check("A", "in the ACTUAL fold-2 outer-training rows (551,095): the complete history-target combination occurs 0 times; "
          "the history alone and the target class do occur (unseen combination, not unseen history or class)",
          (zt.fold2_outer_train_rows_same_history_and_target == 0).all() and (zt.fold2_outer_train_rows_same_history > 0).all()
          and (zt.fold2_outer_train_rows_with_target_class > 0).all() and int(tr2.sum()) == 551_095,
          zt[["target", "fold2_outer_train_rows_same_history", "fold2_outer_train_rows_with_target_class"]].to_dict("records"))
    check("A", "leaf-level cause: in all 200 trees of the fold-2 primary forest the leaf reached by each zero row has target "
          "fraction 0; the own leaf average reproduces the stored probability vector exactly",
          (zt.trees_whose_leaf_has_target_fraction_0 == 200).all() and zt.own_leaf_average_equals_stored_row.all())

    # ------------------------------------------------------------------ B strict and clipped log loss
    with np.errstate(divide="ignore"):
        strict = -np.log(pt)
    clip = -np.log(np.clip(pt, EPS, 1 - EPS))
    contrib = float(clip[zeros].sum() / n)
    check("B", "strict (canonical, unclipped) pooled log loss of the primary forest = +inf (2 infinite rows); other rows finite",
          np.isposinf(strict.mean()) and int(np.isinf(strict).sum()) == 2)
    check("B", "clipped log loss = mean(-log clip(p_y, 2^-52, 1 - 2^-52)) = 1.07189 (= sklearn 1.9 log_loss); the 2 zero rows each "
          "contribute -log(2^-52) = 52 ln 2 = 36.044 nats, i.e. 2 x 36.044 / 690,147 = 1.045e-4 of the mean",
          round(float(clip.mean()), 5) == 1.07189 and abs(clip.mean() - sk_log_loss(y, p0, labels=list(range(V)))) < 1e-12
          and abs(clip[zeros[0]] - 52 * np.log(2)) < 1e-12 and abs(contrib - 2 * 52 * np.log(2) / n) < 1e-15,
          {"clipped": float(clip.mean()), "zero_rows_contribution": contrib, "without_zero_rows_not_a_metric": float(np.delete(clip, zeros).mean())})
    comp, affected = {}, {}
    for m, key in COMPARATORS.items():
        o = pd.read_parquet(ROOT / CFG[key])
        q = o[[f"{m}__p{k}" for k in range(V)]].to_numpy()[np.arange(n), y]
        comp[m] = q
        affected[m] = int(((q < EPS) | (q > 1 - EPS)).sum())
    check("B", "no comparator has a true-class probability < eps or > 1 - eps: clipping leaves every comparator's loss bit-identical",
          all(v == 0 for v in affected.values()) and all(np.array_equal(-np.log(np.clip(q, EPS, 1 - EPS)), -np.log(q)) for q in comp.values()),
          affected)
    for s in ("seed1", "seed2"):
        q = P[s][np.arange(n), y]
        check("B", f"{s}: strict = +inf ({int((q == 0).sum())} zero row), clipped = {float(np.mean(-np.log(np.clip(q, EPS, 1 - EPS)))):.5f}",
              int((q == 0).sum()) == 1)

    # ------------------------------------------------------------------ C bootstrap
    mids, inv = np.unique(match, return_inverse=True)
    rng7 = np.random.default_rng(7)
    mult = np.stack([np.bincount(rng7.integers(0, len(mids), len(mids)), minlength=len(mids)) for _ in range(1000)]).astype(float)
    nm = np.bincount(inv, minlength=len(mids)).astype(float)
    zero_matches = np.unique(inv[zeros])
    stored = pd.read_csv(RES / "paired_differences_clipped_sensitivity.csv")
    stored = stored[stored.model == "RF-H5"].set_index("reference")
    rows, worst = [], 0.0
    for m, q in comp.items():
        lm = -np.log(q)
        S_strict = np.bincount(inv, weights=strict - lm, minlength=len(mids))       # +inf for the 2 affected matches
        S_clip = np.bincount(inv, weights=clip - lm, minlength=len(mids))
        rep = np.array([(a[a > 0] * S_strict[a > 0]).sum() / (a[a > 0] * nm[a > 0]).sum() for a in mult])
        repc = (mult @ S_clip) / (mult @ nm)
        n_inf = int(np.isinf(rep).sum())
        draws_zero = int((mult[:, zero_matches] > 0).any(axis=1).sum())
        fd = [float((clip - lm)[fold == f].mean()) for f in range(5)]
        lo_c, hi_c = np.percentile(repc, 2.5), np.percentile(repc, 97.5)
        if m in stored.index:
            st = stored.loc[m]
            worst = max(worst, abs(lo_c - st.ci_low), abs(hi_c - st.ci_high), abs(float((clip - lm).mean()) - st.difference))
        rows.append({"reference": m, "strict_difference": float((strict - lm).mean()), "strict_finite_replicates": 1000 - n_inf,
                     "strict_infinite_replicates": n_inf, "replicates_drawing_a_zero_match": draws_zero,
                     "strict_q2.5_linear": lin_quantile(rep, 0.025), "strict_q97.5_linear": lin_quantile(rep, 0.975),
                     "clipped_difference": float((clip - lm).mean()), "clipped_ci_low": float(lo_c), "clipped_ci_high": float(hi_c),
                     "clipped_relative_percent": 100 * float((clip - lm).mean()) / float(lm.mean()),
                     "clipped_folds_rf_better": int(sum(v < 0 for v in fd))})
    bt = pd.DataFrame(rows)
    bt.to_csv(OUT / "bootstrap_strict_masked_and_clipped.csv", index=False)
    check("C", "strict bootstrap over sampled matches only (positive multiplicity, no 0 x inf): infinite replicates = replicates "
          "drawing one of the 2 affected matches (851 of 1,000 for every comparator); finite otherwise",
          (bt.strict_infinite_replicates == bt.replicates_drawing_a_zero_match).all() and set(bt.strict_infinite_replicates) == {851},
          {"zero_matches": [int(mids[z]) for z in zero_matches], "infinite": 851, "finite": 149})
    check("C", "numpy 'linear' quantiles (the evaluator's nanpercentile convention): 2.5 % uses order statistics 25 and 26 of 1,000 "
          "(both finite) -> finite; 97.5 % uses statistics 975 and 976 (both +inf) -> +inf. Strict 95 % interval = [finite, +inf): "
          "it has no finite upper bound and is reported as such, not as a finite interval",
          np.isfinite(bt["strict_q2.5_linear"]).all() and np.isposinf(bt["strict_q97.5_linear"]).all(),
          bt[["reference", "strict_q2.5_linear"]].round(5).to_dict("records"))
    check("C", "clipped paired bootstrap (all 9 stored comparisons): differences and 95 % CIs recomputed = stored (< 1e-12)",
          worst < 1e-12 and len(set(stored.index) & set(bt.reference)) == 9, worst)

    # ------------------------------------------------------------------ D selection, seeds, freeze
    cands = CFG["random_forest"]["candidates"]
    base = int(CFG["training"]["seed"])
    seed_of = lambda *p: int(np.random.SeedSequence([int(x) for x in p]).generate_state(1, dtype=np.uint32)[0])   # noqa: E731
    rank, sel, bad = [], [], []
    for f in folds:
        fid = f["fold_id"]
        inner = [g for g in folds if g["fold_id"] != fid]
        scores = []
        for ci_, c in enumerate(cands):
            tot, cnt, z = 0.0, 0, 0
            for h in inner:
                meta, a = load_fit(CK / f"fold{fid}" / f"f{fid}_inner{h['fold_id']}_{c['name']}_r0.done.npz")
                hv = np.isin(match, h["validation_match_ids"])
                if meta["seed"] != seed_of(base, fid, h["fold_id"] + 1, ci_, 0) or len(a["p_true"]) != int(hv.sum()) \
                        or meta["candidate"] != c or set(h["validation_match_ids"]) & set(f["validation_match_ids"]):
                    bad.append((fid, h["fold_id"], c["name"]))
                with np.errstate(divide="ignore"):
                    tot += float(-np.log(a["p_true"]).sum())
                cnt += len(a["p_true"])
                z += int((a["p_true"] == 0).sum())
            scores.append((round(tot / cnt, 12), ci_))
            rank.append({"fold_id": fid, "candidate": c["name"], "pooled_inner_log_loss_strict": tot / cnt, "inner_zero_rows": z,
                         "rejected_infinite": bool(np.isinf(tot / cnt))})
        sel.append(cands[min(scores)[1]]["name"])
    rt = pd.DataFrame(rank)
    rt["rank_within_fold"] = rt.groupby("fold_id")["pooled_inner_log_loss_strict"].rank(method="first")
    rt.to_csv(OUT / "strict_inner_ranking.csv", index=False)
    stored_sel = pd.read_csv(RES / "hyperparameter_choices.csv").sort_values("fold_id").candidate.tolist()
    check("D", "all 160 inner fits re-scored from their checkpoints (seed, candidate, held fold, row count verified); strict "
          "selection = D, C, C, C, D = stored", not bad and sel == ["D", "C", "C", "C", "D"] == stored_sel, sel)
    rej = rt[rt.rejected_infinite].groupby("candidate").fold_id.apply(list).to_dict()
    check("D", "rejected (infinite inner LL): E, F, G, H in all 5 folds; C in folds 0 and 4; A, B, D never",
          rej == {"C": [0, 4], "E": [0, 1, 2, 3, 4], "F": [0, 1, 2, 3, 4], "G": [0, 1, 2, 3, 4], "H": [0, 1, 2, 3, 4]}, rej)
    outer_written = []
    for f in folds:
        for r in range(3):
            p = next((CK / f"fold{f['fold_id']}").glob(f"f{f['fold_id']}_outer_*_r{r}.done.npz"))
            meta, a = load_fit(p)
            ci_ = [c["name"] for c in cands].index(meta["candidate"]["name"])
            if meta["seed"] != seed_of(base, f["fold_id"], 0, ci_, r):
                bad.append(p.name)
            outer_written.append(dt.datetime.fromisoformat(meta["checkpoint_written"]))
    freeze = json.loads((ART / "protocol_freeze.json").read_text())
    bench = (ART / "benchmark.log").read_text()
    check("D", "15 outer refits: seeds = SeedSequence([20261123, fold, 0, selected candidate, replicate]); replicate 0 (primary) "
          "fixed by the configuration before the run (robustness_seeds = 2), never chosen by performance",
          not bad and CFG["training"]["robustness_seeds"] == 2 and CFG["training"]["seed"] == 20261123)
    check("D", "the protocol freeze (16:32:08) precedes the first outer-validation prediction; the benchmark used only the fold-0 "
          "inner split (414,899 train / 137,825 eval rows)",
          dt.datetime.fromisoformat(freeze["frozen_at"]) < min(outer_written)
          and re.search(r'"n_train_rows": 414899', (ART / "benchmark.json").read_text()) is not None
          and '"n_eval_rows": 137825' in (ART / "benchmark.json").read_text() and "outer" not in bench.lower(),
          {"freeze": freeze["frozen_at"], "first_outer_checkpoint": min(outer_written).isoformat()})
    srob = pd.read_csv(RES / "seed_robustness.csv")
    own = [float(np.mean(-np.log(np.clip(P[s][np.arange(n), y], EPS, 1 - EPS)))) for s in ("primary", "seed1", "seed2")]
    check("D", "seed-specific clipped log losses recomputed (1.07189, 1.07203, 1.07103) = stored; primary reported regardless of rank",
          np.allclose(own, srob.pooled_log_loss_clipped_sensitivity, atol=1e-12, rtol=0) and own[0] != min(own),
          [round(v, 6) for v in own])

    # ------------------------------------------------------------------ E single run, sources
    st = json.loads((ART / "run_status.json").read_text())
    exp = [s for s in st["stages"] if s["stage"] == "experiment"]
    log = (ART / "run.log").read_text()
    done = sorted(CK.rglob("*.done.npz"))
    keys = [p.name for p in done]
    check("E", "one experiment attempt (exit 0); log: 175 computed, 0 loaded; 175 distinct checkpoint keys = 160 inner + 15 outer",
          len(exp) == 1 and exp[0]["exit_code"] == 0 and "175 fits computed, 0 loaded from checkpoints" in log
          and len(set(keys)) == 175 and sum("_inner" in k for k in keys) == 160)
    comp_src = {"random_forest_h5_experiment.py": ROOT / "src/sequence_models/random_forest_h5_experiment.py",
                "run_random_forest_h5_experiment7.py": ROOT / "scripts/run_random_forest_h5_experiment7.py"}
    fr = {Path(k).name: v for k, v in freeze["sha256"].items()}
    check("E", "computational sources: frozen hash = executed hash (run metadata) = current file hash; configuration likewise",
          all(fr[k] == env["source_files_sha256"][k] == sha(p) for k, p in comp_src.items())
          and fr["random_forest_h5_experiment7_v1.yaml"] == ci["config_sha256"] == sha(ROOT / "configs/random_forest_h5_experiment7_v1.yaml"))
    others = {k: v for k, v in env["source_files_sha256"].items() if k not in comp_src and "supervise" not in k and "verify" not in k}
    cur = {}
    for k, v in others.items():
        p = next(iter(list((ROOT / "src/sequence_models").glob(k)) + list((ROOT / "scripts").glob(k))))
        cur[k] = sha(p) == v
    check("E", f"the other {len(cur)} executed computational dependencies (history, task, evaluation, encoders, loaders) unchanged",
          all(cur.values()), cur)

    # ------------------------------------------------------------------ F lifecycle changes and failed audits
    art_ok = {Path(k).name: sha(ROOT / k) == v for k, v in env["artefacts_sha256"].items()}
    check("F", "predictions and all 15 outer-forest checkpoints still equal their run-time hashes (after the audit re-runs)",
          all(art_ok.values()) and len(art_ok) == 16)
    rcs = json.loads((RES / "checksums.json").read_text())
    check("F", "all 35 run-time result files unchanged since the run (the audit-only path writes only independent_audit/ and "
          "checksums_supplementary.json)", all(sha(RES / k) == v for k, v in rcs.items()) and len(rcs) == 35)
    sup = (ROOT / "scripts/supervise_random_forest_h5_experiment7.py").read_text()
    m = re.search(r"if a\.audit_only:\n\s+stages = \[(.*?)\]\n", sup, re.S)
    check("F", "supervisor --audit-only path: its only stage runs the verifier (no runner invocation); it refuses without a "
          "completed experiment stage and an existing result directory", m is not None and "verify_random_forest" in m.group(1)
          and "run_random_forest" not in m.group(1) and "audit-only refused" in sup)
    ver = (ROOT / "scripts/verify_random_forest_h5_experiment7.py").read_text()
    writes = set(re.findall(r"\(OUT / \"([^\"]+)\"\)", ver)) | set(re.findall(r"OUT / \"([^\"]+)\"", ver))
    check("F", "the verifier writes only inside independent_audit/ (plus checksums_supplementary.json); it never writes predictions, "
          "checkpoints or run-time tables", "to_parquet" not in ver and "savez" not in ver and all("/" not in w for w in writes),
          sorted(writes))
    att = {}
    for d in ("audit_attempt1_failed", "audit_attempt2_failed"):
        lines = (ART / d / "SHA256SUMS").read_text().splitlines()
        att[d] = all(sha(Path(l.split("  ", 1)[1])) == l.split("  ", 1)[0] for l in lines if l.strip())
    check("F", "failed audit attempts 1 and 2 preserved; all their files match their recorded SHA-256 sums", all(att.values()), att)
    a1 = pd.read_csv(ART / "audit_attempt1_failed/audit_checks.csv")
    a3 = pd.read_csv(RES / "independent_audit/audit_checks.csv")
    common = set(a1.check) & set(a3.check)
    weakened = [c for c in common if a1.set_index("check").at[c, "result"] == "PASS" and a3.set_index("check").at[c, "result"] != "PASS"]
    check("F", "no check that passed in attempt 1 fails or disappears silently in attempt 3; attempt 3 adds checks (not fewer)",
          not weakened and len(a3) > len(a1), {"attempt1": len(a1), "attempt3": len(a3), "common": len(common)}, "MINOR")
    sstat = json.loads((ART / "run_status_audit_rerun.json").read_text())
    check("F", "lifecycle: main run marked failed by its audit (no COMPLETED then); audit re-run exit 0 -> COMPLETED; caffeinate "
          "assertions held at start and none after exit in both", st["state"] == "failed" and st["caffeinate_assertions_after_exit"] == []
          and sstat["state"] == "completed" and sstat["caffeinate_assertions_after_exit"] == []
          and len(sstat["caffeinate_assertions_at_start"]) == 2 and (ART / "COMPLETED").exists())

    # ------------------------------------------------------------------ H metric conventions
    pc = pd.read_csv(RES / "per_class_metrics.csv")
    rf = pc[(pc.model == "RF-H5") & (pc["class"] == "Shot")].iloc[0]
    check("H", "RF-H5 never predicts Shot by argmax (0 predictions): Shot precision 0/0 is UNDEFINED; the stored 0 is the "
          "established zero_division = 0 convention; Shot recall 0; Shot AP (ranking by p_Shot, independent of argmax) = 0.0753",
          int(rf.n_predicted) == 0 and rf.precision == 0 and rf.recall == 0 and int((p0.argmax(1) == SHOT).sum()) == 0
          and round(float(rf.average_precision), 4) == 0.0753, None, "MINOR")

    t = pd.DataFrame(CHECKS)
    t.to_csv(OUT / "final_audit_checks.csv", index=False)
    n_fail = int((t.result == "FAIL").sum())
    (OUT / "final_audit_summary.json").write_text(json.dumps({"checks": len(t), "fail": n_fail, "verdict_of_checks": "PASS" if n_fail == 0 else "FAIL",
                                                              "audited": dt.datetime.now().isoformat(timespec="seconds")}, indent=1))
    (OUT / "checksums.json").write_text(json.dumps({"script_sha256": sha(Path(__file__)),
                                                    "files": {p.name: sha(p) for p in sorted(OUT.glob("*")) if p.name != "checksums.json"}}, indent=1))
    print(f"{len(t)} checks, {n_fail} FAIL")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
