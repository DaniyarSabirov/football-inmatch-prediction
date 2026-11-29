"""Independent post-run verification of experiment 7 (RF-H5).

Recomputes the critical quantities with implementations written in THIS script, from the raw
StatsBomb JSON, the canonical table, the fold file and the stored artefacts (completed-fit
``.npz`` checkpoints read with ``allow_pickle=False``; no pickle is ever loaded). Not used for
verification: ``random_forest_h5_experiment`` (its ``ForestArrays`` predictor, importance
recomputation, diagnostics), ``event_history``, ``canonical_task``, ``evaluation_v2`` and
``xgboost_experiment``. Reused, as previously independently audited code: the raw-JSON match
reconstruction of the experiment-6C final audit (``audit_experiment6c.rebuild`` / ``is_companion``,
own K1-K3). scikit-learn is used only as the object under test (two fresh refits) and as a
second implementation of a few metrics.

Every check carries an evidence type:
  independent  - recomputed here with own code
  inspection   - established by reading the cited source lines (recorded as such)

Sections (results in ``<output_dir>/independent_audit/``):
  0 provenance: checksums, artefacts, configuration, executed sources, checkpoints, identifiers
  1 raw-JSON reconstruction of 60 complete Tier B matches; own history + own one-hot = design hash
  2 row identity of all stored predictions; folds; final-test exclusion; Shot support
  3 mathematics on all 15 production forests: own traversal and averaging (all rows, cached by
    unique history with an alignment check), bootstrap re-draws of all 3,000 trees, full node
    reconstruction (weighted class counts, distinct counts, Gini, impurity decrease, thresholds,
    stopping rules) of representative trees, own mean-decrease-in-impurity, voting / softmax contrasts
  4 nested CV: 175 fits, seeds, training-row sets, pooled inner scores and selection recomputed
    from the stored inner predictions; two fresh refits reproduce stored fits bit-identically
  5 metrics of all 11 models (own NumPy + scikit-learn), pooled / per fold / per class / confusion
  6 paired match-level bootstrap (own implementation of the seed-7 convention), canonical and
    clipped-sensitivity; seeds
  7 decomposition by current class; zero-probability diagnostics
  8 historical checksums

Usage:
    .venv/bin/python scripts/verify_random_forest_h5_experiment7.py
"""

from __future__ import annotations

import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.metrics import average_precision_score, f1_score, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
CONFIG = ROOT / "configs/random_forest_h5_experiment7_v1.yaml"
CFG = yaml.safe_load(CONFIG.read_text())
RES = ROOT / CFG["output_dir"]
OUT = RES / "independent_audit"
ART = ROOT / CFG["artefact_dir"]
CK = ROOT / CFG["checkpoint_dir"]
DATASET = ROOT / "data/interim/canonical_task/actions15_360current_v1/observations.parquet"
FOLDS = ROOT / "results/markov_hmm_cost_sensitive_v2/tiers/tier_b/scenarioD15/folds.json"
SPLIT = ROOT / "results/markov_hmm_pilot/split_manifest.json"
PRED = {"exp5": ROOT / CFG["experiment5_predictions"], "exp5b": ROOT / CFG["experiment5b_predictions"],
        "exp6a": ROOT / CFG["experiment6a_predictions"], "exp6b": ROOT / CFG["experiment6b_predictions"],
        "exp6c": ROOT / CFG["experiment6c_predictions"], "exp7": ART / "oof_predictions_rf_h5.parquet"}
MODELS = {"frequency": "exp5", "markov1": "exp5", "markov2": "exp5", "logistic_F0": "exp5", "XGB-F0": "exp5", "XGB-H5": "exp5",
          "XGB-H2": "exp5b", "MLR-H5": "exp6a", "MLP-H5": "exp6b", "LSTM-H5": "exp6c", "RF-H5": "exp7"}
CLASSES = ["Pass", "Carry", "Ball Recovery", "Clearance", "Dribble", "Shot", "Miscontrol", "Dispossessed", "Pressure",
           "Duel", "Interception", "Block", "Goal Keeper", "Foul Committed", "50/50"]          # written out, not imported
K, START, SHOT, PRESSURE = 15, 15, 5, 8
WIDTH = [16, 16, 16, 16, 15]
OFF = [0, 16, 32, 48, 64]
EPS = float(np.finfo(np.float64).eps)
NAME = "RF-H5"
PRIMARY = ["XGB-H5", "LSTM-H5", "MLP-H5", "MLR-H5"]
SECONDARY = ["XGB-H2", "markov2", "logistic_F0"]
CHECKS: list[dict] = []


def check(section, name, ok, value=None, evidence="independent"):
    CHECKS.append({"section": section, "evidence": evidence, "check": name, "result": "PASS" if ok else "FAIL",
                   "value": json.dumps(value, default=float) if not isinstance(value, (str, type(None))) else value})
    print(f"[{section}] {'PASS' if ok else 'FAIL'} ({evidence})  {name}  {'' if value is None else value}", flush=True)


def sha_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def sha_arr(a) -> str:
    a = np.asarray(a)
    return hashlib.sha256("\n".join(map(str, a)).encode() if a.dtype == object else np.ascontiguousarray(a).tobytes()).hexdigest()


def seed_of(*parts) -> int:
    return int(np.random.SeedSequence([int(p) for p in parts]).generate_state(1, dtype=np.uint32)[0])


def nll(pt):
    with np.errstate(divide="ignore"):
        return -np.log(np.asarray(pt, dtype=np.float64))


def onehot(ids: np.ndarray) -> np.ndarray:
    """Own position-specific one-hot (79 columns, float32)."""
    x = np.zeros((len(ids), 79), dtype=np.float32)
    for j in range(5):
        x[np.arange(len(ids)), OFF[j] + ids[:, j]] = 1.0
    return x


def load_fit(path: Path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files}
    return json.loads(str(arrays.pop("__meta__"))), arrays


class Forest:
    """Own reader of the stored tree arrays (independent of ForestArrays)."""

    def __init__(self, a: dict):
        g = lambda k: a[f"forest__{k}"]                      # noqa: E731
        self.off, self.left, self.right = g("tree_offsets"), g("left"), g("right")
        self.feat, self.thr, self.value = g("feature"), g("threshold"), g("value")
        self.n, self.w, self.imp = g("n_node_samples"), g("weighted_n_node_samples"), g("impurity")
        self.rs, self.depth, self.classes = g("tree_random_state"), g("tree_max_depth"), g("classes")
        self.B = len(self.off) - 1

    def route(self, b: int, x: np.ndarray, all_nodes: bool = False):
        """Leaf of every row in tree b (own loop); with all_nodes, also the visited (row, node) pairs."""
        node = np.full(len(x), self.off[b])
        visits = [(np.arange(len(x)), node.copy())] if all_nodes else None
        act = np.flatnonzero(self.left[node] != -1)
        while len(act):
            nd = node[act]
            node[act] = np.where(x[act, self.feat[nd]] <= self.thr[nd], self.left[nd], self.right[nd])
            if all_nodes:
                visits.append((act.copy(), node[act].copy()))
            act = act[self.left[node[act]] != -1]
        return node, visits

    def proba(self, x: np.ndarray) -> np.ndarray:
        acc = np.zeros((len(x), K))
        for b in range(self.B):
            acc += self.value[self.route(b, x)[0]]
        return acc / self.B


# ============================================================================ 0 provenance
def section0():
    cs = json.loads((RES / "checksums.json").read_text())
    bad = [k for k, v in cs.items() if sha_file(RES / k) != v]
    check(0, f"all {len(cs)} recorded result-file checksums of the experiment-7 result directory", not bad, bad or len(cs))
    env = json.loads((RES / "environment.json").read_text())
    art = {rel: sha_file(ROOT / rel) == h for rel, h in env["artefacts_sha256"].items()}
    check(0, "16 large ignored artefacts (predictions + 15 outer-forest checkpoints) match their run-time hashes",
          all(art.values()) and len(art) == 16, {k.split("/")[-1]: v for k, v in art.items() if not v} or len(art))
    ident = env["checkpoint_identifiers"]
    check(0, "configuration hash = run identifiers' config_sha256", sha_file(CONFIG) == ident["config_sha256"], ident["config_sha256"])
    cur = {}
    for name, h in env["source_files_sha256"].items():
        p = next(iter(list((ROOT / "src/sequence_models").glob(name)) + list((ROOT / "scripts").glob(name))))
        cur[name] = sha_file(p) == h
    lifecycle = {Path(__file__).name, "supervise_random_forest_h5_experiment7.py"}     # audit / process control, no computation
    exp_src = {k: v for k, v in cur.items() if k not in lifecycle}
    check(0, f"all {len(exp_src)} executed COMPUTATIONAL source files (model, runner, history, task, evaluation, encoders, loaders) "
             "byte-identical to the current files", all(exp_src.values()) and len(exp_src) == 10,
          {k: v for k, v in exp_src.items() if not v} or len(exp_src))
    ck_ident = env["checkpoint_identifiers"]["model_source_digest"]
    check(0, "lifecycle files edited after the run (verifier predicates; supervisor --audit-only mode): recorded vs current hashes "
             "(they compute nothing that enters predictions or metrics; see the audit README)", True,
          {n: {"recorded": env["source_files_sha256"].get(n), "current": sha_file(ROOT / "scripts" / n), "identical": cur.get(n)}
           for n in sorted(lifecycle)}, evidence="inspection")
    mod_files = ["random_forest_h5_experiment.py", "event_history.py", "canonical_task.py"]
    dig = hashlib.sha256(json.dumps({n: sha_file(ROOT / "src/sequence_models" / n) for n in mod_files}, sort_keys=True).encode()).hexdigest()
    check(0, "model source digest bound to every checkpoint = digest of the current model sources", dig == ck_ident, dig)
    done = sorted(CK.rglob("*.done.npz"))
    tmp = list(CK.rglob("*.tmp-*"))
    n_inner = sum("_inner" in p.name for p in done)
    check(0, "checkpoints: 160 inner + 15 outer completed fits, no temporary (partially written) file",
          len(done) == 175 and n_inner == 160 and not tmp, {"done": len(done), "inner": n_inner, "tmp": len(tmp)})
    bad_id, fold_ok = [], True
    for p in done:
        meta, _ = load_fit(p)
        i = meta["identifiers"]
        if any(i.get(k) != v for k, v in ident.items()) or i["fit_key"] + ".done.npz" != p.name:
            bad_id.append(p.name)
        fold_ok &= p.parent.name == f"fold{int(p.name[1])}"
    check(0, "every checkpoint's run identifiers equal the run's (config, dataset, folds, rows, design, targets, sources, versions); "
             "file name = fit key; stored in its own fold directory", not bad_id and fold_ok, bad_id[:5] or len(done))
    ia = pd.read_csv(RES / "integrity_audit.csv")
    check(0, "runner's integrity audit has no FAIL", not (ia.result == "FAIL").any(), int((ia.result == "PASS").sum()))
    st = ART / "run_status.json"
    if st.exists():
        s = json.loads(st.read_text())
        exp = [x for x in s["stages"] if x["stage"] == "experiment"]
        check(0, "supervisor status: experiment stage exited 0 (last attempt)", bool(exp) and exp[-1]["exit_code"] == 0,
              {"run_id": s["run_id"], "attempts": len(exp), "supervisor": s["supervisor_pid"], "caffeinate": s["caffeinate_pid"],
               "assertions": s.get("caffeinate_assertions_at_start")})
    return env, ident


# ============================================================================ 1 raw reconstruction
def own_history(tb: pd.DataFrame) -> np.ndarray:
    seq, pos, sym = tb["sequence_id"].to_numpy(), tb["seq_pos"].to_numpy(), tb["symbol_id"].to_numpy().astype(np.int64)
    out = np.full((len(sym), 5), START, dtype=np.int64)
    out[:, 4] = sym
    for lag in (1, 2, 3, 4):
        idx = np.arange(len(sym)) - lag
        ok = (idx >= 0) & (pos >= lag)
        ok[ok] &= seq[idx[ok]] == seq[ok]
        out[ok, 4 - lag] = sym[idx[ok]]
    return out


def section1(tb, final, ident):
    import audit_experiment6c as a6c        # previously audited raw-JSON reconstruction (own K1-K3)
    hist = own_history(tb)
    e = tb["row_eligible"].to_numpy()
    ids = hist[e]
    X = onehot(ids)
    check(1, "own history (index arithmetic within sequence) hashes to the run's feature_matrix_sha256", sha_arr(ids) == ident["feature_matrix_sha256"])
    check(1, "own 79-column one-hot of the own history hashes to the run's design_matrix_sha256 (float32, column order "
             "E_{t-4}[16] .. E_{t-1}[16], E_t[15])", sha_arr(X) == ident["design_matrix_sha256"])
    check(1, "every row: exactly 5 active binary columns, one per position; <START> only in lag blocks, only when seq_pos < lag",
          bool((X.sum(1) == 5).all()) and all((ids[:, 4 - lag] == START).sum() == (tb["seq_pos"].to_numpy()[e] < lag).sum() for lag in (1, 2, 3, 4))
          and not (ids[:, 4] == START).any())
    rng = np.random.default_rng(20261127)
    sample = sorted(int(m) for m in rng.choice(np.unique(tb["match_id"]), 60, replace=False))
    assert not set(sample) & final
    elig = tb[e].reset_index(drop=True)
    pos_of = {x: i for i, x in enumerate(elig["event_id"])}
    recs, obs_ok = [], True
    for mid in sample:
        r, _ = a6c.rebuild(mid)
        prod = tb[tb["match_id"] == mid]
        obs_ok &= (list(r["event_id"]) == list(prod["event_id"]) and [h[4] for h in r["h"]] == list(prod["symbol_id"])
                   and list(r["usable"]) == list(prod["usable_360"]) and list(r["eligible"]) == list(prod["row_eligible"]))
        recs.append(r[r["eligible"]])
    rec = pd.concat(recs, ignore_index=True)
    i = rec["event_id"].map(pos_of).to_numpy()
    H = np.array(rec["h"].tolist())
    strata = {"matches": len(sample), "eligible_rows": len(rec), "period_starts": int(rec.period_start.sum()),
              "with_<START>": int((H[:, 0] == START).sum()), "period_ends": int(rec.period_end.sum()),
              "repeated_timestamps": int(rec.repeated_ts.sum()), "companion_in_window": int(rec.companion_in_window.sum()),
              "history_event_without_360": int(rec.history_missing_360.sum()),
              **{f"rows_with_{c}": int(((H[:, 4] == CLASSES.index(c)) | (rec.target == CLASSES.index(c))).sum())
                 for c in ("50/50", "Goal Keeper", "Duel", "Shot", "Block", "Foul Committed")}}
    check(1, "60 complete Tier B matches rebuilt from raw events + three-sixty JSON (K1-K3, no K4, period 5 dropped, index order): "
             "observations identical", obs_ok, strata)
    check(1, f"rebuilt histories of all {len(rec)} eligible rows = RF input history; their own one-hot = RF design rows",
          np.array_equal(H, ids[i]) and np.array_equal(onehot(H), X[i]), len(rec))
    check(1, "rebuilt targets (class and target event id) = canonical targets",
          np.array_equal(rec["target"].to_numpy(), elig["target_id"].to_numpy()[i])
          and list(rec["target_event_id"]) == list(elig["target_event_id"].to_numpy()[i]), len(rec))
    check(1, "edge cases covered (period starts / ends, <START>, repeated timestamps, companions, missing 360, rare classes)",
          all(v > 0 for v in strata.values()), None)
    t2 = tb.copy()
    t2.loc[t2["seq_pos"] >= 150, "symbol_id"] = (t2.loc[t2["seq_pos"] >= 150, "symbol_id"] + 7) % 15
    early = tb["seq_pos"].to_numpy() < 150
    check(1, "adversarial: mutating every event at sequence position >= 150 leaves all earlier histories unchanged",
          np.array_equal(own_history(t2)[early], hist[early]), int(early.sum()))
    rec.drop(columns="h").to_csv(OUT / "raw_reconstruction_60_matches.csv", index=False)
    return ids, X, elig


# ============================================================================ 2 row identity
def section2(tb, elig, final, folds):
    split = json.loads(SPLIT.read_text())
    tier_b = set(split["development_match_ids"]) - set(split["pilot_match_ids"])
    check(2, "Tier B = development - pilot = 304 matches = dataset matches; 83 final-test ids disjoint from data and folds",
          tier_b == set(tb["match_id"]) and len(tier_b) == 304 and len(final) == 83 and not tier_b & final
          and not set(pd.read_parquet(DATASET, columns=["match_id"])["match_id"]) & final
          and not any((set(f["train_match_ids"]) | set(f["validation_match_ids"])) & final for f in folds))
    check(2, "690,147 eligible rows; 5 outer folds partition the 304 matches; Shot target support 7,212",
          len(elig) == 690_147 and sorted(m for f in folds for m in f["validation_match_ids"]) == sorted(tier_b)
          and all(not set(f["train_match_ids"]) & set(f["validation_match_ids"]) for f in folds)
          and int((elig["target_id"] == SHOT).sum()) == 7212, len(elig))
    fom = {int(m): f["fold_id"] for f in folds for m in f["validation_match_ids"]}
    fold = elig["match_id"].map(fom).to_numpy()
    proba = {}
    for key, path in PRED.items():
        o = pd.read_parquet(path)
        ok = (len(o) == 690_147 and o["event_id"].is_unique and np.array_equal(o["event_id"].to_numpy(), elig["event_id"].to_numpy())
              and np.array_equal(o["match_id"].to_numpy(), elig["match_id"].to_numpy())
              and np.array_equal(o["y"].to_numpy(), elig["target_id"].to_numpy()) and np.array_equal(o["fold_id"].to_numpy(), fold))
        check(2, f"{key} predictions: event id, match, target, fold identical element-wise to the canonical rows", ok)
        for m, k in MODELS.items():
            if k == key:
                proba[m] = o[[f"{m}__p{c}" for c in range(K)]].to_numpy()
        if key == "exp7":
            for r in (1, 2):
                proba[f"RF-H5_seed{r}"] = o[[f"RF-H5_seed{r}__p{c}" for c in range(K)]].to_numpy()
            check(2, "RF-H5 prediction file: 15 primary + 30 seed probability columns in canonical order p0..p14, float64",
                  [c for c in o.columns if c.startswith("RF-H5__p")] == [f"RF-H5__p{c}" for c in range(K)] and o.shape[1] == 4 + 45
                  and all(o[f"RF-H5__p{c}"].dtype == np.float64 for c in range(K)))
    freq = np.bincount(elig["target_id"], minlength=K) / len(elig)
    rp = proba["RF-H5"]
    check(2, "RF-H5 probabilities (3 seeds): finite, >= 0, row sums 1 (|dev| <= 1e-12); column means track class frequencies "
             "(|diff| < 0.01: class order not permuted)",
          all(np.isfinite(proba[m]).all() and (proba[m] >= 0).all() and np.abs(proba[m].sum(1) - 1).max() <= 1e-12
              for m in ("RF-H5", "RF-H5_seed1", "RF-H5_seed2")) and np.abs(rp.mean(0) - freq).max() < 0.01,
          float(np.abs(rp.mean(0) - freq).max()))
    return proba, fold


# ============================================================================ 3 mathematics on the production forests
def train_rows(match: np.ndarray, ms) -> np.ndarray:
    return np.flatnonzero(np.isin(match, list(ms)))


def section3(ids, X, y, match, fold, folds, proba):
    outer = sorted(CK.rglob("*_outer_*.done.npz"))
    check(3, "15 outer-refit forests found (5 folds x 3 seeds)", len(outer) == 15, len(outer))
    stats = {"pred_max_abs": 0.0, "argmax_mismatch": 0, "argmax_mismatch_not_near_tie": 0, "alignment_max_abs": 0.0, "classes_ok": True,
             "root_ok": True, "trees": 0, "imp_max_abs": 0.0, "nodes_checked": 0, "count_max_rel": 0.0, "distinct_ok": True,
             "gini_max_abs": 0.0, "thr_ok": True, "internal_ok": True, "leaf_min_ok": True, "depth_ok": True,
             "min_global_improvement": np.inf, "leaf_reasons": {"max_depth": 0, "below_min_samples_split": 0, "pure": 0,
                                                                 "split_search_exhausted": 0}, "vote_differs": 0, "softmax_differs": 0}
    cand = {c["name"]: c for c in CFG["random_forest"]["candidates"]}
    rng = np.random.default_rng(5)
    for path in outer:
        meta, a = load_fit(path)
        f, rep = int(path.name[1]), int(path.name.split("_r")[-1].split(".")[0])
        F = Forest(a)
        c = cand[meta["candidate"]["name"]]
        stats["classes_ok"] &= np.array_equal(F.classes, np.arange(K)) and F.B == c["n_estimators"]
        fo = next(x for x in folds if x["fold_id"] == f)
        va = np.flatnonzero(fold == f)
        tr = train_rows(match, fo["train_match_ids"])
        # (a) own traversal + averaging on all validation rows, cached by unique history
        code = ids[va] @ (16 ** np.arange(4, -1, -1))
        u, first, inv = np.unique(code, return_index=True, return_inverse=True)
        pu = F.proba(X[va][first])
        own = pu[inv]
        stored = proba["RF-H5" if rep == 0 else f"RF-H5_seed{rep}"][va]
        stats["pred_max_abs"] = max(stats["pred_max_abs"], float(np.abs(own - stored).max()))
        mism = own.argmax(1) != stored.argmax(1)
        srt = np.sort(own, axis=1)
        stats["argmax_mismatch"] += int(mism.sum())
        stats["argmax_mismatch_not_near_tie"] += int((mism & (srt[:, -1] - srt[:, -2] > 1e-12)).sum())
        sub = rng.choice(len(va), 2000, replace=False)                  # alignment of the cached computation
        stats["alignment_max_abs"] = max(stats["alignment_max_abs"], float(np.abs(F.proba(X[va][sub]) - stored[sub]).max()))
        if rep == 0 and f == 0:
            votes = np.zeros((len(u), K))
            for b in range(F.B):
                votes[np.arange(len(u)), F.value[F.route(b, X[va][first])[0]].argmax(1)] += 1
            stats["vote_differs"] = int((np.abs(votes / F.B - pu).max(1) > 1e-9).sum())
            sm = np.exp(pu) / np.exp(pu).sum(1, keepdims=True)
            stats["softmax_differs"] = int((np.abs(sm - pu).max(1) > 1e-6).sum())
            stats["n_unique_histories_fold0"] = int(len(u))
        # (b) bootstrap re-draws of every tree: root weight, distinct rows, root class fractions
        n = len(tr)
        ytr = y[tr]
        xtr = X[tr]
        for b in range(F.B):
            w = np.bincount(np.random.RandomState(int(F.rs[b])).randint(0, n, n), minlength=n)
            r0 = F.off[b]
            root = np.bincount(ytr, weights=w, minlength=K) / n
            stats["root_ok"] &= bool(F.w[r0] == n and F.n[r0] == (w > 0).sum() and np.abs(F.value[r0] - root).max() < 1e-12)
            stats["trees"] += 1
        # (c) own mean decrease in impurity vs stored sklearn feature_importances_
        per = []
        for b in range(F.B):
            nodes = np.arange(F.off[b], F.off[b + 1])
            it = nodes[F.left[nodes] != -1]
            if len(it) == 0:
                continue
            d = F.w[it] * F.imp[it] - F.w[F.left[it]] * F.imp[F.left[it]] - F.w[F.right[it]] * F.imp[F.right[it]]
            v = np.bincount(F.feat[it], weights=d, minlength=79)
            per.append(v / v.sum() if v.sum() > 0 else v)
        mi = np.mean(per, axis=0)
        mi = mi / mi.sum()
        stats["imp_max_abs"] = max(stats["imp_max_abs"], float(np.abs(mi - a["feature_importances"]).max()))
        # (d) full node reconstruction of representative trees (first 2 + 1 random) of every forest
        msl = int(c["min_samples_leaf"])
        mss = max(2, 2 * msl)
        maxd = c["max_depth"] if c["max_depth"] is not None else 10 ** 9
        for b in sorted({0, 1, int(rng.integers(2, F.B))}):
            w = np.bincount(np.random.RandomState(int(F.rs[b])).randint(0, n, n), minlength=n).astype(float)
            keep = np.flatnonzero(w > 0)
            xb, yb, wb = xtr[keep], ytr[keep], w[keep]
            _, visits = F.route(b, xb, all_nodes=True)
            s, e = F.off[b], F.off[b + 1]
            cnt = np.zeros((e - s, K))
            dist = np.zeros(e - s, dtype=np.int64)
            depth = np.full(e - s, -1)
            for d_, (rows_, nodes_) in enumerate(visits):
                np.add.at(cnt, (nodes_ - s, yb[rows_]), wb[rows_])
                np.add.at(dist, nodes_ - s, 1)
                depth[np.unique(nodes_ - s)] = d_
            W = cnt.sum(1)
            reached = W > 0
            stats["nodes_checked"] += int(reached.sum())
            stats["distinct_ok"] &= bool(np.array_equal(dist[reached], F.n[s:e][reached]) and np.allclose(W[reached], F.w[s:e][reached], rtol=0, atol=1e-6))
            pv = cnt[reached] / W[reached, None]
            stats["count_max_rel"] = max(stats["count_max_rel"], float(np.abs(pv - F.value[s:e][reached]).max()))
            g = 1 - (pv ** 2).sum(1)
            stats["gini_max_abs"] = max(stats["gini_max_abs"], float(np.abs(g - F.imp[s:e][reached]).max()))
            loc = np.arange(e - s)
            internal = loc[F.left[s:e] != -1]
            lf, rt = F.left[s:e][internal] - s, F.right[s:e][internal] - s
            stats["thr_ok"] &= bool((F.thr[s:e][internal] == 0.5).all())
            stats["internal_ok"] &= bool((dist[internal] >= mss).all() and (depth[internal] < maxd).all() and (F.imp[s:e][internal] > 0).all())
            gimp = (W[internal] * F.imp[s:e][internal] - W[lf] * F.imp[s:e][lf] - W[rt] * F.imp[s:e][rt]) / W[0]
            stats["min_global_improvement"] = min(stats["min_global_improvement"], float(gimp.min()) if len(gimp) else np.inf)
            leaves = loc[F.left[s:e] == -1]
            stats["leaf_min_ok"] &= bool((dist[leaves] >= msl).all())
            stats["depth_ok"] &= bool(depth.max() <= maxd and depth.max() == F.depth[b])
            for lv in leaves:
                if depth[lv] >= maxd:
                    stats["leaf_reasons"]["max_depth"] += 1
                elif dist[lv] < mss:
                    stats["leaf_reasons"]["below_min_samples_split"] += 1
                elif F.imp[s + lv] <= 1e-7:
                    stats["leaf_reasons"]["pure"] += 1
                else:
                    stats["leaf_reasons"]["split_search_exhausted"] += 1
        print(f"  forest {path.name}: done", flush=True)
    check(3, "own traversal (x_j <= threshold -> left, float32 x) + averaging of stored leaf fractions over B trees reproduces the "
             "stored probabilities of all 15 forests on all 690,147 rows each seed (|dp| <= 1e-12)", stats["pred_max_abs"] <= 1e-12,
          stats["pred_max_abs"])
    check(3, "unique-history caching preserves row alignment (2,000 rows per forest recomputed without caching)",
          stats["alignment_max_abs"] <= 1e-12, stats["alignment_max_abs"])
    check(3, "own argmax of the recomputed probabilities = argmax of the stored probabilities (mismatches only at exact ties)",
          stats["argmax_mismatch_not_near_tie"] == 0, {"mismatch": stats["argmax_mismatch"]})
    check(3, "all 15 forests: classes_ = canonical ids 0..14 (column c = class id c), B = 200 trees", stats["classes_ok"])
    check(3, f"bootstrap of all {stats['trees']} trees re-drawn from the stored per-tree random states "
             "(RandomState(rs).randint(0, N, N)): root weight = N, root distinct rows = distinct draws, root class fractions = "
             "multiplicity-weighted class shares (< 1e-12)", stats["root_ok"] and stats["trees"] == 3000, stats["trees"])
    check(3, "own mean decrease in Gini impurity (sum of W_A G(A) - W_L G(A_L) - W_R G(A_R) per feature, normalised per tree, "
             "averaged, normalised) = stored feature_importances_ of all 15 forests (< 1e-12)", stats["imp_max_abs"] < 1e-12, stats["imp_max_abs"])
    check(3, f"representative trees, {stats['nodes_checked']} nodes: multiplicity-weighted class counts routed through the tree = "
             "stored fractions x weighted size (< 1e-12); distinct rows = n_node_samples; weights = weighted_n_node_samples",
          stats["count_max_rel"] < 1e-12 and stats["distinct_ok"], stats["count_max_rel"])
    check(3, "Gini impurity 1 - sum_c p_c^2 recomputed from the routed weighted counts = stored impurity (< 1e-12)",
          stats["gini_max_abs"] < 1e-12, stats["gini_max_abs"])
    check(3, "every split threshold = 0.5 (binary one-hot); internal nodes: distinct rows >= max(2, 2*min_samples_leaf), depth < max_depth, "
             "impurity > 0; leaves: distinct rows >= min_samples_leaf; tree depth = stored max_depth <= limit",
          stats["thr_ok"] and stats["internal_ok"] and stats["leaf_min_ok"] and stats["depth_ok"])
    check(3, "globally weighted impurity decrease (W_A / W_root)[G(A) - W_L/W_A G(A_L) - W_R/W_A G(A_R)] >= -1e-7 at every internal "
             "node (min_impurity_decrease = 0)", stats["min_global_improvement"] >= -1e-7, stats["min_global_improvement"])
    check(3, "leaf termination reasons (split_search_exhausted = no valid split among the features examined; not verifiable "
             "without the per-node feature draws)", True, stats["leaf_reasons"], evidence="independent")
    check(3, "probability averaging differs from hard voting, and the stored probabilities are not a softmax of the averages "
             "(fold 0, unique histories)", stats["vote_differs"] > 0 and stats["softmax_differs"] > 0,
          {"rows_vote_differs": stats["vote_differs"], "rows_softmax_differs": stats["softmax_differs"],
           "unique": stats.get("n_unique_histories_fold0")})
    return stats


# ============================================================================ 4 nested CV
def section4(X, y, match, folds):
    fl = pd.read_csv(RES / "fit_log.csv")
    sc = pd.read_csv(RES / "inner_cv_scores.csv")
    ch = pd.read_csv(RES / "hyperparameter_choices.csv")
    cands = CFG["random_forest"]["candidates"]
    base = int(CFG["training"]["seed"])
    check(4, "fit log: 5 x 4 x 8 = 160 inner fits + 5 x 3 = 15 outer refits = 175", len(fl) == 175 and (fl.stage == "inner").sum() == 160)
    bad_seed, bad_rows, worst, zeros_ok = [], [], 0.0, True
    own_scores = {}
    for f in folds:
        fid = f["fold_id"]
        inner = [g for g in folds if g["fold_id"] != fid]
        for ci, c in enumerate(cands):
            tot, cnt, z = 0.0, 0, 0
            for h in inner:
                key = f"f{fid}_inner{h['fold_id']}_{c['name']}_r0"
                meta, a = load_fit(CK / f"fold{fid}" / f"{key}.done.npz")
                itr = [m for g in inner if g is not h for m in g["validation_match_ids"]]
                tr, hv = train_rows(match, itr), train_rows(match, h["validation_match_ids"])
                assert not set(itr) & set(f["validation_match_ids"]) and not set(itr) & set(h["validation_match_ids"])
                if meta["seed"] != seed_of(base, fid, h["fold_id"] + 1, ci, 0):
                    bad_seed.append(key)
                if (meta["identifiers"]["train_rows_sha256"] != hashlib.sha256(tr.astype(np.int64).tobytes()).hexdigest()
                        or meta["identifiers"]["eval_rows_sha256"] != hashlib.sha256(hv.astype(np.int64).tobytes()).hexdigest()):
                    bad_rows.append(key)
                pt = a["p_true"]
                tot += float(nll(pt).sum())
                cnt += len(pt)
                z += int((pt == 0).sum())
            own = tot / cnt
            own_scores[(fid, ci)] = own
            s = sc[(sc.fold_id == fid) & (sc.candidate == c["name"])].iloc[0]
            worst = max(worst, 0.0 if (np.isinf(own) and np.isinf(s.pooled_inner_log_loss)) else abs(own - s.pooled_inner_log_loss))
            zeros_ok &= int(s.inner_true_class_zero_rows) == z
        sel = min((round(own_scores[(fid, ci)], 12), ci) for ci in range(len(cands)))[1]
        chf = ch[ch.fold_id == fid].iloc[0]
        check(4, f"fold {fid}: selection recomputed from the stored inner predictions (min pooled unclipped inner LL, ties -> lower index) "
                 f"= {cands[sel]['name']}", int(chf.candidate_index) == sel,
              {c["name"]: own_scores[(fid, i)] for i, c in enumerate(cands)})
        tr = train_rows(match, f["train_match_ids"])
        va = train_rows(match, f["validation_match_ids"])
        for rep in range(3):
            key = f"f{fid}_outer_{cands[sel]['name']}_r{rep}"
            meta, _ = load_fit(CK / f"fold{fid}" / f"{key}.done.npz")
            if meta["seed"] != seed_of(base, fid, 0, sel, rep):
                bad_seed.append(key)
            if (meta["identifiers"]["train_rows_sha256"] != hashlib.sha256(tr.astype(np.int64).tobytes()).hexdigest()
                    or meta["identifiers"]["eval_rows_sha256"] != hashlib.sha256(va.astype(np.int64).tobytes()).hexdigest()
                    or meta["n_train_rows"] != len(tr) or meta["bootstrap_sample_size"] != len(tr)):
                bad_rows.append(key)
    check(4, "pooled inner log loss (canonical unclipped, +inf allowed) and true-class zero counts of all 40 (fold, candidate) pairs "
             "recomputed from the stored per-row inner predictions = inner_cv_scores.csv (< 1e-12)", worst < 1e-12 and zeros_ok, worst)
    check(4, "every fit's random_state = SeedSequence([20261123, outer, inner+1 | 0, candidate, replicate]) (own derivation)", not bad_seed, bad_seed[:5])
    check(4, "every fit's training and evaluation row sets = own match-level reconstruction (inner: 3 inner folds / held fold; "
             "outer: all outer-training rows / outer-validation rows); bootstrap pool m = N_train", not bad_rows, bad_rows[:5])
    da = pd.read_csv(RES / "data_access_audit.csv")
    check(4, "data-access audit: no data set except the outer-validation prediction touches outer validation; none touches final test",
          not da[da.purpose != "outer_validation_predict"].touches_outer_validation.any() and not da.touches_final_test.any(), len(da))
    # fresh refits (sklearn as the object under test, parameters from the configuration, own seed derivation)
    from sklearn.ensemble import RandomForestClassifier
    sh = CFG["random_forest"]["shared"]
    re = []
    for fid, h, ci in ((1, None, int(ch[ch.fold_id == 1].candidate_index.iloc[0])), (3, 0, 0)):
        f = next(x for x in folds if x["fold_id"] == fid)
        c = cands[ci]
        if h is None:
            key, tr, ev, seed = f"f{fid}_outer_{c['name']}_r0", train_rows(match, f["train_match_ids"]), train_rows(match, f["validation_match_ids"]), seed_of(base, fid, 0, ci, 0)
        else:
            inner = [g for g in folds if g["fold_id"] != fid]
            hh = next(g for g in inner if g["fold_id"] == h)
            key = f"f{fid}_inner{h}_{c['name']}_r0"
            tr = train_rows(match, [m for g in inner if g is not hh for m in g["validation_match_ids"]])
            ev, seed = train_rows(match, hh["validation_match_ids"]), seed_of(base, fid, h + 1, ci, 0)
        t0 = time.perf_counter()
        m = RandomForestClassifier(n_estimators=c["n_estimators"], max_depth=c["max_depth"], min_samples_leaf=c["min_samples_leaf"],
                                   max_features=c["max_features"], random_state=seed, n_jobs=int(CFG["training"]["n_jobs"]), **sh).fit(X[tr], y[tr])
        m.n_jobs = 1
        p = m.predict_proba(X[ev])
        meta, a = load_fit(CK / f"fold{fid}" / f"{key}.done.npz")
        same = np.array_equal(p[np.arange(len(ev)), y[ev]], a["p_true"]) and (h is not None or np.array_equal(p, a["proba"]))
        re.append({"fit": key, "bit_identical": bool(same), "seconds": round(time.perf_counter() - t0, 1)})
        del m
    check(4, "two fresh refits (one outer primary, one inner) reproduce the stored predictions bit-identically", all(r["bit_identical"] for r in re), re)
    pop = pd.read_csv(RES / "training_population.csv")
    check(4, "training population: every outer forest's bootstrap pool = all outer-training rows (no early-stopping hold-out); "
             "mean distinct share per tree ~ 1 - (1 - 1/N)^N", bool((pop.early_stopping_holdout == 0).all()
                                                                    and (np.abs(pop.distinct_rows_per_tree_mean_share - 0.632) < 0.002).all()),
          pop[["fold_id", "train_rows_available_to_forest", "distinct_rows_per_tree_mean_share"]].to_dict("records"))


# ============================================================================ 5 metrics
def metrics(y, p):
    n = len(y)
    d = p.argmax(1)
    cm = np.bincount(y * K + d, minlength=K * K).reshape(K, K)
    tp, sup, prd = np.diag(cm).astype(float), cm.sum(1).astype(float), cm.sum(0).astype(float)
    prec = np.divide(tp, prd, out=np.zeros(K), where=prd > 0)
    rec = np.divide(tp, sup, out=np.zeros(K), where=sup > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(K), where=(prec + rec) > 0)
    oh = np.zeros_like(p)
    oh[np.arange(n), y] = 1
    o = np.argsort(-p[:, SHOT], kind="stable")
    s, t = p[o, SHOT], (y[o] == SHOT).astype(float)
    tpc, fpc = np.cumsum(t), np.cumsum(1 - t)
    last = np.r_[np.flatnonzero(np.diff(s) != 0), n - 1]
    tpc, fpc = tpc[last], fpc[last]
    ap = float(np.sum(np.diff(np.r_[0, tpc / tpc[-1]]) * tpc / (tpc + fpc)))
    return {"log_loss": float(nll(p[np.arange(n), y]).mean()), "brier": float(((p - oh) ** 2).sum(1).mean()),
            "accuracy": float(tp.sum() / n), "macro_f1": float(f1.mean()), "weighted_f1": float((f1 * sup).sum() / n),
            "shot_average_precision": ap, "shot_recall": float(rec[SHOT]), "shot_precision": float(prec[SHOT]),
            "shot_tp": int(tp[SHOT]), "shot_predicted": int(prd[SHOT]), "shot_support": int(sup[SHOT])}, cm, prec, rec, f1, sup


def close(a, b, tol=1e-9, rel=0.0):
    """Equality for audit purposes: equal infinities (same sign) agree; NaN agrees only with NaN
    (both implementations undefined); otherwise |a - b| < tol + rel * |b|."""
    a, b = float(a), float(b)
    if np.isnan(a) or np.isnan(b):
        return bool(np.isnan(a) and np.isnan(b))
    if np.isinf(a) or np.isinf(b):
        return a == b
    return abs(a - b) < tol + rel * abs(b)


def percentile_inf(x: np.ndarray, q: float) -> float:
    """Linear-interpolation percentile (numpy's default) that returns the common value when both
    bracketing order statistics are equal, including +inf (numpy gives NaN there: inf - inf)."""
    v = np.sort(np.asarray(x, dtype=float))
    h = (len(v) - 1) * q / 100.0
    lo, hi = int(np.floor(h)), int(np.ceil(h))
    if v[lo] == v[hi]:
        return float(v[lo])
    return float(v[lo] + (h - lo) * (v[hi] - v[lo]))


def masked_bootstrap(mult: np.ndarray, S: np.ndarray, nm: np.ndarray) -> np.ndarray:
    """Delta* = sum_m a_m S_m / sum_m a_m N_m with the convention 0 * inf = 0 (a match drawn 0 times
    contributes nothing), unlike a plain matrix product, which gives NaN for 0 * inf."""
    out = np.empty(len(mult))
    for r, a in enumerate(mult):
        k = a > 0
        out[r] = float((a[k] * S[k]).sum() / (a[k] * nm[k]).sum())
    return out


def section5(y, fold, proba):
    mc = pd.read_csv(RES / "model_comparison.csv").set_index("model")
    bf = pd.read_csv(RES / "metrics_by_fold.csv").set_index(["model", "fold_id"])
    pc = pd.read_csv(RES / "per_class_metrics.csv").set_index(["model", "class_id"])
    cmt = pd.read_csv(RES / "confusion_matrices.csv")
    keys = ["log_loss", "brier", "accuracy", "macro_f1", "weighted_f1", "shot_average_precision", "shot_recall", "shot_precision"]
    rows, ok, ok_f, sk = [], True, True, 0.0
    for m in MODELS:
        p = proba[m]
        mt, cm, prec, rec, f1, sup = metrics(y, p)
        rows.append({"model": m, **mt})
        ok &= all(close(mt[k], mc.at[m, k]) for k in keys)
        if np.isfinite(mt["log_loss"]):
            sk = max(sk, abs(mt["log_loss"] - log_loss(y, p, labels=list(range(K)))))
        sk = max(sk, abs(mt["macro_f1"] - f1_score(y, p.argmax(1), labels=list(range(K)), average="macro", zero_division=0)),
                 abs(mt["weighted_f1"] - f1_score(y, p.argmax(1), labels=list(range(K)), average="weighted", zero_division=0)),
                 abs(mt["shot_average_precision"] - average_precision_score(y == SHOT, p[:, SHOT])))
        q = pc.loc[m]
        ok &= all(float(np.abs(q[c].to_numpy() - v).max()) < 1e-9 for c, v in (("precision", prec), ("recall", rec), ("f1", f1), ("support", sup)))
        cmm = cmt[cmt.model == m].pivot(index="true_class", columns="predicted_class", values="count").loc[CLASSES, CLASSES].to_numpy()
        ok &= bool(np.array_equal(cmm, cm))
        for f in range(5):
            s = fold == f
            mf = metrics(y[s], p[s])[0]
            ok_f &= all(close(mf[k], bf.loc[(m, f), k]) for k in keys if k != "shot_precision")
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "metrics_recomputed.csv", index=False)
    check(5, "pooled metrics, per-class precision/recall/F1/support and confusion matrices of all 11 models recomputed (own NumPy) = "
             "stored tables (< 1e-9; +inf equal to +inf)", ok)
    check(5, "per-fold metrics of all 11 models recomputed = stored (< 1e-9)", ok_f)
    check(5, "own implementations agree with scikit-learn (finite log losses, macro/weighted F1, average precision; < 1e-9)", sk < 1e-9, sk)
    ref = {"logistic_F0": (1.15850, 0.6505, 0.1004, 0.5497, 0.0336), "markov2": (1.06807, 0.6659, 0.1204, 0.5731, 0.0527),
           "XGB-H2": (1.06761, 0.6659, 0.1208, 0.5731, 0.0529), "XGB-H5": (1.05185, 0.6668, 0.1325, 0.5778, 0.0769),
           "MLR-H5": (1.10297, 0.6491, 0.1219, 0.5579, 0.0585), "MLP-H5": (1.05267, 0.6668, 0.1302, 0.5762, 0.0757),
           "LSTM-H5": (1.05147, 0.6669, 0.1298, 0.5767, 0.0808)}
    tt = t.set_index("model")
    dev = {m: max(abs(round(tt.at[m, "log_loss"], 5) - v[0]), *(abs(round(tt.at[m, k], 4) - v[j + 1]) for j, k in
                  enumerate(("accuracy", "macro_f1", "weighted_f1", "shot_average_precision")))) for m, v in ref.items()}
    check(5, "researcher's rounded reference table reproduced for the 7 comparators (35 values equal after rounding)",
          all(v < 1e-9 for v in dev.values()), dev)
    shot = {"XGB-H5": 12, "MLR-H5": 1, "MLP-H5": 13, "LSTM-H5": 28, "markov2": 0, "XGB-H2": 0, "logistic_F0": 0}
    check(5, "Shot support 7,212 for every model; correct-Shot counts of the comparators reproduced",
          all(int(tt.at[m, "shot_support"]) == 7212 for m in MODELS) and all(int(tt.at[m, "shot_tp"]) == v for m, v in shot.items()),
          {m: int(tt.at[m, "shot_tp"]) for m in list(shot) + [NAME]})
    print(t[["model", "log_loss", "brier", "accuracy", "macro_f1", "weighted_f1", "shot_average_precision", "shot_tp", "shot_predicted"]].round(5).to_string())
    return t


# ============================================================================ 6 bootstrap
def section6(y, match, fold, proba):
    mids, inv = np.unique(match, return_inverse=True)
    rng = np.random.default_rng(7)
    mult = np.stack([np.bincount(rng.integers(0, len(mids), len(mids)), minlength=len(mids)) for _ in range(1000)]).astype(float)
    nm = np.bincount(inv, minlength=len(mids)).astype(float)
    pdiff = pd.read_csv(RES / "paired_differences.csv")
    pdiff = pdiff[pdiff.metric == "log_loss"].set_index("reference")
    sens = pd.read_csv(RES / "paired_differences_clipped_sensitivity.csv")
    sens = sens[sens.model == NAME].set_index("reference")
    rows, worst, worst_s = [], 0.0, 0.0
    lr = nll(proba[NAME][np.arange(len(y)), y])
    lrc = -np.log(np.clip(proba[NAME][np.arange(len(y)), y], EPS, 1 - EPS))
    for refm in PRIMARY + SECONDARY + ["markov1", "XGB-F0"]:
        lm = nll(proba[refm][np.arange(len(y)), y])
        for conv, a in (("canonical", lr), ("clipped_sensitivity", lrc)):
            with np.errstate(invalid="ignore"):
                d = a - lm
                S = np.bincount(inv, weights=d, minlength=len(mids))
                boot = (mult @ S) / (mult @ nm)
            delta = float(d.mean())
            lo, hi = np.nanpercentile(boot, 2.5), np.nanpercentile(boot, 97.5)
            fd = [float(d[fold == f].mean()) for f in range(5)]
            mb = masked_bootstrap(mult, S, nm)
            rows.append({"reference": refm, "convention": conv, "difference": delta, "relative_percent": 100 * delta / float(lm.mean()),
                         "ci_low": lo, "ci_high": hi, "folds_favouring_rf": int(sum(v < 0 for v in fd)),
                         "folds_favouring_reference": int(sum(v > 0 for v in fd)),
                         "ci_low_masked_0inf": percentile_inf(mb, 2.5), "ci_high_masked_0inf": percentile_inf(mb, 97.5),
                         "share_infinite_replicates_masked": float(np.isinf(mb).mean())})
            st = pdiff.loc[refm] if conv == "canonical" else sens.loc[refm]
            err = max(0.0 if close(delta, st.difference) else np.inf, 0.0 if close(lo, st.ci_low) else np.inf,
                      0.0 if close(hi, st.ci_high) else np.inf,
                      abs(int(rows[-1]["folds_favouring_rf"]) - int(st.folds_negative)))
            if conv == "canonical":
                worst = max(worst, err)
            else:
                worst_s = max(worst_s, err)
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "paired_differences_recomputed.csv", index=False)
    check(6, "paired match-level bootstrap (own: default_rng(7), 1,000 x integers(0, 304, 304) -> multiplicities; Delta* = "
             "sum a_m S_m / sum a_m N_m) of RF-H5 minus each comparator: difference, 95 % CI and fold signs = stored (< 1e-9)", worst < 1e-9, worst)
    check(6, "the same for the prespecified clipped-sensitivity convention = stored (< 1e-9)", worst_s < 1e-9, worst_s)
    can = t[t.convention == "canonical"]
    zm = np.unique(inv[np.isinf(lr)])                                    # matches containing a true-class zero
    exp_share = float((mult[:, zm] > 0).any(axis=1).mean())
    check(6, f"canonical convention with +inf per-match loss sums ({len(zm)} matches): the evaluation_v2 matrix-product bootstrap gives "
             "NaN CIs (0 x inf = NaN for matches drawn 0 times; stored and own computation agree). With 0 x inf = 0 the CI is "
             f"[finite, +inf]; share of infinite replicates = share of replicates drawing such a match ({exp_share:.3f}; "
             f"theory 1 - (1 - 1/304)^(304 x {len(zm)}) = {1 - (1 - 1 / len(mids)) ** (len(mids) * len(zm)):.3f})",
          bool(can.ci_low.isna().all() and np.isfinite(can.ci_low_masked_0inf).all() and np.isinf(can.ci_high_masked_0inf).all()
               and np.allclose(can.share_infinite_replicates_masked, exp_share)),
          can[["reference", "ci_low_masked_0inf", "ci_high_masked_0inf", "share_infinite_replicates_masked"]].round(6).to_dict("records"))
    print(t.round(6).to_string())
    seeds = []
    for r, m in ((0, NAME), (1, "RF-H5_seed1"), (2, "RF-H5_seed2")):
        a = nll(proba[m][np.arange(len(y)), y])
        seeds.append({"replicate": r, "log_loss": float(a.mean()), "true_class_zero_rows": int(np.isinf(a).sum()),
                      **{f"diff_vs_{x}": float(a.mean() - nll(proba[x][np.arange(len(y)), y]).mean()) for x in PRIMARY}})
    sr = pd.read_csv(RES / "seed_robustness.csv")
    check(6, "seed robustness (3 prespecified refit seeds) recomputed = stored", all(close(s["log_loss"], sr.pooled_log_loss[i]) for i, s in enumerate(seeds)),
          [round(s["log_loss"], 6) for s in seeds])
    pd.DataFrame(seeds).to_csv(OUT / "seed_comparisons.csv", index=False)


# ============================================================================ 7 decomposition and zero probabilities
def section7(y, cur, fold, proba):
    dec = pd.read_csv(RES / "decomposition_by_current_class.csv")
    out, ok = [], True
    for refm in PRIMARY + ["markov2"]:
        d = nll(proba[NAME][np.arange(len(y)), y]) - nll(proba[refm][np.arange(len(y)), y])
        total = float(d.mean())
        contrib = []
        for c in range(K):
            s = cur == c
            cc = float(d[s].sum() / len(y))
            contrib.append(cc)
            st = dec[(dec.reference == refm) & (dec.current_class_id == c)].iloc[0]
            ok &= close(cc, st.contribution, 1e-12) and int(st.n_rows) == int(s.sum())
            out.append({"reference": refm, "current_class": CLASSES[c], "n_rows": int(s.sum()), "mean_difference": float(d[s].mean()),
                        "contribution": cc})
        ok &= (not np.isfinite(total)) or abs(sum(contrib) - total) < 1e-12
    pd.DataFrame(out).to_csv(OUT / "decomposition_by_current_class_recomputed.csv", index=False)
    check(7, "decomposition by CURRENT class E_t: C_c = (N_c/N) mean_c(delta) recomputed = stored; sum_c C_c = Delta (< 1e-12)", ok)
    zd = pd.read_csv(RES / "zero_probability_diagnostics.csv")
    zok = True
    for m in (NAME, "RF-H5_seed1", "RF-H5_seed2"):
        p = proba[m]
        pt = p[np.arange(len(y)), y]
        st = zd[(zd.model == m) & (zd.fold_id == "pooled")].iloc[0]
        zok &= int(st.zero_entries) == int((p == 0).sum()) and int(st.true_class_zero_rows) == int((pt == 0).sum()) \
            and close(float(st.min_positive_entry), float(p[p > 0].min()), 0.0, 1e-12)   # CSV round-trip: relative 1e-12
    check(7, "zero-probability diagnostics (exact zero entries, true-class zeros, minimum positive probability) recomputed for 3 seeds",
          zok, {m: int(zd[(zd.model == m) & (zd.fold_id == "pooled")].true_class_zero_rows.iloc[0]) for m in (NAME, "RF-H5_seed1", "RF-H5_seed2")})
    others = [m for m in MODELS if m != NAME]
    check(7, "no comparator has a zero probability or a true-class probability below float64 eps (clipping cannot change them)",
          all((proba[m] > 0).all() and proba[m][np.arange(len(y)), y].min() > EPS for m in others))


# ============================================================================ 8 historical checksums
def section8():
    out = {}
    for key in ("baseline_results_dir", "experiment5_results_dir", "experiment5b_results_dir", "experiment6a_results_dir",
                "experiment6b_results_dir", "experiment6c_results_dir", "audit_6a_6b_dir", "audit_6c_dir"):
        d = ROOT / CFG[key]
        bad, n = [], 0
        for man in ("checksums.json", "checksums_supplementary.json"):
            if (d / man).exists():
                c = json.loads((d / man).read_text())
                c = c.get("files", c) if man == "checksums_supplementary.json" else c
                bad += [k for k, v in c.items() if sha_file(d / k) != v]
                n += len(c)
        out[CFG[key]] = {"files": n, "mismatches": bad}
    env = json.loads((RES / "environment.json").read_text())
    before = env["historical_verification"]["before"]["files"]
    now_ = {rel: sha_file(ROOT / rel) for rel in before}
    check(8, "all historical result directories: recorded checksums match (baselines, 5, 5B, 6A, 6B, 6C, both audits)",
          all(not v["mismatches"] and v["files"] > 0 for v in out.values()), {k.split("/")[-1]: v["files"] for k, v in out.items()})
    check(8, "historical predictions, model files and the canonical dataset unchanged since the start of the run",
          now_ == before, len(now_))


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    env, ident = section0()
    split = json.loads(SPLIT.read_text())
    final = set(split["final_test_match_ids"])
    table = pd.read_parquet(DATASET)
    if set(table["match_id"]) & final:
        raise SystemExit("final-test match in the canonical table")
    tb = table[table["tier"] == "tier_b"].reset_index(drop=True)
    folds = json.loads(FOLDS.read_text())["scenarioD15"]
    ids, X, elig = section1(tb, final, ident)
    proba, fold = section2(tb, elig, final, folds)
    y, match = elig["target_id"].to_numpy().astype(np.int64), elig["match_id"].to_numpy()
    section3(ids, X, y, match, fold, folds, proba)
    section4(X, y, match, folds)
    section5(y, fold, proba)
    section6(y, match, fold, proba)
    section7(y, ids[:, 4], fold, proba)
    section8()
    t = pd.DataFrame(CHECKS)
    t.to_csv(OUT / "audit_checks.csv", index=False)
    n_fail = int((t.result == "FAIL").sum())
    summary = {"checks": len(t), "pass": int((t.result == "PASS").sum()), "fail": n_fail, "seconds": round(time.time() - t0),
               "python": platform.python_version(), "verdict_of_checks": "PASS" if n_fail == 0 else "FAIL"}
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=1))
    files = {p.relative_to(RES).as_posix(): sha_file(p) for p in sorted(OUT.rglob("*")) if p.is_file()}
    (RES / "checksums_supplementary.json").write_text(json.dumps({"note": "independent audit outputs, written after checksums.json",
                                                                  "files": files}, indent=1))
    print(json.dumps(summary), flush=True)
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
