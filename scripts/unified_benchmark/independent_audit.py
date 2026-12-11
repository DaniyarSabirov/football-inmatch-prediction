"""I1: second, independent audit of the unified benchmark results.

Independent of ``src/unified_benchmark/evaluation.py``: every headline number of
``model_comparison.csv`` is recomputed from the raw prediction files with scikit-learn /
plain numpy, the manifest is rebuilt from the canonical task table, and protocol properties
are re-checked from the saved artefacts. Output: audit/independent_audit.csv (one row per check).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, log_loss

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts/unified_benchmark"))

from evaluate_all import CONFIGS, load_proba  # noqa: E402  (loading only: alignment + column order)

OUT = ROOT / "results/unified_benchmark_audit_2026-12-07"
K, SHOT = 15, 5
checks = []


def check(name, passed, detail=""):
    checks.append({"check": name, "passed": bool(passed), "detail": str(detail)[:500]})
    print(("PASS " if passed else "FAIL ") + name + (f" — {detail}" if detail else ""), flush=True)


def main() -> None:
    man = pd.read_parquet(OUT / "canonical_evaluation_manifest.parquet")
    y = man["target_class_id"].to_numpy()
    # ---------------- manifest vs canonical task table (independent rebuild of the row set)
    split = json.loads((ROOT / "results/markov_hmm_pilot/split_manifest.json").read_text())
    final_ids = {int(x) for x in split["final_test_match_ids"]}        # ids only; no final-test data is read
    check("no final-test match id in the evaluation manifest", not (set(man.match_id) & final_ids),
          f"{len(final_ids)} final-test ids known; overlap {len(set(man.match_id) & final_ids)}")
    check("manifest: 690,147 rows, 304 matches, 5 folds", len(man) == 690147 and man.match_id.nunique() == 304 and man.fold_id.nunique() == 5)
    check("manifest: every match in exactly one fold", (man.groupby("match_id").fold_id.nunique() == 1).all())
    check("manifest: window ends at the current event (e_t == current_class_id)", (man.e_t == man.current_class_id).all())
    check("manifest: <START> exactly at the window positions before the sequence start",
          all(((man[c] == 15) == (man.seq_pos < lag)).all() for c, lag in (("e_tm1", 1), ("e_tm2", 2), ("e_tm3", 3), ("e_tm4", 4))))
    # lag j of row (seq, t) must equal the current class of the canonical observation (seq, t - j); check on rows whose
    # predecessor is itself an evaluation row (predecessors without 360 are not in the manifest)
    key = dict(zip(zip(man.sequence_id, man.seq_pos), man.current_class_id))
    ok = n = 0
    for c, lag in (("e_tm1", 1), ("e_tm2", 2), ("e_tm3", 3), ("e_tm4", 4)):
        for sq, t, v in zip(man.sequence_id, man.seq_pos, man[c]):
            ref = key.get((sq, t - lag))
            if ref is not None:
                n += 1
                ok += ref == v
    check("manifest: every lag equals the class of the earlier observation (where that observation is a row)", ok == n, f"{ok}/{n}")
    check("manifest: target event differs from current event", (man.target_event_id != man.current_event_id).all())
    # ---------------- class order: canonical config == registry == manifest labels
    import yaml
    cfg = yaml.safe_load((ROOT / "configs/actions15_360current_v1.yaml").read_text())
    from src.unified_benchmark.registry import CLASSES
    check("class order: configs/actions15_360current_v1.yaml == registry CLASSES (15, Shot = 5)",
          list(cfg["classes"]) == list(CLASSES) and len(CLASSES) == K and CLASSES[SHOT] == "Shot", CLASSES)
    check("class order: manifest target/current names agree with their ids",
          (man.target_class == np.array(CLASSES)[man.target_class_id]).all()
          and (man.current_class == np.array(CLASSES)[man.current_class_id]).all())
    # ---------------- outer folds == experiment 2 folds file (read directly, not via data.py)
    fj = json.loads((ROOT / cfg["partition"]["folds_file"]).read_text())["scenarioD15"]   # experiment 2 partition of match ids
    fold_val = {int(f["fold_id"]): {int(m) for m in f["validation_match_ids"]} for f in fj}
    fold_tr = {int(f["fold_id"]): {int(m) for m in f["train_match_ids"]} for f in fj}
    man_val = {k: set(g.match_id.astype(int)) for k, g in man.groupby("fold_id")}
    check("folds: manifest validation matches == experiment-2 folds file", man_val == fold_val)
    check("folds: train and validation matches disjoint; union = 304 matches in every fold",
          all(not (fold_tr[k] & fold_val[k]) and len(fold_tr[k] | fold_val[k]) == 304 for k in fold_val))
    # ---------------- metrics recomputed with sklearn / numpy
    mc = pd.read_csv(OUT / "model_comparison.csv")
    allm = pd.read_csv(OUT / "tables/all_configurations_metrics.csv").set_index("config_id")
    for c in CONFIGS:                       # primary configurations AND all labelled variants / diagnostics
        p = load_proba(c, man)
        if p is None:
            check(f"{c[0]}: predictions present", False, "missing")
            continue
        row = allm.loc[c[0]]
        pt = p[np.arange(len(y)), y]
        n0 = int((pt == 0).sum())
        strict = np.inf if n0 else float(-np.mean(np.log(pt)))
        ok = (np.isinf(strict) and np.isinf(row.strict_nll)) or abs(strict - row.strict_nll) < 1e-12
        check(f"{c[0]}: strict log loss independently recomputed", ok and n0 == row.n_true_class_zero, f"{strict} vs {row.strict_nll}; zeros {n0}")
        check(f"{c[0]}: clipped log loss = sklearn.metrics.log_loss", abs(log_loss(y, p, labels=range(K)) - row.clipped_nll) < 1e-10)
        brier = float(((p - np.eye(K)[y]) ** 2).sum(1).mean())
        check(f"{c[0]}: Brier (unscaled) recomputed", abs(brier - row.brier) < 1e-12)
        d = p.argmax(1)
        check(f"{c[0]}: accuracy / macro-F1 / weighted-F1 = sklearn",
              abs(accuracy_score(y, d) - row.accuracy) < 1e-12
              and abs(f1_score(y, d, labels=range(K), average="macro", zero_division=0) - row.macro_f1) < 1e-12
              and abs(f1_score(y, d, labels=range(K), average="weighted", zero_division=0) - row.weighted_f1) < 1e-12)
        check(f"{c[0]}: Shot AP = sklearn", abs(average_precision_score(y == SHOT, p[:, SHOT]) - row.shot_ap) < 1e-12)
        check(f"{c[0]}: probabilities valid (finite, >= 0, rows sum to 1)",
              np.isfinite(p).all() and (p >= 0).all() and np.abs(p.sum(1) - 1).max() < 1e-9)
        del p
    mcp = mc.set_index(mc.model_family + "|" + mc.feature_configuration)
    check("model_comparison.csv has 22 primary configurations", len(mc) == 22, len(mc))
    # ---------------- training artefacts: folds, rows, seeds
    for fam in ("MLP", "LSTM", "RF"):
        for ft in ("H1", "H2"):
            for k in range(5):
                f = ROOT / f"data/interim/unified_benchmark_audit/training/{fam}_{ft}/fold{k}.json"
                if not f.exists():
                    check(f"{fam}-{ft} fold {k}: record present", False)
                    continue
                r = json.loads(f.read_text())
                z = np.load(f.with_suffix(".npz"))
                check(f"{fam}-{ft} fold {k}: validation rows = manifest fold rows",
                      np.array_equal(z["val_index"], np.flatnonzero(man.fold_id.to_numpy() == k)))
                # the record stores inner_log_loss rounded to 12 decimals; compare the INDEX with the argmin of the
                # unrounded per-candidate scores (ties -> earlier candidate), and the stored value to 1e-11
                scores = [s["pooled_inner_log_loss"] for s in r["inner_scores"]]
                best_i = int(np.argmin(scores))
                check(f"{fam}-{ft} fold {k}: selected candidate minimises pooled inner log loss",
                      r["selected_index"] == best_i and abs(r["inner_log_loss"] - scores[best_i]) < 1e-11,
                      f"selected {r['selected']['name']} (index {r['selected_index']}), argmin index {best_i}, {scores[best_i]}")
    # ---------------- no leakage in any fit: training/stopping matches vs held-out matches (MLP/LSTM/RF H1/H2)
    n_fits = n_bad = 0
    for fam in ("MLP", "LSTM", "RF"):
        for ft in ("H1", "H2"):
            for k in range(5):
                f = ROOT / f"data/interim/unified_benchmark_audit/training/{fam}_{ft}/fold{k}.json"
                if not f.exists():
                    continue
                for d in json.loads(f.read_text())["data_trace"]:
                    used = set(d["train_matches"]) | set(d.get("stop_matches", []))
                    key = d["key"]
                    if "_inner" in key:
                        h = int(key.split("_inner")[1].split("_")[0])
                        expected = fold_tr[k] - fold_val[h]
                    else:
                        expected = fold_tr[k]
                    n_fits += 1
                    n_bad += bool(used & fold_val[k]) or used != expected
    check("leakage: every MLP/LSTM/RF H1/H2 fit uses exactly the allowed matches (outer fold and held inner fold excluded)",
          n_fits > 0 and n_bad == 0, f"{n_fits} fits, {n_bad} violations")
    # ---------------- fast models: chosen hyperparameter = argmin of the recorded inner log loss
    for f in sorted((OUT / "tables/selection").glob("*.csv")):
        t = pd.read_csv(f)
        cols = [c for c in t.columns if c.startswith("inner_ll_")]
        if not cols:
            check(f"selection {f.stem}: no hyperparameter (closed form)", t["chosen"].isna().all() or len(t) == 5)
            continue
        vals = [float(c[len("inner_ll_"):]) for c in cols]
        best = [vals[int(np.argmin(r[cols].to_numpy(dtype=float)))] for _, r in t.iterrows()]
        check(f"selection {f.stem}: chosen value minimises inner log loss in all folds",
              np.allclose(best, t["chosen"].astype(float)), list(zip(best, t["chosen"])))
    # ---------------- bootstrap: independent re-implementation (own RNG) for two key comparisons
    sc = pd.read_csv(OUT / "statistical_comparison.csv")
    sc = sc[sc.metric == "strict_nll"]
    mids, inv = np.unique(man.match_id.to_numpy(), return_inverse=True)
    nrow = np.bincount(inv)
    rng = np.random.default_rng(123456)
    W = np.stack([np.bincount(rng.integers(0, len(mids), len(mids)), minlength=len(mids)) for _ in range(4000)])
    def per_match(cid):
        c = next(c for c in CONFIGS if c[0] == cid)
        p = load_proba(c, man)
        return np.bincount(inv, weights=-np.log(p[np.arange(len(y)), y]))
    for a_id, b_id in (("LSTM|H5", "XGB|H5"), ("RF|H5 reselect_mix1e-6", "XGB|H5"), ("MARKOV|H5", "MARKOV|H2")):
        da, db = per_match(a_id), per_match(b_id)
        point = (da.sum() - db.sum()) / len(y)
        reps = (W @ (da - db)) / (W @ nrow)
        lo, hi = np.percentile(reps, [2.5, 97.5])
        r = sc[(sc.model == a_id) & (sc.reference == b_id)].iloc[0]
        check(f"bootstrap {a_id} vs {b_id}: point exact, CI within 1e-4 of an independent 4000-replicate bootstrap",
              abs(point - r.difference) < 1e-12 and abs(lo - r.ci95_low) < 1e-4 and abs(hi - r.ci95_high) < 1e-4,
              f"point {point:.6g} vs {r.difference:.6g}; CI ({lo:.6g}, {hi:.6g}) vs ({r.ci95_low:.6g}, {r.ci95_high:.6g})")
    # ---------------- historical artefacts untouched (tree hashes vs pre-audit snapshot)
    post = OUT / "post_audit/repository_snapshot_post_audit.json"
    pre = OUT / "pre_audit/repository_snapshot_pre_audit.json"
    if post.exists():
        a, b = json.loads(pre.read_text()), json.loads(post.read_text())
        allowed_new = {"configs/unified_benchmark_audit_v1.yaml"}        # created by this audit (new, untracked)
        for key in ("historical_result_dirs", "data_files", "config_files", "development_raw_files"):
            if key in a:
                pre_k, post_k = a[key], b.get(key, {})
                changed = [k for k in pre_k if pre_k[k] != post_k.get(k)]
                added = sorted(set(post_k) - set(pre_k)) if isinstance(post_k, dict) else []
                check(f"integrity: {key}: every pre-audit entry unchanged; only audit-created entries added",
                      not changed and set(added) <= allowed_new, f"changed {changed[:5]}; added {added[:5]}")
    (OUT / "audit").mkdir(exist_ok=True)
    pd.DataFrame(checks).to_csv(OUT / "audit/independent_audit.csv", index=False)
    n_fail = sum(not c["passed"] for c in checks)
    print(f"{len(checks)} checks, {n_fail} failed")


if __name__ == "__main__":
    main()
