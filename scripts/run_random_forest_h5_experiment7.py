"""Experiment 7: Random Forest with a five-event history (RF-H5) on the canonical task
actions15_360current_v1.

Same rows (690,147), outer folds and five-event history as experiments 5 / 5B / 6A / 6B / 6C.
Final-test matches are never loaded. The canonical dataset, the stored predictions of experiments
5 / 5B / 6A / 6B / 6C and all historical result directories are read only and hash-verified before
and after the run. Every completed fit is committed atomically (``.npz``, no pickle); a restarted
run loads compatible completed fits and recomputes only missing ones.

Results are written to ``<output_dir>.partial`` and renamed to ``<output_dir>`` only after the
integrity audit and the checksums are complete. A lock file prevents two concurrent runs.

Usage (the full run is normally started by scripts/supervise_random_forest_h5_experiment7.py):
    .venv/bin/python scripts/run_random_forest_h5_experiment7.py --benchmark  # fold-0 INNER data only
    .venv/bin/python scripts/run_random_forest_h5_experiment7.py --smoke      # fold-0 INNER data only, seconds
    .venv/bin/python scripts/run_random_forest_h5_experiment7.py              # full run
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import logging
import pickle
import platform
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import sklearn  # noqa: E402
from build_canonical_task import raw_source_hashes  # noqa: E402
from run_logistic_h5_experiment6a import raw_verification  # noqa: E402  (6A's independent raw-JSON check, unchanged)
from run_xgboost_experiment5 import load_inputs  # noqa: E402  (experiment 5 loader, unchanged)

from src.sequence_models import canonical_baselines as cb  # noqa: E402
from src.sequence_models import logistic_h5_experiment as lh  # noqa: E402
from src.sequence_models import random_forest_h5_experiment as rh  # noqa: E402
from src.sequence_models import xgboost_experiment as xe  # noqa: E402
from src.sequence_models.canonical_task import CLASSES, K, TASK_VERSION  # noqa: E402
from src.sequence_models.event_history import PAD, HistoryRows, encode, history_ids, position_label  # noqa: E402
from src.sequence_models.experiment import environment_info, sha256_file, write_json  # noqa: E402
from src.sequence_models.splits import LeakageError  # noqa: E402
from src.sequence_models.xgboost_h2_experiment import sha256_array, source_digest  # noqa: E402

LOGGER = logging.getLogger("random_forest_h5_experiment7")
CONFIG = PROJECT_ROOT / "configs" / "random_forest_h5_experiment7_v1.yaml"
NAME = rh.FEATURE_SET
EXP5_MODELS = ["frequency", "markov1", "markov2", "logistic_F0", "XGB-F0", "XGB-H5"]
PRIOR_MODELS = EXP5_MODELS + ["XGB-H2", "MLR-H5", "MLP-H5", "LSTM-H5"]
PRIMARY_REFS = ["XGB-H5", "LSTM-H5", "MLP-H5", "MLR-H5"]
SECONDARY_REFS = ["XGB-H2", "markov2", "logistic_F0", "markov1", "XGB-F0"]
PAIRS = [(NAME, r) for r in PRIMARY_REFS + SECONDARY_REFS]
HIST_DIRS = ("baseline_results_dir", "experiment5_results_dir", "experiment5b_results_dir", "experiment6a_results_dir",
             "experiment6b_results_dir", "experiment6c_results_dir", "audit_6a_6b_dir", "audit_6c_dir")
HIST_FILES = ("experiment5_predictions", "experiment5b_predictions", "experiment6a_predictions", "experiment6b_predictions",
              "experiment6c_predictions")
MODEL_SOURCES = [PROJECT_ROOT / p for p in ("src/sequence_models/random_forest_h5_experiment.py", "src/sequence_models/event_history.py",
                                            "src/sequence_models/canonical_task.py")]
ALL_SOURCES = MODEL_SOURCES + [PROJECT_ROOT / p for p in (
    "src/sequence_models/xgboost_experiment.py", "src/sequence_models/evaluation_v2.py",
    "src/sequence_models/logistic_h5_experiment.py", "src/sequence_models/raw_history_check.py",
    "scripts/run_random_forest_h5_experiment7.py", "scripts/run_logistic_h5_experiment6a.py", "scripts/run_xgboost_experiment5.py",
    "scripts/supervise_random_forest_h5_experiment7.py", "scripts/verify_random_forest_h5_experiment7.py")]


# ============================================================================ historical artefacts
def historical_snapshot(cfg: dict) -> dict:
    out = {"directories": {}, "files": {}}
    for key in HIST_DIRS:
        d = PROJECT_ROOT / cfg[key]
        entry = {"mismatches": []}
        for manifest in ("checksums.json", "checksums_supplementary.json"):
            if (d / manifest).exists():
                c = json.loads((d / manifest).read_text())
                c = c.get("files", c) if manifest == "checksums_supplementary.json" else c
                entry["mismatches"] += [k for k, v in c.items() if sha256_file(d / k) != v]
                entry[f"{manifest}_sha256"] = sha256_file(d / manifest)
                entry[f"{manifest}_files"] = len(c)
        entry["readme_sha256"] = sha256_file(d / "README.md")
        entry["n_files"] = sum(1 for p in d.rglob("*") if p.is_file())
        entry["tree_sha256"] = hashlib.sha256("".join(f"{p.relative_to(d)}:{sha256_file(p)}\n" for p in sorted(d.rglob("*"))
                                                      if p.is_file()).encode()).hexdigest()
        out["directories"][cfg[key]] = entry
    for key in HIST_FILES:
        out["files"][cfg[key]] = sha256_file(PROJECT_ROOT / cfg[key])
    for rel in ("data/interim/canonical_task/actions15_360current_v1/observations.parquet",
                "data/interim/canonical_task/actions15_360current_v1/manifest.json",
                "data/interim/logistic_h5_experiment6a/fold_models_mlr_h5.npz",
                "data/interim/mlp_h5_experiment6b/fold_models_mlp_h5.npz", "data/interim/mlp_h5_experiment6b/fold_models_mlp_h5.pt",
                "data/interim/lstm_h5_experiment6c/fold_models_lstm_h5.npz", "data/interim/lstm_h5_experiment6c/fold_models_lstm_h5.pt"):
        out["files"][rel] = sha256_file(PROJECT_ROOT / rel)
    return out


def load_prior_predictions(cfg: dict, rows: HistoryRows, fold_of_row: np.ndarray) -> tuple[dict, list[dict]]:
    """Stored out-of-fold predictions of experiments 5, 5B, 6A, 6B and 6C, aligned row by row."""
    checks = []
    for label, d in (("experiment 5", cfg["experiment5_results_dir"]), ("experiment 6A", cfg["experiment6a_results_dir"]),
                     ("experiment 6B", cfg["experiment6b_results_dir"]), ("experiment 6C", cfg["experiment6c_results_dir"])):
        r = json.loads((PROJECT_ROOT / d / "task_manifest.json").read_text())["row_identity"]
        checks.append((f"{label} manifest: event-id hash equals this run's rows (n = {r['n_rows']})",
                       r["event_id_sha256"] == sha256_array(rows.event_id) and r["n_rows"] == len(rows.y), r["n_rows"]))
        checks.append((f"{label} manifest: target hash equals this run's targets", r["target_sha256"] == sha256_array(rows.y), None))
        checks.append((f"{label} manifest: fold-of-row hash equals this run's folds", r["fold_of_row_sha256"] == sha256_array(fold_of_row), None))
        if "feature_matrix_sha256" in r:
            checks.append((f"{label} manifest: five-event history hash equals this run's history",
                           r["feature_matrix_sha256"] == sha256_array(rows.ctx), None))
    proba = {}
    for label, key, models in (("experiment 5", "experiment5_predictions", EXP5_MODELS),
                               ("experiment 5B", "experiment5b_predictions", ["XGB-H2"]),
                               ("experiment 6A", "experiment6a_predictions", ["MLR-H5"]),
                               ("experiment 6B", "experiment6b_predictions", ["MLP-H5", "MLP-H5_seed1", "MLP-H5_seed2"]),
                               ("experiment 6C", "experiment6c_predictions", ["LSTM-H5", "LSTM-H5_seed1", "LSTM-H5_seed2"])):
        o = pd.read_parquet(PROJECT_ROOT / cfg[key])
        for col, ref in (("event_id", rows.event_id), ("match_id", rows.match_id), ("y", rows.y), ("fold_id", fold_of_row)):
            checks.append((f"{label} predictions: {col} identical row by row", np.array_equal(o[col].to_numpy(), ref), None))
        checks.append((f"{label} predictions: unique row ids", bool(o["event_id"].is_unique), len(o)))
        for m in models:
            proba[m] = o[[f"{m}__p{c}" for c in range(K)]].to_numpy()
            xe.check_probabilities(proba[m], float(cfg["evaluation"]["probability_tolerance"]))
    return proba, [{"check": c, "result": "PASS" if ok else "FAIL", "value": v} for c, ok, v in checks]


def inner_split_fold0(rows: HistoryRows, folds) -> tuple[np.ndarray, np.ndarray]:
    """Outer fold 0, held inner fold = first inner fold. Outer-validation rows never built."""
    f = folds[0]
    inner = [g for g in folds if g.fold_id != f.fold_id]
    held = inner[0]
    itr = [m for g in inner if g is not held for m in g.validation_match_ids]
    if (set(itr) | set(held.validation_match_ids)) & set(f.validation_match_ids):
        raise LeakageError("benchmark / smoke touched outer-validation matches")
    return np.flatnonzero(rows.mask(itr)), np.flatnonzero(rows.mask(held.validation_match_ids))


# ============================================================================ benchmark (fold-0 inner data only)
def benchmark(cfg: dict, rows: HistoryRows, folds, X: np.ndarray, art: Path) -> None:
    """Runtime / memory of every candidate for n_jobs in {4, 8}; fitted trees independent of
    n_jobs; predict_proba thread non-determinism; tree-count convergence (prefix forests of a
    400-tree fit) for the deepest candidates; dense vs sparse input. Inner data of outer fold 0
    only: the outer-validation rows of fold 0 are never built."""
    tr, hv = inner_split_fold0(rows, folds)
    y = rows.y
    shared = cfg["random_forest"]["shared"]
    report = {"note": "pre-freeze benchmark; inner split (outer fold 0, held = first inner fold) only; not a result",
              "n_train_rows": int(len(tr)), "n_eval_rows": int(len(hv)), "fits": []}
    for cand in cfg["random_forest"]["candidates"]:
        arrays = {}
        for nj in (4, 8):
            t0 = time.perf_counter()
            m = rh.make_forest(cand, shared, 1, nj).fit(X[tr], y[tr])
            fit_s = time.perf_counter() - t0
            p = rh.canonical_proba(m, X[hv])
            fa = rh.ForestArrays.from_model(m)
            arrays[nj] = (fa.sha256(), p)
            pt = p[np.arange(len(hv)), y[hv]]
            report["fits"].append({"candidate": cand["name"], "n_jobs": nj, "fit_seconds": fit_s, "maxrss_gb": rh.maxrss_gb(),
                                   **fa.complexity(), "inner_log_loss_unclipped": float(rh.nll_rows(pt).mean()),
                                   "true_class_zero_rows": int((pt == 0).sum()), "zero_entries": int((p == 0).sum()),
                                   "pickle_bytes": len(pickle.dumps(m, protocol=pickle.HIGHEST_PROTOCOL))})
            LOGGER.info("benchmark %s n_jobs=%d: %.1f s, %.0f nodes/tree, rss %.2f GB, LL %.5f, %d true-class zeros",
                        cand["name"], nj, fit_s, report["fits"][-1]["nodes_mean"],
                        rh.maxrss_gb(), report["fits"][-1]["inner_log_loss_unclipped"], report["fits"][-1]["true_class_zero_rows"])
            if nj == 8:
                m.n_jobs = 8
                pa, pb = m.predict_proba(X[hv]), m.predict_proba(X[hv])
                report["fits"][-1]["predict_proba_8_threads_max_abs_diff_vs_1_thread"] = float(np.abs(pa - p).max())
                report["fits"][-1]["predict_proba_8_threads_repeat_max_abs_diff"] = float(np.abs(pa - pb).max())
            del m
        report["fits"][-1]["trees_identical_n_jobs_4_vs_8"] = arrays[4][0] == arrays[8][0]
        report["fits"][-1]["proba_identical_n_jobs_4_vs_8"] = bool(np.array_equal(arrays[4][1], arrays[8][1]))
    # tree-count convergence: the first B trees of a 400-tree forest = the B-tree forest (same random_state)
    conv = []
    for name in ("C", "E", "G"):
        cand = next(c for c in cfg["random_forest"]["candidates"] if c["name"] == name)
        m = rh.make_forest({**cand, "n_estimators": 400}, shared, 1, 8).fit(X[tr], y[tr])
        acc, xv = np.zeros((len(hv), K)), X[hv]
        for b, est in enumerate(m.estimators_, start=1):
            pr = est.predict_proba(xv)
            acc[:, m.classes_] += pr
            if b in (25, 50, 100, 200, 300, 400):
                pt = (acc / b)[np.arange(len(hv)), y[hv]]
                conv.append({"candidate": name, "n_trees": b, "inner_log_loss_unclipped": float(rh.nll_rows(pt).mean()),
                             "inner_log_loss_clipped_sensitivity": float(rh.clipped_nll_rows(pt).mean()),
                             "true_class_zero_rows": int((pt == 0).sum()),
                             "log_loss_finite_rows": float(rh.nll_rows(pt[pt > 0]).mean())})
                LOGGER.info("convergence %s B=%d: %s", name, b, conv[-1])
        del m
    report["tree_count_convergence"] = conv
    # dense vs sparse (CSC) input on the same rows, candidate A (cheap)
    cand = cfg["random_forest"]["candidates"][0]
    md = rh.make_forest(cand, shared, 1, 8).fit(X[tr], y[tr])
    ms = rh.make_forest(cand, shared, 1, 8).fit(sp.csc_matrix(X[tr]), y[tr])
    report["dense_vs_sparse_candidate_A"] = {
        "trees_identical": rh.ForestArrays.from_model(md).sha256() == rh.ForestArrays.from_model(ms).sha256(),
        "proba_max_abs_diff": float(np.abs(rh.canonical_proba(md, X[hv]) - rh.canonical_proba(ms, sp.csr_matrix(X[hv]))).max())}
    LOGGER.info("dense vs sparse: %s", report["dense_vs_sparse_candidate_A"])
    fits = pd.DataFrame(report["fits"])
    for nj in (4, 8):
        per = fits[fits.n_jobs == nj].set_index("candidate")["fit_seconds"]
        # outer refits use ~4/3 the inner rows; fit time roughly linear in rows
        est = 5 * 4 * per.sum() + 5 * 3 * per.max() * 4 / 3
        report[f"estimated_hours_n_jobs_{nj}"] = est / 3600
        LOGGER.info("estimate n_jobs=%d: %.2f h (upper bound for refits: slowest candidate)", nj, est / 3600)
    write_json(art / "benchmark.json", report)


# ============================================================================ smoke test
def smoke(cfg: dict, rows: HistoryRows, folds, X: np.ndarray, art: Path) -> None:
    """Fold-0 INNER data only, 2 candidates with 10 trees: lifecycle / supervisor test."""
    tr, hv = inner_split_fold0(rows, folds)
    out = []
    for cand in (cfg["random_forest"]["candidates"][0], cfg["random_forest"]["candidates"][4]):
        c = {**cand, "n_estimators": 10}
        t0 = time.perf_counter()
        m = rh.make_forest(c, cfg["random_forest"]["shared"], 1, int(cfg["training"]["n_jobs"])).fit(X[tr], rows.y[tr])
        p = rh.canonical_proba(m, X[hv])
        rh.check_proba(p, float(cfg["evaluation"]["probability_tolerance"]))
        fa = rh.ForestArrays.from_model(m)
        out.append({"candidate": c, "seconds": time.perf_counter() - t0, "proba_shape": list(p.shape),
                    "array_predictor_bit_identical": bool(np.array_equal(fa.predict_proba(X[hv]), p)), "maxrss_gb": rh.maxrss_gb()})
        LOGGER.info("smoke %s: %s", c["name"], out[-1])
    write_json(art / "smoke_test.json", {"note": "technical smoke test; inner data of outer fold 0 only; not a result", "fits": out})


class _LazyForest:
    """Primary forest of one outer fold, loaded from its completed-fit checkpoint on first use;
    only one forest is held in memory at a time (``_CACHE``)."""

    _CACHE: dict = {}

    def __init__(self, path: Path, identifiers: dict):
        self.path, self.identifiers = path, identifiers

    def forest(self) -> rh.ForestArrays:
        if self._CACHE.get("path") != self.path:
            self._CACHE.clear()
            meta, arrays = rh.load_npz_checked(self.path, self.identifiers, self.path.name)
            self._CACHE.update(path=self.path, fa=rh.ForestArrays.from_arrays(arrays, "forest__"))
        return self._CACHE["fa"]

    def predict_proba(self, ids):
        return self.forest().predict_proba_ids(ids)


class _RowsView:
    def __init__(self, rows: HistoryRows, ids: np.ndarray):
        self.rows, self.ids, self.y, self.match_id = rows, ids, rows.y, rows.match_id

    def features(self, _name):
        return self.ids

    def mask(self, match_ids):
        return self.rows.mask(match_ids)


class _NestedView:
    feature_set = NAME

    def __init__(self, models):
        self.models = models


# ============================================================================ main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.captureWarnings(True)
    started = time.time()
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    cfg5 = yaml.safe_load((PROJECT_ROOT / cfg["experiment5_config"]).read_text(encoding="utf-8"))
    for key in ("bootstrap_replicates", "bootstrap_seed", "probability_tolerance", "permutation_repeats", "permutation_seed"):
        if cfg["evaluation"][key] != cfg5["evaluation"][key]:
            raise SystemExit(f"evaluation.{key} differs from experiment 5")
    if cfg["feature_set"] != {"name": NAME, "n_previous": 4, "n_columns": rh.N_INPUT}:
        raise SystemExit("feature_set in the configuration differs from the implementation")
    for c in cfg["random_forest"]["candidates"]:
        rh.validate_candidate(c)
    rh.validate_shared(cfg["random_forest"]["shared"])
    if int(cfg["training"]["predict_n_jobs"]) != 1:
        raise SystemExit("predict_n_jobs must be 1 (deterministic probability accumulation)")
    art = PROJECT_ROOT / cfg["artefact_dir"]
    art.mkdir(parents=True, exist_ok=True)
    mode = "smoke" if args.smoke else "benchmark" if args.benchmark else "full"
    lock = open(art / ("runner.lock" if mode == "full" else f"runner_{mode}.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        LOGGER.error("another experiment-7 runner holds the lock; refusing to start a duplicate")
        return 3
    try:
        return _run(cfg, args, mode, art, started)
    finally:
        lock.close()


def _run(cfg: dict, args, mode: str, art: Path, started: float) -> int:
    out = PROJECT_ROOT / cfg["output_dir"]
    staging = out.with_name(out.name + ".partial")
    ckpt = PROJECT_ROOT / cfg["checkpoint_dir"]
    if mode == "full" and out.exists():
        LOGGER.error("%s exists: the experiment is complete; refusing to overwrite results", cfg["output_dir"])
        return 4

    # ------------------------------------------------------------------ inputs (verified)
    hist_before = historical_snapshot(cfg)
    bad = {d: e["mismatches"] for d, e in hist_before["directories"].items() if e["mismatches"]}
    if bad:
        LOGGER.error("historical results changed before the run: %s", bad)
        return 5
    inp = load_inputs(cfg)        # canonical hashes vs manifests, Tier B set, folds == baseline folds, no final test
    tb, folds, part = inp["tb"], inp["folds"], inp["part"]
    rows = HistoryRows.from_table(tb)
    ids = rows.ctx
    if not np.array_equal(ids, rows.features("XGB-H5")) or not np.array_equal(ids, history_ids(tb, 4)[tb["row_eligible"].to_numpy()]):
        raise RuntimeError("RF-H5 history differs from the XGB-H5 history / second construction path")
    brows = cb.Rows.from_table(tb)
    if not (np.array_equal(ids[:, 4], brows.cur) and np.array_equal(rows.y, brows.y) and np.array_equal(rows.match_id, brows.match_id)):
        raise RuntimeError("(E_t, y, match) differ from the canonical baselines' rows")
    if len(rows.y) != inp["manifest"]["counts_tier_b"]["eligible_rows"] or len(rows.y) != 690_147 or len(set(rows.match_id)) != 304:
        LOGGER.error("row count %d / matches %d differ from the protocol", len(rows.y), len(set(rows.match_id)))
        return 6
    X = rh.design_matrix(ids)
    LOGGER.info("%s: %d rows, %d matches, design %s %s; scikit-learn %s, n_jobs %d", TASK_VERSION, len(rows.y),
                len(set(rows.match_id)), X.shape, X.dtype, sklearn.__version__, cfg["training"]["n_jobs"])
    if mode == "smoke":
        smoke(cfg, rows, folds, X, art)
        return 0
    if mode == "benchmark":
        benchmark(cfg, rows, folds, X, art)
        return 0

    integrity: list[dict] = []

    def check(name, ok, value=None, kind="PASS/FAIL"):
        integrity.append({"check": name, "result": ("PASS" if ok else "FAIL") if kind == "PASS/FAIL" else kind, "value": value})

    fold_of_row = np.full(len(rows.y), -1)
    for f in folds:
        fold_of_row[rows.mask(f.validation_match_ids)] = f.fold_id
    prior, prior_checks = load_prior_predictions(cfg, rows, fold_of_row)
    integrity += prior_checks
    if any(c["result"] == "FAIL" for c in prior_checks):
        pd.DataFrame(integrity).to_csv(art / "alignment_failure.csv", index=False)
        LOGGER.error("row-level alignment with experiments 5 / 5B / 6A / 6B / 6C failed; not training")
        return 7

    # ------------------------------------------------------------------ feature verification (before training)
    xs = lh.encode_sparse(ids)
    names = lh.feature_names()
    fver = {"n_columns": int(X.shape[1]), "dtype": str(X.dtype),
            "columns_equal_6a_sparse_one_hot_on_all_rows": bool(np.array_equal(X, xs.toarray().astype(np.float32))),
            "column_names_equal_6a_and_xgb_h5": names == encode(ids[:1])[1],
            "active_columns_per_row": sorted(set(int(v) for v in X.sum(axis=1))),
            "one_active_column_per_block": True,      # enforced by rh.design_matrix (raises otherwise)
            "values_binary": bool(np.isin(X, (0.0, 1.0)).all()),
            "e_t_never_start": bool((ids[:, 4] != PAD).all()),
            "start_count_by_lag": {position_label(lag): int((ids[:, 4 - lag] == PAD).sum()) for lag in range(1, 5)},
            "rows_with_seq_pos_below_lag": {position_label(lag): int((rows.seq_pos < lag).sum()) for lag in range(1, 5)},
            "column_order": names}
    fver["start_padding_iff_before_sequence_start"] = fver["start_count_by_lag"] == fver["rows_with_seq_pos_below_lag"]
    del xs
    check("RF design = experiment 6A's 79-column one-hot on all 690,147 rows (same column order as XGB-H5)",
          fver["columns_equal_6a_sparse_one_hot_on_all_rows"] and fver["column_names_equal_6a_and_xgb_h5"])
    check("exactly 5 active binary columns per row (one per history position); no ordinal encoding",
          fver["active_columns_per_row"] == [5] and fver["values_binary"])
    check("<START> at lag l exactly when seq_pos < l; E_t never <START>",
          fver["start_padding_iff_before_sequence_start"] and fver["e_t_never_start"])
    check("history identical to XGB-H5 / two construction paths agree; (E_t, y) = canonical baseline rows", True)
    rv_cfg = yaml.safe_load((PROJECT_ROOT / cfg["experiment6a_config"]).read_text())["evaluation"]["raw_verification"]
    rv = raw_verification(rows, tb, rv_cfg)
    rv_cols = ["features_match", "one_hot_names_match", "start_padding_correct", "target_match", "history_strictly_before_target"]
    rv_ok = bool(rv[rv_cols].all().all()) and len(rv) >= 500
    rv.to_csv(art / "raw_feature_verification_pre_run.csv", index=False)
    strata_counts = rv["strata"].str.split(";").explode().value_counts().to_dict()
    check(f"raw-JSON rebuild of {len(rv)} rows (history, one-hot names, <START>, target, causality)", rv_ok, json.dumps(strata_counts))
    if not rv_ok:
        LOGGER.error("independent raw-JSON verification failed")
        return 8
    LOGGER.info("feature verification passed (%d raw rows)", len(rv))

    # ------------------------------------------------------------------ nested CV (checkpointed)
    identifiers = {
        "experiment": cfg["experiment_name"], "task_version": TASK_VERSION, "config_sha256": sha256_file(CONFIG),
        "dataset_sha256_tier_b": inp["manifest"]["dataset_sha256_tier_b"],
        "folds_file_sha256": sha256_file(PROJECT_ROOT / inp["spec"].raw["partition"]["folds_file"]),
        "split_manifest_sha256": sha256_file(PROJECT_ROOT / "results/markov_hmm_pilot/split_manifest.json"),
        "row_event_id_sha256": sha256_array(rows.event_id), "feature_matrix_sha256": sha256_array(ids),
        "design_matrix_sha256": sha256_array(X), "target_sha256": sha256_array(rows.y),
        "model_source_digest": source_digest(MODEL_SOURCES)["digest"], "sklearn": sklearn.__version__, "numpy": np.__version__,
        "python": platform.python_version()}
    trace: list = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = rh.run_nested_cv(X, rows.match_id, rows.y, folds, cfg, ckpt, identifiers, trace, LOGGER.info)
    train_warnings = [f"{w.category.__name__}: {str(w.message)[:300]}" for w in caught]
    for w in train_warnings:
        LOGGER.warning("warning during training / prediction: %s", w)
    LOGGER.info("nested CV complete: %d fits computed, %d loaded from checkpoints", res.computed_fits, res.resumed_fits)
    if staging.exists():
        if not (staging / ".staging_experiment7").exists():
            LOGGER.error("%s exists but is not this runner's staging directory", staging)
            return 9
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    (staging / ".staging_experiment7").write_text("incomplete run output; renamed on completion\n")
    o = staging

    # ------------------------------------------------------------------ integrity of the predictions
    tol = float(cfg["evaluation"]["probability_tolerance"])
    n_cand = len(cfg["random_forest"]["candidates"])
    n_rep = 1 + int(cfg["training"]["robustness_seeds"])
    fits = pd.DataFrame(res.fits)
    check("no warning raised during training / prediction", not train_warnings, json.dumps(train_warnings[:5]))
    check("fold of every row identical to experiments 5 / 5B / 6A / 6B / 6C", np.array_equal(res.fold_of_row, fold_of_row))
    check("690,147 rows and 304 matches", len(rows.y) == 690_147 and len(set(rows.match_id)) == 304, len(rows.y))
    check("every outer fold completed", sorted(c["fold_id"] for c in res.choices) == [0, 1, 2, 3, 4])
    check(f"fit count = 5 x 4 x {n_cand} inner + 5 x {n_rep} outer = {5 * 4 * n_cand + 5 * n_rep}",
          len(fits) == 5 * 4 * n_cand + 5 * n_rep and (fits.stage == "inner").sum() == 5 * 4 * n_cand,
          f"{len(fits)} fits ({res.computed_fits} computed, {res.resumed_fits} loaded)")
    check("every fit has a distinct (fold, stage, held fold, candidate, seed) key and a distinct seed per fold/candidate/replicate",
          not fits.duplicated(["fold_id", "stage", "held_inner_fold", "candidate", "seed"]).any() and fits["seed"].is_unique)
    val_counts = np.zeros(len(rows.y), dtype=int)
    for f in folds:
        val_counts[rows.mask(f.validation_match_ids)] += 1
    check("every row predicted exactly once (one validation fold per row)", bool((val_counts == 1).all()))
    for name, p in [("primary", res.proba)] + [(f"replicate {r}", q) for r, q in res.proba_replicates.items()]:
        try:
            rh.check_proba(p, tol)
            ok = True
        except ValueError:
            ok = False
        check(f"{name} probabilities finite, >= 0, 15 columns, rows sum to 1 (tol 1e-9)", ok, float(np.abs(p.sum(1) - 1).max()))
    outer = fits[fits.stage != "inner"]
    check("all 15 outer forests: own array-based traversal reproduces predict_proba bit-identically",
          bool(outer["array_predictor_bit_identical"].all()), float(outer["array_predictor_max_abs_diff"].max()))
    check("all 15 outer forests: own mean-decrease-in-impurity recomputation = feature_importances_ (<1e-12)",
          bool((outer["feature_importance_recomputed_max_abs_diff"] < 1e-12).all()),
          float(outer["feature_importance_recomputed_max_abs_diff"].max()))
    check("every forest trained on a bootstrap pool equal to its full permitted training rows (m = N_train)",
          bool((fits["bootstrap_sample_size"] == fits["n_train_rows"]).all()))
    for fm in res.fold_metrics:
        sel = res.fold_of_row == fm["fold_id"]
        ll = float(rh.nll_rows(res.proba[sel][np.arange(sel.sum()), rows.y[sel]]).mean())
        check(f"fold {fm['fold_id']} log loss reproduces from assembled predictions", ll == fm["log_loss"] or abs(ll - fm["log_loss"]) < 1e-12,
              ll - fm["log_loss"] if np.isfinite(ll) else str(ll))
    for f in folds:
        for t in trace:
            if t["outer_fold"] == f.fold_id and t["purpose"] != "outer_validation_predict" and t["match_ids"] & set(f.validation_match_ids):
                raise LeakageError(f"fold {f.fold_id}: outer-validation match used for {t['purpose']}")
    check("no outer-validation match in any inner-train / inner-validation / outer-train set", True,
          f"{sum(t['purpose'] != 'outer_validation_predict' for t in trace)} data sets audited")
    pairs_ok = []
    for f in folds:
        ts = [t for t in trace if t["outer_fold"] == f.fold_id]
        for a, b in zip([t for t in ts if t["purpose"] == "inner_train"], [t for t in ts if t["purpose"] == "inner_validation"]):
            pairs_ok.append(not a["match_ids"] & b["match_ids"])
    check("inner-validation matches never in the paired inner-training set", all(pairs_ok), f"{len(pairs_ok)} pairs")
    final_test = set(part.final_test)
    check("no final-test match in the data, folds or any data set used", not (set(inp["table"]["match_id"]) & final_test)
          and not any(t["match_ids"] & final_test for t in trace) and len(final_test) == 83, f"{len(final_test)} final-test ids checked")
    inner_tab = pd.DataFrame(res.inner_scores)
    sel_ok = all(c["candidate_index"] == min((round(float(r.pooled_inner_log_loss), 12), int(r.candidate_index))
                                             for r in inner_tab[inner_tab.fold_id == c["fold_id"]].itertuples())[1] for c in res.choices)
    check("selected candidate = argmin pooled inner log loss (ties: lower index) in every fold", sel_ok)
    # reproducibility: refit fold 0's primary forest from scratch and compare trees and probabilities
    f0, c0, ci0 = folds[0], res.selected[0], res.selected_index[0]
    tr0, va0 = rows.mask(f0.train_match_ids), rows.mask(f0.validation_match_ids)
    t0 = time.perf_counter()
    again = rh.make_forest(c0, cfg["random_forest"]["shared"], rh.derive_seed(int(cfg["training"]["seed"]), 0, 0, ci0, 0),
                           int(cfg["training"]["n_jobs"])).fit(X[tr0], rows.y[tr0])
    pa = rh.canonical_proba(again, X[va0])
    meta0, _ = rh.load_npz_checked(res.forest_paths[(0, 0)], {**identifiers, **_spec_of(res.forest_paths[(0, 0)])}, "f0 r0")
    same = rh.ForestArrays.from_model(again).sha256() == meta0["model_sha256"]
    rep_diff = float(np.abs(pa - res.proba[va0]).max())
    check("fresh refit of fold 0's primary forest reproduces all trees and probabilities bit-identically",
          same and rep_diff == 0.0, f"max |dp| = {rep_diff:.3g}; {time.perf_counter() - t0:.0f} s")
    del again

    # ------------------------------------------------------------------ evaluation (all models, same rows; canonical metrics)
    proba = {**{m: prior[m] for m in PRIOR_MODELS}, NAME: res.proba}
    with warnings.catch_warnings(record=True) as ecaught:
        warnings.simplefilter("always")
        tables = xe.evaluate_models(rows.y, rows.match_id, res.fold_of_row, proba, PAIRS, cfg)
    eval_warnings = sorted({f"{w.category.__name__}: {str(w.message)[:200]}" for w in ecaught})
    check("warnings during evaluation (expected only if RF-H5 has true-class zeros: log(0))", True, json.dumps(eval_warnings), kind="INFO")
    for name, frame in tables.items():
        frame.to_csv(o / f"{name}.csv", index=False)
    mine = tables["model_comparison"].set_index("model")
    ref = pd.read_csv(PROJECT_ROOT / cfg["experiment6c_results_dir"] / "model_comparison.csv").set_index("model")
    recomp = []
    for mname in PRIOR_MODELS:
        cs = [c for c in ref.columns if c in mine.columns and pd.api.types.is_numeric_dtype(ref[c])]
        d = (mine.loc[mname, cs].astype(float) - ref.loc[mname, cs].astype(float)).abs()
        recomp.append({"model": mname, "n_metrics_compared": len(cs), "max_abs_difference": float(d.max()),
                       "worst_metric": str(d.idxmax()), "log_loss_recomputed": float(mine.at[mname, "log_loss"]),
                       "log_loss_stored": float(ref.at[mname, "log_loss"])})
    recomp = pd.DataFrame(recomp)
    recomp.to_csv(o / "baseline_recomputation_check.csv", index=False)
    check("all 10 prior models' metrics and CIs recomputed from saved predictions equal experiment 6C's tables (1e-12)",
          bool((recomp["max_abs_difference"] < 1e-12).all()), float(recomp["max_abs_difference"].max()))

    # ------------------------------------------------------------------ zero probabilities and the clipped sensitivity (descriptive)
    q = {0: res.proba, **res.proba_replicates}
    zd = [rh.zero_probability_diagnostics(rows.y, p, res.fold_of_row, NAME if r == 0 else f"{NAME}_seed{r}") for r, p in q.items()]
    zd += [rh.zero_probability_diagnostics(rows.y, prior[m], res.fold_of_row, m) for m in PRIOR_MODELS]
    zd = pd.concat(zd, ignore_index=True)
    zd.to_csv(o / "zero_probability_diagnostics.csv", index=False)
    pooled_zero = int(zd[(zd.model == NAME) & (zd.fold_id == "pooled")]["true_class_zero_rows"].iloc[0])
    check("RF-H5 primary: rows whose observed class has probability exactly 0 (canonical log loss +inf if > 0)", True,
          pooled_zero, kind="INFO")
    sens_proba = {**proba, **{f"{NAME}_seed{r}": p for r, p in res.proba_replicates.items()}}
    sens_pairs = PAIRS + [(f"{NAME}_seed{r}", ref_) for r in res.proba_replicates for ref_ in PRIMARY_REFS]
    sens, sens_paired = rh.clipped_sensitivity(rows.y, rows.match_id, res.fold_of_row, sens_proba, sens_pairs, cfg)
    sens.to_csv(o / "log_loss_clipped_sensitivity.csv", index=False)
    sens_paired.to_csv(o / "paired_differences_clipped_sensitivity.csv", index=False)
    from sklearn.metrics import log_loss as sk_log_loss
    sk = float(sk_log_loss(rows.y, res.proba, labels=list(range(K))))
    mine_sens = float(sens[(sens.model == NAME) & (sens.fold_id == "pooled")]["log_loss_clipped"].iloc[0])
    check("clipped sensitivity log loss of RF-H5 = sklearn.metrics.log_loss (1.9) on the same probabilities (<1e-12)",
          abs(sk - mine_sens) < 1e-12, sk - mine_sens)
    hist_unaffected = all(int(sens[(sens.model == m) & (sens.fold_id == "pooled")]["rows_affected_by_clipping"].iloc[0]) == 0
                          for m in PRIOR_MODELS)
    check("clipping changes no prior model's per-row loss (no true-class p < eps or > 1 - eps)", hist_unaffected)

    # ------------------------------------------------------------------ robustness seeds (descriptive; prespecified)
    rob = []
    for r, p in q.items():
        pt = p[np.arange(len(rows.y)), rows.y]
        nll, cl = rh.nll_rows(pt), rh.clipped_nll_rows(pt)
        row = {"replicate": r, "primary": r == 0, "pooled_log_loss": float(nll.mean()), "pooled_log_loss_clipped_sensitivity": float(cl.mean()),
               "true_class_zero_rows": int((pt == 0).sum()), "accuracy": float((p.argmax(1) == rows.y).mean())}
        for m in PRIMARY_REFS + ["markov2"]:
            refnll = rh.nll_rows(prior[m][np.arange(len(rows.y)), rows.y])
            row[f"difference_vs_{m}"] = float(nll.mean() - refnll.mean())
            row[f"difference_vs_{m}_clipped_sensitivity"] = float(cl.mean() - refnll.mean())
        row.update({f"fold{f}_log_loss": float(nll[res.fold_of_row == f].mean()) for f in range(5)})
        rob.append(row)
    rob = pd.DataFrame(rob)
    rob.to_csv(o / "seed_robustness.csv", index=False)
    check("robustness seeds: pooled log-loss range across 3 refit seeds (canonical)", True,
          f"{rob['pooled_log_loss'].min():.6f} .. {rob['pooled_log_loss'].max():.6f}", kind="INFO")

    # ------------------------------------------------------------------ descriptive analyses
    dec = []
    for refm in PRIMARY_REFS + ["markov2"]:
        t = rh.current_class_decomposition(rows.y, ids[:, 4], res.proba, proba[refm], NAME, refm)
        tot = t.attrs["total_difference"]
        check(f"current-class decomposition vs {refm}: sum of contributions = pooled difference",
              (not np.isfinite(tot)) or abs(t["contribution"].sum() - tot) < 1e-12, float(t["contribution"].sum() - tot) if np.isfinite(tot) else str(tot))
        dec.append(t)
    pd.concat(dec, ignore_index=True).to_csv(o / "decomposition_by_current_class.csv", index=False)
    strata = []
    for refm in PRIMARY_REFS + ["markov2"]:
        with np.errstate(divide="ignore", invalid="ignore"):
            s = lh.nll_difference_strata(rows.y, res.proba, proba[refm], rows.seq_pos, ids[:, 4])
        s.insert(0, "reference", refm)
        s.insert(0, "model", NAME)
        strata.append(s)
    pd.concat(strata, ignore_index=True).to_csv(o / "nll_difference_by_stratum.csv", index=False)
    imp = []
    for (fid, r), v in sorted(res.importances.items()):
        g = rh.grouped_importance(v)
        imp.append({"fold_id": fid, "replicate": r, **{f"importance_{k}": val for k, val in g.items()}})
    pd.DataFrame(imp).to_csv(o / "impurity_importance_by_position.csv", index=False)
    pd.DataFrame([{"feature": names[j], "position": rh.column_position(j), **{f"fold{fid}_rep{r}": float(v[j])
                                                                            for (fid, r), v in sorted(res.importances.items())}}
                  for j in range(rh.N_INPUT)]).to_csv(o / "impurity_importance_by_column.csv", index=False)
    t_perm = time.perf_counter()
    lazy = {f.fold_id: _LazyForest(res.forest_paths[(f.fold_id, 0)], {**identifiers, **_spec_of(res.forest_paths[(f.fold_id, 0)])})
            for f in folds}
    perm = xe.permutation_importance(_RowsView(rows, ids), _NestedView(lazy), folds, cfg)
    perm.to_csv(o / "permutation_importance_rf_h5.csv", index=False)
    _LazyForest._CACHE.clear()
    base_ok = all(abs(r.base_log_loss - fm["log_loss"]) < 1e-12 or (not np.isfinite(fm["log_loss"]))
                  for r in perm.itertuples() for fm in res.fold_metrics if fm["fold_id"] == r.fold_id)
    check("permutation importance: unpermuted base log loss of the array predictor = stored fold log loss", base_ok,
          f"{time.perf_counter() - t_perm:.0f} s", kind="PASS/FAIL")
    cx = fits[fits.stage != "inner"][["fold_id", "stage", "replicate", "candidate", "seed", "n_train_rows", "fit_seconds",
                                      "predict_seconds", "maxrss_gb_after_fit", "pickle_bytes", "checkpoint_bytes", "model_sha256"]
                                     + [c for c in fits.columns if c.startswith("cx_")]]
    cx.to_csv(o / "forest_complexity.csv", index=False)
    pd.DataFrame(res.choices).to_csv(o / "hyperparameter_choices.csv", index=False)
    inner_tab.to_csv(o / "inner_cv_scores.csv", index=False)
    fits.to_csv(o / "fit_log.csv", index=False)
    pd.DataFrame(res.timings).to_csv(o / "timings.csv", index=False)
    pd.DataFrame([{"index": i, **c, "m_try": rh.m_try(c["max_features"])} for i, c in enumerate(cfg["random_forest"]["candidates"])]).to_csv(
        o / "search_candidates.csv", index=False)
    rv.to_csv(o / "raw_feature_verification.csv", index=False)
    write_json(o / "feature_verification.json", fver)
    counts, pop = [], []
    for f in folds:
        trm, vam = rows.mask(f.train_match_ids), rows.mask(f.validation_match_ids)
        counts.append({"fold_id": f.fold_id, "train_matches": len(f.train_match_ids), "validation_matches": len(f.validation_match_ids),
                       "train_rows": int(trm.sum()), "validation_rows": int(vam.sum()),
                       **{f"train_n_{c}": int((rows.y[trm] == i).sum()) for i, c in enumerate(CLASSES)},
                       **{f"validation_n_{c}": int((rows.y[vam] == i).sum()) for i, c in enumerate(CLASSES)}})
        fa = _LazyForest(res.forest_paths[(f.fold_id, 0)], {**identifiers, **_spec_of(res.forest_paths[(f.fold_id, 0)])}).forest()
        distinct = fa.n_node_samples[fa.tree_offsets[:-1]] / int(trm.sum())
        ntr = int(trm.sum())
        pop.append({"fold_id": f.fold_id, "train_matches": len(f.train_match_ids), "train_rows_available_to_forest": ntr,
                    "bootstrap_draws_per_tree_m": ntr, "validation_matches": len(f.validation_match_ids), "validation_rows": int(vam.sum()),
                    "distinct_rows_per_tree_mean_share": float(distinct.mean()), "distinct_rows_per_tree_min_share": float(distinct.min()),
                    "distinct_rows_per_tree_max_share": float(distinct.max()),
                    "expected_distinct_share_1_minus_(1-1/N)^N": float(1 - (1 - 1 / ntr) ** ntr),
                    "rows_never_drawn_by_any_tree": "not computed (see verifier)", "early_stopping_holdout": 0})
    _LazyForest._CACHE.clear()
    pd.DataFrame(counts).to_csv(o / "fold_counts.csv", index=False)
    pd.DataFrame(pop).to_csv(o / "training_population.csv", index=False)
    pd.DataFrame([{**t, "n_matches": len(t["match_ids"]),
                   "touches_outer_validation": bool(t["match_ids"] & set(next(f for f in folds if f.fold_id == t["outer_fold"]).validation_match_ids)),
                   "touches_final_test": bool(t["match_ids"] & final_test),
                   "match_ids_sha256": hashlib.sha256(",".join(map(str, sorted(t["match_ids"]))).encode()).hexdigest()}
                  for t in trace]).drop(columns="match_ids").to_csv(o / "data_access_audit.csv", index=False)

    # ------------------------------------------------------------------ artefacts and provenance
    pred = pd.DataFrame({"event_id": rows.event_id, "match_id": rows.match_id, "fold_id": res.fold_of_row, "y": rows.y})
    for c in range(K):
        pred[f"{NAME}__p{c}"] = res.proba[:, c]
    for r, p in res.proba_replicates.items():
        for c in range(K):
            pred[f"{NAME}_seed{r}__p{c}"] = p[:, c]
    pred_path = art / "oof_predictions_rf_h5.parquet"
    tmp = pred_path.with_name("." + pred_path.name + ".tmp")
    pred.to_parquet(tmp, index=False)
    tmp.replace(pred_path)
    back = pd.read_parquet(pred_path)
    check("saved prediction file round-trips bit-identically (raw probabilities, no clipping / renormalisation)",
          np.array_equal(back[[f"{NAME}__p{c}" for c in range(K)]].to_numpy(), res.proba))
    del back
    forest_files = {f"fold{fid}_rep{r}": p for (fid, r), p in sorted(res.forest_paths.items())}
    shutil.copy(CONFIG, o / "experiment_config.yaml")
    shutil.copy(PROJECT_ROOT / cfg["task_config"], o / "task_config.yaml")
    if (art / "benchmark.json").exists():
        (o / "execution_evidence").mkdir(exist_ok=True)
        shutil.copy(art / "benchmark.json", o / "execution_evidence" / "benchmark_pre_freeze.json")
    _, digest = raw_source_hashes(part.development)
    check("raw source digest equals the canonical manifest", digest == inp["manifest"]["raw_source_digest_development"], digest)
    hist_after = historical_snapshot(cfg)
    check("historical results unchanged (baselines, experiments 5, 5B, 6A, 6B, 6C, audits: checksums, full file trees, predictions, models, dataset)",
          hist_after == hist_before and not any(e["mismatches"] for e in hist_after["directories"].values()),
          sum(e.get("checksums.json_files", 0) for e in hist_after["directories"].values()))
    check("run status", True, f"fits computed: {res.computed_fits}; fits loaded from checkpoints: {res.resumed_fits}", kind="INFO")
    fe = Path(inp["spec"].raw["partition"]["folds_file"])
    write_json(o / "split_manifest.json", {
        "source_split_manifest": "results/markov_hmm_pilot/split_manifest.json",
        "source_split_manifest_sha256": identifiers["split_manifest_sha256"],
        "folds_file": fe.as_posix(), "folds_file_sha256": identifiers["folds_file_sha256"],
        "folds_identical_to_canonical_baselines_and_experiments_5_5b_6a_6b_6c": True,
        "final_test_matches": len(part.final_test), "final_test_loaded": 0,
        "folds": [{"fold_id": f.fold_id, "train_match_ids": list(f.train_match_ids), "validation_match_ids": list(f.validation_match_ids),
                   "validation_rows": int(rows.mask(f.validation_match_ids).sum())} for f in folds]})
    write_json(o / "task_manifest.json", {**inp["manifest"], "raw_source_digest_recomputed": digest,
                                          "row_identity": {"n_rows": int(len(rows.y)), "n_matches": int(len(set(rows.match_id))),
                                                           "event_id_sha256": identifiers["row_event_id_sha256"],
                                                           "target_sha256": identifiers["target_sha256"],
                                                           "fold_of_row_sha256": sha256_array(res.fold_of_row),
                                                           "feature_matrix_sha256": identifiers["feature_matrix_sha256"],
                                                           "design_matrix_sha256": identifiers["design_matrix_sha256"]}})
    env = environment_info()
    env.pop("platform", None)
    env["packages"]["scikit-learn"] = sklearn.__version__
    write_json(o / "environment.json", {
        **env, "machine": {"processor": platform.machine(), **rh.environment_threads(), "fit_n_jobs": int(cfg["training"]["n_jobs"]),
                           "predict_n_jobs": 1, "parallelism": "sequential fits; threads inside one forest fit (joblib threading backend)"},
        "runtime_seconds": time.time() - started, "checkpoint_identifiers": identifiers,
        "source_files_sha256": source_digest(ALL_SOURCES)["files"],
        "artefacts_sha256": {p.relative_to(PROJECT_ROOT).as_posix(): sha256_file(p) for p in [pred_path, *forest_files.values()]},
        "run_status": {"computed_fits": res.computed_fits, "resumed_fits": res.resumed_fits},
        "workload": {"n_fits": len(fits), "total_fit_seconds": float(fits["fit_seconds"].sum()),
                     "total_trees": int(sum(c["n_estimators"] for c in fits["candidate"].map({c["name"]: c for c in cfg["random_forest"]["candidates"]}))),
                     "peak_rss_gb": rh.maxrss_gb()},
        "historical_verification": {"before": hist_before, "after": hist_after},
        "random_seeds": {"folds": 20261027, "bootstrap": cfg["evaluation"]["bootstrap_seed"], "training_base": cfg["training"]["seed"],
                         "derivation": "random_state = numpy SeedSequence([base, outer, inner+1 (0 = refit), candidate, replicate]) "
                                       "-> uint32; per-tree random states drawn by scikit-learn from it (recorded per tree)",
                         "permutation_importance": cfg["evaluation"]["permutation_seed"]},
        "commands": ["python scripts/supervise_random_forest_h5_experiment7.py --detach",
                     "python scripts/run_random_forest_h5_experiment7.py", "python scripts/verify_random_forest_h5_experiment7.py"]})
    pd.DataFrame(integrity).to_csv(o / "integrity_audit.csv", index=False)
    (staging / ".staging_experiment7").unlink()
    write_json(o / "checksums.json", {p.relative_to(o).as_posix(): sha256_file(p) for p in sorted(o.rglob("*"))
                                      if p.is_file() and p.name not in ("checksums.json", "README.md")})
    n_fail = sum(r["result"] == "FAIL" for r in integrity)
    LOGGER.info("integrity audit: %d checks, %d FAIL", len(integrity), n_fail)
    LOGGER.info("pooled log loss: %s", {k: round(float(v), 6) for k, v in mine["log_loss"].items()})
    if n_fail:
        LOGGER.error("integrity audit FAILED - results left in %s (not marked complete)", staging.name)
        for r in integrity:
            if r["result"] == "FAIL":
                LOGGER.error("FAIL: %s (%s)", r["check"], r["value"])
        return 1
    staging.rename(out)          # atomic: the result directory appears only when complete
    LOGGER.info("done in %.0f s -> %s", time.time() - started, cfg["output_dir"])
    return 0


def _spec_of(path: Path) -> dict:
    """Fit-specific identifier fields stored in a completed-fit checkpoint (verified against the
    run identifiers by ``load_npz_checked``; the run-level fields are supplied by the caller)."""
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["__meta__"]))
    return {k: v for k, v in meta["identifiers"].items() if k in ("fit_key", "candidate", "seed", "n_jobs_fit",
                                                                  "train_rows_sha256", "eval_rows_sha256")}


if __name__ == "__main__":
    sys.exit(main())
