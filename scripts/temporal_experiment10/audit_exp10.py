"""Experiment 10 post-run audit (scientific and technical). Read-only except for its own outputs and two
determinism re-runs written to a separate `audit` checkpoint arm (never over a result).

Checks (each PASS / FAIL / WARN with evidence):
  A  registration, feature-table and code identity (hashes in every checkpoint; imported code unchanged vs git HEAD)
  B  completeness: every registered fold task present and verified; rows exactly the outer fold; valid probabilities
  C  evaluation rows / folds identical to the canonical manifest; no final-test match id anywhere
  D  hyperparameters as registered (XGB theta_A, MLR C and solver, neural candidate, T-MARKOV grid)
  E  temporal columns per configuration exactly as registered (design B / C, E3 groups); no forbidden column
  F  neural seeds matched to the stored baseline replicate; no retrospective seed choice
  G  MLR convergence (all MLR cells, stored baselines included)
  H  independent recomputation: strict NLL, bootstrap p, Holm, classification of the 8 confirmatory comparisons
  I  determinism: re-run of T-MARKOV H5+T fold 1 and MLP H5+T fold 0 is bit-identical
Writes results/temporal_features_experiment10_2026-12-15/audit/.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.spatial_experiment8.data import load_canonical  # noqa: E402
from src.temporal_experiment10 import data as D  # noqa: E402
from src.temporal_experiment10 import features as TF  # noqa: E402
from src.unified_benchmark import evaluation as E  # noqa: E402
from src.unified_spatial_experiment9 import common as C  # noqa: E402

OUT = D.OUT_DIR / "audit"
REG = ROOT / "configs/temporal_features_experiment10_v1.yaml"
CK = D.ART_DIR / "checkpoints" / "primary"
FORBIDDEN = ("duration", "possession", "related", "recipient", "end_location", "outcome", "next", "target")
IMPORTED_UNCHANGED = ["scripts/spatial_experiment8/run_training.py", "scripts/unified_spatial_experiment9/run_worker.py",
                      "src/unified_spatial_experiment9/models_count.py", "src/unified_spatial_experiment9/common.py",
                      "src/unified_benchmark/evaluation.py", "scripts/spatial_experiment8/evaluate.py",
                      "configs/spatial_features_experiment8_v1.yaml",
                      "configs/unified_spatial_benchmark_experiment9_v1.yaml", "configs/actions15_360current_v1.yaml"]
results: list[dict] = []


def check(cid, name, ok, evidence, warn=False):
    status = "PASS" if ok else ("WARN" if warn else "FAIL")
    results.append({"id": cid, "check": name, "status": status, "evidence": evidence})
    print(f"{cid:4s} {status:4s} {name}: {evidence}", flush=True)


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def registered_tasks(reg) -> list[tuple[str, str, int]]:
    """(family, configuration, replicate) of every registered experiment-10 primary cell."""
    t = []
    for m in ("MLR", "XGB", "MLP", "LSTM"):
        for c in ("H1+T", "H2+T", "H5+T", "H1+S+T", "H2+S+T", "H5+S+T"):
            t.append((m, c, 0))
    t += [("XGB", "H5+S+T-CLOCK", 0), ("XGB", "H5+S+T-GAP", 0), ("XGB", "H1+T^(5)", 0), ("XGB", "H2+T^(5)", 0)]
    t += [(m, c, r) for m in ("MLP", "LSTM") for c in ("H5+T", "H5+S+T") for r in (1, 2)]
    t += [("T-MARKOV", c, 0) for c in ("H1+T", "H2+T", "H5+T")]
    return t


def cdir(fam, cfg, rep, k, root=CK):
    v = fam + (f"__seed{rep}" if rep else "")
    return root / v / cfg.replace("+", "_").replace("^", "").replace("(", "").replace(")", "") / f"fold{k}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    reg = yaml.safe_load(REG.read_text())
    reg_sha = sha_file(REG)
    tman = json.loads(D.FEATURE_MANIFEST.read_text())
    canon = load_canonical()
    man = canon.manifest
    y = man["target_class_id"].to_numpy(np.int64)
    fold = man["fold_id"].to_numpy()
    tasks = registered_tasks(reg)

    # ---------------------------------------------------------------- A identity
    check("A1", "registration hash = frozen copy", reg_sha == sha_file(D.OUT_DIR / "registration/temporal_features_experiment10_v1.frozen.yaml"), reg_sha[:16])
    t = D.load_temporal_table(man)                       # verifies content hash against its manifest
    check("A2", "temporal table content hash verified", True, tman["content_sha256"][:16])
    changed = []
    for f in IMPORTED_UNCHANGED:
        head = subprocess.run(["git", "show", f"HEAD:{f}"], cwd=ROOT, capture_output=True).stdout
        if hashlib.sha256(head).hexdigest() != sha_file(ROOT / f):
            changed.append(f)
    check("A3", "imported experiment 8/9 code, evaluator and canonical config unchanged vs git HEAD", not changed,
          f"{len(IMPORTED_UNCHANGED)} files identical" if not changed else f"changed: {changed}")
    diff = subprocess.run(["git", "diff", "--stat"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    check("A4", "no tracked file modified (git diff empty)", diff == "", diff or "empty")

    # ---------------------------------------------------------------- B completeness / validity
    metas, bad, n_zero = {}, [], 0
    for fam, cfg, rep in tasks:
        for k in range(5):
            d = cdir(fam, cfg, rep, k)
            n_val = int((fold == k).sum())
            if not C.is_complete(d, n_val):
                bad.append(f"{fam}|{cfg}|r{rep}|fold{k}: missing/incomplete")
                continue
            m = json.loads((d / "meta.json").read_text())
            p, rid = np.load(d / "proba.npy"), np.load(d / "row_id.npy")
            if not np.array_equal(np.sort(rid), np.flatnonzero(fold == k)):
                bad.append(f"{fam}|{cfg}|r{rep}|fold{k}: rows != outer fold")
            if p.shape != (n_val, 15) or not np.isfinite(p).all() or (p < 0).any() or np.abs(p.sum(1) - 1).max() > 1e-9:
                bad.append(f"{fam}|{cfg}|r{rep}|fold{k}: invalid probabilities")
            n_zero += int((p[np.arange(len(rid)), y[rid]] == 0).sum())
            if m.get("registration_sha256") != reg_sha:
                bad.append(f"{fam}|{cfg}|r{rep}|fold{k}: registration hash {str(m.get('registration_sha256'))[:12]}")
            if m.get("temporal_table_content_sha256") != tman["content_sha256"]:
                bad.append(f"{fam}|{cfg}|r{rep}|fold{k}: temporal table hash")
            metas[(fam, cfg, rep, k)] = m
    check("B1", "all registered fold tasks present, verified, exact folds, valid probabilities, hashes",
          not bad, f"{len(metas)} / {5 * len(tasks)} fold tasks" + ("" if not bad else f"; problems: {bad[:6]}"))
    check("B2", "true-class probability never exactly 0 (strict log loss finite)", n_zero == 0, f"{n_zero} zeros")

    # ---------------------------------------------------------------- C rows / final test
    check("C1", "evaluation rows = 690,147 canonical rows; 304 matches; 5 folds",
          len(man) == 690_147 and man["match_id"].nunique() == 304 and set(fold) == set(range(5)),
          f"{len(man):,} rows, {man['match_id'].nunique()} matches")
    leaked = set(man["match_id"]) & set(canon.final_test)
    check("C2", "no final-test match id in the evaluation rows (ids compared only; no final-test data loaded)",
          not leaked, f"{len(canon.final_test)} final-test ids, overlap {len(leaked)}")

    # ---------------------------------------------------------------- D hyperparameters
    cfg8 = yaml.safe_load((ROOT / "configs/spatial_features_experiment8_v1.yaml").read_text())
    cfg9 = yaml.safe_load((ROOT / "configs/unified_spatial_benchmark_experiment9_v1.yaml").read_text())
    pc = cfg8["xgboost"]["primary_candidate"]
    xg = [m for (f, *_), m in metas.items() if f == "XGB"]
    ok = all(m["selected_max_depth"] == pc["max_depth"] and m["selected_learning_rate"] == pc["learning_rate"]
             and m["selected_min_child_weight"] == pc["min_child_weight"] and m["selected_reg_lambda"] == pc["reg_lambda"]
             and m["selected_colsample_bytree"] == pc["colsample_bytree"] for m in xg)
    check("D1", "XGB: registered candidate theta_A in every fold", ok, f"{len(xg)} folds; rounds "
          f"{min(m['n_estimators'] for m in xg)}-{max(m['n_estimators'] for m in xg)}")
    ml = [m for (f, *_), m in metas.items() if f == "MLR"]
    ok = all(m["selected_C"] == cfg8["mlr"]["C"] and m["mlr_solver"]["polish"] == "lbfgs" and not m["inner_fits"] for m in ml)
    check("D2", "MLR: C = 10, L-BFGS, no inner refits", ok, f"{len(ml)} folds")
    nn = [(f, m) for (f, *_), m in metas.items() if f in ("MLP", "LSTM")]
    mlp_c, lstm_c = cfg9["families"]["MLP"]["candidate"], cfg9["families"]["LSTM"]["lstm"]
    ok = all((m["candidate"] == mlp_c and m["torch_threads"] == 1) if f == "MLP" else
             (all(m["candidate"].get(k) == v for k, v in lstm_c.items()) and m["torch_threads"] == 2)
             for f, m in nn)
    check("D3", "neural: registered experiment-9 candidate F; torch threads as the stored baselines (MLP 1, LSTM 2)",
          ok, f"{len(nn)} folds; best epochs {min(m['best_epoch'] for _, m in nn)}-{max(m['best_epoch'] for _, m in nn)}")
    tm = [m for (f, *_), m in metas.items() if f == "T-MARKOV"]
    ok = all(m["alpha_grid"] == list(cfg9["families"]["SMARKOV"]["alpha_grid"]) and m["min_context_count"] == 20 for m in tm)
    check("D4", "T-MARKOV: experiment-9 alpha grid, min count 20, alpha by inner CV", ok,
          f"{len(tm)} folds; alpha {sorted(set(m['selected_alpha'] for m in tm))}")

    # ---------------------------------------------------------------- E temporal columns
    cells = reg["configurations"]
    bad = []
    for (fam, cfg, rep, k), m in metas.items():
        if fam == "T-MARKOV":
            continue
        spec = cells[cfg]
        exp = TF.temporal_columns(int(spec["window"]), spec["design"], tuple(spec["temporal"]))
        if m["temporal_columns"] != exp:
            bad.append(f"{fam}|{cfg}|fold{k}")
        if any(tok in c for c in m["temporal_columns"] for tok in FORBIDDEN):
            bad.append(f"{fam}|{cfg}|fold{k}: forbidden token")
    dims = {c: len(TF.temporal_columns(int(s["window"]), s["design"], tuple(s["temporal"]))) for c, s in cells.items()}
    check("E1", "temporal columns per configuration exactly as registered; no forbidden field", not bad,
          f"dimensions {dims}" + ("" if not bad else f"; problems {bad[:5]}"))
    check("E2", "H1+T has no gap column (aligned design B)",
          not any("gap" in c for c in TF.temporal_columns(1, "B", ("T-CLOCK", "T-GAP"))), "T_1 = T-CLOCK only")

    # ---------------------------------------------------------------- F neural seeds
    bad, nseed = [], 0
    for (fam, cfg, rep, k), m in metas.items():
        if fam not in ("MLP", "LSTM"):
            continue
        base = cfg.replace("+S+T", "+S-GEO").replace("+T", "")
        arm, var = ("primary", fam) if rep == 0 else ("seed_sensitivity", f"{fam}__seed{rep}")
        bd = C.CKPT / arm / var / base.replace("+", "_") / f"fold{k}"
        if (bd / "meta.json").exists():
            nseed += 1
            if json.loads((bd / "meta.json").read_text()).get("seed") != m.get("seed"):
                bad.append(f"{fam}|{cfg}|r{rep}|fold{k}")
    check("F1", "neural +T seeds equal the stored baseline seed of the same replicate (matched)", not bad,
          f"{nseed} matched pairs checked" + ("" if not bad else f"; mismatches {bad[:5]}"))

    # ---------------------------------------------------------------- G MLR convergence
    rows = []
    for (fam, cfg, rep, k), m in metas.items():
        if fam == "MLR":
            r = m.get("refit") or {}
            rows.append({"source": "Exp 10", "configuration": cfg, "fold": k, "converged": r.get("converged"),
                         "n_iter_float64": r.get("n_iter_float64"), "max_abs_gradient": r.get("max_abs_gradient"),
                         "message": r.get("float32_message")})
    for cfg in ("H1", "H2", "H5", "H1_S-GEO", "H2_S-GEO", "H5_S-GEO"):
        for k in range(5):
            r = json.loads((C.EXP8_CKPT / "primary/MLR" / cfg / f"fold{k}/meta.json").read_text()).get("refit") or {}
            rows.append({"source": "Exp 8 baseline", "configuration": cfg.replace("_", "+"), "fold": k,
                         "converged": r.get("converged"), "n_iter_float64": r.get("n_iter_float64"),
                         "max_abs_gradient": r.get("max_abs_gradient"), "message": r.get("float32_message")})
    g = pd.DataFrame(rows)
    g.to_csv(OUT / "mlr_convergence.csv", index=False)
    nc = g[g.source == "Exp 10"]
    check("G1", "MLR +T convergence (documented; non-convergence = 3,000-iteration cap)", True,
          "; ".join(f"{c}: {int(s.converged.sum())}/5" for c, s in nc.groupby("configuration")),
          warn=bool((~nc.converged.astype(bool)).any()))

    # ---------------------------------------------------------------- H independent recomputation
    fin = D.OUT_DIR / "final"
    cdf = pd.read_csv(fin / "confirmatory_comparisons.csv")
    mm = pd.read_csv(fin / "model_metrics.csv")
    errs = []
    for fam, cfg in (("XGB", "H5+S+T"), ("MLR", "H5+T"), ("LSTM", "H5+S+T"), ("MLP", "H5+T")):
        P = np.zeros((len(y), 15))
        for k in range(5):
            d = cdir(fam, cfg, 0, k)
            P[np.load(d / "row_id.npy")] = np.load(d / "proba.npy")
        ll = float(-np.mean(np.log(P[np.arange(len(y)), y])))
        ref = mm[(mm.family == fam) & (mm.configuration == cfg) & (mm.replicate == 0)].strict_nll.iloc[0]
        errs.append(abs(ll - ref))
    check("H1", "strict NLL recomputed independently from raw checkpoints", max(errs) < 1e-12, f"max |diff| {max(errs):.2e}")
    p = cdf["p_raw"].to_numpy()
    order = np.argsort(p)
    adj = np.empty(len(p))
    run = 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(p) - i) * p[j]))
        adj[j] = run
    check("H2", "Holm step-down recomputed independently", np.allclose(adj, cdf["p_holm"]), f"{np.round(adj, 4).tolist()}")
    B = 1000
    pmin = 2 / (B + 1)
    check("H3", "p-value formula: minimum attainable 2/(B+1)", (cdf["p_raw"] >= pmin - 1e-15).all(), f"min p {cdf.p_raw.min():.5f}")
    cls_ok = all(
        (r.classification == "practically relevant improvement") == (r.p_holm < 0.05 and r.delta > 0 and r.ci95_lo > 0.002)
        for r in cdf.itertuples())
    check("H4", "registered decision rules applied consistently", cls_ok, ", ".join(f"{r.comparison}: {r.classification}" for r in cdf.itertuples()))

    # ---------------------------------------------------------------- I determinism
    det = []
    for fam, cfg, k, env in (("T-MARKOV", "H5+T", 1, {}), ("MLP", "H5+T", 0, {"E9_TORCH_THREADS": "1"})):
        import os
        cmd = [sys.executable, "-c",
               "import sys; sys.path.insert(0, '.'); import scripts.temporal_experiment10.run_worker as w; "
               f"w.CKPT = w.D.ART_DIR / 'checkpoints' / 'audit_rerun'; w.P.update = lambda *a, **k: None; "
               "import sys as s; s.argv = ['x', '--family', '%s', '--arm', 'primary', '--configs', '%s', '--folds', '%d']; w.main()" % (fam, cfg, k)]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, **env})
        new_d = cdir(fam, cfg, 0, k, root=D.ART_DIR / "checkpoints" / "audit_rerun" / "primary")
        old_d = cdir(fam, cfg, 0, k)
        same = r.returncode == 0 and np.array_equal(np.load(new_d / "proba.npy"), np.load(old_d / "proba.npy"))
        det.append(f"{fam}|{cfg}|fold{k}: {'bit-identical' if same else 'DIFFERENT (rc %d)' % r.returncode}")
    check("I1", "determinism re-runs bit-identical", all("bit-identical" in x for x in det), "; ".join(det))

    df = pd.DataFrame(results)
    df.to_csv(OUT / "audit_checks.csv", index=False)
    summary = {"n_checks": len(df), "pass": int((df.status == "PASS").sum()), "warn": int((df.status == "WARN").sum()),
               "fail": int((df.status == "FAIL").sum())}
    (OUT / "audit_summary.json").write_text(json.dumps(summary, indent=1))
    print(summary)


if __name__ == "__main__":
    main()
