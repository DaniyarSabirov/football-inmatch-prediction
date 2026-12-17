"""Experiment 10 gate 1: input and compatibility verification (no training).

Checks that baselines and temporal runs share evaluation keys, target labels, class order, fold assignment,
preprocessing conventions, hyperparameters and metric definitions, and that the stored baseline predictions
reproduce the published experiment-8/9 log losses through the unchanged evaluator.
Writes results/temporal_features_experiment10_2026-12-15/tests/gate1_input_verification.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.sequence_models.canonical_task import CLASSES  # noqa: E402
from src.temporal_experiment10 import data as D  # noqa: E402
from src.unified_benchmark import evaluation as E  # noqa: E402
from src.unified_spatial_experiment9 import common as C  # noqa: E402

E8 = C.EXP8_CKPT / "primary"
# experiment 8 code_changes.md section 4: MLR-H1 folds 0-3 record the pre-amendment hash; the amendment (xgboost
# min_delta, 7 lines) is the only difference and does not touch the MLR section. Experiment 8 accepts both.
EXP8_PRE_AMENDMENT = "e61ae6e98e3532bd254c82f6fa58260ef496a0c4a9f415474d542365316b9479"
E9 = C.CKPT
BASE = {"MLR": ["H1", "H2", "H5", "H1+S-GEO", "H2+S-GEO", "H5+S-GEO"],
        "XGB": ["H1", "H2", "H5", "H1+S-GEO", "H2+S-GEO", "H5+S-GEO"],
        "MLP": ["H1", "H2", "H5", "H1+S-GEO", "H2+S-GEO", "H5+S-GEO"],
        "LSTM": ["H1", "H2", "H5", "H1+S-GEO", "H2+S-GEO", "H5+S-GEO"]}


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    out: dict = {"checks": {}}
    ok = out["checks"]
    canon, feats = D.load_all()                                  # manifest, table hashes, alignment verified inside
    man = canon.manifest
    ok["manifest_rows_690147_and_304_matches"] = bool(len(man) == 690_147 and man["match_id"].nunique() == 304)
    stored = pd.read_parquet(ROOT / "results/unified_benchmark_audit_2026-12-07/canonical_evaluation_manifest.parquet")
    ok["manifest_equals_stored_unified_manifest"] = bool(man.equals(stored[man.columns]))
    task = json.loads((ROOT / "data/interim/canonical_task/actions15_360current_v1/manifest.json").read_text())
    ok["class_order_equals_task_manifest"] = list(CLASSES) == task["classes"]
    ok["evaluator_class_order"] = list(E.CLASSES) == list(CLASSES) if hasattr(E, "CLASSES") else None
    ok["targets_in_0_14"] = bool(man["target_class_id"].between(0, 14).all())
    fold = man["fold_id"].to_numpy()
    ok["fold_sizes"] = {int(k): int((fold == k).sum()) for k in range(5)}
    ok["no_final_test_in_manifest"] = not (set(man["match_id"]) & set(canon.final_test))
    cfg8, cfg9 = ROOT / "configs/spatial_features_experiment8_v1.yaml", ROOT / "configs/unified_spatial_benchmark_experiment9_v1.yaml"
    out["config_sha256"] = {"experiment8": sha(cfg8), "experiment9": sha(cfg9),
                            "evaluator": sha(ROOT / "src/unified_benchmark/evaluation.py"),
                            "registration": sha(ROOT / "configs/temporal_features_experiment10_v1.yaml")}
    xc = yaml.safe_load(cfg8.read_text())["xgboost"]["primary_candidate"]
    n9 = yaml.safe_load(cfg9.read_text())["families"]
    # baseline checkpoints: rows = exact folds, config hashes, hyperparameters, and log loss through the evaluator
    mc8 = pd.read_csv(ROOT / "results/spatial_features_experiment8_2026-12-08/model_comparison.csv")
    mc9 = pd.read_csv(ROOT / "results/unified_spatial_benchmark_experiment9_2026-12-09/model_comparison.csv")
    rows = []
    for fam, cfgs in BASE.items():
        for cfg in cfgs:
            root = C.EXP8_CKPT if fam in ("MLR", "XGB") else C.CKPT
            P, metas, _ = C.assemble("primary", fam, cfg, man, root=root)   # verifies each fold = exact outer fold
            ev, _ = E.evaluate(man["target_class_id"].to_numpy(), P)
            hp_ok = True
            for m in metas:
                if fam == "XGB":
                    hp_ok &= all(m.get(f"selected_{k}") == v for k, v in xc.items())
                elif fam == "MLR":
                    hp_ok &= m.get("selected_C") == 10.0
                else:
                    want = dict(n9["MLP"]["candidate"]) if fam == "MLP" else \
                        {**n9["LSTM"]["lstm"], "head_hidden": n9["LSTM"]["head"]["hidden"],
                         "dropout": n9["LSTM"]["head"]["dropout"], **n9["LSTM"]["optim"]}
                    hp_ok &= m.get("candidate") == want
            cfg_hash = {m.get("config_sha256") for m in metas}
            want_hash = out["config_sha256"]["experiment8" if fam in ("MLR", "XGB") else "experiment9"]
            pub = mc9[(mc9.variant == fam) & (mc9.configuration == cfg) & (mc9.arm == "primary")]
            pub_ll = float(pub["strict_nll"].iloc[0]) if len(pub) else np.nan
            if not len(pub) and fam in ("MLR", "XGB"):
                pub8 = mc8[(mc8.arm == "primary") & (mc8.family == fam) & (mc8.configuration == cfg)]
                pub_ll = float(pub8["strict_nll"].iloc[0]) if len(pub8) else np.nan
            conv = [m.get("refit", {}).get("converged") for m in metas] if fam == "MLR" else None
            rows.append({"family": fam, "configuration": cfg, "strict_nll_recomputed": ev["strict_nll"],
                         "strict_nll_published": pub_ll, "abs_diff": abs(ev["strict_nll"] - pub_ll),
                         "n_true_class_zero": ev["n_true_class_zero"], "folds_exact": True,
                         "hyperparameters_as_registered": bool(hp_ok), "config_sha256_matches_current": cfg_hash <= ({want_hash, EXP8_PRE_AMENDMENT} if fam == "MLR" else {want_hash}),
                         "mlr_converged_folds": None if conv is None else int(sum(bool(c) for c in conv)),
                         "feature_table_sha256": sorted({m.get("feature_table_sha256") for m in metas})})
    df = pd.DataFrame(rows)
    df.to_csv(D.OUT_DIR / "tests" / "gate1_baseline_checkpoints.csv", index=False)
    ok["baselines_reproduce_published_strict_nll_1e-12"] = bool((df["abs_diff"] <= 1e-12).all())
    ok["baselines_hyperparameters_as_registered"] = bool(df["hyperparameters_as_registered"].all())
    ok["baseline_config_hashes_match_current_configs"] = bool(df["config_sha256_matches_current"].all())
    ok["baselines_without_zero_probabilities"] = bool((df["n_true_class_zero"] == 0).all())
    out["mlr_nonconverged_baselines"] = df.loc[df.family == "MLR", ["configuration", "mlr_converged_folds"]].to_dict("records")
    out["passed"] = all(v for k, v in ok.items() if isinstance(v, bool))
    (D.OUT_DIR / "tests" / "gate1_input_verification.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    print(df.to_string())


if __name__ == "__main__":
    main()
