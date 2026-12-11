"""Write the experiment-9 registry tables (generated from src/unified_spatial_experiment9/registry.py):

tables/model_family_inventory.csv, tables/model_variant_inventory.csv, tables/feature_configuration_registry.csv,
spatial_feature_registry_exp9.{csv,json} (experiment-8 feature registry + types / preprocessing / compatibility),
tables/model_feature_compatibility.csv (variant x configuration, applicable + reason), and
tables/coverage_matrix_<stage>.csv (status of every cell). With ``--stage pre_training`` the status is the planned
one (to_train / reuse_candidate / not_applicable); later stages are written by evaluate.py.

Usage: python scripts/unified_spatial_experiment9/write_registry_tables.py [--stage pre_training]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.spatial_experiment8.registry import FEATURES as SF  # noqa: E402
from src.unified_spatial_experiment9 import common as C  # noqa: E402
from src.unified_spatial_experiment9 import registry as R  # noqa: E402
from src.unified_spatial_experiment9.models_count import feature_type  # noqa: E402

FAMILY_STATUS = {
    "Empirical Frequency": ("canonical", "unified benchmark FREQ (unconditional); re-used after verification"),
    "Markov Chain": ("canonical", "unified MarkovBackoff on H1/H2/H5 (re-used); SMARKOV = adapted spatial version (S-DISC)"),
    "Multinomial Logistic Regression": ("canonical", "experiment-8 protocol; 14 cells re-used, 17 trained"),
    "XGBoost": ("canonical", "experiment-8 protocol; 14 cells re-used, 17 trained"),
    "Multilayer Perceptron": ("canonical", "6B architecture (candidate F) with fused spatial input; 31 cells trained"),
    "Long Short-Term Memory": ("canonical", "6C LSTM (candidate F) + late-fusion head; 24 cells + 7 FusionHead"),
    "Random Forest": ("canonical", "exp. 7 candidate C; RF-orig and RF-mix from the same forests; 31 cells"),
    "Naive Bayes": ("canonical", "categorical NB (unified, history only, re-used) + hybrid NB variants (adapted)"),
    "Hidden Markov Model": ("historical + exploratory_adapted",
                            "historical HMMs (pilot / v2: filtered8 / scenarioD15 tasks, Tier A selection) NOT imported; "
                            "canonical windowed-filtering HMM trained as an exploratory adapted family"),
}


def main(stage: str) -> None:
    cfg = R.load_config()
    out = C.OUT_DIR / "tables"
    out.mkdir(parents=True, exist_ok=True)
    fams = sorted({v.family for v in R.VARIANTS.values()})
    pd.DataFrame([{"family": f, "status": FAMILY_STATUS[f][0], "notes": FAMILY_STATUS[f][1],
                   "variants": ", ".join(v.code for v in R.VARIANTS.values() if v.family == f)} for f in fams]) \
        .to_csv(out / "model_family_inventory.csv", index=False)
    pd.DataFrame([{**{k: getattr(v, k) for k in ("code", "family", "family_code", "description", "history",
                                                   "continuous_spatial", "discrete_spatial", "needs_history", "status",
                                                   "spatial_only_comparator", "notes")},
                   "reuse_sources": ", ".join(v.reuse)} for v in R.VARIANTS.values()]) \
        .to_csv(out / "model_variant_inventory.csv", index=False)
    allc = R.all_configurations(cfg)
    pd.DataFrame([{"name": fc.name, "window": fc.window, "spatial_groups": "+".join(fc.spatial), "discrete": fc.discrete or "",
                   "temporal": "+".join(fc.temporal), "category": fc.category, "kind": fc.kind,
                   "n_spatial_columns": len(fc.spatial_columns)} for fc in allc.values()]) \
        .to_csv(out / "feature_configuration_registry.csv", index=False)
    # feature registry with experiment-9 attributes
    compat = {"XGB": "raw value, NaN -> learned default direction", "RF": "raw value, NaN -> sklearn missing-value split",
              "MLR/MLP/LSTM": "phi: training mean imputation + missing indicator + standardisation (zones one-hot)",
              "HNB-hist": "equal-frequency bins (fit partition) / categorical levels; missing = own level",
              "HNB-gauss": "Gaussian (continuous) or categorical; missing = Bernoulli factor",
              "SMARKOV/HMM": "only via S-DISC (actor_pitch_zone, opponents_within_5m)"}
    rows = []
    for f in SF:
        t = feature_type(f["name"])
        rows.append({**f, "experiment9_type": t, "data_type": "int category" if t in ("categorical", "binary") else
                     ("int count" if t == "count" else "float"), "coordinate_convention":
                     "actor-team attacking frame, nominal metres (x*105/120, y*68/80)" if f["orientation"] == "actor-relative"
                     else f["orientation"], "causal_availability": f["prediction_time_availability"],
                     "model_compatibility": json.dumps(compat)})
    reg = pd.DataFrame(rows)
    reg.to_csv(C.OUT_DIR / "spatial_feature_registry_exp9.csv", index=False)
    (C.OUT_DIR / "spatial_feature_registry_exp9.json").write_text(json.dumps(
        {"source": "src/spatial_experiment8/registry.py (unchanged definitions)", "n_features": len(rows),
         "groups": {g: [r["name"] for r in rows if r["group"] == g] for g in R.ALL_GROUPS},
         "S-GEO": [r["name"] for r in rows if r["group"] in R.GEO_GROUPS],
         "discrete_spatial": cfg["discrete_spatial"], "features": rows}, indent=1, default=str), encoding="utf-8")
    cells = pd.DataFrame(R.coverage_cells(cfg))
    cells.to_csv(out / "model_feature_compatibility.csv", index=False)
    if stage == "pre_training":
        e8 = yaml.safe_load((ROOT / cfg["experiment8_config"]).read_text())["configurations"]

        def plan(r):
            if not r["applicable"]:
                return "not_applicable"
            if r["variant"] in ("XGB", "MLR") and r["feature_configuration"] in e8:
                return "reuse_candidate (experiment 8)"
            if r["variant"] in ("FREQ", "MARKOV", "NB"):
                return "reuse_candidate (unified benchmark)"
            return "to_train"
        cells["planned_status"] = cells.apply(plan, axis=1)
        cells.to_csv(out / "coverage_matrix_pre_training.csv", index=False)
        piv = cells[cells.matrix == "continuous"].pivot(index="feature_configuration", columns="variant", values="planned_status")
        piv.to_csv(out / "coverage_matrix_pre_training_wide.csv")
        print(cells.groupby("planned_status").size())
    print("written", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="pre_training")
    main(ap.parse_args().stage)
