"""Experiment 11, Research Task C: does additional information (history, spatial, temporal, visibility) help or hurt?

For every family, every matched pair (same rows, same folds, same training protocol) of a smaller and a larger
information set is compared on strict NLL, accuracy, macro-F1 and balanced accuracy with a paired match-level
bootstrap (304 matches, B = 1000, seed 7). Delta = metric(larger) - metric(smaller); for NLL negative = better.
Count-family analogues use their discretised representations (S-DISC, T-DISC), labelled as such.
Outputs: results/.../hypotheses/information_comparisons.csv, information_deteriorations.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.experiment11 import bootstrap as BS  # noqa: E402
from src.experiment11 import predictions as PR  # noqa: E402

OUT = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/hypotheses"
PILOT = ROOT / "data/interim/experiment11/pilot"
K = 15


def cell_map():
    m = {}
    for w in ("H1", "H2", "H5"):
        m[("MARKOV", w)] = ("unified", "MARKOV", w)
        m[("NB", w)] = ("unified", "NB", w)
        for f in ("HMM", "MLP", "LSTM", "RF-mix", "RF-orig", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T"):
            m[(f, w)] = ("exp9", f, w)
        m[("HMM", w + "+S-DISC-ZONE")] = ("exp9", "HMM", w + "+S-DISC-ZONE")
        for s in ("S-DISC-ZONE", "S-DISC-PRESS", "S-DISC-ZP"):
            m[("SMARKOV", f"{w}+{s}")] = ("exp9", "SMARKOV", f"{w}+{s}")
        m[("T-MARKOV", w + "+T")] = ("exp10", "T-MARKOV", w + "+T")
        m[("ST-MARKOV", w + "+S-DISC-ZP+T-DISC")] = ("exp11", "ST-MARKOV", w + "+S-DISC-ZP+T-DISC")
        for f, src in (("MLR", "exp8"), ("XGB", "exp8")):
            m[(f, w)] = (src, f, w)
            m[(f, w + "+S")] = (src, f, w + "+S-GEO")
        for f in ("MLP", "LSTM", "RF-mix", "RF-orig", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T"):
            m[(f, w + "+S")] = ("exp9", f, w + "+S-GEO")
        for f in ("MLR", "XGB", "MLP", "LSTM"):
            m[(f, w + "+T")] = ("exp10", f, w + "+T")
            m[(f, w + "+S+T")] = ("exp10", f, w + "+S+T")
    for f, src in (("MLR", "exp8"), ("XGB", "exp8"), ("MLP", "exp9"), ("LSTM", "exp9"), ("RF-mix", "exp9"),
                   ("RF-orig", "exp9"), ("HNB-hist", "exp9"), ("HNB-hist-T", "exp9"), ("HNB-gauss", "exp9"),
                   ("HNB-gauss-T", "exp9")):
        m[(f, "H5+S+VIS")] = (src, f, "H5+S-GEO+S-VIS")
    return m


def pairs():
    out = []
    count = {"MARKOV", "NB", "HMM"}
    fams = ["MARKOV", "NB", "HMM", "HNB-hist", "HNB-hist-T", "HNB-gauss", "HNB-gauss-T", "MLR", "XGB", "MLP", "LSTM",
            "RF-mix", "RF-orig"]
    for f in fams:
        out += [(f, "H1", "H2", "history"), (f, "H2", "H5", "history"), (f, "H1", "H5", "history")]
        if f not in count:
            for w in ("H1", "H2", "H5"):
                out.append((f, w, w + "+S", "spatial (S-GEO)"))
            out.append((f, "H5+S", "H5+S+VIS", "visibility (+S-VIS)"))
        if f in ("MLR", "XGB", "MLP", "LSTM"):
            for w in ("H1", "H2", "H5"):
                out += [(f, w, w + "+T", "temporal (T_w)"), (f, w + "+S", w + "+S+T", "temporal given S"),
                        (f, w + "+T", w + "+S+T", "spatial given T")]
            out += [(f, "H1+S+T", "H5+S+T", "history given S+T")]
    for w in ("H1", "H2", "H5"):
        out += [("MARKOV->SMARKOV", w, w + "+S-DISC-ZP", "spatial (S-DISC-ZP, discretised)"),
                ("MARKOV->T-MARKOV", w, w + "+T", "temporal (T-DISC, discretised)"),
                ("SMARKOV->ST-MARKOV", w + "+S-DISC-ZP", w + "+S-DISC-ZP+T-DISC", "temporal given S (discretised)"),
                ("T-MARKOV->ST-MARKOV", w + "+T", w + "+S-DISC-ZP+T-DISC", "spatial given T (discretised)"),
                ("HMM", w, w + "+S-DISC-ZONE", "spatial (S-DISC-ZONE emission)")]
    out += [("ST-MARKOV", "H1+S-DISC-ZP+T-DISC", "H5+S-DISC-ZP+T-DISC", "history given S+T (discretised)"),
            ("ST-MARKOV", "H2+S-DISC-ZP+T-DISC", "H5+S-DISC-ZP+T-DISC", "history given S+T (discretised)"),
            ("SMARKOV", "H1+S-DISC-ZP", "H2+S-DISC-ZP", "history given S (discretised)"),
            ("SMARKOV", "H2+S-DISC-ZP", "H5+S-DISC-ZP", "history given S (discretised)"),
            ("T-MARKOV", "H1+T", "H2+T", "history given T (discretised)"),
            ("T-MARKOV", "H2+T", "H5+T", "history given T (discretised)")]
    return out


def resolve(fam_pair: str, side: str, cfg: str):
    """family label of one side of a pair."""
    if "->" in fam_pair:
        a, b = fam_pair.split("->")
        return a if side == "a" else b
    return fam_pair


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = PR.load_manifest()
    y = man["target_class_id"].to_numpy()
    g, G = BS.group_index(man["match_id"].to_numpy())
    W = BS.draws(G)
    cnt = np.bincount(g, minlength=G).astype(float)
    cmap = cell_map()
    disc = {(c.source, c.family, c.config): c for c in PR.discover()}
    cache = {}

    def stats(fam, cfg):
        key = cmap.get((fam, cfg))
        if key is None:
            return None
        if key in cache:
            return cache[key]
        if key[0] == "exp11":
            cell = PR.Cell("exp11", key[1], key[2], PILOT / key[1] / key[2].replace("+", "_"))
        else:
            cell = disc.get(key)
        if cell is None:
            cache[key] = None
            return None
        P, _ = PR.load(cell, man)
        pt = P[np.arange(len(y)), y]
        with np.errstate(divide="ignore"):
            nl = -np.log(pt)
        st = {"ll": BS.per_group_sum(np.where(np.isfinite(nl), nl, 0.0), g, G), "inf": BS.per_group_sum((pt == 0).astype(float), g, G),
              "cm": BS.per_group_confusion(y, P.argmax(1), g, G), "key": key}
        cache[key] = st
        return st

    rows = []
    for fp, a, b, what in pairs():
        sa, sb = stats(resolve(fp, "a", a), a), stats(resolve(fp, "b", b), b)
        rec = {"family": fp, "smaller": a, "larger": b, "information_added": what,
               "source_smaller": None if sa is None else "|".join(sa["key"]),
               "source_larger": None if sb is None else "|".join(sb["key"])}
        if sa is None or sb is None:
            rec["status"] = "missing cell"
            rows.append(rec)
            continue
        rec["status"] = "ok"
        ia, ib = sa["inf"].sum() > 0, sb["inf"].sum() > 0
        lla = np.inf if ia else sa["ll"].sum() / cnt.sum()
        llb = np.inf if ib else sb["ll"].sum() / cnt.sum()
        rec.update(nll_smaller=lla, nll_larger=llb, d_nll=(llb - lla) if not (ia or ib) else np.nan)
        if not (ia or ib):
            r = BS.pooled_mean_reps(sb["ll"], cnt, W) - BS.pooled_mean_reps(sa["ll"], cnt, W)
            rec["d_nll_ci_low"], rec["d_nll_ci_high"] = BS.ci(r)
            per_match = sb["ll"] / cnt - sa["ll"] / cnt
            rec["share_matches_nll_improved"] = float((per_match < 0).mean())
        else:
            rec["d_nll_note"] = "strict NLL infinite on at least one side"
        Ca, Cb = sa["cm"], sb["cm"]
        for name, fn in (("macro_f1", BS.macro_f1_from_cm), ("balanced_accuracy", BS.balanced_accuracy_from_cm)):
            va, vb = fn(Ca.sum(0)), fn(Cb.sum(0))
            rr = fn(np.einsum("bg,gij->bij", W, Cb)) - fn(np.einsum("bg,gij->bij", W, Ca))
            rec[f"{name}_smaller"], rec[f"{name}_larger"], rec[f"d_{name}"] = va, vb, vb - va
            rec[f"d_{name}_ci_low"], rec[f"d_{name}_ci_high"] = BS.ci(rr)
        acc_a = np.trace(Ca.sum(0)) / cnt.sum()
        acc_b = np.trace(Cb.sum(0)) / cnt.sum()
        ra = (np.einsum("bg,gii->b", W, Cb) - np.einsum("bg,gii->b", W, Ca)) / (W @ cnt)
        rec.update(accuracy_smaller=acc_a, accuracy_larger=acc_b, d_accuracy=acc_b - acc_a)
        rec["d_accuracy_ci_low"], rec["d_accuracy_ci_high"] = BS.ci(ra)
        rows.append(rec)
        print(f"{fp:22s} {a:22s} -> {b:24s} dNLL={rec.get('d_nll', np.nan):+.4f} dF1={rec['d_macro_f1']:+.4f} dAcc={rec['d_accuracy']:+.4f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "information_comparisons.csv", index=False)
    ok = df[df.status == "ok"].copy()
    worse = ok[(ok["d_nll"] > 0) | (ok["d_macro_f1"] < 0) | (ok["d_accuracy"] < 0) | (ok["d_balanced_accuracy"] < 0) |
               (np.isinf(ok["nll_larger"]) & np.isfinite(ok["nll_smaller"]))]
    worse.to_csv(OUT / "information_deteriorations.csv", index=False)
    print(f"{len(ok)} comparisons, {len(worse)} with at least one metric worse")


if __name__ == "__main__":
    main()
