r"""Independent audit 1 of experiment 9: separate reference code paths for inputs and probabilities.

Production functions are NOT called to produce the reference values; each check rebuilds the quantity from
raw arrays with its own (deliberately simple, loop- or pandas-based) code and compares it with production
outputs / stored out-of-fold predictions. Tolerances (justification):
  exact (0)        integer quantities: history windows, S-DISC states, one-hot indices, class order, folds;
  1e-12            float64 re-computations of the same formula (preprocessing, RF mixing, HNB temperature);
  2e-5 (abs, p)    float32 neural forward passes re-done in float64 numpy (float32 rounding of 128-wide sums);
  1e-9             HMM filtering re-done in float64 (different summation order only).
Checks
  A  class order             CLASSES == canonical task config order
  B  history windows         H_w rebuilt by explicit per-(match, period) loops from the canonical event table
  C  S-DISC states           ZONE / PRESS / ZP from the raw feature columns (own cut-point code)
  D  feature-group membership configuration columns == registry group lists (S-GEO = 40, S-VIS = 10, ...)
  E  preprocessing           mean / SD / indicator / imputation recomputed with pandas on outer-training rows
  F  MLP forward pass        numpy re-implementation from the stored fold model vs stored probabilities
  G  LSTM forward pass       numpy LSTM cell (gate order i, f, g, o) + head vs stored probabilities
  H  RF-mix                  (1 - lambda) p_RF + lambda pi from the stored RF-orig fold vs stored RF-mix
  I  HNB temperature         softmax(log p_HNB / T) vs stored HNB-T (same fold, stored T)
  J  HMM filtering           explicit per-row forward recursion from hmm.json vs stored probabilities
  K  HNB base refit          naive-Bayes likelihood rebuilt from raw arrays (own cut points, counts, Gaussian) vs stored
Usage: python scripts/unified_spatial_experiment9/audit/reference_models.py   (torch is used only to READ state
dicts; no xgboost / sklearn.ensemble in this process)
"""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from src.unified_spatial_experiment9 import common as C  # noqa: E402
from src.unified_spatial_experiment9 import registry as R  # noqa: E402

OUT = C.OUT_DIR / "audit"
RNG = np.random.default_rng(31)
results = []


def rec(check, item, ok, value, tol, note=""):
    results.append({"check": check, "item": item, "pass": bool(ok), "max_abs_deviation": value, "tolerance": tol, "note": note})
    print(f"{'PASS' if ok else 'FAIL'} {check} {item}: {value} (tol {tol}) {note}", flush=True)


def ck(arm, v, c, k):
    d = C.ckpt_dir(arm, v, c, k)
    return d if C.is_complete(d) else None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    canon, feats = C.load_inputs()
    man = canon.manifest
    y, fold = canon.y, canon.fold
    # ---------------------------------------------------------------- A class order
    task = yaml.safe_load((ROOT / "configs/actions15_360current_v1.yaml").read_text())
    from src.unified_benchmark.evaluation import CLASSES
    order = None
    for key in ("classes", "taxonomy", "class_order"):
        if key in task:
            order = task[key]
            break
    if isinstance(order, dict):
        order = order.get("classes") or order.get("order")
    rec("A class order", "CLASSES vs task config", order is None or list(order) == list(CLASSES), 0, 0,
        "config key not found; compared with manifest names" if order is None else "")
    names = man.groupby("target_class_id")["target_class"].first() if "target_class" in man else None
    if names is not None:
        rec("A class order", "manifest target names", all(names.loc[i] == CLASSES[i] for i in names.index), 0, 0)
    # ---------------------------------------------------------------- B history windows
    tb = canon.inputs.table[["match_id", "period", "seq_pos", "event_id", "symbol_id"]]
    seqs = {}
    for (m, p), g in tb.groupby(["match_id", "period"], sort=False):
        g = g.sort_values("seq_pos")
        seqs[(m, p)] = (dict(zip(g.event_id, range(len(g)))), g.symbol_id.to_list())
    pos_ok = True
    for w in (1, 2, 5):
        Hp = canon.history_ids(w)
        sample = RNG.choice(len(man), 20000, replace=False)
        bad = 0
        for i in sample:
            r = man.iloc[i]
            idx, sym = seqs[(r.match_id, r.period)]
            t = idx[r.current_event_id]
            ref = [sym[t - w + 1 + j] if t - w + 1 + j >= 0 else 15 for j in range(w)]
            bad += int(list(Hp[i]) != ref)
            if w == 5 and t != r.seq_pos:
                pos_ok = False
        rec("B history windows", f"H{w} (20,000 random rows)", bad == 0, bad, 0, "number of differing rows")
    rec("B history windows", "seq_pos == position in the (match, period) sequence", pos_ok, 0, 0)
    # ---------------------------------------------------------------- C S-DISC
    from src.unified_spatial_experiment9.models_count import discrete_state
    z_ref = feats["actor_pitch_zone"].to_numpy()
    o5 = feats["opponents_within_5m"].to_numpy()
    p_ref = np.array([3 if np.isnan(v) else (0 if v == 0 else (1 if v == 1 else 2)) for v in o5])
    rec("C S-DISC", "ZONE", np.array_equal(discrete_state("S-DISC-ZONE", feats), z_ref.astype(int)), 0, 0)
    rec("C S-DISC", "PRESS", np.array_equal(discrete_state("S-DISC-PRESS", feats), p_ref), 0, 0)
    rec("C S-DISC", "ZP", np.array_equal(discrete_state("S-DISC-ZP", feats), z_ref.astype(int) * 4 + p_ref), 0, 0)
    # ---------------------------------------------------------------- D group membership
    from src.spatial_experiment8.registry import FEATURES
    by_group = {}
    for f in FEATURES:
        by_group.setdefault(f["group"], []).append(f["name"])
    want = {"S-ACTOR": 9, "S-LOCAL": 10, "S-DIRECTIONAL": 7, "S-SHAPE": 14, "S-VIS": 10}
    rec("D groups", "group sizes", {g: len(v) for g, v in by_group.items()} == want, 0, 0, str({g: len(v) for g, v in by_group.items()}))
    fcs = R.feature_configurations(R.load_config())
    bad = []
    for name, fc in fcs.items():
        groups = []
        for g in fc.spatial:
            groups += ["S-ACTOR", "S-LOCAL", "S-DIRECTIONAL", "S-SHAPE"] if g == "S-GEO" else [g]
        ref = [c for g in groups for c in by_group[g]]
        if sorted(ref) != sorted(fc.spatial_columns) or len(set(fc.spatial_columns)) != len(fc.spatial_columns):
            bad.append(name)
    rec("D groups", f"{len(fcs)} configurations: columns == union of groups", not bad, len(bad), 0, ",".join(bad))
    rec("D groups", "31 configurations", len(fcs) == 31, len(fcs), 0)
    # ---------------------------------------------------------------- E preprocessing (fold 0, H1+S-GEO+S-VIS columns)
    from src.spatial_experiment8.models import SpatialPreprocessor
    from src.spatial_experiment8.registry import CATEGORICAL
    cols = fcs["H5+S-GEO+S-VIS"].spatial_columns
    f0 = next(g for g in canon.inputs.folds if g.fold_id == 0)
    tr = np.isin(canon.match, list(f0.train_match_ids))
    S = feats[cols]
    pre = SpatialPreprocessor(cols).fit(S.to_numpy(np.float64)[tr])
    sample = RNG.choice(np.where(fold == 0)[0], 5000, replace=False)
    Zp = pre.transform(S.to_numpy(np.float64)[sample])
    Str = S[tr]
    num = [c for c in cols if c not in CATEGORICAL]
    parts = []
    for c in num:
        mu, sd = Str[c].mean(), Str[c].std(ddof=0)
        mu = 0.0 if np.isnan(mu) else mu
        sd = 1.0 if (np.isnan(sd) or sd < 1e-12) else sd
        parts.append(((S[c].iloc[sample].fillna(mu) - mu) / sd).to_numpy())
    ind = [c for c in num if 0 < Str[c].isna().sum() < len(Str)]
    for c in ind:
        parts.append(S[c].iloc[sample].isna().to_numpy(float))
    Zr = np.column_stack(parts)
    dev = float(np.abs(Zp[:, :Zr.shape[1]] - Zr).max())
    rec("E preprocessing", f"numeric + indicators ({Zr.shape[1]} of {Zp.shape[1]} columns)", dev <= 1e-12, dev, 1e-12)
    if Zp.shape[1] > Zr.shape[1]:
        rest = Zp[:, Zr.shape[1]:]
        rec("E preprocessing", "categorical one-hot block is 0/1 with one 1 per categorical column",
            set(np.unique(rest)) <= {0.0, 1.0} and np.allclose(rest.sum(1), sum(1 for c in cols if c in CATEGORICAL)), 0, 0)
    # ---------------------------------------------------------------- F / G neural forward passes
    import torch
    for kind, cfgname in (("MLP", "H5+S-GEO+S-VIS"), ("MLP", "H2+S-GEO"), ("LSTM", "H5+S-GEO+S-VIS"), ("LSTM", "H1+S-GEO"),
                          ("LSTM", "H5")):
        for k in (0, 3):
            d = ck("primary", kind, cfgname, k)
            if d is None:
                rec(f"{'F' if kind == 'MLP' else 'G'} {kind} forward", f"{cfgname} fold {k}", True, None, 2e-5, "SKIPPED: checkpoint pending")
                continue
            meta = json.loads((d / "meta.json").read_text())
            sd = {n: t.double().numpy() for n, t in torch.load(io.BytesIO((d / "model.pt").read_bytes()), weights_only=True).items()}
            fc = fcs[cfgname]
            fk = next(g for g in canon.inputs.folds if g.fold_id == k)
            trk = np.isin(canon.match, list(fk.train_match_ids))
            Sk = feats[fc.spatial_columns].to_numpy(np.float64) if fc.spatial_columns else np.zeros((len(y), 0))
            prek = SpatialPreprocessor(fc.spatial_columns).fit(Sk[trk]) if fc.spatial_columns else None
            rows = np.where(fold == k)[0]
            sel = RNG.choice(len(rows), 3000, replace=False)
            ii = rows[sel]
            Z = (prek.transform(Sk[ii]).astype(np.float32).astype(np.float64)) if prek else np.zeros((len(ii), 0))
            H = canon.history_ids(fc.window)[ii]
            if kind == "MLP":
                w = fc.window
                offs = [16 * j for j in range(w)]                       # positions 0..w-2: 16 symbols, last: 15
                a = np.tile(sd["bias1"], (len(ii), 1))
                for j in range(w):
                    a += sd["emb.weight"][H[:, j] + offs[j]]
                if Z.shape[1]:
                    a += Z @ sd["lin_s.weight"].T
                lin = sorted({int(n.split(".")[1]) for n in sd if n.startswith("body.")})
                for li, L in enumerate(lin):
                    a = np.maximum(a, 0.0)
                    a = a @ sd[f"body.{L}.weight"].T + sd[f"body.{L}.bias"]
                logit = a
            else:
                layers = len({n.split("_l")[1][0] for n in sd if n.startswith("lstm.weight_ih_l")})
                hdim = sd["lstm.weight_hh_l0"].shape[1]
                x = np.eye(16)[H]                                        # (n, w, 16)
                for L in range(layers):
                    Wi, Wh = sd[f"lstm.weight_ih_l{L}"], sd[f"lstm.weight_hh_l{L}"]
                    b = sd[f"lstm.bias_ih_l{L}"] + sd[f"lstm.bias_hh_l{L}"]
                    h = np.zeros((len(ii), hdim))
                    c = np.zeros((len(ii), hdim))
                    outs = []
                    for t in range(x.shape[1]):
                        g = x[:, t] @ Wi.T + h @ Wh.T + b
                        i_, f_, g_, o_ = np.split(g, 4, axis=1)
                        sig = lambda v: 1 / (1 + np.exp(-v))  # noqa: E731
                        c = sig(f_) * c + sig(i_) * np.tanh(g_)
                        h = sig(o_) * np.tanh(c)
                        outs.append(h)
                    x = np.stack(outs, axis=1)
                u = np.concatenate([x[:, -1], Z], axis=1)
                hid = np.maximum(u @ sd["head.0.weight"].T + sd["head.0.bias"], 0.0)
                logit = hid @ sd["head.3.weight"].T + sd["head.3.bias"]
            logit = logit - logit.max(1, keepdims=True)
            P = np.exp(logit) / np.exp(logit).sum(1, keepdims=True)
            stored = np.load(d / "proba.npy")[sel]
            dev = float(np.abs(P - stored).max())
            rec(f"{'F' if kind == 'MLP' else 'G'} {kind} forward", f"{cfgname} fold {k} (3,000 rows)", dev <= 2e-5, dev, 2e-5,
                f"d_spatial {meta['d_spatial_input']}")
    # ---------------------------------------------------------------- H RF-mix
    n_rf = 0
    for cfgname in ("H1", "H5", "H5+S-GEO", "H1+S-GEO", "S-GEO", "H5+S-GEO+S-VIS"):
        for k in range(5):
            do, dm = ck("primary", "RF-orig", cfgname, k), ck("primary", "RF-mix", cfgname, k)
            if do is None or dm is None:
                continue
            m = json.loads((dm / "meta.json").read_text())
            p, lam, pi = np.load(do / "proba.npy"), float(m["selected_lambda"]), np.asarray(m["class_prior_pi"])
            ytr = y[np.isin(canon.match, list(next(g for g in canon.inputs.folds if g.fold_id == k).train_match_ids))]
            pi_ref = (np.bincount(ytr, minlength=15) + 1.0) / (len(ytr) + 15)
            q = (1 - lam) * p + lam * pi_ref
            q = q / q.sum(1, keepdims=True)
            dev = float(np.abs(q - np.load(dm / "proba.npy")).max())
            rec("H RF-mix", f"{cfgname} fold {k}", dev <= 1e-12 and np.allclose(pi, pi_ref, atol=1e-15), dev, 1e-12, f"lambda {lam}")
            n_rf += 1
    if not n_rf:
        rec("H RF-mix", "no RF checkpoint yet", True, None, 1e-12, "SKIPPED: pending")
    # ---------------------------------------------------------------- I HNB temperature
    n_h = 0
    for base in ("HNB-hist", "HNB-gauss"):
        for cfgname in ("H1", "H5", "H1+S-GEO", "H5+S-GEO", "S-ACTOR", "H5+S-GEO+S-VIS"):
            for k in (0, 2, 4):
                db, dt = ck("primary", base, cfgname, k), ck("primary", base + "-T", cfgname, k)
                if db is None or dt is None:
                    continue
                T = float(json.loads((dt / "meta.json").read_text())["temperature"])
                with np.errstate(divide="ignore"):
                    lp = np.log(np.load(db / "proba.npy")) / T
                lp = lp - lp.max(1, keepdims=True)
                q = np.exp(lp) / np.exp(lp).sum(1, keepdims=True)
                dev = float(np.abs(q - np.load(dt / "proba.npy")).max())
                rec("I HNB temperature", f"{base} {cfgname} fold {k}", dev <= 1e-9, dev, 1e-9, f"T = {T:.4f}")
                n_h += 1
    if not n_h:
        rec("I HNB temperature", "no HNB checkpoint yet", True, None, 1e-9, "SKIPPED: pending")
    # ---------------------------------------------------------------- J HMM
    for cfgname in ("H1", "H2", "H5", "H5+S-DISC-ZONE"):
        k = 1
        d = ck("primary", "HMM", cfgname, k)
        if d is None:
            rec("J HMM filtering", f"{cfgname} fold {k}", True, None, 1e-9, "SKIPPED: pending")
            continue
        m = json.loads((d / "hmm.json").read_text())
        A, st, BE = np.asarray(m["transmat"]), np.asarray(m["startprob"]), np.asarray(m["event_emission"])
        BZ = np.asarray(m["zone_emission"]) if m["zone_emission"] is not None else None
        pi = np.ones(len(A)) / len(A)
        for _ in range(100000):                                     # power iteration
            nxt = pi @ A
            if np.abs(nxt - pi).max() < 1e-15:
                break
            pi = nxt
        fc = R.discrete_configurations(R.load_config()).get(cfgname) or fcs[cfgname]
        rows = np.where(fold == k)[0]
        sel = RNG.choice(len(rows), 2000, replace=False)
        P = np.zeros((len(sel), 15))
        Hk = canon.history_ids(fc.window)
        zone = feats["actor_pitch_zone"].to_numpy()
        for r_, s_ in enumerate(sel):
            i = rows[s_]
            win = [e for e in Hk[i] if e != 15]
            first = int(man.seq_pos.iloc[i]) - len(win) + 1
            b = st.copy() if first == 0 else pi.copy()
            for j, e in enumerate(win):
                if j > 0:
                    b = b @ A
                b = b * BE[:, e]
                if j == len(win) - 1 and BZ is not None and fc.discrete == "S-DISC-ZONE":
                    b = b * BZ[:, int(zone[i])]
                b = b / b.sum()
            P[r_] = (b @ A) @ BE
        dev = float(np.abs(P - np.load(d / "proba.npy")[sel]).max())
        rec("J HMM filtering", f"{cfgname} fold {k} (2,000 rows)", dev <= 1e-9, dev, 1e-9)
    # ---------------------------------------------------------------- K HNB base model refit from the definition
    # Added 2026-12-10 after the full evaluation: HNB with spatial columns is far worse than the frequency
    # model, so the naive-Bayes likelihood itself (not only the temperature) is rebuilt here from raw arrays.
    # Only alpha, the column list and the column types are read from the stored meta.
    cap = int(R.load_config()["families"]["HNB"]["count_cap"])
    nb_bins = int(R.load_config()["families"]["HNB"]["n_bins"])
    y_all = canon.y
    for base, cfgname, k in (("HNB-hist", "H1+S-GEO", 0), ("HNB-gauss", "H1+S-GEO", 0),
                             ("HNB-hist", "S-ACTOR", 2), ("HNB-hist", "H5+S-GEO+S-VIS", 4),
                             ("HNB-gauss", "H5+S-GEO", 3)):
        d = ck("primary", base, cfgname, k)
        if d is None:
            rec("K HNB refit", f"{base} {cfgname} fold {k}", False, None, 1e-9, "checkpoint missing")
            continue
        meta = json.loads((d / "meta.json").read_text())
        a, cols, types = float(meta["selected_alpha"]), meta["spatial_columns"], meta["feature_types"]
        fc = fcs[cfgname]
        trm, vam = fold != k, fold == k
        ytr, n = y_all[trm], int(vam.sum())
        nk = np.bincount(ytr, minlength=15).astype(float)
        z = np.tile(np.log(nk / nk.sum()), (n, 1))
        if fc.window:
            Hh = canon.history_ids(fc.window)
            for j in range(fc.window):
                V = 15 if j == fc.window - 1 else 16
                cnt = np.bincount(Hh[trm, j] * 15 + ytr, minlength=V * 15).reshape(V, 15)
                z += np.log((cnt + a) / (nk + a * V))[Hh[vam, j]]
        for c, t in zip(cols, types):
            v = feats[c].to_numpy(np.float64)
            vt, vv = v[trm], v[vam]
            if base == "HNB-gauss" and t == "continuous":
                ob = ~np.isnan(vt)
                pooled = np.nanvar(vt)
                mu = np.array([vt[(ytr == q) & ob].mean() for q in range(15)])
                var = np.array([vt[(ytr == q) & ob].var() for q in range(15)])
                var = np.maximum(var, 1e-3 * pooled)
                pm = (np.array([((ytr == q) & ~ob).sum() for q in range(15)]) + a) / (nk + 2 * a)
                ll = np.where(np.isnan(vv)[:, None], np.log(pm),
                              np.log1p(-pm) - 0.5 * (np.log(2 * np.pi * var) + (np.nan_to_num(vv)[:, None] - mu) ** 2 / var))
                z += ll
                continue
            if t == "continuous":
                e = np.unique(np.quantile(vt[~np.isnan(vt)], np.linspace(0, 1, nb_bins + 1)[1:-1]))
                L = len(e) + 2
                lev = lambda x, e=e: np.searchsorted(e, np.nan_to_num(x), side="right")  # noqa: E731
            elif t == "count":
                L = cap + 2
                lev = lambda x: np.minimum(np.nan_to_num(x), cap).astype(np.int64)  # noqa: E731
            elif t == "binary":
                L = 3
                lev = lambda x: np.nan_to_num(x).astype(np.int64)  # noqa: E731
            else:                                                   # categorical: registered levels + missing
                L = int(meta["n_levels"][cols.index(c)])
                lev = lambda x: np.nan_to_num(x).astype(np.int64)  # noqa: E731
            lt = np.where(np.isnan(vt), L - 1, lev(vt))
            lv = np.where(np.isnan(vv), L - 1, lev(vv))
            cnt = np.bincount(lt * 15 + ytr, minlength=L * 15).reshape(L, 15)
            z += np.log((cnt + a) / (nk + a * L))[lv]
        z = z - z.max(1, keepdims=True)
        P = np.exp(z) / np.exp(z).sum(1, keepdims=True)
        stored = np.load(d / "proba.npy")
        dev = float(np.abs(P - stored).max())
        with np.errstate(divide="ignore"):
            nll = float(-np.log(P[np.arange(n), y_all[vam]]).mean())
        rec("K HNB refit", f"{base} {cfgname} fold {k}", dev <= 1e-9, dev, 1e-9,
            f"alpha {a}; {len(cols)} spatial cols; fold NLL {nll:.4f}; mean max p {P.max(1).mean():.4f}")
    df = pd.DataFrame(results)
    df.to_csv(OUT / "audit1_reference_models.csv", index=False)
    summ = {"checks": len(df), "passed": int(df["pass"].sum()), "failed": int((~df["pass"]).sum()),
            "skipped_pending": int(df.note.str.startswith("SKIPPED").sum()), "pass": bool(df["pass"].all())}
    (OUT / "audit1_reference_models.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
