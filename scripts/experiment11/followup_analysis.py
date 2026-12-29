r"""Experiment 11 follow-up (2026-12-29): lightweight analyses of EXISTING development OOF predictions. No training.

Parts (run one or several: `python scripts/experiment11/followup_analysis.py paired rules examples fifty clip`):
  paired    XGB|H5+S+T vs MLP|H5+S+T (seeds 0, 1, 2): log loss, Brier, macro-AP, accuracy, macro-F1, balanced accuracy;
            pooled and per outer fold; argmax (R0) and, for the decision metrics, also the nested rules R1 / R4.
  rules     R1 vs R4 (F1 rules rebuilt from the stored probabilities and f1_selected_parameters.csv; gate: predicted
            counts and TP per class equal f1_per_class.csv exactly), all 14 F1 cells; per-class P/R/F1 for XGB|H5+S+T.
  examples  deterministic real situations for every actual class: R1 corrects R0 / R1 introduces an error / both wrong.
  fifty     50/50: AUC, AP against prevalence, effect of information (all intervals match-level).
  clip      clipped log loss of the affected cells under eps = 1e-15 (experiment 11 code) and eps = 2^-52 (standard).

Differences are always (second - first) as named in the column `difference`. Intervals: paired match-level percentile
bootstrap, 304 matches, B = 1000, seed 7 (src/experiment11/bootstrap.py; the same draws for every method), 95 %, not
adjusted for multiplicity. All results are exploratory (post hoc). Per-fold intervals resample only that fold's matches.
Safety: only the 304 manifest matches are used; `examples` opens the raw events of the selected matches only, after
checking that they are manifest matches and not final-test ids.
Output: results/experiment11_followup_2026-12-29/tables/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.experiment11.f1_decision_layer import CELLS  # noqa: E402
from src.experiment11 import bootstrap as BS  # noqa: E402
from src.experiment11 import metrics as MX  # noqa: E402
from src.experiment11 import predictions as PR  # noqa: E402

OUT = ROOT / "results/experiment11_followup_2026-12-29/tables"
F1 = ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/f1_decision"
K, C = 15, PR.CLASSES
R0, R1, R4 = "R0 argmax", "R1 prior-power (macro-F1)", "R4 class offsets (macro-F1)"
EPS_STD = 2.0 ** -52


# ---------------------------------------------------------------- weighted (cluster-bootstrap) ranking metrics
class Ranker:
    """AP and one-vs-rest AUC of one score column under row weights w = multiplicity of the row's match.
    Ties share one threshold (as in scikit-learn); integer weights equal physical duplication of rows."""

    def __init__(self, score: np.ndarray, pos: np.ndarray, g: np.ndarray):
        o = np.argsort(-score, kind="stable")
        s, self.g = score[o], g[o]
        end = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
        start = np.r_[0, end[:-1] + 1]
        grp = np.repeat(np.arange(len(end)), end - start + 1)
        self.ip = np.flatnonzero(pos[o])
        self.gp = self.g[self.ip]
        self.e, self.s = end[grp[self.ip]], start[grp[self.ip]]
        self.pe = np.searchsorted(self.ip, self.e, side="right")      # positives with rank <= group end
        self.ps = np.searchsorted(self.ip, self.s, side="left")       # positives before the group

    def __call__(self, m: np.ndarray) -> tuple[float, float]:
        cw = np.r_[0.0, np.cumsum(m[self.g])]
        wp = m[self.gp]
        cp = np.r_[0.0, np.cumsum(wp)]
        P, N = cp[-1], cw[-1] - cp[-1]
        if P == 0 or N == 0:
            return np.nan, np.nan
        tot, tp = cw[self.e + 1], cp[self.pe]
        prec = np.divide(tp, tot, out=np.zeros_like(tp), where=tot > 0)
        fp_end, fp_start = tot - tp, cw[self.s] - cp[self.ps]
        return float((wp * prec).sum() / P), float((wp * (N - 0.5 * (fp_end + fp_start))).sum() / (P * N))


def ap_reps_fast(score: np.ndarray, pos: np.ndarray, g: np.ndarray, W: np.ndarray, chunk: int = 4000) -> np.ndarray:
    """AP for every weight row of W (B, G): identical to Ranker, but all replicates at once. For each distinct threshold
    that contains a positive, the rows (positives) of every match at or above it are counted; counts @ weights gives the
    weighted totals. The entries are integers far below 2^24, so float32 is exact there; the ratios are float64."""
    G = W.shape[1]
    o = np.argsort(-score, kind="stable")
    s, gg, pp = score[o], g[o], pos[o]
    grp = np.r_[0, np.cumsum(np.diff(s) != 0)]
    keep = np.unique(grp[pp])                                         # thresholds with at least one positive
    lev = np.searchsorted(keep, grp, side="left")                     # first kept threshold at or below the row's score
    ok = lev < len(keep)
    lev, gg, pp = lev[ok], gg[ok], pp[ok]
    Wt = W.T.astype(np.float32)
    ca, cp, num = np.zeros(G), np.zeros(G), np.zeros(len(W))
    b = np.searchsorted(lev, np.arange(0, len(keep) + chunk, chunk))
    for j in range(len(b) - 1):
        q, m = slice(b[j], b[j + 1]), min(chunk, len(keep) - j * chunk)
        code = (lev[q] - j * chunk) * G + gg[q]
        A = np.bincount(code, minlength=m * G).reshape(m, G)
        Q = np.bincount(code[pp[q]], minlength=m * G).reshape(m, G)
        A_c, Q_c = A.cumsum(0) + ca, Q.cumsum(0) + cp
        ca, cp = A_c[-1], Q_c[-1]
        tot, tp, wp = (z.astype(np.float32) @ Wt for z in (A_c, Q_c, Q))
        num += np.divide(wp.astype(np.float64) * tp, tot, out=np.zeros(tot.shape), where=tot > 0).sum(0)
    return num / (W @ cp)


def ap_auc_reps(P, y, g, W, classes=range(K)):
    """-> (point AP, point AUC, AP reps (B, len(classes)), AUC reps)."""
    ones, ap0, au0, apr, aur = np.ones(W.shape[1]), [], [], [], []
    for c in classes:
        r = Ranker(P[:, c], y == c, g)
        a, u = r(ones)
        z = np.array([r(w) for w in W])
        ap0.append(a), au0.append(u), apr.append(z[:, 0]), aur.append(z[:, 1])
    return np.array(ap0), np.array(au0), np.array(apr).T, np.array(aur).T


# ---------------------------------------------------------------- decisions and confusion-matrix metrics
def cm_metrics(cm: np.ndarray) -> dict:
    tp, sup, pred = np.diagonal(cm, axis1=-2, axis2=-1), cm.sum(-1), cm.sum(-2)
    with np.errstate(invalid="ignore", divide="ignore"):
        rec = np.where(sup > 0, tp / sup, np.nan)
        prec = np.where(pred > 0, tp / pred, np.nan)
        f1 = np.where(sup + pred > 0, 2 * tp / (sup + pred), 0.0)
    return {"accuracy": tp.sum(-1) / cm.sum((-2, -1)), "macro_f1": f1.mean(-1), "balanced_accuracy": np.nanmean(rec, -1),
            "weighted_f1": (f1 * sup).sum(-1) / sup.sum(-1), "_precision": prec, "_recall": rec, "_f1": f1}


def rule_decisions(label: str, P: np.ndarray, y, fold, sel: pd.DataFrame) -> dict:
    """R0 / R1 / R4 decisions from the stored probabilities and the stored nested parameters."""
    L = np.log(np.maximum(P, 1e-300))
    d = {r: np.empty(len(y), int) for r in (R0, R1, R4)}
    s = sel[sel.cell == label].set_index("outer_fold")
    for v in range(5):
        m = fold == v
        lp = np.log(np.bincount(y[~m], minlength=K) / (~m).sum())
        b = s.loc[v, [f"offset_{c}" for c in C]].to_numpy(float)
        S = L[m] - s.at[v, "gamma_macro_f1"] * lp
        d[R0][m], d[R1][m], d[R4][m] = L[m].argmax(1), S.argmax(1), (S + b).argmax(1)
    return d


class Ctx:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        self.man = PR.load_manifest()
        self.y, self.fold = self.man.target_class_id.to_numpy(), self.man.fold_id.to_numpy()
        self.g, self.G = BS.group_index(self.man.match_id.to_numpy())
        self.W = BS.draws(self.G)
        self.cnt = np.bincount(self.g, minlength=self.G).astype(float)
        self.gfold = np.zeros(self.G, int)
        self.gfold[self.g] = self.fold
        self.disc = {(c.source, c.family, c.config): c for c in PR.discover()}
        self.sel = pd.read_csv(F1 / "f1_selected_parameters.csv")
        self.pc = pd.read_csv(F1 / "f1_per_class.csv")
        self.key = {lab: k for lab, _, k in CELLS}

    def P(self, key):
        return PR.load(self.disc[key], self.man)[0]

    def decisions(self, label, P):
        d = rule_decisions(label, P, self.y, self.fold, self.sel)
        for r, yh in d.items():                                       # gate: identical to the published F1 decisions
            q = self.pc[(self.pc.cell == label) & (self.pc.rule == r)].sort_values("class_id")
            tp = np.bincount(self.y[yh == self.y], minlength=K)
            if not (np.array_equal(np.bincount(yh, minlength=K), q.predicted.to_numpy())
                    and np.array_equal(tp, (q.predicted - q.false_positives).to_numpy())):
                raise RuntimeError(f"{label} {r}: decisions do not reproduce f1_per_class.csv")
        return d

    def cms(self, yh):
        return BS.per_group_confusion(self.y, yh, self.g, self.G)

    def fold_W(self, v, B=1000):
        """Within-fold match bootstrap (weights 0 outside the fold)."""
        ids = np.flatnonzero(self.gfold == v)
        w = np.zeros((B, self.G))
        w[:, ids] = BS.draws(len(ids), B=B)
        return w


def rec(scope, metric, a, b, reps, **kw):
    lo, hi = BS.ci(reps)
    l90, h90 = BS.ci(reps, 0.90)
    return {"scope": scope, "metric": metric, **kw, "value_first": a, "value_second": b, "difference": b - a,
            "ci95_low": lo, "ci95_high": hi, "ci90_low": l90, "ci90_high": h90, "ci95_excludes_0": bool(lo > 0 or hi < 0)}


def scopes(x: Ctx):
    yield "pooled", np.ones(x.G), x.W
    for v in range(5):
        yield f"fold {v}", (x.gfold == v).astype(float), x.fold_W(v)


# ---------------------------------------------------------------- 1. XGB vs MLP
def paired(x: Ctx):
    n, rows, per_class, store = len(x.y), [], [], {}
    labs = {"XGB": "XGB|H5+S+T", "MLP seed 0": "MLP|H5+S+T", "MLP seed 1": "MLP|H5+S+T seed1", "MLP seed 2": "MLP|H5+S+T seed2"}
    sc = list(scopes(x))
    for nm, lab in labs.items():
        P = x.P(x.key[lab])
        E = P.copy()
        E[np.arange(n), x.y] -= 1
        d = x.decisions(lab, P)
        st = {"ll": BS.per_group_sum(-np.log(MX.true_prob(P, x.y)), x.g, x.G), "br": BS.per_group_sum((E ** 2).sum(1), x.g, x.G),
              "cm": {r: x.cms(yh) for r, yh in d.items()}, "ap": {}}
        for scope, one, W in sc:
            ids = np.flatnonzero(one)                                  # matches of this scope (all, or one fold)
            m = one[x.g] > 0
            gl = np.searchsorted(ids, x.g[m])
            WW = np.vstack([np.ones(len(ids)), W[:, ids]])
            A = np.array([ap_reps_fast(P[m, c], x.y[m] == c, gl, WW) for c in range(K)]).T
            st["ap"][scope] = (A[0], A[1:])
        store[nm] = st
        print(f"paired: {nm} done", flush=True)

    def metrics(st, scope, one, W):
        out = {"log_loss_strict": ((one @ st["ll"]) / (one @ x.cnt), (W @ st["ll"]) / (W @ x.cnt)),
               "brier": ((one @ st["br"]) / (one @ x.cnt), (W @ st["br"]) / (W @ x.cnt)),
               "macro_ap": (st["ap"][scope][0].mean(), st["ap"][scope][1].mean(1))}
        for r, cm in st["cm"].items():
            a, b = cm_metrics(np.einsum("g,gij->ij", one, cm)), cm_metrics(np.einsum("bg,gij->bij", W, cm))
            for k in ("accuracy", "macro_f1", "balanced_accuracy"):
                out[f"{k} [{r[:2]}]"] = (float(a[k]), b[k])
        return out
    for scope, one, W in sc:
        M = {nm: metrics(st, scope, one, W) for nm, st in store.items()}
        M["MLP mean of 3 seeds"] = {k: tuple(np.mean([M[f"MLP seed {s}"][k][i] for s in range(3)], axis=0) for i in (0, 1)) for k in M["XGB"]}
        for nm in list(M)[1:]:
            for k in M["XGB"]:
                rows.append(rec(scope, k, float(M["XGB"][k][0]), float(M[nm][k][0]), M[nm][k][1] - M["XGB"][k][1], first="XGB|H5+S+T", second=nm))
    # per match: share of matches in which XGB has the lower mean loss; per class AP
    for nm in list(store)[1:]:
        for k in ("ll", "br"):
            rows.append({"scope": "share of matches with lower XGB loss", "metric": {"ll": "log_loss_strict", "br": "brier"}[k], "first": "XGB|H5+S+T",
                         "second": nm, "difference": float((store["XGB"][k] < store[nm][k]).mean())})
        a, b = store["XGB"]["ap"]["pooled"], store[nm]["ap"]["pooled"]
        for c in range(K):
            per_class.append(rec("pooled", "ap", a[0][c], b[0][c], b[1][:, c] - a[1][:, c], **{"class": C[c]}, first="XGB|H5+S+T", second=nm))
    pd.DataFrame(rows).to_csv(OUT / "xgb_vs_mlp_paired.csv", index=False)
    pd.DataFrame(per_class).to_csv(OUT / "xgb_vs_mlp_ap_per_class.csv", index=False)


# ---------------------------------------------------------------- 2. R1 vs R4
def rules(x: Ctx):
    rows, pcs, comp = [], [], []
    for lab, key in x.key.items():
        P = x.P(key)
        d = x.decisions(lab, P)
        cm = {r: x.cms(yh) for r, yh in d.items()}
        for scope, one, W in scopes(x):
            a, b = (cm_metrics(np.einsum("g,gij->ij", one, cm[r])) for r in (R1, R4))
            ra, rb = (cm_metrics(np.einsum("bg,gij->bij", W, cm[r])) for r in (R1, R4))
            for k in ("macro_f1", "balanced_accuracy", "accuracy", "weighted_f1"):
                rows.append(rec(scope, k, float(a[k]), float(b[k]), rb[k] - ra[k], cell=lab, first="R1", second="R4"))
            if scope == "pooled" and lab in ("XGB|H5+S+T", "MLP|H5+S+T"):
                z = cm_metrics(cm[R0].sum(0))
                for m in ("precision", "recall", "f1"):
                    for c in range(K):
                        pcs.append(rec(scope, m, a[f"_{m}"][c], b[f"_{m}"][c], rb[f"_{m}"][:, c] - ra[f"_{m}"][:, c], cell=lab, first="R1", second="R4",
                                       **{"class": C[c]}, value_R0=z[f"_{m}"][c], predicted_R0=int((d[R0] == c).sum()), predicted_R1=int((d[R1] == c).sum()),
                                       predicted_R4=int((d[R4] == c).sum()), support=int((x.y == c).sum())))
        s = x.sel[x.sel.cell == lab]
        off = s[[f"offset_{c}" for c in C]].to_numpy()
        ch = d[R1] != d[R4]
        comp.append({"cell": lab, "gamma_R1_by_fold": " ".join(f"{q:g}" for q in s.gamma_macro_f1), "max_range_over_folds_of_an_offset": float(np.ptp(off, axis=0).max()),
                     "offset_with_max_range": C[int(np.ptp(off, axis=0).argmax())], "n_offset_values_at_grid_edge": int((np.abs(off) == 3).sum()),
                     "share_rows_R1_ne_R4": float(ch.mean()), "changed_R1_correct": int((ch & (d[R1] == x.y)).sum()),
                     "changed_R4_correct": int((ch & (d[R4] == x.y)).sum()), "changed_both_wrong": int((ch & (d[R1] != x.y) & (d[R4] != x.y)).sum())})
        print(f"rules: {lab} done", flush=True)
    io = pd.read_csv(F1 / "f1_inner_vs_outer.csv").dropna(subset=["inner_macro_f1_selected"])
    io["optimism"] = io.inner_macro_f1_selected - io.outer_macro_f1
    op = io.pivot_table(index="cell", columns=io.rule.str[:2], values="optimism").add_prefix("mean_optimism_")
    pd.DataFrame(comp).merge(op, left_on="cell", right_index=True).to_csv(OUT / "r1_vs_r4_complexity.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "r1_vs_r4_metrics.csv", index=False)
    pd.DataFrame(pcs).to_csv(OUT / "r1_vs_r4_per_class.csv", index=False)


# ---------------------------------------------------------------- 3. examples
def raw_line(e: dict | None) -> str:
    if e is None:
        return "-"
    t = e["type"]["name"]
    sub = e.get(t.lower().replace(" ", "_").replace("*", ""), {})
    det = [sub[k]["name"] for k in ("type", "outcome", "height", "body_part") if isinstance(sub.get(k), dict)]
    return f"{e['minute']:02d}:{e['second']:02d} {t} - {e.get('player', {}).get('name', '?')} ({e['team']['name']})" + (f" [{', '.join(det)}]" if det else "")


def examples(x: Ctx):
    lab = "XGB|H5+S+T"
    P = x.P(x.key[lab])
    d = x.decisions(lab, P)
    y, a, b, e = x.y, d[R0], d[R1], x.man.e_t.to_numpy()
    n = len(y)
    pt = P[np.arange(n), y]
    prior = np.stack([np.bincount(y[x.fold != v], minlength=K) / (x.fold != v).sum() for v in range(5)])[x.fold]
    ch = a != b
    if not (prior[np.arange(n), b] < prior[np.arange(n), a])[ch].all():
        raise RuntimeError("R1 switched to a class that is not rarer than the argmax class")
    cat = {"corrected by R1": (a != y) & (b == y), "new error by R1": (a == y) & (b != y), "both wrong": (a != y) & (b != y)}
    rows = [{"class": C[c], "support": int((y == c).sum()), "both right": int(((y == c) & (a == y) & (b == y)).sum()),
             **{k: int((m & (y == c)).sum()) for k, m in cat.items()},
             "both wrong, same label": int((cat["both wrong"] & ~ch & (y == c)).sum()),
             "both wrong, label changed": int((cat["both wrong"] & ch & (y == c)).sum())} for c in range(K)]
    T = pd.DataFrame(rows)
    T["net correct (R1 - R0)"] = T["corrected by R1"] - T["new error by R1"]
    T.loc[len(T)] = ["TOTAL", *T.drop(columns="class").sum()]
    T.to_csv(OUT / "r0_r1_transition_counts.csv", index=False)
    sw = pd.DataFrame({"actual": y[ch], "R0": a[ch], "R1": b[ch]})
    sw["result"] = np.where(sw.R1 == sw.actual, "corrected", np.where(sw.R0 == sw.actual, "new error", "both wrong"))
    q = sw.groupby(["R0", "R1", "result"]).size().unstack(fill_value=0).reset_index()
    q["R0"], q["R1"] = q.R0.map(dict(enumerate(C))), q.R1.map(dict(enumerate(C)))
    q["switches"] = q[["corrected", "new error", "both wrong"]].sum(axis=1)
    q.sort_values("switches", ascending=False).to_csv(OUT / "r0_r1_switches.csv", index=False)

    # representative row: within (actual class, category) take the most frequent (e_t, R0, R1) pattern (ties: smallest
    # ids), and in it the row with the median p(actual) (ties: smallest row_id)
    pick = []
    for c in range(K):
        for k, m in cat.items():
            i = np.flatnonzero(m & (y == c))
            if not len(i):
                pick.append({"actual": C[c], "category": k, "n_category": 0})
                continue
            code = (e[i] * 1000 + a[i]) * 1000 + b[i]
            u, cn = np.unique(code, return_counts=True)
            j = i[code == u[cn.argmax()]]
            j = j[np.lexsort((j, pt[j]))]
            pick.append({"actual": C[c], "category": k, "n_category": len(i), "n_pattern": len(j), "row_id": int(j[(len(j) - 1) // 2])})
    split = json.loads((ROOT / "results/markov_hmm_pilot/split_manifest.json").read_text())
    final, dev = {int(i) for i in split["final_test_match_ids"]}, set(x.man.match_id.astype(int))
    if dev & final:
        raise RuntimeError("manifest contains final-test matches")
    S = pd.read_parquet(ROOT / "data/interim/spatial_features_experiment8/spatial_features.parquet",
                        columns=["actor_distance_to_goal", "nearest_opponent_distance", "opponents_within_5m"])
    tg = pd.read_parquet(ROOT / "data/interim/temporal_experiment10/temporal_features.parquet", columns=["t_gap_lag1_s"])
    names = np.array(C + ["<START>"])
    gam = x.sel[x.sel.cell == lab].set_index("outer_fold").gamma_macro_f1
    cache = {}
    for p in pick:
        if "row_id" not in p:
            continue
        i = p["row_id"]
        r = x.man.iloc[i]
        mid = int(r.match_id)
        assert mid in dev and mid not in final
        if mid not in cache:
            ev = json.loads((ROOT / f"data/raw/statsbomb/data/events/{mid}.json").read_text(encoding="utf-8"))
            cache[mid] = {v["id"]: v for v in ev}, " v ".join(v["team"]["name"] for v in ev if v["type"]["name"] == "Starting XI")
        ev, title = cache[mid]
        cur, nxt = ev[r.current_event_id], ev[r.target_event_id]
        assert cur["type"]["name"] == r.current_class and nxt["type"]["name"] == r.target_class
        s = np.exp(np.log(P[i]) - gam[r.fold_id] * np.log(prior[i]))
        top = np.argsort(-P[i], kind="stable")[:4]
        p.update({"match_id": mid, "match": title, "period": int(r.period), "fold": int(r.fold_id), "current_event_id": r.current_event_id,
                  "history": " > ".join(names[r[["e_tm4", "e_tm3", "e_tm2", "e_tm1", "e_t"]].to_numpy(int)]), "current": C[r.e_t], "R0": C[a[i]], "R1": C[b[i]],
                  "p_actual": pt[i], "p_R0": P[i, a[i]], "p_R1": P[i, b[i]], "prior_R0": prior[i, a[i]], "prior_R1": prior[i, b[i]],
                  "score_ratio_R1_over_R0": s[b[i]] / s[a[i]], "top4": ", ".join(f"{C[c]} {P[i, c]:.3f}" for c in top),
                  "current_event_raw": raw_line(cur), "next_event_raw (not a model input)": raw_line(nxt), "same_team": cur["team"]["id"] == nxt["team"]["id"],
                  "distance_to_goal": S.actor_distance_to_goal[i], "nearest_opponent": S.nearest_opponent_distance[i],
                  "opponents_within_5m": S.opponents_within_5m[i], "gap_lag1_s": tg.t_gap_lag1_s[i]})
    pd.DataFrame(pick).to_csv(OUT / "examples_r0_r1.csv", index=False)
    print(T.to_string(), flush=True)


# ---------------------------------------------------------------- 4a. 50/50 "chance level"
def fifty(x: Ctx):
    cells = [("XGB|H1", x.key["XGB|H1"]), ("XGB|H5", x.key["XGB|H5"]), ("XGB|H5+S", x.key["XGB|H5+S"]), ("XGB|H5+S+T", x.key["XGB|H5+S+T"]),
             ("MLP|H5+S+T", x.key["MLP|H5+S+T"])]
    prev = (x.W @ np.bincount(x.g[x.y == 14], minlength=x.G)) / (x.W @ x.cnt)
    p0, st, rows = float((x.y == 14).mean()), {}, []
    nl = {}
    for lab, key in cells:
        P = x.P(key)
        ap, au, apr, aur = ap_auc_reps(P, x.y, x.g, x.W, [14])
        m = x.y == 14
        nl[lab] = BS.per_group_sum(np.where(m, -np.log(P[:, 14]), 0), x.g, x.G)
        rank = (P > P[:, [14]]).sum(1)[m] + 1
        st[lab] = (ap[0], au[0], apr[:, 0], aur[:, 0])
        rows.append({"cell": lab, "n_positive": int(m.sum()), "prevalence": p0, "AP": ap[0], "AP_low": BS.ci(apr[:, 0])[0], "AP_high": BS.ci(apr[:, 0])[1],
                     "AP_over_prevalence": ap[0] / p0, "lift_low": BS.ci(apr[:, 0] / prev)[0], "lift_high": BS.ci(apr[:, 0] / prev)[1],
                     "AUC": au[0], "AUC_low": BS.ci(aur[:, 0])[0], "AUC_high": BS.ci(aur[:, 0])[1], "max_p": float(P[:, 14].max()),
                     "median_rank_when_actual": float(np.median(rank)), "share_top3_when_actual": float((rank <= 3).mean()),
                     "mean_nll_when_actual": nl[lab].sum() / m.sum()})
    npos = np.bincount(x.g[x.y == 14], minlength=x.G).astype(float)
    for a, b in (("XGB|H1", "XGB|H5"), ("XGB|H5", "XGB|H5+S"), ("XGB|H1", "XGB|H5+S+T")):
        A, B = st[a], st[b]
        dn = (x.W @ (nl[b] - nl[a])) / (x.W @ npos)
        rows.append({"cell": f"difference {b} - {a}", "AP": B[0] - A[0], "AP_low": BS.ci(B[2] - A[2])[0], "AP_high": BS.ci(B[2] - A[2])[1],
                     "AUC": B[1] - A[1], "AUC_low": BS.ci(B[3] - A[3])[0], "AUC_high": BS.ci(B[3] - A[3])[1],
                     "mean_nll_when_actual": (nl[b] - nl[a]).sum() / npos.sum(), "nll_low": BS.ci(dn)[0], "nll_high": BS.ci(dn)[1]})
    pd.DataFrame(rows).to_csv(OUT / "fifty_fifty_discrimination.csv", index=False)
    q = pd.read_csv(ROOT / "results/experiment11_audit_behaviour_imbalance_2026-12-28/behaviour/all_cells_per_class.csv", usecols=["cell", "class", "ap", "recall", "argmax_count"])
    q = q[q["class"] == "50/50"].assign(lift=lambda t: t.ap / p0).sort_values("ap")
    q.to_csv(OUT / "fifty_fifty_all_410_cells.csv", index=False)
    print(pd.DataFrame(rows).T.to_string(), "\n410 cells: lift", q.lift.describe().to_string(), "\ncells with AP <= 1.5 x prevalence:\n", q[q.lift <= 1.5].to_string(), flush=True)


# ---------------------------------------------------------------- 4b. clipping conventions
def clip(x: Ctx):
    rows = []
    X11 = ROOT / "data/interim/experiment11"
    todo = [(f"exp9 {c.family}|{c.config}", c) for c in x.disc.values() if c.source in ("exp7", "exp9")
            and c.family.startswith(("RF-H5", "RF-orig", "HNB-gauss", "HNB-hist")) and c.config in ("H1", "H2", "H5", "H1+S-GEO", "H2+S-GEO", "H5+S-GEO", "RF-H5_seed1", "RF-H5_seed2")]
    todo = [(f"{c.source} {c.family}|{c.config}", c) for _, c in todo]
    for sub in ("f2_rf/RF-orig", "f4_nb_f64"):
        for dd in sorted(p.parent for p in (X11 / sub).rglob("fold0") if p.is_dir()):
            c = PR.Cell("exp11", dd.parent.name if sub == "f4_nb_f64" else "RF-orig", dd.name.replace("_", "+"), dd)
            todo.append((f"{sub.split('_')[0].upper()} {c.key}", c))
    for lab, c in todo:
        try:
            P, _ = PR.load(c, x.man)
        except (PR.AlignmentError, FileNotFoundError) as err:
            rows.append({"cell": lab, "note": f"not loaded: {type(err).__name__}: {err}"})
            continue
        pt = MX.true_prob(P, x.y)
        with np.errstate(divide="ignore"):
            s = float(-np.log(pt).mean())
        lo, hi = float(-np.log(np.maximum(pt, 1e-15)).mean()), float(-np.log(np.clip(pt, EPS_STD, 1 - EPS_STD)).mean())
        rows.append({"cell": lab, "strict": s, "n_true_class_zero": int((pt == 0).sum()), "n_below_2^-52": int((pt < EPS_STD).sum()), "n_below_1e-15": int((pt < 1e-15).sum()),
                     "clipped_eps_1e-15 (exp 11 code)": lo, "clipped_eps_2^-52 (standard)": hi, "difference": hi - lo})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "clipping_conventions.csv", index=False)
    print(t.to_string(), flush=True)


if __name__ == "__main__":
    parts = sys.argv[1:] or ["paired", "rules", "examples", "fifty", "clip"]
    ctx = Ctx()
    for name in parts:
        print(f"== {name}", flush=True)
        {"paired": paired, "rules": rules, "examples": examples, "fifty": fifty, "clip": clip}[name](ctx)
