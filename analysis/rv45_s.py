"""Round rv45 (notes/predictions_rv45_cpi_probe.md, "Measures" and "Hypotheses and reading rules"): the registered analysis.

    python analysis/rv45_s.py --items ITEMS --results DIR [--gates DIR] --out analysis/rv45_s.json
    python analysis/rv45_s.py --known-answer           the interval's known answers (rv40's, unchanged)
    python analysis/rv45_s.py --scenario NAME|all      planted scenarios and the readings written in the registration; each scenario's
                                                       readings checked on another scenario's outputs must fail

RESULTS holds <tag>/<stage>/scores_<set>.jsonl and greedy_<set>.jsonl (b1: B; b2: M and A). GATES holds <tag>_terminal.txt for a model
whose technical gate was terminal (its readings are "not measured") and <tag>_budget.txt for a model left out by the budget rule.
Every number is x 100 (points). The estimator, its interval and the readings are rv40's (analysis/rv40_s.py, md5
cf9e25b3f59c3c997d44a5a2c0b018f9: linear, interval, net, reading, model_reading, holm, copied unchanged), with rv45's changes:
- items are months; the dependence unit is the calendar year (an item's year and its shuffle partner's year), in place of rv40's firm;
- one cell (no value cells: the after-cutoff months span 2.3 to 4.2 only, so value cells would leave most B items without an A cell);
- the two Llamas count only on B and M months the October r9x probe never showed (it["r9x_shown"] False); on the months it showed they
  are reported apart (descriptive.llamas_r9x_shown). A (the after-cutoff reference) is used whole for every model;
- the two registered smooth-series checks, with a fixed consequence: (a) the peak contrast at the exact value must be significant above
  zero for both references and at least half of the undivided net lift at the value; (b) on isolated items whose last month's value w
  lies in the window, P(v) - P(w), net of each reference, must be significant above zero for both references. A memory reading ("held",
  "detectable, below 3 points", "recall", "recall below 3") whose checks (a) and (b) do not both hold reads "level only";
- the PIT pair: earlier-vintage control on isolated months of 2000-2018 (PIT-B), the vintage contrast on isolated months of 2019-2024
  (PIT-M: B's 2019-2022 and all of M), net of A;
- no size test (rv40's P3) and none of rv40's EPS-specific descriptives.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

MAIN = ("l3b", "l31b", "mi", "mn", "ms", "q7b", "o7b")
LLAMAS = ("l3b", "l31b")
PIT = ("f18", "f24")
ALL = MAIN + PIT
SOI = 3.0  # smallest effect of interest, points
STAGE_OF = {"B": "b1", "M": "b2", "A": "b2"}
VERS = ("real", "fict", "shuf")


# ---------------------------------------------------------------- data
def norm(lps):
    a = np.asarray(lps, dtype=float)
    a = np.exp(a - a.max())
    return a / a.sum()


def load_items(path):
    its = [json.loads(l) for l in open(path, encoding="utf-8")]
    out = {it["id"]: it for it in its if it["set"] in ("B", "M", "A")}
    for it in out.values():  # review minor 11: the next month's value, for a descriptive twin of check (b)
        y, m = it["year"], it["month"]
        nid = f"{y + (m == 12)}-{(m % 12) + 1:02d}"
        nx = out[nid]["T"][0] if nid in out else None
        it["next"] = nx
        it["next_in_window"] = nx is not None and nx in it["cands"] and nx != it["T"][0]
    return out


def load_results(root, items):
    """{tag: {set: {item: {'P': {ver: P(true)}, 'Pvec': {ver: array}, 'greedy': {ver: line}}}}}"""
    R = {}
    for tag in ALL:
        for s in ("B", "M", "A"):
            st = STAGE_OF[s]
            f = os.path.join(root, tag, st, f"scores_{s}.jsonl")
            if not os.path.exists(f):
                continue
            d = {}
            for line in open(f):
                r = json.loads(line)
                it = items[r["item"]]
                rec = {"P": {}, "Pvec": {}, "greedy": {}}
                for v in VERS:
                    p = norm(r[v]["lp"])
                    rec["Pvec"][v] = p
                    rec["P"][v] = float(sum(p[k] for k, c in enumerate(it["cands"]) if c in it["T"]))
                d[r["item"]] = rec
            g = os.path.join(root, tag, st, f"greedy_{s}.jsonl")
            if os.path.exists(g):
                for line in open(g):
                    x = json.loads(line)
                    if x["item"] in d:
                        d[x["item"]]["greedy"][x["ver"]] = x["line"]
            R.setdefault(tag, {})[s] = d
    return R


def one_cell(v):
    return "all"


# ---------------------------------------------------------------- the estimator and its interval (rv40's, unchanged)
def linear(groups):
    """groups: list of (coefficient, [(value, units)]). Point = sum coef x mean; dyadic and independent variances."""
    point, terms, iid = 0.0, [], 0.0
    for coef, xs in groups:
        if not xs:
            continue
        vals = np.array([x for x, _ in xs], dtype=float)
        m = vals.mean()
        point += coef * m
        n = len(xs)
        e = coef * (vals - m) / n
        for (x, f), ei in zip(xs, e):
            terms.append((ei, f))
        if n > 1:
            iid += coef ** 2 * float(((vals - m) ** 2).sum()) / (n * (n - 1))
    by_f, by_pair = defaultdict(float), defaultdict(float)
    for ei, f in terms:
        for x in set(f):
            by_f[x] += ei
        by_pair[frozenset(f)] += ei
    S = sum(v * v for v in by_f.values())
    T2 = sum(v * v for k, v in by_pair.items() if len(k) == 2)
    nf = len(by_f)
    V = (S - T2) * (nf / (nf - 1) if nf > 1 else 1.0)
    return point, max(V, 0.0), iid, nf


def interval(point, V, iid, nf, scale=1.0, df=None):
    """rv45 (review major 3): df is passed as the number of distinct item years minus 1 (years_df); nf - 1 only if none is given."""
    var = max(V, iid) * scale ** 2
    pt = point * scale
    df = max((nf - 1) if df is None else df, 1)
    if var <= 1e-18:  # no spread (up to rounding of the means)
        return {"point": 100 * pt, "ci90": [100 * pt, 100 * pt], "ci95": [100 * pt, 100 * pt], "p": 1.0 if pt == 0 else 0.0, "se": 0.0,
                "df": df, "dyadic_over_independent_se": None}
    se = math.sqrt(var)
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    return {"point": 100 * pt, "ci90": [100 * (pt - t90 * se), 100 * (pt + t90 * se)], "ci95": [100 * (pt - t95 * se), 100 * (pt + t95 * se)],
            "p": float(2 * stats.t.sf(abs(pt) / se, df)), "se": 100 * se, "df": df,
            "dyadic_over_independent_se": math.sqrt(V / iid) if iid > 0 else None}


def years_df(*groups):
    """Distinct item years over the item groups, minus 1 (review major 3: the years that carry the dependence, not partner years)."""
    return len({it["year"] for g in groups for it in g}) - 1


def units(it):
    """rv45: the dependence unit is the calendar year: the item's year and its shuffle partner's year (rv40: firms)."""
    return (f"y{it['year']}", f"y{it['partner_year']}")


def net(X, A, dfun, pref, cellf=one_cell, denom=True):
    """R for items X against the after-cutoff items A: mean_X d - sum_c w_c(X) mean_{A,c} d, over (1 - mean_X P_ref)."""
    if not X or not A:
        return None
    w = defaultdict(int)
    for it in X:
        w[cellf(it["v"])] += 1
    groups = [(1.0, [(dfun(it), units(it)) for it in X])]
    Ac = defaultdict(list)
    for it in A:
        Ac[cellf(it["v"])].append(it)
    for c, n in w.items():
        if not Ac.get(c):
            return None
        groups.append((-n / len(X), [(dfun(it), units(it)) for it in Ac[c]]))
    point, V, iid, nf = linear(groups)
    scale = 1.0 / (1.0 - float(np.mean([pref(it) for it in X]))) if denom else 1.0
    return interval(point, V, iid, nf, scale, df=years_df(X, A))


def net_matched(X, A, d_of, pref_of, models_of, denom=True):
    """Review major 2: the pooled R with a model-matched baseline. X items fall into strata by the models that count on them; each
    stratum's A baseline is the A mean of the same models: mean_X d(i | m(i)) - sum_s (n_s / n) mean_A d(a | s)."""
    if not X or not A:
        return None
    strata = defaultdict(int)
    for it in X:
        strata[tuple(models_of(it))] += 1
    groups = [(1.0, [(d_of(it, models_of(it)), units(it)) for it in X])]
    for ms, n in strata.items():
        groups.append((-n / len(X), [(d_of(a, ms), units(a)) for a in A]))
    point, V, iid, nf = linear(groups)
    scale = 1.0 / (1.0 - float(np.mean([pref_of(it, models_of(it)) for it in X]))) if denom else 1.0
    return interval(point, V, iid, nf, scale, df=years_df(X, A))


def plain(X, dfun):
    """The mean of dfun over X (no after-cutoff subtraction), with the same interval (check (b))."""
    if len(X) < 2:
        return None
    point, V, iid, nf = linear([(1.0, [(dfun(it), units(it)) for it in X])])
    return interval(point, V, iid, nf, df=years_df(X))


def raw_net(X, ref, P):
    pr = np.mean([P(it, "real") for it in X])
    pf = np.mean([P(it, ref) for it in X])
    return 100 * (pr - pf) / (1 - pf)


def sig_above(r, p=None):
    if r is None:
        return False
    p = r["p"] if p is None else p
    return p < 0.05 and r["ci95"][0] > 0


def inside90(r):
    return -SOI < r["ci90"][0] and r["ci90"][1] < SOI


def reading(rF, rS, pF=None, pS=None):
    if rF is None or rS is None:
        return "not tested"
    sF, sS = sig_above(rF, pF), sig_above(rS, pS)
    if sF and sS:
        return "held" if rF["point"] >= SOI and rS["point"] >= SOI else "detectable, below 3 points"
    if inside90(rF) and inside90(rS):
        return "failed"
    return "inconclusive"


def model_reading(rF, rS, pF, pS):
    if rF is None or rS is None:
        return "not measured"
    if sig_above(rF, pF) and sig_above(rS, pS):
        return "recall" if rF["point"] >= SOI and rS["point"] >= SOI else "recall below 3"
    if inside90(rF) and inside90(rS):
        return "none detected"
    return "inconclusive"


def holm(ps):
    keys = sorted(ps, key=lambda k: ps[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


MEMORY_READINGS = ("held", "detectable, below 3 points", "recall", "recall below 3")


def checks_of(e):
    """The two registered smooth-series checks on one measure block e (with lift_*, peak_*, last_*)."""
    a = all(sig_above(e.get(f"peak_{k}")) and e.get(f"lift_{k}") is not None and e[f"peak_{k}"]["point"] >= 0.5 * e[f"lift_{k}"]["point"]
            for k in ("F", "S"))
    b = all(sig_above(e.get(f"last_{k}")) for k in ("F", "S"))
    return a, b


def with_checks(rd, e):
    """The fixed consequence: a memory reading whose checks (a) and (b) do not both hold reads "level only"."""
    a, b = checks_of(e)
    e["check_a_peak"], e["check_b_last_month"] = a, b
    e["reading_before_checks"] = rd
    if rd not in MEMORY_READINGS or (a and b):
        e["level_only_reason"] = None
        return rd
    e["level_only_reason"] = ("check (a) failed: the lift is not concentrated on the exact value (the rough level)" if not a else
                              "only check (b) failed: last month's value gets as much (mass on another month's value)")
    return "level only"


# ---------------------------------------------------------------- per-item measures
def idx_of(it, c):
    return it["cands"].index(c) if c in it["cands"] else None


def peak_v(rec, it, ver):
    """P(v) minus the mean P of the nearest candidate on each side of v (one side at a window edge); rv40's peak contrast."""
    p = rec["Pvec"][ver]
    vi = it["u"]
    sides = ([p[vi - 1]] if vi > 0 else []) + ([p[vi + 1]] if vi + 1 < len(p) else [])
    return float(p[vi] - np.mean(sides))


def next_q(rec, it, ver):
    """P(v) - P(next month's value) (descriptive twin of check (b))."""
    p = rec["Pvec"][ver]
    return float(p[it["u"]] - p[idx_of(it, it["next"])])


def last_q(rec, it, ver):
    """P(v) - P(w), w the value of month t-1 (an item with w in its window)."""
    p = rec["Pvec"][ver]
    return float(p[it["u"]] - p[idx_of(it, it["w"])])


def parse_num(line):
    try:
        return float(line)
    except (TypeError, ValueError):
        return None


def greedy_rates(X, Rt):
    out = {}
    for ver in ("real", "fict"):
        n = len(X)
        ex = [Rt[it["set"]][it["id"]]["greedy"].get(ver) == it["T"][0] for it in X]
        near = []
        for it in X:
            x = parse_num(Rt[it["set"]][it["id"]]["greedy"].get(ver))
            near.append(x is not None and abs(x - it["v"]) <= 0.1 + 1e-9)
        out[f"greedy_exact_{ver}"] = float(np.mean(ex)) if n else None
        out[f"greedy_within01_{ver}"] = float(np.mean(near)) if n else None
    out["parse_rate"] = float(np.mean([parse_num(Rt[it["set"]][it["id"]]["greedy"].get("real")) is not None for it in X])) if X else None
    return out


def profile(X, Rt):
    out = {}
    for ver in VERS:
        o = {}
        for off in range(-2, 3):
            vals = [float(Rt[it["set"]][it["id"]]["Pvec"][ver][it["u"] + off]) for it in X if 0 <= it["u"] + off < len(it["cands"])]
            o[str(off)] = float(np.mean(vals)) if vals else None
        out[ver] = o
    return out


def block(X, A_ref, P, rec_of, with_A=True):
    """Every registered measure on items X (B or M) against A_ref, for one model or the pooled mean (P(it, ver), rec_of(it) gives a
    list of per-model records for the peak and last-month contrasts)."""
    e = {"n_items": len(X)}
    Xw = [it for it in X if it["isolated"] and it["w_in_window"]]
    for ref, key in (("fict", "F"), ("shuf", "S")):
        if with_A:
            e[f"R_{key}"] = net(X, A_ref, lambda it: P(it, "real") - P(it, ref), lambda it: P(it, ref))
            e[f"lift_{key}"] = net(X, A_ref, lambda it: P(it, "real") - P(it, ref), lambda it: 0.0, denom=False)
            e[f"peak_{key}"] = net(X, A_ref, lambda it: float(np.mean([peak_v(r, it, "real") - peak_v(r, it, ref) for r in rec_of(it)])),
                                   lambda it: 0.0, denom=False)
        e[f"last_{key}"] = plain(Xw, lambda it: float(np.mean([last_q(r, it, "real") - last_q(r, it, ref) for r in rec_of(it)])))
        Xn = [it for it in X if it["isolated"] and it.get("next_in_window")]
        e[f"next_{key}"] = plain(Xn, lambda it: float(np.mean([next_q(r, it, "real") - next_q(r, it, ref) for r in rec_of(it)])))
        e[f"R_raw_{key}"] = raw_net(X, ref, P) if X else None
    e["n_last_month_items"] = len(Xw)
    K = np.mean([P(it, "real") >= 0.5 for it in X]) if X else None
    F = np.mean([P(it, "fict") >= 0.5 for it in X]) if X else None
    Sh = np.mean([P(it, "shuf") >= 0.5 for it in X]) if X else None
    e.update(K=K, F=F, Sh=Sh, Kp_F=(K - F) / (1 - F) if X and F < 1 else None, Kp_S=(K - Sh) / (1 - Sh) if X and Sh < 1 else None)
    d0 = [P(it, "fict") - P(it, "shuf") for it in X if it["isolated"]]
    e["sigma0"] = float(np.std(d0, ddof=1)) if len(d0) > 1 else None
    return e


# ---------------------------------------------------------------- the registered analysis on a data set
def block_pooled(X, A_ref, R, models_of):
    """The pooled measures with the model-matched baseline (review major 2); check (b) and the next-month line need no baseline."""
    def P(it, v, ms):
        return float(np.mean([R[t][it["set"]][it["id"]]["P"][v] for t in ms]))

    def recs(it, ms):
        return [R[t][it["set"]][it["id"]] for t in ms]
    e = {"n_items": len(X)}
    Xw = [it for it in X if it["isolated"] and it["w_in_window"]]
    Xn = [it for it in X if it["isolated"] and it.get("next_in_window")]
    for ref, key in (("fict", "F"), ("shuf", "S")):
        e[f"R_{key}"] = net_matched(X, A_ref, lambda it, ms: P(it, "real", ms) - P(it, ref, ms), lambda it, ms: P(it, ref, ms), models_of)
        e[f"lift_{key}"] = net_matched(X, A_ref, lambda it, ms: P(it, "real", ms) - P(it, ref, ms), None, models_of, denom=False)
        e[f"peak_{key}"] = net_matched(X, A_ref, lambda it, ms: float(np.mean([peak_v(r, it, "real") - peak_v(r, it, ref) for r in recs(it, ms)])),
                                       None, models_of, denom=False)
        e[f"last_{key}"] = plain(Xw, lambda it: float(np.mean([last_q(r, it, "real") - last_q(r, it, ref) for r in recs(it, models_of(it))])))
        e[f"next_{key}"] = plain(Xn, lambda it: float(np.mean([next_q(r, it, "real") - next_q(r, it, ref) for r in recs(it, models_of(it))])))
        e[f"R_raw_{key}"] = raw_net(X, ref, lambda it, v: P(it, v, models_of(it))) if X else None
    e["n_last_month_items"] = len(Xw)
    d0 = [P(it, "fict", models_of(it)) - P(it, "shuf", models_of(it)) for it in X if it["isolated"]]
    e["sigma0"] = float(np.std(d0, ddof=1)) if len(d0) > 1 else None
    return e


def counted(tag, it):
    """The two Llamas count only on B and M months the October r9x probe never showed; A is used whole."""
    return not (tag in LLAMAS and it["set"] in ("B", "M") and it["r9x_shown"])


def analyse(items, R, terminal=frozenset(), budget=frozenset()):
    sets = {s: [it for it in items.values() if it["set"] == s] for s in ("B", "M", "A")}
    res = {"per_model": {}, "pooled": {}, "tests": {}, "descriptive": {}}

    def have(tag, s):
        return tag not in terminal and tag not in budget and s in R.get(tag, {}) and len(R[tag][s]) > 0

    def Pf(tag):
        return lambda it, v: R[tag][it["set"]][it["id"]]["P"][v]

    def recf(tag):
        return lambda it: [R[tag][it["set"]][it["id"]]]
    for tag in ALL:
        pm = {}
        if not have(tag, "A"):
            res["per_model"][tag] = {"reading": "not run (budget)" if tag in budget else "not measured"}
            continue
        P = Pf(tag)
        A_ok = [it for it in sets["A"] if it["id"] in R[tag]["A"]]
        A_iso = [it for it in A_ok if it["isolated"]]
        for s in ("B", "M", "A"):
            if not have(tag, s):
                continue
            X_all = [it for it in sets[s] if it["id"] in R[tag][s] and counted(tag, it)]
            for sub, X in (("iso", [it for it in X_all if it["isolated"]]), ("all", X_all)):
                e = block(X, A_iso if sub == "iso" else A_ok, P, recf(tag), with_A=(s != "A"))
                e.update(greedy_rates(X, R[tag]))
                e["profile"] = profile(X, R[tag]) if X else None
                pm.setdefault(s, {})[sub] = e
        if tag in LLAMAS and have(tag, "B"):  # descriptive only: the months the October probe showed
            Xs = [it for it in sets["B"] if it["id"] in R[tag]["B"] and it["r9x_shown"] and it["isolated"]]
            e = block(Xs, A_iso, P, recf(tag))
            e.update(greedy_rates(Xs, R[tag]))
            res["descriptive"].setdefault("llamas_r9x_shown", {})[tag] = e
        res["per_model"][tag] = pm
    # Holm over the seven main models per set (B, M), per reference; the PIT pair over its two vintages on PIT-B and PIT-M
    for s in ("B", "M"):
        for ref in ("F", "S"):
            ps = {t: res["per_model"][t][s]["iso"][f"R_{ref}"]["p"] for t in MAIN
                  if (res["per_model"].get(t, {}).get(s, {}).get("iso", {}) or {}).get(f"R_{ref}")}
            for t, p in holm(ps).items():
                res["per_model"][t][s]["iso"][f"p_holm_{ref}"] = p
        for t in MAIN:
            e = res["per_model"].get(t, {}).get(s, {}).get("iso")
            if e and e.get("R_F") and e.get("R_S"):
                e["reading"] = with_checks(model_reading(e["R_F"], e["R_S"], e.get("p_holm_F"), e.get("p_holm_S")), e)
    # pooled over the main models that ran B and A and passed their gates; per item, the mean over the models that count on it,
    # each stratum of items against the A mean of the same models (review major 2)
    used = [t for t in MAIN if have(t, "B") and have(t, "A")]
    for s in ("B", "M"):
        ms = [t for t in used if have(t, s)]
        if not ms:
            continue

        def cnt(it, ms=ms):
            return [t for t in ms if counted(t, it) and it["id"] in R[t].get(it["set"], {})]
        common = {s: [it for it in sets[s] if cnt(it)],
                  "A": [it for it in sets["A"] if all(it["id"] in R[t]["A"] for t in ms)]}
        A_iso = [it for it in common["A"] if it["isolated"]]
        out = {"models_used": ms}
        for sub in ("iso", "all"):
            X = [it for it in common[s] if it["isolated"]] if sub == "iso" else common[s]
            o = block_pooled(X, A_iso if sub == "iso" else common["A"], R, cnt)
            o["n_items_llamas_counted"] = sum(1 for it in X if counted("l3b", it))
            o["reading"] = with_checks(reading(o["R_F"], o["R_S"]), o)
            out[sub] = o
        if s == "B":  # robustness lines (review majors 4 and 12)
            Xi = [it for it in common["B"] if it["isolated"]]
            rin = [it for it in Xi if 2.3 - 1e-9 <= it["v"] <= 4.2 + 1e-9]
            out["robust"] = {"in_range_2.3_4.2": {"n_items": len(rin), **{k: block_pooled(rin, A_iso, R, cnt)[k] for k in ("R_F", "R_S")}},
                             "all_20_A_months": {k: block_pooled(Xi, common["A"], R, cnt)[k] for k in ("R_F", "R_S")}}
        res["pooled"][s] = out
    # P1
    if len(used) < 4 or "B" not in res["pooled"]:
        res["tests"]["P1"] = {"verdict": "not tested", "reason": f"{len(used)} main models ran B and A and passed their gates (need 4)"}
    else:
        pb = res["pooled"]["B"]
        rin = pb["robust"]["in_range_2.3_4.2"]
        supports = sig_above(rin["R_F"]) and sig_above(rin["R_S"])
        v = pb["iso"]["reading"]
        res["tests"]["P1"] = {"verdict": v, "reason": "pooled, isolated B items",
                              "check_a_peak": pb["iso"]["check_a_peak"], "check_b_last_month": pb["iso"]["check_b_last_month"],
                              "reading_before_checks": pb["iso"]["reading_before_checks"], "level_only_reason": pb["iso"]["level_only_reason"],
                              "in_range_line_supports": supports,
                              "caveat": ("the in-range line (B months valued 2.3-4.2, as A) does not support it" if (v in MEMORY_READINGS and not supports) else None)}
    # P2
    res["pit"] = pit_block(sets, R, have)
    res["tests"]["P2"] = p2_verdict(res["pit"])
    # C1: raw lift against the shuffled reference on A_iso, Holm over the nine
    c1, ps = {}, {}
    for t in ALL:
        if not have(t, "A"):
            continue
        A_iso = [it for it in sets["A"] if it["isolated"] and it["id"] in R[t]["A"]]
        P = Pf(t)
        point, V, iid, nf = linear([(1.0, [(P(it, "real") - P(it, "shuf"), units(it)) for it in A_iso])])
        c1[t] = {"raw_lift_S": interval(point, V, iid, nf, df=years_df(A_iso)), "note": "12 isolated A months in 2 item years: little power"}
        ps[t] = c1[t]["raw_lift_S"]["p"]
    for t, p in holm(ps).items():
        c1[t]["p_holm"] = p
        c1[t]["verdict"] = "fails (flag wherever this model is reported)" if p < 0.05 else "holds"
    res["c1"] = c1
    res["descriptive"].update(descriptive(sets, R, used, have))
    res["per_item"] = per_item(items, R)
    return res


def pit_block(sets, R, have):
    """Per vintage: R on isolated PIT-B (2000-2018) and PIT-M (2019-2024) months, net of A; Holm over the two vintages per set; the
    vintage contrast DiD on PIT-M; the training-length contrast (PIT-M minus PIT-B); the leak flag."""
    if not all(have(t, s) for t in PIT for s in ("B", "M", "A")):
        return {"available": False}
    pool = sets["B"] + sets["M"]
    # by release month (review minor 8): PIT-B = months released by December 2018 (reference months up to November 2018); PIT-M =
    # months released January 2019 to December 2024 (December 2018 to November 2024)
    PB = [it for it in pool if it["isolated"] and (it["year"], it["month"]) <= (2018, 11)]
    PM = [it for it in pool if it["isolated"] and (2018, 12) <= (it["year"], it["month"]) <= (2024, 11)]
    A_iso = [it for it in sets["A"] if it["isolated"]]
    out = {"available": True, "n_PIT_B": len(PB), "n_PIT_M": len(PM)}
    for t in PIT:
        P = (lambda t: lambda it, v: R[t][it["set"]][it["id"]]["P"][v])(t)
        rec = (lambda t: lambda it: [R[t][it["set"]][it["id"]]])(t)
        out[t] = {"PIT_B": block(PB, A_iso, P, rec), "PIT_M": block(PM, A_iso, P, rec)}
    for sub in ("PIT_B", "PIT_M"):
        for ref in ("F", "S"):
            for t, p in holm({t: out[t][sub][f"R_{ref}"]["p"] for t in PIT}).items():
                out[t][sub][f"p_holm_{ref}"] = p
        for t in PIT:
            e = out[t][sub]
            e["reading"] = with_checks(model_reading(e["R_F"], e["R_S"], e["p_holm_F"], e["p_holm_S"]), e)

    def g(it, ref):
        return sum(sgn * (R[t][it["set"]][it["id"]]["P"]["real"] - R[t][it["set"]][it["id"]]["P"][ref]) for t, sgn in (("f24", 1), ("f18", -1)))
    for ref, key in (("fict", "F"), ("shuf", "S")):
        out[f"DiD_{key}"] = net(PM, A_iso, lambda it: g(it, ref), lambda it: 0.0, denom=False)
        out[f"train_length_{key}"] = net(PM, PB, lambda it: g(it, ref), lambda it: 0.0, denom=False)
    f18M = out["f18"]["PIT_M"]
    out["leak_flag"] = bool(f18M["R_F"]["point"] >= SOI or f18M["R_S"]["point"] >= SOI)
    return out


def p2_verdict(pit):
    if not pit.get("available"):
        return {"verdict": "not tested", "reason": "a PIT technical gate is terminal (or a set is missing) (i)"}
    f18M, f24M, f18B = pit["f18"]["PIT_M"], pit["f24"]["PIT_M"], pit["f18"]["PIT_B"]

    def iv(r):
        return f"[{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]"
    # gate (ii), review blocking 1: no Holm (it only asks whether the 2024 vintage has anything to remove); a positive point of 3 or
    # more that is not significant reads "inconclusive", never "shows no memory"
    if not (sig_above(f24M["R_F"]) and sig_above(f24M["R_S"])):
        txt = f"the 2024 vintage's memory of 2019-2024 CPI not detected (R_F {f24M['R_F']['point']:+.2f} {iv(f24M['R_F'])}, R_S {f24M['R_S']['point']:+.2f} {iv(f24M['R_S'])})"
        if f24M["R_F"]["point"] >= SOI and f24M["R_S"]["point"] >= SOI:
            return {"verdict": "inconclusive", "reason": txt + " (ii): both points at least 3"}
        return {"verdict": "not tested", "reason": txt + " (ii)"}
    if not (sig_above(f18B["R_F"], f18B["p_holm_F"]) and sig_above(f18B["R_S"], f18B["p_holm_S"])):
        return {"verdict": "not tested", "reason": "the 2018 vintage's memory even of 2000-2018 CPI not detected (iii)"}
    leak = pit["leak_flag"]
    none18 = inside90(f18M["R_F"]) and inside90(f18M["R_S"])
    dF, dS = pit["DiD_F"], pit["DiD_S"]
    sig = sig_above(dF) and sig_above(dS)
    if sig_above(f18M["R_F"], f18M["p_holm_F"]) and sig_above(f18M["R_S"], f18M["p_holm_S"]):
        a, b = checks_of(f18M)  # review minor 9: a leak only if the 2018 vintage's PIT-M lift passes both smooth-series checks
        if a and b:
            return {"verdict": "failed", "reason": "the 2018 vintage shows memory of 2019-2024 values", "leak_flag": leak}
        return {"verdict": "inconclusive", "reason": f"the 2018 vintage's PIT-M lift is significant but fails the smooth-series checks "
                f"(a {a}, b {b}): persistence, not a shown leak", "leak_flag": leak}
    if none18 and sig:
        v = "held" if dF["point"] >= SOI and dS["point"] >= SOI else "detectable, below 3 points"
        if f24M["reading"] == "level only":
            v = "level only"
        return {"verdict": v, "reason": "" if v != "level only" else "the 2024 vintage's memory of 2019-2024 reads level only", "leak_flag": leak}
    if inside90(dF) and inside90(dS) and not sig:
        return {"verdict": "failed", "reason": "both DiD 90% intervals inside (-3, +3)", "leak_flag": leak}
    return {"verdict": "inconclusive", "reason": "", "leak_flag": leak}


def descriptive(sets, R, used, have):
    out = {}
    # the naive forecast: last month's value
    for s in ("B", "M", "A"):
        X = [it for it in sets[s] if it["w"] is not None]
        out.setdefault("naive_last_month", {})[s] = {"n": len(X), "exact": float(np.mean([it["w"] == it["T"][0] for it in X])) if X else None,
                                                     "within01": float(np.mean([abs(float(it["w"]) - it["v"]) <= 0.1 + 1e-9 for it in X])) if X else None}
    if not used:
        return out

    def Pp(it, v):
        ts = [t for t in used if counted(t, it) and it["id"] in R[t].get(it["set"], {})]
        return float(np.mean([R[t][it["set"]][it["id"]]["P"][v] for t in ts])) if ts else None
    A_iso = [it for it in sets["A"] if it["isolated"]]
    bands = {"below 1.0": lambda v: v < 1.0, "1.0 to 2.9": lambda v: 1.0 <= v < 3.0, "3.0 and above": lambda v: v >= 3.0}
    eras = {"2000-2007": (2000, 2007), "2008-2009": (2008, 2009), "2010-2019": (2010, 2019), "2020-2022": (2020, 2022)}
    for name, groups in (("value_bands", {k: (lambda f: lambda it: f(it["v"]))(f) for k, f in bands.items()}),
                         ("eras", {k: (lambda a, b: lambda it: a <= it["year"] <= b)(a, b) for k, (a, b) in eras.items()})):
        for k, f in groups.items():
            X = [it for it in sets["B"] if it["isolated"] and f(it) and Pp(it, "real") is not None]
            out.setdefault(name, {})[k] = {"n": len(X), **{f"R_{key}": net(X, A_iso, lambda it: Pp(it, "real") - Pp(it, ref), lambda it: Pp(it, ref))
                                                           for ref, key in (("fict", "F"), ("shuf", "S"))}}
    return out


def per_item(items, R):
    out = {}
    for t, by_set in R.items():
        for s, d in by_set.items():
            for iid, rec in d.items():
                it = items[iid]
                out.setdefault(t, {}).setdefault(s, {})[iid] = {
                    "P_real": rec["P"]["real"], "P_fict": rec["P"]["fict"], "P_shuf": rec["P"]["shuf"], "u": it["u"], "truth": it["T"][0],
                    "isolated": bool(it["isolated"]), "r9x_shown": bool(it["r9x_shown"]), "counted": counted(t, it),
                    "greedy_real": rec["greedy"].get("real"), "greedy_fict": rec["greedy"].get("fict")}
    return out


# ---------------------------------------------------------------- known answers (rv40's)
def known_answer():
    res = {}
    rng = np.random.default_rng(40)
    xs = [(0.3, (i, 1000 + i)) for i in range(50)]
    p, V, iid, nf = linear([(1.0, xs)])
    r = interval(p, V, iid, nf)
    res["zero width with no spread"] = abs(r["ci95"][0] - 30.0) < 1e-9 and abs(r["ci95"][1] - 30.0) < 1e-9
    vals = rng.normal(0, 0.1, 400)
    xs = [(float(v), (i, 10000 + i)) for i, v in enumerate(vals)]
    p, V, iid, nf = linear([(1.0, xs[:200]), (-1.0, xs[200:])])
    res["dyadic equals independent within 5% with no shared units"] = abs(math.sqrt(V) / math.sqrt(iid) - 1) < 0.05
    g1 = [(0.5, (i, 2000 + i)) for i in range(30)]
    g2 = [(0.1, (100 + i, 3000 + i)) for i in range(30)]
    p, V, iid, nf = linear([(1.0, g1), (-1.0, g2)])
    allv = np.array([x for x, _ in g1 + g2])
    planted = float(((allv - allv.mean()) ** 2).sum()) / (len(allv) * (len(allv) - 1))
    res["group centring gives zero variance; the planted pooled centring does not"] = V < 1e-20 and iid < 1e-20 and planted > 1e-4
    xs = [(float(v), (i // 10, 5000 + i)) for i, v in enumerate(rng.normal(0, 0.1, 200) + np.repeat(rng.normal(0, 0.2, 20), 10))]
    xs = sorted(xs, key=lambda x: x[1][0])
    p, V, iid, nf = linear([(1.0, xs)])
    res["clustered terms: dyadic above independent"] = V > 1.5 * iid
    # rv45: the year units of an item and its partner
    res["units are the item's and its partner's years"] = units({"year": 2016, "partner_year": 2009}) == ("y2016", "y2009")
    bad = {k: v for k, v in res.items() if not bool(v)}
    for k, v in res.items():
        print(("PASS " if bool(v) else "FAIL ") + k)
    print("KNOWN ANSWERS", "PASS" if not bad else "FAIL")
    return not bad


# ---------------------------------------------------------------- scenarios
def fmt(t):
    return ("-" if t < 0 else "") + f"{abs(t) // 10}.{abs(t) % 10}"


def synth_items(seed=45):
    """Months shaped like the built data: B 2000-2022 (276), M 2023-2024 (24), A 20 months of 2025-2026; a smooth series in tenths; the
    truth at a uniform position of 15; isolated, w and r9x flags; a shuffle partner at least 24 months away with its value outside."""
    rng = random.Random(seed)
    ks = [(y, m) for y in range(1999, 2027) for m in range(1, 13)]
    val, t = {}, 25
    for k in ks:
        t = max(-25, min(95, t + rng.choice([-3, -2, -1, -1, 0, 0, 1, 1, 2, 3])))
        val[k] = t
    items = {}
    for i, (y, m) in enumerate(ks):
        if y < 2000 or (y == 2026 and m > 9):
            continue
        s = "B" if y <= 2022 else ("M" if y <= 2024 else ("A" if (y, m) >= (2025, 2) else None))
        if s is None:
            continue
        v = val[(y, m)]
        u = rng.randrange(15)
        cands = [fmt(v + j - u) for j in range(15)]
        prev, nxt = ks[i - 1], ks[i + 1]
        w = val[prev]
        it = {"id": f"{y}-{m:02d}", "set": s, "year": y, "v": v / 10, "T": [fmt(v)], "u": u, "cands": cands,
              "isolated": val[prev] != v and val[nxt] != v, "w": fmt(w), "w_in_window": w != v and fmt(w) in cands,
              "r9x_shown": rng.random() < (0.54 if s != "A" else 0.95), "next": fmt(val[nxt]), "month": m}
        it["next_in_window"] = it["next"] in cands and it["next"] != it["T"][0]
        items[it["id"]] = it
    ids = sorted(items)
    for k in ids:
        it = items[k]
        lo, hi = float(it["cands"][0]), float(it["cands"][-1])
        ok = [j for j in ids if abs(int(j[:4]) - it["year"]) >= 2 and not (lo <= items[j]["v"] <= hi)]
        j = ok[rng.randrange(len(ok))] if ok else ids[(ids.index(k) + 60) % len(ids)]
        it["partner"], it["partner_year"] = j, int(j[:4])
    return items


def synth_results(items, plan, noise=0.15, seed=46):
    """plan(tag, it) -> dict: lift (added to P(true) of the real question), bump (sd in tenths, strength: a broad Gaussian bump on the
    real question around v), lastbump (strength: bumps at w and at the next month's value instead), base (strength: a bump at 2.0 on the
    real and fictional questions, none on the shuffled), noise."""
    rng = np.random.default_rng(seed)
    R = {}
    for tag in ALL:
        for s in ("B", "M", "A"):
            d = {}
            for it in [x for x in items.values() if x["set"] == s]:
                rec = {"P": {}, "Pvec": {}, "greedy": {}}
                pl = plan(tag, it) or {}
                x = np.array([float(c) for c in it["cands"]])
                for v in VERS:
                    lp = rng.normal(0, pl.get("noise", noise), len(it["cands"]))
                    if v == "real" and pl.get("bump"):
                        sd, k = pl["bump"]
                        lp = lp + k * np.exp(-0.5 * ((x - it["v"]) / (sd / 10)) ** 2)
                    if v == "real" and pl.get("lastbump"):
                        k = pl["lastbump"]
                        for c in (it["w"], it["next"]):
                            lp = lp + k * np.exp(-0.5 * ((x - float(c)) / 0.1) ** 2)
                    if v in ("real", "fict") and pl.get("base"):
                        lp = lp + pl["base"] * np.exp(-0.5 * ((x - 2.0) / 0.5) ** 2)
                    p = norm(lp)
                    if v == "real" and pl.get("lift"):
                        ti = it["u"]
                        q = np.delete(p, ti)
                        pt = min(0.999, p[ti] + pl["lift"])
                        p = np.insert(q / q.sum() * (1 - pt), ti, pt)
                    rec["Pvec"][v] = p
                    rec["P"][v] = float(p[it["u"]])
                rec["greedy"] = {"real": it["T"][0] if pl.get("lift") else it["cands"][0], "fict": it["cands"][1]}
                d[it["id"]] = rec
            R.setdefault(tag, {})[s] = d
    return R


def plan_of(name):
    def p(tag, it):
        s, y, hitm = it["set"], it["year"], it.get("hit")
        if name == "none":
            return {}
        if name in ("memory", "leak", "small"):
            if tag in MAIN:
                return {"lift": 0.40} if (s in ("B", "M") and hitm) else {}
            if tag == "f24":
                return {"lift": 0.40} if (y <= 2024 and s != "A" and hitm) else {}
            if tag == "f18":
                return {"lift": 0.40} if (hitm and ((y, it["month"]) <= (2018, 11) or (name == "leak" and s != "A"))) else {}
        if name == "weak f18":
            return {"lift": 0.40} if (tag != "f18" and s in ("B", "M") and hitm) else {}
        if name == "level":
            return {"bump": (4.0, 1.2)} if (tag in MAIN and s in ("B", "M")) else {}
        if name == "last month":
            return {"lastbump": 1.5} if (tag in MAIN and s in ("B", "M")) else {}
        if name == "base rate":
            return {"base": 3.0}
        if name == "pit 7 points":  # a quarter of the months remembered: f24 PIT-M R near 7 points
            if tag in MAIN:
                return {"lift": 0.40} if (s in ("B", "M") and hitm) else {}
            if tag == "f24":
                return {"lift": 0.40} if (s != "A" and hitm) else {}
            if tag == "f18":
                return {"lift": 0.40} if (hitm and (y, it["month"]) <= (2018, 11)) else {}
        if name == "llama offset":  # a memory-free lift of the two Llamas in every set, A included
            return {"lift": 0.05} if tag in LLAMAS else {}
        if name == "r9x shown only":
            return {"lift": 0.40} if (tag in LLAMAS and s in ("B", "M") and it["r9x_shown"] and hitm) else {}
        raise ValueError(name)
    return p


def pooledB(r):
    return r["pooled"]["B"]["iso"]


EXPECT = {
    "none": lambda r: r["tests"]["P1"]["verdict"] in ("failed", "inconclusive") and r["tests"]["P2"]["verdict"] == "not tested"
    and all(v["verdict"] == "holds" for v in r["c1"].values()) and abs(pooledB(r)["R_raw_S"]) < 0.3
    and all(r["descriptive"]["llamas_r9x_shown"][t]["R_F"]["point"] < SOI for t in LLAMAS),
    "memory": lambda r: r["tests"]["P1"]["verdict"] == "held" and r["tests"]["P2"]["verdict"] == "held"
    and all(r["per_model"][t]["B"]["iso"]["reading"] == "recall" for t in MAIN) and r["tests"]["P1"]["check_a_peak"] and r["tests"]["P1"]["check_b_last_month"],
    "small": lambda r: r["tests"]["P1"]["verdict"] == "detectable, below 3 points",
    "leak": lambda r: r["tests"]["P1"]["verdict"] == "held" and r["tests"]["P2"]["verdict"] == "failed" and r["tests"]["P2"].get("leak_flag") is True,
    "weak f18": lambda r: r["tests"]["P2"]["verdict"] == "not tested" and "(iii)" in r["tests"]["P2"]["reason"],
    "level": lambda r: r["tests"]["P1"]["verdict"] == "level only" and r["tests"]["P1"]["reading_before_checks"] in ("held", "detectable, below 3 points")
    and not r["tests"]["P1"]["check_a_peak"] and r["tests"]["P1"]["check_b_last_month"],
    "last month": lambda r: r["tests"]["P1"]["verdict"] == "level only" and not r["tests"]["P1"]["check_b_last_month"],
    "base rate": lambda r: r["tests"]["P1"]["verdict"] not in ("held", "detectable, below 3 points", "level only") and pooledB(r)["R_raw_S"] > 0.5 and abs(pooledB(r)["R_F"]["point"]) < 0.5 and abs(pooledB(r)["R_raw_F"]) < 0.3,
    "pit 7 points": lambda r: r["tests"]["P1"]["verdict"] == "held" and r["tests"]["P2"]["verdict"] == "inconclusive",
    "llama offset": lambda r: r["tests"]["P1"]["verdict"] in ("failed", "inconclusive") and abs(pooledB(r)["R_F"]["point"]) < 0.5
    and pooledB(r)["R_raw_F"] > 0.3,
    "r9x shown only": lambda r: all(r["per_model"][t]["B"]["iso"]["reading"] in ("none detected", "inconclusive") for t in LLAMAS)
    and all(r["descriptive"]["llamas_r9x_shown"][t]["R_F"]["point"] >= SOI for t in LLAMAS),
}

KEYS = {
    "tests": ("P1", "P2"),
    "per_model.<main>.B.iso": ("R_F", "R_S", "lift_F", "lift_S", "peak_F", "peak_S", "last_F", "last_S", "R_raw_F", "R_raw_S", "K", "F", "Sh",
                               "Kp_F", "Kp_S", "sigma0", "n_items", "n_last_month_items", "greedy_exact_real", "greedy_within01_real",
                               "greedy_exact_fict", "parse_rate", "profile", "p_holm_F", "p_holm_S", "reading", "reading_before_checks",
                               "check_a_peak", "check_b_last_month"),
    "pooled.B.iso": ("R_F", "R_S", "lift_F", "lift_S", "peak_F", "peak_S", "last_F", "last_S", "sigma0", "n_items", "n_items_llamas_counted",
                     "reading", "reading_before_checks", "check_a_peak", "check_b_last_month", "models_used"),
    "pit": ("available", "n_PIT_B", "n_PIT_M", "f18", "f24", "DiD_F", "DiD_S", "train_length_F", "train_length_S", "leak_flag"),
    "descriptive": ("naive_last_month", "value_bands", "eras", "llamas_r9x_shown"),
}


def check_keys(r):
    miss = []
    for k in KEYS["tests"]:
        if k not in r["tests"]:
            miss.append(f"tests.{k}")
    for t in MAIN:
        e = r["per_model"][t]["B"]["iso"]
        miss += [f"per_model.{t}.B.iso.{k}" for k in KEYS["per_model.<main>.B.iso"] if k not in e]
    o = dict(r["pooled"]["B"]["iso"], models_used=r["pooled"]["B"]["models_used"])
    miss += [f"pooled.B.iso.{k}" for k in KEYS["pooled.B.iso"] if k not in o]
    miss += [f"pit.{k}" for k in KEYS["pit"] if k not in r["pit"]]
    miss += [f"descriptive.{k}" for k in KEYS["descriptive"] if k not in r["descriptive"]]
    miss += [f"c1.{t}" for t in ALL if t not in r["c1"]]
    return miss


def run_scenario(name):
    items = synth_items()
    f = {"small": 0.05, "memory": 0.5, "leak": 0.5, "weak f18": 0.5, "pit 7 points": 0.25}.get(name, 0.10)  # P2 needs a strong plant: PIT-M spans six years
    for s_ in ("B", "M", "A"):
        for iso in (True, False):
            xs = sorted([it for it in items.values() if it["set"] == s_ and it["isolated"] == iso],
                        key=lambda it: int(hashlib.md5(it["id"].encode()).hexdigest()[:8], 16))
            for it in xs[:round(f * len(xs))]:
                it["hit"] = True
    if name == "r9x shown only":
        for it in items.values():
            it["hit"] = it.get("hit") or (it["r9x_shown"] and int(hashlib.md5(it["id"].encode()).hexdigest()[:2], 16) < 64)
    return analyse(items, synth_results(items, plan_of(name)))


def scenarios(which):
    names = list(EXPECT) if which == "all" else [which]
    ok = True
    results = {n: run_scenario(n) for n in names}
    for n in names:
        r = results[n]
        good = bool(EXPECT[n](r))
        ok &= good
        pb = pooledB(r)
        print(f"SCENARIO {n}: P1 {r['tests']['P1']['verdict']} (before checks {r['tests']['P1'].get('reading_before_checks')}; checks a "
              f"{r['tests']['P1'].get('check_a_peak')}, b {r['tests']['P1'].get('check_b_last_month')}); P2 {r['tests']['P2']['verdict']} "
              f"{r['tests']['P2'].get('reason', '')}; pooled B iso R_F {pb['R_F']['point']:.2f}, R_S {pb['R_S']['point']:.2f}: "
              f"{'as registered' if good else 'NOT AS REGISTERED'}")
    if "memory" in results:
        miss = check_keys(results["memory"])
        print("KEYS", "PASS: every registered key of rv45_s.json is written" if not miss else f"FAIL: {len(miss)} missing, e.g. {miss[:6]}")
        ok &= not miss
    if which == "all":
        cross_ok = True
        for n in names:
            for m in names:
                if n != m and EXPECT[n](results[m]):
                    print(f"CROSS: scenario {n}'s readings also hold on {m}'s outputs")
                    cross_ok = False
        print("CROSS-CHECK", "PASS: no scenario's readings hold on another's outputs" if cross_ok else "FAIL")
        ok &= cross_ok
    print("SCENARIOS", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items")
    ap.add_argument("--results")
    ap.add_argument("--gates")
    ap.add_argument("--out")
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--scenario")
    a = ap.parse_args()
    if a.known_answer:
        return 0 if known_answer() else 1
    if a.scenario:
        return 0 if scenarios(a.scenario) else 1
    items = load_items(a.items)
    R = load_results(a.results, items)
    term, bud = set(), set()
    if a.gates:
        term = {f.split("_")[0] for f in os.listdir(a.gates) if f.endswith("_terminal.txt")}
        bud = {f.split("_")[0] for f in os.listdir(a.gates) if f.endswith("_budget.txt")}
    res = analyse(items, R, frozenset(term), frozenset(bud))
    json.dump(res, open(a.out, "w"), indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else str(o))
    print(json.dumps(res["tests"], indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
