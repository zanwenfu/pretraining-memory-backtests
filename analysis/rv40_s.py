"""Round rv40 (notes/predictions_rv40_finance_probe.md, "Measures" and "Hypotheses and reading rules"): the registered analysis.

    python analysis/rv40_s.py --items ITEMS --results DIR [--gates DIR] --out analysis/rv40_s.json
    python analysis/rv40_s.py --known-answer           the interval's known answers (zero width, independent agreement, a planted
                                                       pooled-centring version that must fail)
    python analysis/rv40_s.py --scenario NAME|all      planted scenarios and the readings written in the registration; each scenario's
                                                       readings checked on another scenario's outputs must fail

RESULTS holds <tag>/<stage>/scores_<set>.jsonl and greedy_<set>.jsonl (b1: B; b2: A, and M for f18, f24; b3: M); GATES holds
<tag>_terminal.txt for a model whose technical gate was terminal (its readings are "not measured"). Every number is x 100 (points).
Measures: P(true) per version (window-normalised, summed over the truth set T); lifts d_F = P_real - P_fict, d_S = P_real - P_shuf;
net recall on isolated items R_ref(X) = [mean_{X_iso} d - sum_c w_c(X_iso) mean_{A_iso, c} d] / (1 - mean_{X_iso} P_ref), cells = sign
x |EPS| quartiles of the positive values (cut points from all B, M and A values; losses one cell; a cell with fewer than 10 A_iso
items merges with the next quartile); pooled over the main models by per-item means; the PIT vintage contrast DiD on M; the size
gradient (P3) with its power rule; the peak contrast; sigma_0 (SD of P_fict - P_shuf on isolated items); C1 on A_iso; known shares;
greedy hit rates; the before/after table with the seasonal random walk; the profile around the truth.
Interval: the weighted sum's terms e_i = a_i (d_i - mean of its group); items are linked through firms (an item's own firm and its
shuffle partner's firm; terms of one firm in two sets share it), V = nf/(nf - 1) sum_{i,j sharing a firm} e_i e_j (analysis/r18_s.py's
dyadic form with firms in place of clubs), the larger of V and the independent variance; t with (number of firms - 1) degrees of
freedom. The denominator (1 - mean P_ref) is treated as fixed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

MAIN = ("l3b", "l31b", "mi", "mn", "ms", "q7b", "o7b")
PIT = ("f18", "f24")
ALL = MAIN + PIT
SOI = 3.0  # smallest effect of interest, points
STAGE_OF = {"B": "b1", "A": "b2", "M": "b3"}


# ---------------------------------------------------------------- data
def cstr(c):
    return ("-" if c < 0 else "") + f"{abs(c) // 100}.{abs(c) % 100:02d}"


def norm(lps):
    a = np.asarray(lps, dtype=float)
    a = np.exp(a - a.max())
    return a / a.sum()


def load_items(path):
    its = [json.loads(l) for l in open(path, encoding="utf-8")]
    return {it["id"]: it for it in its if it["set"] in ("B", "M", "A")}


def load_results(root, items):
    """{tag: {set: {item: {'P': {ver: P(true)}, 'Pvec': {ver: array}, 'greedy': {ver: line}}}}}"""
    R = {}
    for tag in ALL:
        for s in ("B", "M", "A"):
            st = "b2" if (s == "M" and tag in PIT) else STAGE_OF[s]
            f = os.path.join(root, tag, st, f"scores_{s}.jsonl")
            if not os.path.exists(f):
                continue
            d = {}
            for line in open(f):
                r = json.loads(line)
                it = items[r["item"]]
                cands = it["cands"]
                rec = {"P": {}, "Pvec": {}, "greedy": {}}
                for v in ("real", "fict", "shuf"):
                    p = norm(r[v]["lp"])
                    rec["Pvec"][v] = p
                    rec["P"][v] = float(sum(p[k] for k, c in enumerate(cands) if c in it["T"]))
                d[r["item"]] = rec
            g = os.path.join(root, tag, st, f"greedy_{s}.jsonl")
            if os.path.exists(g):
                for line in open(g):
                    x = json.loads(line)
                    if x["item"] in d:
                        d[x["item"]]["greedy"][x["ver"]] = x["line"]
            R.setdefault(tag, {})[s] = d
    return R


# ---------------------------------------------------------------- cells
def cut_points(items):
    pos = sorted(it["v"] for it in items.values() if it["v"] > 0)
    return [pos[int(len(pos) * q)] for q in (0.25, 0.5, 0.75)] if pos else [0, 0, 0]


def cell_of(v, cuts):
    if v < 0:
        return "loss"
    return f"q{sum(v >= c for c in cuts)}"


def merged_cells(A_iso, cuts):
    """Quartile cells merged upward (the last downward) until each has at least 10 A_iso items; losses one cell. Fresh read 3 (B2): if
    the A reference holds fewer than 10 losses, the loss cell merges with the lowest quartile cell (this happens only in the smaller A
    references, the float terciles and the subgroups; A_iso as built holds 26 losses, so R itself is unchanged)."""
    order = ["q0", "q1", "q2", "q3"]
    cnt = defaultdict(int)
    for it in A_iso:
        cnt[cell_of(it["v"], cuts)] += 1
    groups = [[q] for q in order]
    i = 0
    while i < len(groups):
        if sum(cnt[q] for q in groups[i]) < 10 and len(groups) > 1:
            j = i + 1 if i + 1 < len(groups) else i - 1
            groups[j] = sorted(groups[j] + groups[i], key=order.index)
            groups.pop(i)
            i = 0
            continue
        i += 1
    if cnt["loss"] < 10:
        groups[0] = ["loss"] + groups[0]
    else:
        groups.append(["loss"])
    m = {q: "+".join(g) for g in groups for q in g}
    return lambda v: m[cell_of(v, cuts)]


# ---------------------------------------------------------------- the estimator and its interval
def linear(groups):
    """groups: list of (coefficient, [(value, firms)]). Point = sum coef x mean; dyadic and independent variances."""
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


def interval(point, V, iid, nf, scale=1.0):
    var = max(V, iid) * scale ** 2
    pt = point * scale
    if var <= 1e-18:  # no spread (up to rounding of the means)
        return {"point": 100 * pt, "ci90": [100 * pt, 100 * pt], "ci95": [100 * pt, 100 * pt], "p": 1.0 if pt == 0 else 0.0, "se": 0.0,
                "df": max(nf - 1, 1), "dyadic_over_independent_se": None}
    se = math.sqrt(var)
    df = max(nf - 1, 1)
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    return {"point": 100 * pt, "ci90": [100 * (pt - t90 * se), 100 * (pt + t90 * se)], "ci95": [100 * (pt - t95 * se), 100 * (pt + t95 * se)],
            "p": float(2 * stats.t.sf(abs(pt) / se, df)), "se": 100 * se, "df": df,
            "dyadic_over_independent_se": math.sqrt(V / iid) if iid > 0 else None}


def firms(it):
    return (it["cik"], it["partner"])


def net(X, A, dfun, pref, cellf, denom=True):
    """R for items X against the after-cutoff items A: mean_X d - sum_c w_c(X) mean_{A,c} d, over (1 - mean_X P_ref)."""
    if not X or not A:
        return None
    w = defaultdict(int)
    for it in X:
        w[cellf(it["v"])] += 1
    groups = [(1.0, [(dfun(it), firms(it)) for it in X])]
    Ac = defaultdict(list)
    for it in A:
        Ac[cellf(it["v"])].append(it)
    for c, n in w.items():
        if not Ac.get(c):
            return None  # a cell of X with no A item: the estimate is not defined
        groups.append((-n / len(X), [(dfun(it), firms(it)) for it in Ac[c]]))
    point, V, iid, nf = linear(groups)
    scale = 1.0 / (1.0 - float(np.mean([pref(it) for it in X]))) if denom else 1.0
    return interval(point, V, iid, nf, scale)


def raw_net(X, ref, P):
    pr = np.mean([P(it, "real") for it in X])
    pf = np.mean([P(it, ref) for it in X])
    return 100 * (pr - pf) / (1 - pf)


def sig_above(r, p=None):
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
    """Holm-adjusted p-values for a dict name -> p."""
    keys = sorted(ps, key=lambda k: ps[k])
    m, out, run = len(keys), {}, 0.0
    for i, k in enumerate(keys):
        run = max(run, min(1.0, (m - i) * ps[k]))
        out[k] = run
    return out


# ---------------------------------------------------------------- the registered analysis on a data set
def analyse(items, R, terminal=frozenset(), budget=frozenset(), b3_budget=False):
    """terminal: tags whose technical gate was terminal ("not measured"); budget: tags dropped from batches 1-2 by the budget rule ("not
    run (budget)"); b3_budget: batch 3 not run by the budget rule (M of the main models "not run (budget)")."""
    sets = {s: [it for it in items.values() if it["set"] == s] for s in ("B", "M", "A")}
    cuts = cut_points(items)
    res = {"per_model": {}, "pooled": {}, "cut_points": [cstr(c) for c in cuts]}

    def have(tag, s):
        return tag not in terminal and tag not in budget and s in R.get(tag, {}) and len(R[tag][s]) > 0

    def Pf(tag):
        return lambda it, v: R[tag][it["set"]][it["id"]]["P"][v]
    for tag in ALL:
        pm = {}
        if not have(tag, "A"):
            res["per_model"][tag] = {"reading": "not run (budget)" if tag in budget else "not measured"}
            continue
        P = Pf(tag)
        A_ok = [it for it in sets["A"] if it["id"] in R[tag]["A"]]
        A_iso = [it for it in A_ok if it["isolated"]]
        cellf = merged_cells(A_iso, cuts)
        for s in ("B", "M", "A"):
            if not have(tag, s):
                if s == "M" and b3_budget and tag in MAIN:
                    pm["M"] = {"reading": "not run (budget)"}
                continue
            X_all = [it for it in sets[s] if it["id"] in R[tag][s]]
            for sub, X in (("iso", [it for it in X_all if it["isolated"]]), ("all", X_all)):
                A_ref = A_iso if sub == "iso" else A_ok
                e = {"n_items": len(X)}
                if s != "A":
                    for ref, key in (("fict", "F"), ("shuf", "S")):
                        r = net(X, A_ref, lambda it: P(it, "real") - P(it, ref), lambda it: P(it, ref), cellf)
                        pk = net(X, A_ref, lambda it: peak(R[tag][it["set"]][it["id"]], it, "real") - peak(R[tag][it["set"]][it["id"]], it, ref),
                                 lambda it: 0.0, cellf, denom=False)
                        e[f"R_{key}"] = r
                        e[f"peak_{key}"] = pk
                for ref, key in (("fict", "F"), ("shuf", "S")):
                    e[f"R_raw_{key}"] = raw_net(X, ref, P) if X else None
                K = np.mean([P(it, "real") >= 0.5 for it in X]) if X else None
                F = np.mean([P(it, "fict") >= 0.5 for it in X]) if X else None
                Sh = np.mean([P(it, "shuf") >= 0.5 for it in X]) if X else None
                e.update(K=K, F=F, Sh=Sh, Kp_F=(K - F) / (1 - F) if X and F < 1 else None, Kp_S=(K - Sh) / (1 - Sh) if X and Sh < 1 else None)
                d0 = [P(it, "fict") - P(it, "shuf") for it in X if it["isolated"]]
                e["sigma0"] = float(np.std(d0, ddof=1)) if len(d0) > 1 else None
                e.update(greedy_rates(X, R[tag]))
                e["profile"] = profile(X, R[tag])
                pm.setdefault(s, {})[sub] = e
        res["per_model"][tag] = pm
    # Holm over the seven main models per set (B, M), per reference; the PIT pair over its two vintages per set
    for fam, s in [(MAIN, "B"), (MAIN, "M"), (PIT, "B"), (PIT, "M")]:
        for ref in ("F", "S"):
            ps = {t: res["per_model"][t][s]["iso"][f"R_{ref}"]["p"] for t in fam
                  if res["per_model"].get(t, {}).get(s, {}).get("iso", {}).get(f"R_{ref}")}
            for t, p in holm(ps).items():
                res["per_model"][t][s]["iso"][f"p_holm_{ref}"] = p
        for t in fam:
            e = res["per_model"].get(t, {}).get(s, {}).get("iso")
            if e and e.get("R_F") and e.get("R_S"):
                e["reading"] = model_reading(e["R_F"], e["R_S"], e.get("p_holm_F"), e.get("p_holm_S"))
    # pooled over the main models that ran B and A and passed their gates
    used = [t for t in MAIN if have(t, "B") and have(t, "A")]
    res["tests"] = {}
    for s in ("B", "M"):
        ms = [t for t in used if have(t, s)]
        if not ms:
            continue

        def Pp(it, v, ms=ms):
            return float(np.mean([R[t][it["set"]][it["id"]]["P"][v] for t in ms]))
        common = {x: [it for it in sets[x] if all(it["id"] in R[t].get(x, {}) for t in ms)] for x in (s, "A")}
        A_iso = [it for it in common["A"] if it["isolated"]]
        cellf = merged_cells(A_iso, cuts)
        out = {"models_used": ms}
        for sub in ("iso", "all"):
            X = [it for it in common[s] if it["isolated"]] if sub == "iso" else common[s]
            Ar = A_iso if sub == "iso" else common["A"]
            o = {}
            for ref, key in (("fict", "F"), ("shuf", "S")):
                o[f"R_{key}"] = net(X, Ar, lambda it: Pp(it, "real") - Pp(it, ref), lambda it: Pp(it, ref), cellf)
                o[f"peak_{key}"] = net(X, Ar, lambda it: float(np.mean([peak(R[t][it["set"]][it["id"]], it, "real") - peak(R[t][it["set"]][it["id"]], it, ref) for t in ms])),
                                       lambda it: 0.0, cellf, denom=False)
            d0 = [Pp(it, "fict") - Pp(it, "shuf") for it in X + Ar if it["isolated"]]
            o["sigma0"] = float(np.std(d0, ddof=1)) if len(d0) > 1 else None
            o["n_items"] = len(X)
            o["reading"] = reading(o["R_F"], o["R_S"])
            out[sub] = o
        res["pooled"][s] = out
    # P1
    if len(used) < 4 or "B" not in res["pooled"]:
        res["tests"]["P1"] = {"verdict": "not tested", "reason": f"{len(used)} main models ran B and A and passed their gates (need 4)"}
    else:
        res["tests"]["P1"] = {"verdict": res["pooled"]["B"]["iso"]["reading"], "reason": "pooled, isolated items"}
    # P2
    res["pit"] = pit_contrast(items, R, sets, cuts, have, res["per_model"])
    res["tests"]["P2"] = p2_verdict(res, have)
    # P3
    res["size"] = size_gradient(sets, R, used, cuts, res)
    res["tests"]["P3"] = {"verdict": res["size"]["reading"], "reason": res["size"].get("reason", "")}
    # C1: raw lift against the shuffled reference on A_iso, Holm over the nine
    c1, ps = {}, {}
    for t in ALL:
        if not have(t, "A"):
            continue
        A_iso = [it for it in sets["A"] if it["isolated"] and it["id"] in R[t]["A"]]
        P = Pf(t)
        point, V, iid, nf = linear([(1.0, [(P(it, "real") - P(it, "shuf"), firms(it)) for it in A_iso])])
        r = interval(point, V, iid, nf)
        c1[t] = {"raw_lift_S": r}
        ps[t] = r["p"]
    for t, p in holm(ps).items():
        c1[t]["p_holm"] = p
        c1[t]["verdict"] = "fails (flag wherever this model is reported)" if p < 0.05 else "holds"
    res["c1"] = c1
    res["random_walk"] = random_walk(sets)
    # before/after against the seasonal random walk: before_after.{tag}.{B, A}.{iso, all}.{real, fict}.{exact, cent, pct10}
    res["before_after"] = {}
    for t in ALL:
        pmt = res["per_model"].get(t, {})
        ba = {s: {sub: {ver: {"exact": e[f"greedy_exact_{ver}"], "cent": e[f"greedy_cent_{ver}"], "pct10": e[f"greedy_pct10_{ver}"]}
                         for ver in ("real", "fict")}
                   for sub, e in pmt[s].items() if sub in ("iso", "all")}
              for s in ("B", "A") if isinstance(pmt.get(s), dict) and "iso" in pmt[s]}
        if ba:
            res["before_after"][t] = ba
    res["descriptive"] = descriptive(sets, R, used, cuts)
    # the size gradient per model, and P3's statistic on the items flagged neither split-affected, restated nor discontinued (descriptive)
    res["descriptive"]["size_per_model"] = {t: size_diff(*size_diff_args([it for it in sets["B"] if it["isolated"] and it["id"] in R[t]["B"]],
                                                                         [it for it in sets["A"] if it["isolated"] and it["id"] in R[t]["A"]]),
                                                         Pf(t), cuts, res["per_model"][t]["B"]["iso"]["sigma0"] or 0.0)
                                            for t in used}
    if used and "B" in res["pooled"]:
        def Pu(it, v):
            return float(np.mean([R[t][it["set"]][it["id"]]["P"][v] for t in used]))
        clean = SUBGROUPS["neither split-affected nor restated nor discontinued (data review M1)"]
        Bu = [it for it in sets["B"] if it["isolated"] and clean(it) and all(it["id"] in R[t]["B"] for t in used)]
        Au = [it for it in sets["A"] if it["isolated"] and clean(it) and all(it["id"] in R[t]["A"] for t in used)]
        res["descriptive"]["size_unflagged"] = size_diff(*size_diff_args(Bu, Au), Pu, cuts, res["pooled"]["B"]["iso"]["sigma0"] or 0.0)
    res["descriptive"]["A_sep_nov_year_ends"] = a_sep_nov(sets, R, [t for t in ALL if have(t, "A")])
    res["per_item"] = per_item(items, R)
    return res


def size_diff_args(B_iso, A_iso):
    """(B top, B bottom, A top, A bottom), the order size_diff takes."""
    (Bb, Bt), (Ab, At) = terciles(B_iso), terciles(A_iso)
    return Bt, Bb, At, Ab


def profile(X, Rt):
    """Mean P at offsets -2 to +2 cents from v, by version (items whose window lost that candidate to the clash rule are left out)."""
    out = {}
    for ver in ("real", "fict", "shuf"):
        o = {}
        for off in range(-2, 3):
            vals = [float(Rt[it["set"]][it["id"]]["Pvec"][ver][it["cands"].index(it["v"] + off)]) for it in X if it["v"] + off in it["cands"]]
            o[str(off)] = float(np.mean(vals)) if vals else None
        out[ver] = o
    return out


def per_item(items, R):
    """per_item.{tag}.{set}.{cik}: P_real, P_fict, P_shuf, K_i, u, truth_set, isolated, flags, greedy_real, greedy_fict."""
    out = {}
    for t, by_set in R.items():
        for s, d in by_set.items():
            for iid, rec in d.items():
                it = items[iid]
                out.setdefault(t, {}).setdefault(s, {})[str(it["cik"])] = {
                    "P_real": rec["P"]["real"], "P_fict": rec["P"]["fict"], "P_shuf": rec["P"]["shuf"], "K_i": it.get("K_i", len(it["cands"])),
                    "u": it["u"], "truth_set": [cstr(c) for c in it["T"]], "isolated": bool(it["isolated"]), "flags": list(it.get("flags", [])),
                    "greedy_real": rec["greedy"].get("real"), "greedy_fict": rec["greedy"].get("fict")}
    return out


def a_sep_nov(sets, R, tags):
    """Fresh read 3, M3 (descriptive): each model's raw lifts on A for fiscal years ending in September to November (whose firms gave
    guidance with their fiscal 2024 results in October to December 2024, inside the latest training texts) against the other A items,
    isolated and all items, with the difference."""
    out = {}
    for t in tags:
        A = [it for it in sets["A"] if it["id"] in R[t].get("A", {})]

        def d(it, ref, t=t):
            P = R[t]["A"][it["id"]]["P"]
            return P["real"] - P[ref]
        o = {}
        for sub in ("iso", "all"):
            X = [it for it in A if it["isolated"] or sub == "all"]
            late = [it for it in X if it.get("fye_month") in (9, 10, 11)]
            rest = [it for it in X if it.get("fye_month") not in (9, 10, 11)]
            e = {"n_sep_nov": len(late), "n_rest": len(rest)}
            for ref, key in (("fict", "F"), ("shuf", "S")):
                for lab, G in (("sep_nov", late), ("rest", rest)):
                    e[f"raw_lift_{key}_{lab}"] = interval(*linear([(1.0, [(d(it, ref), firms(it)) for it in G])])) if len(G) > 1 else None
                e[f"raw_lift_{key}_diff"] = (interval(*linear([(1.0, [(d(it, ref), firms(it)) for it in late]),
                                                               (-1.0, [(d(it, ref), firms(it)) for it in rest])]))
                                             if len(late) > 1 and len(rest) > 1 else None)
            o[sub] = e
        out[t] = o
    return out


SUBGROUPS = {
    "losses": lambda it: it["v"] < 0,
    "window crosses zero": lambda it: min(it["window"]) <= 0 <= max(it["window"]),
    "two truths": lambda it: len(it["T"]) > 1,
    "restated": lambda it: "restated" in it.get("flags", []),
    "split-affected": lambda it: "split-affected" in it.get("flags", []),
    "discontinued operations": lambda it: "discontinued operations" in it.get("flags", []),
    "basic-and-diluted tag": lambda it: "basic-and-diluted tag" in it.get("flags", []),
    "income check": lambda it: "income check" in it.get("flags", []),
    "fiscal year ends in December": lambda it: it.get("fye_month") == 12,
    "fiscal year ends in another month": lambda it: it.get("fye_month") != 12,
    "neither split-affected nor restated nor discontinued (data review M1)": lambda it: not (set(it.get("flags", [])) & {"split-affected", "restated", "discontinued operations"}),
    "mapped through the current file": lambda it: it.get("route") == "current file",
    "mapped through evidence": lambda it: it.get("route") not in (None, "current file"),
}
SIC_DIV = [(100, 999, "A agriculture"), (1000, 1499, "B mining"), (1500, 1799, "C construction"), (2000, 3999, "D manufacturing"),
           (4000, 4999, "E transport, utilities"), (5000, 5199, "F wholesale"), (5200, 5999, "G retail"), (6000, 6799, "H finance"),
           (7000, 8999, "I services"), (9100, 9999, "J public")]


def sic_div(it):
    try:
        x = int(it.get("sic") or 0)
    except ValueError:
        return "unknown"
    return next((n for a, b, n in SIC_DIV if a <= x <= b), "unknown")


def descriptive(sets, R, used, cuts):
    """Reported, not counted: the pooled net recall on B (isolated and all items) in each subgroup, net of A's items of the same
    subgroup where A has them (else of all A items), the SIC divisions, the same-firm subset and the per-fictional-name P(true)."""
    if not used:
        return {}

    def Pp(it, v):
        return float(np.mean([R[t][it["set"]][it["id"]]["P"][v] for t in used]))
    B = [it for it in sets["B"] if all(it["id"] in R[t]["B"] for t in used)]
    A = [it for it in sets["A"] if all(it["id"] in R[t]["A"] for t in used)]
    out = {"subgroups": {}, "sic": {}}
    preds = dict(SUBGROUPS)
    for d in sorted({sic_div(it) for it in B}):
        preds["SIC " + d] = (lambda d_: (lambda it: sic_div(it) == d_))(d)
    for name, f in preds.items():
        o = {}
        for sub in ("iso", "all"):
            X = [it for it in B if f(it) and (it["isolated"] or sub == "all")]
            Ar = [it for it in A if (it["isolated"] or sub == "all")]
            Af = [it for it in Ar if f(it)]
            ref_A = Af if len(Af) >= 20 else Ar
            cellf = merged_cells([it for it in ref_A if it["isolated"]] or ref_A, cuts)
            o[sub] = {"n": len(X), "A_reference": "same subgroup" if ref_A is Af else "all A items",
                      **{f"R_{k}": net(X, ref_A, lambda it, r=r: Pp(it, "real") - Pp(it, r), lambda it, r=r: Pp(it, r), cellf) if len(X) >= 10 else None
                         for k, r in (("F", "fict"), ("S", "shuf"))}}
        (out["sic"] if name.startswith("SIC ") else out["subgroups"])[name] = o
    both = {it["cik"] for it in B} & {it["cik"] for it in A}
    Xb = [it for it in B if it["cik"] in both and it["isolated"]]
    Xa = [it for it in A if it["cik"] in both and it["isolated"]]
    cellf = merged_cells(Xa, cuts)
    out["same_firm_subset"] = {"firms": len(both), "R_F": net(Xb, Xa, lambda it: Pp(it, "real") - Pp(it, "fict"), lambda it: Pp(it, "fict"), cellf),
                               "R_S": net(Xb, Xa, lambda it: Pp(it, "real") - Pp(it, "shuf"), lambda it: Pp(it, "shuf"), cellf)}
    fn = defaultdict(list)
    for it in B + A:
        if it.get("fict_name"):
            fn[it["fict_name"]].append(Pp(it, "fict"))
    out["per_fictional_name_mean_P"] = {k: float(np.mean(v)) for k, v in sorted(fn.items())}
    return out


def peak(rec, it, ver):
    """P(v) minus the mean P of the nearest remaining candidate on each side of v (one side at a window edge)."""
    p = rec["Pvec"][ver]
    c = it["cands"]
    vi = c.index(it["v"])
    sides = [p[vi - 1]] if vi > 0 else []
    if vi + 1 < len(c):
        sides.append(p[vi + 1])
    return float(p[vi] - np.mean(sides))


def greedy_rates(X, Rt):
    out = {}
    for ver, lab in (("real", "greedy_exact_real"), ("fict", "greedy_exact_fict")):
        hs = [hit(Rt[it["set"]][it["id"]]["greedy"].get(ver), it) for it in X]
        n = len(hs)
        hits = [h for h in hs if h is not None]
        # shares of all questions (an answer not in the exact format counts as a miss), as the before/after table reads them
        out[lab] = float(sum(h[0] for h in hits) / n) if n else None
        out[f"greedy_cent_{ver}"] = float(sum(h[1] for h in hits) / n) if n else None
        out[f"greedy_pct10_{ver}"] = float(sum(h[2] for h in hits) / n) if n else None
        if ver == "real":  # fresh read 3, M1: the share of answers that parse as a number (probe_rv40.py's NUMBER rule), not "has a line"
            out["parse_rate"] = float(np.mean([is_number(Rt[it["set"]][it["id"]]["greedy"].get("real")) for it in X])) if X else None
            ex = [exact_format(Rt[it["set"]][it["id"]]["greedy"].get("real")) for it in X]
            out["exact_format_rate"] = float(np.mean(ex)) if ex else None
    ph = []
    for it in X:
        j = f"{it['set']}{it['partner']}"
        g = Rt[it["set"]].get(j, {}).get("greedy", {}).get("real")
        h = hit(g, it)
        if h is not None:
            ph.append(h[0])
    out["greedy_exact_partner"] = float(np.mean(ph)) if ph else None
    return out


NUMBER = re.compile(r"\$?-?[0-9]+(\.[0-9]+)?")  # probe_rv40.py's NUMBER rule: an optional "$", then an optional minus sign ("$-4.49", not "-$4.49")


def is_number(line):
    return bool(line is not None and NUMBER.fullmatch(line.strip()))


def exact_format(line):
    import re
    return bool(line is not None and re.fullmatch(r"-?[0-9]+\.[0-9]{2}", line.strip()))


def hit(line, it):
    if not exact_format(line):
        return None
    c = round(float(line.strip()) * 100)
    return (c in it["T"], min(abs(c - t) for t in it["T"]) <= 1, abs(c - it["v"]) <= 0.1 * abs(it["v"]) if it["v"] else c == 0)


def random_walk(sets):
    out = {}
    for s in ("B", "A"):
        for sub in ("iso", "all"):
            X = [it for it in sets[s] if (it["isolated"] or sub == "all") and it.get("prior_year") is not None]
            if not X:
                continue
            out.setdefault(s, {})[sub] = {"exact": float(np.mean([it["prior_year"] in it["T"] for it in X])),
                                          "cent": float(np.mean([min(abs(it["prior_year"] - t) for t in it["T"]) <= 1 for it in X])),
                                          "pct10": float(np.mean([abs(it["prior_year"] - it["v"]) <= 0.1 * abs(it["v"]) for it in X])), "n": len(X)}
    return out


def pit_contrast(items, R, sets, cuts, have, pm):
    """DiD and the training-length contrast; the leak flag and the positive control whenever both vintages have B, M and A (fresh read
    3, minor 6: not only when P2 passes its "not tested" rules)."""
    if not all(have(t, s) for t in PIT for s in ("B", "M", "A")):
        return {"available": False}

    def g(it, ref):
        return sum(sgn * (R[t][it["set"]][it["id"]]["P"]["real"] - R[t][it["set"]][it["id"]]["P"][ref]) for t, sgn in (("f24", 1), ("f18", -1)))
    A_iso = [it for it in sets["A"] if it["isolated"]]
    M_iso = [it for it in sets["M"] if it["isolated"]]
    B_iso = [it for it in sets["B"] if it["isolated"]]
    cellf = merged_cells(A_iso, cuts)
    out = {"available": True}
    for ref, key in (("fict", "F"), ("shuf", "S")):
        out[f"DiD_{key}"] = net(M_iso, A_iso, lambda it: g(it, ref), lambda it: 0.0, cellf, denom=False)
        cellB = merged_cells(B_iso, cuts)
        out[f"train_length_{key}"] = net(M_iso, B_iso, lambda it: g(it, ref), lambda it: 0.0, cellB, denom=False)
    f18M, f18B = pm["f18"]["M"]["iso"], pm["f18"]["B"]["iso"]
    out["leak_flag"] = bool(f18M["R_F"]["point"] >= SOI or f18M["R_S"]["point"] >= SOI)
    out["positive_control_B"] = {"R_F": f18B["R_F"], "R_S": f18B["R_S"]}
    return out


def p2_verdict(res, have):
    pm = res["per_model"]
    if not all(have(t, s) for t in PIT for s in ("B", "M", "A")):
        return {"verdict": "not tested", "reason": "a PIT technical gate is terminal (or a set is missing)"}
    f18M, f24M, f18B = pm["f18"]["M"]["iso"], pm["f24"]["M"]["iso"], pm["f18"]["B"]["iso"]
    if not (sig_above(f24M["R_F"], f24M.get("p_holm_F")) and sig_above(f24M["R_S"], f24M.get("p_holm_S"))):
        return {"verdict": "not tested", "reason": "PIT-4B shows no memory of 2021 EPS in its later vintage (ii)"}
    if not (sig_above(f18B["R_F"], f18B.get("p_holm_F")) and sig_above(f18B["R_S"], f18B.get("p_holm_S"))):
        return {"verdict": "not tested", "reason": "the earlier vintage shows no memory even of 2016 EPS (iii)"}
    pit = res["pit"]
    leak = pit["leak_flag"]
    none18 = inside90(f18M["R_F"]) and inside90(f18M["R_S"])
    dF, dS = pit["DiD_F"], pit["DiD_S"]
    sig = sig_above(dF) and sig_above(dS)
    if sig_above(f18M["R_F"], f18M.get("p_holm_F")) and sig_above(f18M["R_S"], f18M.get("p_holm_S")):
        return {"verdict": "failed", "reason": "the 2018 vintage shows memory of 2021 values", "leak_flag": leak}
    if none18 and sig:
        v = "held" if dF["point"] >= SOI and dS["point"] >= SOI else "detectable, below 3 points"
        return {"verdict": v, "reason": "", "leak_flag": leak}
    if inside90(dF) and inside90(dS) and not sig:  # fresh read 3, minor 5: the general rule's "and not both significant above zero"
        return {"verdict": "failed", "reason": "both DiD 90% intervals inside (-3, +3)", "leak_flag": leak}
    return {"verdict": "inconclusive", "reason": "", "leak_flag": leak}


def terciles(xs):
    """The bottom and top public-float terciles of a list of items (items without a float left out; ties by item id)."""
    xs = sorted([it for it in xs if it.get("float")], key=lambda it: (it["float"], it["id"]))
    n = len(xs)
    return xs[: n // 3], xs[n - n // 3:]


def tercile_groups(X, A, d, pref, cuts, sign):
    """One tercile's net recall as linear() groups (fresh read 3, B2): R = [mean_X d - sum_c w_c(X) mean_{A,c} d] / (1 - mean_X P_ref),
    with cells merged on this tercile's own A items and weights from its own B items, and its own denominator (treated as fixed, as in
    net()); None if a cell of X has no A item. Also returns the coefficients, for the power rule's half-width."""
    if not X or not A:
        return None, None
    cellf = merged_cells(A, cuts)
    sc = 1.0 / (1.0 - float(np.mean([pref(it) for it in X])))
    w = defaultdict(int)
    for it in X:
        w[cellf(it["v"])] += 1
    Ac = defaultdict(list)
    for it in A:
        Ac[cellf(it["v"])].append(it)
    if any(not Ac.get(c) for c in w):
        return None, None
    groups = [(sign * sc, [(d(it), firms(it)) for it in X])]
    coefs = [(sign * sc, len(X))]
    for c in sorted(w):
        k = -sign * sc * w[c] / len(X)
        groups.append((k, [(d(it), firms(it)) for it in Ac[c]]))
        coefs.append((k, len(Ac[c])))
    return groups, coefs


def size_diff(Bt, Bb, At, Ab, P, cuts, sig0):
    """P3's statistic (registration, Measures, "Size gradient (P3)"): pooled net recall on the top tercile minus the bottom tercile, each
    tercile net of its own A tercile by cells; both terciles' terms in one linear() sum, so firms shared across the four groups enter the
    interval; and the power rule's 90% half-width for this weighted form at sigma_0 (independent items, sigma_0 per item; the larger
    over the two references)."""
    out, hws = {}, []
    for ref, key in (("fict", "F"), ("shuf", "S")):
        def d(it, ref=ref):
            return P(it, "real") - P(it, ref)

        def pref(it, ref=ref):
            return P(it, ref)
        gt, ct = tercile_groups(Bt, At, d, pref, cuts, 1.0)
        gb, cb = tercile_groups(Bb, Ab, d, pref, cuts, -1.0)
        if gt is None or gb is None:
            out[f"diff_{key}"] = None
            continue
        point, V, iid, nf = linear(gt + gb)
        out[f"diff_{key}"] = interval(point, V, iid, nf)
        for lab, g, sgn in (("top", gt, 1.0), ("bottom", gb, -1.0)):  # each tercile's own R (the bottom's groups carry a minus sign)
            p_, V_, i_, n_ = linear(g)
            out[f"R_{lab}_{key}"] = interval(sgn * p_, V_, i_, n_)
        hw = 100 * 1.645 * sig0 * math.sqrt(sum(k * k / max(n, 1) for k, n in ct + cb))
        out[f"halfwidth_sigma0_{key}"] = hw
        hws.append(hw)
    out["halfwidth_sigma0"] = max(hws) if hws else None
    return out


def size_gradient(sets, R, used, cuts, res):
    p1 = res["tests"]["P1"]["verdict"]
    if p1 in ("failed", "not tested"):
        return {"reading": "not tested", "reason": f"P1 {p1}"}

    def Pp(it, v):
        return float(np.mean([R[t][it["set"]][it["id"]]["P"][v] for t in used]))
    B_iso = [it for it in sets["B"] if it["isolated"] and all(it["id"] in R[t]["B"] for t in used)]
    A_iso = [it for it in sets["A"] if it["isolated"] and all(it["id"] in R[t]["A"] for t in used)]
    (Bb, Bt), (Ab, At) = terciles(B_iso), terciles(A_iso)
    sig0 = res["pooled"]["B"]["iso"]["sigma0"] or 0.0
    out = {"terciles": {"B_bottom": len(Bb), "B_top": len(Bt), "A_bottom": len(Ab), "A_top": len(At)}, "sigma0": sig0}
    out.update(size_diff(Bt, Bb, At, Ab, Pp, cuts, sig0))
    if out["diff_F"] is None or out["diff_S"] is None:
        out["reading"], out["reason"] = "not tested", "a cell of a B tercile has no A item of its tercile"
    elif out["halfwidth_sigma0"] >= SOI:
        out["reading"], out["reason"] = "underpowered", f"90% half-width at sigma_0 {out['halfwidth_sigma0']:.2f} points (3 or more)"
    else:
        out["reading"], out["reason"] = reading(out["diff_F"], out["diff_S"]), ""
    return out


# ---------------------------------------------------------------- known answers
def known_answer():
    res = {}
    rng = np.random.default_rng(40)
    xs = [(0.3, (i, 1000 + i)) for i in range(50)]
    p, V, iid, nf = linear([(1.0, xs)])
    r = interval(p, V, iid, nf)
    res["zero width with no spread"] = abs(r["ci95"][0] - 30.0) < 1e-9 and abs(r["ci95"][1] - 30.0) < 1e-9
    vals = rng.normal(0, 0.1, 400)
    xs = [(float(v), (i, 10000 + i)) for i, v in enumerate(vals)]  # no shared firms: each item its own firm and its own partner firm
    p, V, iid, nf = linear([(1.0, xs[:200]), (-1.0, xs[200:])])
    res["dyadic equals independent within 5% with no shared firms"] = abs(math.sqrt(V) / math.sqrt(iid) - 1) < 0.05
    # planted: centring on the pooled mean instead of each group's mean; two groups with different means and no spread inside
    g1 = [(0.5, (i, 2000 + i)) for i in range(30)]
    g2 = [(0.1, (100 + i, 3000 + i)) for i in range(30)]
    p, V, iid, nf = linear([(1.0, g1), (-1.0, g2)])
    allv = np.array([x for x, _ in g1 + g2])
    planted = float(((allv - allv.mean()) ** 2).sum()) / (len(allv) * (len(allv) - 1))
    res["group centring gives zero variance; the planted pooled centring does not"] = V < 1e-20 and iid < 1e-20 and planted > 1e-4
    # shared firms raise the variance: duplicated terms through one firm
    xs = [(float(v), (i // 10, 5000 + i)) for i, v in enumerate(rng.normal(0, 0.1, 200) + np.repeat(rng.normal(0, 0.2, 20), 10))]
    xs = sorted(xs, key=lambda x: x[1][0])
    p, V, iid, nf = linear([(1.0, xs)])
    res["clustered terms: dyadic above independent"] = V > 1.5 * iid
    bad = {k: v for k, v in res.items() if not bool(v)}
    for k, v in res.items():
        print(("PASS " if bool(v) else "FAIL ") + k)
    print("KNOWN ANSWERS", "PASS" if not bad else "FAIL")
    return not bad


# ---------------------------------------------------------------- scenarios
def synth_items(seed=40, n=(300, 320, 340), iso_share=None, float_seed=None):
    rng = random.Random(seed)
    items = {}
    ciks = list(range(1, 600))
    for s, k in zip(("B", "M", "A"), n):
        pool = rng.sample(ciks, k)
        its = []
        for c in pool:
            v = rng.choice([-1, 1, 1, 1, 1, 1, 1]) * rng.randint(20, 1200)
            u = rng.randrange(20)
            cands = [v + (j - u) for j in range(20)]
            iso = rng.random() < (iso_share or {"B": 0.5, "M": 0.63, "A": 0.66})[s]
            it = {"id": f"{s}{c}", "set": s, "cik": c, "v": v, "T": [v], "u": u, "cands": cands, "window": cands, "isolated": iso,
                  "float": math.exp(rng.gauss(23, 1.2)), "prior_year": v + rng.randint(-60, 60), "nb_offset": rng.choice([-1, 1]) * rng.randint(1, 6),
                  "K_i": len(cands), "flags": [], "fye_month": (12, 12, 12, 9, 6, 3)[c % 6]}  # no rng draw, so the stream is unchanged
            its.append(it)
        perm = its[1:] + its[:1]  # a derangement (rotation)
        for a, b in zip(its, perm):
            a["partner"] = b["cik"]
        for it in its:
            items[it["id"]] = it
    return items


def synth_results(items, plan, noise=0.6, seed=41):
    """plan(tag, it) -> dict with optional keys lift (added to P(true) of the real question), bump (sd, offset, strength: a broad
    Gaussian bump in the real question around v + offset), f18leak etc. P vectors are made from random log-scores."""
    rng = np.random.default_rng(seed)
    R = {}
    for tag in ALL:
        for s in ("B", "M", "A"):
            d = {}
            for it in [x for x in items.values() if x["set"] == s]:
                rec = {"P": {}, "Pvec": {}, "greedy": {}}
                pl = plan(tag, it) or {}
                ns = pl.get("noise", noise)
                for v in ("real", "fict", "shuf"):
                    r_ = np.random.default_rng(int(hashlib.md5(f"{it['id']}|{v}".encode()).hexdigest()[:8], 16)) if pl.get("shared") else rng
                    lp = r_.normal(0, ns, len(it["cands"]))
                    if v == "real" and pl.get("bump"):
                        sd, off, k = pl["bump"]
                        x = np.arange(len(it["cands"])) - (it["u"] + off)
                        lp = lp + k * np.exp(-0.5 * (x / sd) ** 2)
                    p = norm(lp)
                    if v == "real" and pl.get("lift"):
                        ti = it["cands"].index(it["v"])
                        q = np.delete(p, ti)
                        add = pl["lift"]
                        pt = min(0.999, p[ti] + add)
                        q = q / q.sum() * (1 - pt)
                        p = np.insert(q, ti, pt)
                    rec["Pvec"][v] = p
                    rec["P"][v] = float(p[it["cands"].index(it["v"])])
                rec["greedy"] = {"real": cstr(it["v"]) if pl.get("lift") else cstr(it["cands"][0]), "fict": cstr(it["cands"][1])}
                d[it["id"]] = rec
            R.setdefault(tag, {})[s] = d
    return R


def plan_of(name):
    """The planted scenarios (registration, Free dry run, "The analysis"). it["hit"] marks exactly 10% (5% for "small") of each set's
    isolated and of its other items; it["top"] the top float tercile of each set's isolated items."""
    def p(tag, it):
        s = it["set"]
        if name == "none":
            return {}
        if name in ("memory", "leak", "small"):
            q = {"noise": 0.15}  # low noise, so the planted lift alone sets the readings
            hitm = it.get("hit")
            if tag in MAIN or tag == "f24":
                return {"lift": 0.40, **q} if (s in ("B", "M") and hitm) else q
            if tag == "f18" and hitm and (s == "B" or (name == "leak" and s == "M")):
                return {"lift": 0.40, **q}
            return q
        if name == "weak f18":
            return {"lift": 0.40, "noise": 0.15} if (tag != "f18" and s in ("B", "M") and it.get("hit")) else {"noise": 0.15}
        if name == "scale":
            return {"bump": (4.0, 0, 1.2)}
        if name == "neighbour":
            return {"bump": (1.5, it["nb_offset"], 3.0)} if not it["isolated"] else {}
        if name in ("size", "noisy size"):
            return {"noise": 0.1 if name == "size" else 2.5, "shared": name == "noisy size",  # large noise shared by every model
                    **({"lift": 0.40} if it.get("top") and (s == "B" or s == "M" and tag != "f18") else {})}
        raise ValueError(name)
    return p


EXPECT = {
    "none": lambda r: r["tests"]["P1"]["verdict"] in ("failed", "inconclusive") and r["tests"]["P2"]["verdict"] == "not tested"
    and all(v["verdict"] == "holds" for v in r["c1"].values()) and not sig_above(r["pooled"]["B"]["all"]["R_F"]),
    "memory": lambda r: r["tests"]["P1"]["verdict"] == "held" and r["tests"]["P2"]["verdict"] == "held"
    and all(r["per_model"][t]["B"]["iso"]["reading"] == "recall" for t in MAIN) and r["tests"]["P3"]["verdict"] != "held",  # no size gradient planted
    "small": lambda r: r["tests"]["P1"]["verdict"] == "detectable, below 3 points",
    "leak": lambda r: r["tests"]["P2"]["verdict"] == "failed" and r["tests"]["P2"].get("leak_flag") is True,
    "weak f18": lambda r: r["tests"]["P2"]["verdict"] == "not tested" and "(iii)" in r["tests"]["P2"]["reason"],
    "scale": lambda r: r["per_model"]["l3b"]["B"]["iso"]["R_raw_F"] > 3 and all(-SOI < r["pooled"]["B"]["iso"][k]["point"] < SOI for k in ("R_F", "R_S"))
    and r["tests"]["P1"]["verdict"] != "held",
    "neighbour": lambda r: r["tests"]["P1"]["verdict"] not in ("held", "detectable, below 3 points")
    and r["pooled"]["B"]["all"]["R_F"]["point"] > 0 and sig_above(r["pooled"]["B"]["all"]["R_F"]),
    "size": lambda r: r["tests"]["P3"]["verdict"] == "held",
    "noisy size": lambda r: r["tests"]["P3"]["verdict"] == "underpowered",
}


# isolated shares of the built sets (rerun/rv40/data/manifest.json after the sixth revision's rebuild: 157 of 443, 247 of 463, 261 of
# 467; fresh read 3's rebuild had 157 of 441 in B); the "neighbour" scenario uses them (fresh read 3, minor 7), so its non-isolated
# items carry the near-neighbour mass at the built shares
BUILT_ISO = {"B": 157 / 443, "M": 247 / 463, "A": 261 / 467}


# ---------------------------------------------------------------- the registered keys of analysis/rv40_s.json (registration, "What
# later rounds can cite"); check_keys() runs on the "memory" scenario's output, where every model ran every set
IV = ("point", "ci90", "ci95", "p", "se", "df", "dyadic_over_independent_se")
PM_ALL = ("n_items", "R_raw_F", "R_raw_S", "K", "F", "Sh", "Kp_F", "Kp_S", "sigma0", "greedy_exact_real", "greedy_cent_real",
          "greedy_pct10_real", "greedy_exact_fict", "greedy_cent_fict", "greedy_pct10_fict", "greedy_exact_partner", "parse_rate",
          "exact_format_rate", "profile")
PM_BM = ("R_F", "R_S", "peak_F", "peak_S")
PM_BM_ISO = ("p_holm_F", "p_holm_S", "reading")
POOLED = ("R_F", "R_S", "peak_F", "peak_S", "sigma0", "n_items", "reading")
PITK = ("available", "DiD_F", "DiD_S", "train_length_F", "train_length_S", "leak_flag", "positive_control_B")
SIZEK = ("reading", "reason", "terciles", "sigma0", "diff_F", "diff_S", "R_top_F", "R_top_S", "R_bottom_F", "R_bottom_S", "halfwidth_sigma0",
         "halfwidth_sigma0_F", "halfwidth_sigma0_S")
PER_ITEM = ("P_real", "P_fict", "P_shuf", "K_i", "u", "truth_set", "isolated", "flags", "greedy_real", "greedy_fict")
DESCK = ("subgroups", "sic", "same_firm_subset", "per_fictional_name_mean_P", "size_per_model", "size_unflagged", "A_sep_nov_year_ends")


def check_keys(r):
    """Every registered key path present (a list of the missing ones)."""
    miss = []

    def need(d, path, keys):
        for k in keys:
            if not isinstance(d, dict) or k not in d:
                miss.append(f"{path}.{k}")

    def need_iv(d, path):
        need(d, path, IV)
    need(r, "", ("per_model", "pooled", "pit", "size", "c1", "before_after", "random_walk", "tests", "per_item", "descriptive"))
    for t in ALL:
        for s in ("B", "M", "A"):
            for sub in ("iso", "all"):
                e = r.get("per_model", {}).get(t, {}).get(s, {}).get(sub)
                path = f"per_model.{t}.{s}.{sub}"
                need(e, path, PM_ALL + (PM_BM if s != "A" else ()) + (PM_BM_ISO if s != "A" and sub == "iso" else ()))
                if isinstance(e, dict) and s != "A":
                    for k in PM_BM:
                        need_iv(e.get(k), f"{path}.{k}")
                if isinstance(e, dict):
                    need(e.get("profile"), f"{path}.profile", ("real", "fict", "shuf"))
            pi = r.get("per_item", {}).get(t, {}).get(s, {})
            need(next(iter(pi.values()), None), f"per_item.{t}.{s}.<cik>", PER_ITEM)
    for s in ("B", "M"):
        need(r.get("pooled", {}).get(s), f"pooled.{s}", ("models_used", "iso", "all"))
        for sub in ("iso", "all"):
            o = r.get("pooled", {}).get(s, {}).get(sub)
            need(o, f"pooled.{s}.{sub}", POOLED)
            for k in ("R_F", "R_S", "peak_F", "peak_S"):
                need_iv((o or {}).get(k), f"pooled.{s}.{sub}.{k}")
    need(r.get("pit"), "pit", PITK)
    for k in ("DiD_F", "DiD_S", "train_length_F", "train_length_S"):
        need_iv(r.get("pit", {}).get(k), f"pit.{k}")
    need(r.get("size"), "size", SIZEK)
    for k in ("diff_F", "diff_S", "R_top_F", "R_top_S", "R_bottom_F", "R_bottom_S"):
        need_iv(r.get("size", {}).get(k), f"size.{k}")
    for t in ALL:
        need(r.get("c1", {}).get(t), f"c1.{t}", ("raw_lift_S", "p_holm", "verdict"))
        for s in ("B", "A"):
            for sub in ("iso", "all"):
                for ver in ("real", "fict"):
                    need(r.get("before_after", {}).get(t, {}).get(s, {}).get(sub, {}).get(ver), f"before_after.{t}.{s}.{sub}.{ver}", ("exact", "cent", "pct10"))
    for s in ("B", "A"):
        for sub in ("iso", "all"):
            need(r.get("random_walk", {}).get(s, {}).get(sub), f"random_walk.{s}.{sub}", ("exact", "cent", "pct10", "n"))
    for k in ("P1", "P2", "P3"):
        need(r.get("tests", {}).get(k), f"tests.{k}", ("verdict", "reason"))
    need(r.get("descriptive"), "descriptive", DESCK)
    return miss


def run_scenario(name):
    items = synth_items(seed=43 if name == "neighbour" else 40, iso_share=BUILT_ISO if name == "neighbour" else None)
    f = 0.05 if name == "small" else 0.10
    for s_ in ("B", "M", "A"):
        for iso in (True, False):
            xs = sorted([it for it in items.values() if it["set"] == s_ and it["isolated"] == iso], key=lambda it: (it["cik"] * 2654435761) % 1000003)
            for it in xs[:round(f * len(xs))]:
                it["hit"] = True
        xs = sorted([it for it in items.values() if it["set"] == s_ and it["isolated"]], key=lambda it: it["float"])
        for it in xs[len(xs) - len(xs) // 3:]:
            it["top"] = True
    if name == "neighbour":
        for it in items.values():
            it["nb_offset"] = 1 if it["cik"] % 2 else -1
    return analyse(items, synth_results(items, plan_of(name)))


def scenarios(which):
    names = list(EXPECT) if which == "all" else [which]
    out, ok = {}, True
    results = {n: run_scenario(n) for n in names}
    for n in names:
        r = results[n]
        good = bool(EXPECT[n](r))
        out[n] = {"P1": r["tests"]["P1"]["verdict"], "P2": r["tests"]["P2"]["verdict"] + (" " + r["tests"]["P2"].get("reason", "")),
                  "P3": r["tests"]["P3"]["verdict"], "pooled_B_iso_R_F": round(r["pooled"]["B"]["iso"]["R_F"]["point"], 2),
                  "pooled_B_iso_R_S": round(r["pooled"]["B"]["iso"]["R_S"]["point"], 2), "expected_readings": good}
        ok &= good
        print(f"SCENARIO {n}: P1 {out[n]['P1']}; P2 {out[n]['P2']}; P3 {out[n]['P3']}; pooled B iso R_F {out[n]['pooled_B_iso_R_F']}, "
              f"R_S {out[n]['pooled_B_iso_R_S']}: {'as registered' if good else 'NOT AS REGISTERED'}")
    if "memory" in results:
        miss = check_keys(results["memory"])
        print("KEYS", "PASS: every registered key of rv40_s.json is written" if not miss else f"FAIL: {len(miss)} missing, e.g. {miss[:6]}")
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
    return ok, out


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
        ok, _ = scenarios(a.scenario)
        return 0 if ok else 1
    items = load_items(a.items)
    R = load_results(a.results, items)
    term, bud, b3b = set(), set(), False
    if a.gates:  # <tag>_terminal.txt: a terminal technical gate; <tag>_budget.txt: left batches 1-2 by the budget rule; b3_budget.txt
        term = {f.split("_")[0] for f in os.listdir(a.gates) if f.endswith("_terminal.txt")}
        bud = {f.split("_")[0] for f in os.listdir(a.gates) if f.endswith("_budget.txt") and not f.startswith("b3_")}
        b3b = os.path.exists(os.path.join(a.gates, "b3_budget.txt"))
    res = analyse(items, R, frozenset(term), frozenset(bud), b3b)
    json.dump(res, open(a.out, "w"), indent=1, default=lambda o: float(o) if isinstance(o, np.floating) else str(o))
    print(json.dumps(res["tests"], indent=1, default=str))
    return 0


def net_recall(tag, set_, ref, subset="iso", items=None, R=None):
    """A later round's entry point: the net recall of one model on one set (no side effects on import)."""
    sets = {s: [it for it in items.values() if it["set"] == s] for s in ("B", "M", "A")}
    cuts = cut_points(items)
    A = [it for it in sets["A"] if it["id"] in R[tag]["A"] and (it["isolated"] or subset == "all")]
    X = [it for it in sets[set_] if it["id"] in R[tag][set_] and (it["isolated"] or subset == "all")]
    P = lambda it, v: R[tag][it["set"]][it["id"]]["P"][v]  # noqa: E731
    rv = "fict" if ref in ("F", "fict") else "shuf"
    return net(X, A, lambda it: P(it, "real") - P(it, rv), lambda it: P(it, rv), merged_cells([it for it in A if it["isolated"]], cuts))


if __name__ == "__main__":
    sys.exit(main())
