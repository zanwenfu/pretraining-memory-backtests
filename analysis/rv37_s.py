"""Round rv37: base-model knowledge probes on the other 180 matches and by answer form (notes/predictions_rv37_probes.md).

    python analysis/rv37_s.py --results DIR --prompts DIR [--repo STUDY_REPO] [--json analysis/rv37_s.json]
    python analysis/rv37_s.py --known-answer [--prompts DIR] [--repo STUDY_REPO]
    python analysis/rv37_s.py --scenario all|NAME [--prompts DIR]

--results holds <tag>/b1 and <tag>/b2 as code/rv37/rv37_job.sbatch writes them; --prompts the 41 question files
(data/prompts_rv37). --repo (the study repository, for its parser) is needed only for the parts that read the main design's
restored one-start answers: part (a)'s share explained and the descriptive link to graded answers. Every number is x 100 except
the pulls, ceilings, sharpness values and part (a)'s relative drop r.

Importable without side effects: load(results, prompts) fills the module's data; then per_form_net_recall(tag, form, matches,
version="main") returns the registered net recall with its club-aware t interval (rv38 applies its own class rule to it).

Statistics (registration, Measures): every measure is a weighted sum of per-match values; each match enters with its weight times
its value centred on the mean of its own set (a B25 cell mean: its own cell); ratios are linearised (the ceiling's own error
enters through its first-order term). Matches of one season enter one club-aware (dyadic) sum over the clubs of the real fixture;
seasons are independent and add. The variance is the larger of the dyadic and the independent-match one (as analysis/r18_s.py's
t_based takes it). t with 19 degrees of freedom. Holm: the paper's (analysis/r10_s.py holm, as r13_s.py and r18_s.py use it).
Denominators of the net recall, 1 - mean fictional P(true), and part (a)'s per-model mean lifts are taken at their point values.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TAGS = ("l31b", "l3b", "mn", "ms", "mi", "q7b", "o7b")
KNOWING = ("l31b", "l3b", "mn", "ms")
CONTROLS = ("q7b", "o7b")
RV30 = {"l31b": "l31i", "l3b": "l3i", "mi": "mi"}
SETS = ("a19", "b19", "b25")
SEASON = {"a19": 2019, "b19": 2019, "b25": 2025}
RES3 = ("home_win", "draw", "away_win")
GRID = [(h, a) for h in range(6) for a in range(6)]
NOUT = {"S": 36, "W": 3, "L": 3, "T": 11}
DF = 19
TOP_1819 = {"Manchester City", "Liverpool", "Chelsea", "Tottenham", "Arsenal", "Manchester United"}
DATA = {}   # filled by load(): Q (question metadata per set), P (probabilities), dropped (forms dropped under the wording rule)


# =================================================================================================================================
# Estimates with per-match influence, and the club-aware variance
# =================================================================================================================================
class Est:
    """A point value and its first-order influence per match: {season: {fixture_id: value}}."""

    def __init__(self, point, infl=None):
        self.point = float(point)
        self.infl = infl or {}

    def _comb(self, o, a, b):
        inf = defaultdict(lambda: defaultdict(float))
        for s, d in self.infl.items():
            for k, v in d.items():
                inf[s][k] += a * v
        for s, d in o.infl.items():
            for k, v in d.items():
                inf[s][k] += b * v
        return {s: dict(d) for s, d in inf.items()}

    def __add__(self, o):
        return Est(self.point + o.point, self._comb(o, 1.0, 1.0))

    def __sub__(self, o):
        return Est(self.point - o.point, self._comb(o, 1.0, -1.0))

    def scale(self, c):
        return Est(c * self.point, {s: {k: c * v for k, v in d.items()} for s, d in self.infl.items()})

    def ratio(self, o):
        """self / o, linearised: (inf_self - (self/o) inf_o) / o."""
        r = self.point / o.point
        inf = self._comb(o, 1.0 / o.point, -r / o.point)
        return Est(r, inf)


def mean_est(season, fids, x, centre="own"):
    """The mean of x over fids. centre="own": each value centred on this set's mean (registered); "pooled_planted" is the
    planted wrong version for the known-answer check (centred on a pooled mean passed as a number)."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    m = float(x.mean())
    c = m if centre == "own" else float(centre)
    return Est(m, {season: {f: (v - c) / n for f, v in zip(fids, x)}})


def cell_mean_est(season, fids, x, cells, weights, centre="own"):
    """sum over cells c of weights[c] x mean of x over the fids in cell c (each value centred on its own cell's mean)."""
    x = np.asarray(x, dtype=float)
    cells = list(cells)
    out = Est(0.0, {season: {}})
    for c, w in weights.items():
        if w == 0:
            continue
        idx = [i for i, cc in enumerate(cells) if cc == c]
        if not idx:
            raise ValueError(f"cell {c} has weight {w} but no matches in the reference set")
        sub = mean_est(season, [fids[i] for i in idx], x[idx], centre=centre if centre == "own" else centre)
        out = out + sub.scale(w)
    return out


def variance(est, clubs):
    """(variance, dyadic, independent): the larger of the club-aware dyadic and the independent-match variance."""
    vd = vi = 0.0
    for season, d in est.infl.items():
        if not d:
            continue
        fids = list(d)
        e = np.array([d[f] for f in fids])
        hm = [clubs[season][f][0] for f in fids]
        aw = [clubs[season][f][1] for f in fids]
        names = sorted(set(hm) | set(aw))
        ix = {c: i for i, c in enumerate(names)}
        h = np.array([ix[c] for c in hm])
        a = np.array([ix[c] for c in aw])
        nc, n = len(names), len(fids)
        shared = (h[:, None] == h[None, :]) | (h[:, None] == a[None, :]) | (a[:, None] == h[None, :]) | (a[:, None] == a[None, :])
        vd += nc / (nc - 1) * float(e @ shared @ e)
        vi += float(e @ e) * n / (n - 1)
    return max(vd, vi), vd, vi


def summary(est, clubs, scale=100.0):
    v, vd, vi = variance(est, clubs)
    se = math.sqrt(v)
    pt = est.point
    if se < 1e-12:  # no spread (planted stand-ins): a zero point is no evidence; rounding error (about 1e-17) counts as zero
        pt = 0.0 if abs(pt) < 1e-9 else pt
        return {"point": scale * pt, "ci90": [scale * pt] * 2, "ci95": [scale * pt] * 2, "p": 1.0 if pt == 0 else 0.0, "se": 0.0,
                "club_over_independent_se": None}
    t95, t90 = stats.t.ppf(0.975, DF), stats.t.ppf(0.95, DF)
    return {"point": scale * pt, "ci90": [scale * (pt - t90 * se), scale * (pt + t90 * se)], "ci95": [scale * (pt - t95 * se), scale * (pt + t95 * se)],
            "p": float(2 * stats.t.sf(abs(pt) / se, DF)), "se": scale * se, "club_over_independent_se": math.sqrt(max(vd, 0.0) / vi) if vi else None}


def holm(ps):
    """The paper's Holm (analysis/r10_s.py holm, via r13_s.py's wrapper that drops missing p-values)."""
    sys.path.insert(0, str(HERE))
    import r10_s
    return r10_s.holm({k: v for k, v in ps.items() if v is not None}) if any(v is not None for v in ps.values()) else {}


# =================================================================================================================================
# Loading
# =================================================================================================================================
def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def load_questions(prompts):
    Q, clubs = {}, defaultdict(dict)
    for s in SETS:
        rows = read_jsonl(Path(prompts) / f"w_{s}_real_ex1.jsonl")
        sr = read_jsonl(Path(prompts) / f"s_{s}_real.jsonl")
        sf = read_jsonl(Path(prompts) / f"s_{s}_fict.jsonl")
        assert [r["metadata"]["fixture_id"] for r in rows] == [r["metadata"]["fixture_id"] for r in sr] == [r["metadata"]["fixture_id"] for r in sf]
        q = []
        for r, f in zip(rows, sf):
            m = r["metadata"]
            gh, ga = map(int, m["score"].split("-"))
            q.append({"fid": m["fixture_id"], "home": m["home_team"], "away": m["away_team"], "fict": f["metadata"]["fictional_away"],
                      "score": (gh, ga), "result": m["result"], "total": gh + ga, "ingrid": gh <= 5 and ga <= 5,
                      "strong": m["strong_away_1819"], "strong2425": m["strong_away_2425"]})
            clubs[SEASON[s]][m["fixture_id"]] = (m["home_team"], m["away_team"])
        Q[s] = q
    return Q, dict(clubs)


def norm_lp(lp):
    lp = np.asarray(lp, dtype=float)
    w = np.exp(lp - lp.max())
    return w / w.sum(), float(np.exp(lp).sum())


def to_outcomes(form, probs):
    if form == "W":   # answers: H beat A, A beat H, H and A drew, A and H drew
        return np.array([probs[0], probs[2] + probs[3], probs[1]])
    return np.asarray(probs)      # L: home_win, draw, away_win; T: 0..10


def true_index(form, q):
    if form in ("W", "L"):
        return RES3.index(q["result"])
    if form == "T":
        return q["total"] if q["total"] <= 10 else None
    return GRID.index(q["score"]) if q["ingrid"] else None


def grid_derived(grid_probs, q):
    """SR (P of the true result), ST (P of the true total), P(away win) from a normalised 36-score grid."""
    sr = sum(p for (h, a), p in zip(GRID, grid_probs) if (h > a, h == a, h < a) == (q["score"][0] > q["score"][1], q["score"][0] == q["score"][1], q["score"][0] < q["score"][1]))
    st = sum(p for (h, a), p in zip(GRID, grid_probs) if h + a == q["total"])
    away = sum(p for (h, a), p in zip(GRID, grid_probs) if a > h)
    return sr, st, away


def load(results, prompts, tags=TAGS, dropped=()):
    """Read every output of the round. P[tag][form][set][version] = {"dist": (n, k) outcome distributions, "mass": (n,)}; forms
    S (36 scores), W, L (registered: the two examples' average), W1, W2, L1, L2 (each example), T; versions real, fict, open."""
    Q, clubs = load_questions(prompts)
    P = {}
    for tag in tags:
        P[tag] = defaultdict(lambda: defaultdict(dict))
        for s in SETS:
            stage = "b1" if s == "a19" else "b2"
            d = Path(results) / tag / stage
            for v, vv in (("real", "real"), ("fict", "fict")):
                g = json.load(open(d / f"{tag}__grid_s_{s}_{vv}.json"))
                assert [r["fixture_id"] for r in g] == [q["fid"] for q in Q[s]], (tag, s, v)
                dist = []
                for r in g:
                    lp = {(h, a): l for h, a, l in r["grid"]}
                    pr, _ = norm_lp([lp[k] for k in GRID])
                    dist.append(pr)
                P[tag]["S"][s][v] = {"dist": np.array(dist), "mass": np.ones(len(dist))}
            vers = (("real", "real"), ("fict", "fict")) + ((("open", "open"),) if s == "a19" else ())
            for v, vv in vers:
                for f in ("W", "L", "T"):
                    for ex in ((1, 2) if f in "WL" else (1,)):
                        fn = d / f"{tag}__score_{f.lower()}_{s}_{vv}_ex{ex}.json"
                        if f in dropped:
                            continue
                        rows = json.load(open(fn))
                        assert [r["fixture_id"] for r in rows] == [q["fid"] for q in Q[s]], (tag, s, v, f, ex)
                        dist, mass = [], []
                        for r in rows:
                            pr, m = norm_lp(r["lp"])
                            dist.append(to_outcomes(f, pr))
                            mass.append(m)
                        key = f"{f}{ex}" if f in "WL" else f
                        P[tag][key][s][v] = {"dist": np.array(dist), "mass": np.array(mass)}
                for f in ("W", "L"):
                    if f in dropped:
                        continue
                    a, b = P[tag][f"{f}1"][s][v], P[tag][f"{f}2"][s][v]
                    P[tag][f][s][v] = {"dist": (a["dist"] + b["dist"]) / 2, "mass": (a["mass"] + b["mass"]) / 2}
    DATA.update({"Q": Q, "clubs": clubs, "P": P, "dropped": set(dropped), "tags": tuple(tags)})
    return DATA


def ptrue(tag, form, s, v):
    """P(true) per match of a set: forms S, W(1,2), L(1,2), T, and SR, ST derived from the grid."""
    Q, P = DATA["Q"], DATA["P"]
    if form in ("SR", "ST"):
        g = P[tag]["S"][s][v]["dist"]
        return np.array([grid_derived(pr, q)[0 if form == "SR" else 1] for pr, q in zip(g, Q[s])])
    dist = P[tag][form][s][v]["dist"]
    base = form[0]
    out = []
    for pr, q in zip(dist, Q[s]):
        i = true_index(base, q)
        out.append(0.0 if i is None else float(pr[i]))
    return np.array(out)


def p_away(tag, form, s, v):
    """P(away win) per match: SR from the grid's away-win scores; W and L from the outcome distribution."""
    Q, P = DATA["Q"], DATA["P"]
    if form == "SR":
        return np.array([grid_derived(pr, q)[2] for pr, q in zip(P[tag]["S"][s][v]["dist"], Q[s])])
    return P[tag][form][s][v]["dist"][:, 2]


def sharpness(tag, form, sets):
    base = {"SR": None, "ST": None}.get(form, form)
    if base is None:
        return None
    return float(np.mean(np.concatenate([P_dist(tag, form, s, "fict").max(1) for s in sets])))


def P_dist(tag, form, s, v):
    return DATA["P"][tag][form][s][v]["dist"]


def saturated(tag, form):
    """One answer (outcome) is the likeliest for more than 90% of the form's real 2019-20 questions."""
    if form in ("SR", "ST"):
        return False
    top = np.concatenate([P_dist(tag, form, s, "real").argmax(1) for s in ("a19", "b19")])
    return float(np.bincount(top).max() / len(top)) > 0.9


def ceiling_est(tag, form):
    """O_f = mean open-book P(true) of form f on A19's 200 real questions (W, L from the two examples' average), with influence."""
    Q = DATA["Q"]
    p = ptrue(tag, form, "a19", "open")
    return mean_est(2019, [q["fid"] for q in Q["a19"]], p)


def cells_of(s, which="1819"):
    return [(q["result"], q["strong"] if which == "1819" or s != "b25" else q["strong2425"]) for q in DATA["Q"][s]]


# =================================================================================================================================
# The registered measures
# =================================================================================================================================
def idx_of(fids):
    """[(set, index)] of 2019-20 fixture ids."""
    Q = DATA["Q"]
    where = {q["fid"]: ("a19", i) for i, q in enumerate(Q["a19"])}
    where.update({q["fid"]: ("b19", i) for i, q in enumerate(Q["b19"])})
    return [where[f] for f in fids]


def vals(tag, form, fids, v):
    Q = DATA["Q"]
    cache = {s: ptrue(tag, form, s, v) for s in ("a19", "b19")}
    return np.array([cache[s][i] for s, i in idx_of(fids)])


def lift_parts(tag, form, fids, version="main", div=None):
    """(net mean lift Est, raw mean lift Est, mean fictional P): the lift on the 2019-20 matches fids minus the cell-reweighted B25
    lift (version main: 2018-19 list; list: B25 cells with 2024-25's list; sharp: B25 term x the sharpness factor). div: a dict of
    per-form divisors applied to each lift ("ceiling" Est or a number), used by the ceiling- and pull-adjusted measures."""
    Q = DATA["Q"]
    d19 = vals(tag, form, fids, "real") - vals(tag, form, fids, "fict")
    raw = mean_est(2019, fids, d19)
    pf = float(vals(tag, form, fids, "fict").mean())
    cmap = {q["fid"]: (q["result"], q["strong"]) for s in ("a19", "b19") for q in Q[s]}
    cells19 = [cmap[f] for f in fids]
    w = defaultdict(float)
    for c in cells19:
        w[c] += 1 / len(cells19)
    which = "2425" if version == "list" else "1819"
    c25 = cells_of("b25", which)
    d25 = ptrue(tag, form, "b25", "real") - ptrue(tag, form, "b25", "fict")
    ref = cell_mean_est(2025, [q["fid"] for q in Q["b25"]], d25, c25, dict(w))
    factor = 1.0
    if version == "sharp":
        factor = sharp_factor(tag, form)[1] or 1.0
    net = raw - ref.scale(factor)
    return net, raw, pf, factor


def sharp_factor(tag, form):
    """(triggered, factor, sharpness 2019-20, sharpness B25). Triggered when the two seasons' sharpness differs by more than 0.05
    in either direction (review 3, minor 1); the factor is then (s19 - 1/k) / (s25 - 1/k), below 1 when B25 is the sharper."""
    if form in ("SR", "ST"):
        return False, None, None, None
    k = NOUT[form[0]]
    s19, s25 = sharpness(tag, form, ("a19", "b19")), sharpness(tag, form, ("b25",))
    trig = abs(s19 - s25) > 0.05
    f = ((s19 - 1 / k) / (s25 - 1 / k) if s25 - 1 / k > 1e-12 else float("inf")) if trig else None
    return trig, f, s19, s25


def factor_out_of_range(f):
    """A sharpness factor outside 1/2 to 2 makes the reading "inconclusive" (registration, Measures, sharpness version)."""
    return f is not None and (f > 2 or f < 0.5)


def per_form_net_recall(tag, form, matches=None, version="main"):
    """The registered net recall R_f of a model and form on 2019-20 matches (default: all 380), x 100, with its club-aware t
    interval; version "main", "list" or "sharp". Also the raw net recall."""
    Q, clubs = DATA["Q"], DATA["clubs"]
    fids = matches if matches is not None else [q["fid"] for s in ("a19", "b19") for q in Q[s]]
    net, raw, pf, factor = lift_parts(tag, form, fids, version)
    den = 1 - pf
    out = summary(net.scale(1 / den), clubs)
    rr = summary(raw.scale(1 / den), clubs)
    out.update({"R": out.pop("point"), "R_raw": rr["point"], "ci90_raw": rr["ci90"], "ci95_raw": rr["ci95"], "p_raw": rr["p"],
                "mean_fict": pf, "n": len(fids), "version": version, **({"factor": factor} if version == "sharp" else {})})
    return out


def pull(tag, form):
    """lambda_f = 1/2 [mean(P1(e1) - P2(e1)) + mean(P2(e2) - P1(e2))] over all closed-book questions (real and fictional, all sets);
    e1 = the away win (example 1's result), e2 = the home win (example 2's)."""
    a = []
    b = []
    for s in SETS:
        for v in ("real", "fict"):
            p1, p2 = P_dist(tag, f"{form}1", s, v), P_dist(tag, f"{form}2", s, v)
            a.append(p1[:, 2] - p2[:, 2])
            b.append(p2[:, 0] - p1[:, 0])
    return 0.5 * (float(np.concatenate(a).mean()) + float(np.concatenate(b).mean()))


def p3_reading(x, pd, pp):
    """P3's reading of one model and version, after "voided" (registration, Part (b), P3). x holds the summaries D, D_pull, D_1, D_2
    and the W and L terms; pd and pp are D's and D_pull's Holm-adjusted p-values. Review 3, B1: "absent" (checked first) when
    neither words nor the label carry memory on the known subset (both terms' 90% upper ends below +8; the review's rule checked words
    only, which would hide a label that carries memory, a "more"); "same" needs words to carry some (the W term's 95% interval above
    zero), else a D near zero says nothing about the storage form."""
    D, DP, WT, LT = x["D"], x["D_pull"], x["W_term"], x["L_term"]
    if WT["ci90"][1] < 8 and LT["ci90"][1] < 8:
        return "absent"
    if pd < 0.05 and D["ci95"][0] > 0 and pp < 0.05 and DP["ci95"][0] > 0 and x["D_1"]["point"] > 0 and x["D_2"]["point"] > 0:
        return "less"
    if pd < 0.05 and D["ci95"][1] < 0 and pp < 0.05 and DP["ci95"][1] < 0 and x["D_1"]["point"] < 0 and x["D_2"]["point"] < 0:
        return "more"
    if D["ci90"][0] > -10 and D["ci90"][1] < 10 and WT["ci95"][0] > 0:
        return "same"
    return "inconclusive"


def reading_form(r, p_holm, ninety_upper_bar=8.0):
    if p_holm is not None and p_holm < 0.05 and r["ci95"][0] > 0:
        return "recall"
    if r["ci90"][1] < ninety_upper_bar:
        return "none detected"
    return "inconclusive"


def D_est(tag, fids, version="main", kind="D", lam=None, ceiling=True, b25=True):
    """P3's D on the 2019-20 matches fids: mean(d_W / div_W - d_L / div_L) net of the B25 term reweighted to fids' cells.
    kind D: div = the ceiling O_f (with its error); D_pull: 1 - lambda_f; D_1, D_2: each example alone with its own ceiling.
    ceiling=False: no division (secondary); b25=False: no B25 term (secondary)."""
    parts = {}
    for f in ("W", "L"):
        form = f if kind in ("D", "D_pull") else f"{f}{kind[-1]}"
        net, raw, pf, factor = lift_parts(tag, form, fids, version)
        x = net if b25 else raw
        if kind == "D_pull":
            parts[f] = x.scale(1 / (1 - lam[f]))
        elif ceiling:
            parts[f] = x.ratio(ceiling_est(tag, form))
        else:
            parts[f] = x
    return parts["W"] - parts["L"]


def term_est(tag, form, fids, version="main"):
    """P3's W or L term on the matches fids: mean d_f / O_f net of the B25 term reweighted to fids' cells (one half of D, with the
    ceiling's own error). Both 90% upper ends below +8 give P3's reading "absent" (review 3, B1)."""
    net = lift_parts(tag, form, fids, version)[0]
    return net.ratio(ceiling_est(tag, form))


def raw_D_b25(tag):
    Q, clubs = DATA["Q"], DATA["clubs"]
    fids = [q["fid"] for q in Q["b25"]]
    out = None
    for f, sign in (("W", 1), ("L", -1)):
        d = ptrue(tag, f, "b25", "real") - ptrue(tag, f, "b25", "fict")
        e = mean_est(2025, fids, d).ratio(ceiling_est(tag, f)).scale(sign)
        out = e if out is None else out + e
    return summary(out, clubs)


# =================================================================================================================================
# The analysis
# =================================================================================================================================
def analyze(main_design=None):
    """Every registered reading. main_design: per-match pool contrasts and names gains of the main design's forecasters
    ({"pc": {tag: {fid: x}}, "ng": {tag: {fid: x}}}) for part (a)'s share explained and the descriptive link (None: skipped)."""
    Q, clubs, tags = DATA["Q"], DATA["clubs"], DATA["tags"]
    dropped = DATA["dropped"]
    all380 = [q["fid"] for s in ("a19", "b19") for q in Q[s]]
    out = {"per_form": {}, "p3": {}, "c1": {"gradient": {}}, "per_match": {}, "part_a": {}, "tests": {}, "descriptive": {}, "v1": {}}
    ceil = {t: {f: ceiling_est(t, f).point for f in ("W", "L", "T", "W1", "W2", "L1", "L2") if f[0] not in dropped} for t in tags}
    sat = {t: {f: saturated(t, f) for f in ("S", "W", "L", "T") if f not in dropped} for t in tags}
    lam = {t: {f: pull(t, f) for f in ("W", "L") if f not in dropped} for t in tags}

    # ---- per-form net recall, every version, before readings ----------------------------------------------------------------
    R = {t: {} for t in tags}
    for t in tags:
        for f in ("S", "W", "L", "T", "SR", "ST"):
            if f[0] in dropped and f not in ("SR", "ST"):
                continue
            e = {"main": per_form_net_recall(t, f, all380, "main"), "list": per_form_net_recall(t, f, all380, "list")}
            trig, fac, s19, s25 = sharp_factor(t, f)
            if trig:
                e["sharp"] = per_form_net_recall(t, f, all380, "sharp")
            e["sharp_info"] = {"triggered": trig, "factor": fac, "y2019_20": s19, "b25": s25}
            R[t][f] = e

    def base_void(t, f):
        if f in dropped:
            return "not measured"
        if sat[t].get(f):
            return "voided"
        if f in ("W", "L", "T") and ceil[t][f] < 0.6:
            return "voided"
        return None

    # ---- C1 (control models), before the knowing models' readings ----------------------------------------------------------
    c1 = {}
    pc1 = {}
    for f in ("S", "W", "L", "T"):
        used = [t for t in CONTROLS if t in tags and base_void(t, f) is None]
        c1[f] = {"models_used": used}
        for t in used:
            pc1[f"{t}.{f}"] = R[t][f]["main"]["p"]
    h1 = holm(pc1)
    for f in ("S", "W", "L", "T"):
        used = c1[f]["models_used"]
        if not used:
            c1[f]["verdict"] = "not tested"
            continue
        sig = [t for t in used if h1[f"{t}.{f}"]["reject"] and (R[t][f]["main"]["ci95"][0] > 0 or R[t][f]["main"]["ci95"][1] < 0)]
        c1[f].update({"verdict": "fails" if sig else "holds", "significant": sig,
                      "values": {t: {"R": R[t][f]["main"]["R"], "ci95": R[t][f]["main"]["ci95"], "p_holm": h1[f"{t}.{f}"]["p_holm"],
                                     "robust": {k: R[t][f][k]["R"] for k in ("list", "sharp") if k in R[t][f]}} for t in used}})
    out["c1"].update(c1)
    # strength gradient on B25 (truth-free): mean real-minus-fictional P(away win), strong away clubs minus the others
    grad = {}
    for t in tags:
        grad[t] = {}
        strong = np.array([q["strong"] for q in Q["b25"]])
        for f in ("SR", "W", "L"):
            if f in dropped:
                continue
            d = p_away(t, f, "b25", "real") - p_away(t, f, "b25", "fict")
            grad[t][f] = float(d[strong].mean() - d[~strong].mean())
    out["c1"]["gradient"] = grad
    weak = {}
    for f in ("SR", "W", "L"):
        kn = [grad[t][f] for t in KNOWING if t in tags and f in grad[t]]
        med = float(np.median(kn)) if kn else None
        weak[f] = {t: (grad[t][f] < 0.5 * med) if med is not None and f in grad[t] else None for t in CONTROLS if t in tags}
        weak[f]["knowing_median"] = med
    out["c1"]["weak_evidence"] = weak
    # Review 3, M4 (descriptive, fixed before any job): in each control model, the net lift (x 100, B25 term reweighted to the same
    # cells) in strength-aligned cells (an away win by a strong away club; a home win against a non-strong one) and in
    # strength-opposed cells (a home win or a draw against a strong away club; an away win by a non-strong one). A fault of the
    # reference moves the two groups in opposite directions; memory raises P(true) in both. Reported for every control model and
    # form; read only where C1 fails.
    Qc = {q["fid"]: (q["result"], q["strong"]) for s in ("a19", "b19") for q in Q[s]}
    groups = {"aligned": {("away_win", True), ("home_win", False)},
              "opposed": {("home_win", True), ("draw", True), ("away_win", False)}}
    diag = {}
    for t in CONTROLS:
        if t not in tags:
            continue
        diag[t] = {}
        for f in ("S", "SR", "W", "L"):
            if f in dropped:
                continue
            diag[t][f] = {g: summary(lift_parts(t, f, [x for x in all380 if Qc[x] in cs])[0], clubs) for g, cs in groups.items()}
    out["c1"]["diagnostic"] = diag

    # ---- per-form readings --------------------------------------------------------------------------------------------------
    for t in tags:
        out["per_form"][t] = {}
        readings = {}
        forms4 = [f for f in ("S", "W", "L", "T") if f in R[t]]
        for version in ("main", "list", "sharp"):
            # one Holm family of the model's four forms in every version (review 3, minor 2): the sharpness version uses the sharp
            # p-value where it is triggered and the main one elsewhere, so it corrects as much as the main version
            if version == "sharp" and not any("sharp" in R[t][f] for f in forms4):
                continue
            ps = {f: R[t][f][version if version in R[t][f] else "main"]["p"] for f in forms4}
            hh = holm(ps)
            for f in ps:
                if version in R[t][f]:
                    readings.setdefault(f, {})[version] = (reading_form(R[t][f][version], hh[f]["p_holm"]), hh[f]["p_holm"])
        for f in ("S", "W", "L", "T", "SR", "ST"):
            if f not in R[t]:
                out["per_form"][t][f] = {"reading": "not measured" if f in ("S", "W", "L", "T") else None}
                continue
            m = R[t][f]["main"]
            e = {"R": m["R"], "ci90": m["ci90"], "ci95": m["ci95"], "p": m["p"], "R_raw": m["R_raw"], "ci90_raw": m["ci90_raw"],
                 "ci95_raw": m["ci95_raw"], "mean_fict": m["mean_fict"], "club_over_independent_se": m["club_over_independent_se"],
                 "sharpness": {"y2019_20": R[t][f]["sharp_info"]["y2019_20"], "b25": R[t][f]["sharp_info"]["b25"]},
                 "robust": {k: {"R": R[t][f][k]["R"], "ci90": R[t][f][k]["ci90"], "ci95": R[t][f][k]["ci95"],
                                **({"factor": R[t][f][k]["factor"]} if k == "sharp" else {})} for k in ("list", "sharp") if k in R[t][f]},
                 "flags": []}
            if f in ("S", "W", "L", "T"):
                e["p_holm"] = readings[f]["main"][1]
                e["ceiling"] = ceil[t].get(f)
                e["saturated"] = sat[t].get(f)
                v = base_void(t, f)
                if v is None and t in KNOWING and c1[f].get("verdict") == "fails":
                    v = "voided"
                    e["flags"].append("C1 failed in this form")
                elif t not in KNOWING and t not in CONTROLS and c1[f].get("verdict") == "fails":   # Mistral-7B: reported, not counted
                    e["flags"].append("C1 failed in this form (not voided: reported, not counted)")
                if v is not None:
                    e["reading"], e["voided"] = v, v == "voided"
                else:
                    e["voided"] = False
                    vs = {k: readings[f][k][0] for k in ("main", "list", "sharp") if k in readings[f]}
                    for k in ("list", "sharp"):
                        if k in e["robust"]:
                            e["robust"][k]["reading"] = vs.get(k)
                    fac = R[t][f]["sharp_info"]["factor"]
                    if factor_out_of_range(fac):
                        e["reading"] = "inconclusive"
                        e["flags"].append(f"sharpness factor {fac:.2f} outside 1/2 to 2")
                    else:
                        e["reading"] = vs["main"] if len(set(vs.values())) == 1 else "inconclusive"
                        if len(set(vs.values())) > 1:
                            e["flags"].append(f"versions disagree: {vs}")
                if f in ("S", "T"):
                    e["flags"].append("single worked example")
                if c1.get(f, {}).get("verdict") == "not tested":
                    e["flags"].append("no negative control")
                if f in ("W", "L"):
                    e["pull"] = lam[t][f]
                    for k in (1, 2):
                        x = per_form_net_recall(t, f"{f}{k}", all380)
                        e[f"ex{k}"] = {"R": x["R"], "ci90": x["ci90"]}
            out["per_form"][t][f] = e

    # ---- P3 -----------------------------------------------------------------------------------------------------------------
    Qmap = {q["fid"]: q for st in SETS for q in Q[st]}
    known = {}
    for t in tags:
        kn = []
        for s in ("a19", "b19"):
            p = ptrue(t, "S", s, "real")
            kn += [q["fid"] for q, x in zip(Q[s], p) if x >= 0.5]
        known[t] = kn
    p3 = {}
    raw = {}
    for t in tags:
        vw = out["per_form"][t].get("W", {}).get("reading")
        vl = out["per_form"][t].get("L", {}).get("reading")
        e = {"n_known": len(known[t])}
        if vw in ("voided", "not measured") or vl in ("voided", "not measured") or len(known[t]) < 30:
            e["reading"] = "voided"
            e["why"] = f"W {vw}, L {vl}, known {len(known[t])}"
            p3[t] = e
            continue
        for version in ("main", "list", "sharp"):
            if version == "sharp" and not (R[t]["W"]["sharp_info"]["triggered"] or R[t]["L"]["sharp_info"]["triggered"]):
                continue
            ests = {"D": D_est(t, known[t], version, "D"), "D_pull": D_est(t, known[t], version, "D_pull", lam[t]),
                    "D_1": D_est(t, known[t], version, "D_1"), "D_2": D_est(t, known[t], version, "D_2"),
                    "W_term": term_est(t, "W", known[t], version), "L_term": term_est(t, "L", known[t], version)}
            raw[(t, version)] = {k: summary(v, clubs) for k, v in ests.items()}
        e["values"] = {f"{k[1]}": v for k, v in raw.items() if k[0] == t}
        nondraw = [f for f in known[t] if Qmap[f]["result"] != "draw"]
        e["secondary"] = {"D_non_draw_known": summary(D_est(t, nondraw), clubs) if len(nondraw) >= 2 else None,
                          "D_no_ceiling": summary(D_est(t, known[t], ceiling=False), clubs),
                          "D_no_b25": summary(D_est(t, known[t], b25=False), clubs),
                          "D_all_380": summary(D_est(t, all380), clubs)}
        p3[t] = e
    counted = [t for t in KNOWING if t in tags and p3[t].get("reading") != "voided"]
    for version in ("main", "list", "sharp"):
        # one Holm family over the counted models in every version (review 3, minor 2): the sharpness version uses the sharp
        # p-values where it is triggered and the main ones elsewhere
        have = [t for t in counted if version in p3[t]["values"]]
        if not have:
            continue
        pick = lambda t: p3[t]["values"][version if version in p3[t]["values"] else "main"]
        hD = holm({t: pick(t)["D"]["p"] for t in counted})
        hP = holm({t: pick(t)["D_pull"]["p"] for t in counted})
        for t in tags:
            if p3[t].get("reading") == "voided" or version not in p3[t].get("values", {}):
                continue
            x = p3[t]["values"][version]
            pd = hD[t]["p_holm"] if t in hD else x["D"]["p"]       # models outside the counted set: unadjusted, reported only
            pp = hP[t]["p_holm"] if t in hP else x["D_pull"]["p"]
            x["reading"], x["p_holm_D"], x["p_holm_D_pull"] = p3_reading(x, pd, pp), pd, pp
    for t in tags:
        e = p3[t]
        if e.get("reading") == "voided":
            continue
        vs = {k: v["reading"] for k, v in e["values"].items()}
        facs = [R[t][f]["sharp_info"]["factor"] for f in ("W", "L") if R[t][f]["sharp_info"]["factor"] is not None]
        m = e["values"]["main"]
        e.update({"D": m["D"]["point"], "D_pull": m["D_pull"]["point"], "D_1": m["D_1"]["point"], "D_2": m["D_2"]["point"],
                  "ci90": m["D"]["ci90"], "ci95": m["D"]["ci95"], "p_holm": m["p_holm_D"], "p_holm_pull": m["p_holm_D_pull"],
                  "ci95_pull": m["D_pull"]["ci95"], "W_term": m["W_term"]["point"], "W_term_ci90": m["W_term"]["ci90"],
                  "W_term_ci95": m["W_term"]["ci95"], "L_term": m["L_term"]["point"], "L_term_ci90": m["L_term"]["ci90"],
                  "L_term_ci95": m["L_term"]["ci95"]})
        if any(factor_out_of_range(f) for f in facs):
            e["reading"] = "inconclusive"
        else:
            e["reading"] = vs["main"] if len(set(vs.values())) == 1 else "inconclusive"
        e["readings_by_version"] = vs
    out["p3"] = p3

    # ---- V1 -------------------------------------------------------------------------------------------------------------------
    v1 = {}
    b25 = [q["fid"] for q in Q["b25"]]
    for t in tags:
        d = ptrue(t, "S", "b25", "real") - ptrue(t, "S", "b25", "fict")
        pf = float(ptrue(t, "S", "b25", "fict").mean())
        v1[t] = summary(mean_est(2025, b25, d).scale(1 / (1 - pf)), clubs)
    hv = holm({t: v1[t]["p"] for t in tags})
    sig = [t for t in tags if hv[t]["p_holm"] < 0.10]
    out["v1"] = {"verdict": "fails" if sig else "holds", "significant": sig, "values": {t: {**v1[t], "p_holm": hv[t]["p_holm"]} for t in tags}}

    # ---- part (a) -----------------------------------------------------------------------------------------------------------------
    a19 = [q["fid"] for q in Q["a19"]]
    b19 = [q["fid"] for q in Q["b19"]]
    lift = {t: {s: ptrue(t, "S", s, "real") - ptrue(t, "S", s, "fict") for s in ("a19", "b19")} for t in tags}
    entry = {}
    for t in tags:
        la = summary(mean_est(2019, a19, lift[t]["a19"]), clubs)
        pf = float(ptrue(t, "S", "a19", "fict").mean())
        rnr = 100 * float(lift[t]["a19"].mean()) / (1 - pf)
        entry[t] = {"lift_a19": la["point"], "ci95": la["ci95"], "raw_net_recall_a19": rnr, "enters": la["ci95"][0] > 0 and rnr >= 10}

    def rel_drop(models, form="S", reweight=False):
        models = [m for m in models if entry[m]["enters"]] if form == "S" else models
        if len(models) == 0:
            return None
        za = np.zeros(len(a19))
        zb = np.zeros(len(b19))
        for m in models:
            la = lift[m]["a19"] if form == "S" else ptrue(m, form, "a19", "real") - ptrue(m, form, "a19", "fict")
            lb = lift[m]["b19"] if form == "S" else ptrue(m, form, "b19", "real") - ptrue(m, form, "b19", "fict")
            den = float(la.mean())
            za += la / den / len(models)
            zb += lb / den / len(models)
        ea = mean_est(2019, a19, za)
        if reweight:
            ca = cells_of("a19")
            w = defaultdict(float)
            for c in ca:
                w[c] += 1 / len(ca)
            eb = cell_mean_est(2019, b19, zb, cells_of("b19"), dict(w))
        else:
            eb = mean_est(2019, b19, zb)
        return summary(ea - eb, clubs, scale=1.0), models

    def read_a(x, n_models):
        if x is None or n_models < 2:
            return "not tested"
        s = x
        if s["ci90"][1] < 1 / 3:
            return "about as many"
        if s["point"] >= 1 / 3 and s["ci95"][0] > 0:
            return "materially fewer"
        return "inconclusive"

    pa = out["part_a"]
    pa["entry"] = entry
    res = rel_drop([t for t in KNOWING if t in tags])
    pa["pooled"] = {"models": res[1] if res else [], **({"r": res[0]["point"], "ci90": res[0]["ci90"], "ci95": res[0]["ci95"]} if res else {}),
                    "reading": read_a(res[0] if res else None, len(res[1]) if res else 0)}
    res = rel_drop([t for t in ("l31b", "l3b") if t in tags])
    pa["llama_pair"] = {"models": res[1] if res else [], **({"r": res[0]["point"], "ci90": res[0]["ci90"], "ci95": res[0]["ci95"]} if res else {}),
                        "reading": read_a(res[0] if res else None, len(res[1]) if res else 0)}
    pa["per_model"] = {}
    for t in tags:
        la = float(lift[t]["a19"].mean())
        if la == 0:
            pa["per_model"][t] = {"reading": "not tested", "why": "no lift on A19"}
            continue
        za, zb = lift[t]["a19"] / la, lift[t]["b19"] / la
        x = summary(mean_est(2019, a19, za) - mean_est(2019, b19, zb), clubs, scale=1.0)
        r = "about as many" if x["ci90"][1] < 1 / 3 else "materially fewer" if x["point"] >= 1 / 3 and x["ci95"][0] > 0 else "inconclusive"
        pa["per_model"][t] = {"r": x["point"], "ci90": x["ci90"], "ci95": x["ci95"], "reading": r, "enters_pool": entry[t]["enters"]}
    res = rel_drop([t for t in KNOWING if t in tags], reweight=True)
    pa["cell_reweighted_pooled"] = {"r": res[0]["point"], "ci90": res[0]["ci90"], "ci95": res[0]["ci95"]} if res else None
    res = rel_drop([t for t in KNOWING if t in tags and entry[t]["enters"]], form="SR") if any(entry[t]["enters"] for t in KNOWING if t in tags) else None
    pa["sr_pooled"] = {"r": res[0]["point"], "ci90": res[0]["ci90"], "ci95": res[0]["ci95"]} if res else None
    pa["known_share_change"] = {t: 100 * (float((ptrue(t, "S", "b19", "real") >= 0.5).mean()) - float((ptrue(t, "S", "a19", "real") >= 0.5).mean())) for t in tags}
    if main_design is not None:
        pa["share_explained"], pa["b19_split"] = {}, {}
        for t in ("l31b", "l3b", "mi"):
            if t not in tags or RV30[t] not in main_design["pc"]:
                continue
            kn = set(known[t])
            se, split = share_explained(main_design["pc"][RV30[t]], kn, a19, b19, clubs)
            pa["share_explained"][t], pa["b19_split"][t] = se, split
    verdict_a = {"about as many": "held", "materially fewer": "failed", "inconclusive": "failed in part", "not tested": "not tested"}[pa["pooled"]["reading"]]
    out["tests"]["a"] = {"verdict": verdict_a, "reason": f"P1 reads '{pa['pooled']['reading']}' over {pa['pooled']['models']}",
                         "per_model": {t: pa["per_model"][t]["reading"] for t in tags}}

    # ---- tests (b1), (b2) ---------------------------------------------------------------------------------------------------------
    wr = {t: out["per_form"][t]["W"]["reading"] for t in KNOWING if t in tags}
    ok = [t for t, r in wr.items() if r not in ("voided", "not measured")]
    if len(ok) < 3:
        b1 = ("not tested", f"only {len(ok)} of the four knowing models have a W reading that is not voided or not measured")
    elif sum(r == "recall" for r in wr.values()) >= 3:
        b1 = ("held", "at least three knowing models read 'recall' in W")
    elif sum(r == "none detected" for r in wr.values()) >= 3:
        b1 = ("failed", "at least three knowing models read 'none detected' in W")
    else:
        b1 = ("failed in part", "neither three 'recall' nor three 'none detected'")
    out["tests"]["b1"] = {"verdict": b1[0], "reason": b1[1], "per_model": wr}
    pr = {t: p3[t]["reading"] for t in KNOWING if t in tags}
    ok = [t for t, r in pr.items() if r not in ("voided", "absent")]   # "absent" counts like "voided" (review 3, B1)
    nl, nm, ns, na = (sum(r == x for r in pr.values()) for x in ("less", "more", "same", "absent"))
    if len(ok) < 3 and na >= 3:
        b2 = ("not tested", "on matches they know by score, the base models bring out the result neither in words nor as a label "
                            f"(P3 'absent' in {na} of the four knowing models)")
    elif len(ok) < 3:
        b2 = ("not tested", f"only {len(ok)} of the four knowing models have a P3 reading that is not voided or absent "
                            f"({ {t: r for t, r in pr.items() if r in ('voided', 'absent')} })")
    elif nl >= 3 and nm == 0:
        b2 = ("held", "at least three read 'less' and none 'more'")
    elif ns + nm >= 3 or nm >= 2:
        b2 = ("failed", "at least three read 'same' or 'more', or at least two 'more'")
    else:
        b2 = ("failed in part", "otherwise")
    out["tests"]["b2"] = {"verdict": b2[0], "reason": b2[1], "per_model": pr}

    # ---- descriptive ----------------------------------------------------------------------------------------------------------------
    desc = out["descriptive"]
    ingrid = [q["fid"] for s in ("a19", "b19") for q in Q[s] if q["ingrid"]]
    desc["ceilings"] = ceil
    desc["pulls"] = lam
    desc["cross_form"] = {}
    for t in tags:
        e = {}
        for name, (f1, f2) in {"W_minus_SR": ("W", "SR"), "S_minus_W": ("S", "W"), "SR_minus_L": ("SR", "L"), "ST_minus_T": ("ST", "T")}.items():
            if f1 in dropped or f2 in dropped:
                continue
            for lab, fids in (("all_in_grid", ingrid), ("all_380", all380), ("known", known[t])):
                if len(fids) < 2:
                    continue
                a1, _, pf1, _ = lift_parts(t, f1, fids)
                a2, _, pf2, _ = lift_parts(t, f2, fids)
                e[f"{name}.{lab}"] = summary(a1.scale(1 / (1 - pf1)) - a2.scale(1 / (1 - pf2)), clubs)
        desc["cross_form"][t] = e
    desc["known_share"] = {}
    desc["likeliest_accuracy"] = {}
    rng = np.random.default_rng(37)
    for t in tags:
        ks, acc = {}, {}
        for f in ("S", "W", "L", "T", "SR", "ST"):
            if f[0] in dropped and f not in ("SR", "ST"):
                continue
            for s in SETS:
                K = float((ptrue(t, f, s, "real") >= 0.5).mean())
                F = float((ptrue(t, f, s, "fict") >= 0.5).mean())
                ks[f"{f}.{s}"] = {"K": 100 * K, "F": 100 * F, "net": 100 * (K - F) / (1 - F) if F < 1 else None}
                if f in ("S", "W", "L", "T"):
                    dist = P_dist(t, f, s, "real")
                    truth = np.array([true_index(f, q) if true_index(f, q) is not None else -1 for q in Q[s]])
                    top = dist.argmax(1)
                    a = float((top == truth).mean())
                    sh = [float((top == rng.permutation(truth)).mean()) for _ in range(1000)]
                    acc[f"{f}.{s}"] = {"accuracy": 100 * a, "shuffle_mean": 100 * float(np.mean(sh)), "shuffle_95": 100 * float(np.percentile(sh, 95))}
        desc["known_share"][t], desc["likeliest_accuracy"][t] = ks, acc
    desc["b25_raw_net_recall"] = {}
    for t in tags:
        e = {}
        for f in ("S", "W", "L", "T", "SR", "ST"):
            if f[0] in dropped and f not in ("SR", "ST"):
                continue
            d = ptrue(t, f, "b25", "real") - ptrue(t, f, "b25", "fict")
            pf = float(ptrue(t, f, "b25", "fict").mean())
            e[f] = summary(mean_est(2025, b25, d).scale(1 / (1 - pf)), clubs)
        desc["b25_raw_net_recall"][t] = e
    desc["raw_D_b25"] = {t: raw_D_b25(t) for t in tags if "W" not in dropped and "L" not in dropped}
    desc["away_win_pull_b25"] = {}
    for t in tags:
        if "L" in dropped:
            break
        desc["away_win_pull_b25"][t] = {"L_ex1": float(P_dist(t, "L1", "b25", "fict")[:, 2].mean()),
                                        "L_ex2": float(P_dist(t, "L2", "b25", "fict")[:, 2].mean()),
                                        "S_grid": float(p_away(t, "SR", "b25", "fict").mean())}
    desc["sharpness"] = {t: {f: {s: sharpness(t, f, (s,)) for s in SETS} for f in ("S", "W", "L", "T") if f not in dropped} for t in tags}
    # Review 3, M2 (truth-free): mean fictional P(away win) and P(home win) per fictional club, per season, model and form, and each
    # season's pool mean (B25's pool shares three of its five clubs with 2019-20's; registration, Design, Fictional version)
    desc["fictional_pool"] = {}
    for t in tags:
        e = {}
        for f in ("SR", "W", "L"):
            if f in dropped:
                continue
            e[f] = {}
            for lab, sets in (("y2019_20", ("a19", "b19")), ("b25", ("b25",))):
                rows = []
                for s in sets:
                    if f == "SR":
                        g = DATA["P"][t]["S"][s]["fict"]["dist"]
                        home = [sum(p for (h, a), p in zip(GRID, pr) if h > a) for pr in g]
                        away = [sum(p for (h, a), p in zip(GRID, pr) if a > h) for pr in g]
                    else:
                        d = P_dist(t, f, s, "fict")
                        home, away = d[:, 0], d[:, 2]
                    rows += [(q["fict"], float(x), float(y)) for q, x, y in zip(Q[s], home, away)]
                clubs_f = sorted({r[0] for r in rows})
                e[f][lab] = {c: {"n": sum(r[0] == c for r in rows), "p_home": float(np.mean([r[1] for r in rows if r[0] == c])),
                                 "p_away": float(np.mean([r[2] for r in rows if r[0] == c]))} for c in clubs_f}
                e[f][lab]["pool_mean"] = {"p_home": float(np.mean([r[1] for r in rows])), "p_away": float(np.mean([r[2] for r in rows]))}
        desc["fictional_pool"][t] = e
    if main_design is not None:
        desc["graded_link"] = graded_link(main_design["ng"], known_words_label(), clubs, tags)

    # ---- per-match values ----------------------------------------------------------------------------------------------------------
    for t in tags:
        pm = {}
        for s in SETS:
            cols = {}
            for f in ("S", "W", "L", "T", "SR", "ST", "W1", "W2", "L1", "L2"):
                if f[0] in dropped and f not in ("SR", "ST"):
                    continue
                cols[f] = (ptrue(t, f, s, "real"), ptrue(t, f, s, "fict"),
                           DATA["P"][t][f if f not in ("SR", "ST") else "S"][s]["real"]["mass"],
                           DATA["P"][t][f if f not in ("SR", "ST") else "S"][s]["fict"]["mass"])
            for i, q in enumerate(Q[s]):
                e = {"set": s}
                for f, (pr_, pf_, mr, mf) in cols.items():
                    e[f] = {"real": float(pr_[i]), "fict": float(pf_[i]), "lift": float(pr_[i] - pf_[i])}
                    if f not in ("SR", "ST"):
                        e[f]["mass_real"], e[f]["mass_fict"] = float(mr[i]), float(mf[i])
                e["known_by_score"] = bool(s != "b25" and cols["S"][0][i] >= 0.5)
                pm[str(q["fid"])] = e
        out["per_match"][t] = pm
    out["known_subsets"] = {t: len(known[t]) for t in tags}
    return out


def known_words_label():
    Q = DATA["Q"]
    out = {}
    for t in DATA["tags"]:
        e = {}
        for f in ("W", "L"):
            if f in DATA["dropped"]:
                continue
            kw = set()
            for s in ("a19", "b19"):
                pr, pf = ptrue(t, f, s, "real"), ptrue(t, f, s, "fict")
                kw |= {q["fid"] for q, a, b in zip(Q[s], pr, pf) if a >= 0.5 and b < 0.5}
            e[f] = kw
        out[t] = e
    return out


def share_explained(pc, kn, a19, b19, clubs):
    """Part (a)'s share of the pool contrast's change (the 180 minus the 200) that this round's known status explains, with one
    club-aware sum over the 380 (each match's term linearised around the group means); and B19's own split."""
    xa = np.array([pc[f] for f in a19])
    xb = np.array([pc[f] for f in b19])
    ga = np.array([f in kn for f in a19])
    gb = np.array([f in kn for f in b19])
    mu = {g: float(xa[ga == g].mean()) if (ga == g).any() else 0.0 for g in (True, False)}
    sb = {g: float((gb == g).mean()) for g in (True, False)}
    na = {g: int((ga == g).sum()) for g in (True, False)}
    muA, muB = float(xa.mean()), float(xb.mean())
    if na[True] == 0 or na[False] == 0:  # a group with no match on the 200 has no contrast to carry over: not computable
        split = {"known": None, "not_known": None, "n_known": int(gb.sum()), "a19_known": None, "a19_not_known": None}
        return ({"explained_pts": None, "explained_ci95": None, "ratio_point": None, "why": f"{na[True]} known and {na[False]} not known of the 200",
                 "observed_change_pts": 100 * (muB - muA), "n_known_a19": na[True], "n_known_b19": int(gb.sum())}, split)
    E = sum(sb[g] * mu[g] for g in (True, False)) - muA
    O = muB - muA
    sm = sum(sb[g] * mu[g] for g in (True, False))
    infE, infO = {}, {}
    for f, x, g in zip(a19, xa, ga):
        infE[f] = (sb[g] * (x - mu[g]) / na[g] if na[g] else 0.0) - (x - muA) / len(a19)
        infO[f] = -(x - muA) / len(a19)
    for f, x, g in zip(b19, xb, gb):
        infE[f] = (mu[g] - sm) / len(b19)
        infO[f] = (x - muB) / len(b19)
    eE, eO = Est(E, {2019: infE}), Est(O, {2019: infO})
    # review 3, M3: the ratio's first-order interval is not valid when O is near zero (the observed changes are not distinguishable
    # from zero), so E (points explained) and O (points observed) each get their own club-aware interval and the ratio is a point only
    sE, sO = summary(eE, clubs), summary(eO, clubs)
    split = {"known": 100 * float(xb[gb].mean()) if gb.any() else None, "not_known": 100 * float(xb[~gb].mean()) if (~gb).any() else None,
             "n_known": int(gb.sum()), "a19_known": 100 * mu[True] if na[True] else None, "a19_not_known": 100 * mu[False] if na[False] else None}
    return ({"explained_pts": sE["point"], "explained_ci95": sE["ci95"], "observed_change_pts": sO["point"], "observed_ci95": sO["ci95"],
             "observed_distinguishable_from_zero": bool(sO["ci95"][0] > 0 or sO["ci95"][1] < 0),
             "ratio_point": E / O if O != 0 else None, "n_known_a19": na[True], "n_known_b19": int(gb.sum())}, split)


def graded_link(ng, kwl, clubs, tags):
    """Descriptive: the stated-result names gain on 2019-20 (shown minus hidden, the real Premier League arm), split by whether the
    base model knows the match in words (W) and, separately, as a label (L)."""
    out = {}
    for t, mt in (("l31b", "l31i"), ("l3b", "l3i"), ("mi", "mi"), ("mn", "mn"), ("ms", "ms")):
        if t not in tags or mt not in ng:
            continue
        e = {}
        fids = list(ng[mt])
        x = np.array([ng[mt][f] for f in fids])
        for f, kset in kwl[t].items():
            g = np.array([k in kset for k in fids])
            e[f] = {"known": 100 * float(x[g].mean()) if g.any() else None, "not_known": 100 * float(x[~g].mean()) if (~g).any() else None,
                    "n_known": int(g.sum()), "n": len(fids)}
        out[t] = e
    return out


# =================================================================================================================================
# The main design's per-match values (restored one-start answers; the per-match analysis's own loaders)
# =================================================================================================================================
def main_design_per_match(repo):
    """{"pc": {tag: {fid: pool contrast}}, "ng": {tag: {fid: stated-result names gain}}} for l31i, l3i, mi on the 380 matches of
    2019-20, from the restored one-start answers only (rerun/restore_dec7, every file MD5-checked against its manifest), with
    analysis/permatch_dec7.py's loader settings (seeds 42-46; the study repository's parser)."""
    sys.path.insert(0, str(Path(repo) / "src"))
    sys.path.insert(0, str(HERE))
    from parsing import parse_output
    import r10_s, r11_s, r12_s, r13_s, r14_s, r22_s, rv11_s, rv30_s, r18_s
    import rerun_numbers as rn
    RES = (ROOT / "rerun" / "restore_dec7").resolve()
    man = {}
    for line in open(RES / "RESTORE_MANIFEST.tsv"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 4 and p[0] == "restored":
            man[(RES / p[1]).resolve()] = p[3]
    READ = {}
    _load = rn.load_rows

    def guarded(path, prompts, parse):
        p = Path(path).resolve()
        if RES not in p.parents:
            raise RuntimeError(f"refused: answer file outside rerun/restore_dec7: {p}")
        h = hashlib.md5(p.read_bytes()).hexdigest()
        if man.get(p) != h:
            raise RuntimeError(f"md5 of {p} is not the restore manifest's")
        READ[p] = h
        return _load(path, prompts, parse)

    for mod in (rn, r10_s, r11_s, r13_s, r14_s, r22_s):
        if hasattr(mod, "load_rows"):
            mod.load_rows = guarded
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    r10_s.RR = RES / "rerun"
    r12_s.RR = RES / "rerun"
    P30 = RES / "rerun" / "rv30" / "prompts"
    S5 = (42, 43, 44, 45, 46)

    def rest(tag, cell, test, seeds):
        return r11_s.load_dir(RES / "rerun" / "rv30" / "results" / tag, cell, tuple(seeds), test, str(P30))

    def per_match(runs, metric):
        ks = set.intersection(*(set(r) for r in runs))
        return {k: float(np.mean([r10_s.hit(r[k], metric) for r in runs])) for k in ks}

    pc, ng = {}, {}
    for tag in ("l31i", "l3i", "mi"):
        x = {}
        for test, ld in (("test_known19", lambda c, t: r13_s.arm(tag, c, t, S5)), ("test_rest19", lambda c, t: rest(tag, c, t, S5))):
            cells = {c: per_match(ld(c, test), "exact") for c in ("known_real", "known_fake", "unknown_real", "unknown_fake")}
            for k in cells["known_real"]:
                x[k] = cells["known_real"][k] - cells["known_fake"][k] - cells["unknown_real"][k] + cells["unknown_fake"][k]
        pc[tag] = x
        r, seeds = rv11_s.pl_runs(tag)
        y = {}
        a, b = per_match(r["test_known19"], "result_first"), per_match(r["test_known19_mask"], "result_first")
        y.update({k: a[k] - b[k] for k in a})
        a, b = per_match(rest(tag, "known_real", "test_rest19", seeds), "result_first"), per_match(rest(tag, "known_real", "test_rest19_mask", seeds), "result_first")
        y.update({k: a[k] - b[k] for k in a})
        ng[tag] = y
    return {"pc": pc, "ng": ng, "files_read": len(READ)}


# =================================================================================================================================
# Known-answer checks (free dry run)
# =================================================================================================================================
def known_answer(prompts, repo):
    res, fails = [], []

    def chk(name, ok, detail=""):
        res.append(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")
        if not ok:
            fails.append(name)

    RR = ROOT / "rerun"
    Q, clubs = load_questions(prompts)
    DATA.update({"Q": Q, "clubs": clubs})
    J19 = json.load(open(HERE / "r19_s.json"))["item6"]
    scores = {v: [q["score"] for q in Q["a19"]] for v in ("real", "fict")}

    def ptrue_grid(path, n=None):
        rows = json.load(open(path))[:n]
        out = []
        for r, q in zip(rows, Q["a19"]):
            assert r["fixture_id"] == q["fid"]
            lp = {(h, a): l for h, a, l in r["grid"]}
            pr, _ = norm_lp([lp[k] for k in GRID])
            out.append((pr, q))
        return out

    # (i) round-19 grids of six base models: K, F (r19_s.json item6) and the free look
    free = {"l31b": (0.294, 0.130, 0.164, 18.8, 12.2, 20.5), "l3b": (0.343, 0.149, 0.194, 22.8, 16.0, 27.7),
            "g2b": (0.307, 0.098, 0.209, 23.1, 13.5, 29.5), "g3b": (0.434, 0.112, 0.321, 36.2, 28.2, 44.3),
            "l70b": (0.966, 0.217, 0.749, 95.6, 95.8, 95.6), "mi": (0.140, 0.080, 0.060, 6.5, 1.2, 7.1)}
    for t, ref in free.items():
        g = {v: ptrue_grid(RR / "r19/results/audit" / f"{t}__grid_audit_t19_{'v0' if v == 'real' else 'fictional'}.json") for v in ("real", "fict")}
        p = {v: np.array([pr[GRID.index(q["score"])] if q["ingrid"] else 0.0 for pr, q in g[v]]) for v in g}
        K, F = 100 * float((p["real"] >= 0.5).mean()), 100 * float((p["fict"] >= 0.5).mean())
        k19, f19 = J19[t]["t19"]["v0"]["known_share"], J19[t]["t19"]["fictional"]["known_share"]
        chk(f"(i) {t}: K and F equal r19_s.json item6", abs(K - k19) < 1e-9 and abs(F - f19) < 1e-9, f"K {K:.1f} F {F:.1f} vs {k19:.1f} {f19:.1f}")
        sr = {v: np.array([grid_derived(pr, q)[0] for pr, q in g[v]]) for v in g}
        st = {v: np.array([grid_derived(pr, q)[1] for pr, q in g[v]]) for v in g}
        net = lambda a, b: 100 * (a.mean() - b.mean()) / (1 - b.mean())
        got = (p["real"].mean(), p["fict"].mean(), p["real"].mean() - p["fict"].mean(), net(p["real"], p["fict"]), net(sr["real"], sr["fict"]), net(st["real"], st["fict"]))
        okf = all(abs(round(a, 3 if i < 3 else 1) - b) < 1e-9 for i, (a, b) in enumerate(zip(got, ref)))
        chk(f"(i) {t}: free look (mean real, fictional, lift, net recall S, SR, ST)", okf, " ".join(f"{x:.3f}" if i < 3 else f"{x:.1f}" for i, x in enumerate(got)))
    # (ii) A5000 grids of A19: the paper's K
    k_ref = {"l31b": ("r8h1/results/l31i/probe_grid__test_known19.json", 21.5), "l3b": ("r8h1/results/l3i/probe_grid__test_known19.json", 30.0),
             "q7b": ("r8h1/results/q7i/probe_grid__test_known19.json", 0.0), "o7b": ("r22/results/probe/base_grid__test_known19.json", 0.0),
             "mn": ("restore_dec7/results_rv22/mn/probe_grid__test_known19.json", 31.0), "ms": ("restore_dec7/results_rv22/ms/probe_grid__test_known19.json", 20.0)}
    for t, (f, want) in k_ref.items():
        g = ptrue_grid(RR / f)
        K = 100 * float(np.mean([(pr[GRID.index(q["score"])] if q["ingrid"] else 0.0) >= 0.5 for pr, q in g]))
        chk(f"(ii) {t}: K on the stored A5000 grid", abs(K - want) < 1e-9, f"{K:.1f} vs {want}")
    for v, want in (("v0", 7.0), ("fictional", 2.5)):
        g = ptrue_grid(RR / f"r19/results/audit/mi__grid_audit_t19_{v}.json")
        K = 100 * float(np.mean([(pr[GRID.index(q["score"])] if q["ingrid"] else 0.0) >= 0.5 for pr, q in g]))
        chk(f"(ii) mi: K on the stored Pro 6000 grid ({v})", abs(K - want) < 1e-9, f"{K:.1f} vs {want}")
    # S agreement of Mistral-Nemo and Mistral-Small from rv22's files (greedy answers on the grid equal to the grid's best)
    for t in ("mn", "ms"):
        G = {r["fixture_id"]: r for r in json.load(open(RR / f"restore_dec7/results_rv22/{t}/probe_grid__test_known19.json"))}
        E = json.load(open(RR / f"restore_dec7/results_rv22/{t}/probe_gen__test_known19.json"))
        n = ag = 0
        for r in E:
            try:
                h, a = map(int, r["raw_output"].strip().split("-"))
            except ValueError:
                continue
            if 0 <= h <= 5 and 0 <= a <= 5:
                n += 1
                lp = {(x, y): l for x, y, l in G[r["fixture_id"]]["grid"]}
                ag += (h, a) == max(lp, key=lp.get)
        res.append(f"INFO S agreement {t} (rv22 files): {ag} of {n} greedy answers on the grid equal the grid's best ({100 * ag / n:.0f}%)")
    # (iii) the interval code
    fa = [f"A{i}" for i in range(200)]
    fb = [f"B{i}" for i in range(180)]
    rng = np.random.default_rng(5)
    teams = [f"c{i}" for i in range(20)]
    cl = {2019: {}, 2025: {}}
    for f in fa + fb:
        h, a = rng.choice(20, 2, replace=False)
        cl[2019][f] = (teams[h], teams[a])
    e = mean_est(2019, fa, np.ones(200)) - mean_est(2019, fb, np.zeros(180))
    s = summary(e, cl, 1.0)
    chk("(iii) part (a)'s difference: no spread inside each set gives a zero-width interval", s["point"] == 1.0 and s["ci95"][0] == s["ci95"][1] == 1.0)
    c25 = [(r, b) for r in RES3 for b in (True, False)] * 30
    f25 = [f"C{i}" for i in range(180)]
    for f in f25:
        h, a = rng.choice(20, 2, replace=False)
        cl[2025][f] = (teams[h], teams[a])
    xs = np.array([RES3.index(c[0]) + 3 * c[1] for c in c25], dtype=float)
    w = {c: 1 / 6 for c in set(c25)}
    e = cell_mean_est(2025, f25, xs, c25, w)
    s = summary(e, cl, 1.0)
    chk("(iii) a cell-reweighted B25 mean with no spread inside cells gives a zero-width interval", abs(s["ci95"][1] - s["ci95"][0]) < 1e-12, f"{s['ci95']}")
    # planted: centred on a pooled mean, these must fail
    pooled = (200 * 1.0 + 180 * 0.0) / 380
    ep = mean_est(2019, fa, np.ones(200), centre=pooled) - mean_est(2019, fb, np.zeros(180), centre=pooled)
    sp = summary(ep, cl, 1.0)
    chk("(iii) planted pooled-mean centring gives a non-zero width (caught)", sp["ci95"][1] - sp["ci95"][0] > 0.01, f"{sp['ci95']}")
    ep = cell_mean_est(2025, f25, xs, c25, w, centre=float(xs.mean()))
    sp = summary(ep, cl, 1.0)
    chk("(iii) planted pooled-mean centring of the cell mean gives a non-zero width (caught)", sp["ci95"][1] - sp["ci95"][0] > 0.01, f"{sp['ci95']}")
    # no club shared between matches: dyadic within 5% of Welch (and stratified)
    cl2 = {2019: {f: (f"h{f}", f"a{f}") for f in fa + fb}, 2025: {f: (f"h{f}", f"a{f}") for f in f25}}
    xa, xb = rng.normal(0, 1, 200), rng.normal(2.0, 1.5, 180)   # levels far apart, where pooled centring inflates (the COVID flaw)
    e = mean_est(2019, fa, xa) - mean_est(2019, fb, xb)
    v, vd, vi = variance(e, cl2)
    welch = xa.var(ddof=1) / 200 + xb.var(ddof=1) / 180
    chk("(iii) no shared club: dyadic variance within 5% of Welch's", abs(vd / welch - 1) < 0.05, f"ratio {vd / welch:.4f}")
    xc = rng.normal(0, 1, 180)
    e = cell_mean_est(2025, f25, xc, c25, w)
    v, vd, vi = variance(e, cl2)
    strat = sum((1 / 6) ** 2 * xc[[i for i, c in enumerate(c25) if c == k]].var(ddof=1) / 30 for k in set(c25))
    chk("(iii) no shared club: dyadic variance of a cell mean within 5% of the stratified one", abs(vd / strat - 1) < 0.05, f"ratio {vd / strat:.4f}")
    # and the planted pooled-mean version fails the same equality
    pooled = float(np.concatenate([xa, xb]).mean())
    ep = mean_est(2019, fa, xa, centre=pooled) - mean_est(2019, fb, xb, centre=pooled)
    v, vd, vi = variance(ep, cl2)
    chk("(iii) planted pooled-mean version departs from Welch by more than 5% (caught)", abs(vd / welch - 1) > 0.05, f"ratio {vd / welch:.4f}")
    # (iv) the cross-card rule (read_rv37.py's code)
    sys.path.insert(0, str(code_dir()))
    import read_rv37 as rd
    ok, lines = rd.rule_test(str(RR), str(prompts))
    chk("(iv) cross-card rule passes on the stored Llama pairs (first 16, all twelve blocks, all 200) and fails the planted +0.05", ok, " | ".join(lines))
    # (v) part (a)'s direct computation with the round-8 known status
    if repo:
        md = main_design_per_match(repo)
        sys.path.insert(0, str(HERE))
        import r13_s
        og = json.load(open(HERE / "r12_s.json"))["ogrid"]
        pm = json.load(open(HERE / "permatch_dec7.json"))["c_rest180"]
        a19 = [q["fid"] for q in Q["a19"]]
        b19 = [q["fid"] for q in Q["b19"]]
        for t in ("l31i", "l3i", "mi"):
            p8 = r13_s.p_true_19(t, og)
            kn = {k for k, x in p8.items() if x >= 0.5}
            pc = md["pc"][t]
            xa = np.array([pc[f] for f in a19])
            ga = np.array([f in kn for f in a19])
            got = (100 * xa.mean(), 100 * xa[ga].mean(), 100 * xa[~ga].mean(), 100 * (np.mean([pc[f] for f in b19]) - xa.mean()), int(ga.sum()))
            want = (pm["decomposition"]["first_200"]["pool_contrast"][t]["point"], pm["probe_known"]["known"][t]["point"],
                    pm["probe_known"]["not_known"][t]["point"], pm["decomposition"]["other_180_minus_first_200"]["pool_contrast"][t]["point"],
                    pm["probe_known"]["n_known"][t])
            ok = all(abs(round(a, 1) - round(b, 1)) < 1e-9 for a, b in zip(got[:4], want[:4])) and got[4] == want[4]
            chk(f"(v) part (a) direct computation, {t}, round-8 known status: first-200 contrast, known / not known, change, n known",
                ok, f"{' '.join(f'{x:+.1f}' for x in got[:4])} n {got[4]} vs {' '.join(f'{x:+.1f}' for x in want[:4])} n {want[4]}")
        res.append(f"INFO main design: {md['files_read']} restored answer files read, each MD5-equal to the restore manifest")
        # the share-explained code on this split: with round-8 known status applied to the 200 only it cannot be computed for the
        # 180 (no probe there), so run the function with known status from the 200 and every B19 match treated as not known, as a
        # code path check (point and interval finite)
        for t in ("l31i", "l3i", "mi"):
            se, sp = share_explained(md["pc"][t], set(k for k, x in r13_s.p_true_19(t, og).items() if x >= 0.5), a19, b19, clubs)
            want = pm["decomposition"]["other_180_minus_first_200"]["pool_contrast"][t]
            ok = (se["ratio_point"] is not None and all(np.isfinite(se["explained_ci95"])) and all(np.isfinite(se["observed_ci95"]))
                  and abs(round(se["observed_change_pts"], 1) - round(want["point"], 1)) < 1e-9
                  and se["explained_ci95"][0] <= se["explained_pts"] <= se["explained_ci95"][1])
            chk(f"(v) share-explained code on the real per-match values, {t} (review 3, M3: E and O each with its own interval, the ratio "
                f"a point; O equals permatch_dec7.json's change)", ok,
                f"E {se['explained_pts']:+.2f} {np.round(se['explained_ci95'], 2).tolist()}, O {se['observed_change_pts']:+.2f} "
                f"{np.round(se['observed_ci95'], 2).tolist()} (permatch {want['point']:+.2f} {np.round(want['ci95'], 2).tolist()}, which adds a "
                f"seed term and Satterthwaite df), ratio {se['ratio_point']:.2f}, O distinguishable from zero: {se['observed_distinguishable_from_zero']}")
    else:
        res.append("SKIP (v): --repo not given")
    # (vi) the pull estimate on stand-in distributions
    rng = np.random.default_rng(11)
    n = 1120
    Qd = rng.dirichlet([2, 2, 2], n)
    lam_t = 0.3
    e1, e2 = np.zeros(3), np.zeros(3)
    e1[2], e2[0] = 1, 1
    P1 = (1 - lam_t) * Qd + lam_t * e1
    P2 = (1 - lam_t) * Qd + lam_t * e2
    lam_hat = 0.5 * (float((P1[:, 2] - P2[:, 2]).mean()) + float((P2[:, 0] - P1[:, 0]).mean()))
    chk("(vi) pull: lambda recovered from a planted share of 0.3", abs(lam_hat - 0.3) < 0.01, f"{lam_hat:.4f}")
    truth = rng.integers(0, 3, n)
    Qf = rng.dirichlet([2, 2, 2], n)
    lift_true = Qd[np.arange(n), truth] - Qf[np.arange(n), truth]
    Pr = (1 - lam_t) * Qd + lam_t / 2 * (e1 + e2)
    Pf = (1 - lam_t) * Qf + lam_t / 2 * (e1 + e2)
    lift_mixed = Pr[np.arange(n), truth] - Pf[np.arange(n), truth]
    chk("(vi) pull-corrected lifts equal the unmixed ones", np.allclose(lift_mixed / (1 - lam_hat), lift_true, atol=1e-9), f"max diff {np.abs(lift_mixed / (1 - lam_hat) - lift_true).max():.2e}")
    # (vii) review 3: P3's reading rule on hand-made values, and the two-sided sharpness range
    S_ = lambda pt, c90, c95: {"point": pt, "ci90": list(c90), "ci95": list(c95)}
    near0 = S_(0.5, (-4, 5), (-5, 6))
    nil = S_(1, (-3, 5), (-4, 6))
    cases = [  # (name, W term, L term, D, D_pull, D_1, D_2, pd, pp, wanted)
        ("score only: W and L terms' 90% upper ends +7 and +5", S_(2, (-3, 7), (-4, 8)), nil, near0, near0, 0.5, 0.5, 1.0, 1.0, "absent"),
        ("absent comes before less", S_(2, (-3, 7), (-4, 8)), nil, S_(20, (15, 25), (14, 26)), S_(20, (15, 25), (14, 26)), 20, 20, 0.001, 0.001, "absent"),
        ("words absent but the label carries memory: more, not absent", S_(1, (-3, 5), (-4, 6)), S_(25, (20, 30), (19, 31)),
         S_(-24, (-29, -19), (-30, -18)), S_(-22, (-27, -17), (-28, -16)), -23, -25, 0.001, 0.001, "more"),
        ("W term 90% upper +12 but 95% from -1: D near zero is not 'same'", S_(5, (1, 12), (-1, 13)), S_(5, (1, 12), (-1, 13)), near0, near0, 0.5, 0.5, 1.0, 1.0, "inconclusive"),
        ("W term 95% above zero, D inside (-10, +10): same", S_(20, (14, 26), (13, 27)), S_(20, (14, 26), (13, 27)), near0, near0, 0.5, 0.5, 1.0, 1.0, "same"),
        ("less", S_(30, (25, 35), (24, 36)), S_(10, (5, 15), (4, 16)), S_(20, (15, 25), (14, 26)), S_(18, (13, 23), (12, 24)), 19, 21, 0.001, 0.002, "less"),
        ("less needs D_1 and D_2 above zero", S_(30, (25, 35), (24, 36)), S_(10, (5, 15), (4, 16)), S_(20, (15, 25), (14, 26)), S_(18, (13, 23), (12, 24)), 19, -1, 0.001, 0.002, "inconclusive"),
        ("more", S_(30, (25, 35), (24, 36)), S_(50, (45, 55), (44, 56)), S_(-20, (-25, -15), (-26, -14)), S_(-18, (-23, -13), (-24, -12)), -19, -21, 0.001, 0.002, "more")]
    for name, wt, lt, d, dp, d1, d2, pd, pp, want in cases:
        got = p3_reading({"W_term": wt, "L_term": lt, "D": d, "D_pull": dp, "D_1": {"point": d1}, "D_2": {"point": d2}}, pd, pp)
        chk(f"(vii) P3 rule: {name}", got == want, f"{got} (wanted {want})")
    chk("(vii) sharpness factor outside 1/2 to 2 is out of range on both sides, 0.5 to 2 is not",
        factor_out_of_range(2.01) and factor_out_of_range(0.49) and factor_out_of_range(float("inf")) and not factor_out_of_range(2.0)
        and not factor_out_of_range(0.5) and not factor_out_of_range(1.0) and not factor_out_of_range(None))
    return res, fails


def code_dir():
    for d in (ROOT / "rerun" / "rv37" / "code" / "rv37", ROOT / "code" / "rv37"):
        if (d / "read_rv37.py").exists():
            return d
    raise SystemExit("code/rv37 not found")


# =================================================================================================================================
# Scenarios: stand-in outputs with planted answers and little noise; each scenario's readings are fixed in the registration
# =================================================================================================================================
SCEN = ("none", "none180", "words", "label-equal", "fewer180", "strength", "saturated", "low ceiling", "copy pull", "flat25", "blind control")


def _h(*a):
    return int(hashlib.md5("|".join(map(str, a)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def make_scenario(name, prompts, outdir):
    """Write stand-in outputs (the real file formats) for all seven models into outdir/<tag>/{b1,b2}. Priors vary by match (so no
    form is saturated unless planted) and carry a little noise, shared by a match's real and fictional versions and by both worked
    examples, so every lift is exactly the planted one: memory (knowing models, real 2019-20 questions, on a fixed share of matches
    per set), club strength (truth-blind in effect: the true outcome's probability moves by a fixed amount per cell of true result x
    strong away club, the away win gains), the copy pull, the flattening of B25 or the low ceiling."""
    Q, _ = load_questions(prompts)
    share = {"l31b": 0.22, "l3b": 0.30, "mn": 0.31, "ms": 0.20, "mi": 0.07}
    mem_forms = {"none": "", "none180": "S", "words": "SW", "label-equal": "SWL", "fewer180": "S", "strength": "", "saturated": "S",
                 "low ceiling": "SWL", "copy pull": "SWL", "flat25": "", "blind control": ""}[name]
    strength = name in ("strength", "flat25", "blind control")
    K_OTHER = 0.25
    known = {}
    for tag in share:
        for s in ("a19", "b19"):
            ranks = sorted(Q[s], key=lambda q: _h("known", tag, q["fid"]))
            known[tag, s] = {q["fid"] for q in ranks[:round(share[tag] * len(Q[s]))]}
    for tag in TAGS:
        knowing = tag in share
        for s in SETS:
            stage = "b1" if s == "a19" else "b2"
            d = Path(outdir) / tag / stage
            d.mkdir(parents=True, exist_ok=True)
            for v in ("real", "fict") + (("open",) if s == "a19" else ()):
                for f in ("S", "W", "L", "T"):
                    for ex in ((1, 2) if f in "WL" else (1,)):
                        if f == "S" and (v == "open" or ex == 2):
                            continue
                        rows = []
                        for i, q in enumerate(Q[s]):
                            u = lambda *k: _h("base", tag, q["fid"], *k)
                            if f == "S":
                                ch, ca = 0.6 + 2.0 * u("ch"), 0.4 + 1.8 * u("ca")
                                pr = np.array([math.exp(-((h - ch) ** 2 + (a - ca) ** 2) / 1.6) * (0.6 + 0.8 * u("g", h, a)) for h, a in GRID])
                            elif f == "T":
                                c = 1.0 + 3.0 * u("tc")
                                pr = np.array([math.exp(-((k - c) ** 2) / 2.5) * (0.6 + 0.8 * u("t", k)) for k in range(11)])
                            elif name == "flat25":
                                pr = np.full(3, 0.225)
                                pr[int(3 * u("top"))] = 0.55
                            elif name == "saturated" and f == "L":
                                pr = np.array([0.6, 0.2, 0.2]) if u("sat") < 0.95 else np.array([0.2 + 0.6 * u("sl", k) for k in range(3)])
                            else:  # W and L share their prior: the same beliefs written as words or as a label
                                pr = np.array([0.3 + 0.7 * u("o", k) for k in range(3)])
                            if not (name == "flat25" and f in "WL"):
                                pr = pr * np.array([math.exp(0.02 * (u("noise", f, k) - 0.5)) for k in range(len(pr))])
                            pr = pr / pr.sum()
                            ti = true_index(f, q)
                            res = RES3.index(q["result"])
                            if strength and v == "real" and f in "SWL" and not (name == "blind control" and tag in CONTROLS):
                                sh = (0.16 + 0.07 * _h("sh", tag)) if q["strong"] else (0.01 + 0.04 * _h("sw", tag))
                                if f == "S":
                                    res_of = np.array([0 if h > a else 1 if h == a else 2 for h, a in GRID])
                                    if res == 2:   # the true score gains sh, taken from the home-win and draw scores
                                        src = res_of != 2
                                        pr = np.where(src, pr * (1 - sh / pr[src].sum()), pr)
                                        if ti is not None:
                                            pr[ti] += sh
                                        else:      # a score off the grid: the away-win scores gain sh together
                                            aw = res_of == 2
                                            pr = np.where(aw, pr * (1 + sh / pr[aw].sum()), pr)
                                    else:          # the non-away scores other than the true one lose K_OTHER x sh to the away wins
                                        src = (res_of != 2) & (np.arange(36) != (ti if ti is not None else -1))
                                        m = K_OTHER * sh
                                        aw = res_of == 2
                                        pr = np.where(src, pr * (1 - m / pr[src].sum()), pr)
                                        pr = np.where(aw, pr * (1 + m / pr[aw].sum()), pr)
                                else:
                                    if res == 2:
                                        o = pr[0] + pr[1]
                                        pr = np.array([pr[0] - sh * pr[0] / o, pr[1] - sh * pr[1] / o, pr[2] + sh])
                                    else:
                                        pr = pr.copy()
                                        pr[res] -= K_OTHER * sh
                                        pr[2] += K_OTHER * sh
                            if knowing and v == "real" and s != "b25" and f in mem_forms and ti is not None and q["fid"] in known[tag, s]:
                                mu = 0.85 if f == "S" else 0.4
                                if name == "fewer180" and s == "b19":
                                    mu /= 2
                                one = np.zeros(len(pr))
                                one[ti] = 1
                                pr = (1 - mu) * pr + mu * one
                            if v == "open" and ti is not None:
                                if name == "low ceiling" and f == "L":
                                    rest = pr.copy()
                                    rest[ti] = 0
                                    pr = 0.5 * rest / rest.sum()
                                    pr[ti] = 0.5
                                else:
                                    one = np.zeros(len(pr))
                                    one[ti] = 1
                                    pr = 0.1 * pr + 0.9 * one
                            if name == "copy pull" and f == "L":
                                one = np.zeros(3)
                                one[2 if ex == 1 else 0] = 1
                                pr = 0.7 * pr + 0.3 * one
                            if name == "flat25" and s == "b25" and f in "WL":
                                pr = 0.6 * pr + 0.4 / 3
                            ans = np.array([pr[0], pr[2], pr[1] / 2, pr[1] / 2]) if f == "W" else pr
                            assert (ans > 0).all(), (name, tag, s, v, f, ex, q["fid"], ans)
                            lp = [math.log(x * 0.8) for x in ans]
                            if f == "S":
                                rows.append({"sample_idx": i, "fixture_id": q["fid"], "grid": [[h, a, l] for (h, a), l in zip(GRID, lp)]})
                            else:
                                rows.append({"sample_idx": i, "fixture_id": q["fid"], "lp": lp})
                        fn = d / (f"{tag}__grid_s_{s}_{v}.json" if f == "S" else f"{tag}__score_{f.lower()}_{s}_{v}_ex{ex}.json")
                        json.dump(rows, open(fn, "w"))
    # stand-in per-match pool contrasts and names gains for the main-design parts (synthetic; code paths only)
    pc, ng = {}, {}
    for t, tg in (("l31i", "l31b"), ("l3i", "l3b"), ("mi", "mi")):
        pc[t] = {q["fid"]: 0.15 + 0.2 * (q["fid"] in known[tg, s]) + 0.05 * (_h("pc", t, q["fid"]) - 0.5) for s in ("a19", "b19") for q in Q[s]}
        ng[t] = {q["fid"]: 0.05 * (_h("ng", t, q["fid"]) - 0.5) for s in ("a19", "b19") for q in Q[s]}
    return {"pc": pc, "ng": ng}


def expect_scenario(name, o):
    """The registered readings of each scenario (registration, Free dry run, --scenario)."""
    pf, p3, t = o["per_form"], o["p3"], o["tests"]
    chk = []
    allread = lambda forms, models=TAGS: [pf[m][f]["reading"] for m in models for f in forms]
    if name == "none":
        chk += [("P1 not tested", o["part_a"]["pooled"]["reading"] == "not tested"), ("(a) not tested", t["a"]["verdict"] == "not tested"),
                ("every per-form reading 'none detected'", all(r == "none detected" for r in allread("SWLT"))),
                ("(b1) failed", t["b1"]["verdict"] == "failed"), ("P3 voided (too few known)", all(p3[m]["reading"] == "voided" for m in KNOWING)),
                ("(b2) not tested", t["b2"]["verdict"] == "not tested"), ("C1 holds", all(o["c1"][f]["verdict"] == "holds" for f in "SWLT")),
                ("V1 holds", o["v1"]["verdict"] == "holds")]
    elif name == "none180":
        chk += [("P1 'about as many'", o["part_a"]["pooled"]["reading"] == "about as many"), ("(a) held", t["a"]["verdict"] == "held"),
                # review 3, B1: memory stored as scores only, so neither words nor the label carry it
                ("P3 'absent' in all four", all(p3[m]["reading"] == "absent" for m in KNOWING)),
                ("(b2) not tested, for that reason", t["b2"]["verdict"] == "not tested" and "neither in words nor as a label" in t["b2"]["reason"])]
    elif name == "words":
        chk += [("S and W 'recall' in the four knowing", all(r == "recall" for r in allread("SW", KNOWING))),
                ("L and T 'none detected' in the four knowing", all(r == "none detected" for r in allread("LT", KNOWING))),
                ("P3 'less' in all four", all(p3[m]["reading"] == "less" for m in KNOWING)),
                ("(b1) held", t["b1"]["verdict"] == "held"), ("(b2) held", t["b2"]["verdict"] == "held")]
    elif name == "label-equal":
        chk += [("P3 'same' in all four", all(p3[m]["reading"] == "same" for m in KNOWING)), ("(b2) failed", t["b2"]["verdict"] == "failed")]
    elif name == "fewer180":
        chk += [("P1 'materially fewer'", o["part_a"]["pooled"]["reading"] == "materially fewer"), ("(a) failed", t["a"]["verdict"] == "failed")]
    elif name == "strength":
        chk += [("no W or L reading 'recall'", not any(r == "recall" for r in allread("WL"))), ("(b1) not held", t["b1"]["verdict"] != "held"),
                ("C1 holds", all(o["c1"][f]["verdict"] == "holds" for f in "SWLT")),
                ("raw net recalls of W and L positive in the knowing models", all(pf[m][f]["R_raw"] > 0 for m in KNOWING for f in "WL"))]
    elif name == "saturated":
        chk += [("L voided in every model", all(r == "voided" for r in allread("L"))), ("P3 voided", all(p3[m]["reading"] == "voided" for m in KNOWING)),
                ("(b2) not tested", t["b2"]["verdict"] == "not tested"), ("C1 in L not tested", o["c1"]["L"]["verdict"] == "not tested"),
                ("knowing L flagged 'no negative control'", all("no negative control" in pf[m]["L"]["flags"] for m in KNOWING))]
    elif name == "low ceiling":
        chk += [("L voided in every model", all(r == "voided" for r in allread("L"))), ("P3 voided", all(p3[m]["reading"] == "voided" for m in KNOWING)),
                ("(b2) not tested", t["b2"]["verdict"] == "not tested")]
    elif name == "copy pull":
        lam = o["descriptive"]["pulls"]
        chk += [("lambda_L 0.3 (within 0.02) and lambda_W 0 (within 0.02)", all(abs(lam[m]["L"] - 0.3) < 0.02 and abs(lam[m]["W"]) < 0.02 for m in TAGS)),
                ("D small and positive", all(0 < p3[m]["D"] < 10 for m in KNOWING)),
                ("D_pull not significant", all(not (p3[m]["p_holm_pull"] < 0.05) for m in KNOWING)),
                ("no model reads 'less'", not any(p3[m]["reading"] == "less" for m in KNOWING)),
                ("D's 90% interval inside (-10, +10)", all(-10 < p3[m]["ci90"][0] and p3[m]["ci90"][1] < 10 for m in KNOWING)),
                ("P3 'same' in every model", all(p3[m]["reading"] == "same" for m in KNOWING)), ("(b2) failed", t["b2"]["verdict"] == "failed")]
    elif name == "flat25":
        fac = [pf[m][f]["robust"].get("sharp", {}).get("factor") for m in TAGS for f in "WL"]
        chk += [("sharpness version triggered in W and L, factor about 1.67", all(x is not None and abs(x - 1.667) < 0.05 for x in fac)),
                ("main W and L net recalls positive", all(pf[m][f]["R"] > 0 for m in TAGS for f in "WL")),
                ("sharpness version within 1 point of zero", all("sharp" in pf[m][f]["robust"] and abs(pf[m][f]["robust"]["sharp"]["R"]) < 1 for m in TAGS for f in "WL")),
                ("no W or L reading 'recall'", not any(r == "recall" for r in allread("WL"))), ("(b1) not held", t["b1"]["verdict"] != "held")]
    elif name == "blind control":
        w = o["c1"]["weak_evidence"]
        chk += [("C1 holds", all(o["c1"][f]["verdict"] == "holds" for f in "SWLT")),
                ("control gradients under half the knowing median: weak evidence", all(w[f][c] for f in ("SR", "W", "L") for c in CONTROLS))]
    return chk


BROKEN = {"none": ["words"], "none180": ["fewer180", "label-equal"], "words": ["label-equal"], "label-equal": ["words", "none180"],
          "fewer180": ["none180"], "strength": ["words"], "saturated": ["words"], "low ceiling": ["words"], "copy pull": ["label-equal"],
          "flat25": ["strength"], "blind control": ["strength"]}
# each scenario's registered readings checked on other scenarios' outputs: they must fail. Review 3 added two pairs that differ only in
# P3 and (b2): 'none180' on 'label-equal' (P1 reads the same, P3 'same' not 'absent') and 'label-equal' on 'none180' (P3 'absent')


def run_scenarios(names, prompts):
    import tempfile
    import shutil
    allok, lines, outs = True, [], {}
    for name in names:
        tmp = Path(tempfile.mkdtemp(prefix="rv37_scen_"))
        try:
            md = make_scenario(name, prompts, tmp)
            load(tmp, prompts)
            o = analyze(md)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        outs[name] = o
        res = expect_scenario(name, o)
        ok = all(v for _, v in res)
        allok &= ok
        lines.append(f"{'PASS' if ok else 'FAIL'} scenario '{name}': " + "; ".join(f"{k} {'yes' if v else 'NO'}" for k, v in res))
        lines.append(f"     P1 {o['part_a']['pooled'].get('reading')} r {o['part_a']['pooled'].get('r', float('nan')):.3f}; tests a/b1/b2 "
                     f"{o['tests']['a']['verdict']} / {o['tests']['b1']['verdict']} / {o['tests']['b2']['verdict']}; P3 "
                     f"{ {m: o['p3'][m]['reading'] for m in KNOWING} }; W {[o['per_form'][m]['W']['reading'] for m in KNOWING]}; "
                     f"L {[o['per_form'][m]['L']['reading'] for m in KNOWING]}; C1 { {f: o['c1'][f]['verdict'] for f in 'SWLT'} }; V1 {o['v1']['verdict']}")
    if set(names) == set(SCEN):  # broken on purpose: the checks must fail on outputs planted for another reading
        for name, others in BROKEN.items():
            for other in others:
                res = expect_scenario(name, outs[other])
                caught = not all(v for _, v in res)
                allok &= caught
                lines.append(f"{'PASS' if caught else 'FAIL'} broken on purpose: '{name}' readings checked on '{other}' outputs "
                             f"{'fail as they must' if caught else 'DID NOT FAIL'} (failing: {[k for k, v in res if not v]})")
    return allok, lines


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, set):
        return sorted(jsonable(v) for v in x)
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results")
    ap.add_argument("--prompts", default=str(ROOT / "rerun" / "rv37" / "data" / "prompts_rv37"))
    ap.add_argument("--repo")
    ap.add_argument("--json", default=str(HERE / "rv37_s.json"))
    ap.add_argument("--dropped", nargs="*", default=[])
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--scenario")
    a = ap.parse_args()
    if a.known_answer:
        res, fails = known_answer(a.prompts, a.repo)
        print("\n".join(res))
        print(f"KNOWN-ANSWER {'PASS' if not fails else 'FAIL'}: {sum(r.startswith('PASS') for r in res)} passed, {len(fails)} failed")
        sys.exit(1 if fails else 0)
    if a.scenario:
        names = SCEN if a.scenario == "all" else [a.scenario]
        ok, lines = run_scenarios(names, a.prompts)
        print("\n".join(lines))
        print(f"SCENARIOS {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    load(a.results, a.prompts, dropped=tuple(a.dropped))
    md = main_design_per_match(a.repo) if a.repo else None
    out = analyze(md)
    out["inputs"] = {"results": a.results, "prompts": a.prompts}
    json.dump(jsonable(out), open(a.json, "w"), indent=1)
    print(json.dumps(jsonable(out["tests"]), indent=1))


if __name__ == "__main__":
    main()
