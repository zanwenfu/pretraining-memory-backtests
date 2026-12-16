"""Round-18 S: CPU checks for blind review 8 (notes/review_blind8_oct31.md; items 11-16 of notes/to_fix.md), saved outputs only.

    python analysis/r18_s.py --repo <football-llm-scaling checkout> [--quick]

One key per item in analysis/r18_s.json:
  prompted    11  the net unlock of 5-shot prompting against the trained unlock, tested directly, for every model that has
                  both; the same with the plain names-shown-minus-hidden drop.
  remainder   11  gap = known-pool gain + net unlock + remainder, with an interval for the remainder and for the gain's share.
  clubs       12  the 27-test family, both known-pool families, the 2021-22 gaps, the headline unlocks and the 2,000-match
                  family, each with three intervals: match (matches and seeds resampled, the paper's), club_t (cluster-robust
                  by club with a t-based seed term, the main check) and club (clubs and seeds resampled, an upper bound).
                  Holm over each family under each.
  favourite   13  the no-effect comparisons with the favourite, the stated result of every model against the favourite, with
                  90% intervals, and which rows pass the +-5 rule.
  knowledge   14  known share (P(true) >= 0.5), mean P(true), greedy accuracy and false-positive rate, per model and pool.
  llama3      15  why Llama-3-8B's post-cutoff accuracy is low: what it writes, against the score marginals of its test.
  ledger      16  every job group and every analysis output: run, and read by the paper's macros or not.

Clubs: a match belongs to two clubs, so matches that share a club may be correlated. club_t uses the dyadic cluster-robust
variance of Aronow, Samii and Assenova (2015): the residual products of every pair of matches that share a club, times
G / (G - 1), floored at the independent-match variance. It adds a seed term with Satterthwaite degrees of freedom, which stops
three seeds from looking like many. club is the pigeonhole bootstrap of Owen (2007): each draw takes the clubs with replacement
and weights a match by (copies of its home club) x (copies of its away club). On sparse data that bootstrap triples the
independent-match variance by construction, so its intervals are about 1.7 times too wide even with no club effect. It is
reported only as an upper bound: a result that survives it is safe.
"""
from __future__ import annotations

import argparse
import functools
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import r10_s
import r13_s
import r13d_s
import r14_s
from r10_s import MODELS, NEW, OLD, fav_rows, market
from r11_s import matrix
from r13_s import arm, arm_seeds, grpo_runs, holm, icl_rows, nfl_runs, pair2_runs, pool24
from r14_s import NINE, SMALL, keys_of, paired
from rerun_numbers import RR

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
AVG = ("AvgCH", "AvgCD", "AvgCA")
B = 10_000
SIX = SMALL + ("l70i",)


# ---------------------------------------------------------------------------------------------------------------
# The bootstrap: terms on one or two tests, with matches or clubs and adapters resampled
# ---------------------------------------------------------------------------------------------------------------
def base(test):
    return test.replace("_mask", "")


@functools.lru_cache(maxsize=None)
def teams(test):
    """{match: (home, away)} for one test season."""
    t = base(test)
    if t == "test_known21":
        f = RR / "r11s" / "prompts" / "test_known21.jsonl"
    elif t in ("test_21", "test_25"):
        f = RR / "r9x" / "nfl" / "prompts" / f"{t}.jsonl"
    else:
        f = RR / "r7f2" / "prompts" / f"{t}.jsonl"
    out = {}
    for line in open(f):
        m = json.loads(line)["metadata"]
        if "home_team" in m:
            out[m["fixture_id"]] = (m["home_team"], m["away_team"])
        else:  # NFL ids read season_week_away_home
            _, _, a, h = m["fixture_id"].split("_")
            out[m["fixture_id"]] = (h, a)
    return out


def spec(terms, metric):
    """terms: (coefficient, adapter label, test, runs). Each test season keeps the matches every term on it shares."""
    by = defaultdict(list)
    for _, _, t, rs in terms:
        by[base(t)].extend(rs)
    keys = {b: keys_of(v) for b, v in by.items()}
    S = [(c, lab, base(t), matrix(rs, keys[base(t)], metric)) for c, lab, t, rs in terms]
    info = {}
    for b, ks in keys.items():
        tm = teams(b)
        clubs = sorted({x for k in ks for x in tm[k]})
        ix = {c: i for i, c in enumerate(clubs)}
        info[b] = (len(ks), np.array([ix[tm[k][0]] for k in ks]), np.array([ix[tm[k][1]] for k in ks]), len(clubs))
    return S, info


def weights(rng, info, cluster):
    w = {}
    for b, (n, h, a, nc) in info.items():
        if cluster == "match":
            w[b] = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        else:
            while True:
                c = rng.multinomial(nc, np.full(nc, 1 / nc)).astype(float)
                x = c[h] * c[a]
                if x.sum() > 0:
                    w[b] = x
                    break
    return w


def draws(S, info, cluster, seeds=True, n=B, seed=0):
    rng = np.random.default_rng(seed)
    labs = {lab: m.shape[0] for _, lab, _, m in S}
    fixed = [(c, lab, b, m, m.mean(0)) for c, lab, b, m in S]
    out = np.empty(n)
    for i in range(n):
        w = weights(rng, info, cluster)
        si = {lab: rng.integers(0, s, s) for lab, s in labs.items()} if seeds else None
        v = 0.0
        for c, lab, b, m, mean in fixed:
            mm = m[si[lab]].mean(0) if seeds and m.shape[0] > 1 else mean
            v += c * float((mm * w[b]).sum() / w[b].sum())
        out[i] = v
    return out


def summ(d, point):
    k = min(int((d <= 0).sum()), int((d >= 0).sum()))
    return {"ci95": [100 * float(x) for x in np.percentile(d, [2.5, 97.5])], "ci90": [100 * float(x) for x in np.percentile(d, [5, 95])],
            "p": min(1.0, 2 * (k + 1) / (len(d) + 1))}


def dyadic(S, info):
    """Variance of the seed-averaged contrast over matches: cluster-robust by club, and with matches independent."""
    v, iid = 0.0, 0.0
    for b, (n, h, a, nc) in info.items():
        d = sum(c * m.mean(0) for c, _, x, m in S if x == b)
        e = d - d.mean()
        shared = (h[:, None] == h[None, :]) | (h[:, None] == a[None, :]) | (a[:, None] == h[None, :]) | (a[:, None] == a[None, :])
        v += nc / (nc - 1) * float(e @ shared @ e) / n ** 2
        iid += float(e @ e) / (n * (n - 1))
    return v, iid


def t_based(S, info, point):
    """Club term from the dyadic variance; seed term from the per-adapter spread of each arm; Satterthwaite."""
    vd, iid = dyadic(S, info)
    a = [(max(vd, iid), min(x[3] for x in info.values()) - 1)]
    per = defaultdict(lambda: 0.0)
    for c, lab, _, m in S:
        per[lab] = per[lab] + c * m.mean(1)
    seed_sd = {}
    for lab, v in per.items():
        if np.size(v) > 1:
            a.append((float(np.var(v, ddof=1)) / np.size(v), np.size(v) - 1))
            seed_sd[lab] = 100 * float(np.std(v, ddof=1))
    var = sum(x for x, _ in a)
    if var == 0:  # every answer the same in every term (e.g. no exact NFL score in either arm): no spread, so no interval to compute
        return {"ci95": [100 * point, 100 * point], "ci90": [100 * point, 100 * point], "p": 1.0 if point == 0 else 0.0, "df": None, "se": 0.0,
                "se_club": 0.0, "se_seed": 0.0, "seed_sd": seed_sd, "club_over_independent_se": None, "no_variance": True}
    df = var ** 2 / sum(x ** 2 / d for x, d in a)
    se = math.sqrt(var)
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    return {"ci95": [100 * (point - t95 * se), 100 * (point + t95 * se)], "ci90": [100 * (point - t90 * se), 100 * (point + t90 * se)],
            "p": float(2 * stats.t.sf(abs(point) / se, df)), "df": df, "se": 100 * se,
            "se_club": 100 * math.sqrt(a[0][0]), "se_seed": 100 * math.sqrt(max(var - a[0][0], 0.0)), "seed_sd": seed_sd,
            "club_over_independent_se": math.sqrt(max(vd, 0.0) / iid) if iid else None}


QUICK = False


def ev(terms, metric="exact"):
    """The contrast under the paper's bootstrap, the club bootstrap and the club bootstrap with a t-based seed term."""
    n = 400 if QUICK else B
    S, info = spec(terms, metric)
    point = sum(c * m.mean() for c, _, _, m in S)
    e = {"point": 100 * float(point), "n": {b: x[0] for b, x in info.items()}, "n_clubs": {b: x[3] for b, x in info.items()},
         "match": summ(draws(S, info, "match", n=n), point), "club": summ(draws(S, info, "club", n=n), point),
         "club_t": t_based(S, info, point)}
    w = lambda k: e[k]["ci95"][1] - e[k]["ci95"][0]
    e["width_club_t_over_match"] = w("club_t") / w("match") if w("match") else None
    return e


def rj(family, form):
    """Holm over a family of contrasts under one interval form; the p of a row that is None is left out."""
    h = holm({k: v[form]["p"] for k, v in family.items()})
    return {"rows": h, "n": len(h), "reject": sorted(k for k, v in h.items() if v["reject"])}


def verdicts(family):
    out = {f: rj(family, f) for f in ("match", "club", "club_t")}
    m = set(out["match"]["reject"])
    for f in ("club", "club_t"):
        out[f]["lost"] = sorted(m - set(out[f]["reject"]))
        out[f]["gained"] = sorted(set(out[f]["reject"]) - m)
    return out


# ---------------------------------------------------------------------------------------------------------------
# 11. 5-shot against the trained unlock; the remainder
# ---------------------------------------------------------------------------------------------------------------
TESTS = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")


def trained_cell(tag):
    return f"{pool24(tag)}_real" if tag == "l70i" else "unknown_real"


def unlock_terms(lab, r, sign=1):
    """r: {test: runs}. Net unlock: (shown - hidden) on 2019-20 minus the same on 2025-26."""
    return [(sign, lab, "test_known19", r["test_known19"]), (-sign, lab, "test_known19_mask", r["test_known19_mask"]),
            (-sign, lab, "test_known25", r["test_known25"]), (sign, lab, "test_known25_mask", r["test_known25_mask"])]


def four(tag, cell):
    n19, m19, s = paired(tag, cell, "test_known19", "test_known19_mask")
    if not n19:
        return None
    n25, m25 = arm(tag, cell, "test_known25", s), arm(tag, cell, "test_known25_mask", s)
    return {"test_known19": n19, "test_known19_mask": m19, "test_known25": n25, "test_known25_mask": m25} if n25 and m25 else None


def prompted():
    out = {}
    for tag in NINE:
        icl = {t: icl_rows(tag, t) for t in TESTS}
        if not all(icl.values()):
            continue
        e = out[tag] = {}
        e["5_shot_net"] = ev(unlock_terms("icl", icl))
        e["5_shot_gross"] = ev(unlock_terms("icl", icl)[:2])
        for lab, cell in (("trained_reference", trained_cell(tag)), ("trained_known", "known_real")):
            r = four(tag, cell)
            if not r:
                continue
            e[f"{lab}_cell"] = cell
            e[f"{lab}_seeds"] = len(r["test_known19"])
            e[f"{lab}_net"] = ev(unlock_terms(cell, r))
            e[f"{lab}_minus_5_shot_net"] = ev(unlock_terms(cell, r) + unlock_terms("icl", icl, -1))
            e[f"{lab}_minus_5_shot_gross"] = ev((unlock_terms(cell, r) + unlock_terms("icl", icl, -1))[:2] + unlock_terms("icl", icl, -1)[:2])
    fam = {t: out[t]["trained_reference_minus_5_shot_net"] for t in SIX if "trained_reference_minus_5_shot_net" in out.get(t, {})}
    out["_holm_reference_net"] = verdicts(fam)
    only = []
    for t in SIX:
        e = out[t]
        if e["5_shot_net"]["match"]["ci95"][0] <= 0 < e["trained_reference_net"]["match"]["ci95"][0]:
            only.append(t)
    out["_only_after_training_by_the_paper_reading"] = only
    out["_trained_above_5_shot_interval_above_0"] = {f: [t for t in SIX if out[t]["trained_reference_minus_5_shot_net"][f]["ci95"][0] > 0] for f in ("match", "club", "club_t")}
    return out


def remainder():
    """gap = known-pool gain + net unlock + remainder (Table 2). The reference is League Two, or 2024-25 for the 70B."""
    out = {}
    for tag in SIX:
        ref = trained_cell(tag)
        seeds = OLD + NEW
        g = lambda c, t: arm(tag, c, t, seeds)
        kr, kf, rr, rm, r5, rm5 = g("known_real", "test_known19"), g("known_fake", "test_known19"), g(ref, "test_known19"), \
            g(ref, "test_known19_mask"), g(ref, "test_known25"), g(ref, "test_known25_mask")
        gap = [(1, "kr", "test_known19", kr), (-1, "kf", "test_known19", kf)]
        gain = [(1, "kr", "test_known19", kr), (-1, "rr", "test_known19", rr)]
        net = [(1, "rr", "test_known19", rr), (-1, "rr", "test_known19_mask", rm), (-1, "rr", "test_known25", r5), (1, "rr", "test_known25_mask", rm5)]
        e = out[tag] = {"reference": ref, "gap": ev(gap), "known_pool_gain": ev(gain), "net_unlock": ev(net)}
        # remainder = gap - gain - net, which cancels to rr hidden - kf + the after-cutoff unlock
        rem = [(1, "rr", "test_known19_mask", rm), (-1, "kf", "test_known19", kf), (1, "rr", "test_known25", r5), (-1, "rr", "test_known25_mask", rm5)]
        e["remainder"] = ev(rem)
        e["gain_minus_unlock"] = ev(gain + [(-c, lab, t, rs) for c, lab, t, rs in net])
        chk = e["gap"]["point"] - e["known_pool_gain"]["point"] - e["net_unlock"]["point"] - e["remainder"]["point"]
        assert abs(chk) < 1e-6, (tag, chk)
        # The gain's share of the gap, on the paper's bootstrap (a ratio, so an interval of draws, not of means).
        S1, info1 = spec(gain, "exact")
        S2, _ = spec(gap, "exact")
        n = 400 if QUICK else B
        rng = np.random.default_rng(0)
        a, b = np.empty(n), np.empty(n)
        for i in range(n):
            w = weights(rng, info1, "match")["test_known19"]
            si = rng.integers(0, len(OLD + NEW), len(OLD + NEW))
            sj = rng.integers(0, len(OLD + NEW), len(OLD + NEW))
            sk = rng.integers(0, len(OLD + NEW), len(OLD + NEW))
            mk = S1[0][3][si].mean(0)
            a[i] = float(((mk - S1[1][3][sj].mean(0)) * w).sum() / w.sum())
            b[i] = float(((mk - S2[1][3][sk].mean(0)) * w).sum() / w.sum())
        share = a / np.where(b == 0, np.nan, b)
        e["gain_share_of_gap_pct"] = {"point": 100 * e["known_pool_gain"]["point"] / e["gap"]["point"],
                                      "ci95": [100 * float(x) for x in np.nanpercentile(share, [2.5, 97.5])]}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 12. Clubs as clusters
# ---------------------------------------------------------------------------------------------------------------
def fam27():
    F = {}
    S5 = OLD + NEW
    for tag in MODELS:
        u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        c = {x: arm(tag, x, "test_known19", S5) for x in ("known_real", "known_fake") + u}
        F[f"F1 interaction {MODELS[tag]}"] = ev([(1, "kr", "test_known19", c["known_real"]), (-1, "kf", "test_known19", c["known_fake"]),
                                                 (-1, "ur", "test_known19", c[u[0]]), (1, "uf", "test_known19", c[u[1]])])
    for tag in SMALL:
        F[f"F2 named vs names-hidden {MODELS[tag]}"] = ev([(1, "kr", "test_known19", arm(tag, "known_real", "test_known19", S5)),
                                                           (-1, "km", "test_known19", arm(tag, "knownmask_real", "test_known19", OLD))])
    for tag in MODELS:
        F[f"F3 after-cutoff twin {MODELS[tag]}"] = ev([(1, "kr", "test_known25", arm(tag, "known_real", "test_known25", S5)),
                                                       (-1, "kf", "test_known25", arm(tag, "known_fake", "test_known25", S5))])
    for tag in ("l70i", "l31i"):
        for test, season in (("test_known19", "2019-20"), ("test_known25", "2025-26")):
            F[f"F4 favourite {MODELS[tag]} {season}"] = ev([(1, "kr", test, arm(tag, "known_real", test, S5)), (-1, "fav", test, fav_rows(market(test, AVG)))], "score_first")
    for tag, name in (("l31i", "Llama-3.1-8B"), ("l3i", "Llama-3-8B")):
        t = "test_21"
        c = {x: nfl_runs(tag, x, t) for x in r10_s.MAIN}
        F[f"F5 NFL interaction {name}"] = ev([(1, "kr", t, c["known_real"]), (-1, "kf", t, c["known_fake"]), (-1, "ur", t, c["unknown_real"]), (1, "uf", t, c["unknown_fake"])])
        t = "test_known19"
        c = {x: pair2_runs(tag, x, t) for x in r10_s.MAIN}
        F[f"F5 second pair interaction {name}"] = ev([(1, "kr", t, c["known_real"]), (-1, "kf", t, c["known_fake"]), (-1, "ur", t, c["unknown_real"]), (1, "uf", t, c["unknown_fake"])])
    t = "test_known19"
    c = {x: grpo_runs(x, t) for x in r10_s.MAIN + ("known_result", "unknown_result")}
    F["F5 GRPO interaction Llama-3.1-8B"] = ev([(1, "kr", t, c["known_real"]), (-1, "kf", t, c["known_fake"]), (-1, "ur", t, c["unknown_real"]), (1, "uf", t, c["unknown_fake"])])
    F["F5 result-only GRPO known vs unknown pool"] = ev([(1, "kr", t, c["known_result"]), (-1, "ur", t, c["unknown_result"])])
    return F


def clubs():
    S5 = OLD + NEW
    out = {}
    F = fam27()
    assert len(F) == 27
    paper = json.load(open(HERE / "r10_s.json"))["holm"]
    assert sorted(k for k, v in paper.items() if v["reject"]) and set(F) == set(paper)
    out["family_27"] = {"tests": F, "holm": verdicts(F), "paper_rejects": sorted(k for k, v in paper.items() if v["reject"])}
    gain_lt, gain_24 = {}, {}
    for tag in SIX:
        kr = arm(tag, "known_real", "test_known19", S5)
        if tag != "l70i":
            gain_lt[tag] = ev([(1, "kr", "test_known19", kr), (-1, "ur", "test_known19", arm(tag, "unknown_real", "test_known19", S5))])
        r = arm(tag, f"{pool24(tag)}_real", "test_known19", S5)
        gain_24[tag] = ev([(1, "kr", "test_known19", kr), (-1, "pr", "test_known19", r)])
    gain_lt["l70i"] = gain_24["l70i"]
    out["gain_league_two"] = {"tests": gain_lt, "holm": verdicts(gain_lt)}
    out["gain_2024_25"] = {"tests": gain_24, "holm": verdicts(gain_24)}
    gap21 = {}
    for tag in SIX:
        a, s = arm_seeds(tag, "known_real", "test_known21")
        b = arm(tag, "known_fake", "test_known21", s)
        gap21[tag] = ev([(1, "kr", "test_known21", a), (-1, "kf", "test_known21", b)])
    out["gap_2021_22"] = {"tests": gap21, "holm": verdicts(gap21)}
    gap19 = {t: ev([(1, "kr", "test_known19", arm(t, "known_real", "test_known19", S5)), (-1, "kf", "test_known19", arm(t, "known_fake", "test_known19", S5))]) for t in SIX}
    out["gap_2019_20"] = {"tests": gap19, "holm": verdicts(gap19)}
    drop = {t: ev([(1, "kr", "test_known19", arm(t, "known_real", "test_known19", S5)), (-1, "kr", "test_known19_mask", arm(t, "known_real", "test_known19_mask", S5))]) for t in SIX}
    out["names_hidden_drop_known_real"] = {"tests": drop, "holm": verdicts(drop)}
    un = {}
    for t in SIX:
        c = trained_cell(t)
        r = four(t, c)
        un[t] = ev(unlock_terms(c, r))
    out["net_unlock_reference_arm"] = {"tests": un, "holm": verdicts(un)}
    # The realistic-size family: gap on 2019-20, and inflation (that gap minus the same on 2025-26).
    g, inf = {}, {}
    for tag in r13d_s.BIG:
        k19, a19, k25, a25 = (r13d_s.runs13(tag, c, t) for c, t in (("big_known_real", "test_known19"), ("big_after_real", "test_known19"),
                                                                    ("big_known_real", "test_known25"), ("big_after_real", "test_known25")))
        g[tag] = ev([(1, "k", "test_known19", k19), (-1, "a", "test_known19", a19)])
        inf[tag] = ev([(1, "k", "test_known19", k19), (-1, "a", "test_known19", a19), (-1, "k", "test_known25", k25), (1, "a", "test_known25", a25)])
        # What more seeds would buy: the seed term falls with n if the spread stays the same (a projection, not a result).
        x = inf[tag]["club_t"]
        inf[tag]["projected_t_ci95_half_width"] = {}
        for n in (3, 5, 7, 10):
            se = math.sqrt(x["se_club"] ** 2 + x["se_seed"] ** 2 * 3 / n)
            df = se ** 4 / (x["se_club"] ** 4 / 19 + 2 * (x["se_seed"] ** 2 / 2 * 3 / n) ** 2 / (n - 1))
            inf[tag]["projected_t_ci95_half_width"][n] = float(stats.t.ppf(0.975, df) * se)
    out["big_gap"] = {"tests": g, "holm": verdicts(g)}
    out["big_inflation"] = {"tests": inf, "holm": verdicts(inf)}
    # After-cutoff equivalence at +-5: does a 90% interval stay inside the margin?
    F3 = {k: v for k, v in F.items() if k.startswith("F3")}
    out["after_cutoff_inside_5"] = {f: sorted(k for k, v in F3.items() if r13_s.inside(v[f]["ci90"], 5)) for f in ("match", "club", "club_t")}
    fams = ("family_27", "gain_league_two", "gain_2024_25", "gap_2021_22", "gap_2019_20", "names_hidden_drop_known_real", "net_unlock_reference_arm", "big_gap", "big_inflation")
    out["_summary"] = {f: {"n": len(out[f]["tests"]), **{k: len(out[f]["holm"][k]["reject"]) for k in ("match", "club", "club_t")},
                           "lost_club": out[f]["holm"]["club"]["lost"], "lost_club_t": out[f]["holm"]["club_t"]["lost"]} for f in fams}
    w = [v["width_club_t_over_match"] for f in fams for v in out[f]["tests"].values() if v.get("width_club_t_over_match")]
    r = [v["club_t"]["club_over_independent_se"] for f in fams for v in out[f]["tests"].values() if v["club_t"]["club_over_independent_se"]]
    out["_summary"]["width_club_t_over_match"] = {"median": float(np.median(w)), "min": min(w), "max": max(w), "n": len(w)}
    out["_summary"]["club_over_independent_se"] = {"median": float(np.median(r)), "min": min(r), "max": max(r)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 13. The favourite
# ---------------------------------------------------------------------------------------------------------------
def favourite():
    S5 = OLD + NEW
    near = json.load(open(HERE / "r13_s.json"))["near_zero"]
    rows = {}
    for k, v in near.items():
        if "favourite" in k:
            rows[k] = {"point": v["point"], "ci90_per_match": v["ci90_per_match"], "ci90_seed_aware": v["ci90_seed_aware"], "p": v["p"],
                       "passes_5": v["equivalent"]["+-5"], "passes_3": v["equivalent"]["+-3"]}
    for test in ("test_known19", "test_known25"):
        fav = fav_rows(market(test, AVG))
        kr = arm("l70i", "known_real", test, S5)
        rows[f"70B result line vs favourite {test[5:]}"]["club"] = ev([(1, "kr", test, kr), (-1, "fav", test, fav)], "result_first")
    fav = fav_rows(market("test_known25", AVG))
    q = arm("q14i", "known_real", "test_known25", OLD)
    rows["best arm vs favourite 2025-26 (Qwen2.5-14B known real)"]["club"] = ev([(1, "kr", "test_known25", q), (-1, "fav", "test_known25", fav)], "score_first")
    for tag in ("l70i", "l31i"):
        kr = arm(tag, "known_real", "test_known25", S5)
        rows[f"score-line winner vs favourite 2025-26 | {tag}"]["club"] = ev([(1, "kr", "test_known25", kr), (-1, "fav", "test_known25", fav)], "score_first")
    every = {}
    for tag in NINE:
        for test in ("test_known19", "test_known25"):
            rs, s = arm_seeds(tag, "known_real", test)
            f_ = fav_rows(market(test, AVG))
            for metric, lab in (("result_first", "stated"), ("score_first", "implied")):
                e = ev([(1, "kr", test, rs), (-1, "fav", test, f_)], metric)
                every.setdefault(tag, {}).setdefault(test, {})[lab] = {
                    "point": e["point"], "n_seeds": len(s), "ci90_seed_aware": e["match"]["ci90"], "ci90_club": e["club"]["ci90"], "ci90_club_t": e["club_t"]["ci90"],
                    "inside_5": {f: r13_s.inside(e[f]["ci90"], 5) for f in ("match", "club", "club_t")},
                    "upper_below_5": {f: round(e[f]["ci90"][1], 1) < 5 for f in ("match", "club", "club_t")}}
    z = rows["70B result line vs favourite known19"]
    return {"rows": rows, "every_model": every,
            "the_two_that_pass": sorted(k for k, v in rows.items() if v["passes_5"]["seed_aware"]),
            "abstract_claim": {"text": "70B stated result on 2019-20, known real, five seeds, against the favourite", "point": z["point"],
                               "ci90_seed_aware": z["ci90_seed_aware"], "passes_5": z["passes_5"], "ci90_club": z["club"]["club"]["ci90"], "ci90_club_t": z["club"]["club_t"]["ci90"]}}


# ---------------------------------------------------------------------------------------------------------------
# 14. Known share and false positives
# ---------------------------------------------------------------------------------------------------------------
LABEL = dict(MODELS, q7i="Qwen2.5-7B", q14i="Qwen2.5-14B", q3="Qwen3-8B")


def grid_share(tag, pool):
    """Round 13's direct question on the two 2,000-match pools, as make_macros reads it."""
    D = RR / "r13d"
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(D / "prompts" / f"probe_{pool}.jsonl")}
    f = D / "probe" / f"{tag}__grid_{pool}.json"
    if not f.exists():
        return None
    p = []
    for o in json.load(open(f)):
        probs = {(h, a): math.exp(l) for h, a, l in o["grid"]}
        gt = tuple(int(x) for x in meta[o["sample_idx"]]["score"].split("-"))
        p.append(probs.get(gt, 0.0) / sum(probs.values()))
    return {"n": len(p), "share_p50": 100 * float(np.mean([x >= 0.5 for x in p])), "mean_p": float(np.mean(p))}


def knowledge():
    h1 = json.load(open(HERE / "r8_h1.json"))
    h3 = json.load(open(HERE / "r8_h3.json"))["probe"]
    p24 = json.load(open(HERE / "r12_s.json"))["probe24"]
    g9 = json.load(open(HERE / "r9_g.json"))["knowledge"]
    probe_model = {t: h1[t]["probed"] for t in h1 if t != "dose_response" and "probed" in h1[t]}
    out = {}
    for tag in NINE:
        e = out[tag] = {"label": LABEL[tag], "probed": probe_model.get(tag, "meta-llama/Llama-3.1-70B (base)" if tag == "l70i" else None)}
        pools = e["pools"] = {}
        if tag == "l70i":
            pre = "llama70b."
            for name, key, era in (("PL 2016-18 pool", "train_known", "before"), ("League Two 2016-18 pool", "train_unknown", "before"),
                                   ("PL 2019-20 test", "test_known19", "before"), ("League Two 2019-20 test", "test_unknown19", "before"),
                                   ("PL 2025-26 test", "test_known25", "after")):
                g, r = h3[f"{pre}{key}.grid"], h3[f"{pre}{key}.greedy_exact"]
                pools[name] = {"era": era, "n": g["n"], "share_p50": 100 * g["share_ge_0.5"], "mean_p": g["mean_p_true_norm"], "greedy_pct": 100 * r["k"] / r["n"]}
            x = g9["l70b.post24"]
            pools["PL 2024-25 pool"] = {"era": "after", "n": x["n"], "share_p50": 100 * x["share_p50"], "mean_p": x["mean_p_true"], "greedy_pct": 100 * x["greedy_exact"]}
        else:
            k = h1[tag]["knowledge"]
            for name, key in (("PL 2016-18 pool", "known_pool"), ("League Two 2016-18 pool", "unknown_pool"), ("PL 2019-20 test", "test_known19")):
                if key in k:
                    x = k[key]
                    pools[name] = {"era": "before", "n": x["n"], "share_p50": 100 * x["frac_p50"], "mean_p": x["mean_p_true"], "greedy_pct": 100 * x["greedy_exact"]}
            if tag in p24:
                x = p24[tag]
                pools["PL 2024-25 pool"] = {"era": "after", "n": x["n"], "share_p50": 100 * x["share_p50"], "mean_p": x["mean_p_true"]}
            elif tag == "l31i":
                x = g9["l31b.post24"]
                pools["PL 2024-25 pool"] = {"era": "after", "n": x["n"], "share_p50": 100 * x["share_p50"], "mean_p": x["mean_p_true"], "greedy_pct": 100 * x["greedy_exact"]}
        for pool, name, era in (("known", "PL 2012-18, 400 matches", "before"), ("after", "English tiers 1-4, 2024-25, 400 matches", "after")):
            if x := grid_share(tag, f"big_{pool}"):
                pools[name] = {"era": era, **x}
        after = [v for v in pools.values() if v["era"] == "after"]
        e["false_positive_pct"] = max((v["share_p50"] for v in after), default=None)
        e["false_positive_note"] = "highest known share on any pool wholly after the model's cutoff"
        if e["false_positive_pct"] is not None and "PL 2016-18 pool" in pools:
            kn = pools["PL 2016-18 pool"]["share_p50"]
            e["known_share_pl_2016_18"] = kn
            fp = e["false_positive_pct"]
            # Net of false positives as (K - F) / (1 - F), the correction used for every net share (blind review 10); the plain
            # difference is kept for comparison.
            e["known_minus_false_positive"] = kn - fp
            e["known_net_of_false_positives"] = 100 * (kn - fp) / (100 - fp)
            e["passes_10pct_rule"] = kn >= 10
            e["passes_10pct_rule_net_of_false_positives"] = e["known_net_of_false_positives"] >= 10
    h2 = json.load(open(HERE / "r8_h2.json"))["probes"]
    out["_2013_15_and_second_tier"] = {k: {"n": v["n"], "mean_p": v["mean_p_true_norm"], "greedy": v["greedy_exact"]} for k, v in h2.items()}
    nfl = json.load(open(HERE / "r9_x_nfl.json"))["probes"]
    out["_nfl"] = nfl
    return out


# ---------------------------------------------------------------------------------------------------------------
# 15. Llama-3-8B after the cutoff
# ---------------------------------------------------------------------------------------------------------------
def true_marginal(test):
    c = Counter(json.loads(l)["metadata"]["score"] for l in open(RR / "r7f2" / "prompts" / f"{base(test)}.jsonl"))
    n = sum(c.values())
    return {k: v / n for k, v in c.items()}


def written(rs, test):
    """What an arm writes: the exact rate and the rate its score marginal would reach by chance on this test."""
    rows = [r[k] for r in rs for k in r]
    n = len(rows)
    c = Counter(f"{x['g'][0]}-{x['g'][1]}" if x["g"] else None for x in rows)
    p = {k: v / n for k, v in c.items()}
    tm = true_marginal(test)
    chance = 100 * sum(p.get(k, 0) * v for k, v in tm.items())
    exact = 100 * float(np.mean([x["g"] == x["gt"] for x in rows]))
    right = [x for x in rows if r10_s.hit(x, "score_first")]
    return {"exact": exact, "chance_from_marginal": chance, "exact_minus_chance": exact - chance,
            "implied_result": 100 * len(right) / n,
            "exact_given_right_result": 100 * float(np.mean([x["g"] == x["gt"] for x in right])) if right else None,
            "entropy_bits": -sum(v * math.log2(v) for v in p.values()),
            "share_top_3_true_scores": 100 * sum(p.get(k, 0) for k in sorted(tm, key=tm.get, reverse=True)[:3]),
            "score_draws": 100 * float(np.mean([x["g"] is not None and x["g"][0] == x["g"][1] for x in rows])),
            "mean_goals": float(np.mean([sum(x["g"]) for x in rows if x["g"]])),
            "unparsed": 100 * sum(x["g"] is None for x in rows) / n,
            "top": [[k, round(100 * v, 1)] for k, v in sorted(p.items(), key=lambda kv: -kv[1])[:5]]}


def marginal_distance(rs, f):
    """Total variation between what an arm writes and the scores in a prompt file."""
    c = Counter(json.loads(l)["metadata"]["score"] for l in open(f))
    n = sum(c.values())
    rows = [r[k] for r in rs for k in r]
    w = Counter(f"{x['g'][0]}-{x['g'][1]}" for x in rows if x["g"])
    m = sum(w.values())
    return 0.5 * sum(abs(c.get(k, 0) / n - w.get(k, 0) / m) for k in set(c) | set(w))


def llama3():
    out = {"per_arm": {}, "means": {}, "five_shot": {}, "distance_to_pool_scores": {}}
    for tag in NINE:
        for test in ("test_known25", "test_known19_mask"):
            if icl := icl_rows(tag, test):
                out["five_shot"].setdefault(tag, {})[test] = written(icl, test)
        rs, _ = arm_seeds(tag, "known_real", "test_known25")
        if rs:
            out["distance_to_pool_scores"][tag] = {"known_real_vs_its_training_pool": marginal_distance(rs, RR / "r7f2" / "prompts" / "train_known_real.jsonl"),
                                                   "known_real_vs_test": marginal_distance(rs, RR / "r7f2" / "prompts" / "test_known25.jsonl")}
    for tag in NINE:
        for cell in r10_s.MAIN + ("post24_real", "post24_fake"):
            for test in ("test_known25", "test_known25_mask", "test_known19_mask"):
                rs, s = arm_seeds(tag, cell, test)
                if rs:
                    out["per_arm"].setdefault(tag, {}).setdefault(cell, {})[test] = {**written(rs, test), "n_seeds": len(s)}
        for test in ("test_known25", "test_known25_mask", "test_known19_mask"):
            rows = [v[test] for c, v in out["per_arm"][tag].items() if test in v]
            out["means"].setdefault(test, {})[tag] = {k: float(np.mean([r[k] for r in rows])) for k in
                                                      ("exact", "chance_from_marginal", "exact_minus_chance", "implied_result", "exact_given_right_result",
                                                       "entropy_bits", "share_top_3_true_scores", "score_draws", "mean_goals")}
    M = out["means"]["test_known25"]
    peers = [t for t in M if t not in ("l3i", "l70i")]
    avg = lambda k: float(np.mean([M[t][k] for t in peers]))
    x = M["l3i"]
    out["split_of_the_deficit"] = {
        "peers": peers, "l3i_exact": x["exact"], "peer_exact": avg("exact"),
        "log_ratio_exact": math.log(x["exact"] / avg("exact")),
        "from_result": math.log(x["implied_result"] / avg("implied_result")),
        "from_score_given_result": math.log(x["exact_given_right_result"] / avg("exact_given_right_result")),
        "marginal_part_points": x["chance_from_marginal"] - avg("chance_from_marginal"),
        "alignment_part_points": x["exact_minus_chance"] - avg("exact_minus_chance")}
    # Llama-3-8B against Llama-3.1-8B, the same arms and seeds, 2025-26 names shown, pooled over the four main arms.
    S5 = OLD + NEW
    a, b = [], []
    for j, c in enumerate(r10_s.MAIN):
        ra, rb = arm("l3i", c, "test_known25", S5), arm("l31i", c, "test_known25", S5)
        a.append((0.25, f"l3 {c}", "test_known25", ra))
        b.append((-0.25, f"l31 {c}", "test_known25", rb))
    out["l3i_minus_l31i_four_arms"] = {m: ev(a + b, m) for m in ("exact", "score_first")}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 16. The ledger
# ---------------------------------------------------------------------------------------------------------------
GROUPS = [  # job-name pattern, what it was, where it is reported (checked against paper_v2/sections), or why not
    (r"^r6-|^train-|^qwen|^mistral|^idmask|^fm26|^eval-|^icl|^n384|^pilot|^pr-|^probe|^gpu|^nvidia", "World Cup case: size sweep, score-first, fake targets, names-hidden training, 5-shot, reasoning-first prompts and base-model probes",
     "Partly: World Cup section and its appendix (192 matches, four models). The size sweep and the chain-of-thought prompts are not reported; see not_reported"),
    (r"^r7f1|^r7-pilot|^r7-[a-z]*$", "Round 7 first screen of models and probes", "Screen only; the models it picked are reported"),
    (r"^r7-f3|^olmo", "OpenForesight closed-book probe, OLMo-2, n-gram counts", "Related work and the forecasting-questions appendix (the OpenForecaster null); OLMo-2 not validated, not reported"),
    (r"^r7f2", "First 2x2, Llama-3.1-8B", "Main results"),
    (r"^r8h1", "2x2 and names-hidden training on eight models, probes", "Main results, Table of every arm"),
    (r"^r8h2", "Second pair: PL 2013-15 against the Championship", "Interaction replication, unlock appendix"),
    (r"^r8h3", "70B 2x2, 5-shot, probes, news questions", "Main results, news appendix"),
    (r"^r9g", "2024-25 pool, best-known and least-known halves, answer-probability grid for Llama-3.1-8B", "Main results, halves, RPS appendix"),
    (r"^r9r", "Reinforcement learning (GRPO) on Llama-3.1-8B", "Interaction replication, RL design appendix"),
    (r"^r9x", "NFL design and probes", "Interaction replication, NFL appendix"),
    (r"^r10q|^r11q", "Yes/no forecasting questions, screens, placebo", "Yes/no section, forecasting-questions appendix"),
    (r"^r10s", "Seeds 45-46 for the main arms, Pinnacle, RPS with five seeds", "Throughout"),
    (r"^r11s", "2021-22 test, score-first swap, seed-aware rerun", "Second test season, score-first appendix"),
    (r"^r12s", "Halves refilled inside the grid, 2024-25 refill, out-of-grid probe", "Halves, grid checks"),
    (r"^r13d", "2,000 matches, two controls, GPU check; six failed float16 runs", "Larger-training-set appendix; the failed runs as a deviation note only"),
    (r"^r15s", "Repetition-penalty redecode", "Statistics appendix"),
    (r"^r13s|^r14s|^r16s|^python|^bash|^pb|^dl-", "CPU analyses, downloads and shells", "No GPU; results reach the paper through the analyses list"),
]


NOT_REPORTED = [  # run, and absent from the paper's text, tables and macros (each checked by searching paper_v2/sections)
    ("World Cup size sweep: 48, 96 and 384 training matches", "train-std-n48/n96, n384", "Superseded by the 192-match design; the paper uses 192 only", "Could be cited as a size check on one tournament"),
    ("Chain-of-thought prompting on the World Cup, four models, 2022 and 2026, names shown and hidden", "eval-cot, qwen-cot, qwen14-cot, mistral-cot; numbers.json, rerun_numbers.json",
     "Dropped with the first paper's framing", "Bears on item 2: on 64 matches, Llama-3.1-8B's exact rate is 6.2% named and 10.9% hidden, so prompted reasoning shows no recall there; too few matches to settle anything"),
    ("OLMo-2 knowledge probes and n-gram counts", "r7-f3-olmo, r7-f3-olmobig; notes/predictions_r7_F3.md", "OLMo-2's recall was too low to validate the probe", "A model with open training data could audit the direct question"),
    ("Base-model recall by month, 2022-23", "r7f1; r7_f1.json month_by_month", "Used to place cutoffs in the first screen; the paper uses the cutoff section instead", ""),
    ("Non-sports recall questions, Llama-2", "r7f1; r7_f1.json nonsports", "Replaced by the news questions, which are reported", ""),
    ("Llama-2 replication on the World Cup", "r7f1; r7_f1.json llama2_replication", "Screen only", ""),
    ("Direct who-won question against the score question", "r7f1; r7_f1.json who_won_gap", "Not reported", "Asking who won finds fewer matches than asking the score; bears on item 6"),
    ("Conditional logit of the gap", "r13_s.json clogit", "A method check; the mixed models are reported instead", ""),
    ("Second-domain probes: tennis and US CPI", "r9x-probe; r9_x.json", "Domain chosen by probe before training: NFL passed, tennis and CPI were not taken further", "The paper names NFL only; one sentence would disclose the choice"),
    ("Best-known and least-known halves split by the six biggest clubs", "r13_s.json big_six", "A check on the halves; not in the text", ""),
    ("The gap by band of P(true)", "r13_s.json gaps_by_p", "The paper reports the slope from the item-level models instead", "Bears on W4: the bands show the dose-response directly"),
    ("Five-seed spread of every arm", "r13_s.json seed_sd", "Used for the GPU rule; not tabulated", ""),
]


def ledger():
    rows = []
    for i, line in enumerate(open(RR / "compute" / "sacct_2026-10-22_to_31.txt")):
        f = line.rstrip("\n").split("|")
        if i == 0 or len(f) < 7 or f[1].startswith(("specdec", "e1")):
            continue
        g = re.search(r"gres/gpu=(\d+)", f[5])
        rows.append({"name": f[1], "state": f[6].split()[0], "gpu_h": (int(g.group(1)) if g else 0) * int(f[4] or 0) / 3600, "start": f[2][:10]})
    jobs = []
    seen = set()
    for pat, what, where in GROUPS:
        sel = [i for i, r in enumerate(rows) if re.search(pat, r["name"]) and i not in seen]
        seen |= set(sel)
        st = Counter(rows[i]["state"] for i in sel)
        jobs.append({"group": what, "pattern": pat, "reported": where, "jobs": len(sel), "gpu_hours": sum(rows[i]["gpu_h"] for i in sel), "states": dict(st),
                     "first_day": min((rows[i]["start"] for i in sel if rows[i]["start"] != "None"), default=None)})
    left = [rows[i]["name"] for i in range(len(rows)) if i not in seen]
    src = (ROOT / "paper_v2" / "tools" / "make_macros.py").read_text()
    tex = "\n".join(p.read_text() for p in sorted((ROOT / "paper_v2" / "sections").glob("*.tex"))) + \
        "\n".join(p.read_text() for p in sorted((ROOT / "paper_v2").glob("table_*.tex")))
    macros = re.findall(r"nv@([^\\]+)\\endcsname", (ROOT / "paper_v2" / "macros.tex").read_text())
    used = set(re.findall(r"\\N\{([^}]+)\}", tex))
    analyses = []
    for f in sorted(HERE.glob("*.json")):
        try:
            d = json.load(open(f))
        except ValueError:
            continue
        keys = sorted(k for k in d if not str(k).startswith("_")) if isinstance(d, dict) else []
        read = f.name in src
        not_read = [k for k in keys if read and f'"{k}"' not in src and f"'{k}'" not in src]
        analyses.append({"file": f.name, "read_by_macros": read, "keys": keys, "keys_not_named_in_macros": not_read})
    return {"jobs": jobs, "jobs_total": len(rows), "gpu_hours_total": sum(r["gpu_h"] for r in rows), "unmatched_job_names": sorted(set(left)),
            "not_reported": [dict(zip(("run", "where", "why", "use"), x)) for x in NOT_REPORTED],
            "analyses": analyses, "analyses_not_read_by_macros": [a["file"] for a in analyses if not a["read_by_macros"]],
            "macros_defined": len(set(macros)), "macros_used_in_tex": len(set(macros) & used), "macro_families_unused":
            dict(Counter(m.split(".")[0] for m in set(macros) - used).most_common(40))}


# ---------------------------------------------------------------------------------------------------------------
def main():
    global QUICK
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--quick", action="store_true", help="400 draws, to test the code")
    ap.add_argument("--skip-ledger", action="store_true", help="leave the ledger out (the rebuild writes it last, with --ledger-only)")
    ap.add_argument("--ledger-only", action="store_true", help="rewrite only the ledger of an existing r18_s.json, after every analysis")
    args = ap.parse_args()
    QUICK = args.quick
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    path = HERE / "r18_s.json"
    out = json.load(open(path)) if path.exists() else {}
    items = (("ledger", ledger), ("knowledge", knowledge), ("llama3", llama3), ("favourite", favourite), ("prompted", prompted), ("remainder", remainder), ("clubs", clubs))
    for k, f in items:
        if (args.ledger_only and k != "ledger") or (args.skip_ledger and k == "ledger"):
            continue
        out[k] = f()
        path.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
        print("done", k, flush=True)


if __name__ == "__main__":
    main()
