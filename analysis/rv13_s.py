"""Answers to blind review 13, section A (Nov 3, 2026), from saved outputs, CPU only. Every item here was added after that
review (post hoc).

    python analysis/rv13_s.py --repo <football-llm-scaling checkout>

One key per item in analysis/rv13_s.json:
  rps      Item 1. A ranked-probability-score backtest of the six knowing models' real Premier League run against the
           market (average closing odds), on 2019-20 and 2025-26 with names shown. The edge is the market's RPS minus the
           model's (above zero: the model beats the market); the recall effect is the 2019-20 edge minus the 2025-26 edge.
           Club-aware 95% intervals (rv12_s.club_v: dyadic club-robust variance plus a seed term, Satterthwaite).
             grid   result probabilities read from the model: the implied result's probability summed over the saved answer
                    grid (108 result-and-score openings per match, r9_g.grid_scores), per adapter, RPS averaged over
                    adapters. Saved only for Llama-3.1-8B (seeds 42-46) and the 70B (seeds 42-44).
             vote   a proxy for all six: the share of the five adapters (seeds 42-46) whose written score implies each result
                    (the stated result where no score parses; a uniform third where neither does), scored as one forecast
                    per match. Coarse (fifths) and overconfident, so its RPS is worse than a calibrated model's in both
                    seasons; the recall effect, a difference between seasons, is the fairer part. Matches only, no seed term.
           Holm over the models within each method for the recall effect.
  eqcost   Item 2a. The equal-cost check (rv12_s.json nh_trained, exact scores): the shift difference's club-aware 95% and
           90% intervals, and two one-sided tests at the 90% interval for margins of +-2 and +-3 points (named by the
           coordinator before these 90% intervals were read) and at a margin set by the claim: the cost difference that
           would bring the run's unlock (Eq. 1, the same three seeds) down to half its 2019-20 names-shown accuracy.
  four     Item 2b. The four models outside the knowing set (rv11_s.pl_runs): the real Premier League unlock's club-aware 95%
           and 90% intervals and whether the 90% interval lies inside +-5 (r13_s.inside, the paper's rounding rule).
  shares   Item 2c. The unlock as a share of the run's 2019-20 names-shown accuracy (rv11_s plu10's point), with a
           club-aware interval: Fieller's, the shares R for which the club-aware test of (unlock - R x accuracy) = 0 does
           not reject at 5% (the same variance as the unlock's interval), and the club bootstrap's percentile interval of
           the ratio (r18_s.draws, the same weights and adapters for numerator and denominator, 10,000 draws).
  after    Item 2d. The after-cutoff real-fake gap on the Premier League pool (2025-26, names shown) for the nine models of
           r16.ac.all.max and OLMo-2-7B, club-aware 95% and 90% intervals, inside +-5 at 90%.
  contrasts  The main-text contrasts table (after reader check 27): the 2019-20 real-fake gap on the Premier League pool
           for all ten models with club-aware 95% intervals (the six knowing models equal r18_s.json gap_2019_20).
  q2       Item 3. The rates behind Qwen2.5-7B and Mistral-7B: greedy exact rates asked directly, on the 2022 World Cup
           (r13_s.json world_cup probe, the chat models) and on the Premier League pool and 2019-20 test (r8_h1.json: the
           screen's probe, Mistral-7B's instruction-tuned model and the Qwen base models), with the screen's P(true) >= 0.5
           share, the hits of always writing the most common score on the same matches, and Wilson 95% intervals.
  claims   The main-text claims list (moved from rv12_s.py): each claim of the main text after the editor's pass 4, its test
           family, a plain category of when its test was fixed (the commit times stay in "when"), and its club-aware p
           adjusted within the family, or "descriptive".
Writes analysis/rv13_s.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

import r10_s
import r13_s
import r18_s
import rv11_s
from r10_s import NEW, OLD, market
from r13_s import AVG, arm, arm_seeds
from r9_g import ORDER, grid_scores, res_of, rps
from r9_g2 import rps3
from rerun_numbers import RR
from rv12_s import club_v, slim

HERE = Path(__file__).resolve().parent
SIX = r18_s.SIX
SMALL = r13_s.SMALL
S5 = OLD + NEW
T19, T25 = "test_known19", "test_known25"


# ---------------------------------------------------------------------------------------------------------------
# Item 1: RPS against the market
# ---------------------------------------------------------------------------------------------------------------
def grid_dir(tag, s):
    if tag == "l70i":
        return RR / "r19" / "results" / "grid" / "l70i"
    return (RR / "r9g" / "results" / "grid") if s in OLD else (RR / "r10s" / "results" / "grid")


GRID_SEEDS = {"l31i": S5, "l70i": OLD}


def vote(runs):
    """{match: RPS} of the five adapters' written answers read as one forecast per match."""
    out = {}
    for k in set.intersection(*(set(r) for r in runs)):
        p = dict.fromkeys(ORDER, 0.0)
        for r in runs:
            x = r[k]
            o = res_of(*x["g"]) if x["g"] is not None else x["t"]
            if o in p:
                p[o] += 1 / len(runs)
            else:
                for q in ORDER:
                    p[q] += 1 / (3 * len(runs))
        out[k] = rps(p, runs[0][k]["y"])
    return out


def rps_backtest():
    mk = {t: {k: rps3(v[1], v[2]) for k, v in market(t, AVG).items()} for t in (T19, T25)}
    out = {"market_rps": {t: float(np.mean(list(v.values()))) for t, v in mk.items()}, "grid": {}, "vote": {}}
    for method in ("grid", "vote"):
        for tag in (GRID_SEEDS if method == "grid" else SIX):
            m = {}
            for t in (T19, T25):
                if method == "grid":
                    g = [grid_scores(grid_dir(tag, s) / f"grid_known_real_s{s}__{t}.json", t) for s in GRID_SEEDS[tag]]
                    m[t] = [{k: x[k]["implied"] for k in x if k in mk[t]} for x in g]
                else:
                    v = vote(arm(tag, "known_real", t, S5))
                    m[t] = [{k: x for k, x in v.items() if k in mk[t]}]
            e = out[method][tag] = {"seeds": list(GRID_SEEDS[tag] if method == "grid" else S5)}
            for t in (T19, T25):
                e[f"rps {t}"] = float(np.mean([np.mean(list(r.values())) for r in m[t]]))
                # edge: market minus model (above zero, the model beats the market); club_v reports points x 100
                e[f"edge {t}"] = slim(club_v([(1, "mkt", t, [mk[t]]), (-1, "m", t, m[t])]))
            e["recall_effect"] = slim(club_v([(1, "mkt", T19, [mk[T19]]), (-1, "m", T19, m[T19]),
                                              (-1, "mkt", T25, [mk[T25]]), (1, "m", T25, m[T25])]))
        h = r18_s.holm({t: out[method][t]["recall_effect"]["p"] for t in out[method]})
        for t in out[method]:
            out[method][t]["recall_effect"] |= {"p_holm": h[t]["p_holm"], "holds": bool(h[t]["reject"])}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Item 2: W4
# ---------------------------------------------------------------------------------------------------------------
def tost(ci90, m):
    return bool(ci90[0] > -m and ci90[1] < m)


def eqcost():
    nh = json.load(open(HERE / "rv12_s.json"))["nh_trained"]["models"]
    out = {}
    for t in SMALL:
        e = nh[t]["exact"]
        s19 = e["rates"]["shown_trained test_known19"]
        claim = e["unlock_eq1"]["point"] - s19 / 2
        x = e["shift_difference"]
        out[t] = {"point": x["point"], "ci95": x["ci95"], "ci90": x["ci90"], "p": x["p"],
                  "inside_2": tost(x["ci90"], 2), "inside_3": tost(x["ci90"], 3),
                  "claim_margin": claim, "inside_claim_margin": tost(x["ci90"], claim),
                  "unlock_eq1_three_seeds": e["unlock_eq1"]["point"], "named_19_three_seeds": s19}
    return out


def four():
    out = {}
    for tag in rv11_s.FOUR:
        r, seeds = rv11_s.pl_runs(tag)
        x = rv11_s.club_t(r18_s.unlock_terms("u", r))
        out[tag] = {"seeds": list(seeds), "point": x["point"], "ci95": x["ci95"], "ci90": x["ci90"], "p": x["p"],
                    "inside_5": bool(r13_s.inside(x["ci90"], 5)), "inside_5_unrounded": tost(x["ci90"], 5)}
    return out


def shares():
    out = {}
    U = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"]
    for tag in SIX:
        r, seeds = rv11_s.pl_runs(tag)
        terms = r18_s.unlock_terms("u", r)
        S, info = r18_s.spec(terms + [(-1.0, "u", T19, r[T19])], "exact")
        Su, Ss = S[:-1], [(1.0,) + S[-1][1:]]
        un = sum(c * m.mean() for c, _, _, m in Su)
        acc = sum(c * m.mean() for c, _, _, m in Ss)
        R = un / acc
        assert abs(100 * un - U[tag]["unlock"]) < 1e-6 and abs(100 * R - U[tag]["share_of_named_19"]) < 1e-6, tag

        def accepts(r0):
            S0 = Su + [(-r0,) + S[-1][1:]]
            pt = un - r0 * acc
            x = r18_s.t_based(S0, info, pt)
            return x["p"] >= 0.05
        grid = np.arange(-0.50, 2.0001, 0.0025)
        ok = [r0 for r0 in grid if accepts(r0)]
        lo, hi = (min(ok), max(ok)) if ok else (None, None)
        bu = r18_s.draws(Su, info, "club", n=r18_s.B, seed=0)
        bs = r18_s.draws(Ss, info, "club", n=r18_s.B, seed=0)
        ratio = bu / bs
        out[tag] = {"seeds": list(seeds), "share": 100 * R, "fieller95": [100 * lo, 100 * hi] if ok else None,
                    "fieller_open_low": bool(ok and lo <= grid[0] + 1e-9), "fieller_open_high": bool(ok and hi >= grid[-1] - 1e-9),
                    "club_boot95": [100 * float(x) for x in np.percentile(ratio, [2.5, 97.5])],
                    "unlock": 100 * un, "named_19": 100 * acc}
    return out


def after():
    out = {}
    for tag in SMALL + r13_s.QWEN + ("l70i",):
        a, sa = arm_seeds(tag, "known_real", T25)
        b, sb = arm_seeds(tag, "known_fake", T25)
        x = rv11_s.club_t([(1, "kr", T25, a), (-1, "kf", T25, b)])
        out[tag] = {"seeds": [list(sa), list(sb)], "point": x["point"], "ci95": x["ci95"], "ci90": x["ci90"], "p": x["p"],
                    "inside_5": bool(r13_s.inside(x["ci90"], 5))}
    import r22_s
    sd = tuple(json.load(open(HERE / "r22_s.json"))["seeds"])
    x = rv11_s.club_t([(1, "kr", T25, r22_s.runs("kr", T25, sd)), (-1, "kf", T25, r22_s.runs("kf", T25, sd))])
    out["o7i"] = {"seeds": [list(sd), list(sd)], "point": x["point"], "ci95": x["ci95"], "ci90": x["ci90"], "p": x["p"],
                  "inside_5": bool(r13_s.inside(x["ci90"], 5))}
    nine = [t for t in out if t != "o7i"]
    out["_range"] = {"nine_point_max": max(out[t]["point"] for t in nine), "all_ci95_low": min(out[t]["ci95"][0] for t in out if t[0] != "_"),
                     "all_ci95_high": max(out[t]["ci95"][1] for t in out if t[0] != "_"),
                     "inside_5": sorted(t for t in out if t[0] != "_" and out[t]["inside_5"])}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Main-text contrasts table (reader check 27): the pre-cutoff gap for all ten models
# ---------------------------------------------------------------------------------------------------------------
def contrasts():
    """The real-fake gap on the Premier League pool (2019-20, names shown) for all ten models, with club-aware 95%
    intervals: the six knowing models must match r18_s.json clubs gap_2019_20 (their Holm family); the Qwen models
    (three seeds) and OLMo-2 (r22_s.json T19) are outside any family."""
    R = json.load(open(HERE / "r18_s.json"))["clubs"]["gap_2019_20"]
    out = {}
    for tag in SMALL + r13_s.QWEN + ("l70i",):
        a, sa = arm_seeds(tag, "known_real", T19)
        b, sb = arm_seeds(tag, "known_fake", T19)
        x = rv11_s.club_t([(1, "kr", T19, a), (-1, "kf", T19, b)])
        out[tag] = {"seeds": [list(sa), list(sb)], "point": x["point"], "ci95": x["ci95"], "p": x["p"]}
        if tag in R["tests"]:
            ref = R["tests"][tag]
            assert abs(ref["point"] - x["point"]) < 1e-9 and np.allclose(ref["club_t"]["ci95"], x["ci95"]), tag
            out[tag]["p_holm_six"] = R["holm"]["club_t"]["rows"][tag]["p_holm"]
            out[tag]["holds"] = tag in R["holm"]["club_t"]["reject"]
    import r22_s
    sd = tuple(json.load(open(HERE / "r22_s.json"))["seeds"])
    x = rv11_s.club_t([(1, "kr", T19, r22_s.runs("kr", T19, sd)), (-1, "kf", T19, r22_s.runs("kf", T19, sd))])
    ref = json.load(open(HERE / "r22_s.json"))["tests"]["T19"]["club_t"]
    assert np.allclose(ref["ci95"], x["ci95"])
    out["o7i"] = {"seeds": [list(sd), list(sd)], "point": x["point"], "ci95": x["ci95"], "p": x["p"]}
    return {"gap19": out}


# ---------------------------------------------------------------------------------------------------------------
# Item 3: Qwen2.5-7B against Mistral-7B
# ---------------------------------------------------------------------------------------------------------------
def wilson(k, n):
    z = stats.norm.ppf(0.975)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [100 * (c - h), 100 * (c + h)]


def q2():
    W = json.load(open(HERE / "r13_s.json"))["world_cup"]
    out = {}
    for tag in ("q7i", "q14i", "mi", "l31i"):
        p = W[tag]["probe_2022"]
        out[f"{tag} world_cup_2022"] = {"exact": p["exact"], "n": p["n"], "pct": 100 * p["exact"] / p["n"], "ci95": wilson(p["exact"], p["n"]),
                                        "constant": p["constant"], "constant_pct": 100 * p["constant"] / p["n"]}
    # The Premier League direct question (analysis/r8_h1.json: Mistral-7B's instruction-tuned model, the Qwen base models):
    # greedy exact rate and P(true) >= 0.5 share on the 192-match pool and the 200-match 2019-20 test.
    H1 = json.load(open(HERE / "r8_h1.json"))
    for tag in ("mi", "q7i", "q14i"):
        for pool, lab in (("known_pool", "pl_pool"), ("test_known19", "pl_test_2019_20")):
            k = H1[tag]["knowledge"][pool]
            g = round(k["greedy_exact"] * k["n"])
            out[f"{tag} {lab}"] = {"greedy_exact": g, "n": k["n"], "pct": 100 * g / k["n"], "ci95": wilson(g, k["n"]),
                                   "p50_share_pct": 100 * k["frac_p50"]}
    meta = [json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / f"{T19}.jsonl")]
    sc = [m["score"] for m in meta]
    top = max(set(sc), key=sc.count)
    out["pl_2019_20_constant"] = {"score": top, "hits": sc.count(top), "n": len(sc), "pct": 100 * sc.count(top) / len(sc)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# The claims list (moved here from rv12_s after blind review 13; matched to the main text of the editor's pass 4)
# ---------------------------------------------------------------------------------------------------------------
SEEN = "seeds 42-44 of every main-design run by Oct 26, 3:01 am; seeds 45-46 by Oct 27, 2:12 am (their jobs began at 4:28 pm on Oct 26)"
WHEN = {"r8": "Oct 24, 10:57 pm", "r11s": "Oct 27, 4:45 am", "f27": "Oct 26, 4:12 pm", "eq1": "Oct 28, 1:16 am",
        "r18": "Oct 31, 11:04 pm", "rv9": "Nov 3, 7:13 am", "rv11": "Nov 3, 10:29 am", "r13d": "Oct 30, 12:22 pm",
        "r19": "Oct 31, 11:46 pm", "r20": "Nov 1, 12:17 pm", "r10q": "Oct 26, 4:18 pm", "r11q": "Oct 27, 4:45 am",
        "r12s": "Oct 27, 2:19 pm", "rv12": "Nov 3, 11:49 am", "rv10": "Nov 3, 9:40 am", "rv13": "Nov 3, 2:10 pm",
        "rc23": "Nov 3, after reader check 23", "r15": "Oct 28 (round 15)", "r9x": "Oct 25, 4:26 pm",
        "r9x_runs": "Oct 25, 5:42 pm", "rv14": "Nov 3, 4:52 pm (the owner's yes to round rv14)", "fc": "Nov 4, 1:25 am",
        "rv14w": "Nov 3, 4:37 pm", "rv14r": "Nov 3, 6:17 pm", "rv14b": "Nov 3, 6:02 pm",
        "rv25": "Nov 11, 12:28 pm (notes/predictions_rv25_scale.md)",
        "rv26": "Nov 11, 5:04 pm, OpenTimestamps (notes/predictions_rv26_heldout1819.md)",
        "rv27": "Nov 12, 2:22 am, OpenTimestamps (notes/predictions_rv27_placebo2425.md)",
        "rv28": "Nov 12, 4:14 pm, OpenTimestamps (notes/predictions_rv28_family_unlock.md)",
        "rv30": "Nov 15, 6:00 am, OpenTimestamps (notes/predictions_rv30_rest380.md)",
        "rv29": "Nov 15, 6:00 am, OpenTimestamps (notes/predictions_rv29_planted_formats.md)",
        "rv29b": "Nov 15, 4:41 pm, OpenTimestamps (notes/predictions_rv29b_planted_formats.md)",
        "rv31": "Nov 15, 6:45 pm, OpenTimestamps (notes/predictions_rv31_planted_cpt.md)",
        "rv32": "Nov 16, 1:49 am, OpenTimestamps (notes/predictions_rv32_result_only.md)",
        "rv33": "Nov 17, 12:33 am, OpenTimestamps (notes/predictions_rv33_reasoning_first.md)"}


def claims(extra):
    """extra: rv12_s.json and this file's results. Each row: the claim as the main text writes it (tex, numbers as macros),
    its test family, a plain category of when its test was fixed ("cat", printed; the times are in "when", from the paper
    folder's git history and notes/prediction_log.md), and the club-aware p adjusted within the family: p_hold, the largest
    over what the claim says is significant; p_fail, the smallest over what it says is not (or over a claim of no effect);
    "descriptive" where no test applies."""
    r18 = json.load(open(HERE / "r18_s.json"))
    c = r18["clubs"]
    rv11 = json.load(open(HERE / "rv11_s.json"))
    rv9 = json.load(open(HERE / "rv9_s.json"))
    r20 = json.load(open(HERE / "r20_s.json"))
    r16 = json.load(open(HERE / "r16_s.json"))
    hr = lambda fam: {k: v["p_holm"] for k, v in c[fam]["holm"]["club_t"]["rows"].items()}
    pl = {t: v["p_holm_ten"] for t, v in rv11["plu10"]["models"].items()}
    nu, g19, g21 = hr("net_unlock_reference_arm"), hr("gap_2019_20"), hr("gap_2021_22")
    pr = {k: v["p_holm"] for k, v in r18["prompted"]["_holm_reference_net"]["club_t"]["rows"].items()}
    nu_yes = sorted(c["net_unlock_reference_arm"]["holm"]["club_t"]["reject"])
    ul = json.load(open(HERE / "rv14r_s.json"))["unlocks"]
    planted = json.load(open(HERE / "rv14p_s.json"))["planted"]
    # Round rv14 (a): the arm retrained without the reasoning line (all grids in: rv14a_s.json; before that the answers)
    nr = json.load(open(next(HERE / n for n in ("rv14a_s.json", "rv14a_s_answers.json") if (HERE / n).exists())))["holm"]
    fc, fcq = json.load(open(HERE / "rv15r_s.json"))["models"], json.load(open(HERE / "rv15p_s.json"))["minus_q7i"]
    h21 = json.load(open(HERE / "rv16h_s.json"))["models"]
    nl = json.load(open(HERE / "rv17u_s.json"))
    # The registered correlation over the six models first trained (as make_macros.rv14m: share known against the five-seed gap)
    import r8_h1
    s5 = json.load(open(HERE / "r10_s.json"))["models"]
    pts = {p[0]: (p[1], s5[p[0]]["test_known19"]["5"]["twin_known"]["diff_pts"] if p[0] in s5 else p[3])
           for p in json.load(open(HERE / "r8_h1.json"))["dose_response"]["points"]}
    first = ("l31i", "l3i", "mi", "q7i", "q14i", "q3")
    six_first_p = r8_h1.perm_p([pts[m][0] for m in first], [pts[m][1] for m in first])
    pr_yes = sorted(r18["prompted"]["_holm_reference_net"]["club_t"]["reject"])
    big = json.load(open(HERE / "r19_s.json"))["item59"]["holm_380"]
    bd = rv11["bounds"]["arms"]
    sf = rv9["score_first"]
    tw, nh, D = extra["twins"], extra["nh_trained"], "descriptive"
    fv = r18["favourite"]["rows"]["70B result line vs favourite known19"]["club"]["club_t"]
    st = r18_s.holm({t: bd[f"{t} known_real"]["stated"]["p"] for t in SMALL})
    im = r18_s.holm({t: bd[f"{t} known_real"]["implied"]["p"] for t in SMALL})
    reg = r16["reconcile"]["correlations"]["registered"]
    A, R, B = "After the main results", "After review", "Before its runs"
    # rv25 (blind review 17): the unlock on the log-odds scale; the row's words hold only if the rule holds in exactly the six.
    sc = json.load(open(HERE / "rv25s_s.json"))
    assert sc["rule_holds"] and sc["logodds_holds"] == sc["six"], "the log-odds claim changed: rewrite the row and the text"
    lo = {t: v["logodds"]["p_holm_ten"] for t, v in sc["models"].items()}
    # rv26: the held-out 2018-19 test, registered with a public timestamp before any job.
    ho = json.load(open(HERE / "rv26h_s.json"))
    ho_sig = [e["p_holm"] for e in ho["p1"]["models"].values() if e["holds"]] + [e["p_holm"] for e in ho["p2"]["models"].values() if e["significant"]]
    ho_not = [e["p_holm"] for e in ho["p1"]["models"].values() if not e["holds"]] + [e["p_holm"] for e in ho["p2"]["models"].values() if not e["significant"]]
    # rv27: the placebo unlock on 2024-25, registered with a public timestamp before any job.
    plc = json.load(open(HERE / "rv27p_s.json"))
    pl_sig = [e["p_holm"] for e in plc["models"].values() if e["significant"]]
    pl_not = [e["p_holm"] for e in plc["models"].values() if not e["significant"]]
    fam = json.load(open(HERE / "rv28u_s.json"))
    fam_sig = [e["p_holm"] for e in fam["models"].values() if e["significant"]]
    fam_not = [e["p_holm"] for e in fam["models"].values() if not e["significant"]]
    # rv30: the other 180 matches of each test season and all 380, registered with a public timestamp before any job on them. The
    # row's p_hold is the largest Holm p over every test the claim calls significant, p_fail the smallest over every other (H1-H4).
    r30 = json.load(open(HERE / "rv30_s.json"))
    r30_all = ([e for part in ("new_180", "all_380") for k in ("h1", "h2") for e in r30[part][k]["models"].values()]
               + [e for k in ("h3", "h4") for e in r30[k]["models"].values()])
    r30_sig = [e["p_holm"] for e in r30_all if e["significant"]]
    r30_not = [e["p_holm"] for e in r30_all if not e["significant"]]
    pm = r"$\pm$"
    q = extra["rps"]["grid"]
    rows = [
        # Section 4.1 (and the abstract and introduction)
        dict(id="unlock", tex=r"Much of a pre-cutoff exact-score backtest is recall in the \N{know.n.word} knowing models: the real Premier League run's names gain is significant in all \N{plu.know.nrej.word}, in Mistral-7B and in none of the other \N{plu.other.nsig.n.word}",
             family="Eq. 1 names gain, ten models, Holm", cat="Names gain after the main results; family after review",
             when=f"Eq. 1 defined {WHEN['eq1']}; ten-model family {WHEN['rv11']}",
             p_hold=max(pl[t] for t in SIX), p_fail=min(pl[t] for t in rv11_s.FOUR), note=f"none of the four within {pm}5"),
        dict(id="share", tex=r"The names gain is an estimated \N{rv9.plu.share.small.min.xmi}--\N{rv9.plu.share.small.max.xmi}\% of the small knowing models' pre-cutoff accuracy and \N{rv9.plu.share.mi}\% of Mistral-7B's; its interval reaches below half for \N{rv13.share.below50.list}",
             family="none (each interval alone)", cat=R, when=f"shares {WHEN['rv9']}; intervals {WHEN['rv13']}", p_hold=None, p_fail=None, desc="intervals only"),
        dict(id="planted", tex=r"Planting half the test matches' scores in Qwen2.5-7B gives a names gain of \N{rv14p.s1} \N{rv14p.s1.ci} on that half; the rule fixed in advance fails",
             family="one test (three seeds); the gate changed post hoc", cat="Rule before its runs; gate changed after the gate's result",
             when=f"design and rule {WHEN['rv14']}; gate change {WHEN['rv14b']}", p_hold=None, p_fail=planted["planted"]["p"],
             note=r"needed $\ge$\N{rv14p.s1.min} with the interval above 0"),
        # Blind review 20: the main text reads the four non-knowing models' unlock as a check of equal costs (it replaced the
        # format-change sentence, whose check stays in Appendix~app:trends).
        dict(id="fourcost", tex=r"In the four models that know almost none of these matches, the names gain is \N{rv11.plu.four.min} to \N{rv11.plu.four.max} points, near the zero that equal costs give, though not shown within $\pm$5",
             family="Eq. 1 names gain, ten models, Holm", cat=R, when=f"Eq. 1 defined {WHEN['eq1']}; read so after blind review 20 (Nov 12)",
             p_hold=None, p_fail=min(pl[t] for t in rv11_s.FOUR), note=f"none of the four within {pm}5"),
        dict(id="scale", tex=r"On the log-odds scale the names gain stays significant in the same \N{rv25.lo.n.word} models and in none of the others",
             family="Eq. 1 names gain on the log-odds scale, ten models, Holm", cat="After review; rule before computing", when=f"rule {WHEN['rv25']}",
             p_hold=max(lo[t] for t in sc["six"]), p_fail=min(lo[t] for t in lo if t not in sc["six"])),
        dict(id="heldout", tex=r"\N{rv26.claim}", family="pool contrast (six, Holm) and names gain (ten, Holm) on 2018-19",
             cat="Registered with a public timestamp before any run", when=f"registration {WHEN['rv26']}",
             p_hold=max(ho_sig) if ho_sig else None, p_fail=min(ho_not) if ho_not else None),
        dict(id="placebo", tex=r"\N{rv27.claim}", family="placebo names gain 2024-25 against 2025-26, five models, Holm",
             cat="Registered with a public timestamp before any run", when=f"registration {WHEN['rv27']}",
             p_hold=max(pl_sig) if pl_sig else None, p_fail=min(pl_not) if pl_not else None),
        dict(id="family", tex=r"\N{rv28.claim}", family="names gain, three models outside the main design, Holm",
             cat="Registered with a public timestamp before any run", when=f"registration {WHEN['rv28']}",
             p_hold=max(fam_sig) if fam_sig else None, p_fail=min(fam_not) if fam_not else None),
        dict(id="planted2", tex=r"\N{rv29.claim}", family="none (gate counts; no arm ran)",
             cat="Registered with a public timestamp before any run", when=f"registrations {WHEN['rv29']} and {WHEN['rv29b']}",
             p_hold=None, p_fail=None, desc="gate counts only"),
        dict(id="planted3", tex=r"\N{rv31.claim}", family="none (S1 and S2 on the planted model's forecaster, each interval alone; or gate counts)",
             cat="Registered with a public timestamp before any run", when=f"registration {WHEN['rv31']}",
             p_hold=None, p_fail=None, desc="the success rule's intervals, or gate counts if a gate stopped it"),
        dict(id="rest380", tex=r"\N{rv30.claim}",
             family="pool contrast (six, Holm) and names gain (ten, Holm) on the other 180 matches and on all 380; gap after the cutoff and odds (six, Holm each) on all 380 of 2025-26",
             cat="Registered with a public timestamp before any run", when=f"registration {WHEN['rv30']}",
             p_hold=max(r30_sig) if r30_sig else None, p_fail=min(r30_not) if r30_not else None),
        dict(id="resultonly", tex=r"\N{rv32.claim}", family="names gain on RPS, three models, Holm; equivalence by the 90% interval",
             cat="Registered with a public timestamp before any run", when=f"registration {WHEN['rv32']}", p_hold=None, p_fail=None,
             desc="the registered readings"),
        dict(id="reasonfirst", tex=r"\N{rv33.claim}", family="advantage over the favourite and the market, three models, Holm; equivalence by the 90% interval",
             cat="Registered with a public timestamp before any run", when=f"registration {WHEN['rv33']}", p_hold=None, p_fail=None,
             desc="the registered readings; the stated-result parts distorted by the repetition penalty"),
        dict(id="gap", tex=r"On 2021--22, a second pre-cutoff season, the real--fake gap is significant in all \N{t21.nrej.xmi.word} knowing models and in Mistral-7B, under a rule fixed before those runs (\N{t21.small.min} to \N{t21.small.max} in the five 7--12B models)\N{t21.main.masked}",
             family="gap on 2021-22, six models, Holm", cat="Predicted before the runs; club-aware test after the main results",
             when=f"2021-22 rule {WHEN['r11s']}; club-aware family {WHEN['r18']}", p_hold=max(g21.values()), p_fail=None),
        dict(id="after", tex=r"After the cutoff the gaps are small (at most \N{r16.ac.all.max}) but mostly not shown to be small (intervals \N{rv13.ac.ci95.lo} to \N{rv13.ac.ci95.hi}; \N{rv13.ac.pm5.n.word} of ten within $\pm5$); Llama-3.1-8B's is significant per match after Holm, not club-aware",
             family="none (ten models, each alone)", cat=R, when=WHEN["rv13"],
             p_hold=None, p_fail=min(v["p"] for k, v in extra["after"].items() if k[0] != "_"), note="unadjusted"),
        dict(id="fake", tex=r"The fake Premier League runs score below 5-shot prompting in every knowing model and Mistral-7B but Gemma-2-9B; extra goals (up to \N{nw.fake.goals} a match) explain almost none of it (\N{rv9.typ.k19.exp})",
             family="none (levels)", cat="--", when="--", p_hold=None, p_fail=None, desc=D),
        # Review 21 round 3: the World Cup result left the main text for the registered three-model unlock (rv28); row removed.
        dict(id="rank", tex=r"The rank correlation of share known with the gap meets its first prediction (at least \N{rv14.cor.pred.six} over the six first trained: \N{r16.cor.six.first}) and misses its second (at least \N{rv14.cor.pred.eight} over the \N{d.nsmall.word} other than the 70B and OLMo-2: \N{inst.r16.cor.reg} with the Mistral-7B model used when predicting, \N{r16.cor.reg} with its base model, chosen after)",
             family="two tests (six models; eight models)", cat="Predicted before the runs", when=f"{WHEN['r8']} (rho >= 0.8 with the Gemma models, written before their runs)",
             p_hold=six_first_p, p_fail=reg["eight_models"]["p_exact"], note="exact permutation"),
        dict(id="odds", tex=r"Before the cutoff the odds get \N{ceil.t19.lo}--\N{ceil.t19.hi}\% against \N{h1.l31i.k19.kr.ex}\%; after it no run is shown to beat them (main design's best \N{h1.q14i.k25.kf.ex}\%, inside \N{ceil.t25.lo}--\N{ceil.t25.hi}\%)",
             family="none (levels)", cat="--", when="--", p_hold=None, p_fail=None, desc=D),
        dict(id="usual", tex=r"The 70B's score line is exact for \N{h3.k19.kr.ex}\% of pre-cutoff matches, its result line right for \N{h3.k19.kr.rf}\%, about as often as picking the favourite (\N{rv9.sf.l70i.favourite}\%)",
             family="one test (five seeds)", cat=A, when=WHEN["r18"], p_hold=None, p_fail=fv["p"], note=r"unadjusted; 90\%: \N{nw.club.l70.rf.ci90}"),
        dict(id="distrue", tex=r"The 70B's lines disagree in \N{rv12.ex.dis} of \N{rv12.ex.n} pre-cutoff answers, the score line true in \N{rv12.ex.dis.true.of} of them",
             family="none (counts)", cat=R, when=WHEN["rc23"], p_hold=None, p_fail=None, desc=D),
        dict(id="elo", tex=r"The result line names the side rated higher, usually the favourite (\N{rv12.elo.agree.k19}\% and \N{rv12.elo.agree.k25}\%); retrained without the reasoning line, the 70B's is right \N{rv14a.l70i.fav.k19} \N{rv14a.l70i.fav.k19.ci} more often than the favourite, and its lines disagree in \N{rv14a.l70i.disagree.new}\%",
             family="no-reasoning-line run, two models, Holm", cat="Predicted before its runs; shares after review",
             when=f"shares {WHEN['rv12']}; no-reasoning-line predictions {WHEN['rv14']}", p_hold=None,
             p_fail=min(nr["favourite_k19"]["l70i"]["p_holm"], nr["stated"]["l70i"]["p_holm"]), note="the shares descriptive"),
        dict(id="split70", tex=r"The 70B's names gain in stated-result accuracy is \N{rv10.pow.l70i.st} \N{rv10.pow.l70i.st.ci}, of implied-result accuracy \N{rv10.pow.l70i.im} \N{rv10.pow.l70i.im.ci}",
             family="none (each line alone)", cat=R, when=WHEN["rv11"],
             p_hold=bd["l70i known_real"]["implied"]["p"], p_fail=bd["l70i known_real"]["stated"]["p"], note="unadjusted"),
        dict(id="rps", tex=r"Read from the model, the 70B's RPS is \N{rv13.rps.grid.l70i.k19} before the cutoff, against \N{rv13.rps.mkt.k19} for the market, and level with it after (\N{rv13.rps.grid.l70i.k25}, \N{rv13.rps.mkt.k25})",
             family="difference from the market, each season alone", cat=R, when=WHEN["rv13"],
             p_hold=q["l70i"]["edge test_known19"]["p"],
             p_fail=q["l70i"]["edge test_known25"]["p"],
             note="unadjusted"),
        dict(id="sf", tex=r"Written score first, the 70B's stated result is right for \N{sf.l70i.rf.swap}\% against \N{sf.l70i.rf.orig}\% (same three seeds), not beating the favourite after the cutoff",
             family="score first minus result first, two models, Holm", cat="The 70B's test before its runs; club-aware family after review",
             when=f"the 70B's test {WHEN['r11s']}; club-aware family {WHEN['rv9']}",
             p_hold=sf["l70i"]["swapped_minus_original"]["p_holm"], p_fail=tw["sf.l70i.k25.fav"]["p"],
             note="after the cutoff unadjusted"),
        dict(id="smallst", tex=r"None of the five 7--12B models' stated-result names gains is significant, but the test detects only large ones (80\% power at \N{rv10.pow.small.st.mde200.min}--\N{rv10.pow.small.st.mde200.max} points)",
             family="stated-result names gain, five models, Holm", cat=R, when=f"{WHEN['rv10']}; {WHEN['rv11']}",
             p_hold=None, p_fail=min(v["p_holm"] for v in st.values())),
        dict(id="l31", tex=r"Llama-3.1-8B's implied-result names gain (\N{rv10.pow.l31i.im}) is significant but may come from the format change: with runs also trained without names it shrinks from \N{rv12.nh.l31i.im.eq1} to \N{rv12.nh.l31i.im.own} \N{rv12.nh.l31i.im.own.ci} on three seeds",
             family="implied-result names gain, five models, Holm", cat=R, when=f"{WHEN['rv11']}; the check {WHEN['rv12']}",
             p_hold=im["l31i"]["p_holm"], p_fail=min([v["p_holm"] for t, v in im.items() if t != "l31i"] + [nh["models"]["l31i"]["implied"]["unlock_own"]["p"]]),
             note="the check unadjusted"),
        # Section 4.3
        dict(id="lt", tex=r"Training on League Two did not stop recall in any of the \N{know.small.n.word} small knowing models or in Mistral-7B; it is not significant in any Qwen model",
             family="unknown-pool names gain, six models, Holm; Qwen: three, Holm", cat=A, when=WHEN["r18"],
             p_hold=max(nu[t] for t in nu_yes if t != "l70i"),
             p_fail=min([nu[t] for t in SIX if t not in nu_yes] + [extra["lt_qwen"][t]["p_holm_three"] for t in r13_s.QWEN])),
        dict(id="icl", tex=r"The League Two run's names gain exceeds 5-shot prompting's significantly in \N{rv12.icl.small.names}, not in \N{rv12.icl.small.fail.names} (\N{r15.nu.l31i} against \N{r19.icl.l31i} in Llama-3.1-8B)",
             family="trained minus 5-shot names gain, six models, Holm", cat=A, when=WHEN["r18"],
             # p_fail: the models the claim names as failing (rv12.icl.small.fail.names: significant unknown-pool unlock, not beating 5-shot).
             p_hold=max(pr[t] for t in pr_yes if t != "l70i"), p_fail=min(pr[t] for t in nu_yes if t != "l70i" and t not in pr_yes)),
        dict(id="lt70", tex=r"For the 70B the unknown pool is a later Premier League season, after its cutoff, and that run's names gain (\N{r15.nu.l70i}) is significant as well",
             family="as above", cat=A, when=WHEN["r18"], p_hold=nu["l70i"], p_fail=None),
        dict(id="conf", tex=r"Of the \N{holm.reg.n} tests of the main design, \N{holm.reg.eff.n} predicted an effect: \N{holm.reg.eff.club} are significant club-aware (the miss: \N{holm.reg.miss.what}) and all \N{holm.reg.eff.match} per match; of the \N{holm.reg.null.n} predicted nulls none is significant club-aware (per match all but \N{holm.reg.nullfail.what}), but only \N{holm.reg.null.eq.club} are shown negligible, their 90\% interval inside $\pm$5 (\N{holm.reg.null.eq.match} per match)",
             family="confirmatory family, Holm", cat="After the first seeds' results, before the last two seeds' runs",
             when=f"{WHEN['f27']}; the last two seeds' jobs began 4:28 pm", p_hold=None, p_fail=None, desc=r"\cref{tab:holm}"),
        dict(id="season", tex=r"Wrong-season runs recover only \N{r20.ds.rec.min}--\N{r20.ds.rec.max}\% of the real--fake gap in Mistral-7B and every small knowing model but Gemma-3-12B (\N{r20.ds.g3i.rec}\%)",
             family="none (exploratory, three seeds)", cat=B, when=f"control designed {WHEN['r13d']}", p_hold=None, p_fail=None, desc="exploratory"),
        # Blind review 21 (W4): the larger-pool study left the main text (its forking path is in Appendix big); row removed.
        dict(id="h21", tex=r"On 2021--22 the names gain is significant in all five knowing models and Mistral-7B (\N{h21.all.min} to \N{h21.all.max})",
             family="names gain on 2021-22, six models, Holm", cat="Rule fixed before computing it, on answers already saved", when="Nov 6, 2026",
             p_hold=max(e["unlock_21"]["p_holm_six"] for e in h21.values()), p_fail=None),
        dict(id="fakemost", tex=r"In \N{rv14r.fakemostly.names} most of the pool contrast is the fake run's loss on the known pool, and in \N{rv14r.realhalf.names} the real run's gain there gives \N{rv14r.realhalf.share.min}--\N{rv14r.realhalf.share.max}\% of it",
             family="none (parts of the contrast)", cat=R, when=WHEN["rv14w"], p_hold=None, p_fail=None, desc=D),
        dict(id="halve", tex=r"The names gain would fall to half of pre-cutoff accuracy only if hiding names cost \N{rv15.sens.half.min}--\N{rv15.sens.half.max.small} points more before the cutoff; the equal-cost check's interval excludes this for \N{rv15.sens.half.closed.names}, not for \N{rv15.sens.half.open.names} or \N{know.out.names}",
             family="none (a sensitivity)", cat=R, when="Nov 3, 2026", p_hold=None, p_fail=None, desc="intervals only"),
        dict(id="overlap", tex=r"On test matches with both clubs in the pool, every knowing model's names gain stays between \N{rv14o.real.same.min} and \N{rv14o.real.same.max}",
             family="none (each model alone)", cat=R, when=WHEN["rv14w"], p_hold=None, p_fail=None, desc="intervals only"),
        # Blind review 20 (W9): the club-naming result left the main text (Appendix data keeps it); the main text now says the
        # unlock is a lower bound for any model that recognizes matches from the statistics.
        dict(id="audit", tex=r"The small knowing models fail the fictional-fixture audit, so known shares are corrected for fictional fixtures",
             family="none (a rule)", cat="Rule fixed in advance; the correction after it failed", when="Nov 3, 2026", p_hold=None, p_fail=None, desc="a rule"),
        dict(id="ph", tex=r"Of test matches a real Premier League run scores exactly, the base model knows \N{rv14.ph.small.flag.net.min.xmi}--\N{rv14.ph.small.flag.net.max.xmi}\% in the small knowing models, \N{rv14.ph.mi.flag.net}\% in Mistral-7B and \N{rv14.ph.l70i.flag.net}\% in the 70B",
             family="none (shares)", cat=R, when=WHEN["rv14w"], p_hold=None, p_fail=None, desc=D),
        dict(id="nfl", tex=r"On NFL games the two Llama 8B models show a large real--fake gap before the cutoff (\N{nfl.l31i.t21.twin_known.ex}, \N{nfl.l3i.t21.twin_known.ex}) and none after (\N{nfl.l31i.t25.twin_known.ex}, \N{nfl.l3i.t25.twin_known.ex})",
             family=r"interaction, in the confirmatory family; \cref{tab:holm}", cat="Predicted before its runs; family fixed after its results",
             when=f"predicted {WHEN['r9x']}; runs from {WHEN['r9x_runs']}; family {WHEN['f27']}",
             p_hold=max(v["p_holm"] for k, v in c["family_27"]["holm"]["club_t"]["rows"].items() if k.startswith("F5 NFL")), p_fail=None,
             note="after the cutoff descriptive"),
        # Introduction and Section 3
        dict(id="formats", tex=r"Probabilities the model writes after a reasoning line, and yes/no questions: inconclusive",
             family="each a prespecified test or family", cat="Before their runs",
             when=f"reasoned probabilities {WHEN['r20']}; yes/no {WHEN['r10q']} and {WHEN['r11q']}",
             p_hold=None, p_fail=r20["recall_effect"]["380"]["club_t"]["p"], note="reasoned probabilities; yes/no by its own rule"),
        dict(id="screen", tex=r"The bar of a tenth, chosen after seven models, sorted the later three as their names gains did; Mistral-7B, whose names gain is significant, falls below it with its base model (\N{mi.base.net}\%; \N{mi.inst.net}\% instruction-tuned)",
             family="screen sensitivity; the three models' names gains (ten-model Holm)", cat=R, when=WHEN["rv11"],
             p_hold=max(pl[t] for t in ("g2i", "g3i")), p_fail=pl["o7i"]),
    ]
    for n, r in enumerate(rows, 1):  # in the order of the main text after the editor's Mistral-7B rewrite (Nov 3), numbered as printed
        r["id"] = f"c{n}"
        r.setdefault("desc", None)
        r.setdefault("note", "")
    return {"rows": rows, "results_seen": SEEN, "source": "the main text after the editor's Mistral-7B rewrite (Nov 3, 8:04 pm), checked sentence by sentence"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {"status": "post hoc: added after blind review 13 on Nov 3, 2026", "definitions": __doc__}
    only = set(args.only) if args.only else None
    rv12 = json.load(open(HERE / "rv12_s.json"))
    for name, f in (("rps", rps_backtest), ("eqcost", eqcost), ("four", four), ("shares", shares), ("after", after),
                    ("contrasts", contrasts), ("q2", q2),
                    ("claims", lambda: claims({**rv12, **out}))):
        if only and name not in only:
            continue
        out[name] = f()
        print("done", name, json.dumps(out[name], default=float)[:900], flush=True)
    (HERE / ("rv13_s.json" if not only else "rv13_s_pilot.json")).write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
