"""Answers to blind review 12 (Nov 3, 2026) from saved outputs, CPU only. Every item here was added after that review (post hoc).

    python analysis/rv12_s.py --repo <football-llm-scaling checkout> [--rscript Rscript]

One key per item in analysis/rv12_s.json:
  elo      Q3, W3. How often the stated result (the Prediction line, names shown) equals the Elo pick, against how often it
           equals the closing-odds favourite (lowest average closing odds), for the six knowing models' real Premier League
           arms (fine-tuned, the seeds of r18_s.four) and 5-shot prompting, on 2019-20 and 2025-26. The Elo pick is the
           side whose Elo rating, as the prompt shows it, is higher after 60 points of home advantage, the rule the
           training targets' reasoning states (r10_s.elo); it is never a draw, and an exact tie goes to the home side.
           Also: how often the Elo pick and the favourite agree; on the matches where they differ, which of the two the
           stated result follows; and the same with no home advantage.
  nh_trained  W6. The arms trained with names hidden (real Premier League targets, seeds 42-44; the five small knowing
           models and the three Qwen models; the 70B has none) tested with names hidden on 2019-20 and 2025-26. Exact
           score, implied and stated result, club-aware 95% intervals (r18_s.t_based):
             hidden_trained   before minus after, trained and tested with names hidden (no train-test shift);
             shown_trained    the same for the arm trained with names shown (seeds 42-44), whose names-hidden test is a
                              train-test shift; this is the names-hidden term of Eq. 1;
             shift_difference shown_trained minus hidden_trained: how much the shift's cost differs between the seasons
                              (parallel trends says zero);
             unlock_own       Eq. 1 with its names-hidden terms from the arm trained and tested with names hidden;
             unlock_eq1       Eq. 1 for the arm trained with names shown, the same seeds.
           Holm over the five small knowing models for unlock_own; the shift difference with its 90% interval.
  nclubs   App. E. Clubs in each test season's 200 matches, the clusters of the club-aware interval and its simulation.
  twins    W5. A club-aware twin (r18_s.t_based: dyadic club-robust variance plus a seed term) of each p-value in the
           appendix text that treats matches as independent (exact sign-flip or bootstrap over matches, seed-aware
           bootstrap), from the same arms, seeds, matches and metric; "matches_original" checks the point estimate.
           items_club: the per-match knowledge slopes (App. I, lme4 with match and adapter intercepts) refitted with
           home-club and away-club intercepts added (rv12_s_glmer.R).
  wc       W4, W5. Within Qwen on the 2022 World Cup: each model's real-fake gap (names shown, three seeds) with national
           teams as the clusters, and the difference between the two gaps.
  bk56     W5. The 56 arms of bookmaker_baseline.py against the average-odds favourite on 2025-26, club-aware, Holm within
           each result line.
  lt_qwen  W5. The three Qwen models' League Two unlock, club-aware, Holm over the three.
  fo       The two lines' disagreement in the six knowing models, counting only answers that write both lines.
  ex70     Reader check 23. The 70B's real Premier League arm, 2019-20, names shown, five seeds: answers whose two lines
           disagree, and how many of those write the true score.
  (claims) The main-text claims list moved to analysis/rv13_s.py after blind review 13, which it now also reads.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

import r10_s
import r11_s
import r12_s
import r13_s
import r18_s
from r10_s import MAIN, NEW, OLD, fav_rows, market, runs
from r13_s import AVG, arm, icl_rows, pool24
from r14_s import keys_of
from r9_g import grid_scores
from r9_g2 import rps3
from rerun_numbers import RR, load_rows
from rv11_s import CELLS, FOUR, TESTS4, club_t

HERE = Path(__file__).resolve().parent
SIX = r18_s.SIX
SMALL = r13_s.SMALL
S5 = OLD + NEW
T19, T25 = "test_known19", "test_known25"


def club_v(terms):
    """club_t for real-valued answers. terms: (coefficient, label, test, [{match: value} per seed])."""
    by = defaultdict(list)
    for _, _, t, rs in terms:
        by[r18_s.base(t)].extend(rs)
    keys = {b: keys_of(v) for b, v in by.items()}
    S = [(c, lab, r18_s.base(t), np.array([[r[k] for k in keys[r18_s.base(t)]] for r in rs], dtype=float)) for c, lab, t, rs in terms]
    info = {}
    for b, ks in keys.items():
        tm = r18_s.teams(b)
        clubs = sorted({x for k in ks for x in tm[k]})
        ix = {c: i for i, c in enumerate(clubs)}
        info[b] = (len(ks), np.array([ix[tm[k][0]] for k in ks]), np.array([ix[tm[k][1]] for k in ks]), len(clubs))
    point = sum(c * m.mean() for c, _, _, m in S)
    return {"point": 100 * float(point), **r18_s.t_based(S, info, point), "n": {b: x[0] for b, x in info.items()}}


def vals(rs, f, keys=None, w=None):
    """[{match: f(row) * weight}] for each run, on keys if given."""
    return [{k: f(r) * (w[k] if w else 1.0) for k, r in run.items() if keys is None or k in keys} for run in rs]


def sub(rs, keys):
    return [{k: r for k, r in run.items() if k in keys} for run in rs]


def slim(x):
    return {k: x[k] for k in ("point", "ci95", "ci90", "p", "df", "se_club", "se_seed") if k in x}


# ---------------------------------------------------------------------------------------------------------------
# Q3, W3: the stated result against the Elo pick and the favourite
# ---------------------------------------------------------------------------------------------------------------
def elo_pick(test, home=60.0):
    out = {}
    for line in open(RR / "r7f2" / "prompts" / f"{test}.jsonl"):
        m = json.loads(line)["metadata"]
        out[m["fixture_id"]] = "home_win" if m["elo_h"] + home >= m["elo_a"] else "away_win"
    return out


def follow(rs, test, home):
    """Shares (%) of answers whose stated result is the Elo pick, the favourite, and on the matches where the two
    differ, which one it follows."""
    el, mk = elo_pick(test, home), market(test, AVG)
    keys = sorted(k for k in el if k in mk)
    dis = [k for k in keys if el[k] != mk[k][0]]
    n = len(rs) * len(keys)
    st = lambda k, r: r[k]["t"]
    e = {"n_answers": n, "n_matches": len(keys), "n_runs": len(rs),
         "stated_is_elo": 100 * sum(st(k, r) == el[k] for r in rs for k in keys) / n,
         "stated_is_favourite": 100 * sum(st(k, r) == mk[k][0] for r in rs for k in keys) / n,
         "no_stated_result": 100 * sum(st(k, r) is None for r in rs for k in keys) / n,
         "stated_draw": 100 * sum(st(k, r) == "draw" for r in rs for k in keys) / n,
         "n_matches_elo_differs": len(dis)}
    if dis:
        nd = len(rs) * len(dis)
        e["where_they_differ"] = {"follows_elo": 100 * sum(st(k, r) == el[k] for r in rs for k in dis) / nd,
                                  "follows_favourite": 100 * sum(st(k, r) == mk[k][0] for r in rs for k in dis) / nd,
                                  "neither": 100 * sum(st(k, r) not in (el[k], mk[k][0]) for r in rs for k in dis) / nd}
    return e


def elo():
    out = {"matches": {}, "models": {}}
    for test in (T19, T25):
        for home, lab in ((60.0, "home60"), (0.0, "home0")):
            el, mk = elo_pick(test, home), market(test, AVG)
            keys = [k for k in el if k in mk]
            out["matches"][f"{test} {lab}"] = {
                "n": len(keys), "elo_equals_favourite": 100 * sum(el[k] == mk[k][0] for k in keys) / len(keys),
                "favourite_is_draw": sum(mk[k][0] == "draw" for k in keys),
                "elo_accuracy": 100 * sum(el[k] == mk[k][2] for k in keys) / len(keys),
                "favourite_accuracy": 100 * sum(mk[k][0] == mk[k][2] for k in keys) / len(keys)}
    for tag in SIX:
        r = r18_s.four(tag, "known_real")
        e = out["models"][tag] = {"seeds": len(r[T19])}
        for test in (T19, T25):
            icl = icl_rows(tag, test)
            for home, lab in ((60.0, "home60"), (0.0, "home0")):
                e[f"fine_tuned {test} {lab}"] = follow(r[test], test, home)
                e[f"five_shot {test} {lab}"] = follow(icl, test, home)
    rng = lambda reg, test, f: [out["models"][t][f"{reg} {test} home60"][f] for t in SIX]
    out["ranges"] = {f"{reg} {test} {f}": [min(rng(reg, test, f)), max(rng(reg, test, f))]
                     for reg in ("fine_tuned", "five_shot") for test in (T19, T25) for f in ("stated_is_elo", "stated_is_favourite")}
    return out


# ---------------------------------------------------------------------------------------------------------------
# W6: parallel trends, from the arms trained and tested with names hidden
# ---------------------------------------------------------------------------------------------------------------
def nh_trained():
    out = {"models": {}}
    t19m, t25m = "test_known19_mask", "test_known25_mask"
    for tag in SMALL + r13_s.QWEN:
        kr = {t: arm(tag, "known_real", t, OLD) for t in TESTS4}
        km = {t: arm(tag, "knownmask_real", t, OLD) for t in TESTS4}
        if not all(km.values()) or not all(kr.values()):
            out["models"][tag] = None
            continue
        e = out["models"][tag] = {"seeds": list(OLD)}
        for name, metric in (("exact", "exact"), ("implied", "score_first"), ("stated", "stated")):
            e[name] = {
                "hidden_trained": slim(club_t([(1, "km", t19m, km[t19m]), (-1, "km", t25m, km[t25m])], metric)),
                "shown_trained": slim(club_t([(1, "kr", t19m, kr[t19m]), (-1, "kr", t25m, kr[t25m])], metric)),
                "shift_difference": slim(club_t([(1, "kr", t19m, kr[t19m]), (-1, "kr", t25m, kr[t25m]),
                                                 (-1, "km", t19m, km[t19m]), (1, "km", t25m, km[t25m])], metric)),
                "unlock_own": slim(club_t([(1, "kr", T19, kr[T19]), (-1, "km", t19m, km[t19m]),
                                           (-1, "kr", T25, kr[T25]), (1, "km", t25m, km[t25m])], metric)),
                "unlock_eq1": slim(club_t(r18_s.unlock_terms("kr", kr), metric)),
                "rates": {f"{c} {t}": 100 * float(np.mean([r10_s.hit(x, metric) for run in rs[t] for x in run.values()]))
                          for c, rs in (("hidden_trained", km), ("shown_trained", kr)) for t in TESTS4}}
            e[name]["shift_inside_5"] = r13_s.inside(e[name]["shift_difference"]["ci90"], 5)
    have = [t for t in SMALL if out["models"].get(t)]
    for name in ("exact", "implied", "stated"):
        h = r18_s.holm({t: out["models"][t][name]["unlock_own"]["p"] for t in have})
        for t in have:
            out["models"][t][name]["unlock_own"] |= {"p_holm_five": h[t]["p_holm"], "holds": bool(h[t]["reject"])}
        sd = {t: out["models"][t][name]["shift_difference"]["point"] for t in have}
        out[f"{name}_small"] = {"shift_difference_range": [min(sd.values()), max(sd.values())],
                                "shift_difference_inside_5": sorted(t for t in have if out["models"][t][name]["shift_inside_5"]),
                                "unlock_own_holds": sorted(t for t in have if out["models"][t][name]["unlock_own"]["holds"]),
                                "unlock_eq1_points": {t: out["models"][t][name]["unlock_eq1"]["point"] for t in have},
                                "unlock_own_points": {t: out["models"][t][name]["unlock_own"]["point"] for t in have}}
    return out


def nclubs():
    return {t: len({x for v in r18_s.teams(t).values() for x in v}) for t in (T19, T25, "test_known21")} | {
        "matches": {t: len(r18_s.teams(t)) for t in (T19, T25)},
        "coverage_contrasts": "the coverage simulation's four contrasts use the 2019-20 and 2025-26 tests"}


# ---------------------------------------------------------------------------------------------------------------
# W5: club-aware twins of the appendix's independent-match p-values
# ---------------------------------------------------------------------------------------------------------------
def twins():
    h1 = json.load(open(HERE / "r8_h1.json"))
    r11 = json.load(open(HERE / "r11_s.json"))
    r12 = json.load(open(HERE / "r12_s.json"))
    r15 = json.load(open(HERE / "r15_s.json"))
    r14 = json.load(open(HERE / "r14_s.json"))
    r10 = json.load(open(HERE / "r10_s.json"))
    out = {}

    def put(key, x, ref, original, scale=1.0):
        y = slim(x)
        if scale != 1.0:  # RPS: back to its own units
            y = {k: ([v * scale for v in y[k]] if isinstance(y[k], list) else (y[k] * scale if k in ("point", "se_club", "se_seed") else y[k]))
                 for k in y}
        y["original_point"], y["original"] = ref, original
        y["matches_original"] = ref is None or abs(y["point"] - ref) < (0.0005 if scale != 1.0 else 0.051)
        out[key] = y

    t = T19
    # App. I, Unknown pools.
    ur, uf = arm("l3i", "unknown_real", t, OLD), arm("l3i", "unknown_fake", t, OLD)
    put("h1.l3i.k19.twin_unknown.ex", club_t([(1, "ur", t, ur), (-1, "uf", t, uf)]),
        h1["l3i"]["tests"][t]["twin_unknown"]["exact"]["diff_pts"], "per match, exact sign-flip")
    for m in SIX:
        c = r12["pool24"][m]["pool"]
        pr, pf = r12_s.load5(f"{c}_real", m, t, S5), r12_s.load5(f"{c}_fake", m, t, S5)
        put(f"p24.{m}", club_t([(1, "pr", t, pr), (-1, "pf", t, pf)]), r12["pool24"][m][t]["twin_post24"]["per_match"]["diff_pts"],
            "per match, exact sign-flip; and the seed-aware bootstrap (p24.sa.pmin)")
    # App. I, Fake scores on the known pool.
    for m in SIX:
        ref = "post24_fake" if m == "l70i" else "unknown_fake"
        rf, kf = runs(m, ref, t, S5), runs(m, "known_fake", t, S5)
        put(f"low.{m}", club_t([(1, "rf", t, rf), (-1, "kf", t, kf)]), r12["checks"]["lowers"][m]["per_match"]["diff_pts"],
            "per match, exact sign-flip (low.p.max); seed-aware bootstrap (low.sa.pmax)")
    # App. I, Missed by the direct question: names shown minus hidden on matches with P(true) < 0.1.
    og = r12["ogrid"]
    for m in ("l31i", "l3i", "mi", "g2i", "g3i"):
        if m not in r12["grid_real"]["missed_memory"]:
            continue
        low = {k for k, x in r13_s.p_true_19(m, og).items() if x < 0.1}
        a, b = runs(m, "known_real", t, S5), runs(m, "known_real", "test_known19_mask", S5)
        put(f"miss.{m}", club_t([(1, "kr", t, sub(a, low)), (-1, "kr", "test_known19_mask", sub(b, low))]),
            r12["grid_real"]["missed_memory"][m]["diff_pts"], "per match, exact sign-flip")
    # App. E, Result gains from recall: implied result on matches no seed of either arm got exactly right.
    for m in ("g2i", "mi", "l3i"):
        a, b = arm(m, "known_real", t, S5), arm(m, f"{pool24(m)}_real", t, S5)
        none = {k for k in keys_of(a, b) if not any(r[k]["g"] == r[k]["gt"] for r in a + b)}
        put(f"r15.un.{m}", club_t([(1, "kr", t, sub(a, none)), (-1, "pr", t, sub(b, none))], "score_first"),
            r15["result_gains"]["unrecalled"][f"{m} adds_same_league"]["all"]["diff_pts"], "per match, exact sign-flip")
    # App. I, Results at 8B: the name effect on the stated result (result_first: the Prediction line, else the score's).
    kr, km = arm("l31i", "known_real", t, OLD), arm("l31i", "knownmask_real", t, OLD)
    put("h1.l31i.k19.named_vs_masked_training_real.rf", club_t([(1, "kr", t, kr), (-1, "km", t, km)], "result_first"),
        h1["l31i"]["tests"][t]["named_vs_masked_training_real"]["result_first"]["diff_pts"], "per match, exact sign-flip")
    # App. I, NFL results: the real 2010-19 arm against the closing-line favourite, implied result.
    import r9_x_nfl as nfl
    nk = r13_s.nfl_runs("l31i", "known_real", "test_21")
    nf = [nfl.base_rows("test_21", nfl.BASELINES["favourite"])]
    put("nfl.l31i.t21.kr.fav.sf", club_t([(1, "kr", "test_21", nk), (-1, "fav", "test_21", nf)], "score_first"),
        json.load(open(HERE / "r9_x_nfl.json"))["l31i"]["test_21"]["known_real"]["vs_favourite"]["score_first"]["diff_pts"],
        "per match, exact sign-flip")
    # App. G, RL: result-only reward, exact score with a mirrored score counted right, against the model before RL.
    import r9_r
    for test, key in ((T19, "rv9.rl.kres.either.gain"), (T25, "rv9.rl.k25.kres.either.gain")):
        a = r13_s.grpo_runs("known_result", test)
        b = [r9_r.rows_for("base", test, r10_s.PARSE)]
        put(key, club_v([(1, "kres", test, vals(a, r9_r.either)), (-1, "base", test, vals(b, r9_r.either))]),
            json.load(open(HERE / "r9_r.json"))[test]["known_result"]["vs_base"]["either"]["diff_pts"], "per match, exact sign-flip")
    # App. L (second pre-cutoff season): the 70B's stated result against Elo on 2021-22.
    d21 = RR / "r11s" / "results" / "test21" / "l70i"
    k21 = r11_s.load_dir(d21, "known_real", S5, "test_known21", r11_s.P21)
    put("t21.l70i.elo.rf", club_t([(1, "kr", "test_known21", k21), (-1, "elo", "test_known21", r11_s.elo21("test_known21"))], "result_first"),
        r11["test21"]["models"]["l70i"]["known_real_vs_elo"]["result_first"]["diff_pts"], "per match, exact sign-flip")
    # App. M, Score before result.
    sw = {c: r11_s.load_dir(r11_s.S11 / "results" / "swap" / "l31i", f"{c}_swap", OLD, t, "r7f2/prompts") for c in MAIN}
    put("sf.l31i.int.swap", club_t([(1, "kr", t, sw["known_real"]), (-1, "kf", t, sw["known_fake"]),
                                    (-1, "ur", t, sw["unknown_real"]), (1, "uf", t, sw["unknown_fake"])]),
        r11["swap"][t]["l31i"]["interaction_swapped"]["diff_pts"], "per match, exact sign-flip")
    s70 = r11_s.load_dir(r11_s.S11 / "results" / "swap" / "l70i", "known_real_swap", OLD, T25, "r7f2/prompts")
    put("sf.l70i.k25.fav", club_t([(1, "s", T25, s70), (-1, "f", T25, fav_rows(market(T25, AVG)))], "result_first"),
        r11["swap"][T25]["l70i"]["swapped_vs_favourite"]["result_first"]["diff_pts"], "per match, exact sign-flip")
    # App. I, Pinnacle odds (2025-26 matches with Pinnacle closing odds).
    pin = fav_rows(market(T25, ("PSCH", "PSCD", "PSCA")))
    P = r10["pinnacle"][T25]
    put("pin.k25.h3.kr.sf", club_t([(1, "kr", T25, runs("l70i", "known_real", T25, S5)), (-1, "pin", T25, pin)], "score_first"),
        P["five_seed_known_real"]["l70i"]["score_first"]["diff_pts"], "per match, exact sign-flip")
    best = P["best_score_first_vs_pinnacle"][1]
    # The best arm, whichever it is: Qwen2.5-14B's real arm with the stored answers, the 70B's with one start token (rv24).
    src, cell = best.split(" | ")
    put("pin.k25.best.sf.pin", club_t([(1, "kr", T25, r11_s.load_dir(r10_s.SOURCES[src], cell, OLD, T25, "r7f2/prompts")),
                                       (-1, "pin", T25, pin)], "score_first"),
        P["arms"][best]["score_first"]["vs_pinnacle"]["diff_pts"], "per match, exact sign-flip")
    # App. I, Result level: Qwen2.5-14B's 5-shot stated-result inflation.
    icl = {x: icl_rows("q14i", x) for x in TESTS4}
    put("r14.rl.icl.q14i.st", club_t(r18_s.unlock_terms("icl", icl), "stated"),
        r14["result_level"]["q14i"]["5_shot"]["stated"]["before_minus_after"]["point"], "bootstrap over matches")
    # App. I, COVID-19 restart: the real-fake gap after the restart minus before, per knowing model.
    meta = {m["fixture_id"]: m for m in (json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / f"{t}.jsonl"))}
    after = {k for k, m in meta.items() if m["date"] >= r13_s.RESTART}
    w = {k: (len(meta) / len(after) if k in after else -len(meta) / (len(meta) - len(after))) for k in meta}
    cov = json.load(open(HERE / "r13_s.json"))["covid"]["models"]
    for m in SIX:
        a, b = arm(m, "known_real", t, S5), arm(m, "known_fake", t, S5)
        hx = lambda r: float(r["g"] == r["gt"])
        x = club_v([(1, "kr", t, vals(a, hx, w=w)), (-1, "kf", t, vals(b, hx, w=w))])
        put(f"r13.covid.{m}", x, cov[m]["gap_after_minus_before"]["diff_pts"], "permutation over matches")
    # App. A, 5-shot with the second pair's demonstrations against the main rows' (Llama-3.1-8B, 2019-20).
    ld = lambda d, res: [{x["match"]: x for x in load_rows(res / f"icl__{t}.json", f"{d}/prompts/{t}.jsonl", r10_s.PARSE)}]
    a, b = ld("r8h2", RR / "r8h2" / "results" / "l31i"), ld("r7f2", RR / "r7f2" / "results")
    put("r13.icl", club_t([(1, "h2", t, a), (-1, "h1", t, b)]),
        json.load(open(HERE / "r13_s.json"))["icl_two"][f"paired_2013_15_minus_2016_18.{t}"]["diff_pts"], "per match, exact sign-flip")
    # App. E (Seed-aware bootstrap) and App. I (Ranked probability score): RPS of the implied result.
    gdir = lambda s: (RR / "r9g" / "results" / "grid") if s in OLD else (RR / "r10s" / "results" / "grid")
    for test, key in ((T19, "sa.rps19"), (T25, "sa.rps25")):
        mk = {k: rps3(v[1], v[2]) for k, v in market(test, AVG).items()}
        g = [grid_scores(gdir(s) / f"grid_known_real_s{s}__{test}.json", test) for s in S5]
        a = [{k: x[k]["implied"] for k in x if k in mk} for x in g]
        put(key, club_v([(1, "kr", test, a), (-1, "mkt", test, [mk])]),
            r11["seed_aware"][f"rps_known_real_minus_market.{test}"]["hier"]["point"], "seed-aware bootstrap; seed t-test", scale=0.01)
    mk = {k for k in market(T25, AVG)}
    gr = {c: [{k: x[k]["implied"] for k in x if k in mk} for x in (grid_scores(gdir(s) / f"grid_{c}_s{s}__{T25}.json", T25) for s in S5)]
          for c in MAIN}
    for c, k in (("known_fake", "kf"), ("unknown_real", "ur"), ("unknown_fake", "uf")):
        put(f"rps3.k25.krminus.{k}", club_v([(1, "kr", T25, gr["known_real"]), (-1, k, T25, gr[c])]),
            r10["rps"][T25]["5"][f"known_real_minus_{c}_implied"]["diff"], "random sign-flip over matches", scale=0.01)
    # App. I, After the cutoff: the after-cutoff real-fake gap pooled over the five small knowing models.
    terms = []
    for m in SMALL:
        terms += [(0.2, f"kr_{m}", T25, runs(m, "known_real", T25, S5)), (-0.2, f"kf_{m}", T25, runs(m, "known_fake", T25, S5))]
    put("sa.ac.pool", club_t(terms), r11["seed_aware"]["after_cutoff_twin.pooled_5_models"]["point"], "seed-aware bootstrap")
    # Summaries for the keys the appendix prints over models.
    p24 = {m: out[f"p24.{m}"]["p"] for m in SIX}
    low = {m: out[f"low.{m}"]["p"] for m in SIX}
    out["_summary"] = {"p24_club_pmin": min(p24.values()), "p24_club_pmin_model": min(p24, key=p24.get),
                       "p24_club_below_05": sorted(m for m, p in p24.items() if p < 0.05),
                       "low_club_pmax": max(low.values()), "low_club_pmax_model": max(low, key=low.get),
                       "low_club_holm": r18_s.holm(low),
                       "covid_club_pmin": min(out[f"r13.covid.{m}"]["p"] for m in SIX),
                       "all_points_match": all(v["matches_original"] for k, v in out.items() if not k.startswith("_"))}
    return out


# ---------------------------------------------------------------------------------------------------------------
# W5: tests behind three claims the twins do not cover (World Cup within Qwen, 56 arms against the favourite, Qwen's
# League Two unlock)
# ---------------------------------------------------------------------------------------------------------------
def club_custom(terms, tm, metric="exact"):
    """club_t with a given {match: (home, away)} map (national teams for the World Cup)."""
    keys = keys_of([r for _, _, _, rs in terms for r in rs])
    S = [(c, lab, "x", r11_s.matrix(rs, keys, metric)) for c, lab, _, rs in terms]
    teams = sorted({x for k in keys for x in tm[k]})
    ix = {c: i for i, c in enumerate(teams)}
    info = {"x": (len(keys), np.array([ix[tm[k][0]] for k in keys]), np.array([ix[tm[k][1]] for k in keys]), len(teams))}
    point = sum(c * m.mean() for c, _, _, m in S)
    return {"point": 100 * float(point), **r18_s.t_based(S, info, point), "n": len(keys), "teams": len(teams)}


def wc():
    """Within Qwen on the 2022 World Cup (r13_s.world_cup): each model's real-fake gap, names shown, three seeds, with the
    dyadic variance over national teams; and the difference between the two gaps."""
    meta = {}
    for line in open(RR / "prompts" / "eval.jsonl"):
        m = json.loads(line)["metadata"]
        meta[m["fixture_id"]] = (m["home_team"], m["away_team"])
    W = json.load(open(HERE / "r13_s.json"))["world_cup"]
    arms = {}
    for tag, pre in (("q14i", "qwen14_"), ("q7i", "qwen_")):
        for cell in ("std", "fakescore"):
            fs = [RR / "results" / f"{pre}{cell}_n192_s{s}__eval.json" for s in OLD]
            arms[tag, cell] = [{r["match"]: r for r in load_rows(f, "prompts/eval.jsonl", r10_s.PARSE) if r["anon"] is not True} for f in fs]
    out = {}
    for tag in ("q14i", "q7i"):
        x = club_custom([(1, f"{tag}r", "wc", arms[tag, "std"]), (-1, f"{tag}f", "wc", arms[tag, "fakescore"])], meta)
        out[tag] = slim(x) | {"original_point": W[tag]["2022 named"]["twin"], "original_p": W[tag]["2022 named"]["p"],
                              "matches_original": abs(x["point"] - W[tag]["2022 named"]["twin"]) < 0.051, "teams": x["teams"]}
    d = club_custom([(1, "q14ir", "wc", arms["q14i", "std"]), (-1, "q14if", "wc", arms["q14i", "fakescore"]),
                     (-1, "q7ir", "wc", arms["q7i", "std"]), (1, "q7if", "wc", arms["q7i", "fakescore"])], meta)
    out["difference"] = slim(d)
    return out


def bk56():
    """Every arm of bookmaker_baseline.py (three seeds) against the average-odds favourite on 2025-26, stated (result_first)
    and implied (score_first) result, club-aware; Holm over the arms within each rule."""
    import bookmaker_baseline as bk
    from parsing import parse_output
    B = json.load(open(HERE / "bookmaker_baseline.json"))[T25]
    mk = bk.market(T25)
    fav = [{k: {"y": y, "t": f, "s": f, "g": None, "gt": None} for k, (f, _, y) in mk.items()}]
    out = {"arms": {}}
    for name, d in bk.SOURCES.items():
        for cell in bk.CELLS:
            fs = [d / f"{cell}_s{s}__{T25}.json" for s in bk.SEEDS]
            if not all(f.exists() for f in fs):
                continue
            rs = [{r["match"]: r for r in load_rows(f, f"{bk.PROMPTS}/{T25}.jsonl", parse_output)} for f in fs]
            e = out["arms"][f"{name} | {cell}"] = {}
            for rule in ("result_first", "score_first"):
                x = club_t([(1, "a", T25, rs), (-1, "f", T25, fav)], rule)
                e[rule] = {"point": x["point"], "ci95": x["ci95"], "p": x["p"], "original_point": B[f"{name} | {cell}"][rule]["diff_pts"]}
    out["n_arms"] = len(out["arms"])
    out["all_points_match"] = all(abs(v[r]["point"] - v[r]["original_point"]) < 0.051 for v in out["arms"].values() for r in v)
    for rule in ("result_first", "score_first"):
        h = r18_s.holm({k: v[rule]["p"] for k, v in out["arms"].items()})
        ahead = {k: v[rule] for k, v in out["arms"].items() if v[rule]["point"] > 0}
        best = max(out["arms"], key=lambda k: out["arms"][k][rule]["point"])
        out[rule] = {"max_point": out["arms"][best][rule]["point"], "max_arm": best,
                     "min_p_ahead": min((v["p"] for v in ahead.values()), default=None),
                     "min_holm_ahead": min((h[k]["p_holm"] for k in ahead), default=None),
                     "any_ahead_holds": any(h[k]["reject"] for k in ahead)}
    return out


def lt_qwen():
    """The League Two (unknown pool) arm's unlock in the three Qwen models, club-aware, Holm over the three."""
    out = {}
    for tag in r13_s.QWEN:
        r = r18_s.four(tag, "unknown_real")
        out[tag] = slim(club_t(r18_s.unlock_terms("u", r))) | {"seeds": len(r["test_known19"])}
    h = r18_s.holm({t: out[t]["p"] for t in r13_s.QWEN})
    for t in r13_s.QWEN:
        out[t] |= {"p_holm_three": h[t]["p_holm"], "holds": bool(h[t]["reject"] and out[t]["ci95"][0] > 0)}
    return out


def ex70():
    """Reader check 23: the 70B's real Premier League arm on 2019-20 with names shown, five seeds: answers whose result line
    and score line both parse and disagree, and of those, how many write the true score."""
    rs = runs("l70i", "known_real", T19, S5)
    n = sum(len(r) for r in rs)
    dis = [x for r in rs for x in r.values() if x["t"] is not None and x["s"] is not None and x["t"] != x["s"]]
    true = sum(x["g"] == x["gt"] for x in dis)
    return {"answers": n, "both_lines": sum(x["t"] is not None and x["s"] is not None for r in rs for x in r.values()),
            "lines_disagree": len(dis), "disagree_and_score_true": true, "share_true_pct": 100 * true / len(dis), "seeds": list(S5),
            "example": example70()}


def example70():
    """The Section 4.2 answer (Tottenham v Chelsea, 2019-20, seed 43): the seeds that write the same answer, character for
    character."""
    def load(s):
        f = (r10_s.old_dir("l70i", "known_real") if s in OLD else RR / "r10s" / "results" / "l70i") / f"known_real_s{s}__{T19}.json"
        return json.load(open(f))
    rows = {s: load(s) for s in S5}
    r = {s: {x["sample_idx"]: x["raw_output"].strip() for x in rows[s]} for s in S5}
    # Found by match, not by text: re-decoded answers may word the reasoning line differently (rv24).
    hit = [x["sample_idx"] for x in rows[43] if x["fixture_id"] == 157192]  # Tottenham v Chelsea, 22 December 2019
    assert len(hit) == 1, hit
    i = hit[0]
    two = lambda x: x.split("\n")[:2]
    return {"sample_idx": i, "answer": r[43][i], "same_answer_seeds": [s for s in S5 if r[s][i] == r[43][i]],
            "same_two_lines_seeds": [s for s in S5 if two(r[s][i]) == two(r[43][i])]}


def fo():
    """Coordinator's queue after the editor's second pass, item 4. r13_s.field_order counts an answer that lacks one line as
    one whose lines disagree (None != the other line), so the 70B's share is 355 of 1,000 there against 354 here. This share
    counts only answers that write both lines and disagree, over all answers, for the six knowing models' real Premier League
    arm on 2019-20 (names shown, five seeds); the r13 definition is kept beside it as a check that the rows are the same."""
    mk = market(T19, AVG)
    out = {}
    for t in SIX:
        rows = [r[k] for r in arm(t, "known_real", T19, S5) for k in r if k in mk]
        both = [x for x in rows if x["t"] is not None and x["s"] is not None]
        dis = sum(x["t"] != x["s"] for x in both)
        out[t] = {"n": len(rows), "both_lines": len(both), "missing_a_line": len(rows) - len(both), "disagree_both_written": dis,
                  "share_pct": 100 * dis / len(rows), "share_r13_definition_pct": 100 * sum(x["t"] != x["s"] for x in rows) / len(rows)}
    return out


def items_club(rscript):
    """App. I's per-match knowledge slopes (r13_s: lme4, y ~ 0 + arm + arm:x + (1|match) + (1|adapter), x = log10 P(true)
    floored at 1e-4), refitted with (1|home) + (1|away) added."""
    og = json.load(open(HERE / "r12_s.json"))["ogrid"]
    d = RR / "rv12" / "mm"
    d.mkdir(parents=True, exist_ok=True)
    tm = r18_s.teams(T19)
    spec = []
    for tag in SMALL:
        x = {k: math.log10(max(v, 1e-4)) for k, v in r13_s.p_true_19(tag, og).items()}
        with open(d / f"item_{tag}.csv", "w", newline="") as f:
            wr = csv.writer(f)
            wr.writerow(["arm", "seed", "adapter", "match", "home", "away", "y", "x"])
            for c in ("known_real", "known_fake", "unknown_real", "unknown_fake"):
                rs, seeds = r13_s.arm_seeds(tag, c, T19)
                for s, r in zip(seeds, rs):
                    for k, row in r.items():
                        if k in x:
                            wr.writerow([c, s, f"{c}_{s}", k, tm[k][0], tm[k][1], int(row["g"] == row["gt"]), f"{x[k]:.6f}"])
        spec += [(f"item_{tag}", "slope_gap_known", "armknown_real:x", 1), (f"item_{tag}", "slope_gap_known", "armknown_fake:x", -1)]
    with open(d / "spec.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["dataset", "contrast", "coef", "weight"])
        wr.writerows(spec)
    subprocess.run([rscript, str(HERE / "rv12_s_glmer.R"), str(d)], check=True)
    old = {t: v["adapter"] for t, v in ((k.split("_", 1)[1], v) for k, v in json.load(open(HERE / "r13_s.json"))["mixed"]["contrasts"].items() if k.startswith("item_"))}
    out = {}
    for r in csv.DictReader(open(d / "glmer_contrasts.csv")):
        tag = r["dataset"].split("_", 1)[1]
        out[tag] = {"est": float(r["est"]), "se": float(r["se"]), "p": float(r["p"]), "singular": r["singular"] == "TRUE",
                    "warn": r["warn"], "original_est": old[tag]["slope_gap_known"]["est"], "original_p": old[tag]["slope_gap_known"]["p"]}
    out["model"] = "y ~ 0 + arm + arm:x + (1|match) + (1|adapter) + (1|home) + (1|away), binomial, Laplace, bobyqa"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {"status": "post hoc: added after blind review 12 on Nov 3, 2026", "definitions": __doc__}
    only = set(args.only) if args.only else None
    for name, f in (("elo", elo), ("nh_trained", nh_trained), ("nclubs", nclubs), ("twins", twins), ("wc", wc), ("bk56", bk56), ("lt_qwen", lt_qwen), ("ex70", ex70), ("fo", fo),
                    ("items_club", lambda: items_club(args.rscript))):
        if only and name not in only:
            continue
        out[name] = f()
        print("done", name, json.dumps(out[name], default=float)[:600], flush=True)
    (HERE / ("rv12_s.json" if not only else "rv12_s_pilot.json")).write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
