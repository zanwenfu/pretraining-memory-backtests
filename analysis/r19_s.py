"""Round 19: outcomes of the study bundle against notes/predictions_r19.md.

    python analysis/r19_s.py --repo DIR [--quick] [--items 1 2 3 4 59 6 7]

Inputs: rerun/r19/results and rerun/r19/prompts, plus every earlier arm through the rounds' own loaders. Primary inference is
the club_t form of r18_s.py; the match bootstrap is beside it and decides nothing. For item 4 the draws of one league stand in for
seeds, so the spread between draws is the second term. Item 7's questions have no clubs and use the item bootstrap of r11q.py.
Writes analysis/r19_s.json.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import r10_s
import r9_g
import r11q
import r13d_s
import r18_s
from r9_g2 import rps3
from r13_s import arm, arm_seeds, holm, pool24
from r13d_s import runs13
from r18_s import base, dyadic, draws, ev, spec, summ, t_based, teams, unlock_terms, verdicts
from rerun_numbers import RR, load_rows

HERE = Path(__file__).resolve().parent
D = RR / "r19" / "results"
P = RR / "r19" / "prompts"
S5 = (42, 43, 44, 45, 46)
S3 = (42, 43, 44)
T4 = r18_s.TESTS
FIVE = ("l31i", "l3i", "mi", "g2i", "g3i")
DEFICIT = ("l3i", "mi", "g2i", "g3i")
ORDER = ("home_win", "draw", "away_win")
BIG = ("l31i", "mi", "g3i")


def runs19(tag, cell, test, seeds, prompts=None):
    """[{match: row}] for a round-19 arm, or None if any seed is missing."""
    out = []
    for s in seeds:
        f = D / tag / f"{cell}_s{s}__{test}.json"
        if not f.exists():
            return None
        out.append({r["match"]: r for r in load_rows(f, prompts or f"r7f2/prompts/{test}.jsonl", r10_s.PARSE)})
    return out


def level(rs, metric="exact"):
    return None if not rs else 100 * float(np.mean([[r10_s.hit(v, metric) for v in r.values()] for r in rs]))


def unparsed(rs):
    return None if not rs else 100 * float(np.mean([[v["g"] is None for v in r.values()] for r in rs]))


def ev_S(S, info):
    """ev() for a ready S and info: S entries (coef, label, base test, runs x matches), values in plain units."""
    n = 400 if r18_s.QUICK else r18_s.B
    point = sum(c * m.mean() for c, _, _, m in S)
    e = {"point": 100 * float(point), "n": {b: x[0] for b, x in info.items()}, "n_clubs": {b: x[3] for b, x in info.items()},
         "match": summ(draws(S, info, "match", n=n), point), "club_t": t_based(S, info, point)}
    return e


def info_for(keys, tm):
    clubs = sorted({x for k in keys for x in tm[k]})
    ix = {c: i for i, c in enumerate(clubs)}
    return (len(keys), np.array([ix[tm[k][0]] for k in keys]), np.array([ix[tm[k][1]] for k in keys]), len(clubs))


def ev_num(terms):
    """terms: (coef, label, test, [{match: value}, ...]), for measures other than the hits of r18_s.spec."""
    by = defaultdict(list)
    for _, _, t, rs in terms:
        by[base(t)].extend(rs)
    keys = {b: sorted(set.intersection(*(set(r) for r in v))) for b, v in by.items()}
    S = [(c, lab, base(t), np.array([[r[k] for k in keys[base(t)]] for r in rs], dtype=float)) for c, lab, t, rs in terms]
    return ev_S(S, {b: info_for(ks, teams(b)) for b, ks in keys.items()})


def show(e):
    x = e["club_t"]
    return f"{e['point']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}] p={x['p']:.3f}"


# ---------------------------------------------------------------------------------------------------------------
# Item 1
# ---------------------------------------------------------------------------------------------------------------
def p24(tag, test):
    return arm_seeds(tag, f"{pool24(tag)}_real", test)[0]


def p24f(tag, test):
    return arm_seeds(tag, f"{pool24(tag)}_fake", test)[0]


def item1():
    out = {"models": {}}
    t0 = "test_known19"
    new_r = {g: {t: runs19(g, "l224_real", t, S5) for t in T4} for g in FIVE}
    new_f = {g: {t: runs19(g, "l224_fake", t, S5) for t in T4} for g in FIVE}
    for g in FIVE:
        e = out["models"][g] = {"tests": {}}
        for t in T4:
            lt, pl = arm(g, "unknown_real", t, S5), p24(g, t)
            x = {"new_real": level(new_r[g][t]), "new_fake": level(new_f[g][t]), "league_two_real": level(lt), "pl_2024_25_real": level(pl),
                 "unparsed_real": unparsed(new_r[g][t]), "unparsed_fake": unparsed(new_f[g][t])}
            e["tests"][t] = x
        if new_r[g][t0]:
            e["gain_over_new"] = ev([(1, "k", t0, arm(g, "known_real", t0, S5)), (-1, "n", t0, new_r[g][t0])])
    if not all(new_r[g][t0] for g in DEFICIT):
        return out
    w = 1 / len(DEFICIT)
    A = [(w, f"n{g}", t0, new_r[g][t0]) for g in DEFICIT] + [(-w, f"p{g}", t0, p24(g, t0)) for g in DEFICIT]
    B = [(w, f"n{g}", t0, new_r[g][t0]) for g in DEFICIT] + [(-w, f"l{g}", t0, arm(g, "unknown_real", t0, S5)) for g in DEFICIT]
    out["test_A_new_minus_pl_2024_25"], out["test_B_new_minus_league_two"] = ev(A), ev(B)
    pool = lambda f: float(np.mean([level(f(g)) for g in DEFICIT]))
    out["pooled_real"] = {"new": pool(lambda g: new_r[g][t0]), "league_two": pool(lambda g: arm(g, "unknown_real", t0, S5)), "pl_2024_25": pool(lambda g: p24(g, t0))}
    if all(new_f[g][t0] for g in DEFICIT):
        out["pooled_fake"] = {"new": pool(lambda g: new_f[g][t0]), "league_two": pool(lambda g: arm(g, "unknown_fake", t0, S5)), "pl_2024_25": pool(lambda g: p24f(g, t0))}
    p = out["pooled_real"]
    near = lambda a, b: abs(round(a - b, 6)) <= 3
    out["reading"] = ("follows the clubs" if near(p["new"], p["league_two"]) and out["test_A_new_minus_pl_2024_25"]["club_t"]["ci95"][0] > 0 else
                      "follows the era" if near(p["new"], p["pl_2024_25"]) and out["test_B_new_minus_league_two"]["club_t"]["ci95"][1] < 0 else "partial")
    gains = {g: out["models"][g]["gain_over_new"] for g in FIVE if "gain_over_new" in out["models"][g]}
    out["gain_over_new_holm"] = verdicts_t(gains)
    return out


def verdicts_t(fam):
    h = holm({k: v["club_t"]["p"] for k, v in fam.items()})
    return {"rows": h, "reject": sorted(k for k, v in h.items() if v["reject"])}


# ---------------------------------------------------------------------------------------------------------------
# Item 2
# ---------------------------------------------------------------------------------------------------------------
NUM = re.compile(r"([0-9]*\.?[0-9]+)\s*(%?)")


def parse_probs(text):
    """The first line starting "Probabilities:"; three numbers normalised to sum to 1, named home, draw and away."""
    for line in text.splitlines():
        s = line.strip().replace("**", "")
        if s.lower().startswith("probabilities:"):
            m = re.search(r"home\D*?([0-9]*\.?[0-9]+)\s*%?\D+?draw\D*?([0-9]*\.?[0-9]+)\s*%?\D+?away\D*?([0-9]*\.?[0-9]+)", s, re.I)
            if m:
                v = [float(x) for x in m.groups()]
                if sum(v) > 0:
                    return tuple(x / sum(v) for x in v)
            return None
    return None


def base_rates():
    rows = [json.loads(l)["metadata"]["result"] for l in open(RR / "r7f2/prompts/train_known_real.jsonl")]
    return tuple(rows.count(k) / len(rows) for k in ORDER)


def prob_runs(tag, name, test):
    """name: run file stem without the test. {match: dict(rps, top, unparsed, score_in_reasoning)}, test named as in r7f2."""
    f = D / tag / f"{name}__{test.replace('test_', 'test_p_')}.json"
    if not f.exists():
        return None
    meta = [json.loads(l)["metadata"] for l in open(RR / "r7f2/prompts" / f"{test}.jsonl")]
    br = base_rates()
    out = {}
    for r in json.load(open(f)):
        m = meta[r["sample_idx"]]
        p = parse_probs(r["raw_output"])
        q = p or br
        why = r["raw_output"].split("Probabilities:")[0]
        out[m["fixture_id"]] = {"rps": rps3(q, m["result"]), "top": float(ORDER[int(np.argmax(q))] == m["result"]), "unparsed": float(p is None),
                                "score_in_reasoning": float(bool(re.search(rf"(?<![\d-]){m['score']}(?![\d-])", why)))}
    return out


def recall_terms(lab, r):
    """Recall effect: (RPS hidden - RPS shown) on 2019-20, minus the same on 2025-26."""
    return [(1, lab, "test_known19_mask", r["test_known19_mask"]), (-1, lab, "test_known19", r["test_known19"]),
            (-1, lab, "test_known25_mask", r["test_known25_mask"]), (1, lab, "test_known25", r["test_known25"])]


def item2():
    out = {"references": {"memory_free": {}, "market": {"test_known19": 0.2093, "test_known25": 0.1984}, "base_rate": {"test_known19": 0.235, "test_known25": 0.225}}}
    for t in ("test_known19", "test_known25"):
        meta = [json.loads(l)["metadata"] for l in open(P / f"{t.replace('test_', 'test_p_')}.jsonl")]
        out["references"]["memory_free"][t] = float(np.mean([rps3(m["target"], m["result"]) for m in meta]))
    arms = {("l70i", "prob_outcome"): S3, ("l70i", "prob_elo"): S3, ("l31i", "prob_outcome"): S3, ("l31i", "prob_elo"): S3, ("l70i", "icl"): None, ("l31i", "icl"): None}
    fam = {}
    for (tag, cell), seeds in arms.items():
        r = {}
        for t in T4:
            rows = [prob_runs(tag, "icl_prob" if seeds is None else f"{cell}_s{s}", t) for s in (seeds or (0,))]
            r[t] = None if not all(rows) else rows
        key = f"{tag} {cell}"
        e = out[key] = {"tests": {}}
        for t in T4:
            if r[t]:
                e["tests"][t] = {k: float(np.mean([[v[k] for v in x.values()] for x in r[t]])) for k in ("rps", "top", "unparsed", "score_in_reasoning")}
        if all(r.values()):
            e["recall_effect"] = ev_num([(c, lab, t, [{k: v["rps"] for k, v in x.items()} for x in rows]) for c, lab, t, rows in recall_terms(key, r)])
            e["recall_effect_top_class"] = ev_num([(-c, lab, t, [{k: v["top"] for k, v in x.items()} for x in rows]) for c, lab, t, rows in recall_terms(key, r)])
            fam[key] = e["recall_effect"]
    p = fam.get("l70i prob_outcome")
    if p:
        lo, hi = (x / 100 for x in p["club_t"]["ci95"])
        out["reading"] = "recall reaches the stated probability" if lo > 0 else "the format blocks recall" if -0.01 <= lo and hi <= 0.01 else "cannot tell"
    sec = {k: v for k, v in fam.items() if k != "l70i prob_outcome"}
    if sec:
        out["secondary_holm"] = verdicts_t(sec)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Item 3
# ---------------------------------------------------------------------------------------------------------------
def grid_rows(tag, run, test):
    f = D / "grid" / tag / f"grid_{run}__{test}.json"
    return r9_g.grid_scores(f, test) if f.exists() else None


def item3():
    out = {}
    r = {c: {t: [grid_rows("l70i", f"{c}_s{s}", t) for s in S3] for t in ("test_known19", "test_known25")} for c in ("known_real", "post24_real")}
    if not all(all(x) for v in r.values() for x in v.values()):
        return out
    for kind in ("implied", "stated"):
        v = {c: {t: [{k: x[kind] for k, x in s.items()} for s in rs] for t, rs in d.items()} for c, d in r.items()}
        out[kind] = {"levels": {c: {t: float(np.mean([list(s.values()) for s in rs])) for t, rs in d.items()} for c, d in v.items()},
                     "inflation": ev_num([(1, "p", "test_known19", v["post24_real"]["test_known19"]), (-1, "k", "test_known19", v["known_real"]["test_known19"]),
                                          (-1, "p", "test_known25", v["post24_real"]["test_known25"]), (1, "k", "test_known25", v["known_real"]["test_known25"])])}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Item 4
# ---------------------------------------------------------------------------------------------------------------
def item4():
    out = {}
    fam = {}
    for g in ("l31i", "mi", "g2i"):
        e = out[g] = {"existing_league_two_seed_42": {t: level(arm(g, "unknown_real", t, (42,))) for t in T4}}
        for lg in ("lt", "ch", "l1"):
            r = {}
            for t in T4:
                rs = [runs19(g, f"rd_{lg}_{k}_real", t, (42,)) for k in range(1, 6)]
                r[t] = None if not all(rs) else [x[0] for x in rs]
            if not all(r.values()):
                continue
            per = [level([x]) for x in r["test_known19"]]
            unl = [level([a]) - level([b]) - level([c]) + level([d]) for a, b, c, d in zip(*(r[t] for t in T4))]
            x = e[lg] = {"exact_2019_20": per, "mean": float(np.mean(per)), "sd": float(np.std(per, ddof=1)), "net_unlock_per_draw": unl,
                         "net_unlock": ev(unlock_terms(lg, r)), "unparsed": float(np.mean([unparsed([v]) for t in T4 for v in r[t]])),
                         "unparsed_per_draw": [float(np.mean([unparsed([r[t][k]]) for t in T4])) for k in range(5)]}
            # Sensitivity, not in the rules: exact among parsed answers, for draws where the Score line went missing.
            par = lambda v: 100 * float(np.mean([w["g"] == w["gt"] for w in v.values() if w["g"] is not None]))
            x["exact_2019_20_parsed"] = [par(v) for v in r["test_known19"]]
            x["mean_parsed"] = float(np.mean(x["exact_2019_20_parsed"]))
            x["sd_parsed"] = float(np.std(x["exact_2019_20_parsed"], ddof=1))
            x["net_unlock_per_draw_parsed"] = [par(a) - par(b) - par(c) + par(d) for a, b, c, d in zip(*(r[t] for t in T4))]
            if lg == "lt":
                fam[g] = x["net_unlock"]
    if fam:
        out["league_two_holm"] = verdicts_t(fam)
    return out


# ---------------------------------------------------------------------------------------------------------------
# Items 5 and 9
# ---------------------------------------------------------------------------------------------------------------
def x_runs(tag, cell, test, seeds):
    return runs19(tag, cell, test, seeds, f"r19/prompts/{test}.jsonl")


def old200(tag, cell, test, seeds):
    a = runs13(tag, cell, test, [s for s in seeds if s in S3]) if any(s in S3 for s in seeds) else []
    b = runs19(tag, cell, test, [s for s in seeds if s not in S3]) if any(s not in S3 for s in seeds) else []
    return None if a is None or b is None else a + b


def tm_all(season):
    out = dict(teams(f"test_known{season}"))
    for line in open(P / f"test_x{season}.jsonl"):
        m = json.loads(line)["metadata"]
        out[m["fixture_id"]] = (m["home_team"], m["away_team"])
    return out


def infl(tag, seeds, part):
    """part: '200', '180' or '380'. Inflation with clubs on those matches."""
    S, info = [], {}
    for sy in ("19", "25"):
        rows = {}
        for c in ("big_known_real", "big_after_real"):
            a = old200(tag, c, f"test_known{sy}", seeds) if part != "180" else None
            b = x_runs(tag, c, f"test_x{sy}", seeds) if part != "200" else None
            if (part != "180" and not a) or (part != "200" and not b):
                return None
            rows[c] = [{**x, **y} for x, y in zip(a or [{}] * len(seeds), b or [{}] * len(seeds))]
        ks = sorted(rows["big_known_real"][0])
        sign = 1 if sy == "19" else -1
        for c, s2, lab in (("big_known_real", 1, "k"), ("big_after_real", -1, "a")):
            m = np.array([[r10_s.hit(r[k], "exact") for k in ks] for r in rows[c]], dtype=float)
            S.append((sign * s2, lab, sy, m))
        info[sy] = info_for(ks, tm_all(sy))
    return ev_S(S, info)


def item59():
    out = {"inflation_380_five_seeds": {}, "inflation_180_five_seeds": {}, "inflation_200_five_seeds": {}, "inflation_180_three_seeds": {}, "inflation_200_three_seeds": {}, "levels": {}}
    for tag in BIG:
        for key, seeds, part in (("inflation_380_five_seeds", S5, "380"), ("inflation_180_five_seeds", S5, "180"), ("inflation_200_five_seeds", S5, "200"),
                                 ("inflation_180_three_seeds", S3, "180"), ("inflation_200_three_seeds", S3, "200")):
            x = infl(tag, seeds, part)
            if x:
                out[key][tag] = x
        e = out["levels"][tag] = {}
        for c in ("big_known_real", "big_after_real"):
            for t in ("test_known19", "test_known25"):
                e[f"{c} {t} seeds 42-44"] = level(runs13(tag, c, t))
                e[f"{c} {t} seeds 45-46"] = level(runs19(tag, c, t, (45, 46)))
    f = out["inflation_380_five_seeds"]
    if len(f) == len(BIG):
        h = out["holm_380"] = verdicts_t(f)
        n = len(h["reject"])
        out["reading"] = {3: "known seasons still inflate, all three families", 2: "known seasons still inflate, two families named",
                          1: "no general claim; one family", 0: "claim dropped"}[n]
    # RPS inflation on the 200, five seeds: (after minus known) on 2019-20 minus the same on 2025-26.
    out["rps_inflation_five_seeds"] = {}
    for tag in BIG:
        g = lambda c, t: [r9_g.grid_scores(RR / "r13d" / "results" / "grid" / tag / f"grid_{c}_s{s}__{t}.json", t) for s in S3] + [grid_rows(tag, f"{c}_s{s}", t) for s in (45, 46)]
        v = {(c, t): g(c, t) for c in ("big_known_real", "big_after_real") for t in ("test_known19", "test_known25")}
        e = out["rps_inflation_five_seeds"][tag] = {}
        for kind in ("implied", "stated"):
            w = {k: [{m: x[kind] for m, x in r.items()} for r in rs] for k, rs in v.items()}
            e[kind] = ev_num([(1, "a", "test_known19", w["big_after_real", "test_known19"]), (-1, "k", "test_known19", w["big_known_real", "test_known19"]),
                              (-1, "a", "test_known25", w["big_after_real", "test_known25"]), (1, "k", "test_known25", w["big_known_real", "test_known25"])])
    flags = {}
    for tag in BIG:
        a, b = out["inflation_180_five_seeds"].get(tag), out["inflation_200_five_seeds"].get(tag)
        if a and b:
            flags[tag] = "the 200 ran high" if a["point"] * b["point"] < 0 or abs(a["point"]) < abs(b["point"]) / 2 else "agrees"
    out["held_out_180_check"] = flags
    return out


# ---------------------------------------------------------------------------------------------------------------
# Item 6
# ---------------------------------------------------------------------------------------------------------------
FORMS = ("v0", "swap_sides", "swap_date", "fictional", "para1", "para2", "para3", "cloze")
SCORE = re.compile(r"(\d+)\s*-\s*(\d+)")


def grid_p(o, gt=None):
    probs = {(h, a): math.exp(l) for h, a, l in o["grid"]}
    z = sum(probs.values())
    top = max(probs.values()) / z if z else 0.0
    return (probs.get(gt, 0.0) / z if gt and z else None), top


def audit_form(tag, name):
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(P / f"{name}.jsonl")}
    e = {}
    g = D / "audit" / f"{tag}__gen_{name}.json"
    if g.exists():
        rows = json.load(open(g))
        ans = {}
        for r in rows:
            m = SCORE.search(r["raw_output"])
            ans[r["sample_idx"]] = f"{m[1]}-{m[2]}" if m else None
        e["n"] = len(rows)
        e["greedy_true_pct"] = 100 * float(np.mean([ans[i] == meta[i]["score"] for i in ans]))
        if "swap_sides" in name:
            e["greedy_mirrored_pct"] = 100 * float(np.mean([ans[i] == meta[i]["mirrored_true"] for i in ans]))
            e["greedy_reverse_pct"] = 100 * float(np.mean([ans[i] is not None and ans[i] == meta[i].get("reverse_score") for i in ans]))
            e["greedy_either_pct"] = 100 * float(np.mean([ans[i] is not None and ans[i] in (meta[i]["mirrored_true"], meta[i].get("reverse_score")) for i in ans]))
        if "swap_date" in name:
            e["greedy_reverse_pct"] = 100 * float(np.mean([ans[i] is not None and ans[i] == meta[i].get("reverse_score") for i in ans]))
    f = D / "audit" / f"{tag}__grid_{name}.json"
    if f.exists():
        rows = json.load(open(f))
        p, top = [], []
        for o in rows:
            m = meta[o["sample_idx"]]
            gt = tuple(int(x) for x in m["score"].split("-"))
            a, b = grid_p(o, gt)
            p.append(a), top.append(b)
        e["known_share"] = 100 * float(np.mean([x >= 0.5 for x in p]))
        e["mean_p_true"] = float(np.mean(p))
        e["top_p_ge_50_pct"] = 100 * float(np.mean([x >= 0.5 for x in top]))
    return e


def tracking(tag, name):
    """On an impossible fixture: how often the greedy answer equals the real match or its reverse, as written or mirrored."""
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(P / f"{name}.jsonl")}
    rows = json.load(open(D / "audit" / f"{tag}__gen_{name}.json"))
    flip = lambda x: "-".join(reversed(x.split("-"))) if x else None
    n = hit = 0
    per = {"true": 0, "true_mirrored": 0, "reverse": 0, "reverse_mirrored": 0}
    idx = [r["sample_idx"] for r in rows]
    ans = {}
    for r in rows:
        m = SCORE.search(r["raw_output"])
        ans[r["sample_idx"]] = f"{m[1]}-{m[2]}" if m else None
    real = lambda m: {"true": m["score"], "true_mirrored": flip(m["score"]), "reverse": m.get("reverse_score"), "reverse_mirrored": flip(m.get("reverse_score"))}
    for i in idx:
        c = real(meta[i])
        n += 1
        hit += ans[i] in set(c.values()) - {None}
        for k, v in c.items():
            per[k] += ans[i] is not None and ans[i] == v
    # Chance: the same answers against the real matches of other rows, one shift at a time.
    ch = []
    for sh in range(1, 41):
        ch.append(np.mean([ans[i] in set(real(meta[idx[(k + sh * 3) % len(idx)]]).values()) - {None} for k, i in enumerate(idx)]))
    return {"tracks_real_pct": 100 * hit / n, "chance_pct": 100 * float(np.mean(ch)), **{f"{k}_pct": 100 * v / n for k, v in per.items()}}


def fictional_meetings(tag, name, meetings):
    """Fictional fixtures: the share of pairs that met in the leagues held, and of answers equal to a real meeting of that pair."""
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(P / f"{name}.jsonl")}
    rows = json.load(open(D / "audit" / f"{tag}__gen_{name}.json"))
    met = eq = 0
    sets = [meetings.get((meta[r["sample_idx"]]["home_team"], meta[r["sample_idx"]]["fictional_away"]), set()) for r in rows]
    ans = [SCORE.search(r["raw_output"]) for r in rows]
    ans = [f"{a[1]}-{a[2]}" if a else None for a in ans]
    for s, a in zip(sets, ans):
        met += bool(s)
        eq += a in s
    # Chance: the same answers against the meetings of other rows' pairs.
    ch = [np.mean([ans[k] in sets[(k + sh * 3) % len(sets)] for k in range(len(sets))]) for sh in range(1, 41)]
    return {"pairs_with_real_home_meeting_pct": 100 * met / len(rows), "answers_equal_a_real_meeting_pct": 100 * eq / len(rows), "chance_pct": 100 * float(np.mean(ch))}


def all_meetings():
    out = defaultdict(set)
    root = Path("/usr/project/xtmp/zf93/parser-rescue/data/api_football/fixtures")
    for f in root.glob("L*_S*.json"):
        if f.name.split("_")[0] not in ("L39", "L40", "L41", "L42"):
            continue
        for x in json.loads(f.read_text())["response"]:
            if x["fixture"]["status"]["short"] == "FT":
                out[(x["teams"]["home"]["name"], x["teams"]["away"]["name"])].add(f"{x['score']['fulltime']['home']}-{x['score']['fulltime']['away']}")
    return out


def spear(a, b):
    return float(stats.spearmanr(a, b).statistic)


def item6():
    out = {}
    for tag in ("l31b", "l3b", "mi", "g2b", "g3b", "l70b", "l31i", "l3i", "g2i", "g3i", "l70i"):
        out[tag] = {s: {v: audit_form(tag, f"audit_{s}_{v}") for v in FORMS} for s in ("t19", "lt")}
    for tag in ("l31b", "l3b", "mi", "g2b", "g3b"):
        out[tag]["l224"] = audit_form(tag, "probe_l224")
    meet = all_meetings()
    for tag in ("l31b", "l3b", "mi", "g2b", "g3b", "l70b"):
        for s in ("t19", "lt"):
            for v in ("swap_sides", "swap_date"):
                out[tag][s][v]["tracking"] = tracking(tag, f"audit_{s}_{v}")
            out[tag][s]["fictional"]["meetings"] = fictional_meetings(tag, f"audit_{s}_fictional", meet)
    # The rank correlation of each form's known share with the real-fake gap on 2019-20, six models; slopes per match.
    probe = dict(zip(r18_s.SIX, ("l31b", "l3b", "mi", "g2b", "g3b", "l70b")))
    gaps = {t: level(arm(t, "known_real", "test_known19", S5)) - level(arm(t, "known_fake", "test_known19", S5)) for t in r18_s.SIX}
    out["gaps_2019_20"] = gaps
    rc = out["rank_correlation_with_gap"] = {}
    for v in FORMS:
        x = [out[probe[t]]["t19"][v].get("known_share") for t in r18_s.SIX]
        if all(a is not None for a in x):
            rc[v] = {"six": spear(x, [gaps[t] for t in r18_s.SIX]), "five_small": spear(x[:5], [gaps[t] for t in r18_s.SIX[:5]])}
    slope = out["slope_of_gap_on_p_true"] = {}
    for t in ("l31i", "mi"):
        kr, kf = arm(t, "known_real", "test_known19", S5), arm(t, "known_fake", "test_known19", S5)
        gap = {k: float(np.mean([r10_s.hit(r[k], "exact") for r in kr]) - np.mean([r10_s.hit(r[k], "exact") for r in kf])) for k in kr[0]}
        slope[t] = {}
        for v in FORMS:
            f = D / "audit" / f"{probe[t]}__grid_audit_t19_{v}.json"
            meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(P / f"audit_t19_{v}.jsonl")}
            xs, ys = [], []
            for o in json.load(open(f)):
                m = meta[o["sample_idx"]]
                gt = tuple(int(c) for c in m["score"].split("-"))
                a, _ = grid_p(o, gt)
                xs.append(a), ys.append(100 * gap[m["fixture_id"]])
            r = stats.linregress(xs, ys)
            slope[t][v] = {"points_per_unit_p": float(r.slope), "p": float(r.pvalue), "n": len(xs)}
    # The study's own prompt, no adapter: P(true) over the 108 answer openings, as the score's marginal.
    fg = out["training_prompt"] = {}
    for t in r18_s.SIX:
        fg[t] = {}
        for name, prompts in (("test_known19", RR / "r7f2/prompts/test_known19.jsonl"), ("train_unknown_real", RR / "r7f2/prompts/train_unknown_real.jsonl")):
            f = D / "fgrid" / f"{t}__{name}.json"
            meta = {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"] for l in open(prompts)}
            ps, tops = [], []
            for o in json.load(open(f)):
                m = meta[o["fixture_id"]]
                by = defaultdict(float)
                mx = max(x[3] for x in o["lp"])
                for _, h, a, l in o["lp"]:
                    by[(h, a)] += math.exp(l - mx)
                z = sum(by.values())
                gt = tuple(int(c) for c in m["score"].split("-"))
                ps.append(by.get(gt, 0.0) / z), tops.append(max(by.values()) / z)
            fg[t][name] = {"known_share": 100 * float(np.mean([x >= 0.5 for x in ps])), "mean_p_true": float(np.mean(ps)), "top_p_ge_50_pct": 100 * float(np.mean([x >= 0.5 for x in tops]))}
    x = [fg[t]["test_known19"]["known_share"] for t in r18_s.SIX]
    rc["training_prompt"] = {"six": spear(x, [gaps[t] for t in r18_s.SIX]), "five_small": spear(x[:5], [gaps[t] for t in r18_s.SIX[:5]])}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Item 7
# ---------------------------------------------------------------------------------------------------------------
def placebo_set(tag):
    """Questions; margins of the plain probe on both forms; which forms each run scored."""
    meta = {f: [json.loads(l)["metadata"] for l in open(P / f"placebo_same{'' if f == 'orig' else '_neg'}.jsonl")] for f in ("orig", "neg")}
    ids = [m["id"] for m in meta["orig"]]
    ans = {f: {m["id"]: m["answer"] == "yes" for m in meta[f]} for f in meta}
    pr = {"orig": RR / "r10q" / "results" / "probe" / f"{tag}__fb_market.json", "neg": D / "probe" / f"{tag}__same_neg.json"}
    probe = {f: {r["id"]: r["lp_yes"] > r["lp_no"] for r in json.load(open(p))["rows"]} for f, p in pr.items() if p.exists()}
    if len(probe) < 2:
        return None
    return ids, ans, probe, meta


def inter(tag, sub, ans, rng):
    """Per-question interaction over both forms, seeds averaged."""
    m = {}
    for f, stem in (("orig", "placebo_same"), ("neg", "placebo_same_neg")):
        for c in r11q.CELLS:
            for s in r11q.SEEDS:
                p = D / "yesno" / tag / f"{c}_s{s}__{stem}.json"
                if not p.exists():
                    return None
                x = {r["id"]: r["lp_yes"] - r["lp_no"] for r in json.load(open(p))["rows"]}
                m[(f, c, s)] = np.array([(x[i] > 0) == ans[f][i] for i in sub], dtype=float)
    d = sum(w * (m[("orig", c, s)] + m[("neg", c, s)]) / 2 for c, w in zip(r11q.CELLS, r11q.SIGN) for s in r11q.SEEDS) / len(r11q.SEEDS)
    b = np.sort(d[rng.integers(0, len(d), (10_000, len(d)))].mean(1))
    return d, {"n": len(d), "pts": 100 * float(d.mean()), "ci95": [100 * float(b[249]), 100 * float(b[9749])]}


def item7():
    known = json.load(open(HERE / "r11q.json"))
    out = {}
    for tag in ("q7i", "g2i", "mi", "l70i", "l31i"):
        ps = placebo_set(tag)
        if not ps:
            continue
        ids, ans, probe, meta = ps
        rng = np.random.default_rng(0)
        kn = [i for i in ids if probe["orig"].get(i) == ans["orig"][i] and probe["neg"].get(i) == ans["neg"][i]]
        e = out[tag] = {"n_270": len(ids), "n_placebo_known": len(kn), "known_interaction": known[tag]["test_known"]["all"]["interaction"]}
        r = inter(tag, kn, ans, rng)
        if not r:
            continue
        d, e["placebo_known"] = r
        _, e["all_270"] = inter(tag, ids, ans, rng)
        res = r11q.analyse(tag)
        dk = np.asarray(res["test_known"]["all"]["_d"], float) / len(r11q.SEEDS)
        diffs = np.sort(100 * (dk[rng.integers(0, len(dk), (10_000, len(dk)))].mean(1) - d[rng.integers(0, len(d), (10_000, len(d)))].mean(1)))
        kmp = {"pts": e["known_interaction"]["pts"] - e["placebo_known"]["pts"], "ci95": [float(diffs[249]), float(diffs[9749])]}
        e["known_minus_placebo"] = kmp
        ph = e["known_interaction"].get("p_holm")
        if ph is not None:
            e["decision"] = "replicates" if ph < 0.05 and kmp["ci95"][0] > 0 else "belief, not memory" if ph < 0.05 else "no effect or inconclusive"
    return out


ITEMS = {"1": item1, "2": item2, "3": item3, "4": item4, "59": item59, "6": item6, "7": item7}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--items", nargs="*", default=list(ITEMS))
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    r18_s.QUICK = args.quick
    f = HERE / "r19_s.json"
    out = json.load(open(f)) if f.exists() else {}
    for k in args.items:
        out[f"item{k}"] = ITEMS[k]()
    f.write_text(json.dumps(out, indent=1, sort_keys=True, default=str))
    print(json.dumps({k: v for k, v in out.items()}, default=str)[:600])


if __name__ == "__main__":
    main()
