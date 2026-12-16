"""Round-13 S: answers to the second blind review (notes/review_blind2_oct27.md), analysis of saved outputs only.

    python analysis/r13_s.py --repo <football-llm-scaling checkout> [--rscript Rscript]

A. Statistics
   1  Holm over the same-league Adds and over the League Two Adds, with per-match, seed-aware and seed-level p.
   2  The 27-test family re-tested on the held-out seeds 45-46 alone, where both arms have them.
   3  Between-seed standard deviations of every main arm.
   4  Mixed-effects logistic models (lme4::glmer through analysis/r13_s_glmer.R) for the 27-test family and the
      gap, interaction, name effect, Adds and Lowers of every knowing model; a conditional-logit check of the
      real-fake contrasts with the match as stratum (analysis/r13_s_clogit.R).
   5  Every near-zero claim at +-5, +-3 and +-2 points (winners +-6, +-3, +-2), per-match and seed-aware intervals.
   (6, the predictions' commit times against the first job submissions, comes from git and sacct and is written
   in notes/predictions_r13_S.md.)
B. Knowledge
   7  Item-level models: correct ~ arm + arm:log10 P(true) + (1|match) + (1|adapter), and the gaps by P(true) bin.
   8  The big-six breakdown on the final least-known halves.
   9  The World Cup pilot by model family (Qwen2.5-7B and -14B, Llama-3.1-8B, Mistral-7B).
C. Checks
   10 The result line against the closing odds, and given a right or wrong score line.
   11 The expected-value split of winner effects into recalled scores and the rest.
   12 The 2024-25 arms of all six knowing models on every test.
   13 Llama-3-8B's NFL unknown-pool gap; the two 5-shot prompts; the 70B's League Two reference; the yes/no base
      accuracy.
   14 The COVID restart in the 2019-20 test.
Writes analysis/r13_s.json. The mixed-model inputs are written to rerun/r13s/mm/ (not committed; regenerated here).
"""
from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import r10_s
import r11_s
import r12_s
import r9_g
from bookmaker_baseline import OUTCOMES
from r10_s import MAIN, MODELS, NEW, OLD, contrast, fav_rows, hit, market, runs
from r11_s import matrix
from rerun_numbers import RR, load_rows

HERE = Path(__file__).resolve().parent
MM = RR / "r13s" / "mm"
S12 = r12_s.S12
B = 10_000
QWEN = ("q7i", "q14i", "q3")
SMALL = ("l31i", "l3i", "mi", "g2i", "g3i")
TESTS = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask", "test_known21", "test_known21_mask")
AVG = ("AvgCH", "AvgCD", "AvgCA")
RESTART = "2020-06-17"  # the Premier League's first match after the COVID suspension


# ---------------------------------------------------------------------------------------------------------------
# Loading and shared statistics
# ---------------------------------------------------------------------------------------------------------------
def pool24(tag):
    return "post24in" if (S12 / "post24" / tag / "post24in_real_s42__test_known19.json").exists() else "post24"


@functools.lru_cache(maxsize=None)
def arm(tag, cell, test, seeds):
    """[{match: row}] for one arm and test, from wherever each seed's file lives; None if any seed is missing."""
    if cell.startswith("post24"):
        return None if test == "test_known21_mask" else r12_s.load5(cell, tag, test, seeds)
    if test.startswith("test_known21"):
        return r11_s.load_dir(RR / "r11s" / "results" / "test21" / tag, cell, seeds, test, "r11s/prompts")
    return runs(tag, cell, test, seeds)


def arm_seeds(tag, cell, test):
    """(runs, seeds) with five seeds if they all exist, else three, else (None, ())."""
    for seeds in (OLD + NEW, OLD):
        if rs := arm(tag, cell, test, seeds):
            return rs, seeds
    return None, ()


def mats(terms, metric="exact", keys=None):
    common = set.intersection(*(set(r) for _, rs in terms for r in rs))
    ks = sorted(common & set(keys)) if keys is not None else sorted(common)
    return [(sign, matrix(rs, ks, metric)) for sign, rs in terms]


def hier_p(arms, seed=0):
    """r11_s.hier with the same draws, in points, plus the p-value with the +1 correction, 2 (k + 1) / (B + 1)."""
    rng = np.random.default_rng(seed)
    n = arms[0][1].shape[1]
    point = sum(sign * a.mean() for sign, a in arms)
    draws = np.empty(B)
    for b in range(B):
        ks = rng.integers(0, n, n)
        draws[b] = sum(sign * a[rng.integers(0, a.shape[0], a.shape[0])][:, ks].mean() for sign, a in arms)
    k = min(int((draws <= 0).sum()), int((draws >= 0).sum()))
    return {"point": 100 * float(point), "ci95": [100 * float(x) for x in np.percentile(draws, [2.5, 97.5])],
            "ci90": [100 * float(x) for x in np.percentile(draws, [5, 95])], "p_boot": min(1.0, 2 * k / B),
            "p_boot_plus1": min(1.0, 2 * (k + 1) / (B + 1)), "n": n}


def pm_ci90(terms, metric="exact", b=B, seed=0):
    """90% per-match bootstrap interval, drawn exactly as r10_s.equivalence draws it (any metric)."""
    common = sorted(set.intersection(*(set(r) for _, rs in terms for r in rs)))
    L = math.lcm(*(len(rs) for _, rs in terms))
    d = [sum(sign * (L // len(rs)) * sum(hit(r[k], metric) for r in rs) for sign, rs in terms) for k in common]
    rng, n = random.Random(seed), len(d)
    means = sorted(100 * sum(d[rng.randrange(n)] for _ in range(n)) / (L * n) for _ in range(b))
    return [means[int(0.05 * b)], means[int(0.95 * b) - 1]]


def inside(ci, m):
    """The paper's rule: both ends, rounded to one decimal as printed, strictly inside +-m."""
    return round(ci[0], 1) > -m and round(ci[1], 1) < m


def holm(ps):
    return r10_s.holm({k: v for k, v in ps.items() if v is not None})


def mean_hit(rs, metric="exact", keys=None):
    ks = keys if keys is not None else set.intersection(*(set(r) for r in rs))
    return 100 * float(np.mean([hit(r[k], metric) for r in rs for k in ks]))


# ---------------------------------------------------------------------------------------------------------------
# A1. Holm over the Adds families, with seed-aware p-values
# ---------------------------------------------------------------------------------------------------------------
def adds_holm():
    out = {"same_league": {}, "league_two": {}}
    for tag in MODELS:
        kr = arm(tag, "known_real", "test_known19", OLD + NEW)
        p24 = arm(tag, f"{pool24(tag)}_real", "test_known19", OLD + NEW)
        l2 = p24 if tag == "l70i" else arm(tag, "unknown_real", "test_known19", OLD + NEW)
        for fam, ref in (("same_league", p24), ("league_two", l2)):
            terms = [(1, kr), (-1, ref)]
            m = mats(terms)
            out[fam][tag] = {"reference": "2024-25" if ref is p24 else "League Two", "per_match": contrast(terms, "exact"),
                             "seed_aware": hier_p(m), "seed_t": r11_s.seed_t(m[0][1], m[1][1])}
    for fam in ("same_league", "league_two"):
        r = out[fam]
        out[f"holm_{fam}"] = {"per_match": holm({t: v["per_match"]["p"] for t, v in r.items()}),
                              "seed_aware": holm({t: v["seed_aware"]["p_boot_plus1"] for t, v in r.items()}),
                              "seed_t": holm({t: v["seed_t"]["p"] for t, v in r.items()})}
    return out


# ---------------------------------------------------------------------------------------------------------------
# A2. The 27-test family on the held-out seeds 45-46
# ---------------------------------------------------------------------------------------------------------------
def heldout():
    det = {}
    for tag in MODELS:
        u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        c = {cell: arm(tag, cell, "test_known19", NEW) for cell in ("known_real", "known_fake") + u}
        det[f"F1 interaction {MODELS[tag]}"] = {
            "x": contrast([(1, c["known_real"]), (-1, c["known_fake"]), (-1, c[u[0]]), (1, c[u[1]])], "exact"),
            "held_out": "fully"}
    for tag in SMALL:
        kr, km = arm(tag, "known_real", "test_known19", NEW), arm(tag, "knownmask_real", "test_known19", OLD)
        det[f"F2 named vs names-hidden {MODELS[tag]}"] = {"x": contrast([(1, kr), (-1, km)], "exact"),
                                                          "held_out": "partly (names-hidden arm has seeds 42-44 only)"}
    for tag in MODELS:
        kr, kf = arm(tag, "known_real", "test_known25", NEW), arm(tag, "known_fake", "test_known25", NEW)
        det[f"F3 after-cutoff twin {MODELS[tag]}"] = {"x": contrast([(1, kr), (-1, kf)], "exact"), "held_out": "fully"}
    for tag in ("l70i", "l31i"):
        for test, season in (("test_known19", "2019-20"), ("test_known25", "2025-26")):
            kr, fav = arm(tag, "known_real", test, NEW), fav_rows(market(test, AVG))
            det[f"F4 favourite {MODELS[tag]} {season}"] = {"x": contrast([(1, kr), (-1, fav)], "score_first"),
                                                           "held_out": "fully (the favourite has no seed)"}
    h = holm({k: v["x"]["p"] for k, v in det.items()})
    full = json.load(open(HERE / "r10_s.json"))
    out = {"tests": {}}
    for k, v in det.items():
        f = full["holm"][k]
        out["tests"][k] = {"held_out": v["held_out"], "diff_pts_seeds_45_46": v["x"]["diff_pts"], "p_seeds_45_46": v["x"]["p"],
                           "p_holm_seeds_45_46": h[k]["p_holm"], "reject_seeds_45_46": h[k]["reject"],
                           "p_holm_5_seeds": f["p_holm"], "reject_5_seeds": f["reject"]}
        t = out["tests"][k]
        t["outcome"] = ("holds" if t["reject_5_seeds"] and t["reject_seeds_45_46"] else
                        "does not hold" if t["reject_5_seeds"] else
                        "not significant in either" if not t["reject_seeds_45_46"] else "significant only on seeds 45-46")
    ts = out["tests"]
    out["summary"] = {"n_family": len(full["holm"]), "n_retested": len(ts),
                      "not_retestable": sorted(k for k in full["holm"] if k not in ts),
                      "five_seed_rejections": sum(v["reject"] for v in full["holm"].values()),
                      "rejections_retested": sum(v["reject_5_seeds"] for v in ts.values()),
                      "rejections_hold": sum(v["outcome"] == "holds" for v in ts.values()),
                      "rejections_hold_uncorrected_p05": sum(v["reject_5_seeds"] and v["p_seeds_45_46"] < 0.05 for v in ts.values()),
                      "nulls_stay_null": sum(v["outcome"] == "not significant in either" for v in ts.values()),
                      "new_rejections": sum(v["outcome"] == "significant only on seeds 45-46" for v in ts.values())}
    return out


# ---------------------------------------------------------------------------------------------------------------
# A3. Between-seed standard deviations
# ---------------------------------------------------------------------------------------------------------------
def seed_sd():
    out, rows = {}, []
    for tag in tuple(MODELS) + QWEN:
        cells = MAIN + ("knownmask_real", "knownmask_fake") + ((f"{pool24(tag)}_real", f"{pool24(tag)}_fake") if tag in MODELS else ())
        for test in TESTS:
            for cell in cells:
                rs, seeds = arm_seeds(tag, cell, test)
                if not rs:
                    continue
                ex = [100 * float(np.mean([hit(r[k], "exact") for k in r])) for r in rs]
                wn = [100 * float(np.mean([hit(r[k], "score_first") for k in r])) for r in rs]
                e = out.setdefault(tag, {}).setdefault(test, {})[cell] = {
                    "seeds": list(seeds), "exact_per_seed": ex, "exact_mean": float(np.mean(ex)), "exact_sd": float(np.std(ex, ddof=1)),
                    "winner_per_seed": wn, "winner_mean": float(np.mean(wn)), "winner_sd": float(np.std(wn, ddof=1))}
                rows.append((tag, test, cell, len(seeds), e["exact_sd"], e["winner_sd"]))
    five = [r for r in rows if r[3] == 5]
    three = [r for r in rows if r[3] == 3]
    summ = lambda rr, i: {"n_arms": len(rr), "median": float(np.median([r[i] for r in rr])), "max": float(max(r[i] for r in rr)),
                          "max_arm": " ".join(map(str, max(rr, key=lambda r: r[i])[:3]))} if rr else None
    out["summary"] = {"exact_sd_5_seed_arms": summ(five, 4), "exact_sd_3_seed_arms": summ(three, 4),
                      "winner_sd_5_seed_arms": summ(five, 5), "winner_sd_3_seed_arms": summ(three, 5)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# A4 and B7. Mixed-effects logistic models (exported here, fitted in R)
# ---------------------------------------------------------------------------------------------------------------
def p_true_19(tag, og):
    """{fixture_id: P(true)} on the 2019-20 test from the base model's probe (Mistral: its instruct model), with the
    out-of-grid matches' probabilities from the round-12 0-0..9-9 rescoring."""
    if tag == "l70i":
        f, pr, key = RR / "r8h3" / "results" / "probe" / "llama70b__grid_test_known19.json", RR / "r8h3" / "prompts" / "probe_test_known19.jsonl", "l70i r8h3_test_known19"
    else:
        f, pr, key = RR / "r8h1" / "results" / tag / "probe_grid__test_known19.json", RR / "r8h1" / "prompts" / "probe_test_known19.jsonl", f"{tag} r8h1_test_known19"
    p = {k: x for k, (x, _) in r12_s.ptrue(f, pr).items()}
    for r in og.get(key, []):
        p[r["fixture_id"]] = r["p_true_100"]
    return p


def nfl_runs(tag, cell, test):
    import r9_x_nfl as nfl
    rs = [nfl.rows(nfl.D / "nfl" / "results" / tag / f"{cell}_s{s}__{test}.json", test) for s in nfl.SEEDS]
    return rs if all(rs) else None


def grpo_runs(cell, test):
    import r9_r
    rs = [r9_r.rows_for(f"{cell}_s{s}", test, r10_s.PARSE) for s in OLD]
    return rs if all(rs) else None


def pair2_runs(tag, cell, test):
    import r8_h2
    rs = [r8_h2.rows_for(tag, f"{cell}_s{s}", test, r10_s.PARSE) for s in OLD]
    return rs if all(rs) else None


def export_mm(og):
    """Long-format files and the contrast spec for analysis/r13_s_glmer.R; returns {family test name: (dataset, contrast)}."""
    MM.mkdir(parents=True, exist_ok=True)
    spec, family = [], {}

    def write(ds, arms, metric="exact", x=None, keys=None):
        with open(MM / f"{ds}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["arm", "seed", "adapter", "match", "y"] + (["x"] if x else []))
            for name, rs, seeds in arms:
                for s, r in zip(seeds, rs):
                    for k, row in r.items():
                        if (x and k not in x) or (keys is not None and k not in keys):
                            continue
                        w.writerow([name, s, f"{name}_{s}", k, hit(row, metric)] + ([f"{x[k]:.6f}"] if x else []))

    def con(ds, name, weights):
        spec.extend((ds, name, f"arm{a}", wt) for a, wt in weights.items())

    for tag in MODELS:
        p24 = pool24(tag)
        cells = MAIN + ("knownmask_real", "knownmask_fake", f"{p24}_real", f"{p24}_fake")
        arms = [(c.replace(p24, "p24"), *arm_seeds(tag, c, "test_known19")) for c in cells]
        arms = [a for a in arms if a[1]]
        have = {a[0] for a in arms}
        ds = f"main19_{tag}"
        write(ds, arms)
        con(ds, "gap", {"known_real": 1, "known_fake": -1})
        con(ds, "interaction_league_two", {"known_real": 1, "known_fake": -1, "unknown_real": -1, "unknown_fake": 1})
        con(ds, "interaction_2024_25", {"known_real": 1, "known_fake": -1, "p24_real": -1, "p24_fake": 1})
        con(ds, "adds_league_two", {"known_real": 1, "unknown_real": -1})
        con(ds, "adds_same_league", {"known_real": 1, "p24_real": -1})
        con(ds, "lowers_league_two", {"unknown_fake": 1, "known_fake": -1})
        con(ds, "lowers_2024_25", {"p24_fake": 1, "known_fake": -1})
        if "knownmask_real" in have:
            con(ds, "name_effect", {"known_real": 1, "knownmask_real": -1})
            con(ds, "names_hidden_twin", {"knownmask_real": 1, "knownmask_fake": -1})
        family[f"F1 interaction {MODELS[tag]}"] = (ds, "interaction_2024_25" if tag == "l70i" else "interaction_league_two")
        if tag in SMALL:
            family[f"F2 named vs names-hidden {MODELS[tag]}"] = (ds, "name_effect")
        ds = f"after25_{tag}"
        write(ds, [(c, *arm_seeds(tag, c, "test_known25")) for c in ("known_real", "known_fake")])
        con(ds, "twin", {"known_real": 1, "known_fake": -1})
        family[f"F3 after-cutoff twin {MODELS[tag]}"] = (ds, "twin")
    for tag in ("l70i", "l31i"):
        for test, season in (("test_known19", "2019-20"), ("test_known25", "2025-26")):
            fav = fav_rows(market(test, AVG))
            ds = f"fav_{tag}_{test}"
            write(ds, [("known_real", *arm_seeds(tag, "known_real", test)), ("favourite", fav, (0,))], "score_first", keys=set(fav[0]))
            con(ds, "vs_favourite", {"known_real": 1, "favourite": -1})
            family[f"F4 favourite {MODELS[tag]} {season}"] = (ds, "vs_favourite")
    for tag in ("l31i", "l3i"):
        ds = f"nfl_{tag}"
        write(ds, [(c, nfl_runs(tag, c, "test_21"), OLD) for c in MAIN])
        con(ds, "interaction", {"known_real": 1, "known_fake": -1, "unknown_real": -1, "unknown_fake": 1})
        family[f"F5 NFL interaction {MODELS[tag]}"] = (ds, "interaction")
        ds = f"pair2_{tag}"
        write(ds, [(c, pair2_runs(tag, c, "test_known19"), OLD) for c in MAIN])
        con(ds, "interaction", {"known_real": 1, "known_fake": -1, "unknown_real": -1, "unknown_fake": 1})
        family[f"F5 second pair interaction {MODELS[tag]}"] = (ds, "interaction")
    ds = "grpo_l31i"
    write(ds, [(c, grpo_runs(c, "test_known19"), OLD) for c in MAIN + ("known_result", "unknown_result")])
    con(ds, "interaction", {"known_real": 1, "known_fake": -1, "unknown_real": -1, "unknown_fake": 1})
    con(ds, "result_known_vs_unknown", {"known_result": 1, "unknown_result": -1})
    family["F5 GRPO interaction Llama-3.1-8B"] = (ds, "interaction")
    family["F5 result-only GRPO known vs unknown pool"] = (ds, "result_known_vs_unknown")
    # B7: item-level models on the 2019-20 test, x = log10 P(true) floored at 1e-4.
    for tag in tuple(MODELS) + QWEN:
        x = {k: math.log10(max(v, 1e-4)) for k, v in p_true_19(tag, og).items()}
        cells = ("known_real", "known_fake", "unknown_real", "unknown_fake")
        ds = f"item_{tag}"
        write(ds, [(c, *arm_seeds(tag, c, "test_known19")) for c in cells], x=x)
        con(ds, "slope_known_real", {"known_real:x": 1})
        con(ds, "slope_gap_known", {"known_real:x": 1, "known_fake:x": -1})
        con(ds, "slope_gap_unknown", {"unknown_real:x": 1, "unknown_fake:x": -1})
        con(ds, "slope_interaction", {"known_real:x": 1, "known_fake:x": -1, "unknown_real:x": -1, "unknown_fake:x": 1})
        for lab, x0 in (("p0.01", -2.0), ("p0.1", -1.0), ("p0.5", math.log10(0.5))):
            con(ds, f"gap_known_at_{lab}", {"known_real": 1, "known_fake": -1, "known_real:x": x0, "known_fake:x": -x0})
            con(ds, f"interaction_at_{lab}", {"known_real": 1, "known_fake": -1, "unknown_real": -1, "unknown_fake": 1,
                                             "known_real:x": x0, "known_fake:x": -x0, "unknown_real:x": -x0, "unknown_fake:x": x0})
    with open(MM / "spec.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "contrast", "coef", "weight"])
        w.writerows(spec)
    return family


def read_mm(family):
    res = {}
    for r in csv.DictReader(open(MM / "glmer_contrasts.csv")):
        num = lambda v: None if v in ("NA", "") else float(v)
        e = {k: num(r[k]) for k in ("est", "se", "z", "p")}
        if e["est"] is not None:
            e["odds_ratio"] = math.exp(e["est"])
            e["ci95_log_odds"] = [e["est"] - 1.959964 * e["se"], e["est"] + 1.959964 * e["se"]]
        e.update(singular=r["singular"] == "TRUE", n=int(r["n"]), warn=r["warn"])
        res.setdefault(r["dataset"], {}).setdefault(r["re"], {})[r["contrast"]] = e
    sds = {}
    for r in csv.DictReader(open(MM / "glmer_re.csv")):
        sds.setdefault(r["dataset"], {}).setdefault(r["re"], {})[r["grp"]] = float(r["sd"])
    full = json.load(open(HERE / "r10_s.json"))["holm"]
    fam = {}
    for form in ("adapter", "seed"):
        ps = {k: res[ds][form][c]["p"] for k, (ds, c) in family.items()}
        h = holm(ps)
        fam[form] = {k: {"est_log_odds": res[ds][form][c]["est"], "p": ps[k], "p_holm": h[k]["p_holm"], "reject": h[k]["reject"],
                         "reject_5_seed_per_match": full[k]["reject"]} for k, (ds, c) in family.items()}
        fam[f"{form}_summary"] = {"per_match_rejections": sum(v["reject"] for v in full.values()),
                                  "survive": sum(v["reject"] and v["reject_5_seed_per_match"] for v in fam[form].values()),
                                  "lost": sorted(k for k, v in fam[form].items() if v["reject_5_seed_per_match"] and not v["reject"]),
                                  "gained": sorted(k for k, v in fam[form].items() if v["reject"] and not v["reject_5_seed_per_match"])}
    return {"contrasts": res, "random_effect_sds": sds, "family": fam, "tool": "R 4.5.2, lme4::glmer (binomial, Laplace, bobyqa)"}


# ---------------------------------------------------------------------------------------------------------------
# A5. Near-zero claims at +-5/+-3/+-2 (winners +-6/+-3/+-2)
# ---------------------------------------------------------------------------------------------------------------
def claim(terms, metric):
    x = contrast(terms, metric, ci=False)
    if x is None:
        return None
    sa = hier_p(mats(terms, metric))
    pm = pm_ci90(terms, metric)
    margins = (5, 3, 2) if metric == "exact" else (6, 5, 3, 2)
    return {"metric": metric, "point": x["diff_pts"], "p": x["p"], "n": x["n"], "ci90_per_match": pm, "ci90_seed_aware": sa["ci90"],
            "seed_aware_p": sa["p_boot_plus1"],
            "equivalent": {f"+-{m}": {"per_match": inside(pm, m), "seed_aware": inside(sa["ci90"], m)} for m in margins}}


def near_zero():
    out = {}
    for tag in MODELS:
        kr, kf = arm(tag, "known_real", "test_known25", OLD + NEW), arm(tag, "known_fake", "test_known25", OLD + NEW)
        out[f"after-cutoff twin, exact | {tag}"] = claim([(1, kr), (-1, kf)], "exact")
        out[f"after-cutoff twin, winner | {tag}"] = claim([(1, kr), (-1, kf)], "score_first")
        p = pool24(tag)
        pr, pf = arm(tag, f"{p}_real", "test_known25", OLD + NEW), arm(tag, f"{p}_fake", "test_known25", OLD + NEW)
        if pr and pf:
            out[f"team bound (2024-25 twin on 2025-26) | {tag}"] = claim([(1, pr), (-1, pf)], "exact")
        for test in ("test_known19_mask", "test_known21_mask"):
            kr, kf = arm(tag, "known_real", test, OLD + NEW), arm(tag, "known_fake", test, OLD + NEW)
            if kr and kf:
                out[f"names-hidden test twin {test[5:]} | {tag}"] = claim([(1, kr), (-1, kf)], "exact")
        if tag != "l70i":
            ur, uf = arm(tag, "unknown_real", "test_known19", OLD + NEW), arm(tag, "unknown_fake", "test_known19", OLD + NEW)
            out[f"League Two twin on 2019-20 | {tag}"] = claim([(1, ur), (-1, uf)], "exact")
        if tag in SMALL:
            mr, mf = arm(tag, "knownmask_real", "test_known19", OLD), arm(tag, "knownmask_fake", "test_known19", OLD)
            if mr and mf:
                out[f"names-hidden training twin on 2019-20 | {tag}"] = claim([(1, mr), (-1, mf)], "exact")
    # The pooled after-cutoff twin over the five smaller models: per-match pooled as r10_s, seed-aware as r11_s.
    pool = [(arm(t, "known_real", "test_known25", OLD + NEW), arm(t, "known_fake", "test_known25", OLD + NEW)) for t in SMALL]
    ks = sorted(set.intersection(*(set(r) for a, b in pool for r in a + b)))
    d = [sum(hit(r[k], "exact") for a, _ in pool for r in a) - sum(hit(r[k], "exact") for _, b in pool for r in b) for k in ks]
    rng, n, L = random.Random(0), len(d), 5 * len(OLD + NEW)
    means = sorted(100 * sum(d[rng.randrange(n)] for _ in range(n)) / (L * n) for _ in range(B))
    pm = [means[int(0.05 * B)], means[int(0.95 * B) - 1]]
    sa = json.load(open(HERE / "r11_s.json"))["seed_aware"]["after_cutoff_twin.pooled_5_models"]
    out["after-cutoff twin pooled over five models, exact"] = {
        "metric": "exact", "point": 100 * sum(d) / (L * n), "ci90_per_match": pm, "ci90_seed_aware": sa["ci90"],
        "equivalent": {f"+-{m}": {"per_match": inside(pm, m), "seed_aware": inside(sa["ci90"], m)} for m in (5, 3, 2)}}
    # Halves: the in-grid least-known twins with test names hidden (three seeds).
    for tag, sel in (("l31i", "l31b"), ("l3i", "l3b")):
        r_ = r11_s.load_dir(S12 / "halves" / tag, f"{sel}_leastin_real", OLD, "test_known19_mask", "r7f2/prompts")
        f_ = r11_s.load_dir(S12 / "halves" / tag, f"{sel}_leastin_fake", OLD, "test_known19_mask", "r7f2/prompts")
        if r_ and f_:
            out[f"least-known half twin, names-hidden test | {tag}"] = claim([(1, r_), (-1, f_)], "exact")
    # Winners against the favourite.
    for test in ("test_known19", "test_known25"):
        fav = fav_rows(market(test, AVG))
        kr = arm("l70i", "known_real", test, OLD + NEW)
        out[f"70B result line vs favourite {test[5:]}"] = claim([(1, kr), (-1, fav)], "result_first")
    for tag in ("l70i", "l31i"):
        kr = arm(tag, "known_real", "test_known25", OLD + NEW)
        out[f"score-line winner vs favourite 2025-26 | {tag}"] = claim([(1, kr), (-1, fav_rows(market('test_known25', AVG)))], "score_first")
    q = arm("q14i", "known_real", "test_known25", OLD)
    out["best arm vs favourite 2025-26 (Qwen2.5-14B known real)"] = claim([(1, q), (-1, fav_rows(market("test_known25", AVG)))], "score_first")
    # Other sports and training methods, after the cutoff.
    for tag in ("l31i", "l3i"):
        a, b = nfl_runs(tag, "known_real", "test_25"), nfl_runs(tag, "known_fake", "test_25")
        if a and b:
            out[f"NFL after-cutoff twin | {tag}"] = claim([(1, a), (-1, b)], "exact")
    a, b = grpo_runs("known_real", "test_known25"), grpo_runs("known_fake", "test_known25")
    if a and b:
        out["GRPO after-cutoff twin | l31i"] = claim([(1, a), (-1, b)], "exact")
    # Why +-6 for winners: the spread of per-match paired differences, winner against exact, on the same contrasts.
    ratio = []
    for tag in MODELS:
        kr, kf = arm(tag, "known_real", "test_known25", OLD + NEW), arm(tag, "known_fake", "test_known25", OLD + NEW)
        sd = {}
        for m in ("exact", "score_first"):
            (_, a), (_, b) = mats([(1, kr), (-1, kf)], m)
            sd[m] = float(np.std(a.mean(0) - b.mean(0), ddof=1))
        ratio.append(sd["score_first"] / sd["exact"])
    out["_winner_vs_exact_sd_ratio"] = {"per_model": dict(zip(MODELS, ratio)), "mean": float(np.mean(ratio))}
    claims = {k: v for k, v in out.items() if v and not k.startswith("_")}
    out["_summary"] = {}
    for kind, margins in (("exact", (5, 3, 2)), ("winner", (6, 5, 3, 2))):
        sel = {k: v for k, v in claims.items() if (v["metric"] == "exact") == (kind == "exact")}
        out["_summary"][kind] = {"n": len(sel), **{f"+-{m}": {ci: sum(v["equivalent"][f"+-{m}"][ci] for v in sel.values())
                                                             for ci in ("per_match", "seed_aware")} for m in margins}}
    return out


# ---------------------------------------------------------------------------------------------------------------
# B7 (summary without a model). Gaps by the test match's P(true)
# ---------------------------------------------------------------------------------------------------------------
def gaps_by_p(og):
    out = {}
    bins = (("<0.1", 0, 0.1), ("0.1-0.5", 0.1, 0.5), (">=0.5", 0.5, 1.01))
    for tag in tuple(MODELS) + QWEN:
        p = p_true_19(tag, og)
        c = {cell: arm_seeds(tag, cell, "test_known19")[0] for cell in MAIN}
        res = out[tag] = {"mean_p_true": float(np.mean(list(p.values())))}
        for lab, lo, hi in bins:
            keys = [k for k, v in p.items() if lo <= v < hi]
            if not keys:
                res[lab] = {"n": 0}
                continue
            res[lab] = {"n": len(keys), "gap": contrast([(1, c["known_real"]), (-1, c["known_fake"])], "exact", keys=keys),
                        "interaction": contrast([(1, c["known_real"]), (-1, c["known_fake"]), (-1, c["unknown_real"]), (1, c["unknown_fake"])],
                                                "exact", keys=keys)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# B8. Big six on the halves
# ---------------------------------------------------------------------------------------------------------------
def big_six():
    teams = {}
    files = [RR / "r7f2" / "prompts" / "train_known_real.jsonl", RR / "r9g" / "prompts" / "probe_cand.jsonl",
             *(RR / "r9g" / "prompts").glob("train_*_real.jsonl"), *(RR / "r12s" / "prompts").glob("*.jsonl")]
    for f in files:
        for line in open(f):
            m = json.loads(line)["metadata"]
            teams[m["fixture_id"]] = (m["home_team"], m["away_team"])
    big = lambda fid: bool(set(teams[fid]) & r9_g.BIG6)
    new = json.load(open(RR / "r12s" / "prompts" / "manifest_halves.json"))
    k6 = r9_g.big6_keys("test_known19")
    out = {}
    for tag, sel in (("l31i", "l31b"), ("l3i", "l3b")):
        old = json.load(open(RR / "r9g" / "prompts" / f"manifest_{sel}.json"))
        halves = {"best": old["best"]["ids"], "least": old["least"]["ids"], "least_in_grid": new[sel]["ids"]}
        res = out[tag] = {"pool_share_big6": {h: (sum(big(i) for i in ids if i in teams) / len(ids), sum(i in teams for i in ids), len(ids))
                                              for h, ids in halves.items()}}
        for test in ("test_known19", "test_known19_mask"):
            src = {"best": (RR / "r9g" / "results" / tag, f"{sel}_best"), "least": (RR / "r9g" / "results" / tag, f"{sel}_least"),
                   "least_in_grid": (S12 / "halves" / tag, f"{sel}_leastin")}
            for h, (d, name) in src.items():
                r_ = r11_s.load_dir(d, f"{name}_real", OLD, test, "r7f2/prompts")
                f_ = r11_s.load_dir(d, f"{name}_fake", OLD, test, "r7f2/prompts")
                if not (r_ and f_):
                    continue
                allk = set(r_[0])
                for part, keys in (("big6", k6 & allk), ("other", allk - k6)):
                    x = contrast([(1, r_), (-1, f_)], "exact", keys=keys)
                    x["real_exact"] = mean_hit(r_, keys=keys)
                    res.setdefault(test, {}).setdefault(h, {})[part] = x
            if "least_in_grid" in res.get(test, {}):
                r_ = r11_s.load_dir(S12 / "halves" / tag, f"{sel}_leastin_real", OLD, test, "r7f2/prompts")
                f_ = r11_s.load_dir(S12 / "halves" / tag, f"{sel}_leastin_fake", OLD, test, "r7f2/prompts")
                allk = set(r_[0])
                # big six minus other, per match: the difference of the two twins (two-sample, matches permuted).
                d = {k: np.mean([hit(r[k], "exact") for r in r_]) - np.mean([hit(r[k], "exact") for r in f_]) for k in allk}
                res[test]["least_in_grid"]["big6_minus_other"] = perm_diff([d[k] for k in allk & k6], [d[k] for k in allk - k6])
    return out


def perm_diff(a, b, n=B, seed=0):
    """Difference of means (points) of two groups of per-match values, two-sided permutation p."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    obs = a.mean() - b.mean()
    allv, na = np.concatenate([a, b]), len(a)
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n):
        rng.shuffle(allv)
        hits += abs(allv[:na].mean() - allv[na:].mean()) >= abs(obs) - 1e-12
    return {"diff_pts": 100 * float(obs), "p_perm": (hits + 1) / (n + 1), "n_a": len(a), "n_b": len(b)}


# ---------------------------------------------------------------------------------------------------------------
# B9. The World Cup pilot by model family
# ---------------------------------------------------------------------------------------------------------------
def world_cup():
    import r7_f1
    pre = {"l31i": "", "mi": "mistral_", "q7i": "qwen_", "q14i": "qwen14_"}
    probe = {"l31i": "base__probe_recall", "mi": "mistral_base__probe_recall", "q7i": "qwen_base__probe_recall",
             "q14i": "qwen14_base__probe_recall"}
    out = {}
    for tag, p in pre.items():
        res = out[tag] = {}
        for lab, pf, prompts in (("2022", "", "probe_recall.jsonl"), ("2026", "_2026", "probe_recall_2026.jsonl")):
            f = RR / "results" / f"{probe[tag]}{pf}.json"
            if f.exists():
                res[f"probe_{lab}"] = r7_f1.exact_stats(f, RR / "prompts" / prompts)[1]
        for suf, label, prompts, named in (("eval", "2022 named", "prompts/eval.jsonl", True), ("fullmask", "2022 masked", "prompts/eval.jsonl", None),
                                           ("eval2026", "2026 named", "prompts2026/eval.jsonl", True)):
            arms = {}
            for cell in ("std", "fakescore"):
                fs = [RR / "results" / f"{p}{cell}_n192_s{s}__{suf}.json" for s in OLD]
                if not all(f.exists() for f in fs):
                    break
                arms[cell] = [{r["match"]: r for r in load_rows(f, prompts, r10_s.PARSE) if named is None or r["anon"] != named} for f in fs]
            if len(arms) == 2:
                x = contrast([(1, arms["std"]), (-1, arms["fakescore"])], "exact")
                res[label] = {"real_exact": x["rates"][0], "fake_exact": x["rates"][1], "twin": x["diff_pts"], "p": x["p"], "ci95": x["ci95"], "n": x["n"]}
        if "2022 named" in res and "2026 named" in res:
            res["twin_2022_minus_2026"] = res["2022 named"]["twin"] - res["2026 named"]["twin"]
    return out


# ---------------------------------------------------------------------------------------------------------------
# C10. The result line against the odds
# ---------------------------------------------------------------------------------------------------------------
def lines(rs, mk):
    rows = [r[k] for r in rs for k in r if k in mk]
    n = len(rows)
    pi = lambda r, o: mk[r["match"]][1][OUTCOMES.index(o)] if o in OUTCOMES else float("nan")
    fav = lambda r: mk[r["match"]][0]
    share = lambda f, sub=rows: {o: 100 * sum(f(r) == o for r in sub) / len(sub) for o in OUTCOMES}
    acc = lambda sub, key: 100 * sum(r[key] == r["y"] for r in sub) / len(sub) if sub else None
    isfav = lambda sub, key: 100 * sum(r[key] == fav(r) for r in sub) / len(sub) if sub else None
    ex, nx = [r for r in rows if r["g"] == r["gt"]], [r for r in rows if r["g"] != r["gt"]]
    return {"n_answers": n, "result_line_share": share(lambda r: r["t"]), "score_line_share": share(lambda r: r["s"]),
            "actual_share": share(lambda r: r["y"]),
            "odds_implied_mean": {o: 100 * float(np.mean([pi(r, o) for r in rows])) for o in OUTCOMES},
            "favourite_share": share(fav),
            "result_line_is_favourite": isfav(rows, "t"), "score_line_is_favourite": isfav(rows, "s"),
            "mean_implied_p_result_line": 100 * float(np.nanmean([pi(r, r["t"]) for r in rows])),
            "mean_implied_p_favourite": 100 * float(np.mean([max(mk[r["match"]][1]) for r in rows])),
            "acc_if_drawn_from_odds": 100 * float(np.mean([sum(p * p for p in mk[r["match"]][1]) for r in rows])),
            "acc_result_line": acc(rows, "t"), "acc_score_line": acc(rows, "s"),
            "acc_favourite": 100 * float(np.mean([fav(r) == r["y"] for r in rows])),
            "lines_disagree": 100 * sum(r["t"] != r["s"] for r in rows) / n,
            "given_score_right": {"n": len(ex), "acc_result_line": acc(ex, "t"), "result_line_is_favourite": isfav(ex, "t")},
            "given_score_wrong": {"n": len(nx), "acc_result_line": acc(nx, "t"), "acc_score_line": acc(nx, "s"),
                                  "result_line_is_favourite": isfav(nx, "t"), "score_line_is_favourite": isfav(nx, "s"),
                                  "acc_favourite": 100 * float(np.mean([fav(r) == r["y"] for r in nx])) if nx else None}}


def field_order():
    out = {}
    for test in ("test_known19", "test_known25"):
        mk = market(test, AVG)
        for tag in MODELS:
            out[f"{tag} result-first {test}"] = lines(arm(tag, "known_real", test, OLD + NEW), mk)
        for tag in ("l31i", "l70i"):
            rs = r11_s.load_dir(RR / "r11s" / "results" / "swap" / tag, "known_real_swap", OLD, test, "r7f2/prompts")
            if rs:
                out[f"{tag} score-first {test}"] = lines(rs, mk)
    return out


# ---------------------------------------------------------------------------------------------------------------
# C11. Expected value: how much of a winner effect recalled scores explain
# ---------------------------------------------------------------------------------------------------------------
def ev_split(a_runs, b_runs):
    """Winner (score-implied) difference A - B split exactly into the part recalled scores carry and the rest:
    wA - wB = (eA - eB)(1 - wB*) + (1 - eA)(wA* - wB*), with w* the winner accuracy among answers whose score is wrong."""
    ks = sorted(set.intersection(*(set(r) for r in a_runs + b_runs)))
    def parts(rs):
        rows = [r[k] for r in rs for k in ks]
        e = np.mean([r["g"] == r["gt"] for r in rows])
        w = np.mean([hit(r, "score_first") for r in rows])
        nx = [r for r in rows if r["g"] != r["gt"]]
        return float(e), float(w), float(np.mean([hit(r, "score_first") for r in nx]))
    eA, wA, wAs = parts(a_runs)
    eB, wB, wBs = parts(b_runs)
    return {"exact_diff": 100 * (eA - eB), "winner_diff": 100 * (wA - wB), "recall_part": 100 * (eA - eB) * (1 - wBs),
            "rest": 100 * (1 - eA) * (wAs - wBs), "half_rule": 50 * (eA - eB), "winner_acc_b_when_score_wrong": 100 * wBs,
            "winner_acc_a_when_score_wrong": 100 * wAs, "n": len(ks)}


def expected_value():
    out = {}
    for tag in MODELS:
        kr = arm(tag, "known_real", "test_known19", OLD + NEW)
        refs = {"gap": arm(tag, "known_fake", "test_known19", OLD + NEW),
                "adds_same_league": arm(tag, f"{pool24(tag)}_real", "test_known19", OLD + NEW),
                "adds_league_two": None if tag == "l70i" else arm(tag, "unknown_real", "test_known19", OLD + NEW),
                "name_effect": arm(tag, "knownmask_real", "test_known19", OLD)}
        out[tag] = {k: ev_split(kr, v) for k, v in refs.items() if v}
        km = arm(tag, "known_real", "test_known19_mask", OLD + NEW)
        if km:
            out[tag]["names_shown_vs_hidden_at_test"] = ev_split(kr, km)
    return out


# ---------------------------------------------------------------------------------------------------------------
# C12. The 2024-25 arms
# ---------------------------------------------------------------------------------------------------------------
def icl_rows(tag, test):
    d = {"l31i": RR / "r7f2" / "results", "l70i": RR / "r8h3" / "results"}.get(tag, RR / "r8h1" / "results" / tag)
    f = d / f"icl__{test}.json"
    return [{r["match"]: r for r in load_rows(f, f"r7f2/prompts/{test}.jsonl", r10_s.PARSE)}] if f.exists() else None


def arms24():
    out = {}
    for tag in MODELS:
        p = pool24(tag)
        res = out[tag] = {"pool": p}
        for test in TESTS:
            row = {}
            for cell in (f"{p}_real", f"{p}_fake", "known_real", "known_fake", "unknown_real"):
                rs, seeds = arm_seeds(tag, cell, test)
                if rs:
                    row[cell.replace(p, "2024_25")] = {"exact": mean_hit(rs), "winner_score": mean_hit(rs, "score_first"), "n_seeds": len(seeds)}
            if icl := icl_rows(tag, test):
                row["5_shot"] = {"exact": mean_hit(icl), "winner_score": mean_hit(icl, "score_first")}
            if row:
                res[test] = row
    return out


# ---------------------------------------------------------------------------------------------------------------
# C13. Four explanations
# ---------------------------------------------------------------------------------------------------------------
SCORE = re.compile(r"Score:\s*(\d+)\s*-\s*(\d+)")


def nfl_unknown():
    import r9_x_nfl as nfl
    out = {}
    train = {}
    for cell in ("unknown_real", "unknown_fake", "known_real", "known_fake"):
        sc = []
        for line in open(nfl.D / "nfl" / "prompts" / f"train_{cell}.jsonl"):
            m = SCORE.search(json.loads(line)["messages"][-1]["content"])
            sc.append((int(m[1]), int(m[2])))
        train[cell] = Counter(sc)
    top = {s for s, _ in train["unknown_real"].most_common(10)}
    out["train_unknown_top10_scores"] = [f"{h}-{a}" for h, a in sorted(top)]
    out["train_score_marginals_equal"] = {pool: train[f"{pool}_real"] == train[f"{pool}_fake"] for pool in ("unknown", "known")}
    for tag in ("l3i", "l31i"):
        for test in ("test_21", "test_21_mask", "test_25"):
            c = {cell: nfl_runs(tag, cell, test) for cell in MAIN}
            if not all(c.values()):
                continue
            res = out.setdefault(tag, {})[test] = {}
            for cell, rs in c.items():
                rows = [r[k] for r in rs for k in r]
                cnt = Counter(r["g"] for r in rows)
                (mode, k), = cnt.most_common(1)
                hits = [r for r in rows if r["g"] == r["gt"]]
                res[cell] = {"exact_per_seed": [100 * float(np.mean([r[k]["g"] == r[k]["gt"] for k in r])) for r in rs],
                             "exact": 100 * len(hits) / len(rows), "modal_answer": f"{mode[0]}-{mode[1]}" if mode else None,
                             "modal_share": 100 * k / len(rows), "distinct_answers": len(cnt),
                             "answers_in_train_top10": 100 * sum(r["g"] in top for r in rows) / len(rows),
                             "hits_on_top10_scores": 100 * sum(r["gt"] in top for r in hits) / len(rows),
                             "hits_on_other_scores": 100 * sum(r["gt"] not in top for r in hits) / len(rows),
                             "winner_score": 100 * float(np.mean([hit(r, "score_first") for r in rows]))}
            res["twin_unknown"] = contrast([(1, c["unknown_real"]), (-1, c["unknown_fake"])], "exact")
            res["twin_known"] = contrast([(1, c["known_real"]), (-1, c["known_fake"])], "exact")
            truth = Counter(r["gt"] for r in c["known_real"][0].values())
            res["test_share_top10"] = 100 * sum(v for s, v in truth.items() if s in top) / sum(truth.values())
    return out


def icl_two():
    """Llama-3.1-8B's 5-shot answers with the main rows' demonstrations (Premier League 2017-18) and with the second
    pair's (2014-15), on the same 200 test matches."""
    out, rows = {}, {}
    for name, res_dir, d in (("2016-18 pool demos (main rows)", RR / "r7f2" / "results", "r7f2"),
                             ("2013-15 pool demos (second-pair rows)", RR / "r8h2" / "results" / "l31i", "r8h2")):
        demos = json.load(open(RR / d / "prompts" / "icl_demos_known.json"))
        sc = [f"{m[1]}-{m[2]}" for m in SCORE.finditer(json.dumps(demos["named"]))]
        res = out[name] = {"demo_scores_named": sc}
        for test in ("test_known19", "test_known19_mask"):
            r = {x["match"]: x for x in load_rows(res_dir / f"icl__{test}.json", f"{d}/prompts/{test}.jsonl", r10_s.PARSE)}
            rows[(d, test)] = r
            ans = Counter(f"{x['g'][0]}-{x['g'][1]}" if x["g"] else None for x in r.values())
            res[test] = {"exact": 100 * float(np.mean([x["g"] == x["gt"] for x in r.values()])), "top_answers": ans.most_common(4),
                         "answers_copying_a_demo_score": 100 * sum(v for a, v in ans.items() if a in sc) / len(r),
                         "exact_on_answers_copying_a_demo": 100 * float(np.mean([x["g"] == x["gt"] for x in r.values() if x["g"] and f"{x['g'][0]}-{x['g'][1]}" in sc] or [0]))}
    for test in ("test_known19", "test_known19_mask"):
        out[f"paired_2013_15_minus_2016_18.{test}"] = contrast([(1, [rows[("r8h2", test)]]), (-1, [rows[("r7f2", test)]])], "exact")
    return out


def l70_league_two():
    j = json.load(open(HERE / "r8_h3.json"))["probe"]
    kr = arm("l70i", "known_real", "test_known19", OLD + NEW)
    ur = arm("l70i", "unknown_real", "test_known19", OLD + NEW)
    terms = [(1, kr), (-1, ur)]
    return {"probe_league_two_pool": j["llama70b.train_unknown.grid"], "probe_league_two_pool_greedy": j["llama70b.train_unknown.greedy_exact"],
            "probe_league_two_test": j["llama70b.test_unknown19.grid"],
            "adds_against_league_two": {"per_match": contrast(terms, "exact"), "seed_aware": hier_p(mats(terms))},
            "family_reference_used": "Premier League 2024-25 (analysis/r11_s.py practical(): the 70B's reference is the 2024-25 pool)"}


def yes_no_base():
    out = {}
    R11 = RR / "r11q"
    for tag in ("q7i", "g2i", "mi", "l31i", "l70i"):
        probe ={form: {r["id"]: r["lp_yes"] - r["lp_no"] for r in json.load(open(R11 / "results" / "probe" / f"{tag}__all{suf}.json"))["rows"]}
                 for form, suf in (("orig", ""), ("neg", "_neg"))}
        rows = []
        # The base file has one row per test item in prompt order; pair them with the metadata in the same order.
        items = [json.loads(l)["metadata"] for l in open(R11 / "prompts" / "sft" / tag / "test_known.jsonl")]
        brows = json.load(open(R11 / "results" / tag / "base__test_known.json"))["rows"]
        assert len(items) == len(brows) and all(i["id"] == b["id"] for i, b in zip(items, brows))
        for i, b in zip(items, brows):
            mb = b["lp_yes"] - b["lp_no"]
            mp = probe[i["form"]].get(i["id"])
            rows.append({"yes": i["answer"] == "yes", "base_yes": mb > 0, "probe_yes": None if mp is None else mp > 0, "probe_margin": mp, "form": i["form"]})
        n = len(rows)
        acc = lambda sub: 100 * sum(r["yes"] == r["base_yes"] for r in sub) / len(sub) if sub else None
        withp = [r for r in rows if r["probe_yes"] is not None]
        res = out[tag] = {"n": n, "base_acc": acc(rows), "truth_yes": 100 * sum(r["yes"] for r in rows) / n,
                          "base_says_yes": 100 * sum(r["base_yes"] for r in rows) / n,
                          "base_acc_on_yes_items": acc([r for r in rows if r["yes"]]), "base_acc_on_no_items": acc([r for r in rows if not r["yes"]]),
                          "n_with_probe": len(withp),
                          "probe_acc": 100 * sum(r["yes"] == r["probe_yes"] for r in withp) / len(withp) if withp else None,
                          "base_agrees_with_probe": 100 * sum(r["base_yes"] == r["probe_yes"] for r in withp) / len(withp) if withp else None}
        if withp:
            m = np.array([abs(r["probe_margin"]) for r in withp])
            cuts = np.quantile(m, [1 / 3, 2 / 3])
            for lab, lo, hi in (("probe_margin_low_third", -1, cuts[0]), ("probe_margin_mid_third", cuts[0], cuts[1]), ("probe_margin_top_third", cuts[1], np.inf)):
                res[f"base_acc_{lab}"] = acc([r for r, v in zip(withp, m) if lo < v <= hi])
    return out


# ---------------------------------------------------------------------------------------------------------------
# C14. COVID restart
# ---------------------------------------------------------------------------------------------------------------
def covid():
    meta = {m["fixture_id"]: m for m in (json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / "test_known19.jsonl"))}
    after = {k for k, m in meta.items() if m["date"] >= RESTART}
    before = set(meta) - after
    mk = market("test_known19", AVG)
    grp = {"before": before, "after": after}
    out = {"restart": RESTART, "n": {g: len(v) for g, v in grp.items()},
           "home_win_share": {g: 100 * sum(meta[k]["result"] == "home_win" for k in v) / len(v) for g, v in grp.items()},
           "favourite_acc": {g: 100 * sum(mk[k][0] == mk[k][2] for k in v if k in mk) / sum(k in mk for k in v) for g, v in grp.items()},
           "models": {}}
    for tag in MODELS:
        u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        c = {cell: arm(tag, cell, "test_known19", OLD + NEW) for cell in ("known_real", "known_fake") + u}
        res = out["models"][tag] = {}
        per = {}
        for name, terms in (("gap", [(1, c["known_real"]), (-1, c["known_fake"])]),
                            ("interaction", [(1, c["known_real"]), (-1, c["known_fake"]), (-1, c[u[0]]), (1, c[u[1]])])):
            for g, keys in grp.items():
                res[f"{name}_{g}"] = contrast(terms, "exact", keys=keys)
            d = {k: sum(sign * np.mean([hit(r[k], "exact") for r in rs]) for sign, rs in terms) for k in meta}
            res[f"{name}_after_minus_before"] = perm_diff([d[k] for k in after], [d[k] for k in before])
        res["known_real_exact"] = {g: mean_hit(c["known_real"], keys=keys) for g, keys in grp.items()}
    return out


# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--only", default=None, help="comma-separated section names (for testing)")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    og = json.load(open(HERE / "r12_s.json"))["ogrid"]
    path = HERE / "r13_s.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    sections = {"adds_holm": adds_holm, "heldout": heldout, "seed_sd": seed_sd, "near_zero": near_zero,
                "gaps_by_p": lambda: gaps_by_p(og), "big_six": big_six, "world_cup": world_cup, "field_order": field_order,
                "expected_value": expected_value, "arms24": arms24, "nfl_unknown": nfl_unknown, "icl_two": icl_two,
                "l70_league_two": l70_league_two, "yes_no_base": yes_no_base, "covid": covid}
    only = set(args.only.split(",")) if args.only else None
    for name, f in sections.items():
        if only is None or name in only:
            out[name] = f()
            print(name, "done", flush=True)
            path.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    if only is None or "mixed" in only:
        family = export_mm(og)
        subprocess.run([args.rscript, str(HERE / "r13_s_glmer.R"), str(MM)], check=True)
        out["mixed"] = read_mm(family)
        print("mixed done", flush=True)
    if only is None or "clogit" in only:
        subprocess.run([args.rscript, str(HERE / "r13_s_clogit.R"), str(MM)], check=True)
        out["clogit"] = {r["dataset"]: {k: float(r[k]) for k in ("est", "se", "p", "informative_matches")}
                         for r in csv.DictReader(open(MM / "clogit.csv"))}
        print("clogit done", flush=True)
    path.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
