"""Round-16 S: CPU checks for the fifth blind review (notes/review_blind5_oct28.md), saved outputs only.

    python analysis/r16_s.py --repo <football-llm-scaling checkout>

One key per item in analysis/r16_s.json:
  reconcile  1  the numbers the review flags: Llama-3.1-8B's training-name effect after the cutoff with five and three
                seeds of the named arm (and the split it feeds); the 22 net result gains, listed, and the six test-name
                gains that make the 28 of Appendix E; the League Two families of the gain and of its recall part over the
                same five models; every rank correlation of knowledge against the gap, with its subset and measure; the
                70B model's two gaps and the 25.8 / 5.6 / 20.3 rounding.
  unparsed   2  answers with no score line or no stated result, per model, arm and test (names shown or hidden, before
                or after the cutoff), and the most they could move an unlock or a gap.
  probe_hits 3  per model, the share of the fine-tuned (real Premier League) exact hits on 2019-20 that the direct
                question flags as known (P(true) >= 0.5) or answers right, and the base model's own greedy accuracy.
  typical    4  the unlock on test matches whose true score is typical or atypical by a memory-free model (closing
                odds, Dixon-Coles; and a Poisson model of the final table), split at the median and the bottom tercile.
  methods    5  fake-score draws, test and pool sampling, the odds margin, the reasoning sentence, documented cutoffs and
                optimiser steps, from the code and the files.
  pricing    6  inputs for pricing two GPU checks, and how far the names-hidden prompt identifies its match for a reader
                who knows the season's results (points and games played only).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import r10_s
import r12_s
import r13_s
import r14_s
from bookmaker_baseline import NAMES, ODDS
from r10_s import MODELS, NEW, OLD, contrast, runs
from r11_s import matrix
from r13_s import arm, hier_p, holm, mean_hit
from r14_s import NINE, SMALL, boot_did, keys_of, paired, within
from rerun_numbers import RR

HERE = Path(__file__).resolve().parent
AVG = ("AvgCH", "AvgCD", "AvgCA")
OU = ("AvgC>2.5", "AvgC<2.5")
SEASON = {"test_known19": "E0_2019-20", "test_known25": "E0_2025-26"}
KNOWING = SMALL + ("l70i",)


def ci(e, key="ci95"):
    return [round(e[key][0], 1), round(e[key][1], 1)]


# ---------------------------------------------------------------------------------------------------------------
# 1. Reconcile
# ---------------------------------------------------------------------------------------------------------------
def name_effect():
    """The training-name effect (named arm minus names-hidden-training arm, both on the names-shown test) with three
    seeds of each arm (42-44) and with all five seeds of the named arm; the names-hidden arm has three. The split:
    effect = the names-hidden arm's penalty for seeing names (its own format minus the names-shown test) + each arm in
    its own format (named arm on names shown minus names-hidden arm on names hidden)."""
    out = {}
    for tag in SMALL:
        for t in ("19", "25"):
            km_n, km_m = arm(tag, "knownmask_real", f"test_known{t}", OLD), arm(tag, "knownmask_real", f"test_known{t}_mask", OLD)
            kr3, kr5 = arm(tag, "known_real", f"test_known{t}", OLD), arm(tag, "known_real", f"test_known{t}", OLD + NEW)
            if not (km_n and km_m and kr3):
                continue
            for m in ("score_first", "result_first", "exact"):
                e = out.setdefault(tag, {}).setdefault(f"{m}_{t}", {})
                for lab, kr in (("named_3_seeds", kr3), ("named_5_seeds", kr5)):
                    if not kr:
                        continue
                    ks = keys_of(kr, km_n, km_m)
                    e[lab] = {"named": mean_hit(kr, m, ks), "hidden_training": mean_hit(km_n, m, ks),
                              "effect": hier_p([(1, matrix(kr, ks, m)), (-1, matrix(km_n, ks, m))]),
                              "per_match": contrast([(1, kr), (-1, km_n)], m),
                              "own_format": hier_p([(1, matrix(kr, ks, m)), (-1, matrix(km_m, ks, m))])}
                ks = keys_of(km_n, km_m)
                e["names_hidden_arm_penalty"] = hier_p([(1, within(km_m, km_n, m, ks))])
    five = json.load(open(HERE.parent / "paper_v2" / "tools" / "five_seed.json"))["l31i"]["test_known25"]["named_vs_masked_training_real"]["score_first"]
    out["figure_4a_source"] = {"file": "paper_v2/tools/five_seed.json (make_figures.py)", "score_first_25": five["diff_pts"], "rates": five["rates"]}
    return out


def result_gain_list():
    """The 22 net implied-result gains of round 15, listed, plus the six names-shown-minus-hidden-at-test gains (the
    real Premier League arm's own unlock on the implied result), which with them make the 28 pairs of Appendix E."""
    r15 = json.load(open(HERE / "r15_s.json"))["result_gains"]["net_gains"]
    ev = json.load(open(HERE / "r13_s.json"))["expected_value"]
    rows = {}
    for k, v in sorted(r15.items()):
        n = v["net"]
        rows[k] = {"gain_19": v["result_gain_19"], "gain_25": v["result_gain_25"], "net": round(n["point"], 1), "net_ci95": ci(n),
                   "p": n["p_boot_plus1"], "holds": n["ci95"][0] > 0, "recall_part_19": v["recall_part_19"]}
    for tag in KNOWING:
        n19, m19, s = paired(tag, "known_real", "test_known19", "test_known19_mask")
        n25, m25 = arm(tag, "known_real", "test_known25", s), arm(tag, "known_real", "test_known25_mask", s)
        if not (n19 and n25 and m25):
            continue
        k19, k25 = keys_of(n19, m19), keys_of(n25, m25)
        d19, d25 = within(n19, m19, "score_first", k19), within(n25, m25, "score_first", k25)
        n = boot_did(d19, d25)
        rows[f"{tag} names_shown_vs_hidden_at_test"] = {"gain_19": round(100 * float(d19.mean()), 1), "gain_25": round(100 * float(d25.mean()), 1),
                                                         "net": round(n["point"], 1), "net_ci95": ci(n), "p": n["p_boot_plus1"],
                                                         "holds": n["ci95"][0] > 0, "n_seeds": len(s),
                                                         "recall_part_19": ev[tag]["names_shown_vs_hidden_at_test"]["recall_part"]}
    hold22 = [k for k, v in rows.items() if v["holds"] and "names_shown" not in k]
    hold28 = [k for k, v in rows.items() if v["holds"]]
    return {"rows": rows, "n_22": sum("names_shown" not in k for k in rows), "hold_22": hold22, "n_28": len(rows), "hold_28": hold28}


def league_two_families():
    """The known-pool gain against League Two (Appendix E) and its recall part (Section 4.3), over the same five
    7-12B models, per match and seed-aware, with Holm's correction over those five. The 70B model knows League Two, so
    round 13 used its 2024-25 arm in its place and round 14 its League Two arm; both are shown apart."""
    a = json.load(open(HERE / "r13_s.json"))["adds_holm"]["league_two"]
    r = json.load(open(HERE / "r14_s.json"))["recall_gain"]["league_two"]
    out = {}
    for name, src, pm, sa in (("gain", a, lambda v: v["per_match"]["p"], lambda v: v["seed_aware"]["p_boot_plus1"]),
                              ("recall_part", r, lambda v: v["per_match"]["p"], lambda v: v["seed_aware"]["p_boot_plus1"])):
        e = out[name] = {}
        for test, f in (("per_match", pm), ("seed_aware", sa)):
            h = holm({t: f(src[t]) for t in SMALL})
            e[test] = {t: {"p": f(src[t]), "p_holm": h[t]["p_holm"], "holds": h[t]["reject"]} for t in SMALL}
            e[f"{test}_holds"] = [MODELS[t] for t in SMALL if h[t]["reject"]]
        e["point"] = {t: round(src[t]["per_match"]["diff_pts"], 1) for t in SMALL}
    out["l70i"] = {"gain_round13_reference": a["l70i"]["reference"], "gain_round13_point": round(a["l70i"]["per_match"]["diff_pts"], 1),
                   "recall_part_round14_note": r["l70i"]["note"], "recall_part_round14_point": round(r["l70i"]["per_match"]["diff_pts"], 1)}
    return out


def correlations():
    """Every rank correlation of knowledge of the Premier League pool against its real-fake gap that the paper prints,
    with its models, knowledge measure and source."""
    d = json.load(open(HERE / "r8_h1.json"))["dose_response"]
    th = json.load(open(HERE / "r14_s.json"))["thresholds"]["correlation"]
    import r8_h1
    f5 = json.load(open(HERE.parent / "paper_v2" / "tools" / "five_seed.json"))
    s = json.load(open(HERE / "r10_s.json"))["models"]
    pts = [list(p) for p in d["points"]]
    for p in pts:
        if p[0] in s:
            p[3] = s[p[0]]["test_known19"]["5"]["twin_known"]["diff_pts"]
    kn = [p for p in pts if p[0] in SMALL]
    sp = lambda x, y: (r8_h1.spearman(x, y), r8_h1.perm_p(x, y))
    rho = lambda ps, i: dict(zip(("rho", "p_exact"), sp([p[i] for p in ps], [p[3] for p in ps])))
    return {
        "registered": {"what": "real-fake gap (2019-20, exact) against the share of the Premier League pool with P(true) >= 0.5, "
                               "every model other than the 70B", "prediction": "rho >= 0.7 over six models (round 8, before any job); "
                               "rho >= 0.8 with the two Gemma models added (written before the Gemma runs)",
                       "eight_models": rho(pts, 1), "met": False},
        "mean_p_eight_models": {**rho(pts, 2), "label": "same models, knowledge as mean P(true) (the x-axis of Figure 3b)"},
        "threshold_sweep_eight_models": {k: round(v["rho"], 3) for k, v in th.items() if k.endswith("eight")},
        "five_knowing_7_12B": {**rho(kn, 1), "label": "share known, Llama-3.1-8B, Llama-3-8B, Mistral-7B, Gemma-2-9B, Gemma-3-12B"},
        "six_knowing_with_70B": {k: round(v["rho"], 3) if k.endswith("knowing_only") else v for k, v in th.items() if k.endswith("knowing_only")},
        "nine_with_70B": {k: {"rho": round(v["rho"], 3), "p": v["p_perm"]} for k, v in th.items() if k.endswith("nine_with_70B")},
        "points": {p[0]: {"share_known": round(p[1], 3), "mean_p": round(p[2], 3), "gap": round(p[3], 1)} for p in pts},
        "five_seed_file_models": sorted(f5)}


def arithmetic():
    g = {}
    for name, real, fake in (("premier_league_pool", "known_real", "known_fake"), ("league_two_pool", "unknown_real", "unknown_fake")):
        a, b = arm("l70i", real, "test_known19", OLD + NEW), arm("l70i", fake, "test_known19", OLD + NEW)
        g[name] = {"real": round(mean_hit(a), 2), "fake": round(mean_hit(b), 2), "gap": round(mean_hit(a) - mean_hit(b), 2)}
    mm = json.load(open(HERE / "r12_s.json"))["grid_real"]["missed_memory"]["l31i"]
    return {"l70i_gaps_19": g, "missed_memory_l31i": mm}


def reconcile():
    return {"name_effect": name_effect(), "result_gains": result_gain_list(), "league_two": league_two_families(),
            "correlations": correlations(), "arithmetic": arithmetic()}


# ---------------------------------------------------------------------------------------------------------------
# 2. Unparsed answers
# ---------------------------------------------------------------------------------------------------------------
def unparsed():
    d = json.load(open(HERE / "r15_s.json"))["draws"]
    table, by_cond = {}, defaultdict(list)
    for tag, cs in d.items():
        if tag.startswith("_"):
            continue
        for cell, ts in cs.items():
            for t, v in ts.items():
                table.setdefault(tag, {}).setdefault(cell, {})[t] = {"score": v["unparsed_score"], "result": v["unparsed_result"], "n": v["n"]}
                kind = "5_shot" if cell == "5_shot" else "fake" if cell.endswith("fake") else "real"
                by_cond[f"{kind} {t}"].append((v["unparsed_score"], v["unparsed_result"], f"{tag} {cell}"))
    summary = {k: {"mean_score": round(float(np.mean([x[0] for x in v])), 3), "max_score": max(x[0] for x in v),
                   "mean_result": round(float(np.mean([x[1] for x in v])), 3), "max_result": max(x[1] for x in v),
                   "worst": max(v)[2], "n_arms": len(v)} for k, v in sorted(by_cond.items())}
    # The most unparsed answers could move each net unlock (names shown minus hidden, before minus after) and each
    # pre-cutoff gap (real minus fake): an unparsed answer counts as wrong, so a difference in unparsed shares bounds it.
    unl, gap = [], []
    for tag, cs in table.items():
        for cell, ts in cs.items():
            if all(t in ts for t in ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")):
                u = {t: ts[t]["score"] for t in ts}
                unl.append((abs((u["test_known19_mask"] - u["test_known19"]) - (u["test_known25_mask"] - u["test_known25"])), f"{tag} {cell}"))
        for real, fake in (("known_real", "known_fake"), ("unknown_real", "unknown_fake")):
            if real in cs and fake in cs and "test_known19" in cs[real] and "test_known19" in cs[fake]:
                gap.append((abs(cs[fake]["test_known19"]["score"] - cs[real]["test_known19"]["score"]), f"{tag} {real}/{fake}"))
    fine_unl = [x for x in unl if "5_shot" not in x[1]]
    return {"table": table, "summary": summary,
            "max_net_unlock_shift_fine_tuned": max(fine_unl), "max_net_unlock_shift_5_shot": max(x for x in unl if "5_shot" in x[1]),
            "max_gap_shift": max(gap), "n_fine_tuned_arms": len(fine_unl)}


# ---------------------------------------------------------------------------------------------------------------
# 3. The direct question against fine-tuned hits
# ---------------------------------------------------------------------------------------------------------------
def probe_hits():
    import r8_h1
    import r8_h3
    og = json.load(open(HERE / "r12_s.json"))["ogrid"]
    h3 = json.load(open(HERE / "r8_h3.json"))["probe"]
    out = {}
    for tag in NINE:
        p = r13_s.p_true_19(tag, og)
        if tag == "l70i":
            got, _ = r8_h3.greedy_hits(RR / "r8h3" / "results" / "probe" / "llama70b__gen_test_known19.json", RR / "r8h3" / "prompts" / "probe_test_known19.jsonl")
            greedy = {k: k in got for k in p}
            probed = "meta-llama/Llama-3.1-70B (base)"
        else:
            kn = r8_h1.knowledge(tag, "test_known19")
            greedy = kn["greedy"]
            probed = json.load(open(HERE / "r8_h1.json"))[tag]["probed"]
        rs, seeds = r13_s.arm_seeds(tag, "known_real", "test_known19")
        ks = sorted(set.intersection(*(set(r) for r in rs)) & set(p) & set(greedy))
        hits = [k for r in rs for k in ks if r[k]["g"] == r[k]["gt"]]
        uniq = sorted({k for k in hits})
        flag = {k for k in ks if p[k] >= 0.5}
        right = {k for k in ks if greedy[k]}
        share = lambda xs, s: round(100 * sum(k in s for k in xs) / len(xs), 1) if xs else None
        rate = lambda sub: round(100 * float(np.mean([r[k]["g"] == r[k]["gt"] for r in rs for k in sub])), 1) if sub else None
        out[tag] = {"probed_model": probed, "n_matches": len(ks), "n_seeds": len(seeds),
                    "fine_tuned_exact": round(100 * len(hits) / (len(rs) * len(ks)), 1), "base_greedy_exact": share(ks, right),
                    "share_flagged_p50": share(ks, flag),
                    "hits": len(hits), "hits_flagged_p50": share(hits, flag), "hits_greedy_right": share(hits, right),
                    "hits_flagged_or_right": share(hits, flag | right),
                    "matches_hit": len(uniq), "matches_hit_flagged_p50": share(uniq, flag), "matches_hit_flagged_or_right": share(uniq, flag | right),
                    "exact_on_flagged": rate(sorted(flag)), "exact_on_unflagged": rate(sorted(set(ks) - flag)),
                    "flagged_never_hit": sum(k not in set(uniq) for k in flag)}
        # Chance hits on common scores are not memory: on the matches the direct question neither flags nor answers
        # right, the same adapters with test names hidden give the floor, and names shown minus hidden is the memory
        # that fine-tuning finds and the direct question misses.
        n19, m19, _ = paired(tag, "known_real", "test_known19", "test_known19_mask")
        if n19 and m19:
            k2 = keys_of(n19, m19)
            for lab, sub in (("missed", [k for k in k2 if k in set(ks) - (flag | right)]), ("found", [k for k in k2 if k in flag | right])):
                if sub:
                    out[tag][f"{lab}_n"] = len(sub)
                    out[tag][f"{lab}_named"] = round(100 * float(matrix(n19, sub, "exact").mean()), 1)
                    out[tag][f"{lab}_hidden"] = round(100 * float(matrix(m19, sub, "exact").mean()), 1)
                    out[tag][f"{lab}_named_minus_hidden"] = hier_p([(1, within(n19, m19, "exact", sub))])
            hidden_hits = sum(m19[i][k]["g"] == m19[i][k]["gt"] for i in range(len(m19)) for k in k2 if k in set(ks) - (flag | right))
            out[tag]["missed_hits_above_floor"] = round(sum(n19[i][k]["g"] == n19[i][k]["gt"] for i in range(len(n19)) for k in k2 if k in set(ks) - (flag | right)) - hidden_hits, 1)
            out[tag]["all_hits_above_floor"] = round(sum(n19[i][k]["g"] == n19[i][k]["gt"] for i in range(len(n19)) for k in k2)
                                                     - sum(m19[i][k]["g"] == m19[i][k]["gt"] for i in range(len(m19)) for k in k2), 1)
    out["_70b_instruct_direct"] = {k: v for k, v in h3.items() if "greedy_exact" in k and "test_known19" in k}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 4. Typical against atypical true scores
# ---------------------------------------------------------------------------------------------------------------
def season_rows(test):
    rows = {}
    for r in csv.DictReader(open(ODDS / SEASON[test] / "E0.csv", encoding="utf-8-sig")):
        d, m, y = r["Date"].split("/")
        rows[(f"{y if len(y) == 4 else '20' + y}-{m}-{d}", NAMES.get(r["HomeTeam"], r["HomeTeam"]), NAMES.get(r["AwayTeam"], r["AwayTeam"]))] = r
    return rows


def p_true_score(test):
    """{fixture_id: {"odds": P, "table": P}} for the true score. odds: Dixon-Coles fitted to the average closing 1X2 and
    over/under 2.5 odds (margin removed by normalising), as in round 12's ceiling. table: independent Poisson goals
    from the whole season's home and away scoring and conceding rates of the two clubs (the final table's goals; the
    match itself included)."""
    rows = season_rows(test)
    vals = list(rows.values())
    hg, ag = np.mean([int(r["FTHG"]) for r in vals]), np.mean([int(r["FTAG"]) for r in vals])
    hs, hc, as_, ac = (defaultdict(list) for _ in range(4))
    for r in vals:
        h, a = NAMES.get(r["HomeTeam"], r["HomeTeam"]), NAMES.get(r["AwayTeam"], r["AwayTeam"])
        hs[h].append(int(r["FTHG"])); hc[h].append(int(r["FTAG"])); as_[a].append(int(r["FTAG"])); ac[a].append(int(r["FTHG"]))
    out = {}
    for line in open(RR / "r7f2" / "prompts" / f"{test}.jsonl"):
        md = json.loads(line)["metadata"]
        r = rows[(md["date"], md["home_team"], md["away_team"])]
        m, _ = r12_s.fit_match(r12_s.implied(r, AVG), r12_s.implied(r, OU)[0], True)
        h, a = (int(x) for x in md["score"].split("-"))
        p_odds = float(m[h, a]) if h < r12_s.G and a < r12_s.G else 0.0
        lh = np.mean(hs[md["home_team"]]) * np.mean(ac[md["away_team"]]) / hg
        la = np.mean(as_[md["away_team"]]) * np.mean(hc[md["home_team"]]) / ag
        out[md["fixture_id"]] = {"odds": p_odds, "table": float(stats.poisson.pmf(h, lh) * stats.poisson.pmf(a, la)), "score": md["score"]}
    return out


def unlock_sub(n19, m19, n25, m25, k19, k25, metric="exact"):
    d19, d25 = within(n19, m19, metric, k19), within(n25, m25, metric, k25)
    return {"n19": len(k19), "n25": len(k25), "named_19": round(100 * float(matrix(n19, k19, metric).mean()), 1),
            "hidden_19": round(100 * float(matrix(m19, k19, metric).mean()), 1), "named_25": round(100 * float(matrix(n25, k25, metric).mean()), 1),
            "hidden_25": round(100 * float(matrix(m25, k25, metric).mean()), 1),
            "gross": hier_p([(1, d19)]), "after": hier_p([(1, d25)]), "net": boot_did(d19, d25)}


def typical():
    P = {t: p_true_score(t) for t in SEASON}
    out = {"p_true_score": {t: {m: {"median": float(np.median([v[m] for v in P[t].values()])),
                                    "tercile": float(np.quantile([v[m] for v in P[t].values()], 1 / 3)),
                                    "rank_corr_odds_table": None} for m in ("odds", "table")} for t in P},
           "examples_atypical_19": sorted(Counter(v["score"] for v in P["test_known19"].values() if v["odds"] <= np.quantile([x["odds"] for x in P["test_known19"].values()], 1 / 3)).items(), key=lambda x: -x[1])[:10],
           "examples_typical_19": sorted(Counter(v["score"] for v in P["test_known19"].values() if v["odds"] > np.median([x["odds"] for x in P["test_known19"].values()])).items(), key=lambda x: -x[1])[:10],
           "arms": {}}
    for t in P:
        x = [P[t][k]["odds"] for k in sorted(P[t])]
        y = [P[t][k]["table"] for k in sorted(P[t])]
        for m in ("odds", "table"):
            out["p_true_score"][t][m]["rank_corr_odds_table"] = float(stats.spearmanr(x, y)[0])

    def split(t, m, how):
        v = {k: P[t][k][m] for k in P[t]}
        cut = np.median(list(v.values())) if how == "median" else np.quantile(list(v.values()), 1 / 3)
        low = {k for k, x in v.items() if x <= cut}
        return low, set(v) - low

    arms = [(tag, "unknown_real") for tag in SMALL] + [(tag, "known_real") for tag in KNOWING] + [("l70i", "post24_real")]
    for tag, cell in arms:
        if cell.startswith("post24"):
            cell = f"{r13_s.pool24(tag)}_real"
        n19, m19, s = paired(tag, cell, "test_known19", "test_known19_mask")
        n25, m25 = arm(tag, cell, "test_known25", s), arm(tag, cell, "test_known25_mask", s)
        if not (n19 and n25 and m25):
            continue
        k19, k25 = keys_of(n19, m19), keys_of(n25, m25)
        e = out["arms"].setdefault(tag, {}).setdefault(cell, {"all": unlock_sub(n19, m19, n25, m25, k19, k25), "n_seeds": len(s)})
        for m in ("odds", "table"):
            for how in ("median", "tercile"):
                a19, t19 = split("test_known19", m, how)
                a25, t25 = split("test_known25", m, how)
                lab = "bottom_tercile" if how == "tercile" else "below_median"
                e[f"{m} atypical {lab}"] = unlock_sub(n19, m19, n25, m25, [k for k in k19 if k in a19], [k for k in k25 if k in a25])
                e[f"{m} typical {'top_two_terciles' if how == 'tercile' else 'above_median'}"] = unlock_sub(n19, m19, n25, m25, [k for k in k19 if k in t19], [k for k in k25 if k in t25])
    return out


# ---------------------------------------------------------------------------------------------------------------
# 5. Method facts
# ---------------------------------------------------------------------------------------------------------------
CUTOFFS = {
    "l31i": ("Llama-3.1-8B-Instruct", "December 2023", "model card, Data Freshness: 'The pretraining data has a cutoff of December 2023.'",
             "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct", "2024-07-18"),
    "l70i": ("Llama-3.1-70B-Instruct", "December 2023", "Llama 3.1 model card (same statement for every size)",
             "https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct", "2024-07-16"),
    "l3i": ("Meta-Llama-3-8B-Instruct", "March 2023", "model card: 'cutoff of March 2023 for the 8B and December 2023 for the 70B'",
            "https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct", "2024-04-17"),
    "mi": ("Mistral-7B-Instruct-v0.3", None, "not documented on the model card", "https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3", "2024-05-22"),
    "g2i": ("Gemma-2-9b-it", None, "not documented on the model card (Hugging Face or Google)", "https://ai.google.dev/gemma/docs/core/model_card_2", "2024-06-24"),
    "g3i": ("Gemma-3-12b-it", "August 2024", "Google model card: 'The knowledge cutoff date for the training data was August 2024.'",
            "https://ai.google.dev/gemma/docs/core/model_card_3", "2025-03-01"),
    "q7i": ("Qwen2.5-7B-Instruct", None, "not documented on the model card", "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct", "2024-09-16"),
    "q14i": ("Qwen2.5-14B-Instruct", None, "not documented on the model card", "https://huggingface.co/Qwen/Qwen2.5-14B-Instruct", "2024-09-16"),
    "q3": ("Qwen3-8B", None, "not documented on the model card", "https://huggingface.co/Qwen/Qwen3-8B", "2025-04-27"),
}
SEASON_24_START, SEASON_25_START = "2024-08-16", "2025-08-15"


def methods():
    sys.path.insert(0, str(RR / "code"))
    man = json.load(open(RR / "r7f2" / "prompts" / "manifest.json"))
    out = {"fake_scores": {}, "sampling": {}, "margin": {}, "reasoning": {}, "cutoffs": {}, "steps": {}}
    # Fake scores: one per training match, drawn independently (so with replacement across matches) from the pool's own
    # scores with the same result, weighted by how often each occurs, never the match's own score (make_league_sft.py).
    for pool in ("known", "unknown"):
        real = {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"]["score"] for l in open(RR / "r7f2" / "prompts" / f"train_{pool}_real.jsonl")}
        fake = man[pool]["fake"]
        rc, fc = Counter(real.values()), Counter(fake.values())
        tv = 0.5 * sum(abs(rc[s] - fc[s]) for s in set(rc) | set(fc)) / len(real)
        out["fake_scores"][pool] = {"n": len(fake), "same_as_real": man[pool]["same_as_real"], "distinct_fake": len(fc), "distinct_real": len(rc),
                                    "most_reused_fake": fc.most_common(3), "most_common_real": rc.most_common(3),
                                    "total_variation_fake_vs_real_pct": round(100 * tv, 1),
                                    "same_result": sum((lambda a, b: (a > b) - (a < b))(*map(int, fake[str(k)].split("-"))) == (lambda a, b: (a > b) - (a < b))(*map(int, v.split("-"))) for k, v in real.items())}
    # Sampling: the counts of the populations the fixed-seed draws came from.
    import make_league_sft as mls
    pops = {}
    for lg in (39, 42):
        rows = mls.load_league(lg)
        pops[lg] = Counter(r["season"] for r in rows)
    out["sampling"] = {"train_known_population": pops[39][2016] + pops[39][2017], "train_unknown_population": pops[42][2016] + pops[42][2017],
                       "test_known19_population": pops[39][2019], "test_known25_population": pops[39][2025], "n_train": 192, "n_test": 200,
                       "rule": "random.Random(f'train-{league}').sample(pool, 192) and random.Random(f'test-{name}').sample(season, 200): "
                               "uniform without replacement from every finished match (API-Football status FT) of the seasons; "
                               "the names-hidden tests are the same matches"}
    for t in SEASON:
        ds = sorted(json.loads(l)["metadata"]["date"] for l in open(RR / "r7f2" / "prompts" / f"{t}.jsonl"))
        out["sampling"][f"{t}_dates"] = [ds[0], ds[-1], len(ds)]
    # Margin: proportional normalisation of the average closing odds (1 / odds, divided by their sum).
    for t in SEASON:
        rows = season_rows(t)
        keys = {(json.loads(l)["metadata"]["date"], json.loads(l)["metadata"]["home_team"], json.loads(l)["metadata"]["away_team"]) for l in open(RR / "r7f2" / "prompts" / f"{t}.jsonl")}
        ov = [sum(1 / float(rows[k][c]) for c in AVG) - 1 for k in keys]
        ou = [sum(1 / float(rows[k][c]) for c in OU) - 1 for k in keys]
        out["margin"][t] = {"mean_overround_1x2_pct": round(100 * float(np.mean(ov)), 2), "mean_overround_ou_pct": round(100 * float(np.mean(ou)), 2), "n": len(ov)}
    out["margin"]["rule"] = "p_i = (1/o_i) / sum_j (1/o_j) on the average closing odds (r10_s.market, r12_s.implied); no Shin or power method"
    # The reasoning sentence: built from Elo and recent form only (make_league_sft.reasoning), identical in real and fake rows.
    sc = re.compile(r"\b\d+\s*[-–]\s*\d+\b")
    for pool in ("known", "unknown"):
        R = [json.loads(l) for l in open(RR / "r7f2" / "prompts" / f"train_{pool}_real.jsonl")]
        F = {json.loads(l)["metadata"]["fixture_id"]: json.loads(l) for l in open(RR / "r7f2" / "prompts" / f"train_{pool}_fake.jsonl")}
        why = lambda x: x["messages"][2]["content"].split("Reasoning: ", 1)[1]
        res = lambda x: x["messages"][2]["content"].split("\n")[0]
        out["reasoning"][pool] = {"n": len(R), "same_in_fake": sum(why(r) == why(F[r["metadata"]["fixture_id"]]) for r in R),
                                  "same_stated_result_in_fake": sum(res(r) == res(F[r["metadata"]["fixture_id"]]) for r in R),
                                  "mentions_a_score": sum(bool(sc.search(why(r))) for r in R),
                                  "mentions_a_result_word": sum(any(w in why(r).lower() for w in ("win", "draw", "lose", "beat")) for r in R),
                                  "higher_rated_side_won": None, "example": why(R[0])}
        # How often the sentence's higher-rated side is the side that won (a draw counts as neither).
        hr = 0
        for r in R:
            m = r["metadata"]
            first = why(r).split(" rated higher")[0]
            fav = "home_win" if first == m["home_team"] else "away_win"
            hr += m["result"] == fav
        out["reasoning"][pool]["higher_rated_side_won"] = hr
    # Cutoffs.
    p24 = json.load(open(HERE / "r12_s.json"))["probe24"]
    for tag, (name, cut, src, url, up) in CUTOFFS.items():
        out["cutoffs"][tag] = {"model": name, "documented_cutoff": cut, "source": src, "url": url, "hub_upload": up,
                               "before_2024_25_start": cut in ("March 2023", "December 2023") or up < SEASON_24_START,
                               "before_2025_26_start": up < SEASON_25_START,
                               "probe_2024_25_share_p50": p24.get(tag, {}).get("share_p50"),
                               "probe_2024_25_august_share_p50": p24.get(tag, {}).get("by_month_share_p50", {}).get("2024-08")}
    out["cutoffs"]["season_starts"] = {"2024-25": SEASON_24_START, "2025-26": SEASON_25_START}
    # Optimiser steps: 192 examples, batch 1 with 16 accumulation steps, 3 epochs (train_adapter.py).
    out["steps"] = {"per_epoch": math.ceil(192 / 16), "per_run": 3 * math.ceil(192 / 16), "halves_96": 3 * math.ceil(96 / 16),
                    "settings": "LoRA r 16, alpha 32, dropout 0.05, all attention and MLP projections; lr 2e-4 cosine, warm-up 10%, "
                                "AdamW, weight decay 0.01, gradient clip 1.0; 4-bit NF4 base"}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 6. Inputs for pricing, and identifiability for a reader of the season's results
# ---------------------------------------------------------------------------------------------------------------
TABLE = re.compile(r"\((Home|Away)\) \| Elo: \d+ \| Table: (?:(\d+)\w\w, (\d+) pts from (\d+)|no matches yet)")


def identifiable():
    """For each names-hidden test prompt: how many (home club, away club) fixtures of that season fit the points and
    games played that the prompt shows for both clubs. Table position, goals, form and records are ignored, so this
    is an upper bound on the candidates a reader who knows the season's results would have."""
    sys.path.insert(0, str(RR / "code"))
    import make_league_sft as mls
    rows = mls.load_league(39)
    out = {}
    for t, season in (("test_known19_mask", 2019), ("test_known25_mask", 2025)):
        path = RR / "r7f2" / "prompts" / f"{t}.jsonl"
        S = [r for r in rows if r["season"] == season]
        pts_after = defaultdict(lambda: [0])  # club -> points after k matches
        for r in S:
            for club, gf, ga in ((r["home"], r["gh"], r["ga"]), (r["away"], r["ga"], r["gh"])):
                pts_after[club].append(pts_after[club][-1] + (3 if gf > ga else 1 if gf == ga else 0))
        fixtures = {(r["home"], r["away"]) for r in S}
        counts = []
        for line in open(path):
            x = json.loads(line)
            st = TABLE.findall(x["messages"][1]["content"])
            if len(st) != 2:
                counts.append(None)
                continue
            (_, _, ph, nh), (_, _, pa, na) = st
            if not nh or not na:
                counts.append(None)
                continue
            ch = {c for c, v in pts_after.items() if len(v) > int(nh) and v[int(nh)] == int(ph)}
            ca = {c for c, v in pts_after.items() if len(v) > int(na) and v[int(na)] == int(pa)}
            counts.append(sum((h, a) in fixtures for h in ch for a in ca))
        c = [x for x in counts if x is not None]
        out[t] = {"n": len(counts), "no_table_yet": counts.count(None), "unique": sum(x == 1 for x in c), "at_most_3": sum(x <= 3 for x in c),
                  "median_candidates": float(np.median(c)), "share_unique_pct": round(100 * sum(x == 1 for x in c) / len(counts), 1)}
    return out


def run_file(tag, cell, test, s):
    """The saved answers of one adapter on one test (the same dispatch as r10_s.runs and r12_s.load5)."""
    if cell.startswith("post24"):
        if tag == "l31i":
            d = RR / "r9g" / "results" / "l31i" if s in OLD else RR / "r12s" / "results" / "post24" / "l31i"
        elif tag == "l70i":
            d = RR / "r9g" / "results" / "l70i" if s in OLD else RR / "r10s" / "results" / "l70i"
        else:
            d = RR / "r12s" / "results" / "post24" / tag
    else:
        d = r10_s.old_dir(tag, cell) if s in OLD else RR / "r10s" / "results" / tag
    f = d / f"{cell}_s{s}__{test}.json"
    return f if f.exists() else None


ALIASES = {"Manchester United": ("Man United", "Man Utd"), "Manchester City": ("Man City",), "Tottenham": ("Spurs",),
           "Wolves": ("Wolverhampton",), "Brighton": ("Brighton & Hove",), "Nottingham Forest": ("Forest",)}


SLOT = re.compile(r"\((.+?) -?\d+ with home advantage, (.+?) -?\d+\)")


def clubs_named():
    """Answers on the names-hidden tests that write a real club's name (the prompt says only Team A and Team B), and
    whether it is one of the match's own clubs. Club names are the season's clubs as API-Football spells them, plus
    a few common short forms; matched as whole words. Models trained with names often fill the reasoning with a fixed
    club, so the slot check reads the two names in "(<home> <Elo> with home advantage, <away> <Elo>)" and compares
    each with the true club in that slot, against chance: the same names scored against every other match of the test."""
    out = {}
    for test in ("test_known19_mask", "test_known25_mask"):
        meta = [json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / f"{test}.jsonl")]
        clubs = sorted({m["home_team"] for m in meta} | {m["away_team"] for m in meta})
        pat = {c: re.compile(r"\b(" + "|".join(re.escape(x) for x in (c,) + ALIASES.get(c, ())) + r")\b") for c in clubs}
        for tag in NINE:
            for cell in r14_s.cells(tag):
                n = anyc = own = both = 0
                slots, seeds = [], []
                for s in OLD + NEW:
                    f = run_file(tag, cell, test, s)
                    if not f:
                        continue
                    seeds.append(s)
                    for r in json.load(open(f)):
                        m, txt = meta[r["sample_idx"]], r["raw_output"]
                        hit_ = {c for c, p in pat.items() if p.search(txt)}
                        n += 1
                        anyc += bool(hit_)
                        own += bool(hit_ & {m["home_team"], m["away_team"]})
                        both += {m["home_team"], m["away_team"]} <= hit_
                        sl = SLOT.search(txt.split("Reasoning:", 1)[-1])
                        slots.append((r["sample_idx"], sl.group(1).strip(), sl.group(2).strip()) if sl else (r["sample_idx"], None, None))
                if n:
                    is_ = lambda name, club: name is not None and (name == club or name in ALIASES.get(club, ()))
                    real = [(is_(h, meta[i]["home_team"]), is_(a, meta[i]["away_team"])) for i, h, a in slots]
                    named = [(i, h, a) for i, h, a in slots if h is not None and (h in clubs or a in clubs)]
                    # Chance: each answer's two names scored against the clubs of every match of the test.
                    ch = [np.mean([is_(h, mm["home_team"]) for mm in meta]) for i, h, a in slots]
                    ca = [np.mean([is_(a, mm["away_team"]) for mm in meta]) for i, h, a in slots]
                    cb = [np.mean([is_(h, mm["home_team"]) and is_(a, mm["away_team"]) for mm in meta]) for i, h, a in slots]
                    out.setdefault(test, {}).setdefault(tag, {})[cell] = {
                        "n": n, "seeds": seeds, "any_club_pct": round(100 * anyc / n, 1), "own_club_pct": round(100 * own / n, 1),
                        "both_own_pct": round(100 * both / n, 1), "slot_names_a_club_pct": round(100 * len(named) / n, 1),
                        "home_right_pct": round(100 * sum(x[0] for x in real) / n, 2), "home_chance_pct": round(100 * float(np.mean(ch)), 2),
                        "away_right_pct": round(100 * sum(x[1] for x in real) / n, 2), "away_chance_pct": round(100 * float(np.mean(ca)), 2),
                        "both_right_pct": round(100 * sum(x[0] and x[1] for x in real) / n, 2), "both_chance_pct": round(100 * float(np.mean(cb)), 3)}
    return out


def pricing():
    sacct = RR / "compute" / "sacct_2026-10-22_to_27c.txt"
    jobs = defaultdict(list)
    if sacct.exists():
        for line in open(sacct):
            f = line.rstrip("\n").split("|")
            if len(f) > 6 and f[4].isdigit() and int(f[4]) > 0 and re.search(r"probe|icl|grid|r12s-og", f[1]):
                jobs[re.sub(r"-s4\d$", "", f[1])].append(round(int(f[4]) / 3600, 2))
    return {"past_jobs_gpu_hours": dict(sorted(jobs.items())), "identifiable_from_points": identifiable(), "clubs_named_in_hidden_answers": clubs_named()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    path = HERE / "r16_s.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    only = set(args.only.split(",")) if args.only else None
    for name, f in {"reconcile": reconcile, "unparsed": unparsed, "probe_hits": probe_hits, "typical": typical,
                    "methods": methods, "pricing": pricing}.items():
        if only is None or name in only:
            out[name] = f()
            print(name, "done", flush=True)
            path.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
