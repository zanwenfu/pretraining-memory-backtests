"""Round-12 S: answers to the blind review of Oct 27 (notes/review_blind_oct27.md), analysis only.

    python analysis/r12_s.py --repo <football-llm-scaling checkout>

1. grid: the direct-question probe scores only 0-0 to 5-5, so a match where a side scores six or more gets P(true) = 0
   by construction. Counts such matches in every pool and test set; recomputes every probe-based quantity with them
   excluded (knowledge per model and set, the 10% pool threshold, the cross-model correlation, the missed-memory
   comparison of the appendix figure, the 70B count below 0.1); re-picks the appendix example with the same rule
   restricted to in-grid true scores.
2-8. Small checks: the exact permutation p of the 2021-22 correlation; the source of Mistral's 2021-22 interaction; a
   per-model test (and seed-aware test) of "fake scores lower accuracy"; Mistral's unrounded after-cutoff bound; the
   best arm against each favourite; the two NFL favourite rates; 3-seed against 5-seed pairs.
9. A memory-free ceiling on exact-score accuracy: per test match, the score distribution implied by the closing odds
   (home/draw/away and over/under 2.5 goals, average closing odds) under independent Poisson goals and under the
   Dixon-Coles low-score correction; the expected accuracy of always writing the most likely score.
Writes analysis/r12_s.json.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import optimize, stats

import r10_s
import r11_s
from bookmaker_baseline import NAMES, ODDS
from r10_s import MODELS, NEW, OLD, contrast, runs
from r11_s import hier, matrix, pts
from rerun_numbers import RR

HERE = Path(__file__).resolve().parent
FIVE = ("l31i", "l3i", "mi", "g2i", "g3i")
EIGHT = ("l31i", "l3i", "mi", "q14i", "q7i", "q3", "g2i", "g3i")


def outside(score):
    return max(int(x) for x in score.split("-")) > 5


# ---------------------------------------------------------------------------------------------------------------
# 1. The probe's score grid
# ---------------------------------------------------------------------------------------------------------------
def ptrue(grid_file, prompts_file):
    """{fixture_id: (P(true) normalised over the grid, true score outside the grid?)}."""
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(prompts_file)}
    out = {}
    for o in json.load(open(grid_file)):
        m = meta[o["sample_idx"]]
        w = {(h, a): math.exp(l) for h, a, l in o["grid"]}
        gt = tuple(int(x) for x in m["score"].split("-"))
        out[m["fixture_id"]] = (w.get(gt, 0.0) / sum(w.values()), outside(m["score"]))
    return out


def summary(p, in_grid_only):
    v = [x for x, o in p.values() if not (in_grid_only and o)]
    return {"n": len(v), "share_p50": sum(x >= 0.5 for x in v) / len(v), "share_lt_0.1": sum(x < 0.1 for x in v) / len(v),
            "mean_p_true": sum(v) / len(v)}


def probe_files():
    """(label, grid file, prompt file) for every saved score-grid probe."""
    out = []
    for tag in EIGHT:
        for q in ("known_pool", "unknown_pool", "test_known19"):
            out.append((f"r8h1 {tag} {q}", RR / "r8h1" / "results" / tag / f"probe_grid__{q}.json", RR / "r8h1" / "prompts" / f"probe_{q}.jsonl"))
    for q in ("train_known", "train_unknown", "test_known19", "test_unknown19", "test_known25"):
        out.append((f"r8h3 llama70b {q}", RR / "r8h3" / "results" / "probe" / f"llama70b__grid_{q}.json", RR / "r8h3" / "prompts" / f"probe_{q}.jsonl"))
    for f in sorted((RR / "r8h2" / "probe").glob("*__grid_*.json")):
        model, s = f.stem.split("__grid_")
        out.append((f"r8h2 {model} {s}", f, RR / "r8h2" / "prompts_probe" / f"probe_{s}.jsonl"))
    for tag in ("l31b", "l3b", "l70b"):
        for q in ("cand", "post24"):
            out.append((f"r9g {tag} {q}", RR / "r9g" / "results" / tag / f"probe_grid__{q}.json", RR / "r9g" / "prompts" / f"probe_{q}.jsonl"))
    for tag in MODELS:
        out.append((f"r11s {tag} test_known21", RR / "r11s" / "results" / "probe21" / f"{tag}__grid_test_known21.json",
                    RR / "r11s" / "prompts" / "probe_test_known21.jsonl"))
    return [x for x in out if x[1].exists()]


def spearman_exact(x, y):
    """Spearman's rho and its exact two-sided permutation p (all orderings of y)."""
    rho = stats.spearmanr(x, y).statistic
    perms = list(itertools.permutations(y))
    hits = sum(abs(stats.spearmanr(x, q).statistic) >= abs(rho) - 1e-12 for q in perms)
    return {"rho": float(rho), "p_exact": hits / len(perms), "hits": hits, "orderings": len(perms),
            "p_t_approx": float(stats.spearmanr(x, y).pvalue), "n": len(x)}


def grid():
    out = {"sets": {}, "probes": {}}
    sets = {"Premier League 2016-18 pool": "r7f2/prompts/train_known_real.jsonl",
            "League Two 2016-18 pool": "r7f2/prompts/train_unknown_real.jsonl",
            "Premier League 2019-20 test": "r7f2/prompts/test_known19.jsonl",
            "League Two 2019-20 test": "r7f2/prompts/test_unknown19.jsonl",
            "Premier League 2025-26 test": "r7f2/prompts/test_known25.jsonl",
            "Premier League 2021-22 test": "r11s/prompts/test_known21.jsonl",
            "Premier League 2024-25 pool": "r9g/prompts/train_post24_real.jsonl",
            "Premier League 2013-15 pool": "r8h2/prompts/train_known_real.jsonl",
            "Championship 2013-15 pool": "r8h2/prompts/train_unknown_real.jsonl",
            "Llama-3.1-8B best-known half": "r9g/prompts/train_l31b_best_real.jsonl",
            "Llama-3.1-8B least-known half": "r9g/prompts/train_l31b_least_real.jsonl",
            "Llama-3-8B best-known half": "r9g/prompts/train_l3b_best_real.jsonl",
            "Llama-3-8B least-known half": "r9g/prompts/train_l3b_least_real.jsonl"}
    for name, f in sets.items():
        ms = [json.loads(l)["metadata"] for l in open(RR / f)]
        o = [m for m in ms if outside(m["score"])]
        out["sets"][name] = {"n": len(ms), "outside": len(o),
                             "matches": [f"{m['home_team']} {m['score']} {m['away_team']} ({m['date']})" for m in o]}
    P = {}
    for label, g, pr in probe_files():
        P[label] = p = ptrue(g, pr)
        out["probes"][label] = {"all": summary(p, False), "in_grid": summary(p, True), "n_outside": sum(o for _, o in p.values())}
    # Pool threshold (a pool is known if at least 10% of its matches have P(true) >= 0.5).
    out["pool_threshold"] = {k: {"all": v["all"]["share_p50"] >= 0.1, "in_grid": v["in_grid"]["share_p50"] >= 0.1}
                             for k, v in out["probes"].items() if "pool" in k or "train_" in k or "post24" in k or "cand" in k}
    # Cross-model correlation over the eight models: known-pool knowledge against the known twin (3 seeds, r8_h1.json).
    h1 = json.load(open(HERE / "r8_h1.json"))
    twin = [h1[t]["tests"]["test_known19"]["twin_known"]["exact"]["diff_pts"] for t in EIGHT]
    corr = out["dose_response"] = {}
    for version in ("all", "in_grid"):
        frac = [out["probes"][f"r8h1 {t} known_pool"][version]["share_p50"] for t in EIGHT]
        mean = [out["probes"][f"r8h1 {t} known_pool"][version]["mean_p_true"] for t in EIGHT]
        corr[version] = {"share_p50": spearman_exact(frac, twin), "mean_p_true": spearman_exact(mean, twin),
                         "points": {t: [a, b] for t, a, b in zip(EIGHT, frac, twin)}}
    # Missed memory: real Premier League arm, test names shown against hidden, on test matches with P(true) < 0.1.
    miss = out["missed_memory"] = {}
    for tag in FIVE:
        p = P[f"r8h1 {tag} test_known19"]
        named, masked = runs(tag, "known_real", "test_known19", OLD + NEW), runs(tag, "known_real", "test_known19_mask", OLD + NEW)
        res = miss[tag] = {}
        for version, keys in (("all", [k for k, (x, o) in p.items() if x < 0.1]),
                              ("in_grid", [k for k, (x, o) in p.items() if x < 0.1 and not o])):
            res[version] = contrast([(1, named), (-1, masked)], "exact", keys=keys)
    p70 = P["r8h3 llama70b test_known19"]
    out["l70_below_0.1"] = {"all": sum(x < 0.1 for x, _ in p70.values()), "in_grid": sum(x < 0.1 and not o for x, o in p70.values())}
    out["example"] = example(P["r8h1 l31i test_known19"])
    return out


def example(p_l31):
    """The appendix example, chosen by make_macros.fig1_example's rule, with and without in-grid true scores only."""
    prom = {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / "test_known19.jsonl")}
    seeds = {"knownmask_real": OLD}
    out = {cell: [{k: (f"{r['g'][0]}-{r['g'][1]}" if r["g"] else None) for k, r in run.items()}
                  for run in runs("l31i", cell, "test_known19", seeds.get(cell, OLD + NEW))]
           for cell in ("known_real", "known_fake", "unknown_real", "knownmask_real")}
    freq = Counter(m["score"] for m in prom.values())
    res = {}
    for version in ("all", "in_grid"):
        cands = [(freq[m["score"]], fid) for fid, m in prom.items()
                 if not (version == "in_grid" and outside(m["score"]))
                 and all(o[fid] == m["score"] for o in out["known_real"])
                 and not any(o[fid] == m["score"] for c in ("known_fake", "unknown_real", "knownmask_real") for o in out[c])]
        freq_min = min(cands)[0]
        tied = sorted(fid for f, fid in cands if f == freq_min)
        fid = min(cands)[1]
        m = prom[fid]
        res[version] = {"ncand": len(cands), "fixture_id": fid, "home": m["home_team"], "away": m["away_team"], "score": m["score"],
                        "date": m["date"], "result": m["result"], "ptrue": p_l31[fid][0], "score_count_in_test": freq_min,
                        "tied_on_rarity": [f"{prom[t]['home_team']} {prom[t]['score']} {prom[t]['away_team']}" for t in tied],
                        "rows": {cell: [o[fid] or "--" for o in out[cell]] for cell in out}}
    return res


# ---------------------------------------------------------------------------------------------------------------
# 2-8. Checks
# ---------------------------------------------------------------------------------------------------------------
def checks():
    r10, r11 = json.load(open(HERE / "r10_s.json")), json.load(open(HERE / "r11_s.json"))
    h1, nfl, bk = json.load(open(HERE / "r8_h1.json")), json.load(open(HERE / "r9_x_nfl.json")), json.load(open(HERE / "bookmaker_baseline.json"))
    out = {}
    # 2. 2021-22: knowledge share against the real-fake gap, six models, exact permutation test.
    t21 = r11["test21"]["models"]
    share = [t21[t]["knowledge"]["share_p50"] for t in MODELS]
    gap = [t21[t]["twin_known"]["diff_pts"] for t in MODELS]
    out["t21_correlation"] = spearman_exact(share, gap)
    # 3. Mistral's 2021-22 interaction, and the 2019-20 names-hidden gap it was confused with; all six 2021-22 interactions.
    out["t21_interactions"] = {t: {"diff_pts": t21[t]["interaction"]["diff_pts"], "p": t21[t]["interaction"]["p"],
                                   "p_holm": r11["test21"]["holm_interaction"][t]["p_holm"], "ci95": t21[t]["interaction"]["ci95"]}
                               for t in MODELS}
    out["mistral_19_names_hidden_gap"] = h1["mi"]["tests"]["test_known19"]["twin_knownmask"]["exact"]["diff_pts"]
    # 4. "Fake scores lower accuracy": reference-pool fake minus Premier League fake, per model, per match and seed-aware.
    low = out["lowers"] = {}
    for tag in MODELS:
        ref = "post24_fake" if tag == "l70i" else "unknown_fake"
        rf, kf = runs(tag, ref, "test_known19", OLD + NEW), runs(tag, "known_fake", "test_known19", OLD + NEW)
        keys = sorted(set.intersection(*(set(x) for x in rf + kf)))
        low[tag] = {"per_match": contrast([(1, rf), (-1, kf)], "exact"), "seed_aware": pts(hier([(1, matrix(rf, keys)), (-1, matrix(kf, keys))]))}
    # 5. Mistral's after-cutoff gap: the seed-aware 90% bound unrounded, and its sensitivity to the bootstrap draw.
    mi = r11["seed_aware"]["after_cutoff_twin.mi"]["hier"]
    kr, kf = runs("mi", "known_real", "test_known25", OLD + NEW), runs("mi", "known_fake", "test_known25", OLD + NEW)
    keys = sorted(set.intersection(*(set(x) for x in kr + kf)))
    a, b = matrix(kr, keys), matrix(kf, keys)
    out["mistral_after_cutoff"] = {"ci90_upper_saved": mi["ci90"][1], "ci90_upper_repr": repr(mi["ci90"][1]),
                                   "upper_by_bootstrap_seed": [pts(hier([(1, a), (-1, b)], seed=s))["ci90"][1] for s in range(5)],
                                   "match_only_ci90": r10["models"]["mi"]["test_known25"]["5"]["twin_known"]["ci90"]}
    # 6. The best arm against the favourite, 2025-26: average odds on all 200 matches (bookmaker_baseline.json, three seeds)
    #    and Pinnacle on its 112 matches (r10_s.json).
    k25 = bk["test_known25"]
    arms = {k: v for k, v in k25.items() if " | " in k}
    best = {rule: max((v[rule]["diff_pts"], k) for k, v in arms.items()) for rule in ("score_first", "result_first")}
    pin = r10["pinnacle"]["test_known25"]
    out["best_arm_2025_26"] = {"average_odds_all_200": {"n_arms": len(arms), **{r: {"diff_pts": d, "arm": k, "p": arms[k][r]["p"]} for r, (d, k) in best.items()}},
                               "pinnacle_112": {"n_arms": pin["n_arms"], "diff_pts": pin["best_score_first_vs_pinnacle"][0], "arm": pin["best_score_first_vs_pinnacle"][1],
                                                "p": pin["arms"][pin["best_score_first_vs_pinnacle"][1]]["score_first"]["vs_pinnacle"]["p"],
                                                "average_odds_same_112": pin["best_score_first_vs_average_same_matches"][0]}}
    # 7. NFL favourite: the 200-game tests (baselines) and the whole seasons (manifest).
    out["nfl_favourite"] = {"tests_200": {k: nfl["baselines"][k]["favourite"] for k in ("test_21", "test_25")},
                            "whole_seasons": {k: {"pct": 100 * v["favourite_won"], "n": v["n"]} for k, v in nfl["manifest"]["era"].items()}}
    # 8. Three seeds against five.
    rates = lambda tag, seeds, m: 100 * sum(r10_s.hit(x, m) for r in runs(tag, "known_real", "test_known19", seeds) for x in r.values()) / (200 * len(seeds))
    def dis(tag, seeds):
        xs = [x for r in runs(tag, "known_real", "test_known19", seeds) for x in r.values() if x["t"] and x["s"]]
        return 100 * sum(x["t"] != x["s"] for x in xs) / len(xs)
    out["three_vs_five"] = {
        "70B stated winner": [rates("l70i", OLD, "result_first"), rates("l70i", OLD + NEW, "result_first")],
        "8B stated winner": [rates("l31i", OLD, "result_first"), rates("l31i", OLD + NEW, "result_first")],
        "70B exact": [rates("l70i", OLD, "exact"), rates("l70i", OLD + NEW, "exact")],
        "8B interaction": [r10["models"]["l31i"]["test_known19"]["3"]["interaction"]["diff_pts"], r10["models"]["l31i"]["test_known19"]["5"]["interaction"]["diff_pts"]],
        "70B line disagreement": [dis("l70i", OLD), dis("l70i", OLD + NEW)]}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 9. A memory-free ceiling from the closing odds
# ---------------------------------------------------------------------------------------------------------------
G = 11  # goals 0..10 per side


def score_probs(lh, la, rho=0.0):
    ph, pa = stats.poisson.pmf(np.arange(G), lh), stats.poisson.pmf(np.arange(G), la)
    m = np.outer(ph, pa)
    if rho:  # Dixon-Coles correction of the four low scores
        m[0, 0] *= 1 - lh * la * rho
        m[0, 1] *= 1 + lh * rho
        m[1, 0] *= 1 + la * rho
        m[1, 1] *= 1 - rho
    return m / m.sum()


def implied(row, cols):
    inv = np.array([1 / float(row[c]) for c in cols])
    return inv / inv.sum()


def fit_match(p1x2, pover, dc):
    """Goal means (and the Dixon-Coles rho) whose score distribution matches the odds' home/draw/away and over 2.5."""
    def loss(x):
        lh, la = np.exp(x[:2])
        m = score_probs(lh, la, x[2] if dc else 0.0)
        h, d, a = np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()
        tot = np.add.outer(np.arange(G), np.arange(G))
        over = m[tot >= 3].sum()
        return (h - p1x2[0]) ** 2 + (d - p1x2[1]) ** 2 + (a - p1x2[2]) ** 2 + (over - pover) ** 2
    x0 = [np.log(1.4), np.log(1.1)] + ([-0.05] if dc else [])
    bounds = [(-3, 2), (-3, 2)] + ([(-0.3, 0.3)] if dc else [])
    r = optimize.minimize(loss, x0, method="L-BFGS-B", bounds=bounds)
    lh, la = np.exp(r.x[:2])
    return score_probs(lh, la, r.x[2] if dc else 0.0), float(r.fun)


def ceiling():
    out = {}
    for test, season in (("test_known19", "E0_2019-20"), ("test_known25", "E0_2025-26")):
        rows = {}
        for r in csv.DictReader(open(ODDS / season / "E0.csv", encoding="utf-8-sig")):
            d, m, y = r["Date"].split("/")
            rows[(f"{y if len(y) == 4 else '20' + y}-{m}-{d}", NAMES.get(r["HomeTeam"], r["HomeTeam"]), NAMES.get(r["AwayTeam"], r["AwayTeam"]))] = r
        res = out[test] = {}
        for dc in (False, True):
            best, hit, worst_fit, modal = [], [], 0.0, Counter()
            for line in open(RR / "r7f2" / "prompts" / f"{test}.jsonl"):
                md = json.loads(line)["metadata"]
                r = rows[(md["date"], md["home_team"], md["away_team"])]
                m, err = fit_match(implied(r, ("AvgCH", "AvgCD", "AvgCA")), implied(r, ("AvgC>2.5", "AvgC<2.5"))[0], dc)
                i, j = np.unravel_index(np.argmax(m), m.shape)
                best.append(float(m[i, j]))
                hit.append(f"{i}-{j}" == md["score"])
                modal[f"{i}-{j}"] += 1
                worst_fit = max(worst_fit, err)
            b = np.array(best)
            rng = np.random.default_rng(0)
            boot = [b[rng.integers(0, len(b), len(b))].mean() for _ in range(10_000)]
            res["dixon_coles" if dc else "poisson"] = {
                "expected_acc_modal_pct": 100 * b.mean(), "expected_ci95": [100 * float(np.percentile(boot, 2.5)), 100 * float(np.percentile(boot, 97.5))],
                "max_single_match_pct": 100 * b.max(), "realised_acc_modal_pct": 100 * float(np.mean(hit)), "n": len(b),
                "modal_scores": dict(modal.most_common()), "worst_fit_sq_error": worst_fit}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Runs (round 12, after the go): the 2024-25 reference pool, out-of-grid scoring, in-grid least-known halves
# ---------------------------------------------------------------------------------------------------------------
S12 = RR / "r12s" / "results"
BASE_TAG = {"l31i": "l31b", "l3i": "l3b", "l70i": "l70b"}


def probe24():
    """Knowledge of the 2024-25 pool: share at P(true) >= 0.5, by month for the early-season rule."""
    out = {}
    files = {t: S12 / "probe24" / f"{t}__grid_post24.json" for t in ("l3i", "mi", "g2i", "g3i")}
    files.update({"l31i": RR / "r9g" / "results" / "l31b" / "probe_grid__post24.json", "l70i": RR / "r9g" / "results" / "l70b" / "probe_grid__post24.json"})
    meta = {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"] for l in open(RR / "r9g" / "prompts" / "probe_post24.jsonl")}
    for t, f in files.items():
        if not f.exists():
            continue
        p = ptrue(f, RR / "r9g" / "prompts" / "probe_post24.jsonl")
        months = {}
        for k, (x, _) in p.items():
            months.setdefault(meta[k]["date"][:7], []).append(x)
        out[t] = {**summary(p, True), "by_month_share_p50": {m: sum(x >= 0.5 for x in v) / len(v) for m, v in sorted(months.items())},
                  "by_month_n": {m: len(v) for m, v in sorted(months.items())}}
    return out


def ogrid_runs():
    """Out-of-grid matches scored on 0-0..9-9: P(true) over 100 scores and over 37 (in-grid 36 + the true score), the
    mass outside 0-5, and the largest difference of the re-scored in-grid entries from the saved probe."""
    saved = {"r8h1_known_pool": lambda t: RR / "r8h1" / "results" / t / "probe_grid__known_pool.json",
             "r8h1_test_known19": lambda t: RR / "r8h1" / "results" / t / "probe_grid__test_known19.json",
             "r8h3_train_known": lambda t: RR / "r8h3" / "results" / "probe" / "llama70b__grid_train_known.json",
             "r8h3_test_known19": lambda t: RR / "r8h3" / "results" / "probe" / "llama70b__grid_test_known19.json",
             "r9g_cand": lambda t: RR / "r9g" / "results" / BASE_TAG[t] / "probe_grid__cand.json",
             "r9g_post24": lambda t: RR / "r9g" / "results" / BASE_TAG[t] / "probe_grid__post24.json",
             "r11s_test_known21": lambda t: RR / "r11s" / "results" / "probe21" / f"{t}__grid_test_known21.json"}
    out = {}
    for f in sorted((S12 / "ogrid").glob("*.json")):
        tag, s = f.stem.split("__", 1)
        meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(RR / "r12s" / "prompts" / f"ogrid_{s}.jsonl")}
        old = {o["sample_idx"]: {(h, a): l for h, a, l in o["grid"]} for o in json.load(open(saved[s](tag)))}
        rows = []
        for o in json.load(open(f)):
            m = meta[o["sample_idx"]]
            lp = {(h, a): l for h, a, l in o["grid"]}
            gt = tuple(int(x) for x in m["score"].split("-"))
            w = {k: math.exp(v) for k, v in lp.items()}
            z100, z36 = sum(w.values()), sum(v for (h, a), v in w.items() if h <= 5 and a <= 5)
            rows.append({"match": f"{m['home_team']} {m['score']} {m['away_team']}", "fixture_id": m["fixture_id"],
                         "p_true_100": w.get(gt, 0.0) / z100 if gt in w else None,
                         "p_true_37": w[gt] / (z36 + w[gt]) if gt in w else None,
                         "mass_outside_0_5": 1 - z36 / z100,
                         "max_abs_diff_in_grid_vs_saved": max(abs(lp[k] - old[o["sample_idx"]][k]) for k in old[o["sample_idx"]])})
        out[f"{tag} {s}"] = rows
    return out


def load5(cell, tag, test, seeds, prompts="r7f2/prompts"):
    """Runs of a 2024-25 cell from wherever each seed's file lives."""
    rs = []
    for s in seeds:
        if test == "test_known21":
            d = (RR / "r11s" / "results" / "test21" / "l70i") if tag == "l70i" else (S12 / "post24" / tag)
        elif tag == "l31i":
            d = RR / "r9g" / "results" / "l31i" if s in OLD else S12 / "post24" / "l31i"
        elif tag == "l70i":
            d = RR / "r9g" / "results" / "l70i" if s in OLD else RR / "r10s" / "results" / "l70i"
        else:
            d = S12 / "post24" / tag
        x = r11_s.load_dir(d, cell, (s,), test, "r11s/prompts" if test == "test_known21" else prompts)
        if not x:
            return None
        rs += x
    return rs


def pool24():
    out = {}
    for tag in MODELS:
        cell = "post24in" if (S12 / "post24" / tag / "post24in_real_s42__test_known19.json").exists() else "post24"
        res = out[tag] = {"pool": cell}
        for test in ("test_known19", "test_known19_mask", "test_known21", "test_known25"):
            pr, pf = load5(f"{cell}_real", tag, test, OLD + NEW), load5(f"{cell}_fake", tag, test, OLD + NEW)
            if test == "test_known21":
                d = RR / "r11s" / "results" / "test21" / tag
                kr = r11_s.load_dir(d, "known_real", OLD + NEW, test, "r11s/prompts")
                ur = None if tag == "l70i" else r11_s.load_dir(d, "unknown_real", OLD + NEW, test, "r11s/prompts")
            else:
                kr = runs(tag, "known_real", test, OLD + NEW)
                ur = None if tag == "l70i" else runs(tag, "unknown_real", test, OLD + NEW)
            if not (pr and kr):
                res[test] = {"missing": True}
                continue
            keys = sorted(set.intersection(*(set(x) for x in pr + kr)))
            e = res[test] = {"post24_real_exact": 100 * float(matrix(pr, keys).mean()), "known_real_exact": 100 * float(matrix(kr, keys).mean())}
            for m in ("exact", "score_first", "result_first"):
                e[f"adds_same_league.{m}"] = {"per_match": contrast([(1, kr), (-1, pr)], m),
                                              "seed_aware": pts(hier([(1, matrix(kr, keys, m)), (-1, matrix(pr, keys, m))]))}
            if ur:
                e["league_two_real_exact"] = 100 * float(matrix(ur, keys).mean())
                e["estimators_differ"] = {"per_match": contrast([(1, ur), (-1, pr)], "exact"),
                                          "seed_aware": pts(hier([(1, matrix(ur, keys)), (-1, matrix(pr, keys))]))}
            if pf:
                kf = sorted(set.intersection(*(set(x) for x in pr + pf)))
                e["twin_post24"] = {"per_match": contrast([(1, pr), (-1, pf)], "exact"),
                                    "seed_aware": pts(hier([(1, matrix(pr, kf)), (-1, matrix(pf, kf))]))}
    return out


def halves_runs():
    out = {}
    for tag, sel in (("l31i", "l31b"), ("l3i", "l3b")):
        res = out[tag] = {}
        for test in ("test_known19", "test_known19_mask", "test_known25"):
            new = {c: r11_s.load_dir(S12 / "halves" / tag, f"{sel}_leastin_{c}", OLD, test, "r7f2/prompts") for c in ("real", "fake")}
            oldl = {c: r11_s.load_dir(RR / "r9g" / "results" / tag, f"{sel}_least_{c}", OLD, test, "r7f2/prompts") for c in ("real", "fake")}
            oldb = {c: r11_s.load_dir(RR / "r9g" / "results" / tag, f"{sel}_best_{c}", OLD, test, "r7f2/prompts") for c in ("real", "fake")}
            if not all(new.values()):
                res[test] = {"missing": True}
                continue
            e = res[test] = {"least_in_grid_twin": contrast([(1, new["real"]), (-1, new["fake"])], "exact"),
                             "least_original_twin": contrast([(1, oldl["real"]), (-1, oldl["fake"])], "exact"),
                             "best_twin": contrast([(1, oldb["real"]), (-1, oldb["fake"])], "exact"),
                             "best_minus_least_in_grid": contrast([(1, oldb["real"]), (-1, oldb["fake"]), (-1, new["real"]), (1, new["fake"])], "exact"),
                             "least_in_grid_real_minus_original_real": contrast([(1, new["real"]), (-1, oldl["real"])], "exact")}
            keys = sorted(set.intersection(*(set(x) for x in new["real"] + new["fake"])))
            e["least_in_grid_twin_seed_aware"] = pts(hier([(1, matrix(new["real"], keys)), (-1, matrix(new["fake"], keys))]))
    return out


def with_real(out):
    """Every probe-based quantity again, with each out-of-grid match's P(true) taken from the 0-0..9-9 rescoring
    (normalised over 100 scores) instead of 0."""
    og = {}
    for k, rows in out["ogrid"].items():
        og[k] = {r["fixture_id"]: r["p_true_100"] for r in rows}
    def real(label, tag, s):
        p = {k: x for k, (x, o) in ptrue(*[f for l, f, pr in [(a, b, c) for a, b, c in probe_files()] if l == label][:1],
                                          [pr for l, f, pr in probe_files() if l == label][0]).items()}
        for fid, x in og.get(f"{tag} {s}", {}).items():
            p[fid] = x
        return p
    res = {"knowledge": {}}
    P = {}
    for tag in EIGHT:
        for q, s in (("known_pool", "r8h1_known_pool"), ("test_known19", "r8h1_test_known19")):
            P[(tag, q)] = p = real(f"r8h1 {tag} {q}", tag, s)
            v = list(p.values())
            res["knowledge"][f"r8h1 {tag} {q}"] = {"share_p50": sum(x >= 0.5 for x in v) / len(v), "share_lt_0.1": sum(x < 0.1 for x in v) / len(v),
                                                   "mean_p_true": sum(v) / len(v), "n": len(v)}
    for q, s in (("train_known", "r8h3_train_known"), ("test_known19", "r8h3_test_known19")):
        v = list(real(f"r8h3 llama70b {q}", "l70i", s).values())
        res["knowledge"][f"r8h3 llama70b {q}"] = {"share_p50": sum(x >= 0.5 for x in v) / len(v), "share_lt_0.1": sum(x < 0.1 for x in v) / len(v),
                                                  "mean_p_true": sum(v) / len(v), "n": len(v), "below_0.1": sum(x < 0.1 for x in v)}
    t21 = {}
    for tag in MODELS:
        v = list(real(f"r11s {tag} test_known21", tag, "r11s_test_known21").values())
        t21[tag] = res["knowledge"][f"r11s {tag} test_known21"] = {"share_p50": sum(x >= 0.5 for x in v) / len(v), "mean_p_true": sum(v) / len(v), "n": len(v)}
    h1 = json.load(open(HERE / "r8_h1.json"))
    twin = [h1[t]["tests"]["test_known19"]["twin_known"]["exact"]["diff_pts"] for t in EIGHT]
    frac = [res["knowledge"][f"r8h1 {t} known_pool"]["share_p50"] for t in EIGHT]
    mean = [res["knowledge"][f"r8h1 {t} known_pool"]["mean_p_true"] for t in EIGHT]
    res["dose_response"] = {"share_p50": spearman_exact(frac, twin), "mean_p_true": spearman_exact(mean, twin)}
    r11 = json.load(open(HERE / "r11_s.json"))["test21"]["models"]
    res["t21_correlation"] = spearman_exact([t21[t]["share_p50"] for t in MODELS], [r11[t]["twin_known"]["diff_pts"] for t in MODELS])
    res["missed_memory"] = {}
    for tag in FIVE:
        p = P[(tag, "test_known19")]
        keys = [k for k, x in p.items() if x < 0.1]
        res["missed_memory"][tag] = contrast([(1, runs(tag, "known_real", "test_known19", OLD + NEW)),
                                             (-1, runs(tag, "known_real", "test_known19_mask", OLD + NEW))], "exact", keys=keys)
    fid = {"old": None, "new": out["grid"]["example"]["in_grid"]["fixture_id"]}
    fid["old"] = out["grid"]["example"]["all"]["fixture_id"]
    res["example_ptrue"] = {k: P[("l31i", "test_known19")][v] for k, v in fid.items()}
    rows = [r for k, v in out["ogrid"].items() for r in v if not k.startswith(("q", "l70i", "l31i r9g", "l3i r9g"))
            and k.split()[0] in FIVE]
    res["ogrid_share_ge_0.1_7_14B"] = {"n": len(rows), "ge_0.1": sum(r["p_true_100"] >= 0.1 for r in rows)}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    path = HERE / "r12_s.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out.update({"grid": grid(), "checks": checks(), "ceiling": ceiling()})
    if (S12 / "probe24").exists():
        out["probe24"] = probe24()
    if (S12 / "ogrid").exists():
        out["ogrid"] = ogrid_runs()
        out["grid_real"] = with_real(out)
    if (S12 / "post24").exists():
        out["pool24"] = pool24()
    if (S12 / "halves").exists():
        out["halves"] = halves_runs()
    path.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    report(out)
    report_runs(out)


def report(out):
    g = out["grid"]
    print("1. Matches outside 0-0..5-5:")
    for k, v in g["sets"].items():
        print(f"  {k:32s} {v['outside']} of {v['n']}  {'; '.join(v['matches'][:7])}")
    print("  Knowledge (share P>=0.5, mean P), all matches -> in-grid only, where any changes:")
    for k, v in g["probes"].items():
        if v["n_outside"]:
            a, b = v["all"], v["in_grid"]
            print(f"    {k:38s} out {v['n_outside']}: share {100 * a['share_p50']:.1f} -> {100 * b['share_p50']:.1f}; "
                  f"<0.1 {100 * a['share_lt_0.1']:.1f} -> {100 * b['share_lt_0.1']:.1f}; mean {a['mean_p_true']:.3f} -> {b['mean_p_true']:.3f}")
    ch = [k for k, v in g["pool_threshold"].items() if v["all"] != v["in_grid"]]
    print(f"  Pools whose known/unknown call changes: {ch or 'none'}")
    for v in ("all", "in_grid"):
        d = g["dose_response"][v]
        print(f"  Dose-response ({v}): share rho {d['share_p50']['rho']:.3f} exact p {d['share_p50']['p_exact']:.3f}; "
              f"mean P rho {d['mean_p_true']['rho']:.3f} exact p {d['mean_p_true']['p_exact']:.3f}")
    for tag, v in g["missed_memory"].items():
        a, b = v["all"], v["in_grid"]
        print(f"  Missed memory {MODELS[tag]:13s} n {a['n']} -> {b['n']}: named {a['rates'][0]:.1f} vs hidden {a['rates'][1]:.1f} "
              f"({a['diff_pts']:+.1f}, p={a['p']:.2g}) -> named {b['rates'][0]:.1f} vs hidden {b['rates'][1]:.1f} ({b['diff_pts']:+.1f}, p={b['p']:.2g})")
    print(f"  70B base, test matches below 0.1: {g['l70_below_0.1']}")
    for v, e in g["example"].items():
        print(f"  Example ({v}): {e['home']} {e['score']} {e['away']}, {e['date']}, P(true) {e['ptrue']:.3f}, of {e['ncand']} candidates; "
              f"tied on rarity: {e['tied_on_rarity']}; rows {e['rows']}")
    c = out["checks"]
    print(f"\n2. 2021-22 correlation: {c['t21_correlation']}")
    print(f"3. 2021-22 interactions: { {t: round(v['diff_pts'], 2) for t, v in c['t21_interactions'].items()} }; "
          f"Mistral 2019-20 names-hidden gap {c['mistral_19_names_hidden_gap']:.3f}")
    print("4. Lowers (reference fake - PL fake):")
    for t, v in c["lowers"].items():
        print(f"   {MODELS[t]:14s} {v['per_match']['diff_pts']:+.1f} (p={v['per_match']['p']:.2g}) seed-aware 95% "
              f"[{v['seed_aware']['ci95'][0]:+.1f}, {v['seed_aware']['ci95'][1]:+.1f}] p_boot {v['seed_aware']['p_boot']:.4f}")
    print(f"5. Mistral after cutoff: {c['mistral_after_cutoff']}")
    print(f"6. Best arm 2025-26: {c['best_arm_2025_26']}")
    print(f"7. NFL favourite: {c['nfl_favourite']}")
    print(f"8. Three vs five seeds: { {k: [round(x, 2) for x in v] for k, v in c['three_vs_five'].items()} }")
    print("\n9. Memory-free ceiling (closing average odds):")
    for t, v in out["ceiling"].items():
        for k, x in v.items():
            print(f"   {t} {k:11s} expected {x['expected_acc_modal_pct']:.1f}% [{x['expected_ci95'][0]:.1f}, {x['expected_ci95'][1]:.1f}], "
                  f"best single match {x['max_single_match_pct']:.1f}%, realised {x['realised_acc_modal_pct']:.1f}%, modal {x['modal_scores']}, "
                  f"worst fit {x['worst_fit_sq_error']:.1e}")



def report_runs(out):
    g = out.get("grid_real")
    if g:
        print("Probe quantities with real P(true) for out-of-grid matches:")
        for k, v in g["knowledge"].items():
            print(f"  {k:34s} share {100 * v['share_p50']:.1f}% mean {v['mean_p_true']:.3f}" + (f" below 0.1: {v['below_0.1']}" if "below_0.1" in v else ""))
        d = g["dose_response"]
        print(f"  Dose-response: share rho {d['share_p50']['rho']:.3f} exact p {d['share_p50']['p_exact']:.3f}; mean rho {d['mean_p_true']['rho']:.3f} p {d['mean_p_true']['p_exact']:.3f}")
        print(f"  2021-22 correlation: rho {g['t21_correlation']['rho']:.3f} exact p {g['t21_correlation']['p_exact']:.3f}")
        for t, x in g["missed_memory"].items():
            print(f"  Missed memory {MODELS[t]:13s} n {x['n']}: named {x['rates'][0]:.1f} hidden {x['rates'][1]:.1f} ({x['diff_pts']:+.1f}, p={x['p']:.2g})")
        print(f"  Example P(true) for Llama-3.1-8B: {g['example_ptrue']}; out-of-grid matches with P >= 0.1 at 7-14B: {g['ogrid_share_ge_0.1_7_14B']}")
    for t, v in out.get("probe24", {}).items():
        print(f"probe24 {MODELS[t]:14s} share {100 * v['share_p50']:.1f}% mean P {v['mean_p_true']:.3f} by month {  {m: round(100 * x) for m, x in v['by_month_share_p50'].items()} }")
    for k, rows in out.get("ogrid", {}).items():
        for r in rows:
            print(f"ogrid {k:30s} {r['match']:36s} P100 {r['p_true_100']:.3f} P37 {r['p_true_37']:.3f} outside {r['mass_outside_0_5']:.3f} "
                  f"in-grid diff {r['max_abs_diff_in_grid_vs_saved']:.2e}")
    for t, v in out.get("pool24", {}).items():
        for test, e in v.items():
            if not isinstance(e, dict) or e.get("missing"):
                continue
            a = e["adds_same_league.exact"]
            line = (f"pool24 {MODELS[t]:14s} {test:18s} known {e['known_real_exact']:.1f} 2024-25 {e['post24_real_exact']:.1f} | adds "
                    f"{a['per_match']['diff_pts']:+.1f} (p={a['per_match']['p']:.2g}) seed-aware [{a['seed_aware']['ci95'][0]:+.1f}, {a['seed_aware']['ci95'][1]:+.1f}] p {a['seed_aware']['p_boot']:.3f}")
            if "estimators_differ" in e:
                d = e["estimators_differ"]["per_match"]
                line += f" | L2 {e['league_two_real_exact']:.1f} (L2 - 24/25 {d['diff_pts']:+.1f})"
            if "twin_post24" in e:
                x = e["twin_post24"]["seed_aware"]
                line += f" | 24/25 twin {x['point']:+.1f} 90% [{x['ci90'][0]:+.1f}, {x['ci90'][1]:+.1f}]"
            print(line)
    for t, v in out.get("halves", {}).items():
        for test, e in v.items():
            if e.get("missing"):
                continue
            print(f"halves {MODELS[t]:14s} {test:18s} least in-grid twin {e['least_in_grid_twin']['diff_pts']:+.1f} (p={e['least_in_grid_twin']['p']:.2g}) "
                  f"vs original {e['least_original_twin']['diff_pts']:+.1f}; best {e['best_twin']['diff_pts']:+.1f}; best - least in-grid "
                  f"{e['best_minus_least_in_grid']['diff_pts']:+.1f} (p={e['best_minus_least_in_grid']['p']:.2g})")


if __name__ == "__main__":
    main()
