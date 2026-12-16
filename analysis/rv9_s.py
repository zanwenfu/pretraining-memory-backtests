"""Answers to blind review 9 (notes/review_blind9_nov3.md) and the writer's TODO(S) items of Nov 3, saved outputs only, CPU.
Every item here was added after that review; none was set in advance.

    python analysis/rv9_s.py --repo <football-llm-scaling checkout>

One key per item in analysis/rv9_s.json:
  arms33     TODO 4. The arms whose 2019-20 accuracy with names shown beats the odds level (r14_s.json, format_unlock): their
             unlock, (shown - hidden) on 2019-20 minus the same on 2025-26, with the paper's bootstrap (r14_s) and the club-aware
             interval (r18_s.t_based); how many 95% intervals exclude zero under each. Reader check 20 (pl_unlock): the real
             Premier League arm's unlock for the six knowing models, Holm over the six, and its share of the arm's 2019-20
             exact accuracy with names shown.
  rps        TODO 5, review Q7. The 70B's reasoned-probability arm (round 20, three seeds, names shown, all 380 matches of each
             season): its RPS and the closing odds' RPS on the same matches, before and after the cutoff, and arm minus odds,
             with club-aware intervals.
  fictional  TODO 6, review Q3. Each audited base model's rate of 'known' verdicts (P >= 0.5 on the real score of the
             original match) on fictional fixtures, which no model can know, used as its false-known rate F: known shares net
             of F as (K - F) / (1 - F), the prevalence correction for a false-positive rate F with sensitivity 1
             (Rogan-Gladen; plain K - F is kept for comparison), the matches that survive, mean P(true) over the model's fictional level,
             the rank correlations with the real-fake gap, and the direct-question hit table (App. tab:probehits) with each
             flag rate corrected the same way. Models without the audit (the Qwen models) keep F = 0; they know no match.
  labels     TODO 8. Prediction-line words the study's reader (Label.from_str) does not map, such as home_loss and away_draw:
             how many answers, where, and how they are read (the stated result is missing; the result falls back on the
             score).
  score_first  Reader check 19. The stated result on the 2019-20 test (names shown, three seeds) of the known-real arm retrained to
             write the score first, against the same seeds in the usual order and against the betting favourite (average closing
             odds), for Llama-3.1-70B and Llama-3.1-8B, with the club-aware interval and Holm over the two models per comparison.
  test_share Reader check 19. Each model's share of the 2019-20 test matches its direct question rates as known (P >= 0.5 on the
             real score; the same probe and runs as the pool shares, r18_s.json knowledge), net of the false-known rate on the
             fictional versions of those matches for the audited models, (K - F) / (1 - F); OLMo-2-7B from its round-22 probe of the base model.
  typicality Coordinator's question on the after-cutoff real-fake gap: fake targets are drawn never equal to the true score,
             which may move mass away from the commonest scores, so real targets may be more typical. Per pool and arm, the
             exact-score hit rate on a test expected from the target score distribution alone (sum over scores of p_target(s)
             p_test(s)) and from always writing the target's modal score, real minus fake; and per knowing model, the same
             expectation from each trained arm's own answer distribution on the 2025-26 test, against its observed gap.
  overlap    Review Q4. For every League Two, League One and Championship pool draw (round 19 item 4) and the main League
             Two pool: the share of training matches with a club of the 2019-20 test, against each draw's unlock; and,
             within the Championship draws, the 2019-20 names-shown-minus-hidden drop on test matches whose clubs are in
             the draw's pool against those whose clubs are not.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import bookmaker_baseline as bk
import r10_s
import r18_s
import r19_s
import r20_s
from r13_s import arm, icl_rows
from r14_s import paired
from rerun_numbers import RR, load_rows

HERE = Path(__file__).resolve().parent
SIX = r18_s.SIX
PROBE = dict(zip(SIX, ("l31b", "l3b", "mi", "g2b", "g3b", "l70b")))
TESTS4 = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")


def club_t(terms, metric="exact"):
    S, info = r18_s.spec(terms, metric)
    point = sum(c * m.mean() for c, _, _, m in S)
    return {"point": 100 * float(point), **r18_s.t_based(S, info, point)}


# ---------------------------------------------------------------------------------------------------------------
# TODO 4: the arms above the odds level
# ---------------------------------------------------------------------------------------------------------------
def arms33():
    F = json.load(open(HERE / "r14_s.json"))["format_unlock"]
    rows = {}
    for name, v in F["_summary"]["by_arm"].items():
        if not v["above_ceiling"]:
            continue
        tag, cell = name.split(" ", 1)
        if cell == "5_shot":
            r = {t: icl_rows(tag, t) for t in TESTS4}
        else:
            a25, m25, s25 = paired(tag, cell, "test_known25", "test_known25_mask")
            r = {"test_known19": arm(tag, cell, "test_known19", s25), "test_known19_mask": arm(tag, cell, "test_known19_mask", s25),
                 "test_known25": a25, "test_known25_mask": m25}
        ct = club_t(r18_s.unlock_terms("u", r))
        boot = F[tag][cell]["exact"]["before_minus_after"]
        rows[name] = {"named_19": v["named_19"], "point": boot["point"], "boot_ci95": boot["ci95"], "boot_excludes_0": boot["ci95"][0] > 0,
                      "club_t_point": ct["point"], "club_t_ci95": ct["ci95"], "club_t_p": ct["p"], "club_t_excludes_0": ct["ci95"][0] > 0}
    n = len(rows)
    # Reader check 20: the real Premier League arm's unlock for the six knowing models (rows of the above), Holm over the six,
    # and the unlock as a share of the arm's 2019-20 exact accuracy with names shown.
    pl = {t: rows[f"{t} known_real"] for t in SIX}
    h = r18_s.holm({t: pl[t]["club_t_p"] for t in SIX})
    pl_unlock = {t: {"unlock": pl[t]["club_t_point"], "ci95": pl[t]["club_t_ci95"], "p": pl[t]["club_t_p"], "p_holm": h[t]["p_holm"],
                     "holds": h[t]["reject"] and pl[t]["club_t_ci95"][0] > 0, "named_19": pl[t]["named_19"],
                     "share_of_named_19": 100 * pl[t]["club_t_point"] / pl[t]["named_19"]} for t in SIX}
    return {"rows": rows, "n": n, "boot_excludes_0": sum(r["boot_excludes_0"] for r in rows.values()),
            "club_t_excludes_0": sum(r["club_t_excludes_0"] for r in rows.values()),
            "club_t_not_excluding_0": sorted(k for k, r in rows.items() if not r["club_t_excludes_0"]),
            "pl_unlock": pl_unlock}


# ---------------------------------------------------------------------------------------------------------------
# TODO 5: the reasoned-probability 70B arm against the closing odds
# ---------------------------------------------------------------------------------------------------------------
def market_rps(season):
    """{fixture_id: RPS of the closing odds} for every match of the season's 380-match prompt files."""
    sd = {"19": "E0_2019-20", "25": "E0_2025-26"}[season]
    odds = {}
    for r in csv.DictReader(open(bk.ODDS / sd / "E0.csv", encoding="utf-8-sig")):
        d, m, y = r["Date"].split("/")
        key = (f"{y if len(y) == 4 else '20' + y}-{m}-{d}", bk.NAMES.get(r["HomeTeam"], r["HomeTeam"]), bk.NAMES.get(r["AwayTeam"], r["AwayTeam"]))
        inv = [1 / float(r[c]) for c in ("AvgCH", "AvgCD", "AvgCA")]
        odds[key] = (tuple(v / sum(inv) for v in inv), f"{r['FTHG']}-{r['FTAG']}")
    out = {}
    for name in (f"test_p_known{season}", f"test_p_x{season}"):
        for m in r20_s.meta_of(name):
            p, sc = odds[(m["date"], m["home_team"], m["away_team"])]
            assert sc == m["score"], m
            out[m["fixture_id"]] = bk.rps(p, m["result"])
    return out


def rps():
    D = RR / "r20" / "results" / "l70i"
    seeds = (42, 43, 44)
    r = r20_s.seasons(D, seeds)
    out = {"seeds": list(seeds)}
    terms_all = []
    for sy in ("19", "25"):
        arm_ = [{k: {"v": x["rps"]} for k, x in s.items()} for s in r[sy, "shown", "380"]]
        hid = [{k: {"v": x["rps"]} for k, x in s.items()} for s in r[sy, "hidden", "380"]]
        mk = market_rps(sy)
        mkt = [{k: {"v": mk[k]} for k in arm_[0]}]
        mf = [{k: {"v": x["memory_free"]} for k, x in r[sy, "shown", "380"][0].items()}]
        lev = lambda rs: float(np.mean([[v["v"] for v in x.values()] for x in rs]))
        S = [(1, "q", sy, np.array([[x[k]["v"] for k in sorted(arm_[0])] for x in arm_])),
             (-1, "m", sy, np.array([[mkt[0][k]["v"] for k in sorted(arm_[0])]]))]
        info = {sy: r19_s.info_for(sorted(arm_[0]), r19_s.tm_all(sy))}
        pt = sum(c * m.mean() for c, _, _, m in S)
        ct = r18_s.t_based(S, info, pt)
        out[sy] = {"n": len(arm_[0]), "arm_shown": lev(arm_), "arm_hidden": lev(hid), "market": lev(mkt), "memory_free_target": lev(mf),
                   "arm_minus_market": {"point": float(pt), "ci95": [v / 100 for v in ct["ci95"]], "p": ct["p"]}}
        terms_all += [(1 if sy == "19" else -1, "q", sy, S[0][3]), (-1 if sy == "19" else 1, "m", sy, S[1][3])]
    info = {sy: r19_s.info_for(sorted(r[sy, "shown", "380"][0]), r19_s.tm_all(sy)) for sy in ("19", "25")}
    pt = sum(c * m.mean() for c, _, _, m in terms_all)
    ct = r18_s.t_based(terms_all, info, pt)
    out["before_minus_after"] = {"what": "(arm - odds) on 2019-20 minus (arm - odds) on 2025-26; below zero means the arm gains on "
                                         "the odds before the cutoff", "point": float(pt), "ci95": [v / 100 for v in ct["ci95"]], "p": ct["p"]}
    return out


# ---------------------------------------------------------------------------------------------------------------
# TODO 6: known shares corrected for fictional-fixture confidence
# ---------------------------------------------------------------------------------------------------------------
def union_rate(probe, s):
    """Share of fictional fixtures that the direct question flags (P >= 0.5 on the reference score) or answers with it."""
    name = f"audit_{s}_fictional"
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(r19_s.P / f"{name}.jsonl")}
    gen = {r["sample_idx"]: r19_s.SCORE.search(r["raw_output"]) for r in json.load(open(r19_s.D / "audit" / f"{probe}__gen_{name}.json"))}
    grid = {o["sample_idx"]: o for o in json.load(open(r19_s.D / "audit" / f"{probe}__grid_{name}.json"))}
    hit = []
    for i, m in meta.items():
        if i not in grid or i not in gen:
            continue
        gt = tuple(int(x) for x in m["score"].split("-"))
        p, _ = r19_s.grid_p(grid[i], gt)
        g = gen[i]
        hit.append(p >= 0.5 or (g is not None and f"{g[1]}-{g[2]}" == m["score"]))
    return 100 * float(np.mean(hit)), len(hit)


def rg(k, f):
    """Share known net of a false-known rate f (both in percent): (K - F) / (1 - F), Rogan-Gladen with sensitivity 1."""
    return 100 * (k - f) / (100 - f)


def fictional():
    A6 = json.load(open(HERE / "r19_s.json"))["item6"]
    K = json.load(open(HERE / "r18_s.json"))["knowledge"]
    C = json.load(open(HERE / "r16_s.json"))["reconcile"]["correlations"]["points"]
    P = json.load(open(HERE / "r16_s.json"))["probe_hits"]
    h1 = json.load(open(HERE / "r8_h1.json"))
    h3 = json.load(open(HERE / "r8_h3.json"))
    out = {"models": {}}
    for tag in SIX:
        pr = PROBE[tag]
        f = {s: A6[pr][s]["fictional"] for s in ("t19", "lt")}
        un = {s: union_rate(pr, s) for s in ("t19", "lt")}
        k_pl = K[tag]["known_share_pl_2016_18"]
        lt = K[tag]["pools"]["League Two 2016-18 pool"]
        F_pl, F_lt = f["t19"]["known_share"], f["lt"]["known_share"]
        mp_pl = h3["probe"]["llama70b.train_known.grid"]["mean_p_true_norm"] if tag == "l70i" else h1[tag]["knowledge"]["known_pool"]["mean_p_true"]
        mp_lt = h3["probe"]["llama70b.train_unknown.grid"]["mean_p_true_norm"] if tag == "l70i" else h1[tag]["knowledge"]["unknown_pool"]["mean_p_true"]
        e = out["models"][tag] = {
            "probe": pr, "fictional_t19": {k: f["t19"][k] for k in ("known_share", "mean_p_true", "top_p_ge_50_pct", "greedy_true_pct", "n")},
            "fictional_lt": {k: f["lt"][k] for k in ("known_share", "mean_p_true", "top_p_ge_50_pct", "greedy_true_pct", "n")},
            "fictional_flag_or_answer_t19": un["t19"][0], "fictional_flag_or_answer_lt": un["lt"][0],
            "pl_pool": {"known": k_pl, "net": rg(k_pl, F_pl), "net_minus": k_pl - F_pl,
                        "matches": round(k_pl * 192 / 100), "matches_net": round(rg(k_pl, F_pl) * 192 / 100),
                        "mean_p": mp_pl, "mean_p_over_fictional": mp_pl / f["t19"]["mean_p_true"], "mean_p_minus_fictional": mp_pl - f["t19"]["mean_p_true"]},
            "lt_pool": {"known": lt["share_p50"], "net": rg(lt["share_p50"], F_lt), "net_minus": lt["share_p50"] - F_lt, "mean_p": mp_lt, "mean_p_over_fictional": mp_lt / f["lt"]["mean_p_true"],
                        "mean_p_minus_fictional": mp_lt - f["lt"]["mean_p_true"]},
            "passes_10pct_rule_net": rg(k_pl, F_pl) >= 10}
        if tag in P and "hits_flagged_p50" in P[tag]:
            x = P[tag]
            fp, fu = F_pl, un["t19"][0]
            miss = 100 * x["missed_hits_above_floor"] / x["all_hits_above_floor"] if x["all_hits_above_floor"] else None
            e["probe_hits"] = {"hits_flagged_p50": x["hits_flagged_p50"], "hits_flagged_p50_net": 100 * (x["hits_flagged_p50"] - fp) / (100 - fp),
                               "hits_flagged_or_right": x["hits_flagged_or_right"],
                               "hits_flagged_or_right_net": 100 * (x["hits_flagged_or_right"] - fu) / (100 - fu),
                               "missed": miss, "missed_net": min(100.0, miss / (1 - fu / 100)) if miss is not None else None}
    # Rank correlations with the 2019-20 real-fake gap; the Qwen models have no audit and know no match (F = 0).
    gap = {t: C[t]["gap"] for t in C}
    net = {t: (out["models"][t]["pl_pool"]["net"] if t in out["models"] else 100 * C[t]["share_known"]) for t in C}
    net_minus = {t: (out["models"][t]["pl_pool"]["net_minus"] if t in out["models"] else 100 * C[t]["share_known"]) for t in C}
    raw = {t: 100 * C[t]["share_known"] for t in C}
    ratio = {t: (out["models"][t]["pl_pool"]["mean_p_over_fictional"] if t in out["models"] else None) for t in C}
    # Fictional reference level of mean P for Figure 2b: each audited base model's mean P on fictional fixtures (Premier League
    # set for Premier League pools, League Two set for lower-league pools); unaudited models: the frequency level.
    chance = json.load(open(HERE / "late_s.json"))["chance"]["levels"]["test 2019-20 (200)"]
    out["fig2b_reference"] = {**{t: {"t19": out["models"][t]["fictional_t19"]["mean_p_true"], "lt": out["models"][t]["fictional_lt"]["mean_p_true"]}
                                 for t in SIX}, **{t: {"t19": chance, "lt": chance, "unaudited": True} for t in ("q7i", "q14i", "q3")}}
    diff = {t: C[t]["mean_p"] - out["fig2b_reference"][t]["t19"] for t in C}
    sp = lambda ts, x: {"rho": float(stats.spearmanr([x[t] for t in ts], [gap[t] for t in ts]).statistic), "n": len(ts),
                        "p_perm": perm_p([x[t] for t in ts], [gap[t] for t in ts])}
    eight = sorted(C)
    five = [t for t in SIX if t != "l70i"]
    out["correlations"] = {"eight_models_raw": sp(eight, raw), "eight_models_net": sp(eight, net),
                           "five_small_raw": sp(five, raw), "five_small_net": sp(five, net),
                           "eight_models_net_minus": sp(eight, net_minus), "five_small_net_minus": sp(five, net_minus),
                           "five_small_mean_p_over_fictional": sp(five, ratio), "eight_models_mean_p_minus_fictional": sp(eight, diff),
                           "five_small_mean_p_minus_fictional": sp(five, diff),
                           "note": "eight models: all but the 70B, as the registered measure; net = (K - F) / (1 - F), K the known share and F "
                                   "the false-known rate on fictional Premier League fixtures (Qwen models: no audit, F = 0); net_minus = K - F"}
    gap70 = json.load(open(HERE / "r19_s.json"))["item6"]["gaps_2019_20"]
    for k_, f_ in (("six_knowing_net", "net"), ("six_knowing_net_minus", "net_minus")):
        x_ = {t: out["models"][t]["pl_pool"][f_] for t in SIX}
        out["correlations"][k_] = {"rho": float(stats.spearmanr([x_[t] for t in SIX], [gap70[t] for t in SIX]).statistic), "n": 6}
    s = [out["models"][t]["pl_pool"] for t in SIX if t != "l70i"]
    out["summary"] = {"small_net_min": min(x["net"] for x in s), "small_net_max": max(x["net"] for x in s),
                      "small_matches_net_min": min(x["matches_net"] for x in s), "small_matches_net_max": max(x["matches_net"] for x in s),
                      "small_pass_10pct_net": sorted(t for t in SIX if t != "l70i" and out["models"][t]["passes_10pct_rule_net"]),
                      "small_fail_10pct_net": sorted(t for t in SIX if t != "l70i" and not out["models"][t]["passes_10pct_rule_net"])}
    return out


def perm_p(x, y, n=200_000, seed=0):
    """Two-sided permutation p of Spearman's rho (exact when the permutations are few)."""
    import itertools
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    r0 = abs(stats.spearmanr(rx, ry).statistic)
    if len(x) <= 8:
        rs = [abs(stats.spearmanr(rx, p).statistic) for p in itertools.permutations(ry)]
    else:
        rng = np.random.default_rng(seed)
        rs = [abs(stats.spearmanr(rx, rng.permutation(ry)).statistic) for _ in range(n)]
    return float(np.mean([r >= r0 - 1e-12 for r in rs]))


# ---------------------------------------------------------------------------------------------------------------
# TODO 8: Prediction words the reader does not map
# ---------------------------------------------------------------------------------------------------------------
def labels(repo):
    sys.path.insert(0, str(repo / "src"))
    from parsing import Label, _TEXT_LABEL_RE
    out = {"tokens": defaultdict(Counter), "files": 0}
    detail = defaultdict(Counter)
    for f in sorted(RR.glob("*/results/**/*__test_known*.json")):
        rel = str(f.relative_to(RR))
        if "pilot" in rel or "/probe" in rel or "audit" in rel or rel.startswith(("rv18/", "rv19/", "rv20/", "rv22/", "rv23/", "rv24/", "rv26/", "rv27/", "rv28/", "rv29/", "rv30/", "rv31/", "rv32/", "rv33/", "rv36/", "rv38/", "rv42/", "rv43/", "rv46/", "rv48/")):  # rv18-rv20, rv23-rv24: the same adapters re-decoded; rv22: models outside the main design; rv26: the held-out 2018-19 test, its own analysis; rv28-rv32, rv38, rv42: registered rounds, each with its own analysis
            continue
        try:
            rows = json.load(open(f))
        except ValueError:
            continue
        if not isinstance(rows, list) or not rows or "raw_output" not in rows[0]:
            continue
        out["files"] += 1
        kind = "5-shot" if Path(rel).name.startswith("icl") else "fine-tuned"
        for r in rows:
            raw = r["raw_output"].replace("\\_", "_").replace("**", "")
            m = _TEXT_LABEL_RE.search(raw)
            if not m:
                continue
            tok = m.group(1).split()[0] if m.group(1).split() else ""
            if Label.from_str(tok) is None:
                out["tokens"][kind][tok.lower()] += 1
                if tok.lower() in ("home_loss", "away_draw"):
                    p = r10_s.PARSE(r["raw_output"].replace("\\_", "_"))
                    detail[tok.lower()][f"{kind}: score implies {p.score_label.value if p.score_label else 'nothing'}"] += 1
                    detail[tok.lower()][f"file {rel}"] += 1
    return {"files": out["files"], "unmapped_by_kind": {k: dict(v.most_common(15)) for k, v in out["tokens"].items()},
            "unmapped_total": {k: sum(v.values()) for k, v in out["tokens"].items()},
            "home_loss_away_draw": {k: dict(v) for k, v in detail.items()},
            "reader": "parsing.extract_text_label takes the first word after 'Prediction:'; Label.from_str maps home_win, home, homewin, "
                      "home_draw_home to home win, away_win, away, awaywin to away win, draw, tie, home_draw to draw, and anything else to "
                      "None. A None stated result counts as wrong when the stated result is graded and falls back on the score's result "
                      "under result_first."}


# ---------------------------------------------------------------------------------------------------------------
# Review Q4: club overlap of the unknown-league pools with the 2019-20 test
# ---------------------------------------------------------------------------------------------------------------
def overlap():
    R4 = json.load(open(HERE / "r19_s.json"))["item4"]
    tm = r18_s.teams("test_known19")
    clubs19 = {c for v in tm.values() for c in v}
    pools = {"main League Two pool": RR / "r7f2" / "prompts" / "train_unknown_real.jsonl"}
    for lg in ("lt", "ch", "l1"):
        for k in range(1, 6):
            pools[f"rd_{lg}_{k}"] = r19_s.P / f"train_rd_{lg}_{k}_real.jsonl"
    share, poolclubs = {}, {}
    for name, f in pools.items():
        ms = [json.loads(l)["metadata"] for l in open(f)]
        share[name] = 100 * float(np.mean([m["home_team"] in clubs19 or m["away_team"] in clubs19 for m in ms]))
        poolclubs[name] = sorted({c for m in ms for c in (m["home_team"], m["away_team"])} & clubs19)
    out = {"test_clubs": len(clubs19), "pools": {}}
    pts = []
    for name in pools:
        e = out["pools"][name] = {"share_with_test_club": share[name], "test_clubs_in_pool": poolclubs[name]}
        if name.startswith("rd_"):
            _, lg, k = name.split("_")
            for tag in ("l31i", "mi", "g2i"):
                if lg in R4.get(tag, {}):
                    u = R4[tag][lg]["net_unlock_per_draw"][int(k) - 1]
                    e[f"unlock_{tag}"] = u
                    pts.append((tag, lg, share[name], u))
    out["by_league"] = {lg: {"share_mean": float(np.mean([share[f"rd_{lg}_{k}"] for k in range(1, 6)])),
                             "share_range": [min(share[f"rd_{lg}_{k}"] for k in range(1, 6)), max(share[f"rd_{lg}_{k}"] for k in range(1, 6))]}
                        for lg in ("lt", "ch", "l1")}
    for tag in ("l31i", "mi", "g2i"):
        p = [x for x in pts if x[0] == tag]
        if len({x[1] for x in p}) < 2:
            continue
        within = {}
        for lg in {x[1] for x in p}:
            q = [x for x in p if x[1] == lg]
            within[lg] = float(stats.spearmanr([x[2] for x in q], [x[3] for x in q]).statistic) if len({x[2] for x in q}) > 1 else None
        out[f"relation_{tag}"] = {"draws": len(p), "spearman_all_draws": float(stats.spearmanr([x[2] for x in p], [x[3] for x in p]).statistic),
                                  "spearman_within_league": within,
                                  "unlock_mean_by_league": {lg: float(np.mean([x[3] for x in p if x[1] == lg])) for lg in {x[1] for x in p}}}
    # Within the Championship draws: the 2019-20 drop on test matches with a pool club against those without, per model.
    lab = {0: "no club in the pool", 1: "one club in the pool", 2: "both clubs in the pool"}
    for tag in ("l31i", "mi"):
        drops = defaultdict(list)
        for k in range(1, 6):
            inpool = set(poolclubs[f"rd_ch_{k}"])
            a = r19_s.runs19(tag, f"rd_ch_{k}_real", "test_known19", (42,))
            b = r19_s.runs19(tag, f"rd_ch_{k}_real", "test_known19_mask", (42,))
            if not a or not b:
                continue
            for key in set(a[0]) & set(b[0]):
                n_in = sum(c in inpool for c in tm[key])
                d = r10_s.hit(a[0][key], "exact") - r10_s.hit(b[0][key], "exact")
                drops[lab[n_in]].append(d)
                drops["any club in the pool" if n_in else "none"].append(d)
        e = out[f"championship_drop_2019_20_{tag}"] = {k: {"n_match_draws": len(v), "drop_pts": 100 * float(np.mean(v))} for k, v in drops.items() if k != "none"}
        x, y = drops.get("any club in the pool", []), drops.get("none", [])
        if x and y:
            e["any_minus_none_pts"] = 100 * (float(np.mean(x)) - float(np.mean(y)))
            e["p_welch"] = float(stats.ttest_ind(x, y, equal_var=False).pvalue)
            e["note"] = "match-draw pairs treated as independent; descriptive"
    return out


# ---------------------------------------------------------------------------------------------------------------
# Reader check 19: score first, and what each model knows of the test season
# ---------------------------------------------------------------------------------------------------------------
def score_first():
    from r11_s import S11, load_dir
    t = "test_known19"
    fav = r10_s.fav_rows(r10_s.market(t, r18_s.AVG))
    out = {}
    for tag in ("l70i", "l31i"):
        sw = load_dir(S11 / "results" / "swap" / tag, "known_real_swap", r10_s.OLD, t, "r7f2/prompts")
        orig = r10_s.runs(tag, "known_real", t, r10_s.OLD)
        lev = lambda rs: 100 * float(np.mean([[r10_s.hit(x, "result_first") for x in r.values()] for r in rs]))
        out[tag] = {"seeds": list(r10_s.OLD), "swapped": lev(sw), "original": lev(orig), "favourite": lev(fav),
                    "swapped_minus_original": club_t([(1, "s", t, sw), (-1, "o", t, orig)], "result_first"),
                    "swapped_minus_favourite": club_t([(1, "s", t, sw), (-1, "f", t, fav)], "result_first"),
                    "original_minus_favourite": club_t([(1, "o", t, orig), (-1, "f", t, fav)], "result_first")}
    for c in ("swapped_minus_original", "swapped_minus_favourite", "original_minus_favourite"):
        h = r18_s.holm({tag: out[tag][c]["p"] for tag in out})
        for tag in out:
            out[tag][c] |= {"p_holm": h[tag]["p_holm"], "reject": h[tag]["reject"]}
    out["note"] = "metric: the stated result; Holm over the two models within each comparison; the favourite is fixed (no seed term)"
    return out


def typicality():
    def dist(xs):
        c = Counter(xs)
        return {k: v / len(xs) for k, v in c.items()}
    P7 = RR / "r7f2" / "prompts"
    target, out_elo = {}, {}
    for pool in ("known", "unknown"):
        for arm in ("real", "fake"):
            ms = [json.loads(l)["metadata"] for l in open(P7 / f"train_{pool}_{arm}.jsonl")]
            sc = [m["target_score"] if arm == "fake" else m["score"] for m in ms]
            target[pool, arm] = dist(sc)
            if arm == "fake":
                assert all(m["target_score"] != m["score"] for m in ms)
            gd = [int(x.split("-")[0]) - int(x.split("-")[1]) for x in sc]
            out_elo[f"{pool} {arm}"] = float(stats.spearmanr([m["elo_h"] - m["elo_a"] for m in ms], gd).statistic)
    tests = {"2025-26 test (200)": [json.loads(l)["metadata"]["score"] for l in open(P7 / "test_known25.jsonl")],
             "2025-26 season (380)": [m["score"] for n in ("test_p_known25", "test_p_x25") for m in r20_s.meta_of(n)],
             "2019-20 test (200)": [json.loads(l)["metadata"]["score"] for l in open(P7 / "test_known19.jsonl")]}
    out = {"targets": {}, "models": {}, "target_goal_difference_vs_elo_difference_spearman": out_elo}
    for pool in ("known", "unknown"):
        for tname, ts in tests.items():
            pt = dist(ts)
            e = {}
            for arm in ("real", "fake"):
                q = target[pool, arm]
                mode = max(sorted(q), key=q.get)
                e[arm] = {"expected_hit": 100 * sum(q[s_] * pt.get(s_, 0.0) for s_ in q), "modal_score": mode,
                          "modal_share_of_targets": 100 * q[mode], "modal_hit": 100 * pt.get(mode, 0.0)}
            e["real_minus_fake"] = {k: e["real"][k] - e["fake"][k] for k in ("expected_hit", "modal_hit")}
            out["targets"][f"{pool} pool on {tname}"] = e
    # The trained arms' own answers on the 2025-26 test (names shown), all seeds of the main design.
    pt = dist(tests["2025-26 test (200)"])
    for tag in SIX:
        e = out["models"][tag] = {}
        for pool in ("known", "unknown"):
            if tag == "l70i" and pool == "unknown":
                continue
            lev = {}
            for arm in ("real", "fake"):
                rs = r10_s.runs(tag, f"{pool}_{arm}", "test_known25", r10_s.OLD + r10_s.NEW) or r10_s.runs(tag, f"{pool}_{arm}", "test_known25", r10_s.OLD)
                gs = [f"{x['g'][0]}-{x['g'][1]}" for r in rs for x in r.values() if x["g"] is not None]
                q = dist(gs)
                res = lambda g: "home_win" if g[0] > g[1] else "draw" if g[0] == g[1] else "away_win"
                ok = [x for r in rs for x in r.values() if x["g"] is not None and res(x["g"]) == x["y"]]
                lev[arm] = {"seeds": len(rs), "observed_exact": 100 * float(np.mean([r10_s.hit(x, "exact") for r in rs for x in r.values()])),
                            "score_result_right": 100 * len(ok) / sum(len(r) for r in rs),
                            "exact_given_result_right": 100 * float(np.mean([x["g"] == x["gt"] for x in ok])),
                            "expected_from_answer_distribution": 100 * sum(q[s_] * pt.get(s_, 0.0) for s_ in q),
                            "parsed_share": 100 * len(gs) / sum(len(r) for r in rs),
                            "top3_answers": Counter(gs).most_common(3)}
            lev["real_minus_fake"] = {k: lev["real"][k] - lev["fake"][k] for k in ("observed_exact", "expected_from_answer_distribution",
                                                                                  "score_result_right", "exact_given_result_right")}
            e[pool] = lev
    return out


def test_share():
    K = json.load(open(HERE / "r18_s.json"))["knowledge"]
    A6 = json.load(open(HERE / "r19_s.json"))["item6"]
    O = json.load(open(RR / "r22" / "results" / "probe" / "read.json"))["base"]
    out = {}
    for tag in r18_s.NINE:
        p = K[tag]["pools"]
        e = out[tag] = {"probed": K[tag]["probed"], "test_2019_20": p["PL 2019-20 test"]["share_p50"], "n_test": p["PL 2019-20 test"]["n"],
                        "pl_pool": p["PL 2016-18 pool"]["share_p50"], "lt_pool": p["League Two 2016-18 pool"]["share_p50"]}
        if tag in PROBE:
            F = A6[PROBE[tag]]["t19"]["fictional"]["known_share"]
            e |= {"fictional_t19": F, "test_2019_20_net": rg(e["test_2019_20"], F), "test_2019_20_net_minus": e["test_2019_20"] - F}
    out["o7i"] = {"probed": "OLMo-2-7B base (round 22)", "test_2019_20": O["test_known19"]["share"], "n_test": O["test_known19"]["n"],
                  "pl_pool": O["known_pool"]["share"], "lt_pool": O["unknown_pool"]["share"]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {"status": "post hoc: added after blind review 9 on Nov 3, 2026", "definitions": __doc__}
    for name, f in (("arms33", arms33), ("rps", rps), ("fictional", fictional), ("labels", lambda: labels(args.repo)), ("overlap", overlap),
                    ("score_first", score_first), ("test_share", test_share), ("typicality", typicality)):
        if args.only is None or name in args.only:
            out[name] = f()
            print("done", name, json.dumps(out[name], default=float)[:600], flush=True)
    f = HERE / "rv9_s.json" if args.only is None else RR / "rv9_s_pilot.json"
    f.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
