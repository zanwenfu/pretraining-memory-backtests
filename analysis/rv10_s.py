"""Answers to blind review 10 (notes/review_blind10_nov3.md) from saved outputs, CPU only. Every item here was added after
that review (post hoc); none was set in advance.

    python analysis/rv10_s.py --repo <football-llm-scaling checkout> [--only power grpo ...]

One key per item in analysis/rv10_s.json:
  power     W1, Q3. Minimum detectable result-level inflation of the real Premier League arm's unlock (Eq. 1: names shown minus
            hidden on 2019-20, minus the same on 2025-26), for the stated result (the Prediction line; a missing one counts as
            wrong) and the implied result (the result of the written score), at 80% power and two-sided 5%: (t_.975 + t_.80)
            times the club-aware standard error (r18_s.t_based), at 200 test matches as run and projected to 380 by scaling
            the match-level (club) variance by 200/380 and keeping the seed variance. With the observed unlock and interval.
  grpo      Q2. The GRPO arms (round 9 R, Llama-3.1-8B, three seeds), the result-only reward included: stated-result,
            result-first and exact-score accuracy on 2019-20 and 2025-26 with names shown and hidden, and the unlock (Eq. 1)
            for each metric, club-aware.
  coverage  W3, Q9. Coverage of the nominal 95% club-aware interval under the null with the real club structure: the
            contrast is shifted to zero, then clubs are drawn with replacement (each match weighted by the product of its two
            clubs' draw counts, the pigeonhole scheme) and each arm's seeds are drawn with replacement; in each draw the
            club-aware interval and the matches-independent interval (same seed term) are computed and checked for zero.
            2,000 draws per contrast; contrasts: Llama-3.1-8B's League Two unlock, its Premier League real-fake gap on
            2019-20, the same gap on 2025-26, and Gemma-3-12B's League Two unlock.
  fict_q6   Q6. How the false-known rate F is computed, per audited model: the share of fictional fixtures on which the
            direct question gives the reference score (the score of the real 2019-20 match the fixture was built from)
            P >= 0.5; beside it the share answered confidently (any score at P >= 0.5) and the greedy hit rate on the
            reference score.
  lines70   Q10. The 70B's trained Premier League arm (seeds 42-44): from its saved probabilities of the 108 answer openings
            (result line then score line, round 19), the stated-result distribution, the score distribution given each
            result line, and how often the true score stays the most likely score after a result line that contradicts it;
            on 2019-20 (remembered) and 2025-26 (not).
  losses    Reviewer's comment on l.1866: training-loss curves of the main design's adapters, from each run's saved
            trainer_log.json (rerun/train_logs, copied from the cluster's run folders): loss at each logged step, final
            loss, and the spread across seeds.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

import r10_s
import r13_s
import r18_s
from rerun_numbers import RR

HERE = Path(__file__).resolve().parent
SIX = r18_s.SIX
TESTS4 = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")
RES = ("home_win", "draw", "away_win")
DRAWS = 2000


def club_t(terms, metric="exact"):
    S, info = r18_s.spec(terms, metric)
    point = sum(c * m.mean() for c, _, _, m in S)
    return {"point": 100 * float(point), **r18_s.t_based(S, info, point)}


def mde(se, df):
    return float((stats.t.ppf(0.975, df) + stats.t.ppf(0.80, df)) * se)


# ---------------------------------------------------------------------------------------------------------------
# W1, Q3: power for result-level inflation
# ---------------------------------------------------------------------------------------------------------------
def power():
    out = {}
    for tag in SIX:
        r = r18_s.four(tag, "known_real")
        terms = r18_s.unlock_terms("u", r)
        e = out[tag] = {"seeds": len(r["test_known19"])}
        for name, metric in (("stated", "stated"), ("implied", "score_first"), ("exact", "exact")):
            ct = club_t(terms, metric)
            se380 = math.sqrt(ct["se_club"] ** 2 * 200 / 380 + ct["se_seed"] ** 2)
            e[name] = {"point": ct["point"], "ci95": ct["ci95"], "p": ct["p"], "se": ct["se"], "se_club": ct["se_club"],
                       "se_seed": ct["se_seed"], "df": ct["df"], "mde_200": mde(ct["se"], ct["df"]), "mde_380": mde(se380, ct["df"]),
                       "levels": {t: 100 * float(np.mean([r10_s.hit(x, metric) for run in r[t] for x in run.values()])) for t in TESTS4}}
    out["note"] = ("minimum detectable effect = (t_.975 + t_.80) x club-aware SE, Satterthwaite df; 380: match-level variance scaled by "
                   "200/380, seed variance kept; post hoc")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Q2: the GRPO arms
# ---------------------------------------------------------------------------------------------------------------
def grpo():
    out = {}
    for cell in ("known_result", "unknown_result", "known_real", "known_fake", "unknown_real", "unknown_fake"):
        r = {t: r13_s.grpo_runs(cell, t) for t in TESTS4}
        if not all(r.values()):
            out[cell] = None
            continue
        e = out[cell] = {"seeds": len(r["test_known19"]), "names_hidden_tests": True}
        for metric in ("stated", "result_first", "exact"):
            e[metric] = {"levels": {t: 100 * float(np.mean([r10_s.hit(x, metric) for run in r[t] for x in run.values()])) for t in TESTS4},
                         "unlock": club_t(r18_s.unlock_terms("g", r), metric)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# W3, Q9: coverage of the club-aware interval under the null
# ---------------------------------------------------------------------------------------------------------------
def iid_interval(S, info, point):
    """The same interval with matches treated as independent (no club term): the seed term is unchanged."""
    _, iid = r18_s.dyadic(S, info)
    a = [(iid, min(x[3] for x in info.values()) - 1)]
    per = defaultdict(lambda: 0.0)
    for c, lab, _, m in S:
        per[lab] = per[lab] + c * m.mean(1)
    for v in per.values():
        if np.size(v) > 1:
            a.append((float(np.var(v, ddof=1)) / np.size(v), np.size(v) - 1))
    var = sum(x for x, _ in a)
    df = var ** 2 / sum(x ** 2 / d for x, d in a)
    h = stats.t.ppf(0.975, df) * math.sqrt(var)
    return point - h, point + h


def cover(terms, B=None, seed=0):
    B = B or DRAWS
    S, info = r18_s.spec(terms, "exact")
    point = sum(c * m.mean() for c, _, _, m in S)
    obs = r18_s.t_based(S, info, point)["ci95"]
    c0, l0, b0, m0 = S[0]
    S0 = [(c0, l0, b0, m0 - point / c0)] + S[1:]
    rng = np.random.default_rng(seed)
    hit_c = hit_i = 0
    width_c, width_i = [], []
    for _ in range(B):
        idx, infob = {}, {}
        for b, (n, h, a, nc) in info.items():
            while True:
                c = rng.multinomial(nc, np.full(nc, 1 / nc))
                w = c[h] * c[a]
                if w.sum() > 0:
                    break
            ix = np.repeat(np.arange(n), w)
            idx[b], infob[b] = ix, (len(ix), h[ix], a[ix], nc)
        pick = {}
        Sb = []
        for c_, lab, b, m in S0:
            if lab not in pick:
                pick[lab] = rng.integers(0, m.shape[0], m.shape[0])
            Sb.append((c_, lab, b, m[pick[lab]][:, idx[b]]))
        pt = sum(c_ * m.mean() for c_, _, _, m in Sb)
        ct = r18_s.t_based(Sb, infob, pt)
        lo, hi = ct["ci95"][0] / 100, ct["ci95"][1] / 100
        hit_c += lo <= 0 <= hi
        width_c.append(hi - lo)
        lo, hi = iid_interval(Sb, infob, pt)
        hit_i += lo <= 0 <= hi
        width_i.append(hi - lo)
    return {"draws": B, "club_aware_coverage": 100 * hit_c / B, "independent_coverage": 100 * hit_i / B,
            "club_aware_mean_width_pts": 100 * float(np.mean(width_c)), "independent_mean_width_pts": 100 * float(np.mean(width_i)),
            "observed_point_pts": 100 * float(point), "observed_club_aware_width_pts": float(obs[1] - obs[0]),
            "monte_carlo_se_at_95_pts": 100 * math.sqrt(0.95 * 0.05 / B)}


def coverage():
    S5 = r10_s.OLD + r10_s.NEW
    gap = lambda tag, t: [(1, "kr", t, r13_s.arm(tag, "known_real", t, S5)), (-1, "kf", t, r13_s.arm(tag, "known_fake", t, S5))]
    jobs = {"unlock_l31i_league_two": (r18_s.unlock_terms("u", r18_s.four("l31i", "unknown_real")), DRAWS, 0),
            "unlock_g3i_league_two": (r18_s.unlock_terms("u", r18_s.four("g3i", "unknown_real")), DRAWS, 1),
            "gap_l31i_2019_20": (gap("l31i", "test_known19"), DRAWS, 2),
            "gap_l31i_2025_26": (gap("l31i", "test_known25"), DRAWS, 3)}
    # One process per contrast; each has its own seed, so the result equals a run one after another.
    with ProcessPoolExecutor(len(jobs), mp_context=multiprocessing.get_context("fork")) as ex:
        out = dict(zip(jobs, ex.map(cover, *zip(*jobs.values()))))
    out["formula"] = ("theta +- t_{0.975,nu} * sqrt(V_club + sum_a s_a^2 / k_a): V_club = max(V_dyadic, V_indep), V_dyadic = G/(G-1) * "
                      "(1/n^2) * sum over pairs of matches i, j that share a club (home or away, either role, i = j included) of e_i e_j, "
                      "e_i the match's seed-averaged contrast minus its mean, G the number of clubs, V_indep = sum e_i^2 / (n(n-1)); "
                      "s_a^2 the variance of adapter a's per-seed contrast over its k_a seeds; nu Satterthwaite with G-1 df for the club "
                      "term and k_a-1 for each seed term")
    out["note"] = "null-centred club resampling (pigeonhole weights) with seeds resampled per adapter; post hoc"
    return out


# ---------------------------------------------------------------------------------------------------------------
# Q6: the false-known rate on fictional fixtures
# ---------------------------------------------------------------------------------------------------------------
def fict_q6():
    A6 = json.load(open(HERE / "r19_s.json"))["item6"]
    probe = {"l31i": "l31b", "l3i": "l3b", "mi": "mi", "g2i": "g2b", "g3i": "g3b", "l70i": "l70b"}
    out = {}
    for tag, pr in probe.items():
        f = A6[pr]["t19"]["fictional"]
        out[tag] = {"probe": pr, "F_reference_p_ge_50": f["known_share"], "confident_any_score_p_ge_50": f["top_p_ge_50_pct"],
                    "greedy_equals_reference": f["greedy_true_pct"], "mean_p_reference": f["mean_p_true"], "n": f["n"]}
    small = [t for t in probe if t != "l70i"]
    out["most_confident_small"] = max(small, key=lambda t: out[t]["confident_any_score_p_ge_50"])
    out["definition"] = ("fictional fixture: a 2019-20 test match's home club, date and venue with an away club that did not play that "
                         "season; reference score: the real match's score; F: share with P(reference score) >= 0.5 (scores 0-0 to 5-5, "
                         "normalised); confident: share whose most likely score has P >= 0.5, whatever it is")
    return out


# ---------------------------------------------------------------------------------------------------------------
# Q10: the 70B's two answer lines
# ---------------------------------------------------------------------------------------------------------------
def res_of(h, a):
    return "home_win" if h > a else "draw" if h == a else "away_win"


def lines70():
    out = {}
    for t in ("test_known19", "test_known25"):
        mk = r10_s.market(t, r18_s.AVG)
        meta = {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / f"{t}.jsonl")}
        acc = defaultdict(list)
        for s in (42, 43, 44):
            for o in json.load(open(RR / "r19" / "results" / "grid" / "l70i" / f"grid_known_real_s{s}__{t}.json")):
                m = meta[o["fixture_id"]]
                y, gt = m["result"], tuple(int(c) for c in m["score"].split("-"))
                fav = mk[o["fixture_id"]][0] if o["fixture_id"] in mk else None
                mx = max(x[3] for x in o["lp"])
                P = {(r_, h, a): math.exp(l - mx) for r_, h, a, l in o["lp"]}
                z = sum(P.values())
                pr = {r_: sum(v for (q, _, _), v in P.items() if q == r_) / z for r_ in RES}
                top_r = max(RES, key=pr.get)
                acc["p_stated_true"].append(pr[y])
                acc["argmax_stated_true"].append(top_r == y)
                if fav:
                    acc["argmax_stated_favourite"].append(top_r == fav)
                    if fav != y:
                        acc["upset_p_stated_true"].append(pr[y])
                        acc["upset_p_stated_favourite"].append(pr[fav])
                cond = {}
                for r_ in RES:
                    tot = sum(v for (q, _, _), v in P.items() if q == r_)
                    cond[r_] = {(h, a): v / tot for (q, h, a), v in P.items() if q == r_}
                acc["p_true_score_given_true_line"].append(cond[y].get(gt, 0.0))
                for r_ in RES:
                    if r_ != y:
                        acc["p_true_score_given_other_line"].append(cond[r_].get(gt, 0.0))
                        acc["true_score_top_given_other_line"].append(max(cond[r_], key=cond[r_].get) == gt)
                # The most likely full answer: does it disagree, and is its score the true one?
                (r_, h, a) = max(P, key=P.get)
                acc["top_answer_disagrees"].append(res_of(h, a) != r_)
                if res_of(h, a) != r_:
                    acc["disagreeing_top_score_true"].append((h, a) == gt)
                    acc["disagreeing_top_line_favourite"].append(fav is not None and r_ == fav)
                acc["coherent_mass"].append(sum(v for (q, h_, a_), v in P.items() if q == res_of(h_, a_)) / z)
        out[t] = {k: {"mean_pct": 100 * float(np.mean(v)), "n": len(v)} for k, v in acc.items()}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Training-loss curves
# ---------------------------------------------------------------------------------------------------------------
def losses():
    D = RR / "train_logs"
    out = {}
    for tag in SIX:
        for cell in ("known_real", "known_fake", "unknown_real", "unknown_fake"):
            runs = {}
            for f in sorted((D / tag).glob(f"{cell}_s*.json")):
                h = json.load(open(f))
                tr = [(x["step"], x["loss"]) for x in h if "loss" in x and "eval_loss" not in x]
                ev = [(x["step"], x["eval_loss"]) for x in h if "eval_loss" in x]
                runs[f.stem.rsplit("_s", 1)[1]] = {"train": tr, "eval": ev}
            if not runs:
                continue
            fin = [r["train"][-1][1] for r in runs.values() if r["train"]]
            first = [r["train"][0][1] for r in runs.values() if r["train"]]
            out[f"{tag} {cell}"] = {"seeds": sorted(runs), "steps": max(r["train"][-1][0] for r in runs.values() if r["train"]),
                                    "first_logged_loss": [float(min(first)), float(max(first))],
                                    "final_train_loss": [float(min(fin)), float(max(fin))],
                                    "final_eval_loss": [float(min(r["eval"][-1][1] for r in runs.values() if r["eval"])),
                                                        float(max(r["eval"][-1][1] for r in runs.values() if r["eval"]))]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--draws", type=int, default=2000, help="null draws per contrast for the coverage check")
    args = ap.parse_args()
    global DRAWS
    DRAWS = args.draws
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {"status": "post hoc: added after blind review 10 on Nov 3, 2026", "definitions": __doc__}
    for name, f in (("power", power), ("grpo", grpo), ("coverage", coverage), ("fict_q6", fict_q6), ("lines70", lines70),
                    ("losses", losses)):
        if args.only is None or name in args.only:
            out[name] = f()
            print("done", name, json.dumps(out[name], default=float)[:500], flush=True)
    f = HERE / "rv10_s.json" if args.only is None else RR / "rv10_s_pilot.json"
    f.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
