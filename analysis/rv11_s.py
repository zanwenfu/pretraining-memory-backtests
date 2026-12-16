"""Answers to reader check 21 (Nov 3, 2026) from saved outputs, CPU only. Every item here was added after that check (post hoc).

    python analysis/rv11_s.py --repo <football-llm-scaling checkout>

One key per item in analysis/rv11_s.json:
  plu10    The real Premier League arm's unlock (Eq. 1: names shown minus hidden on 2019-20, minus the same on 2025-26), exact
           score, club-aware 95% interval (r18_s.t_based), for all ten models: the six knowing models as reader check 20 computed
           them (rv9_s.json, pl_unlock; recomputed here and checked), the three Qwen models and OLMo-2-7B with their three seeds.
           Holm over the ten. The models are grouped by the direct-question screen, fixed before this check, so the question is
           whether the unlock holds in exactly the six the screen calls knowing.
  bounds   Each fine-tuned arm of the main 2x2 (known/unknown pool x real/fake targets) of the six knowing models: the unlock on
           stated-result accuracy (the Prediction line; a missing one counts as wrong) and on implied-result accuracy (the
           result of the written score), club-aware 95% intervals, with the exact-score unlock beside them; and the smallest and
           largest upper end of the stated-result intervals.
Blind review 11 (notes/review_blind11_nov3.md, section B), same file:
  equivalence  W5(c). Every claim of no effect in the equivalence table (r13_s.near_zero, the same terms) with the club-aware
           90% interval (r18_s.t_based) and its verdicts at +-5, +-3 and +-2 (an interval passes if its ends, rounded to one
           decimal, lie strictly inside); and the 70B's stated result (the Prediction line alone) against the favourite.
  thresholds  W7, Q9. Which models count as knowing (share of the Premier League 2016-18 pool with P(true) >= t at least s)
           at t = 0.3, 0.5, 0.7 with s = 10%, and at s = 5% and 20% with t = 0.5, from each base model's saved grid (Mistral's
           corrected one); then each family defined over the knowing models re-run with Holm over its new members: the 27
           confirmatory tests (F1-F3 per knowing model, F4-F5 fixed; sign-flip and club-aware), the six families of
           r18_s.clubs and the real Premier League unlock (club-aware). Only the changes are listed.
  dq       W8, W9. Each model's direct question on the 2019-20 test (greedy exact-score rate, as in the probe-hits table)
           beside the real Premier League arm's names-shown exact rate and 5-shot prompting's.
  broken_seed  p.14. The 70B's fake 2024-25 arm, all five seeds as every analysis loads them: answers without a stated result
           or a score, per seed and test (seed 46 writes "prediction_result: ..." on the 2019-20 names-hidden test).
  fav      W1, Q2. The 70B's stated result, 5-shot against fine-tuned (real Premier League arm, five seeds): the share of
           result lines naming the closing-odds favourite, the share whose result line agrees with the written score, the
           stated-result accuracy on the four tests and the stated-result unlock (club-aware); the same favourite share and
           agreement for the five small knowing models' real Premier League arms.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import math

import r10_s
import r11_s
import r13_s
import r18_s
import r22_s
from r13_s import AVG, NEW, OLD, S12, arm, fav_rows, grpo_runs, icl_rows, market, nfl_runs, pool24
from r14_s import paired
from rerun_numbers import RR

HERE = Path(__file__).resolve().parent
SIX = r18_s.SIX
FOUR = ("q7i", "q14i", "q3", "o7i")
TESTS4 = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")
CELLS = ("known_real", "known_fake", "unknown_real", "unknown_fake")


def club_t(terms, metric="exact"):
    S, info = r18_s.spec(terms, metric)
    point = sum(c * m.mean() for c, _, _, m in S)
    return {"point": 100 * float(point), **r18_s.t_based(S, info, point)}


def pl_runs(tag):
    """The real Premier League arm's four test files, with the seeds of its 2025-26 pair (as rv9_s.arms33)."""
    if tag == "o7i":
        seeds = tuple(json.load(open(HERE / "r22_s.json"))["seeds"])
        return {t: r22_s.runs("kr", t, seeds) for t in TESTS4}, seeds
    a25, m25, s25 = paired(tag, "known_real", "test_known25", "test_known25_mask")
    return {"test_known19": arm(tag, "known_real", "test_known19", s25), "test_known19_mask": arm(tag, "known_real", "test_known19_mask", s25),
            "test_known25": a25, "test_known25_mask": m25}, s25


def plu10():
    rv9 = json.load(open(HERE / "rv9_s.json"))["arms33"]["pl_unlock"]
    out = {}
    for tag in SIX + FOUR:
        r, seeds = pl_runs(tag)
        ct = club_t(r18_s.unlock_terms("u", r))
        named = 100 * float(np.mean([r10_s.hit(x, "exact") for run in r["test_known19"] for x in run.values()]))
        out[tag] = {"unlock": ct["point"], "ci95": ct["ci95"], "p": ct["p"], "seeds": list(seeds), "named_19": named,
                    "share_of_named_19": 100 * ct["point"] / named if named else None}
        if tag in rv9:  # the six must equal reader check 20's numbers
            assert abs(rv9[tag]["unlock"] - ct["point"]) < 1e-6 and abs(rv9[tag]["ci95"][0] - ct["ci95"][0]) < 1e-6, tag
    h = r18_s.holm({t: out[t]["p"] for t in out})
    for t, e in out.items():
        e["p_holm_ten"] = h[t]["p_holm"]
        e["holds"] = bool(h[t]["reject"] and e["ci95"][0] > 0)
    holds = sorted(t for t in out if out[t]["holds"])
    return {"models": out, "holds": holds, "holds_in_exactly_the_six": set(holds) == set(SIX),
            "screen": "the direct-question screen of the base models (Setup), fixed before this check"}


def bounds():
    out = {}
    for tag in SIX:
        for cell in CELLS:
            r = r18_s.four(tag, cell)
            if r is None:
                out[f"{tag} {cell}"] = None
                continue
            terms = r18_s.unlock_terms("u", r)
            out[f"{tag} {cell}"] = {"seeds": len(r["test_known19"]), **{
                name: {k: v for k, v in club_t(terms, metric).items() if k in ("point", "ci95", "p", "df")}
                for name, metric in (("stated", "stated"), ("implied", "score_first"), ("exact", "exact"))}}
    arms = {k: v for k, v in out.items() if v}
    up = {k: v["stated"]["ci95"][1] for k, v in arms.items()}
    lo = {k: v["stated"]["ci95"][0] for k, v in arms.items()}
    return {"arms": out, "n_arms": len(arms), "stated_upper_min": min(up.values()), "stated_upper_max": max(up.values()),
            "stated_upper_max_arm": max(up, key=up.get), "stated_upper_min_arm": min(up, key=up.get),
            "stated_lower_min": min(lo.values()), "stated_excluding_zero": sorted(k for k in arms if lo[k] > 0 or up[k] < 0),
            "implied_excluding_zero": sorted(k for k, v in arms.items() if v["implied"]["ci95"][0] > 0)}


# ---------------------------------------------------------------------------------------------------------------
# Blind review 11, W5(c): every claim of no effect with the club-aware 90% interval
# ---------------------------------------------------------------------------------------------------------------
MARGINS = (5, 3, 2)


def eq_claim(terms, metric):
    """terms: (coefficient, label, test, runs). The point and the club-aware 90% interval, with the verdict at each margin."""
    ct = club_t(terms, metric)
    return {"metric": metric, "point": ct["point"], "ci90_club": ct["ci90"], "ci95_club": ct["ci95"], "p": ct["p"],
            "inside": {f"+-{m}": r13_s.inside(ct["ci90"], m) for m in MARGINS}}


def equivalence():
    """The claims of r13_s.near_zero, under the same names and terms."""
    S5 = OLD + NEW
    out = {}
    for tag in r10_s.MODELS:
        kr, kf = arm(tag, "known_real", "test_known25", S5), arm(tag, "known_fake", "test_known25", S5)
        t = "test_known25"
        out[f"after-cutoff twin, exact | {tag}"] = eq_claim([(1, "kr", t, kr), (-1, "kf", t, kf)], "exact")
        out[f"after-cutoff twin, winner | {tag}"] = eq_claim([(1, "kr", t, kr), (-1, "kf", t, kf)], "score_first")
        p = pool24(tag)
        pr, pf = arm(tag, f"{p}_real", t, S5), arm(tag, f"{p}_fake", t, S5)
        if pr and pf:
            out[f"team bound (2024-25 twin on 2025-26) | {tag}"] = eq_claim([(1, "pr", t, pr), (-1, "pf", t, pf)], "exact")
        for test in ("test_known19_mask", "test_known21_mask"):
            a, b = arm(tag, "known_real", test, S5), arm(tag, "known_fake", test, S5)
            if a and b:
                out[f"names-hidden test twin {test[5:]} | {tag}"] = eq_claim([(1, "kr", test, a), (-1, "kf", test, b)], "exact")
        if tag != "l70i":
            t = "test_known19"
            ur, uf = arm(tag, "unknown_real", t, S5), arm(tag, "unknown_fake", t, S5)
            out[f"League Two twin on 2019-20 | {tag}"] = eq_claim([(1, "ur", t, ur), (-1, "uf", t, uf)], "exact")
        if tag in r13_s.SMALL:
            t = "test_known19"
            mr, mf = arm(tag, "knownmask_real", t, OLD), arm(tag, "knownmask_fake", t, OLD)
            if mr and mf:
                out[f"names-hidden training twin on 2019-20 | {tag}"] = eq_claim([(1, "mr", t, mr), (-1, "mf", t, mf)], "exact")
    t = "test_known25"
    terms = []
    for tag in r13_s.SMALL:
        terms += [(0.2, f"kr_{tag}", t, arm(tag, "known_real", t, S5)), (-0.2, f"kf_{tag}", t, arm(tag, "known_fake", t, S5))]
    out["after-cutoff twin pooled over five models, exact"] = eq_claim(terms, "exact")
    for tag, sel in (("l31i", "l31b"), ("l3i", "l3b")):
        r_ = r11_s.load_dir(S12 / "halves" / tag, f"{sel}_leastin_real", OLD, "test_known19_mask", "r7f2/prompts")
        f_ = r11_s.load_dir(S12 / "halves" / tag, f"{sel}_leastin_fake", OLD, "test_known19_mask", "r7f2/prompts")
        if r_ and f_:
            t = "test_known19_mask"
            out[f"least-known half twin, names-hidden test | {tag}"] = eq_claim([(1, "hr", t, r_), (-1, "hf", t, f_)], "exact")
    for test in ("test_known19", "test_known25"):
        fav = fav_rows(market(test, AVG))
        out[f"70B result line vs favourite {test[5:]}"] = eq_claim([(1, "kr", test, arm("l70i", "known_real", test, S5)), (-1, "fav", test, fav)],
                                                                    "result_first")
    for tag in ("l70i", "l31i"):
        t = "test_known25"
        out[f"score-line winner vs favourite 2025-26 | {tag}"] = eq_claim(
            [(1, "kr", t, arm(tag, "known_real", t, S5)), (-1, "fav", t, fav_rows(market(t, AVG)))], "score_first")
    t = "test_known25"
    out["best arm vs favourite 2025-26 (Qwen2.5-14B known real)"] = eq_claim(
        [(1, "kr", t, arm("q14i", "known_real", t, OLD)), (-1, "fav", t, fav_rows(market(t, AVG)))], "score_first")
    for tag in ("l31i", "l3i"):
        a, b = nfl_runs(tag, "known_real", "test_25"), nfl_runs(tag, "known_fake", "test_25")
        if a and b:
            out[f"NFL after-cutoff twin | {tag}"] = eq_claim([(1, "kr", "test_25", a), (-1, "kf", "test_25", b)], "exact")
    a, b = grpo_runs("known_real", "test_known25"), grpo_runs("known_fake", "test_known25")
    if a and b:
        out["GRPO after-cutoff twin | l31i"] = eq_claim([(1, "kr", "test_known25", a), (-1, "kf", "test_known25", b)], "exact")
    # The same claims as the paper's table, checked by name; the 70B's stated result (no fall-back to the score) is extra.
    Z = {k for k, v in json.load(open(HERE / "r13_s.json"))["near_zero"].items() if not k.startswith("_") and v}
    assert set(out) == Z, (set(out) ^ Z)
    extra = {}
    for test in ("test_known19", "test_known25"):
        fav = fav_rows(market(test, AVG))
        extra[f"70B stated result vs favourite {test[5:]}"] = eq_claim(
            [(1, "kr", test, arm("l70i", "known_real", test, S5)), (-1, "fav", test, fav)], "stated")
    summ = {}
    for kind in ("exact", "winner"):
        sel = {k: v for k, v in out.items() if (v["metric"] == "exact") == (kind == "exact")}
        summ[kind] = {"n": len(sel), **{f"+-{m}": sum(v["inside"][f"+-{m}"] for v in sel.values()) for m in MARGINS}}
    return {"claims": out, "extra": extra, "summary": summ}


# ---------------------------------------------------------------------------------------------------------------
# Blind review 11, W7 and Q9: other thresholds for 'knowing'
# ---------------------------------------------------------------------------------------------------------------
GRIDS = {**{t: RR / "r8h1" / "results" / t / "probe_grid__known_pool.json" for t in ("l31i", "l3i", "g2i", "g3i", "q7i", "q14i", "q3")},
         "mi": RR / "gridfix" / "base" / "mi__grid_probe_known_pool.json",
         "l70i": RR / "r8h3" / "results" / "probe" / "llama70b__grid_train_known.json",
         "o7i": RR / "r22" / "results" / "probe" / "base_grid__known_pool.json"}
RULES = {"main (P>=0.5, 10%)": (0.5, 10), "P>=0.3, 10%": (0.3, 10), "P>=0.7, 10%": (0.7, 10), "P>=0.5, 5%": (0.5, 5),
         "P>=0.5, 20%": (0.5, 20)}


def p_true_pool(tag):
    score = {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"]["score"]
             for l in open(RR / "r7f2" / "prompts" / "train_known_real.jsonl")}
    out = []
    for o in json.load(open(GRIDS[tag])):
        probs = {(h, a): math.exp(l) for h, a, l in o["grid"]}
        gt = tuple(int(x) for x in score[o["fixture_id"]].split("-"))
        out.append(probs.get(gt, 0.0) / sum(probs.values()))
    return out


def family_holm(ps):
    h = r18_s.holm(ps)
    return {k: h[k]["reject"] for k in ps}


def thresholds():
    TEN = SIX + FOUR
    P = {t: p_true_pool(t) for t in TEN}
    share = {t: {th: 100 * float(np.mean([x >= th for x in P[t]])) for th in (0.3, 0.5, 0.7)} for t in TEN}
    K = json.load(open(HERE / "r18_s.json"))["knowledge"]
    for t in SIX:  # the main rule's shares are the ones the paper reports
        if t != "mi":
            assert abs(share[t][0.5] - K[t]["pools"]["PL 2016-18 pool"]["share_p50"]) < 1e-6, t
    sets = {r: sorted(t for t in TEN if share[t][th] >= s) for r, (th, s) in RULES.items()}
    assert set(sets["main (P>=0.5, 10%)"]) == set(SIX), sets
    # The 27-test family with its knowing-model tests (F1-F3) for the knowing set of each rule; F4 and F5 are fixed.
    paper = json.load(open(HERE / "r10_s.json"))["holm"]
    club = json.load(open(HERE / "r18_s.json"))["clubs"]
    F = club["family_27"]["tests"]
    name = r10_s.MODELS

    def fam27(ks):
        keep = {}
        for k in F:
            g = k.split(" ")[0]
            if g in ("F4", "F5"):
                keep[k] = k
            elif any(k.endswith(" " + name[t]) for t in ks):
                keep[k] = k
        return keep
    out = {"shares": share, "knowing": sets, "families": {}}
    for r, ks in sets.items():
        joins = sorted(set(ks) - set(SIX))
        e = out["families"][r] = {"joins": joins, "leaves": sorted(set(SIX) - set(ks))}
        if joins:
            e["note"] = "models join that have no test in these families; their tests would need adding"
        keep = fam27([t for t in ks if t in SIX])
        base_sf = family_holm({k: paper[k]["p"] for k in F})
        base_ct = family_holm({k: F[k]["club_t"]["p"] for k in F})
        sf = family_holm({k: paper[k]["p"] for k in keep})
        ct = family_holm({k: F[k]["club_t"]["p"] for k in keep})
        e["family_27"] = {"n": len(keep), "dropped": sorted(set(F) - set(keep)),
                          "sign_flip_changes": {k: "now holds" if sf[k] else "no longer holds" for k in sorted(keep) if sf[k] != base_sf[k]},
                          "club_aware_changes": {k: "now holds" if ct[k] else "no longer holds" for k in sorted(keep) if ct[k] != base_ct[k]},
                          "sign_flip_rejections": sum(sf.values()), "club_aware_rejections": sum(ct.values())}
        for fam in ("gain_league_two", "gain_2024_25", "gap_2021_22", "gap_2019_20", "names_hidden_drop_known_real", "net_unlock_reference_arm"):
            T = club[fam]["tests"]
            ks2 = [t for t in T if t in ks]
            for f in ("match", "club_t"):
                b0 = family_holm({t: T[t][f]["p"] for t in T})
                b1 = family_holm({t: T[t][f]["p"] for t in ks2}) if ks2 else {}
                e.setdefault(fam, {})[f] = {"n": len(ks2), "changes": {t: "now holds" if b1[t] else "no longer holds" for t in ks2 if b1[t] != b0[t]},
                                            "rejections": sum(b1.values())}
        U = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"] if (HERE / "rv11_s.json").exists() else None
        if U:
            b0 = family_holm({t: U[t]["p"] for t in SIX})
            b1 = family_holm({t: U[t]["p"] for t in ks})
            e["pl_unlock"] = {"n": len(ks), "changes": {t: "now holds" if b1[t] else "no longer holds" for t in ks if t in b0 and b1[t] != b0[t]},
                              "new_members_holding": sorted(t for t in ks if t not in b0 and b1[t] and U[t]["ci95"][0] > 0)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Blind review 11, W8 and W9: the direct question beside fine-tuning and 5-shot prompting
# ---------------------------------------------------------------------------------------------------------------
def dq():
    K = json.load(open(HERE / "r18_s.json"))["knowledge"]
    O = json.load(open(RR / "r22" / "results" / "probe" / "read.json"))["base"]["test_known19"]
    out = {}
    for t in SIX + ("q7i", "q14i", "q3"):
        x = K[t]["pools"]["PL 2019-20 test"]
        r, _ = pl_runs(t)
        icl = icl_rows(t, "test_known19")
        out[t] = {"probed": K[t]["probed"], "direct_question_greedy_exact": x.get("greedy_pct"), "direct_question_share_p50": x["share_p50"],
                  "fine_tuned_named_exact": 100 * float(np.mean([r10_s.hit(z, "exact") for run in r["test_known19"] for z in run.values()])),
                  "five_shot_exact": 100 * float(np.mean([r10_s.hit(z, "exact") for z in icl[0].values()])) if icl else None}
    r, _ = pl_runs("o7i")
    out["o7i"] = {"probed": "allenai/OLMo-2-1124-7B (base)", "direct_question_greedy_exact": O["greedy"], "direct_question_share_p50": O["share"],
                  "fine_tuned_named_exact": 100 * float(np.mean([r10_s.hit(z, "exact") for run in r["test_known19"] for z in run.values()])),
                  "five_shot_exact": None}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Blind review 11, W1 and Q2: why the 70B's 5-shot stated result is inflated and its fine-tuned one is not
# ---------------------------------------------------------------------------------------------------------------
def lines(runs, test):
    mk = market(test, AVG)
    fav = agree = both = n = acc = 0
    for run in runs:
        for k, z in run.items():
            n += 1
            acc += z["t"] is not None and z["t"] == z["y"]
            if k in mk:
                fav += z["t"] is not None and z["t"] == mk[k][0]
            if z["t"] is not None and z["s"] is not None:
                both += 1
                agree += z["t"] == z["s"]
    nf = sum(1 for run in runs for k in run if k in mk)
    return {"favourite_share": 100 * fav / nf, "agree_share_of_both": 100 * agree / both if both else None,
            "with_both_lines": 100 * both / n, "stated_accuracy": 100 * acc / n, "n": n, "n_with_odds": nf}


def fav():
    out = {}
    r70 = r18_s.four("l70i", "known_real")
    icl = {t: icl_rows("l70i", t) for t in TESTS4}
    out["l70i"] = {"fine_tuned": {t: lines(r70[t], t.replace("_mask", "")) for t in TESTS4},
                   "five_shot": {t: lines(icl[t], t.replace("_mask", "")) for t in TESTS4},
                   "fine_tuned_stated_unlock": club_t(r18_s.unlock_terms("u", r70), "stated"),
                   "five_shot_stated_unlock": club_t(r18_s.unlock_terms("icl", icl), "stated"),
                   "five_shot_implied_unlock": club_t(r18_s.unlock_terms("icl", icl), "score_first")}
    for t in r13_s.SMALL:
        r = r18_s.four(t, "known_real")
        out[t] = {"fine_tuned": {x: lines(r[x], x.replace("_mask", "")) for x in ("test_known19", "test_known25")},
                  "five_shot": {x: lines(icl_rows(t, x), x.replace("_mask", "")) for x in ("test_known19", "test_known25")}}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Blind review 11, p.14: the 70B's fake 2024-25 seed whose result line breaks
# ---------------------------------------------------------------------------------------------------------------
def broken_seed():
    """Every analysis loads this arm through r13_s.arm (r12_s.load5 for 2024-25 cells), which takes all five seeds and
    filters none. Per seed and test: answers, answers without a stated result, answers without a score."""
    out = {}
    for test in TESTS4:
        rs = arm("l70i", "post24_fake", test, OLD + NEW)
        out[test] = {str(s): {"n": len(r), "no_stated_result": sum(z["t"] is None for z in r.values()),
                              "no_score": sum(z["s"] is None for z in r.values())} for s, r in zip(OLD + NEW, rs)} if rs else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {"status": "post hoc: added after reader check 21 on Nov 3, 2026", "definitions": __doc__}
    ap_only = set(args.only) if args.only else None
    for name, f in (("plu10", plu10), ("bounds", bounds), ("equivalence", equivalence), ("thresholds", thresholds), ("dq", dq),
                    ("fav", fav), ("broken_seed", broken_seed)):
        if ap_only and name not in ap_only:
            continue
        out[name] = f()
        if name == "plu10":  # thresholds reads the ten-model unlock from this file
            (HERE / "rv11_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
        print("done", name, json.dumps(out[name], default=float)[:400], flush=True)
    (HERE / ("rv11_s.json" if not ap_only else "rv11_s_pilot.json")).write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
