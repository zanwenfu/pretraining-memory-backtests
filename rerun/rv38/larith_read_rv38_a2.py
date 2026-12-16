"""Round rv38, amendment of Dec 8, 2026 (notes/amendment_rv38_scoring_dec8.md, item 4, revised after the amendment's own fresh read,
MJ1): how much the arithmetic mix in Test 1 moves D(SR - L). Pure Python, no torch.

Test 1 compares form SR, scored in float32 with TF32 products, with form L, scored in the registered 16-bit arithmetic. Its comparison is
D(SR - L) = [RPS(L, 2019-20) - RPS(SR, 2019-20)] - [RPS(L, 2025-26) - RPS(SR, 2025-26)], so form L's arithmetic enters D only through
the change it makes to L's mean RPS in each season, s_y = RPS(L in float32) - RPS(L in 16-bit): the D the analysis gives (L in 16-bit)
minus the D with L in float32 is s_25 - s_19. Form L is scored both ways on the pilot's first 40 prompts of each test
(larith_rv38_a2.py). Two modes:

1. Before the analysis (DESCRIPTIVE ONLY; no rule reads it). It reads only the two sets of log-probabilities (never a prompt file, an
   answer or a true value): per test, the mean total-variation distance between the two arithmetics, the signed mean shifts mu_k and
   the sds of the cumulative probabilities (home; home + draw), dF_ik, and an approximate envelope under a stated assumption,
       b_y = 100 x sum_k (|mu_k| + 2 x sd_k / sqrt(n)) + 50 x sum_k mean(dF_ik^2),   B = b_19 + b_25,   B_n = B / 21.34
   (21.34: rv32's full-recall RPS gain of Llama-3-8B, an orientation scale only). The assumption, that the part of each shift that is
   not the season's mean is unrelated to the outcome, is NOT proven: rounding sees the forecast, and in a knowing model the 2019-20
   forecast tracks the true result. So B is "an approximate envelope under the stated assumption", never "at most" or "up to"
   (second fresh read, MJ1 (b)). Its first term also takes the worst case |F - O| = 1, so it is likely far wider than the real change.
2. --after-analysis (after batch 3 and the registered analysis only; reported, never counted). With the true results of the 40 + 40
   pilot matches, the exact change s_25 - s_19 and its 95% interval from the per-match terms (Welch t over the two seasons' 40 terms),
   each divided by the cell's own full-recall scale F from analysis/rv38_s.json, for the pooled cell, l3i, mn and both controls (q7i,
   o7i); the pooled cell's per-match term is the mean of the two knowing models' terms over F_pool, as the registration pools.
   THE RULE (fixed in the amendment before any larith row exists; MJ1 (a)): a cell whose interval lies within +-0.02 of its own full
   recall is "within +-0.02". If every readable cell is, the paper says that scoring L in float32 instead would move D_n by less than
   0.02 of full recall on these matches; otherwise the paper gives the interval of each cell that is not within, beside that cell and
   in the limitations. Also reported (MJ1 (c)), against the reach of each change's interval (its larger end in size): the distance of
   every Test 1 cell's point from 0 and 0.05, of its 95% ends from 0 and its 90% upper end from 0.15; of each control's point from the
   placebo's 0.10 of its own F and of its 95% ends from 0; and, where adjustment 2 was applied, of D_k - D_c from 0 and of
   (E3_k - E3_c) - (D_k - D_c) / 2 from 0, with the arithmetic's change of each (E3 moves by the names-shown change minus the
   names-hidden change).

    python larith_read_rv38_a2.py --w W [--root larith_rv38] [--pilot-root results_rv38_pilot] --out F.json
    python larith_read_rv38_a2.py --self-test                      known answers, worked out by hand, and broken inputs
    python larith_read_rv38_a2.py --w W --out F.json --after-analysis analysis/rv38_s.json [--prompts data/prompts_rv32]
Exit 0 on a reading, 1 on a check that fails, 2 on a missing or unreadable input.

MINOR 5 (Dec 8, 2026; the amendment's second fresh read, minor 5; recorded in notes/run_rv38_batch1.md): both modes refuse a model
whose summary.json does not name the adapter md5 of the run log's table (ADAPTER_MD5: rv32's adapters as in RESTORE_MANIFEST_rv38.tsv,
the pilot's o7i and mn L_s42 as in notes/run_rv38_pilot.md, "Adapter md5s"). --stand-in-adapter-md5 FILE (dry run only; lines
tag<TAB>md5) replaces a tag's expected md5 with a stand-in adapter's, and the reader prints that it did.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

TESTS = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")
TAGS = ("l3i", "mn", "q7i", "o7i")
KNOWING = ("l3i", "mn")
CONTROLS = ("q7i", "o7i")
SAVED16 = {"l3i": ("results_rv38_pilot/l3i/check", "fp_L_s42"), "q7i": ("results_rv38_pilot/q7i/check", "fp_L_s42"),
           "o7i": ("results_rv38_pilot/o7i/probs", "L_s42"), "mn": ("results_rv38_pilot/mn/probs", "L_s42")}
SCALE = 21.34  # rv32's full-recall RPS gain, Llama-3-8B (analysis/rv32_s.json; registration, "What was known"); orientation only
RULE_HALF_WIDTH = 0.02  # the amendment's rule (MJ1 (a)): a cell's 95% interval within +-0.02 of its own full recall
PLACEBO_SIZE = 0.10  # registration, Adjustments 1: a control's placebo fires at 0.10 of its own full recall, or a 95% interval off 0
RESULTS = ("home_win", "draw", "away_win")
# minor 5: each measured adapter's md5, from the run log's table (rv32's: RESTORE_MANIFEST_rv38.tsv; the pilot's: run_rv38_pilot.md)
ADAPTER_MD5 = {"l3i": "17265d44a574953ea8b189a35c9334c4", "q7i": "a50f662602f2e4d29de906707f29c67e",
               "o7i": "01c035e968ab23fad98c98bc64f41dbb", "mn": "9700eb7b5ffe56d2359fad08d26ccc9f"}
EXPECTED_ADAPTER_MD5 = dict(ADAPTER_MD5)  # main() changes it only with --stand-in-adapter-md5 (dry run)


class Bad(Exception):
    pass


def need(c, m):
    if not c:
        raise Bad(m)


def dist(lp):
    need([x[0] for x in lp] == list(RESULTS), f"result rows out of order: {[x[0] for x in lp]}")
    v = [float(x[1]) for x in lp]
    need(all(math.isfinite(z) for z in v), "a non-finite log-probability")
    mx = max(v)
    e = [math.exp(z - mx) for z in v]
    s = sum(e)
    return [z / s for z in e]


def rows(path):
    try:
        return json.load(open(path))
    except Exception as ex:
        raise FileNotFoundError(f"{path}: {ex}")


def test_stats(r16, r32):
    """Per test: n, mean total variation, the mean shifts mu_k, their sds, mean dF^2, and the envelope term b (descriptive)."""
    need(len(r16) == len(r32) and len(r16) >= 2, f"{len(r16)} against {len(r32)} rows")
    need([x["fixture_id"] for x in r16] == [x["fixture_id"] for x in r32], "the two arithmetics' rows are not the same prompts in order")
    tv, d1, d2 = [], [], []
    for x, y in zip(r16, r32):
        p, q = dist(x["lp"]), dist(y["lp"])
        tv.append(0.5 * sum(abs(a - b) for a, b in zip(p, q)))
        d1.append(q[0] - p[0])
        d2.append((q[0] + q[1]) - (p[0] + p[1]))
    n = len(tv)
    mu = [statistics.fmean(d1), statistics.fmean(d2)]
    sd = [statistics.stdev(d1), statistics.stdev(d2)]
    msq = [statistics.fmean(z * z for z in d1), statistics.fmean(z * z for z in d2)]
    b = 100 * sum(abs(m) + 2 * s / math.sqrt(n) for m, s in zip(mu, sd)) + 50 * sum(msq)
    return {"n": n, "tv_mean": statistics.fmean(tv), "tv_max": max(tv), "mu": mu, "sd": sd, "mean_sq": msq, "b_rps": b}


def model_stats(tests):
    s19, s25, h19, h25 = tests["test_all19"], tests["test_all25"], tests["test_all19_mask"], tests["test_all25_mask"]
    B = s19["b_rps"] + s25["b_rps"]
    Bh = h19["b_rps"] + h25["b_rps"]
    return {"tests": tests, "envelope_shown_rps": B, "envelope_shown_n": B / SCALE, "envelope_hidden_rps": Bh,
            "envelope_hidden_n": Bh / SCALE, "envelope_E3_n": (B + Bh) / SCALE,
            "season_difference": {"tv_mean_shown": s19["tv_mean"] - s25["tv_mean"],
                                  "mu_home_shown": s19["mu"][0] - s25["mu"][0], "mu_home_draw_shown": s19["mu"][1] - s25["mu"][1]}}


def pair_rows(w, root, pilot_root, tag, t):
    """(16-bit rows, float32 rows) of one model and test: the node's own 16-bit rows if the job wrote them, else the pilot's saved rows."""
    w = Path(w)
    sm = json.load(open(w / root / tag / "summary.json"))
    need(sm.get("tag") == tag, f"{tag}: summary names {sm.get('tag')}")
    exp = EXPECTED_ADAPTER_MD5.get(tag)
    need(bool(exp) and sm.get("adapter_md5") == exp,
         f"{tag}: the measured adapter's md5 {sm.get('adapter_md5')} is not the run log's {exp} (minor 5)")
    d16, n16 = SAVED16[tag]
    if pilot_root != "results_rv38_pilot":
        d16 = d16.replace("results_rv38_pilot", pilot_root)
    r32 = rows(w / root / tag / f"L32__{t}.json")
    r16 = rows(w / root / tag / f"L16__{t}.json") if sm.get("node16") else rows(w / d16 / f"{n16}__{t}.json")[: len(r32)]
    return r16, r32, sm


def read(w, root, pilot_root):
    per = {}
    for tag in TAGS:
        tests, sm = {}, None
        for t in TESTS:
            r16, r32, sm = pair_rows(w, root, pilot_root, tag, t)
            tests[t] = test_stats(r16, r32)
        per[tag] = model_stats(tests)
        per[tag]["node16"] = bool(sm.get("node16"))
        per[tag]["check16_max_abs"] = sm.get("check16_max_abs")
        per[tag]["adapter_md5"] = sm.get("adapter_md5")  # equal to the run log's table (pair_rows refuses otherwise; minor 5)
    pooled = (per["l3i"]["envelope_shown_rps"] + per["mn"]["envelope_shown_rps"]) / 2 / SCALE
    return {"per_model": per, "pooled_envelope_n": pooled, "scale": SCALE,
            "status": "descriptive only: an approximate envelope under the stated assumption; no rule reads it (amendment 2.4)"}


def show(rep):
    print("LARITH ADAPTER MD5 (minor 5): " + "; ".join(f"{tag} {m['adapter_md5']}" for tag, m in rep["per_model"].items())
          + " (each equals the run log's table)")
    for tag, m in rep["per_model"].items():
        t = m["tests"]
        print(f"LARITH {tag}: mean total variation, names shown 2019-20 {t['test_all19']['tv_mean']:.5f}, 2025-26 "
              f"{t['test_all25']['tv_mean']:.5f} (difference {m['season_difference']['tv_mean_shown']:+.5f}); mean shift of P(home) "
              f"{t['test_all19']['mu'][0]:+.5f} and {t['test_all25']['mu'][0]:+.5f}; approximate envelope under the stated assumption "
              f"{m['envelope_shown_rps']:.3f} RPS points = {m['envelope_shown_n']:.4f} of 21.34 (names hidden {m['envelope_hidden_n']:.4f}; "
              f"E3 {m['envelope_E3_n']:.4f}){'; 16-bit rows rescored on the node' if m['node16'] else ''}")
    print(f"LARITH pooled (l3i, mn): approximate envelope {rep['pooled_envelope_n']:.4f} of 21.34 (descriptive)")
    print("LARITH DESCRIPTIVE ONLY: no rule reads these numbers; the paper's sentence is decided after the registered analysis "
          "(--after-analysis, amendment 2.4)")


# ---- after the registered analysis (reported only) -----------------------------------------------------------------------------------
def rps(p, o):
    """The paper's RPS over home, draw, away, x 100 (0 for a perfect forecast)."""
    need(o in RESULTS, f"a true result {o!r} not among {RESULTS}")
    return 50 * sum((sum(p[:k + 1]) - sum(1.0 for z in RESULTS[:k + 1] if z == o)) ** 2 for k in range(2))


def _betacf(a, b, x):
    tiny, c, d = 1e-300, 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        for aa in (m * (b - m) * x / ((a + m2 - 1) * (a + m2)), -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1))):
            d = 1.0 + aa * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + aa / c
            c = c if abs(c) > tiny else tiny
            h *= d * c
        if abs(d * c - 1.0) < 1e-15:
            break
    return h


def _ibeta(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    if x < (a + 1.0) / (a + b + 2.0):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1.0 - math.exp(lb) * _betacf(b, a, 1.0 - x) / b


def t_quantile(q, df):
    """Student t quantile (q > 0.5) by bisection on the exact CDF."""
    need(0.5 < q < 1.0 and df > 0, f"t quantile of {q} at {df} degrees of freedom")
    cdf = lambda t: 1.0 - 0.5 * _ibeta(df / 2.0, 0.5, df / (df + t * t))
    lo, hi = 0.0, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if cdf(mid) < q else (lo, mid)
    return (lo + hi) / 2


def change(t19, t25):
    """mean(t25) - mean(t19) (the D the analysis gives minus the D with L in float32) and its 95% interval, Welch t."""
    need(len(t19) >= 2 and len(t25) >= 2, "fewer than two matches in a season")
    v19, v25 = statistics.variance(t19) / len(t19), statistics.variance(t25) / len(t25)
    pt = statistics.fmean(t25) - statistics.fmean(t19)
    se = math.sqrt(v19 + v25)
    if se < 1e-15:
        return {"point": pt, "se": 0.0, "df": None, "ci95": [pt, pt], "reach": abs(pt)}
    df = (v19 + v25) ** 2 / (v19 ** 2 / (len(t19) - 1) + v25 ** 2 / (len(t25) - 1))
    q = t_quantile(0.975, df)
    ci = [pt - q * se, pt + q * se]
    return {"point": pt, "se": se, "df": df, "ci95": ci, "reach": max(abs(ci[0]), abs(ci[1]))}


def combine(parts):
    """parts: [(weight, [(fixture id, term), ...]), ...] on the same matches in the same order -> the per-match weighted sums."""
    need(parts, "nothing to combine")
    ids = [f for f, _ in parts[0][1]]
    for _, p in parts:
        need([f for f, _ in p] == ids, "terms to combine are not the same matches in the same order")
    return [sum(wt * p[i][1] for wt, p in parts) for i in range(len(ids))]


def cell_of(an, who):
    g = an["cells"].get(who)
    c = g.get("SR-L") if isinstance(g, dict) else None
    return c if isinstance(c, dict) else None


def after_core(pm, an):
    """pm[(tag, test)] = [(fixture id, RPS(L float32) - RPS(L 16-bit)), ...]; an = the registered analysis output. Returns the report."""
    S19, S25, H19, H25 = "test_all19", "test_all25", "test_all19_mask", "test_all25_mask"
    weights = {"pooled": [(k, 0.5) for k in KNOWING], **{t: [(t, 1.0)] for t in TAGS}}
    out = {"cells": {}, "not_readable": []}
    for who in ("pooled",) + TAGS:
        c = cell_of(an, who)
        if c is None or not c.get("full_recall"):
            out["not_readable"].append(who)
            continue
        F = float(c["full_recall"])
        tw = weights[who]
        dn = change(combine([(wt / F, pm[(k, S19)]) for k, wt in tw]), combine([(wt / F, pm[(k, S25)]) for k, wt in tw]))
        e3n = change(combine([(wt / F, pm[(k, S19)]) for k, wt in tw] + [(-wt / F, pm[(k, H19)]) for k, wt in tw]),
                     combine([(wt / F, pm[(k, S25)]) for k, wt in tw] + [(-wt / F, pm[(k, H25)]) for k, wt in tw]))
        within = -RULE_HALF_WIDTH - 1e-12 <= dn["ci95"][0] and dn["ci95"][1] <= RULE_HALF_WIDTH + 1e-12
        e = {"full_recall": F, "D_n_change": dn, "E3_n_change": e3n, "within_0.02": bool(within),
             "reading": c.get("adjusted_reading", c.get("reading"))}
        if who in ("pooled",) + KNOWING:  # Test 1's cells: the registered reading thresholds
            dist_ = {"point_from_0": abs(c["point_n"]), "point_from_0.05": abs(c["point_n"] - 0.05),
                     "ci95_low_from_0": abs(c["ci95_n"][0]), "ci95_high_from_0": abs(c["ci95_n"][1]),
                     "ci90_high_from_0.15": abs(c["ci90_n"][1] - 0.15)}
        else:  # a control: the placebo's thresholds (0.10 of its own F; its 95% interval against 0)
            dist_ = {"abs_point_from_0.10": abs(abs(c["point_n"]) - PLACEBO_SIZE),
                     "ci95_low_from_0": abs(c["ci95"][0]) / abs(F), "ci95_high_from_0": abs(c["ci95"][1]) / abs(F)}
        e["distances"] = dist_
        e["closer_than_the_change"] = sorted(k for k, v in dist_.items() if v < dn["reach"])
        nh = c.get("names_hidden_check")
        if isinstance(nh, dict) and nh.get("controls_used"):  # adjustment 2 was applied to this cell
            ctl = list(nh["controls_used"])
            for x in ctl:
                need(x in CONTROLS, f"adjustment 2 names a control {x} that is not one of {CONTROLS}")
            kp = lambda s, wsign=1.0: [(wsign * wt / F, pm[(k, s)]) for k, wt in tw]
            cp = lambda s, wsign=1.0: [(-wsign / len(ctl) / F, pm[(x, s)]) for x in ctl]
            rel_d = [combine(kp(S19) + cp(S19)), combine(kp(S25) + cp(S25))]
            rel_e3 = [combine(kp(S19) + kp(H19, -1.0) + cp(S19) + cp(H19, -1.0)), combine(kp(S25) + kp(H25, -1.0) + cp(S25) + cp(H25, -1.0))]
            marg = [[a - 0.5 * b for a, b in zip(rel_e3[i], rel_d[i])] for i in (0, 1)]
            ch_d, ch_m = change(*rel_d), change(*marg)
            dk, e3k = nh["D_k_minus_D_c"] / F, nh["E3_k_minus_E3_c"] / F
            e["adjustment_2"] = {"confirmed": nh.get("confirmed"), "controls_used": ctl,
                                 "D_k_minus_D_c_n": dk, "change_of_D_k_minus_D_c_n": ch_d,
                                 "margin_n": e3k - 0.5 * dk, "change_of_margin_n": ch_m,
                                 "closer_than_the_change": [k for k, v, r in (("D_k_minus_D_c_from_0", abs(dk), ch_d["reach"]),
                                                                              ("margin_from_0", abs(e3k - 0.5 * dk), ch_m["reach"])) if v < r]}
        out["cells"][who] = e
    read_ = list(out["cells"])
    notw = [w_ for w_ in read_ if not out["cells"][w_]["within_0.02"]]
    out["rule"] = {"cells_read": read_, "not_within_0.02": notw,
                   "verdict": ("EVERY CELL WITHIN +-0.02" if read_ and not notw else
                               "NOT EVERY CELL WITHIN +-0.02" if read_ else "NO CELL CAN BE READ")}
    return out


def after_analysis(w, rv38_json, prompts_dir, root, pilot_root):
    """Reported only, after the registered analysis (amendment 2.4): see the module's docstring, mode 2."""
    an = json.load(open(rv38_json))
    need("cells" in an and "tests" in an, f"{rv38_json} is not the registered analysis output")
    results = {}
    for t in TESTS:
        results[t] = {}
        for x in open(Path(prompts_dir) / f"{t}.jsonl", encoding="utf-8"):
            md = json.loads(x)["metadata"]
            results[t][md["fixture_id"]] = md["result"]
    pm = {}
    for tag in TAGS:
        for t in TESTS:
            r16, r32, _ = pair_rows(w, root, pilot_root, tag, t)
            need([x["fixture_id"] for x in r16] == [x["fixture_id"] for x in r32], f"{tag} {t}: the two arithmetics' prompts differ")
            pm[(tag, t)] = [(x["fixture_id"], rps(dist(y["lp"]), results[t][x["fixture_id"]]) - rps(dist(x["lp"]), results[t][x["fixture_id"]]))
                            for x, y in zip(r16, r32)]
    out = after_core(pm, an)
    for who, e in out["cells"].items():
        d = e["D_n_change"]
        print(f"LARITH AFTER ANALYSIS {who}: change of D_n(SR - L) from the arithmetic mix on the 40 + 40 pilot matches {d['point']:+.4f} "
              f"of its own full recall, 95% [{d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f}] ({'within' if e['within_0.02'] else 'not within'} "
              f"+-0.02); E3's change {e['E3_n_change']['point']:+.4f} (reported only)")
        print(f"LARITH AFTER ANALYSIS {who}: reading {e['reading']}; thresholds closer than the change's reach ({d['reach']:.4f}): "
              f"{e['closer_than_the_change'] or 'none'}")
        if "adjustment_2" in e:
            a = e["adjustment_2"]
            print(f"LARITH AFTER ANALYSIS {who} adjustment 2: D_k - D_c {a['D_k_minus_D_c_n']:+.4f} (change {a['change_of_D_k_minus_D_c_n']['point']:+.4f}, "
                  f"reach {a['change_of_D_k_minus_D_c_n']['reach']:.4f}); margin (E3_k - E3_c) - (D_k - D_c)/2 {a['margin_n']:+.4f} "
                  f"(change {a['change_of_margin_n']['point']:+.4f}, reach {a['change_of_margin_n']['reach']:.4f}); closer than the change: "
                  f"{a['closer_than_the_change'] or 'none'}")
    if out["not_readable"]:
        print(f"LARITH AFTER ANALYSIS cells that cannot be read: {out['not_readable']}")
    print(f"LARITH RULE: {out['rule']['verdict']}" + (f" (not within: {out['rule']['not_within_0.02']})" if out['rule']['not_within_0.02'] else ""))
    return out


def self_test():
    bad = []

    def lp_of(p):
        return [[r, math.log(x)] for r, x in zip(RESULTS, p)]

    def mk(ps):
        return [{"fixture_id": i, "lp": lp_of(p)} for i, p in enumerate(ps)]

    # known answer 1: every prompt's P(home) moves by +0.01 (draw unchanged, away -0.01): mu = (0.01, 0.01), sd 0, msq 1e-4 each:
    # b = 100 x 0.02 + 50 x 2e-4 = 2.01
    base = [(0.5, 0.3, 0.2), (0.4, 0.3, 0.3), (0.2, 0.3, 0.5), (0.6, 0.2, 0.2)]
    shifted = [(a + 0.01, b, c - 0.01) for a, b, c in base]
    s = test_stats(mk(base), mk(shifted))
    if not (abs(s["b_rps"] - 2.01) < 1e-9 and abs(s["tv_mean"] - 0.01) < 1e-12 and abs(s["mu"][0] - 0.01) < 1e-12):
        bad.append(f"known answer 1: {s}")
    # known answer 2: identical rows give a zero envelope
    s0 = test_stats(mk(base), mk(base))
    if not (s0["b_rps"] == 0.0 and s0["tv_mean"] == 0.0):
        bad.append(f"known answer 2: {s0}")
    # known answer 3: shifts of +0.01 and -0.01 alternating on P(home): mu 0, sd of (0.01, -0.01, 0.01, -0.01) = 0.011547;
    # b = 100 x 2 x (2 x 0.011547 / 2) + 50 x 2 x 1e-4 = 2.3094 + 0.01
    alt = [(a + (0.01 if i % 2 == 0 else -0.01), b, c - (0.01 if i % 2 == 0 else -0.01)) for i, (a, b, c) in enumerate(base)]
    s3 = test_stats(mk(base), mk(alt))
    want = 100 * 2 * (2 * statistics.stdev([0.01, -0.01, 0.01, -0.01]) / 2) + 50 * 2 * 1e-4
    if abs(s3["b_rps"] - want) > 1e-9:
        bad.append(f"known answer 3: {s3['b_rps']} against {want}")
    # known answer 4: each test's envelope lands in the right season and version, planted in one test at a time
    for t in TESTS:
        m = model_stats({x: (s if x == t else s0) for x in TESTS})
        shown = t in ("test_all19", "test_all25")
        if abs(m["envelope_shown_rps"] - (2.01 if shown else 0.0)) > 1e-9 or abs(m["envelope_hidden_rps"] - (0.0 if shown else 2.01)) > 1e-9:
            bad.append(f"a shift planted in {t} lands in shown {m['envelope_shown_rps']}, hidden {m['envelope_hidden_rps']}")
    m = model_stats({"test_all19": s, "test_all19_mask": s0, "test_all25": s3, "test_all25_mask": s0})
    if abs(m["season_difference"]["tv_mean_shown"] - (s["tv_mean"] - s3["tv_mean"])) > 1e-12:
        bad.append(f"season difference of total variation: {m['season_difference']}")
    # known answer 5: RPS x 100. (1, 0, 0) on a home win 0; (0, 0, 1) on a home win 50 x (1 + 1) = 100; (0.5, 0.3, 0.2) on a draw:
    # F = (0.5, 0.8), O = (0, 1): 50 x (0.25 + 0.04) = 14.5
    for p, o, wnt in (((1.0, 0.0, 0.0), "home_win", 0.0), ((0.0, 0.0, 1.0), "home_win", 100.0), ((0.5, 0.3, 0.2), "draw", 14.5)):
        if abs(rps(p, o) - wnt) > 1e-9:
            bad.append(f"rps{p} on {o}: {rps(p, o)}, want {wnt}")
    # known answer 6: t quantiles (tables): 0.975 at 6 df 2.446912, at 39 df 2.022691, at 1e6 df 1.959966
    for df, wnt in ((6, 2.446912), (39, 2.022691), (1e6, 1.959966)):
        if abs(t_quantile(0.975, df) - wnt) > 2e-6:
            bad.append(f"t quantile at {df} df: {t_quantile(0.975, df)}, want {wnt}")
    # known answer 7: change of (1, 2, 3, 4) -> (2, 3, 4, 5): point 1; each season's variance of the mean 1.6667 / 4; se sqrt(0.8333)
    # = 0.912871; Welch df 6; 95% half-width 2.446912 x 0.912871 = 2.233713
    ch = change([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0])
    if not (abs(ch["point"] - 1.0) < 1e-12 and abs(ch["df"] - 6.0) < 1e-9 and abs(ch["ci95"][1] - (1.0 + 2.233713)) < 1e-5):
        bad.append(f"known answer 7: {ch}")
    # known answer 8 (after_core on made-up per-match terms, 4 matches a season, no variance): l3i's L in float32 lowers RPS by 1.0 on
    # every 2019-20 match (names shown and hidden) and leaves 2025-26 alone: D moves by 0 - (-1.0) = +1.0 RPS points; F_l3i = 20 ->
    # +0.05 of full recall (not within +-0.02); mn 0; pooled (1.0 + 0) / 2 / F_pool 25 = 0.02 (within, at the edge); E3 0 for both
    # (names hidden moves alike); q7i shown 2025-26 +0.5 -> D +0.5 / 10 = +0.05 of its F, E3 +0.05; o7i 0.
    ids = [101, 102, 103, 104]
    z = lambda v: [(i, v) for i in ids]
    pm = {}
    for tg in TAGS:
        for t in TESTS:
            pm[(tg, t)] = z(0.0)
    pm[("l3i", "test_all19")] = z(-1.0)
    pm[("l3i", "test_all19_mask")] = z(-1.0)
    pm[("q7i", "test_all25")] = z(0.5)
    cell = lambda F, pn, ci95, ci95n, ci90n, **kw: dict({"full_recall": F, "point_n": pn, "ci95": ci95, "ci95_n": ci95n, "ci90_n": ci90n,
                                                         "reading": "inconclusive"}, **kw)
    an = {"cells": {"pooled": {"SR-L": cell(25.0, 0.30, [3.0, 12.0], [0.12, 0.48], [0.14, 0.46], adjusted_reading="reaches",
                                            names_hidden_check={"D_k_minus_D_c": 5.0, "E3_k_minus_E3_c": 2.6, "confirmed": True,
                                                                "controls_used": ["q7i", "o7i"]})},
                    "l3i": {"SR-L": cell(20.0, 0.04, [-1.0, 2.6], [-0.05, 0.13], [-0.03, 0.11])},
                    "mn": {"SR-L": cell(30.0, 0.0, [-1.0, 1.0], [-0.03, 0.03], [-0.02, 0.02])},
                    "q7i": {"SR-L": cell(10.0, 0.09, [-0.2, 2.0], [-0.02, 0.2], [0.0, 0.18])},
                    "o7i": "cannot be read"}, "tests": {}}
    r = after_core(pm, an)
    c = r["cells"]
    if not (abs(c["l3i"]["D_n_change"]["point"] - 0.05) < 1e-12 and not c["l3i"]["within_0.02"]
            and abs(c["mn"]["D_n_change"]["point"]) < 1e-12 and c["mn"]["within_0.02"]
            and abs(c["pooled"]["D_n_change"]["point"] - 0.02) < 1e-12 and c["pooled"]["within_0.02"]
            and abs(c["l3i"]["E3_n_change"]["point"]) < 1e-12
            and abs(c["q7i"]["D_n_change"]["point"] - 0.05) < 1e-12 and abs(c["q7i"]["E3_n_change"]["point"] - 0.05) < 1e-12
            and r["not_readable"] == ["o7i"] and r["rule"]["not_within_0.02"] == ["l3i", "q7i"]
            and r["rule"]["verdict"] == "NOT EVERY CELL WITHIN +-0.02"):
        bad.append(f"known answer 8: {json.dumps({k: (v['D_n_change']['point'], v['within_0.02']) for k, v in c.items()})} {r['rule']}")
    # its distances: l3i's point 0.04 is 0.01 from 0.05, within the change's reach 0.05; q7i's |0.09| is 0.01 from the placebo's 0.10
    if not ("point_from_0.05" in c["l3i"]["closer_than_the_change"] and "abs_point_from_0.10" in c["q7i"]["closer_than_the_change"]
            and "ci95_low_from_0" in c["q7i"]["closer_than_the_change"] and "point_from_0.05" not in c["mn"]["closer_than_the_change"]):
        bad.append(f"known answer 8, distances: l3i {c['l3i']['closer_than_the_change']}, q7i {c['q7i']['closer_than_the_change']}")
    # adjustment 2 on the pooled cell (controls q7i, o7i; o7i's terms 0): D_k - D_c moves by 0.5 x 1.0 - 0.5 x 0.5 = +0.25 RPS points,
    # / 25 = +0.01; E3_k - E3_c moves by 0 - 0.5 x 0.5 = -0.25 -> -0.01; the margin by -0.01 - 0.005 = -0.015. Its value:
    # (2.6 - 2.5) / 25 = 0.004, closer to 0 than the change 0.015
    a2 = c["pooled"].get("adjustment_2", {})
    if not (abs(a2.get("change_of_D_k_minus_D_c_n", {}).get("point", 9) - 0.01) < 1e-12
            and abs(a2.get("change_of_margin_n", {}).get("point", 9) + 0.015) < 1e-12 and abs(a2.get("margin_n", 9) - 0.004) < 1e-12
            and a2.get("closer_than_the_change") == ["margin_from_0"]):
        bad.append(f"known answer 8, adjustment 2: {a2}")
    # a control with a negative point: o7i at -0.09 of its F 10 is 0.01 from the placebo's 0.10 in size; its change +0.5 / 10 = +0.05
    pm2 = dict(pm)
    pm2[("o7i", "test_all25")] = z(0.5)
    an2 = {"cells": dict(an["cells"], o7i={"SR-L": cell(10.0, -0.09, [-2.0, 0.2], [-0.2, 0.02], [-0.18, 0.0])}), "tests": {}}
    c2 = after_core(pm2, an2)["cells"].get("o7i", {})
    if not ("abs_point_from_0.10" in c2.get("closer_than_the_change", []) and abs(c2["D_n_change"]["point"] - 0.05) < 1e-12):
        bad.append(f"a control with a negative point: {c2.get('closer_than_the_change')}")
    # every cell at zero change: EVERY CELL WITHIN
    pm0 = {k: z(0.0) for k in pm}
    if after_core(pm0, an)["rule"]["verdict"] != "EVERY CELL WITHIN +-0.02":
        bad.append("zero change everywhere must read EVERY CELL WITHIN +-0.02")
    # broken on purpose: prompts out of order, a missing candidate, a non-finite value, terms on other matches, an unknown result
    for name, a, b in (("prompts out of order", mk(base), list(reversed(mk(base)))),
                       ("a missing candidate", mk(base), [{"fixture_id": i, "lp": lp_of(p)[:2]} for i, p in enumerate(base)]),
                       ("a non-finite value", mk(base), [{"fixture_id": i, "lp": [[r_, float("nan")] for r_ in RESULTS]} for i in range(4)])):
        try:
            test_stats(a, b)
            bad.append(f"not refused: {name}")
        except Bad:
            print(f"refused as it should: {name}")
    pmx = dict(pm)
    pmx[("mn", "test_all19")] = [(i + 1, 0.0) for i in ids]
    for name, fn in (("terms on other matches", lambda: after_core(pmx, an)), ("an unknown true result", lambda: rps((1, 0, 0), "win"))):
        try:
            fn()
            bad.append(f"not refused: {name}")
        except Bad:
            print(f"refused as it should: {name}")
    # minor 5: a measurement whose summary names the run log's adapter md5 is read; another md5, or none, is refused
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "lr" / "o7i"
        d.mkdir(parents=True)
        json.dump(mk(base), open(d / "L32__test_all19.json", "w"))
        json.dump(mk(shifted), open(d / "L16__test_all19.json", "w"))
        for name, md5v, ok_ in (("the run log's md5", ADAPTER_MD5["o7i"], True), ("another md5", "0" * 32, False),
                                ("no md5", None, False), ("l3i's md5 for o7i", ADAPTER_MD5["l3i"], False)):
            sm = {"tag": "o7i", "node16": True}
            if md5v is not None:
                sm["adapter_md5"] = md5v
            json.dump(sm, open(d / "summary.json", "w"))
            try:
                r16, r32, _ = pair_rows(td, "lr", "results_rv38_pilot", "o7i", "test_all19")
                if not ok_:
                    bad.append(f"minor 5 not refused: {name}")
                elif len(r16) != 4 or len(r32) != 4:
                    bad.append(f"minor 5: {name} read {len(r16)}, {len(r32)} rows")
            except Bad:
                if ok_:
                    bad.append(f"minor 5 refused the right md5 ({name})")
                else:
                    print(f"refused as it should: minor 5, {name}")
    print("LARITH SELF-TEST", "PASSES" if not bad else f"FAILS: {bad}")
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--w", default=".")
    ap.add_argument("--root", default="larith_rv38")
    ap.add_argument("--pilot-root", default="results_rv38_pilot")
    ap.add_argument("--out", default=None)
    ap.add_argument("--after-analysis", default=None)
    ap.add_argument("--prompts", default="data/prompts_rv32")
    ap.add_argument("--stand-in-adapter-md5", default=None, help="dry run only: lines tag<TAB>md5 of stand-in adapters")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    try:
        if a.stand_in_adapter_md5:
            for ln in open(a.stand_in_adapter_md5):
                if not ln.strip():
                    continue
                parts = ln.rstrip("\n").split("\t")
                need(len(parts) == 2, f"stand-in md5 line {ln!r}")
                tg, mv = parts
                need(tg in TAGS and len(mv) == 32 and all(ch in "0123456789abcdef" for ch in mv), f"stand-in md5 line {ln!r}")
                EXPECTED_ADAPTER_MD5[tg] = mv
            print(f"LARITH STAND-IN ADAPTER MD5S (dry run only): {EXPECTED_ADAPTER_MD5}")
        rep = read(a.w, a.root, a.pilot_root)
        show(rep)
        if a.after_analysis:
            need(Path(a.after_analysis).exists(), f"{a.after_analysis} does not exist: the after-analysis mode runs only after the "
                                                   f"registered analysis")
            rep["after_analysis"] = after_analysis(a.w, a.after_analysis, Path(a.w) / a.prompts, a.root, a.pilot_root)
        if a.out:
            Path(a.out).write_text(json.dumps(rep, indent=1))
        return 0
    except Bad as ex:
        print(f"LARITH READ FAILED: {ex}")
        return 1
    except (FileNotFoundError, KeyError) as ex:
        print(f"LARITH READ FAILED (missing): {ex}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
