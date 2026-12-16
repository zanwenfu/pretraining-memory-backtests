"""Leakage-adjusted pre-cutoff accuracy in the sense of Zhang and Stadie, from the paper's aggregates (Dec 7, 2026).

POST HOC: chosen on Dec 7, 2026, after the FinFM reviews (PLAN.md step 3c). CPU only, no model runs, no network.

    python analysis/leakage_adjusted_dec7.py          (run from the repo root; about one second)

Reference: Z. Zhang and B. C. Stadie, "Temporal Leakage in LLM Backtesting: Measurement, Validation, and Adjusted
Scores", TMLR 11/2026, arXiv 2608.02985v2 (read in full on Dec 7, 2026). Their quantities, in our accuracy units
(their Remark 3 allows any bounded loss, including 1 - accuracy):
  B          the inflation: how much the pre-cutoff backtest overstates the model's honest accuracy (their Eq. 2).
  Score_adj  = Score_meas - B (their Corollary 6). They report it ONLY when B is point-identified: Route 1 (a jump
             at a known cutoff, plus an extrapolation assumption) or Route 2 (difference-in-differences against a
             CLEAN control whose honest accuracy changes by the same amount from pre to post; their Assumption 4).
  Route 2    B = (acc_pre - acc_post)_target - (acc_pre - acc_post)_control, both standardized to the target's
             pre-cutoff items (Proposition 5). Here every run is scored on the same 200 + 200 matches, so the
             standardization is automatic.
  Theorem 2  without an outside reference, B is only known to lie in [0, acc_pre].

Our target is the deployed forecaster: the real Premier League run (names shown), exact score, 2019-20 (before every
cutoff) vs 2025-26 (after). Candidate controls, and what Zhang and Stadie's conditions make of each:
  names     the same weights with names hidden at test (the paper's "names gain" IS this difference-in-differences).
            Not clean: the paper says standings and ratings can still identify a match. So B_hat <= B (a lower
            bound on B) if residual recall >= 0 and hiding names costs the same in both seasons (equal costs).
  odds      the odds' likeliest score (two odds-to-score models). Clean by construction but not matched in
            recency (the odds never go stale; a model's club knowledge does after its cutoff).
  dc        Dixon-Coles on results only, refit weekly (analysis/dc_baseline_dec7.json). Clean, not matched.
  clean     the four models whose base models know none of the matches (Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B,
            OLMo-2-7B), real Premier League run, same recipe and matches. The literal form of Route 2 (a separate
            clean model); parallel change across model families cannot be tested (no period clean for both).
  fake      the fake-score Premier League run of the same base model. Same pretraining memory; its own names
            gain is near zero, but fake targets also lower its honest skill. Not signed: a check only.
  l2        the League Two run (for the 70B, its 2024-25 pool). Same pretraining memory and it recalls (its own
            names gain is large), so B_hat = B_target - B_control: a lower bound on B under parallel change.
  above     the paper's "above odds" margin: B >= acc_pre - odds_pre if a forecaster without memory cannot beat
            the odds before the cutoff. One-sided, no differencing.

Inputs (read only): paper_v2/macros.tex; analysis/rv14_s.json (club-aware SEs of model minus odds, per season);
analysis/r12_s.json (odds' realised exact accuracy per odds-to-score model and season); analysis/dc_baseline_dec7.json.
Writes analysis/leakage_adjusted_dec7.json. Intervals: the names route uses the paper's club-aware 95% interval of the
names gain. Every other interval here is APPROXIMATE (two seasons combined as independent, normal approximation), and
the fake and League Two ones start from per-match (not club-aware) intervals. Exact intervals need per-match answers
(listed in the JSON under "per_match_data_needed"); those are on Google Drive, not on this laptop.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MACROS = ROOT / "paper_v2" / "macros.tex"
RV14 = ROOT / "analysis" / "rv14_s.json"
R12 = ROOT / "analysis" / "r12_s.json"
DC = ROOT / "analysis" / "dc_baseline_dec7.json"
OUT = ROOT / "analysis" / "leakage_adjusted_dec7.json"

KNOWING = ["l31i", "l3i", "g2i", "g3i", "mi", "l70i"]
CLEAN = ["q7i", "q14i", "q3", "o7i"]
LABEL = {"l31i": "Llama-3.1-8B", "l3i": "Llama-3-8B", "g2i": "Gemma-2-9B", "g3i": "Gemma-3-12B", "mi": "Mistral-7B",
         "l70i": "Llama-3.1-70B", "q7i": "Qwen2.5-7B", "q14i": "Qwen2.5-14B", "q3": "Qwen3-8B", "o7i": "OLMo-2-7B"}
Z95 = 1.959964
PLACEBO_MODELS = ["l31i", "l3i", "g2i", "mi", "l70i"]  # rv27: models whose cutoffs precede 2024-25


class CheckFailed(Exception):
    pass


def need(cond, msg):
    if not cond:
        raise CheckFailed(msg)


def load_macros():
    pat = re.compile(r"^\\expandafter\\def\\csname nv@(.+?)\\endcsname\{(.*)\}\s*$")
    out = {}
    for line in MACROS.read_text().splitlines():
        m = pat.match(line)
        if m:
            out[m.group(1)] = m.group(2)
    need(len(out) > 20000, f"macros.tex parsed only {len(out)} keys")
    return out


def num(s):
    t = s.replace("$-$", "-").replace("$", "").replace("+", "").strip()
    return float(t)


def ci(s):
    t = s.replace("$-$", "-").replace("$", "").replace("+", "").strip()
    m = re.fullmatch(r"\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]", t)
    need(m is not None, f"cannot parse interval {s!r}")
    return [float(m.group(1)), float(m.group(2))]


def r1(x):
    if x is None:
        return None
    v = round(x, 1)
    return 0.0 if v == 0 else v


def se_from_ci(c):
    return (c[1] - c[0]) / (2 * Z95)


def combine(point, se_a, se_b):
    se = math.hypot(se_a, se_b)
    return [r1(point - Z95 * se), r1(point + Z95 * se)], se


def main():
    M = load_macros()

    def g(key):
        need(key in M, f"missing macro {key}")
        return num(M[key])

    def gci(key):
        need(key in M, f"missing macro {key}")
        return ci(M[key])

    def acc(model, test, arm, metric="ex"):
        """Accuracy (%) of one run: test in k19, k19m, k25, k25m; arm in kr, kf, ur, uf (l2 for the 70B's pool)."""
        if model == "l70i":
            if arm == "l2":
                return g(f"g1.l70i.{test}.pr.{metric}")
            return g(f"h3.{test}.{arm}.{metric}")
        if model == "o7i":
            if metric != "ex":
                return None
            return g(f"rv9.olmo.{test}.{arm}.ex")
        return g(f"h1.{model}.{test}.{arm}.{metric}")

    rv14 = json.loads(RV14.read_text())["odds"]
    r12 = json.loads(R12.read_text())["ceiling"]
    dc = json.loads(DC.read_text())
    widths = json.loads(RV14.read_text())["widths"]

    odds = {v: {"k19": r1(r12["test_known19"][v]["realised_acc_modal_pct"]),
                "k25": r1(r12["test_known25"][v]["realised_acc_modal_pct"])} for v in ("poisson", "dixon_coles")}
    need(abs(odds["poisson"]["k19"] - g("ceil.t19.hi")) < 0.05, "odds Poisson 2019-20 != ceil.t19.hi")
    need(abs(odds["dixon_coles"]["k25"] - g("ceil.t25.hi")) < 0.05, "odds Dixon-Coles 2025-26 != ceil.t25.hi")
    dcx = {"k19": dc["2019-20"]["exact"], "k25": dc["2025-26"]["exact"]}
    dcr = {"k19": dc["2019-20"]["result"], "k25": dc["2025-26"]["result"]}
    fav = {"k19": g("rv9.sf.l70i.favourite"), "k25": g("bk.k25.fav")}
    modal = {"k19": g("h1.l31i.k19.const"), "k25": g("h1.l31i.k25.const")}

    def did(t19, t25, c19, c25):
        return (t19 - t25) - (c19 - c25)

    models = {}
    for m in KNOWING + CLEAN:
        rec = {"label": LABEL[m], "group": "knowing" if m in KNOWING else "base model knows none of the matches"}
        if m in KNOWING:
            rec["known_pct_base_model_probe"] = g(f"rv9.fict.net.{m}")
        else:
            rec["known_pct_base_model_probe"] = g(f"rv11.thr.share.{m}.p50")
        # ---------------- exact score ----------------
        a19, a25 = acc(m, "k19", "kr"), acc(m, "k25", "kr")
        h19, h25 = acc(m, "k19m", "kr"), acc(m, "k25m", "kr")
        ex = {"acc19": a19, "acc25": a25, "acc19_names_hidden": h19, "acc25_names_hidden": h25}
        routes = {}
        routes["naive"] = {"B": r1(a19 - a25), "adjusted": r1(a25),
                           "reading": "Zhang and Stadie's naive pre/post gap; uninformative alone (their Theorem 2)"}
        # names route: our names gain; check our arithmetic against the paper's macro
        b_names_calc = did(a19, a25, h19, h25)
        b_names = g(f"rv11.plu.{m}")
        need(abs(b_names - b_names_calc) <= 0.25, f"{m}: names DiD {b_names_calc:.2f} != rv11.plu {b_names}")
        c_names = gci(f"rv14.ct.{m}.plu.ci")
        routes["names"] = {
            "B": b_names, "B_ci95_club": c_names, "B_recomputed_from_arms": r1(b_names_calc),
            "adjusted": r1(a19 - b_names), "adjusted_ci95_measured_fixed": [r1(a19 - c_names[1]), r1(a19 - c_names[0])],
            "reading": "lower bound on B (upper bound on the adjusted score) if recall left after hiding names >= 0 "
                       "and hiding names costs the same in both seasons; Route 2 with the same weights as control"}
        if m in KNOWING:
            routes["names"]["share_of_accuracy_pct"] = g(f"rv14.ct.{m}.share")
            routes["names"]["share_ci95"] = gci(f"rv14.ct.{m}.share.ci")
        else:
            se = se_from_ci(c_names)
            routes["names"]["power_floor_points_approx"] = r1(2.8 * se)
            routes["names"]["power_floor_note"] = ("Zhang and Stadie's minimum detectable effect, 2.8 x SE; SE taken "
                                                   "from the club-aware interval's width / 3.92 (approximate)")
        # odds routes (same odds-to-score model in both seasons)
        for v in ("poisson", "dixon_coles"):
            b = did(a19, a25, odds[v]["k19"], odds[v]["k25"])
            routes[f"odds_{v}"] = {"B": r1(b), "adjusted": r1(a19 - b),
                                   "control_k19": odds[v]["k19"], "control_k25": odds[v]["k25"]}
        if m in rv14:
            s19 = rv14[m]["k19"]["minus_variant"]
            s25 = rv14[m]["k25"]["minus_variant"]
            need(abs(s19["point"] - g(f"rv14.odds.{m}.bound")) < 0.06, f"{m}: rv14 bound mismatch")
            se19 = math.hypot(s19["se_club"], s19["se_seed"])
            se25 = math.hypot(s25["se_club"], s25["se_seed"])
            for v in ("poisson", "dixon_coles"):
                cb, _ = combine(routes[f"odds_{v}"]["B"], se19, se25)
                routes[f"odds_{v}"]["B_ci95_approx"] = cb
                routes[f"odds_{v}"]["adjusted_ci95_approx_measured_fixed"] = [r1(a19 - cb[1]), r1(a19 - cb[0])]
            routes["odds_note"] = ("APPROXIMATE intervals: club-aware SEs of (model - odds) per season from "
                                   "analysis/rv14_s.json (Poisson odds model before, Dixon-Coles after), combined as "
                                   "independent seasons, normal approximation")
        routes["odds_reading"] = ("clean by construction but not recency-matched: the odds' exact accuracy hardly "
                                  "moves between seasons, so this route is the naive gap within 1 point")
        b = did(a19, a25, dcx["k19"], dcx["k25"])
        routes["dixon_coles_results_model"] = {"B": r1(b), "adjusted": r1(a19 - b), "control_k19": dcx["k19"],
                                               "control_k25": dcx["k25"], "reading": "clean, not recency-matched; no interval"}
        # clean control models (literal Route 2)
        cm = {}
        for c in CLEAN:
            if c == m:
                continue
            c19, c25 = acc(c, "k19", "kr"), acc(c, "k25", "kr")
            b = did(a19, a25, c19, c25)
            cm[c] = {"control": LABEL[c], "control_k19": c19, "control_k25": c25, "B": r1(b), "adjusted": r1(a19 - b)}
        bs = [v["B"] for v in cm.values()]
        routes["clean_models"] = {
            "by_control": cm, "B_mean": r1(sum(bs) / len(bs)), "B_range": [min(bs), max(bs)],
            "adjusted_range": [r1(a19 - max(bs)), r1(a19 - min(bs))],
            "reading": "literal Route 2 (separate clean model, same recipe and matches); parallel change across "
                       "families untested; the spread across controls is Zhang and Stadie's systematic band"}
        # fake arm
        f19, f25 = acc(m, "k19", "kf"), acc(m, "k25", "kf")
        fh19, fh25 = acc(m, "k19m", "kf"), acc(m, "k25m", "kf")
        b = did(a19, a25, f19, f25)
        fake = {"B": r1(b), "adjusted": r1(a19 - b), "control_k19": f19, "control_k25": f25,
                "control_own_names_did": r1(did(f19, f25, fh19, fh25)),
                "reading": "same pretraining memory; fake targets also lower honest skill; not signed (a check only)"}
        if m == "l70i":
            k19c, k25c = gci("h3.k19.twin_known.ex.ci"), gci("h3.k25.twin_known.ex.ci")
            tk19, tk25 = g("h3.k19.twin_known.ex"), g("h3.k25.twin_known.ex")
        elif m == "o7i":
            k19c = k25c = None
        else:
            k19c, k25c = gci(f"h1.{m}.k19.twin_known.ex.ci"), gci(f"h1.{m}.k25.twin_known.ex.ci")
            tk19, tk25 = g(f"h1.{m}.k19.twin_known.ex"), g(f"h1.{m}.k25.twin_known.ex")
        if k19c is not None:
            need(abs((tk19 - tk25) - b) <= 0.25, f"{m}: fake route {b:.2f} != twin_known difference {tk19 - tk25}")
            cb, _ = combine(b, se_from_ci(k19c), se_from_ci(k25c))
            fake["B_ci95_approx_match_level"] = cb
        routes["fake_arm"] = fake
        # League Two arm (70B: Premier League 2024-25 pool)
        arm = "l2" if m == "l70i" else "ur"
        u19, u25 = acc(m, "k19", arm), acc(m, "k25", arm)
        uh19, uh25 = acc(m, "k19m", arm), acc(m, "k25m", arm)
        b = did(a19, a25, u19, u25)
        l2 = {"B": r1(b), "adjusted_upper_bound": r1(a19 - b), "control_k19": u19, "control_k25": u25,
              "control": "Premier League 2024-25 pool" if m == "l70i" else "League Two 2016-18 pool",
              "control_own_names_did_recomputed": r1(did(u19, u25, uh19, uh25)),
              "reading": "the control recalls, so B_hat = B_target - B_control: a lower bound on B under parallel change"}
        if m in KNOWING:
            l2["control_own_names_did_macro"] = g(f"r15.nu.{m}")
            l2["control_own_names_did_ci95_club"] = gci(f"r15.nu.{m}.ci")
            need(abs(l2["control_own_names_did_macro"] - l2["control_own_names_did_recomputed"]) <= 0.25,
                 f"{m}: League Two names DiD mismatch")
        if m not in ("l70i", "o7i"):
            c19, c25 = gci(f"h1.{m}.k19.known_vs_unknown_real.ex.ci"), gci(f"h1.{m}.k25.known_vs_unknown_real.ex.ci")
            cb, _ = combine(b, se_from_ci(c19), se_from_ci(c25))
            l2["B_ci95_approx_match_level"] = cb
        routes["league_two_arm"] = l2
        if m in KNOWING:
            routes["above_odds_bound"] = {"B_at_least": g(f"rv14.odds.{m}.bound"),
                                          "ci95_club": gci(f"rv14.odds.{m}.bound.ci"),
                                          "adjusted_at_most": r1(a19 - g(f"rv14.odds.{m}.bound")),
                                          "reading": "the paper's margin over the odds before the cutoff; valid if "
                                                     "a forecaster without memory cannot beat the odds"}
        routes["passive_identified_set_B"] = [0.0, a19]
        ex["routes"] = routes
        rec["exact"] = ex

        # ---------------- stated and implied result (no intervals) ----------------
        for metric, name in (("rf", "result_stated"), ("sf", "result_implied")):
            v19, v25 = acc(m, "k19", "kr", metric), acc(m, "k25", "kr", metric)
            if v19 is None:
                continue
            w19, w25 = acc(m, "k19m", "kr", metric), acc(m, "k25m", "kr", metric)
            rr = {"acc19": v19, "acc25": v25, "acc19_names_hidden": w19, "acc25_names_hidden": w25,
                  "B_naive": r1(v19 - v25), "B_names": r1(did(v19, v25, w19, w25)),
                  "B_favourite": r1(did(v19, v25, fav["k19"], fav["k25"])),
                  "B_dixon_coles": r1(did(v19, v25, dcr["k19"], dcr["k25"]))}
            cms = {}
            for c in ("q7i", "q14i", "q3"):
                if c != m:
                    cms[LABEL[c]] = r1(did(v19, v25, acc(c, "k19", "kr", metric), acc(c, "k25", "kr", metric)))
            rr["B_clean_models"] = cms
            rr["adjusted_names"] = r1(v19 - rr["B_names"])
            rec[name] = rr
        models[m] = rec

    # ---------------- checks in Zhang and Stadie's sense ----------------
    placebo = {LABEL[m]: {"names_gain_2024_25_vs_2025_26": g(f"rv27.pl.{m}"), "ci95_club": gci(f"rv27.pl.{m}.ci"),
                          "ci90": gci(f"rv27.pl.{m}.ci90")} for m in PLACEBO_MODELS}
    eq = {LABEL[m]: {k: M[f"hn.eqt.{m}.{k}"] for k in ("int", "one", "two", "pl", "all")} for m in KNOWING}
    planted = {k: g(f"rv14p.{k}") for k in ("acc.never.pl.shown", "acc.planted.pl.shown", "acc.never.pl.hidden",
                                            "acc.planted.pl.hidden", "acc.never.un.shown", "acc.planted.un.shown",
                                            "acc.never.un.hidden", "acc.planted.un.hidden", "acc.never.k25",
                                            "acc.planted.k25")}
    twin = {"planted_shown": r1(planted["acc.planted.pl.shown"] - planted["acc.never.pl.shown"]),
            "unplanted_2019_20_shown": r1(planted["acc.planted.un.shown"] - planted["acc.never.un.shown"]),
            "season_2025_26_shown": r1(planted["acc.planted.k25"] - planted["acc.never.k25"]),
            "planted_hidden": r1(planted["acc.planted.pl.hidden"] - planted["acc.never.pl.hidden"]),
            "unplanted_2019_20_hidden": r1(planted["acc.planted.un.hidden"] - planted["acc.never.un.hidden"])}
    twin["memorization_term_dose_zero_differenced"] = r1(twin["planted_shown"] - twin["unplanted_2019_20_shown"])
    checks = {
        "placebo_season_registered_rv27": {
            "what": "names gain with Premier League 2024-25 in place of 2019-20 (both after the cutoffs): Zhang and "
                    "Stadie's placebo boundary; should be near zero if hiding names costs the same in each season",
            "by_model": placebo, "pooled": g("rv27.pool"), "pooled_ci95": gci("rv27.pool.ci"),
            "pooled_ci90": gci("rv27.pool.ci90"),
            "largest_shift_points": max(abs(v["names_gain_2024_25_vs_2025_26"]) for v in placebo.values())},
        "equal_cost_checks_post_hoc_tab_eqchecks": {"by_model": eq, "every_check_holds_in": M["eqv.ci.above.names"]},
        "planted_memory_validation": {
            "what": "Qwen2.5-7B taught the scores of 100 of the 200 test matches, then fine-tuned (rv14p, 3 seeds): "
                    "Zhang and Stadie's planted-leakage twins, at one dose",
            "accuracy_pct": planted,
            "twin_contrast_points": twin,
            "names_gain_on_planted": g("rv14p.s1"), "names_gain_on_planted_ci95": gci("rv14p.s1.ci"),
            "preset_threshold": "at least +10 with an interval above zero (failed)",
            "third_registered_repeat_rv31_planted_half": g("rv31.pl.g"),
            "third_registered_repeat_rv31_planted_half_ci95": gci("rv31.pl.g.ci"),
            "paper_conclusion_macro_rv31_concl": M["rv31.concl"].strip()},
        "null_on_clean_models": {LABEL[c]: {"names_gain": models[c]["exact"]["routes"]["names"]["B"],
                                            "ci95_club": models[c]["exact"]["routes"]["names"]["B_ci95_club"],
                                            "power_floor_approx": models[c]["exact"]["routes"]["names"]["power_floor_points_approx"]}
                                 for c in CLEAN},
        "club_vs_match_interval_width_ratio_rv14_widths": {"median": round(widths["median_ratio"], 2),
                                                          "max": round(widths["max_ratio"], 2), "n_tests": widths["n"]},
    }

    # Each route on the four models whose base models know none of the matches: their true B is zero, so the
    # estimate there measures the route's own error (Zhang and Stadie's "null on clean items" check).
    calib = {}
    for route in ("naive", "names", "odds_poisson", "odds_dixon_coles", "dixon_coles_results_model", "fake_arm",
                  "league_two_arm"):
        vals = {LABEL[c]: models[c]["exact"]["routes"][route]["B"] for c in CLEAN}
        calib[route] = {"by_model": vals, "min": min(vals.values()), "max": max(vals.values())}
    loo = [v["B"] for c in CLEAN for v in models[c]["exact"]["routes"]["clean_models"]["by_control"].values()]
    calib["clean_models_leave_one_out"] = {"min": min(loo), "max": max(loo)}
    checks["route_error_on_clean_models_exact"] = calib
    res_ranges = {}
    for name in ("result_stated", "result_implied"):
        for grp, ms in (("knowing_7_12B", ["l31i", "l3i", "g2i", "g3i", "mi"]), ("llama_3_1_70B", ["l70i"]),
                        ("clean", ["q7i", "q14i", "q3"])):
            vals = []
            for m in ms:
                x = models[m].get(name)
                if x:
                    vals += [x["B_names"], x["B_favourite"], x["B_dixon_coles"]] + list(x["B_clean_models"].values())
            res_ranges[f"{name}.{grp}"] = [min(vals), max(vals)]
    checks["result_line_B_range_over_routes_point_estimates"] = res_ranges

    summary = {}
    for m in KNOWING:
        r = models[m]["exact"]["routes"]
        clean_adj = [r["odds_poisson"]["adjusted"], r["odds_dixon_coles"]["adjusted"],
                     r["dixon_coles_results_model"]["adjusted"]] + [v["adjusted"] for v in r["clean_models"]["by_control"].values()]
        summary[LABEL[m]] = {
            "measured_exact_2019_20": models[m]["exact"]["acc19"],
            "adjusted_names_route": r["names"]["adjusted"],
            "adjusted_names_route_ci95": r["names"]["adjusted_ci95_measured_fixed"],
            "adjusted_range_clean_controls": [min(clean_adj), max(clean_adj)],
            "adjusted_fake_route": r["fake_arm"]["adjusted"],
            "adjusted_upper_bound_league_two_route": r["league_two_arm"]["adjusted_upper_bound"],
            "adjusted_upper_bound_above_odds": r["above_odds_bound"]["adjusted_at_most"],
            "after_cutoff_exact_2025_26": models[m]["exact"]["acc25"]}

    out = {
        "_about": "Leakage-adjusted pre-cutoff accuracy in the sense of Zhang and Stadie (TMLR 2026, arXiv "
                  "2608.02985v2), from aggregates. POST HOC (Dec 7, 2026). Written by analysis/leakage_adjusted_dec7.py.",
        "sources": {"numbers": "paper_v2/macros.tex", "odds_ses": "analysis/rv14_s.json",
                    "odds_accuracy": "analysis/r12_s.json (ceiling, realised_acc_modal_pct)",
                    "dixon_coles": "analysis/dc_baseline_dec7.json"},
        "verdict": "Maps in form, not faithfully. Our names gain is Zhang and Stadie's Route-2 difference-in-"
                   "differences with the same weights under hidden names as the control, but (1) no control is clean "
                   "and recency-matched at once, (2) the parallel-change condition is our equal-cost assumption, "
                   "which the checks leave open in 4 of 6 knowing models, (3) the estimator failed its planted-memory "
                   "validation, and (4) Route 1 is impossible (both test seasons are far from every cutoff). So no "
                   "point-identified adjusted score; report the names-route estimate as a bound plus the spread over "
                   "the other controls.",
        "baselines": {"exact": {"odds_poisson": odds["poisson"], "odds_dixon_coles": odds["dixon_coles"],
                                "dixon_coles_results_model": dcx, "share_of_most_common_true_score": modal},
                      "result": {"favourite": fav, "dixon_coles_results_model": dcr}},
        "summary_exact_knowing": summary,
        "models": models,
        "checks": checks,
        "per_match_data_needed": [
            "Per match and seed, exact-score hit (0/1) and stated result for the real, fake and League Two (70B: "
            "2024-25 pool) Premier League runs of each knowing model, names shown and hidden, on the 200 matches of "
            "2019-20 and of 2025-26 (one-start answers: Drive, rv18-rv24 re-decodes and rv26 on; the laptop copies "
            "under rerun/ are the old two-start answers and must not be used).",
            "The same for the real Premier League run of Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B and OLMo-2-7B.",
            "Per match, home and away club (for club clustering, including clubs present in both seasons) and the "
            "odds' and Dixon-Coles' picks (both on the laptop: football_data_couk CSVs, dc_baseline_dec7.py).",
            "With these: club-clustered, seed-aware intervals for every route, the covariance between seasons "
            "(shared clubs, shared seeds), and an interval for the adjusted score itself rather than for B alone."],
    }
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)}")
    for lab, s in summary.items():
        print(f"{lab:14s} measured {s['measured_exact_2019_20']:5.1f}  names-adjusted {s['adjusted_names_route']:5.1f} "
              f"{s['adjusted_names_route_ci95']}  clean-control range {s['adjusted_range_clean_controls']}  "
              f"fake {s['adjusted_fake_route']}  L2<= {s['adjusted_upper_bound_league_two_route']}  "
              f"odds<= {s['adjusted_upper_bound_above_odds']}  after {s['after_cutoff_exact_2025_26']}")


if __name__ == "__main__":
    main()
