"""Post hoc, added after blind review 9 (notes/review_blind9_nov3.md, Q5 and Q6) on Nov 3, 2026; NOT set in advance.

    python analysis/glmm_ph.py --repo <football-llm-scaling checkout> [--rscript Rscript] [--jobs N] [--only DATASET ...]

One mixed model per headline contrast, fitted twice in R (analysis/glmm_ph.R) with the same crossed random effects: one fixed
effect per cell (arm x test); random effects for match, home club, away club and training seed, for each adapter (an arm's
seed) and, where an adapter answers several tests, adapter x test; where pool redraws exist (League Two, round 19 item 4),
pool draw and draw x test. The match term has one correlated intercept per level of the factor that varies within a match
(the arm for a gap or the inflation, names shown or hidden for the unlock), so each match can carry its own effect.
  logistic   lme4::glmer, binomial, Laplace (the review's model). Its contrast is a log-odds contrast for a typical match (all
             random effects at zero), with a Wald test; equivalence uses the margins carried to the log-odds scale at the
             reference arm's observed accuracy. Recall sits in a minority of matches that every seed gets right, so the match
             variances are very large and the typical match is one no arm gets right: this estimand is not the paper's.
             The model's marginal cell accuracies (its mean over the fitted random effects) are kept as a fit check.
  logistic, one match intercept   the review's literal form, one random intercept per match (a sensitivity): seeds then
             share each match's effect, so its intervals treat the seeds' answers to a match as more independent than they are.
  linear     lme4::lmer on the 0/1 outcome, REML (a linear probability model): the cell means and the contrast are the
             paper's estimands in points, with the crossed random effects in the standard error; Satterthwaite degrees of
             freedom (lmerTest) when installed, else the normal approximation.
Families (contrasts as the paper defines them; exact-score accuracy):
  rejection    the unlock of the trained reference arm of each of the six knowing models (League Two; 2024-25 for the 70B), with
               the League Two redraws for the three models that have them; the 2019-20 real-fake gap of the Premier League
               pool for the six; the 2,000-match inflation for the three models of round 19 (380 matches, five seeds). Holm
               over the 15, under each model.
  equivalence  the 2025-26 real-fake gap of the Premier League pool for the six: two one-sided tests (the 90% interval inside
               the margin) at +-2 and +-5 points and at +-25% of the fake arm's accuracy; Holm over the six at each margin.
The paper's existing procedures (the match bootstrap, the club-aware t interval and the pigeonhole bootstrap, analysis/r18_s.json
and r19_s.json) are copied beside each row as sensitivity. Writes analysis/glmm_ph.json; the model inputs and fits go to
rerun/glmm_ph/ (not committed; regenerated here).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

import r10_s
import r18_s
import r19_s
from r13_s import arm, holm
from r14_s import paired
from rerun_numbers import RR

HERE = Path(__file__).resolve().parent
MM = RR / "glmm_ph"
S5 = (42, 43, 44, 45, 46)
SIX = r18_s.SIX
NAMES = {"l31i": "Llama-3.1-8B", "l3i": "Llama-3-8B", "mi": "Mistral-7B", "g2i": "Gemma-2-9B", "g3i": "Gemma-3-12B",
         "l70i": "Llama-3.1-70B"}
MARGINS = (2.0, 5.0)
RELATIVE = 0.25
STATUS = "post hoc: added after blind review 9 on Nov 3, 2026; not set in advance"


# ---------------------------------------------------------------------------------------------------------------
# Datasets: one long file per contrast
# ---------------------------------------------------------------------------------------------------------------
def season(test):
    return "19" if "19" in test else "25"


def clubs_of(test):
    return r19_s.tm_all(season(test))


def write(ds, terms, within, draws=False):
    """terms: [(cell, adapter label, draw, seeds, runs, test)]; within(cell): the factor that varies within a match, whose levels
    get correlated random match intercepts. Matches: those every run of the same test has."""
    keys = {}
    for cell, lab, dr, seeds, rs, test in terms:
        ks = set.intersection(*(set(r) for r in rs))
        keys[test] = ks if test not in keys else keys[test] & ks
    n = 0
    with open(MM / f"{ds}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["y", "cell", "within", "test", "match", "home", "away", "seed", "adapter", "draw"])
        for cell, lab, dr, seeds, rs, test in terms:
            tm = clubs_of(test)
            for s, r in zip(seeds, rs):
                for k in sorted(keys[test]):
                    h, a = tm[k]
                    w.writerow([r10_s.hit(r[k], "exact"), cell, within(cell), test, f"{season(test)}_{k}", h, a, s, f"{lab}_{dr}_{s}", dr])
                    n += 1
    return {"rows": n, "matches": {t: len(v) for t, v in keys.items()}, "draws": draws,
            "within": {c: within(c) for c in sorted({t[0] for t in terms})}}


def datasets():
    """{name: (family, contrast weights by cell, reference cell for the relative margin, info)}."""
    MM.mkdir(parents=True, exist_ok=True)
    out = {}
    tests4 = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")
    unlock_w = {"u|test_known19": 1, "u|test_known19_mask": -1, "u|test_known25": -1, "u|test_known25_mask": 1}
    for tag in SIX:
        cell = r18_s.trained_cell(tag)
        n19, m19, s = paired(tag, cell, "test_known19", "test_known19_mask")
        r = {"test_known19": n19, "test_known19_mask": m19, "test_known25": arm(tag, cell, "test_known25", s),
             "test_known25_mask": arm(tag, cell, "test_known25_mask", s)}
        terms = [(f"u|{t}", "u", "main", s, r[t], t) for t in tests4]
        form = lambda c: "hidden" if c.endswith("_mask") else "shown"
        out[f"unlock_{tag}"] = ("unlock", unlock_w, None, write(f"unlock_{tag}", terms, form))
        rd = {t: [r19_s.runs19(tag, f"rd_lt_{k}_real", t, (42,)) for k in range(1, 6)] for t in tests4}
        if all(x for v in rd.values() for x in v):
            more = [(f"u|{t}", "u", f"rd{k + 1}", (42,), rd[t][k], t) for t in tests4 for k in range(5)]
            out[f"unlockdraws_{tag}"] = ("unlock", unlock_w, None, write(f"unlockdraws_{tag}", terms + more, form, draws=True))
        for sy, fam in (("19", "gap19"), ("25", "gap25")):
            t = f"test_known{sy}"
            terms = [(f"{c}|{t}", c, "main", S5, arm(tag, c, t, S5), t) for c in ("known_real", "known_fake")]
            out[f"{fam}_{tag}"] = (fam, {f"known_real|{t}": 1, f"known_fake|{t}": -1}, f"known_fake|{t}",
                                   write(f"{fam}_{tag}", terms, lambda c: c.split("|")[0]))
    for tag in r19_s.BIG:
        terms = []
        for sy in ("19", "25"):
            for c in ("big_known_real", "big_after_real"):
                a = r19_s.old200(tag, c, f"test_known{sy}", S5)
                b = r19_s.x_runs(tag, c, f"test_x{sy}", S5)
                rs = [{**x, **y} for x, y in zip(a, b)]
                terms.append((f"{c}|{sy}", c, "main", S5, rs, f"test_known{sy}"))
        w = {"big_known_real|19": 1, "big_after_real|19": -1, "big_known_real|25": -1, "big_after_real|25": 1}
        out[f"infl_{tag}"] = ("inflation", w, None, write(f"infl_{tag}", terms, lambda c: c.split("|")[0]))
    for k, (_, w, _, _) in out.items():
        with open(MM / f"{k}_L.csv", "w", newline="") as f:
            x = csv.writer(f)
            x.writerow(["cell", "weight"])
            x.writerows(w.items())
    return out


# ---------------------------------------------------------------------------------------------------------------
# Fits (R) and the contrasts
# ---------------------------------------------------------------------------------------------------------------
def fit(rscript, ds):
    p = subprocess.run([rscript, str(HERE / "glmm_ph.R"), str(MM), ds], capture_output=True, text=True)
    (MM / f"{ds}.log").write_text(p.stdout + p.stderr)
    if p.returncode:
        raise RuntimeError(f"{ds}: {p.stderr[-2000:]}")


def read_fit(ds, kind=""):
    b = {r["cell"]: float(r["est"]) for r in csv.DictReader(open(MM / f"{ds}{kind}_fixef.csv"))}
    names = list(b)
    V = np.array([[float(r[c]) for c in names] for r in csv.DictReader(open(MM / f"{ds}{kind}_vcov.csv"))])
    re = {(r["grp"], r["var1"]): float(r["sd"]) for r in csv.DictReader(open(MM / f"{ds}{kind}_re.csv")) if r["var2"] in ("", "NA")}
    return b, names, V, re


GH_Z, GH_W = np.polynomial.hermite_e.hermegauss(60)
GH_W = GH_W / GH_W.sum()
expit = lambda x: 1 / (1 + np.exp(-x))
logit = lambda p: math.log(p / (1 - p))


def observed(ds):
    acc = {}
    for r in csv.DictReader(open(MM / f"{ds}.csv")):
        acc.setdefault(r["cell"], []).append(int(r["y"]))
    return {c: 100 * float(np.mean(v)) for c, v in acc.items()}


def logistic(ds, weights, within, obs, kind=""):
    b, names, V, re = read_fit(ds, kind)
    info = next(csv.DictReader(open(MM / f"{ds}{kind}_info.csv")))
    other = sum(v ** 2 for (g, _), v in re.items() if g != "match")
    msd = lambda c: re[("match", "(Intercept)")] if ("match", "(Intercept)") in re else re[("match", f"within{within[c]}")]
    sd = np.array([math.sqrt(other + msd(c) ** 2) for c in names])
    beta = np.array([b[c] for c in names])
    wv = np.array([weights.get(c, 0.0) for c in names])
    est, se = float(wv @ beta), float(math.sqrt(wv @ V @ wv))
    marg = (expit(beta[:, None] + sd[:, None] * GH_Z)) @ GH_W
    return {"log_odds": est, "se": se, "p": float(2 * stats.norm.sf(abs(est / se))), "ci95": [est - 1.959964 * se, est + 1.959964 * se],
            "ci90": [est - 1.644854 * se, est + 1.644854 * se],
            "typical_match_pct": {c: 100 * float(expit(x)) for c, x in zip(names, beta)},
            "marginal_pct": {c: 100 * float(x) for c, x in zip(names, marg)},
            "marginal_contrast": 100 * float(wv @ marg), "observed_contrast": sum(weights[c] * obs[c] for c in weights),
            "random_effect_sds": {f"{g} {v}".strip(): x for (g, v), x in re.items()},
            "fit": {"singular": info["singular"] == "TRUE", "converged": info["converged"] == "TRUE", "n": int(info["n"]),
                    "formula": info["formula"], "warnings": info["warn"]}}


def linear(ds, weights, obs):
    b, names, V, re = read_fit(ds, "_lmm")
    c = next(csv.DictReader(open(MM / f"{ds}_lmm_contrast.csv")))
    est, se = 100 * float(c["est"]), 100 * float(c["se"])
    df = float(c["df"]) if c["df"] not in ("NA", "") else None
    q = (lambda a: stats.t.ppf(a, df)) if df else stats.norm.ppf
    tail = (lambda z: stats.t.sf(z, df)) if df else stats.norm.sf
    return {"point": est, "se": se, "df": df, "p": float(2 * tail(abs(est / se))),
            "ci95": [est - q(0.975) * se, est + q(0.975) * se], "ci90": [est - q(0.95) * se, est + q(0.95) * se],
            "cells_pct": {k: 100 * v for k, v in b.items()}, "observed_contrast": sum(weights[k] * obs[k] for k in weights),
            "random_effect_sds_pts": {f"{g} {v}".strip(): 100 * x for (g, v), x in re.items()},
            "fit": {"singular": c["singular"] == "TRUE", "lmerTest": c["lmerTest"] == "TRUE", "warnings": c["warn"]}}


def tost_linear(e, m):
    """Two one-sided tests at margin m points: p is the larger one-sided p; equivalent iff the 90% interval is inside."""
    tail = (lambda z: stats.t.sf(z, e["df"])) if e["df"] else stats.norm.sf
    p = max(tail((e["point"] + m) / e["se"]), tail((m - e["point"]) / e["se"]))
    return {"margin_pts": m, "p": float(p), "inside_90": bool(-m < e["ci90"][0] and e["ci90"][1] < m)}


def tost_logistic(e, m, ref_pct):
    """The margin m points around the reference arm's observed accuracy, carried to the log-odds scale."""
    p0 = ref_pct / 100
    lo, hi = logit(max(p0 - m / 100, 1e-4)) - logit(p0), logit(min(p0 + m / 100, 1 - 1e-4)) - logit(p0)
    z = lambda x: (e["log_odds"] - x) / e["se"]
    p = max(stats.norm.sf(z(lo)), stats.norm.cdf(z(hi)))
    return {"margin_pts": m, "bounds_log_odds": [lo, hi], "p": float(p), "inside_90": bool(lo < e["ci90"][0] and e["ci90"][1] < hi)}


# ---------------------------------------------------------------------------------------------------------------
# The paper's procedures beside each row
# ---------------------------------------------------------------------------------------------------------------
def sensitivity():
    R18 = json.load(open(HERE / "r18_s.json"))["clubs"]
    R19 = json.load(open(HERE / "r19_s.json"))
    pick = lambda x: {k: {"point": x["point"], "ci95": x[k]["ci95"], "ci90": x[k].get("ci90"), "p": x[k]["p"]} for k in ("match", "club_t", "club")}
    out = {}
    for tag in SIX:
        out[f"unlock_{tag}"] = pick(R18["net_unlock_reference_arm"]["tests"][tag])
        out[f"gap19_{tag}"] = pick(R18["gap_2019_20"]["tests"][tag])
        out[f"gap25_{tag}"] = pick(R18["family_27"]["tests"][f"F3 after-cutoff twin {NAMES[tag]}"])
    for tag in ("l31i", "mi", "g2i"):
        x = R19["item4"][tag]["lt"]["net_unlock"]
        out[f"unlockdraws_{tag}"] = {"club_t": {"point": x["point"], "ci95": x["club_t"]["ci95"], "p": x["club_t"]["p"]},
                                     "note": "the five redraws alone (seed 42), round 19 item 4"}
    for tag in r19_s.BIG:
        x = R19["item59"]["inflation_380_five_seeds"][tag]
        out[f"infl_{tag}"] = {k: {"point": x["point"], "ci95": x[k]["ci95"], "p": x[k]["p"]} for k in ("match", "club_t") if k in x}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*", default=None, help="fit only these datasets (a pilot); writes rerun/glmm_ph/pilot.json")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    D = datasets()
    names = [k for k in D if args.only is None or k in args.only]
    with ThreadPoolExecutor(args.jobs) as ex:
        list(ex.map(lambda ds: fit(args.rscript, ds), names))
    sens = sensitivity()
    rows = {}
    for k in names:
        fam, w, ref, info = D[k]
        obs = observed(k)
        rows[k] = {"family": fam, "data": info, "weights": w, "cells_observed_pct": obs, "linear": linear(k, w, obs),
                   "logistic": logistic(k, w, info["within"], obs), "logistic_one_match_intercept": logistic(k, w, info["within"], obs, "_glmm0"),
                   "paper_procedures": sens.get(k)}
        if ref:
            rows[k]["reference_pct"] = obs[ref]
    out = {"status": STATUS, "definitions": __doc__, "rows": rows}
    if args.only is None:
        rej = {}
        for tag in SIX:
            rej[f"unlock {NAMES[tag]}"] = f"unlockdraws_{tag}" if f"unlockdraws_{tag}" in rows else f"unlock_{tag}"
            rej[f"gap 2019-20 {NAMES[tag]}"] = f"gap19_{tag}"
        for tag in r19_s.BIG:
            rej[f"inflation 2,000 matches {NAMES[tag]}"] = f"infl_{tag}"
        fams = {}
        for model in ("linear", "logistic", "logistic_one_match_intercept"):
            h = holm({k: rows[v][model]["p"] for k, v in rej.items()})
            fams[model] = {k: {"dataset": v, "p": rows[v][model]["p"], "p_holm": h[k]["p_holm"], "reject": h[k]["reject"],
                               **({"point": rows[v]["linear"]["point"], "ci95": rows[v]["linear"]["ci95"]} if model == "linear"
                                  else {"log_odds": rows[v][model]["log_odds"], "marginal_contrast": rows[v][model]["marginal_contrast"]})} for k, v in rej.items()}
        out["rejection_family"] = fams
        eq = {f"gap 2025-26 {NAMES[t]}": f"gap25_{t}" for t in SIX}
        efam = {}
        for model, tost in (("linear", lambda e, m, r: tost_linear(e, m)), ("logistic", tost_logistic),
                            ("logistic_one_match_intercept", tost_logistic)):
            efam[model] = {}
            for lab, mf in [(f"+-{x:g}", lambda r, x=x: x) for x in MARGINS] + [("+-25% relative", lambda r: RELATIVE * r)]:
                t = {k: tost(rows[v][model], mf(rows[v]["reference_pct"]), rows[v]["reference_pct"]) for k, v in eq.items()}
                h = holm({k: x["p"] for k, x in t.items()})
                efam[model][lab] = {k: {**t[k], "p_holm": h[k]["p_holm"], "equivalent": h[k]["reject"]} for k in t}
        out["equivalence_family"] = {"tests": {k: {"dataset": v, "point": rows[v]["linear"]["point"], "ci90": rows[v]["linear"]["ci90"],
                                                   "fake_pct": rows[v]["reference_pct"], "relative_margin_pts": RELATIVE * rows[v]["reference_pct"]}
                                               for k, v in eq.items()}, "margins": efam}
        out["summary"] = {m: {"rejection_n": len(rej), "rejection_holds": sum(v["reject"] for v in fams[m].values()),
                              "rejection_fails": sorted(k for k, v in fams[m].items() if not v["reject"]),
                              **{f"equivalent {lab}": sorted(k for k, v in efam[m][lab].items() if v["equivalent"]) for lab in efam[m]}}
                          for m in ("linear", "logistic", "logistic_one_match_intercept")}
    f = HERE / "glmm_ph.json" if args.only is None else MM / "pilot.json"
    f.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    for k, v in rows.items():
        L, G = v["linear"], v["logistic"]
        print(k, "linear", round(L["point"], 2), [round(x, 2) for x in L["ci95"]], f"p={L['p']:.2g}", f"df={L['df']}",
              "| logistic", round(G["log_odds"], 2), f"p={G['p']:.2g}", "marginal", round(G["marginal_contrast"], 1),
              "observed", round(G["observed_contrast"], 1), "singular" if G["fit"]["singular"] else "", flush=True)
    if "summary" in out:
        print(json.dumps(out["summary"], indent=1))


if __name__ == "__main__":
    main()
