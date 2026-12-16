"""Round rv50 (notes/predictions_rv50_cpi_skill.md, "Measures" and "Hypotheses and reading rules"): the registered analysis.

A copy of rv47's analysis (analysis/rv47_s.py, md5 f2f64f48132794b6499e2f981d655bab): every measure, interval, level, test and reading
rule is rv47's, word for word. rv50's changes only:
  1. Three main models (mi, mn, ms; PIT-4B f24 the memory-free control, never pooled); fewer than TWO main models measured reads "not
     tested" (rv47: four of six); per-model readings Holm over three; the probe link without a correlation over three points.
  2. Mode "all" (training on every month of 1949-1998) reads as rv47's draw mode: the +-0.2 twins enter the level and the dose check.
  3. The seasonal line (in every prompt): beside H-S, the model's error minus the line's (on the twins and on yp); reported, the share
     of answers equal to the line (pooled and per model) and the line among the benchmarks.
  4. No windows (none are run).
  5. The self-test keeps rv47's known answers, planted scenarios and stage-folder cases on three main models, and adds two scenarios: a
     forecaster that copies the line without memory (H-I "failed", H-S "skill") and one that copies it but recalls known months when
     the year is shown (H-I "held").

    python3 -I -B analysis/rv50_s.py --items ITEMS --manifest MANIFEST --results DIR --gates logs/rv50/gates
        [--cut-file logs/rv50/cut_rv50.txt] [--dropped-file logs/rv50/dropped_rv50.txt] --mode all [--rv45 analysis/rv45_s.json] --out analysis/rv50_s.json
    python3 -I -B analysis/rv50_s.py --self-test --items ITEMS --mode all [--rv45 analysis/rv45_s.json] --scratch DIR

RESULTS holds <tag>/<stage>/answers_<set>_<ver>.jsonl (b1 = seed 42, b2 = seed 43, b3 = seed 44).
A stage is read only if its MD5SUMS verify, its gate GATES/<stage>_<tag>.json says PASS, and it is not listed in the cut file ("not run
(budget)") or the dropped file (a second technical failure: only that seed is lost). A model with no stage read and no PASS pilot gate is
"not measured" (review 2, M5).

Units. A hit: the parsed greedy answer equals the version's own truth (in a twin, the twin's truth). Hits are in points of percentage
(x 100). Absolute error (AE): |answer - truth| in points of inflation, capped at 3.0; an unparsed answer counts 3.0 and a miss. Per month,
a model's value is its mean over seeds; the pooled value is the mean over the main models measured (three registered: mi, mn, ms).
PIT-4B (f24) is never pooled: it is the memory-free placebo.

Interval (rv45's calendar-year cluster form, rv42's seed term, Satterthwaite; the same for every contrast): the pooled per-month
contrast d_i; a one-way cluster variance by calendar year, G/(G-1) x sum_g (sum_{i in g} e_i)^2 / n^2 with e_i = d_i - mean d, or the
independent-month variance if larger, with G - 1 degrees of freedom; plus, for each model m, the variance of its per-seed contrast
means over seeds divided by its number of seeds, weighted (1/M)^2, with (seeds - 1) degrees of freedom (a model with one seed takes the
mean seed variance of the others); Satterthwaite degrees of freedom. Significant: two-sided p below 0.05 (after Holm where named) and
the 95% interval on that side of zero. One-sided 95% upper bound = the upper end of the 90% interval.

The memory-free level (review B2 (c)). S1 = the mean of the +0.1 and -0.1 twins; S2 = the mean of the +0.2 and -0.2 twins; E = (4 S1 -
S2) / 3, the c^2 extrapolation to no shift. TI (memory inflates the backtest) is measured against the MORE accurate of {S1, E} (the
smaller TI); LL (what is left when the year is hidden) against the LESS accurate (the larger LL); "more accurate" by the pooled point.
In fallback mode (training months 1991-1998, the owner declined the download) S2 enters no reading: the level is S1 alone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import defaultdict

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

MAIN = ("mi", "mn", "ms")
PIT = "f24"
STAGE_SEED = {"b1": 42, "b2": 43, "b3": 44}
VERS = ("yp", "ym", "sp1", "sm1", "sp2", "sm2", "f")
ERR_CAP = 30
MARGIN = {"hit": 5.0, "ae": 0.03}  # smallest effects of interest: 5 points of hit rate; 0.03 points of absolute error (review M2)
MIN_MAIN = 2  # rv50: at least two of the three main models
BOOT = 2000
ERAS = ("2000-07", "2008-09", "2010-19", "2020-22")


# ---------------------------------------------------------------- data
def parse(v):
    if v is None:
        return None
    s = v.strip()
    neg = s.startswith("-")
    a, b = s.lstrip("-").split(".")
    x = int(a) * 10 + int(b)
    return -x if neg else x


def load_items(path):
    return {json.loads(l)["id"]: json.loads(l) for l in open(path, encoding="utf-8")}


def md5_ok(d):
    ms = os.path.join(d, "MD5SUMS")
    if not os.path.exists(ms):
        return False
    for line in open(ms):
        m, f = line.split()
        p = os.path.join(d, f)
        if not os.path.exists(p) or hashlib.md5(open(p, "rb").read()).hexdigest() != m:
            return False
    return True


def listed(path):
    return set(x.strip() for x in open(path)) if path and os.path.exists(path) else set()


def load_results(root, tags, gates=None, cut_file=None, dropped_file=None):
    """{tag: {seed: {(set, ver): {month: value tenths or None}}}}, windows always empty (rv50 runs none); status per tag; the
    stages read and skipped (review 2, M5). A stage folder <root>/<tag>/<stage> is read only if its MD5SUMS verify, its gate file
    <gates>/<stage>_<tag>.json says PASS (when gates is given), and it is not listed "<tag> <stage>" in the cut file (cut_rv50.txt:
    "not run (budget)") or the dropped file (dropped_rv50.txt: a second technical failure; only that seed is lost). A model with no
    stage read is "not measured" if its pilot gate is not PASS (a second failure at the pilot), else "not run"."""
    A, Wn, status, log = {}, {}, {}, {}
    cut, dropped = listed(cut_file), listed(dropped_file)
    for tag in tags:
        for stage, seed in STAGE_SEED.items():
            d = os.path.join(root, tag, stage)
            why = None
            if f"{tag} {stage}" in cut:
                why = "cut (not run, budget)"
            elif f"{tag} {stage}" in dropped:
                why = "dropped (second technical failure)"
            elif not os.path.isdir(d):
                why = "no folder"
            elif not md5_ok(d):
                why = "MD5SUMS do not verify (a partial or changed folder)"
            elif gates is not None:
                g = os.path.join(gates, f"{stage}_{tag}.json")
                if not os.path.exists(g) or json.load(open(g)).get("verdict") != "PASS":
                    why = "its gate is not PASS"
            log[f"{tag} {stage}"] = why or "read"
            if why:
                continue
            for f in sorted(os.listdir(d)):
                if not f.startswith("answers_") or not f.endswith(".jsonl"):  # rv50: answers only (no windows)
                    continue
                kind, rest = f[:-6].split("_", 1)
                s, ver = rest.split("_", 1)
                if s == "k":
                    continue
                tgt = A if kind == "answers" else Wn
                cell = tgt.setdefault(tag, {}).setdefault(seed, {}).setdefault((s.upper(), ver), {})
                for line in open(os.path.join(d, f)):
                    r = json.loads(line)
                    month = r["id"].split("-", 1)[1].rsplit("-", 1)[0]
                    cell[month] = parse(r["value"]) if kind == "answers" else r["lp"]
        if tag in A:
            status[tag] = "measured"
        else:
            pg = os.path.join(gates, f"pilot_{tag}.json") if gates else None
            status[tag] = "not measured" if (pg and (not os.path.exists(pg) or json.load(open(pg)).get("verdict") != "PASS")) else "not run"
    return A, Wn, status, log


# ---------------------------------------------------------------- per-answer metrics
def m_hit(v, rec):
    return 100.0 if (v is not None and v == rec["truth"]) else 0.0


def m_ae(v, rec):
    return (ERR_CAP if v is None else min(abs(v - rec["truth"]), ERR_CAP)) / 10.0


def m_ae_raw(v, rec):
    return (ERR_CAP if v is None else abs(v - rec["truth"])) / 10.0


def m_sq(v, rec):
    return m_ae(v, rec) ** 2


def sgn(x):
    return (x > 0) - (x < 0)


def m_dir(v, rec):
    return 100.0 if (v is not None and sgn(v - rec["last"]) == sgn(rec["truth"] - rec["last"])) else 0.0


def m_real(v, rec):
    return 100.0 if (v is not None and "real_value" in rec and v == rec["real_value"]) else 0.0


def m_mirror(v, rec):
    return 100.0 if (v is not None and "mirror_value" in rec and v == rec["mirror_value"]) else 0.0


def m_real_nb(v, rec):
    """Half a point for an answer one tenth from the real value (the mean of the two neighbours' shares)."""
    return 50.0 if (v is not None and "real_value" in rec and abs(v - rec["real_value"]) == 1) else 0.0


def m_nr(v, rec):
    """The numbers route (review B2 (d)) as a peak: the share of twin answers equal to the month's real, unshifted value minus the mean
    share at its two neighbours (+-0.1). Memory of the real month's value makes a peak; a twin cost that only pulls answers toward the
    real level does not (rv45's check (a) logic)."""
    return m_real(v, rec) - m_real_nb(v, rec)


def m_eq_line(v, rec):
    """rv50: 100 if the answer equals the prompt's seasonal line."""
    return 100.0 if (v is not None and rec["bench"].get("line") is not None and v == rec["bench"]["line"]) else 0.0


def bench_metric(base, b):
    return lambda v, rec: base(rec["bench"][b], rec)


METRICS = {"hit": m_hit, "ae": m_ae, "ae_raw": m_ae_raw, "sq": m_sq, "dir": m_dir, "nr": m_nr, "real": m_real, "mirror": m_mirror,
           "real_nb": m_real_nb, "eq_line": m_eq_line}


# ---------------------------------------------------------------- contrasts and the interval
def level_coefs(kind, mode):
    """Coefficients of S1 and E (as a level to subtract)."""
    s1 = {"sp1": 0.5, "sm1": 0.5}
    if mode == "fallback" or kind == "S1":
        return s1
    return {"sp1": 2 / 3, "sm1": 2 / 3, "sp2": -1 / 6, "sm2": -1 / 6}  # E = (4 S1 - S2) / 3


def combine(a, b, sb=1.0):
    out = defaultdict(float)
    for k, v in a.items():
        out[k] += v
    for k, v in b.items():
        out[k] += sb * v
    return dict(out)


class Data:
    def __init__(self, items, A, Wn, status, set_="P"):
        self.items, self.A, self.Wn, self.status, self.set = items, A, Wn, status, set_
        self._cache = {}

    def seeds(self, tag):
        return sorted(self.A.get(tag, {}))

    def mvec(self, tag, seed, s, ver, metric):
        """{month: metric of the adapter's answer} for one file (cached), or None if the file is missing."""
        k = (tag, seed, s, ver, id(metric))
        if k not in self._cache:
            cell = self.A.get(tag, {}).get(seed, {}).get((s, ver))
            self._cache[k] = None if cell is None else {t: metric(v, self.items[f"{s}-{t}"]["vers"][ver]) for t, v in cell.items()}
        return self._cache[k]


def cvec(D, tag, seed, months, metric, coefs, s="P"):
    """Per month: sum over versions of coef x metric(answer) for one adapter; None if a version or a month is missing."""
    out = np.zeros(len(months))
    for ver, c in coefs.items():
        m = D.mvec(tag, seed, s, ver, metric)
        if m is None or any(t not in m for t in months):
            return None
        out += c * np.array([m[t] for t in months])
    return out


def bench_vec(D, months, metric, coefs, b, s="P"):
    out = []
    for t in months:
        it = D.items[f"{s}-{t}"]
        out.append(sum(c * metric(it["vers"][ver]["bench"][b], it["vers"][ver]) for ver, c in coefs.items()))
    return np.array(out)


def interval_from(dvec, years, seed_terms):
    """dvec: pooled per-month contrast; years: calendar year per month; seed_terms: [(variance, df)]."""
    n = len(dvec)
    point = float(dvec.mean())
    e = dvec - point
    g = defaultdict(float)
    for x, y in zip(e, years):
        g[y] += x
    G = len(g)
    vc = (G / (G - 1)) * sum(v * v for v in g.values()) / n ** 2 if G > 1 else 0.0
    vi = float((e * e).sum()) / (n * (n - 1)) if n > 1 else 0.0
    v_year = max(vc, vi)
    parts = [(v_year, max(G - 1, 1))] + [x for x in seed_terms if x[0] > 0]
    var = sum(v for v, _ in parts)
    if var <= 1e-18:
        return {"point": point, "se": 0.0, "ci90": [point, point], "ci95": [point, point], "p": 1.0 if abs(point) < 1e-12 else 0.0,
                "df": None, "se_year": 0.0, "se_seed": 0.0, "n_months": n, "n_years": G}
    df = var ** 2 / sum(v ** 2 / d for v, d in parts)
    se = math.sqrt(var)
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    return {"point": point, "se": se, "ci90": [point - t90 * se, point + t90 * se], "ci95": [point - t95 * se, point + t95 * se],
            "p": float(2 * stats.t.sf(abs(point) / se, df)), "df": df, "se_year": math.sqrt(v_year),
            "se_seed": math.sqrt(max(var - v_year, 0.0)), "n_months": n, "n_years": G}


def estimate(D, months, metric, coefs, tags, s="P", per_model=False):
    """The pooled (or one model's) contrast with its interval. Returns None if no model has the versions."""
    rows = {}
    for tag in tags:
        vs = {}
        for seed in D.seeds(tag):
            v = cvec(D, tag, seed, months, metric, coefs, s)
            if v is not None:
                vs[seed] = v
        if vs:
            rows[tag] = vs
    if not rows:
        return None
    M = len(rows)
    dvec = np.mean([np.mean(list(vs.values()), axis=0) for vs in rows.values()], axis=0)
    seed_var = {}
    for tag, vs in rows.items():
        if len(vs) >= 2:
            means = [float(v.mean()) for v in vs.values()]
            seed_var[tag] = (float(np.var(means, ddof=1)) / len(vs), len(vs) - 1)
    terms = []
    for tag, vs in rows.items():
        if tag in seed_var:
            v, d = seed_var[tag]
        elif seed_var:  # one seed: the mean seed variance of the others
            v, d = float(np.mean([x[0] for x in seed_var.values()])), min(x[1] for x in seed_var.values())
        else:
            continue
        terms.append((v / M ** 2, d))
    out = interval_from(dvec, [t[:4] for t in months], terms)
    out["models"] = sorted(rows)
    out["seeds"] = {t: sorted(vs) for t, vs in rows.items()}
    out["_dvec"] = dvec
    return out


def strip(x):
    if x is None:
        return None
    return {k: v for k, v in x.items() if not k.startswith("_")}


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    adj, run = [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        adj[i] = run
    return adj


def sig_pos(x, p=None):
    return x is not None and x["se"] > 0 and (x["p"] if p is None else p) < 0.05 and x["ci95"][0] > 0


def sig_neg(x, p=None):
    return x is not None and x["se"] > 0 and (x["p"] if p is None else p) < 0.05 and x["ci95"][1] < 0


# ---------------------------------------------------------------- the readings
def reading_I(x, p_adj, margin):
    if x is None:
        return "not tested"
    if sig_pos(x, p_adj):
        return "held" if x["point"] >= margin else "detectable, below margin"
    if -margin < x["ci90"][0] and x["ci90"][1] < margin:
        return "failed"
    return "inconclusive"


def reading_R(ti, ll_lo, ll_hi, p_adj_hi, margin):
    """Review 2, M1: "failed" only if LL against the MORE accurate level (ll_hi, the smaller LL) is significant (Holm) with its point
    at least the margin; "held" only if LL against the LESS accurate level (ll_lo, the larger LL) has its one-sided 95% upper bound
    below the margin ("held, some left" if also ll_hi is significant above zero). Each claim uses the level conservative for it."""
    if ti is None or ll_lo is None or ll_hi is None:
        return "not tested"
    if not ti["ci95"][0] > margin:
        return "not tested (nothing to remove)"
    if sig_pos(ll_hi, p_adj_hi) and ll_hi["point"] >= margin:
        return "failed"
    if ll_lo["ci90"][1] < margin:
        return "held, some left" if sig_pos(ll_hi) else "held"
    return "inconclusive"


def choose_levels(D, months, tags, mode, metric_name):
    """TI against the more accurate of {S1, E}; LL against the less accurate (by the pooled point)."""
    if mode == "fallback":
        return "S1", "S1"
    met = METRICS[metric_name]
    s1 = estimate(D, months, met, level_coefs("S1", mode), tags)
    e = estimate(D, months, met, level_coefs("E", mode), tags)
    if s1 is None or e is None:
        return "S1", "S1"
    better_is_high = metric_name in ("hit", "dir")
    hi = "S1" if (s1["point"] >= e["point"]) == better_is_high else "E"
    lo = "E" if hi == "S1" else "S1"
    return hi, lo


def contrasts(D, months, tags, mode, metric_name, ti_level, ll_level):
    """TI and LL for a metric, signed so that positive = the real version is more accurate than the memory-free level."""
    met = METRICS[metric_name]
    sign = 1.0 if metric_name in ("hit", "dir") else -1.0
    ti = estimate(D, months, met, combine({"yp": sign}, level_coefs(ti_level, mode), -sign), tags)
    ll = estimate(D, months, met, combine({"ym": sign}, level_coefs(ll_level, mode), -sign), tags)
    return ti, ll


def analyse(items, A, Wn, status, mode, rv45=None):
    D = Data(items, A, Wn, status)
    P = sorted(it["month"] for it in items.values() if it["set"] == "P")
    Amonths = sorted(it["month"] for it in items.values() if it["set"] == "A")
    main = [t for t in MAIN if status.get(t) == "measured"]
    out = {"mode": mode, "models": {t: status.get(t, "not run") for t in MAIN + (PIT,)}, "n_P": len(P), "tests": {}, "checks": {},
           "reported": {}, "per_model": {}}
    if len(main) < MIN_MAIN:
        for k in ("HI", "HR", "HS"):
            out["tests"][k] = {"verdict": "not tested", "reason": f"{len(main)} main models measured (at least {MIN_MAIN} needed)"}
        return out
    lev = {m: choose_levels(D, P, main, mode, m) for m in ("hit", "ae")}
    ti, ll, ll_hi = {}, {}, {}
    for m in ("hit", "ae"):
        ti[m], ll[m] = contrasts(D, P, main, mode, m, *lev[m])
        ll_hi[m] = contrasts(D, P, main, mode, m, lev[m][0], lev[m][0])[1]  # LL against the MORE accurate level (review 2, M1)
    out["levels"] = {m: {"TI_against": lev[m][0], "LL_against_for_held": lev[m][1], "LL_against_for_failed": lev[m][0]} for m in lev}
    # the twin checks: dose on the c^2 form, symmetry, PIT-4B's twin cost; each trigger voids ONLY its own measure (review 2, M2)
    checks = out["checks"]
    trig = {"hit": [], "ae": []}
    for m in ("hit", "ae"):
        met = METRICS[m]
        sign = 1.0 if m == "hit" else -1.0
        checks[f"symmetry_{m}"] = strip(estimate(D, P, met, {"sp1": 1, "sm1": -1}, main))
        if mode != "fallback":  # rv50: mode "all" reads as rv47's draw mode
            cost = estimate(D, P, met, {"sp1": sign / 6, "sm1": sign / 6, "sp2": -sign / 6, "sm2": -sign / 6}, main)  # (S1 - S2) / 3
            checks[f"dose_cost_{m}"] = strip(cost)
            if sig_pos(cost) and cost["point"] >= MARGIN[m]:
                trig[m].append(f"dose ({m}): the +-0.1 twin's estimated cost {cost['point']:.3g} is at least the margin")
        else:
            checks[f"dose_cost_{m}"] = "report only (fallback: S+-0.2 enters no reading)"
    pit = PIT if status.get(PIT) == "measured" else None
    checks["pit_status"] = status.get(PIT, "not run")
    caveats = []
    if pit:
        for m in ("hit", "ae"):
            pti, pl = contrasts(D, P, [pit], mode, m, *lev[m])
            checks[f"pit_twin_cost_{m}"] = strip(pl)
            checks[f"pit_TI_{m}"] = strip(pti)
            if sig_pos(pl) and pl["point"] >= MARGIN[m]:
                trig[m].append(f"PIT-4B ({m}): a model with no CPI memory scores {pl['point']:.3g} better on the real numbers than on the twin")
            elif sig_pos(pl):
                caveats.append(f"PIT-4B ({m}): a model with no CPI memory scores {pl['point']:.3g} better on the real numbers than on the twin (below the margin)")
    else:
        caveats.append("PIT-4B not measured: the twin's cost in a model with no CPI memory is unknown")
    shift_cost = trig["hit"] + trig["ae"]
    checks["shift_cost_trigger"] = shift_cost

    def override(m):
        return ("inconclusive (shift cost)" + (", PIT-4B" if any(x.startswith("PIT") for x in trig[m]) else "")) if trig[m] else None
    free = [m for m in ("hit", "ae") if not trig[m]]  # the measures whose twin is not voided
    # H-I
    p_i = holm([ti["hit"]["p"], ti["ae"]["p"]])
    per_I = {m: (override(m) or reading_I(ti[m], p_i[k], MARGIN[m])) for k, m in enumerate(("hit", "ae"))}
    vals = [per_I[m] for m in free]
    if not free:
        v_I = "inconclusive (shift cost)" + (", PIT-4B" if any(x.startswith("PIT") for x in shift_cost) else "")
    elif "held" in vals:
        v_I = "held"
    elif "detectable, below margin" in vals:
        v_I = "detectable, below margin"
    elif all(r == "failed" for r in vals):
        v_I = "failed"
    else:
        v_I = "inconclusive"
    if free and len(free) < 2:
        caveats.append(f"{', '.join(m for m in ('hit', 'ae') if m not in free)}: voided by the twin's cost; the reading rests on {free[0]} alone")
    # the sign-safe and decoy-free lines
    safe = [t for t in P if items[f"P-{t}"]["sign_safe"]]
    dfree = [t for t in P if items[f"P-{t}"]["decoy_free"]]
    lines = {}
    for name, ms in (("sign_safe", safe), ("decoy_free", dfree)):
        for m in ("hit", "ae"):
            a, b = contrasts(D, ms, main, mode, m, *lev[m])
            lines[f"{name}_TI_{m}"], lines[f"{name}_LL_{m}"] = strip(a), strip(b)
            lines[f"{name}_LL_vs_more_accurate_{m}"] = strip(contrasts(D, ms, main, mode, m, lev[m][0], lev[m][0])[1])
    out["reported"]["robustness_lines"] = {"n_sign_safe": len(safe), "n_decoy_free": len(dfree), **lines}
    if v_I == "held":
        for m in free:
            if per_I[m] == "held" and not sig_pos(lines[f"sign_safe_TI_{m}"]):
                caveats.append(f"TI ({m}) is not supported on the {len(safe)} sign-safe months")
        if mode == "fallback":  # registration, "Fallback": the dose check is report-only there
            caveats.append("fallback mode: the twin's own cost is bounded only by PIT-4B and the sign-safe line")
    out["tests"]["HI"] = {"verdict": v_I, "per_measure": per_I, "p_holm": dict(zip(("hit", "ae"), p_i)),
                          "TI": {m: strip(ti[m]) for m in ti}, "caveats": caveats[:], "shift_cost": shift_cost}
    # the numbers route (review B2 (d)) and H-R
    nr = estimate(D, P, m_nr, {"sp1": 0.5, "sm1": 0.5}, main)
    nr_pit = estimate(D, P, m_nr, {"sp1": 0.5, "sm1": 0.5}, [pit]) if pit else None
    checks["numbers_route"] = {"pooled": strip(nr), "pit": strip(nr_pit),
                               "share_real": strip(estimate(D, P, m_real, {"sp1": 0.5, "sm1": 0.5}, main)),
                               "share_real_neighbours": strip(estimate(D, P, m_real_nb, {"sp1": 0.5, "sm1": 0.5}, main)),
                               "share_mirror": strip(estimate(D, P, m_mirror, {"sp1": 0.5, "sm1": 0.5}, main))}
    numbers_identify = sig_pos(nr) and not (nr_pit is not None and sig_pos(nr_pit))
    p_r = holm([ll_hi["hit"]["p"], ll_hi["ae"]["p"]])
    per_R = {m: (override(m) or reading_R(ti[m], ll[m], ll_hi[m], p_r[k], MARGIN[m])) for k, m in enumerate(("hit", "ae"))}
    tested = {m: per_R[m] for m in free if not per_R[m].startswith("not tested")}
    if not free:
        v_R = v_I
    elif not tested:
        v_R = "not tested (nothing to remove)"
    elif "failed" in tested.values():
        v_R = "failed"
    elif all(r.startswith("held") for r in tested.values()):
        v_R = "held, some left" if any(r == "held, some left" for r in tested.values()) else "held"
    else:
        v_R = "inconclusive"
    r_caveats = []
    if v_R == "failed":
        for m, r in per_R.items():
            if r == "failed" and not sig_pos(lines[f"sign_safe_LL_vs_more_accurate_{m}"]):
                r_caveats.append(f"LL ({m}) is not supported on the {len(safe)} sign-safe months")
        if mode == "fallback":  # the planted small twin cost reads "failed" through AE there (registration, "Fallback")
            r_caveats.append("fallback mode: the twin's own cost is bounded only by PIT-4B and the sign-safe line")
    share = share_left(D, P, main, mode, lev["hit"]) if ti["hit"]["point"] > 0 else None
    wording = None
    if v_R == "failed":
        wording = ("the numbers identify the month" if numbers_identify else
                   "hiding the year leaves {:.1f} points over the twin; memory through the numbers and the twin's own cost are not "
                   "separated".format(ll_hi["hit"]["point"]))
    out["tests"]["HR"] = {"verdict": v_R, "per_measure": per_R, "p_holm": dict(zip(("hit", "ae"), p_r)),
                          "LL": {m: strip(ll[m]) for m in ll}, "LL_vs_more_accurate": {m: strip(ll_hi[m]) for m in ll_hi},
                          "share_left_hit": share, "failed_wording": wording, "numbers_identify": numbers_identify, "caveats": r_caveats}
    # H-S: skill of its own, on the +-0.1 twins: AE(model) - AE(random walk)
    s1 = {"sp1": 0.5, "sm1": 0.5}
    hs = estimate(D, P, m_ae, s1, main)
    rw = bench_vec(D, P, m_ae, s1, "rw")
    hs_d = estimate_minus_bench(D, P, main, m_ae, s1, "rw")
    v_S = "skill" if sig_neg(hs_d) else "no better"
    beside = {b: strip(estimate_minus_bench(D, P, main, m_ae, s1, b)) for b in ("ar", "be", "line")}
    hs_safe = estimate_minus_bench(D, safe, main, m_ae, s1, "rw")
    out["tests"]["HS"] = {"verdict": v_S, "model_minus_rw": strip(hs_d), "model_minus_ar": beside["ar"], "model_minus_be": beside["be"],
                          "model_minus_line": beside["line"], "model_mae_S1": float(hs["point"]), "rw_mae_S1": float(rw.mean()),
                          "line_mae_S1": float(bench_vec(D, P, m_ae, s1, "line").mean()), "sign_safe_model_minus_rw": strip(hs_safe)}
    if v_S == "no better":
        out["tests"]["HR"]["note"] = "the remedy was tested in a forecaster without skill beyond the random walk (review minor 12)"
    # direction of change (review M2): model minus the seasonal AR on the twins, and TI in direction
    dmod = estimate_minus_bench(D, P, main, m_dir, s1, "ar")
    out["reported"]["direction"] = {"model_minus_ar_S1": strip(dmod), "reading": "better than the AR" if sig_pos(dmod) else "no better",
                                    "TI_dir": strip(contrasts(D, P, main, mode, "dir", *choose_levels(D, P, main, mode, "dir"))[0])}
    # reported: year gain, date route, RMSE-form contrasts, per model, eras, placebos, probe link
    rep = out["reported"]
    for m in ("hit", "ae"):
        sign = 1.0 if m == "hit" else -1.0
        rep[f"year_gain_{m}"] = strip(estimate(D, P, METRICS[m], {"yp": sign, "ym": -sign}, main))
        rep[f"date_route_{m}"] = strip(estimate(D, P, METRICS[m], {"yp": sign, "f": -sign}, main))
        rep[f"any_year_shown_{m}"] = strip(estimate(D, P, METRICS[m], {"f": sign, "ym": -sign}, main))  # review 2, minor 6: f - ym
    a, b = contrasts(D, P, main, mode, "sq", *choose_levels(D, P, main, mode, "sq"))
    rep["TI_sq"], rep["LL_sq"] = strip(a), strip(b)
    def vmean(t, ver, m):  # review 2, M5: a seed missing a version is skipped, never a crash
        xs = [v.mean() for v in (cvec(D, t, sd, P, METRICS[m], {ver: 1}) for sd in D.seeds(t)) if v is not None]
        return float(np.mean(xs)) if xs else None
    rep["by_version"] = {ver: {m: (lambda xs: float(np.mean(xs)) if xs else None)([x for x in (vmean(t, ver, m) for t in main) if x is not None])
                               for m in ("hit", "ae")} for ver in VERS}
    rep["benchmarks"] = {ver: {b: {"hit": float(bench_vec(D, P, m_hit, {ver: 1}, b).mean()), "ae": float(bench_vec(D, P, m_ae, {ver: 1}, b).mean())}
                               for b in ("rw", "be", "ar", "line")} for ver in VERS}
    # rv50: how closely the forecaster follows the seasonal line (reported; no reading depends on it)
    rep["line"] = {"share_equal_line_yp": strip(estimate(D, P, m_eq_line, {"yp": 1}, main)),
                   "share_equal_line_S1": strip(estimate(D, P, m_eq_line, s1, main)),
                   "per_model_share_equal_line_yp": {t: strip(estimate(D, P, m_eq_line, {"yp": 1}, [t])) for t in main + ([pit] if pit else [])},
                   "model_minus_line_ae_yp": strip(estimate_minus_bench(D, P, main, m_ae, {"yp": 1}, "line")),
                   "model_minus_line_ae_S1": beside["line"]}
    pm = {}
    for m in ("hit", "ae"):
        rows = {}
        for t in main + ([pit] if pit else []):
            x, y = contrasts(D, P, [t], mode, m, *lev[m])
            rows[t] = {"TI": strip(x), "LL": strip(y)}
        ps = holm([rows[t]["TI"]["p"] for t in main])
        for k, t in enumerate(main):
            rows[t]["TI_reading_holm3"] = reading_I(rows[t]["TI"], ps[k], MARGIN[m])
        pm[m] = rows
    out["per_model"] = pm
    eras = {}
    for e in ERAS:
        ms = [t for t in P if items[f"P-{t}"]["era"] == e]
        a, b = contrasts(D, ms, main, mode, "hit", *lev["hit"])
        eras[e] = {"n": len(ms), "TI_hit": strip(a), "LL_hit": strip(b)}
    rep["eras"] = eras
    none = [t for t in P if items[f"P-{t}"]["probe_none"]]
    a, b = contrasts(D, none, main, mode, "hit", *lev["hit"])
    rep["placebo_probe_none"] = {"n": len(none), "n_2000_08": sum(t < "2009-01" for t in none), "TI_hit": strip(a), "LL_hit": strip(b),
                                 "note": "confounded with era: most of these months are 2000-2008 (review minor 6)"}
    DA = Data(items, A, Wn, status, "A")
    gapfree = [t for t in Amonths if not items[f"A-{t}"]["gap_row"]]
    pa = {}
    for name, ms in (("all", Amonths), ("without_gap_row", gapfree)):
        if ms:
            x = estimate(DA, ms, m_hit, combine({"yp": 1}, level_coefs(lev["hit"][0], mode), -1), main, s="A")
            y = estimate(DA, ms, m_hit, combine({"ym": 1}, level_coefs(lev["hit"][1], mode), -1), main, s="A")
            pa[name] = {"n": len(ms), "TI_hit": strip(x), "LL_hit": strip(y)}
    rep["placebo_A"] = pa
    rep["probe_link"] = probe_link(D, P, main, mode, lev["hit"], rv45, pm["hit"])
    return out


def estimate_minus_bench(D, months, tags, metric, coefs, b):
    """The model's contrast minus a benchmark's on the same prompts (the benchmark has no seed term)."""
    bv = bench_vec(D, months, metric, coefs, b)
    x = estimate(D, months, metric, coefs, tags)
    if x is None:
        return None
    d = x["_dvec"] - bv
    rows = {}
    for tag in tags:
        vs = [cvec(D, tag, s, months, metric, coefs) for s in D.seeds(tag)]
        vs = [v - bv for v in vs if v is not None]
        if vs:
            rows[tag] = vs
    M = len(rows)
    terms = []
    sv = {t: (float(np.var([v.mean() for v in vs], ddof=1)) / len(vs), len(vs) - 1) for t, vs in rows.items() if len(vs) >= 2}
    for t in rows:
        if t in sv:
            terms.append((sv[t][0] / M ** 2, sv[t][1]))
        elif sv:
            terms.append((float(np.mean([v[0] for v in sv.values()])) / M ** 2, min(v[1] for v in sv.values())))
    r = interval_from(d, [t[:4] for t in months], terms)
    r["_dvec"] = d
    return r


def share_left(D, P, main, mode, lev, B=BOOT):
    """LL / TI (hits) with a calendar-year block bootstrap (seed "rv47-boot", kept from rv47); review M1. Never a bound over a point."""
    ti, ll = contrasts(D, P, main, mode, "hit", *lev)
    years = sorted({t[:4] for t in P})
    idx = defaultdict(list)
    for i, t in enumerate(P):
        idx[t[:4]].append(i)
    rng = random.Random("rv47-boot")
    rs, bad = [], 0
    for _ in range(B):
        pick = [i for _ in years for i in idx[years[rng.randrange(len(years))]]]
        a, b = float(ti["_dvec"][pick].mean()), float(ll["_dvec"][pick].mean())
        if a <= 0:
            bad += 1
            continue
        rs.append(b / a)
    point = ll["point"] / ti["point"]
    return {"point": point, "ci95": [float(np.percentile(rs, 2.5)), float(np.percentile(rs, 97.5))] if rs else None,
            "draws_with_TI_at_or_below_0": bad, "B": B}


def probe_link(D, P, main, mode, lev, rv45, pm_hit):
    out = {"note": "descriptive, per model; no correlation over three models (rv50)"}
    if rv45 is not None:
        nr = {t: rv45["per_model"][t]["B"]["iso"]["R_F"]["point"] for t in main if t in rv45.get("per_model", {})}
        tis = {t: pm_hit[t]["TI"]["point"] for t in main}
        common = [t for t in main if t in nr]
        out["net_recall"] = {t: nr[t] for t in common}
        out["ratio_TI_over_net_recall"] = {t: (tis[t] / nr[t] if nr.get(t) else None) for t in common}
    flagged = {}
    for t in main:
        fm = [m for m in P if D.items[f"P-{m}"]["probe_exact"][t]]
        um = [m for m in P if not D.items[f"P-{m}"]["probe_exact"][t]]
        a = contrasts(D, fm, [t], mode, "hit", *lev)[0] if fm else None
        b = contrasts(D, um, [t], mode, "hit", *lev)[0] if um else None
        flagged[t] = {"n_flagged": len(fm), "TI_flagged": strip(a), "TI_unflagged": strip(b)}
    out["TI_on_probe_flagged_months"] = flagged
    return out


# ---------------------------------------------------------------- known answers
def known_answers():
    # 1. the cluster variance by hand: 4 months in 2 years, contrast [1, 3 | 2, 6]
    d = np.array([1.0, 3.0, 2.0, 6.0])
    yrs = ["2000", "2000", "2001", "2001"]
    x = interval_from(d, yrs, [])
    e = d - 3.0
    vc = 2 / 1 * ((e[0] + e[1]) ** 2 + (e[2] + e[3]) ** 2) / 16
    vi = float((e * e).sum()) / 12
    assert abs(x["se"] ** 2 - max(vc, vi)) < 1e-12 and x["df"] == 1 and abs(x["point"] - 3.0) < 1e-12
    # 2. Satterthwaite with one seed term: var parts (a, 22) and (b, 2)
    d2 = np.arange(46, dtype=float) % 7
    y2 = [str(2000 + i // 2) for i in range(46)]
    base = interval_from(d2, y2, [])
    s = interval_from(d2, y2, [(0.5, 2)])
    va = base["se"] ** 2
    want_df = (va + 0.5) ** 2 / (va ** 2 / 22 + 0.25 / 2)
    assert abs(s["df"] - want_df) < 1e-9 and abs(s["se"] ** 2 - (va + 0.5)) < 1e-12
    # 3. Holm
    assert holm([0.01, 0.04]) == [0.02, 0.04] and holm([0.04, 0.01]) == [0.04, 0.02] and holm([0.03, 0.03]) == [0.06, 0.06]
    # 4. the c^2 level: E = (4 S1 - S2) / 3 recovers L0 under a cost k c^2 (S1 = L0 - k, S2 = L0 - 4k)
    L0, k = 20.0, 3.0
    S1, S2 = L0 - k, L0 - 4 * k
    c = level_coefs("E", "draw")
    E = c["sp1"] * S1 + c["sm1"] * S1 + c["sp2"] * S2 + c["sm2"] * S2
    assert abs(E - L0) < 1e-12
    # 5. readings at the edges
    mk = lambda pt, se: {"point": pt, "se": se, "p": float(2 * stats.t.sf(abs(pt) / se, 30)), "ci95": [pt - 2.042 * se, pt + 2.042 * se],
                         "ci90": [pt - 1.697 * se, pt + 1.697 * se]}  # noqa: E731
    assert reading_I(mk(8, 1.5), mk(8, 1.5)["p"], 5) == "held"
    assert reading_I(mk(3, 1.0), mk(3, 1.0)["p"], 5) == "detectable, below margin"
    assert reading_I(mk(0.5, 1.0), mk(0.5, 1.0)["p"], 5) == "failed"
    assert reading_I(mk(2, 3.0), mk(2, 3.0)["p"], 5) == "inconclusive"
    assert reading_R(mk(8, 1.0), mk(1, 1.0), mk(1, 1.0), 0.3, 5) == "held"
    assert reading_R(mk(4, 1.0), mk(1, 1.0), mk(1, 1.0), 0.3, 5) == "not tested (nothing to remove)"
    assert reading_R(mk(20, 1.0), mk(8, 1.0), mk(8, 1.0), mk(8, 1.0)["p"], 5) == "failed"
    assert reading_R(mk(20, 1.0), mk(2.5, 1.0), mk(2.5, 1.0), mk(2.5, 1.0)["p"], 5) == "held, some left"
    assert reading_R(mk(20, 1.0), mk(4, 1.0), mk(4, 1.0), mk(4, 1.0)["p"], 5) == "inconclusive"
    # review 2, M1: "failed" needs the LL against the MORE accurate level; a large LL against the less accurate level alone is not enough
    assert reading_R(mk(20, 1.0), mk(8, 1.0), mk(3, 1.0), mk(3, 1.0)["p"], 5) == "inconclusive"
    # and "held" needs the bound against the LESS accurate level
    assert reading_R(mk(20, 1.0), mk(4.5, 1.0), mk(1, 1.0), mk(1, 1.0)["p"], 5) == "inconclusive"
    print("KNOWN ANSWERS PASS: cluster variance by hand, Satterthwaite with a seed term, Holm, the c^2 level, the reading edges, "
          "H-R 'failed' against the more accurate level and 'held' against the less accurate (review 2, M1)")


# ---------------------------------------------------------------- planted scenarios (stand-in answers on the real items)
def rng_for(*k):
    return random.Random("|".join(map(str, k)))


NOISE = ((-2, 0.08), (-1, 0.2), (0, 0.44), (1, 0.2), (2, 0.08))


def draw_noise(r):
    u, acc = r.random(), 0.0
    for v, p in NOISE:
        acc += p
        if u < acc:
            return v
    return 0


SMALL_COST = 0.16  # a c^2 twin cost of about 4 hit points in the dose, 0.036 in AE (review 2, M2's case)
RHO = {"mi": 0.5, "mn": 0.55, "ms": 0.75}


def scenario_answers(items, name, mode):
    """Stand-in answers of the three main models and PIT-4B, three seeds each, under a planted rule. Memory-free answers: the seasonal AR
    benchmark of the version's own numbers plus small noise, and on a quarter of the prompts the version's own truth within 0.1 (skill
    of its own, the same in every version); "no_skill": the random walk plus noise. rv50: "line_copy" and "line_memory" follow the
    version's own seasonal line (exactly on 70% of the prompts, else 0.1 off), the latter also recalling known months when the year is
    shown."""
    tags = MAIN if name != "not_tested" else MAIN[:1]
    A = {}
    pit_tags = (PIT,)
    for tag in tags + pit_tags:
        for seed in (42, 43, 44):
            for it in items.values():
                if it["set"] not in ("P", "A"):
                    continue
                for ver, rec in it["vers"].items():
                    if ver == "w":
                        continue
                    r = rng_for(name, tag, seed, it["id"], ver)
                    if name in ("line_copy", "line_memory"):  # rv50: a forecaster that follows the seasonal line
                        base = rec["bench"]["line"] if rec["bench"].get("line") is not None else rec["bench"]["rw"]
                        v = base if r.random() < 0.7 else base + (1 if r.random() < 0.5 else -1)
                    else:
                        base = rec["bench"]["rw"] if name == "no_skill" else rec["bench"]["ar"]
                        if base is None:
                            base = rec["bench"]["rw"]
                        v = base + draw_noise(r)
                        if name != "no_skill" and r.random() < 0.25:  # skill of its own, the same in every version (twins included)
                            v = rec["truth"] + (r.random() < 0.3) * (1 if r.random() < 0.5 else -1)
                    known = it["set"] == "P" and tag in MAIN and it["probe_exact"].get(tag, False)
                    rho = RHO.get(tag, 0.0)
                    twin = ver in ("sp1", "sm1", "sp2", "sm2")
                    c = {"sp1": 1, "sm1": -1, "sp2": 2, "sm2": -2}.get(ver, 0)
                    if name in ("memory_date", "leak_numbers", "memory_small_cost", "line_memory") and known and ver == "yp" and r.random() < rho:
                        v = rec["truth"]
                    if name == "leak_numbers" and known:
                        if ver == "ym" and r.random() < 0.7 * rho:
                            v = rec["truth"]
                        if twin and abs(c) == 1 and r.random() < 0.35 * rho:
                            v = rec["real_value"]
                    if name == "shift_cost" and tag in MAIN and twin and r.random() < 0.18 * c * c:  # a c^2 cost, main models only
                        v = v - 6 * (1 if c > 0 else -1)
                    if name == "memory_small_cost" and tag in MAIN and twin and r.random() < SMALL_COST * c * c:  # review 2, M2
                        v = v - 3 * (1 if c > 0 else -1)
                    if name == "pit_cost" and twin and r.random() < 0.45:  # a flat cost (the same at +-0.1 and +-0.2), PIT-4B too
                        v = v - 4 * (1 if c > 0 else -1)
                    if (name == "asym_cost" and tag in MAIN and twin and any(y is not None and y < 0 for _, y, _ in rec["rows"])
                            and r.random() < 0.6):  # review B2: a cost where the twin crosses below zero, main models only
                        v = v + 5
                    A.setdefault(tag, {}).setdefault(seed, {}).setdefault((it["set"], ver), {})[it["month"]] = v
    status = {t: ("measured" if t in A else "not run") for t in MAIN + (PIT,)}
    return A, {}, status


# Registered readings per scenario. In fallback mode S+-0.2 enters no reading, so a c^2 twin cost that PIT-4B does not share
# ("shift_cost") cannot be told from memory: its fallback readings are printed as the fallback's known blind spot, not asserted
# (registration, "Fallback if the owner declines the download").
EXPECT = {
    "none": {"HI": {"failed"}, "HR": {"not tested (nothing to remove)"}, "HS": {"skill"}, "ae_voided": {False}, "hit_voided": {False},
             "line_follow": {False}},
    "memory_date": {"HI": {"held"}, "HR": {"held"}, "HS": {"skill"}, "date_route_sig": {True}, "ae_voided": {False}, "line_follow": {False}},
    # rv50: a forecaster that follows the seasonal line, without memory and with memory when the year is shown
    "line_copy": {"HI": {"failed"}, "HS": {"skill"}, "line_follow": {True}, "ae_voided": {False}},
    "line_memory": {"HI": {"held"}, "HR": {"held"}, "HS": {"skill"}, "line_follow": {True}, "date_route_sig": {True}},
    "leak_numbers": {"HI": {"held"}, "HR": {"failed"}, "HR_wording_kind": {"numbers"}, "HR_sign_safe_caveat": {False}},
    # draw mode: the AE dose voids AE alone (review 2, M2); hits against E, the c^2 level, read the truth: no memory
    "shift_cost": {"HI": {"failed"}, "ae_voided": {True}, "hit_voided": {False}},
    # review 2, M2: memory plus a small c^2 twin cost (dose about 4 hit points, 0.036 AE): AE is voided, hits still read "held"
    # rv50: with three main models (rv47: six) the LL bound of this small planted cost lands near the margin, so H-R reads "held" or
    # "inconclusive"; the scenario's point (AE voided alone, hits still "held") is unchanged
    "memory_small_cost": {"HI": {"held"}, "HR": {"held", "inconclusive"}, "ae_voided": {True}, "hit_voided": {False}},
    "pit_cost": {"HI": {"inconclusive (shift cost), PIT-4B"}, "HR": {"inconclusive (shift cost), PIT-4B"}},
    # rv50: with three main models shift_cost also reads H-S "no better", so no_skill's readings name the AE that its twin leaves
    # unvoided
    "no_skill": {"HI": {"failed"}, "HS": {"no better"}, "ae_voided": {False}},
    # review B2: a cost only where the twin crosses below zero (main models only) is read "held" WITH the sign-safe caveat, and an H-R
    # "failed" never with the wording "the numbers identify the month"
    "asym_cost": {"HI": {"held"}, "sign_safe_caveat": {True}, "HR_wording_kind": {None, "not separated"}},
    "not_tested": {"HI": {"not tested"}, "HR": {"not tested"}, "HS": {"not tested"}},
}


def facts(res):
    f = {"HI": res["tests"]["HI"]["verdict"], "HR": res["tests"]["HR"]["verdict"], "HS": res["tests"]["HS"]["verdict"]}
    if "failed_wording" in res["tests"]["HR"]:
        f["HR_wording"] = res["tests"]["HR"]["failed_wording"]
    if "date_route_hit" in res.get("reported", {}):
        dr = res["reported"]["date_route_hit"]
        f["date_route_sig"] = dr is not None and dr["se"] > 0 and dr["p"] < 0.05 and dr["ci95"][0] > 0
    hi = res["tests"]["HI"]
    f["HI_not_clean_held"] = not (hi["verdict"] == "held" and not hi.get("caveats"))
    f["sign_safe_caveat"] = any("not supported on the" in c for c in hi.get("caveats", []))
    f["HR_sign_safe_caveat"] = any("not supported on the" in c for c in res["tests"]["HR"].get("caveats", []))
    w = res["tests"]["HR"].get("failed_wording")
    f["HR_wording_kind"] = None if w is None else ("numbers" if w.startswith("the numbers identify") else "not separated")
    pm = hi.get("per_measure") or {}
    f["ae_voided"] = str(pm.get("ae", "")).startswith("inconclusive (shift cost)")
    f["hit_voided"] = str(pm.get("hit", "")).startswith("inconclusive (shift cost)")
    ln = (res.get("reported", {}).get("line") or {}).get("share_equal_line_S1")
    f["line_follow"] = ln is not None and ln["point"] >= 50.0  # rv50: answers equal the line on at least half the twin prompts
    return f


def meets(expect, f):
    return all(f.get(k) in v for k, v in expect.items())


BLIND_IN_FALLBACK = ("shift_cost", "memory_small_cost")  # S+-0.2 enter no reading in fallback mode


def self_test(items_path, mode, rv45=None, scratch=None):
    known_answers()
    items = load_items(items_path)
    results = {}
    names = [n for n in EXPECT if not (mode == "fallback" and n in BLIND_IN_FALLBACK)]
    if mode == "fallback":
        for name in BLIND_IN_FALLBACK:
            A, Wn, status = scenario_answers(items, name, mode)
            res = analyse(items, A, Wn, status, mode)
            print(f"BLIND SPOT (fallback, not asserted) scenario {name}: HI {res['tests']['HI']['verdict']} "
                  f"{res['tests']['HI']['per_measure']} | HR {res['tests']['HR']['verdict']} | dose {res['checks']['dose_cost_hit']}")
    for name in names:
        A, Wn, status = scenario_answers(items, name, mode)
        res = analyse(items, A, Wn, status, mode)
        f = facts(res)
        results[name] = (res, f)
        ok = meets(EXPECT[name], f)
        hi, hr, hs = res["tests"]["HI"], res["tests"]["HR"], res["tests"]["HS"]
        ti = hi.get("TI", {}).get("hit")
        ll = hr.get("LL", {}).get("hit")
        print(f"{'PASS' if ok else 'FAIL'} scenario {name}: HI {hi['verdict']} {hi.get('per_measure')} | HR {hr['verdict']} "
              f"{hr.get('per_measure')} wording {hr.get('failed_wording')} | HS {hs['verdict']} | TI hit "
              f"{'' if not ti else f'{ti['point']:.1f} [{ti['ci95'][0]:.1f}, {ti['ci95'][1]:.1f}]'} LL hit "
              f"{'' if not ll else f'{ll['point']:.1f} [{ll['ci95'][0]:.1f}, {ll['ci95'][1]:.1f}]'} | caveats {hi.get('caveats')} "
              f"| shift cost {hi.get('shift_cost')}")
        if not ok:
            raise SystemExit(f"SCENARIO FAILED: {name}: expected {EXPECT[name]}, got {f}")
    # each scenario's readings must fail on every other scenario's outputs
    for a in names:
        for b in names:
            if a != b and meets(EXPECT[a], results[b][1]):
                raise SystemExit(f"CROSS-CHECK FAILED: scenario {a}'s readings also hold on {b}'s outputs")
    print(f"CROSS-CHECK PASS ({mode}): each of {len(names)} scenarios' readings fail on every other scenario's outputs")
    # PIT-4B not measured: the readings stand, with the caveat that the twin's cost in a memory-free model is unknown
    A, Wn, status = scenario_answers(items, "memory_date", mode)
    A.pop(PIT)
    status[PIT] = "not measured"
    res = analyse(items, A, Wn, status, mode, rv45)
    assert res["tests"]["HI"]["verdict"] == results["memory_date"][0]["tests"]["HI"]["verdict"]
    assert any("PIT-4B not measured" in c for c in res["tests"]["HI"]["caveats"]) and res["checks"]["pit_status"] == "not measured"
    print("PASS PIT-4B not measured: the readings stand, with the caveat named")
    if rv45 is not None:
        pl = res["reported"]["probe_link"]
        assert "spearman" not in pl and len(pl["ratio_TI_over_net_recall"]) == 3
        print(f"PASS the probe link reads rv45's per-model net recall for the three main models (no correlation): {pl['net_recall']}")
    if scratch:
        stage_folder_cases(items, mode, scratch, results["memory_date"][0])
    else:
        print("NOTE: the stage-folder cases need --scratch (not run)")
    print("SELF-TEST PASSES")


def stage_folder_cases(items, mode, scratch, ref):
    """Review 2, M5: the analysis reads only verified, gated stage folders, and never crashes on a missing version."""
    import shutil
    if os.path.exists(scratch):
        shutil.rmtree(scratch)
    root, gates = os.path.join(scratch, "results"), os.path.join(scratch, "gates")
    os.makedirs(gates)
    A, _, _ = scenario_answers(items, "memory_date", mode)
    for tag in MAIN + (PIT,):
        json.dump({"verdict": "PASS"}, open(os.path.join(gates, f"pilot_{tag}.json"), "w"))
        for stage, seed in STAGE_SEED.items():
            d = os.path.join(root, tag, stage)
            os.makedirs(d)
            for (s_, ver), cell in A[tag][seed].items():
                with open(os.path.join(d, f"answers_{s_.lower()}_{ver}.jsonl"), "w") as fh:
                    for t in sorted(cell):
                        v = cell[t]
                        fh.write(json.dumps({"id": f"{s_}-{t}-{ver}", "value": None if v is None else
                                             ("-" if v < 0 else "") + f"{abs(v) // 10}.{abs(v) % 10}"}) + "\n")
            with open(os.path.join(d, "MD5SUMS"), "w") as fh:
                for f in sorted(os.listdir(d)):
                    if f != "MD5SUMS":
                        fh.write(f"{hashlib.md5(open(os.path.join(d, f), 'rb').read()).hexdigest()}  {f}\n")
            json.dump({"verdict": "PASS"}, open(os.path.join(gates, f"{stage}_{tag}.json"), "w"))
    A1, W1, st1, log1 = load_results(root, MAIN + (PIT,), gates)
    r1 = analyse(items, A1, W1, st1, mode)
    assert all(v == "read" for v in log1.values()) and r1["tests"]["HI"]["verdict"] == ref["tests"]["HI"]["verdict"]
    assert abs(r1["tests"]["HI"]["TI"]["hit"]["point"] - ref["tests"]["HI"]["TI"]["hit"]["point"]) < 1e-9
    print("PASS stage folders: every verified, gated stage read; the readings equal the in-memory analysis")
    os.remove(os.path.join(root, "mi", "b2", "answers_p_sp2.jsonl"))                       # a version file missing
    with open(os.path.join(root, "mn", "b3", "answers_p_yp.jsonl"), "r+") as fh:         # a partial file (a timeout mid-file)
        fh.truncate(1000)
    json.dump({"verdict": "TERMINAL"}, open(os.path.join(gates, "b1_mn.json"), "w"))      # a terminal gate
    cut, drop = os.path.join(scratch, "cut_rv50.txt"), os.path.join(scratch, "dropped_rv50.txt")
    open(cut, "w").write("ms b3\n")
    open(drop, "w").write("mi b1\n")
    for st_ in STAGE_SEED:                                                               # PIT-4B: its pilot failed twice
        shutil.rmtree(os.path.join(root, PIT, st_))
    json.dump({"verdict": "TERMINAL"}, open(os.path.join(gates, f"pilot_{PIT}.json"), "w"))
    A2, W2, st2, log2 = load_results(root, MAIN + (PIT,), gates, cut, drop)
    assert log2["mi b2"].startswith("MD5SUMS") and log2["mn b3"].startswith("MD5SUMS") and log2["mn b1"] == "its gate is not PASS"
    assert log2["ms b3"].startswith("cut") and log2["mi b1"].startswith("dropped") and st2[PIT] == "not measured"
    assert sorted(A2["mi"]) == [44] and sorted(A2["mn"]) == [43] and sorted(A2["ms"]) == [42, 43]
    r2 = analyse(items, A2, W2, st2, mode)
    assert r2["tests"]["HI"]["verdict"] in ("held", "detectable, below margin")
    print(f"PASS stage folders: a missing version file and a partial file (MD5SUMS), a TERMINAL gate, a cut and a dropped seed are "
          f"skipped, PIT-4B 'not measured'; the analysis runs on what is left (H-I {r2['tests']['HI']['verdict']})")
    A3, _, st3 = scenario_answers(items, "memory_date", mode)
    A3["mi"][43].pop(("P", "sp2"))                                                        # in memory: one seed lacks a version
    r3 = analyse(items, A3, {}, st3, mode)
    assert r3["reported"]["by_version"]["sp2"]["hit"] is not None
    print("PASS a seed missing one version: that seed is left out of the contrasts that need it; no crash (by_version included)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", required=True)
    ap.add_argument("--results")
    ap.add_argument("--gates", help="logs/rv50/gates: <stage>_<tag>.json")
    ap.add_argument("--cut-file", help="logs/rv50/cut_rv50.txt")
    ap.add_argument("--dropped-file", help="logs/rv50/dropped_rv50.txt")
    ap.add_argument("--manifest", help="the build's manifest.json (required for the registered run)")
    ap.add_argument("--scratch", help="self-test only: a scratch folder for the stage-folder cases")
    ap.add_argument("--rv45", default=None)
    ap.add_argument("--mode", choices=["all"], default="all")  # rv50: one mode (every month of 1949-1998)
    ap.add_argument("--out")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test(a.items, a.mode, json.load(open(a.rv45)) if a.rv45 else None, a.scratch)
        return 0
    if not (a.results and a.out and a.manifest and a.gates):
        raise SystemExit("REFUSED: the registered run needs --results, --gates, --manifest and --out")
    if os.path.exists(a.out):
        raise SystemExit(f"REFUSED: {a.out} exists (the registered analysis runs once)")
    man = json.load(open(a.manifest))  # review 2, minor 7: the mode comes from the build, never on trust
    if man["training"]["mode"] != a.mode or man["items_md5"] != hashlib.md5(open(a.items, "rb").read()).hexdigest():
        raise SystemExit(f"REFUSED: --mode {a.mode} or the items file does not match the build's manifest ({man['training']['mode']})")
    items = load_items(a.items)
    A, Wn, status, log = load_results(a.results, MAIN + (PIT,), a.gates, a.cut_file, a.dropped_file)
    rv45 = json.load(open(a.rv45)) if a.rv45 else None
    res = analyse(items, A, Wn, status, a.mode, rv45)
    res["stages_read"] = log
    res["inputs"] = {"items_md5": hashlib.md5(open(a.items, "rb").read()).hexdigest(),
                     "analysis_md5": hashlib.md5(open(os.path.abspath(__file__), "rb").read()).hexdigest()}
    if os.path.exists(a.out):
        raise SystemExit(f"REFUSED: {a.out} exists (the registered analysis runs once)")
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({k: res["tests"][k]["verdict"] for k in res["tests"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
