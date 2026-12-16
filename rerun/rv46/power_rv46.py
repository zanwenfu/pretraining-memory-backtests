"""Round rv46's power (notes/predictions_rv46_skill_forecaster.md, Power): the widths of every counted cell, MEASURED on rv38's stored
score-first rows (the no-signal twin: same models, seeds, tests, scorer and card) with analysis/rv46_s.py's own cell functions, and the
chance of each reading they imply (t at the measured degrees of freedom; normal shifts of the point). Widths only: no point value of a
new comparison exists, and none of rv38's points is printed except the twin's S inputs, which are already published (results_rv38).
The H3 width is the design's requested measurement ("the dry run measures it on rv38's stored names-hidden grids; cautious: wider than
with the signal"); the precision rule: if H3's chance of "held" with no leftover is under 0.6, the owner is told before the stamp.
Also the pilot's early-skill gate error rates (review M7) from the per-match spread of RPS differences on the pilot set's size.

    python power_rv46.py --rv38 R38 --rv38-md5 L --prompts P46 --prompts32 P32 [--out F.json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "analysis"))
import rv46_s as A  # noqa: E402


def t_cdf(x, df):
    return float(stats.t.cdf(x, df))


def p_reach(eff, se, df, bar, alpha=0.05):
    """P(two-sided p < alpha, 95% interval above 0, point >= bar) for a true effect eff (Holm step folded into alpha)."""
    if se <= 0:
        return float(eff >= bar and eff > 0)
    tc = stats.t.ppf(1 - alpha / 2, df)
    lo = max(tc * se, bar)
    return 1 - t_cdf((lo - eff) / se, df)


def p_bounded(eff, se, df, margin):
    """P(95% interval includes 0 and 90% upper end < margin)."""
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    hi = min(t95 * se, margin - t90 * se)
    lo = -t95 * se
    return max(0.0, t_cdf((hi - eff) / se, df) - t_cdf((lo - eff) / se, df)) if hi > lo else 0.0


def p_inside(eff, se, df, m):
    """P(90% interval inside +-m) = P(point in (-m + t90 se, m - t90 se))."""
    t90 = stats.t.ppf(0.95, df)
    a, b = -m + t90 * se, m - t90 * se
    return max(0.0, t_cdf((b - eff) / se, df) - t_cdf((a - eff) / se, df)) if b > a else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rv38", required=True)
    ap.add_argument("--rv38-md5", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--prompts32", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    truth = A.Truth(Path(a.prompts), Path(a.prompts32))
    R = A.Runs.from_files("rv38", Path(a.rv38), lambda s, t: f"SR_s{s}__{t}.json", truth, {k: list(A.SEEDS) for k in A.TAGS}, A.md5_list(a.rv38_md5))
    out = {}
    w = 0.5
    # H1: SM pooled (share of full recall)
    sm = A.scaled_c(*A.combine([A.sm_terms(R, k, w) for k in A.KNOWING]))
    se_sm = (sm["ci95_n"][1] - sm["ci95_n"][0]) / (2 * stats.t.ppf(0.975, sm["df"]))
    out["H1"] = {"se_share": se_sm, "df": sm["df"], **{f"p_reach_at_{e}": p_reach(e, se_sm, sm["df"], A.H1_BAR, 0.025) for e in (0.05, 0.08, 0.10, 0.15, 0.30)},
                 "p_bounded_at_0": p_bounded(0.0, se_sm, sm["df"], A.H1_MARGIN)}
    # H2: names gain on RPS, pooled, net of the controls' mean (points)
    td = []
    for k in A.KNOWING:
        td += A.ng_terms(R, k, w)[0]
    for c in A.CONTROLS:
        td += A.neg(A.ng_terms(R, c, 0.5)[0])
    h2 = A.civ(td)
    se2 = (h2["ci95"][1] - h2["ci95"][0]) / (2 * stats.t.ppf(0.975, h2["df"]))
    out["H2"] = {"se_points": se2, "df": h2["df"], **{f"p_reach_at_{e}": p_reach(e, se2, h2["df"], A.H2_SMALLEST, 0.025) for e in (0.5, 1, 2, 3, 4, 5)},
                 "p_bounded_at_0": p_bounded(0.0, se2, h2["df"], A.H2_SMALLEST)}
    # H3: I(hidden) against Dixon-Coles, pooled, on rv38's names-hidden grids (RPS and likeliest-score hits)
    out["H3"] = {}
    for k_, m in (("rps", A.H3_RPS), ("hit", A.H3_HIT)):
        tdi = []
        for k in A.KNOWING:
            tdi += A.i_terms(R, truth, k, "hidden", k_, w)
        e = A.civ(tdi)
        se = (e["ci95"][1] - e["ci95"][0]) / (2 * stats.t.ppf(0.975, e["df"]))
        ctl = {c: A.civ(A.i_terms(R, truth, c, "hidden", k_)) for c in A.CONTROLS}
        out["H3"][k_] = {"se": se, "df": e["df"], "margin": m, **{f"p_inside_at_{x}": p_inside(x, se, e["df"], m) for x in (0.0, 0.1 * m, 0.4 * m)},
                         "controls_se": {c: (v["ci95"][1] - v["ci95"][0]) / (2 * stats.t.ppf(0.975, v["df"])) for c, v in ctl.items()}}
    pr, ph = out["H3"]["rps"]["p_inside_at_0.0"], out["H3"]["hit"]["p_inside_at_0.0"]
    out["H3"]["p_held_no_leftover_both_measures_if_independent"] = pr * ph
    out["H3"]["precision_rule"] = "tell the owner before the stamp" if pr * ph < 0.6 else "no report needed"
    # H4: C pooled
    c = A.civ([x for k in A.KNOWING for x in A.c_terms(R, k, w)])
    se4 = (c["ci95"][1] - c["ci95"][0]) / (2 * stats.t.ppf(0.975, c["df"]))
    out["H4"] = {"se_points": se4, "df": c["df"], **{f"p_upper90_below_margin_at_{x}": t_cdf((A.H4_MARGIN - stats.t.ppf(0.95, c["df"]) * se4 - x) / se4, c["df"])
                                                     for x in (0.0, 0.2, 0.4)}}
    # S: the gap to Dixon-Coles per knowing model (rv38's twin, names shown) and the chance of passing the point rule
    out["S"] = {}
    for k in A.KNOWING:
        x = A.skill(R, truth, k, "shown")
        g = x["gap_interval"]
        se = (g["ci95"][1] - g["ci95"][0]) / (2 * stats.t.ppf(0.975, g["df"]))
        out["S"][k] = {"twin_gap": x["gap_to_dc"], "gap_se": se, "E_ci95_halfwidth": (x["E"]["ci95"][1] - x["E"]["ci95"][0]) / 2,
                       **{f"p_pass_at_true_gap_{y}": float(stats.norm.cdf((A.S_GAP - y) / se)) for y in (0.0, 0.25, 0.5, 0.8, 1.3)}}
    # Q5: dNG's planning standard error (two independent sets of runs: sqrt(2) x the pooled SM's), and its readings
    se5 = math.sqrt(2) * se_sm
    out["Q5"] = {"se_share_planning": se5, **{f"p_reduced_at_{x}": p_reach(x, se5, 20, A.Q5_BAR, 0.05) for x in (0.12, 0.2, 0.35)},
                 "p_not_reduced_at_0": p_inside(0.0, se5, 20, A.Q5_NOT)}
    # the pilot's early-skill gate (review M7): per-match SD of (forecaster - Dixon-Coles) RPS from rv38's twin on 2025-26, scaled to the
    # pilot set's 260 matches; chance a forecaster truly d behind Dixon-Coles passes the +1.0 gate
    import statistics
    for k in A.KNOWING:
        diffs = []
        for run in R.r(k, "rps", A.T25)[:1]:
            diffs = [100 * (run[f] - truth.dc[f]["rps"]) for f in truth.order[A.T25]]
        sd = statistics.stdev(diffs)
        se = sd / math.sqrt(260)
        out.setdefault("pilot_early_skill", {})[k] = {"per_match_sd": sd, "se_260": se,
                                                      **{f"p_pass_at_true_gap_{d}": float(stats.norm.cdf((1.0 - d) / se)) for d in (0.0, 0.5, 0.75, 1.0, 1.6)}}
    # projections: a forecaster part-way from the twin to Dixon-Coles (grid = (1 - lam) x DC's grid + lam x the twin's, per match,
    # seed and version): lam = 1 is the twin; the pilot's signal-use gate admits lam <= 2/3 (its distance from DC is lam x the twin's)
    out["projection"] = {}
    for lam in (0.67, 0.5, 0.33, 0.2):
        Rm = A.Runs("mix")
        for tag in A.TAGS:
            for s_ in A.SEEDS:
                for t in A.TESTS:
                    rows = A.load_json(Path(a.rv38) / tag / "probs" / f"SR_s{s_}__{t}.json")
                    grids = {}
                    for x in rows:
                        g = A.F.sr_dists(x["lp"])["grid"]
                        d = A.dc_grid(truth, x["fixture_id"])
                        grids[x["fixture_id"]] = {k: (1 - lam) * d[k] + lam * g[k] for k in g}
                    Rm.add(tag, s_, t, grids, truth)
        pr = {}
        for k_, m in (("rps", A.H3_RPS), ("hit", A.H3_HIT)):
            tdi = []
            for k in A.KNOWING:
                tdi += A.i_terms(Rm, truth, k, "hidden", k_, w)
            e = A.civ(tdi)
            se = (e["ci95"][1] - e["ci95"][0]) / (2 * stats.t.ppf(0.975, e["df"]))
            pr[f"H3_{k_}_se"] = se
            pr[f"H3_{k_}_p_inside_at_0"] = p_inside(0.0, se, e["df"], m)
        pr["H3_p_held_no_leftover_if_independent"] = pr["H3_rps_p_inside_at_0"] * pr["H3_hit_p_inside_at_0"]
        c4 = A.civ([x for k in A.KNOWING for x in A.c_terms(Rm, k, w)])
        se4 = (c4["ci95"][1] - c4["ci95"][0]) / (2 * stats.t.ppf(0.975, c4["df"]))
        pr["H4_se"] = se4
        pr["H4_p_held_at_0"] = t_cdf((A.H4_MARGIN - stats.t.ppf(0.95, c4["df"]) * se4) / se4, c4["df"])
        for k in A.KNOWING:
            g = A.skill(Rm, truth, k, "shown")["gap_interval"]
            pr[f"S_gap_se_{k}"] = (g["ci95"][1] - g["ci95"][0]) / (2 * stats.t.ppf(0.975, g["df"]))
        out["projection"][f"lam_{lam}"] = pr
    js = json.dumps(out, indent=1, default=float)
    if a.out:
        Path(a.out).write_text(js)
    print(js)


if __name__ == "__main__":
    main()
