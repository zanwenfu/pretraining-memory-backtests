"""rv25: the real Premier League arm's unlock (Eq. 1) on the log-odds and log scales (blind review 17, Nov 11, 2026; post hoc,
rule fixed before computing in notes/predictions_rv25_scale.md). CPU only, from saved answers.

    python analysis/rv25s_s.py --repo <football-llm-scaling checkout>

For each of the ten models, the arm, seeds and tests of rv11_s.plu10. Exact-score accuracy per test pooled over seeds: s19, h19
(2019-20 names shown, hidden), s25, h25.
  points   (s19 - h19) - (s25 - h25), as rv11_s.plu10 (checked equal).
  logodds  [logit(s19) - logit(h19)] - [logit(s25) - logit(h25)].
  log      [log(s19) - log(h19)] - [log(s25) - log(h25)].
Intervals: r18_s.t_based (the paper's club-aware t interval: dyadic club variance, the seed term, Satterthwaite) on the delta-method
linearisation, each term's coefficient divided by p(1 - p) (log-odds) or by p (log) at its pooled mean. Holm over the ten.
Rule: holds if each of the six models where the unlock holds in points (rv11_s.plu10 holds) has its Holm-adjusted log-odds unlock
significant with the interval above zero.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import r10_s
import r18_s
import rv11_s
from r13_s import holm

HERE = Path(__file__).resolve().parent


def scaled(S, info, f, df):
    """The contrast sum(c * f(p)) and its club-aware interval by the delta method: coefficients c * f'(p) at each term's mean."""
    means = [float(m.mean()) for _, _, _, m in S]
    assert all(0 < p < 1 for p in means), means
    point = sum(c * f(p) for (c, _, _, _), p in zip(S, means))
    lin = [(c * df(p), lab, b, m) for (c, lab, b, m), p in zip(S, means)]
    t = r18_s.t_based(lin, info, point)  # reports 100 x; undo it
    return {"point": point, "ci95": [x / 100 for x in t["ci95"]], "ci90": [x / 100 for x in t["ci90"]], "p": t["p"], "df": t["df"],
            "se": t["se"] / 100, "means": dict(zip(("s19", "h19", "s25", "h25"), means))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    plu = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"]
    logit = (lambda p: math.log(p / (1 - p)), lambda p: 1 / (p * (1 - p)))
    log = (math.log, lambda p: 1 / p)
    out = {}
    for tag in rv11_s.SIX + rv11_s.FOUR:
        r, seeds = rv11_s.pl_runs(tag)
        terms = r18_s.unlock_terms("u", r)
        S, info = r18_s.spec(terms, "exact")
        pts = 100 * sum(c * float(m.mean()) for c, _, _, m in S)
        assert abs(pts - plu[tag]["unlock"]) < 1e-6, (tag, pts, plu[tag]["unlock"])  # the same arms and matches as Table 2
        out[tag] = {"seeds": list(seeds), "points": pts, "points_holds": plu[tag]["holds"],
                    "logodds": scaled(S, info, *logit), "log": scaled(S, info, *log)}
        print(tag, json.dumps({k: out[tag][k] for k in ("points", "points_holds")}), "logodds", round(out[tag]["logodds"]["point"], 3),
              [round(x, 3) for x in out[tag]["logodds"]["ci95"]], flush=True)
    for sc in ("logodds", "log"):
        h = holm({t: out[t][sc]["p"] for t in out})
        for t in out:
            out[t][sc]["p_holm_ten"] = h[t]["p_holm"]
            out[t][sc]["holds"] = bool(h[t]["reject"] and out[t][sc]["ci95"][0] > 0)
    six = sorted(t for t in out if out[t]["points_holds"])
    res = {"status": "post hoc: blind review 17, Nov 11, 2026; rule fixed before computing (notes/predictions_rv25_scale.md)",
           "definitions": __doc__, "models": out, "six": six,
           "logodds_holds": sorted(t for t in out if out[t]["logodds"]["holds"]),
           "log_holds": sorted(t for t in out if out[t]["log"]["holds"])}
    res["rule_holds"] = all(out[t]["logodds"]["holds"] for t in six)
    (HERE / "rv25s_s.json").write_text(json.dumps(res, indent=1, sort_keys=True, default=float))
    print("six", six, "| log-odds holds", res["logodds_holds"], "| log holds", res["log_holds"], "| RULE", "HOLDS" if res["rule_holds"] else "FAILS")


if __name__ == "__main__":
    main()
