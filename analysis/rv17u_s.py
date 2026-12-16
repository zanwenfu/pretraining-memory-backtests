"""Round rv17 (owner's yes about 5:08 am ET, Nov 6, 2026; notes/predictions_rv17_main_grids.md): the RPS unlock of the main design's real
Premier League arm, without the forecast line. CPU only, saved outputs.

    python analysis/rv17u_s.py --repo <football-llm-scaling checkout>
    python analysis/rv17u_s.py --repo <checkout> --dry    (the code on the forecast experiment's grids; must reproduce rv15r_s.json)

Grids: rerun/rv17/results/grid/<tag>/grid_known_real_s<seed>__<test>.json; Llama-3.1-8B's seeds 43-44 names-shown from
rerun/rv15/results/grid_usual_pro, the same card. Measures, club-aware (rv12_s.club_v), seeds pooled:
  rps_unlock  (RPS hidden - RPS shown) on 2019-20 minus the same on 2025-26, x 100; Holm over the two knowing models (P-u1); Qwen2.5-7B's
              95% interval includes zero (P-u2)
  minus_q7i   each knowing model's unlock minus Qwen2.5-7B's, Holm over the two (P-u3)
  line        this unlock minus the forecast arm's (P-u4 reads the point), all seeds and seeds 43-44 alone, each on one card
  edge_market the market's RPS minus the arm's, names shown, each season, and per seed
Writes analysis/rv17u_s.json (rv17u_s_dry.json with --dry).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import r18_s
import rv15r_s as R
from r13_s import AVG
from r9_g import grid_scores
from r9_g2 import rps3
from rerun_numbers import RR
from rv12_s import club_v, slim

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
T19, M19, T25, M25 = R.T19, R.M19, R.T25, R.M25


def grid_file(tag, seed, test):
    f = RR / "rv17" / "results" / "grid" / tag / f"grid_known_real_s{seed}__{test}.json"
    return f if f.exists() or tag != "l31i" or seed == 42 else RR / "rv15" / "results" / "grid_usual_pro" / f"grid_known_real_s{seed}__{test}.json"


def nogrids(tag, test, seeds):
    return [{k: v["implied"] for k, v in grid_scores(grid_file(tag, s, test), test).items()} for s in seeds]


def terms(lab, G, sign=1.0):
    return [(sign, lab, M19, G[M19]), (-sign, lab, T19, G[T19]), (-sign, lab, M25, G[M25]), (sign, lab, T25, G[T25])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    with_line = {tag: {t: R.grids(tag, t, False, SEEDS) for t in R.TESTS} for tag in R.MODELS}
    N = with_line if a.dry else {tag: {t: nogrids(tag, t, SEEDS) for t in R.TESTS} for tag in R.MODELS}
    done = json.load(open(HERE / "rv15r_s.json"))["models"]
    mk = {t: {k: rps3(v[1], v[2]) for k, v in r10_s.market(t, AVG).items()} for t in (T19, T25)}
    out = {"status": "rv17, predictions fixed before any job, Nov 6, 2026", "definitions": __doc__, "seeds": list(SEEDS), "models": {}}
    P = {}
    for tag in R.MODELS:
        G = N[tag]
        assert all(len(g) == 200 for t in R.TESTS for g in G[t]), tag
        e = out["models"][tag] = {"rps": {t: float(np.mean([np.mean(list(g.values())) for g in G[t]])) for t in R.TESTS}}
        e["rps_unlock"] = slim(club_v(terms("n", G)))
        if a.dry:  # the known answer: this code on the forecast arm's grids gives its unlock
            assert abs(e["rps_unlock"]["point"] - done[tag]["rps_unlock"]["point"]) < 1e-9, tag
            assert abs(e["rps_unlock"]["ci95"][0] - done[tag]["rps_unlock"]["ci95"][0]) < 1e-9, tag
        e["per_seed"] = {}
        for i, s in enumerate(SEEDS):
            d = lambda h, sh: float(np.mean([G[h][i][k] - G[sh][i][k] for k in G[sh][i]]))
            e["per_seed"][str(s)] = {"unlock": 100 * (d(M19, T19) - d(M25, T25)), "drop_19": 100 * d(M19, T19), "drop_25": 100 * d(M25, T25),
                                     "rps": {t: float(np.mean(list(G[t][i].values()))) for t in R.TESTS}}
        for t, k in ((T19, "k19"), (T25, "k25")):
            g = [{x: v for x, v in r.items() if x in mk[t]} for r in G[t]]
            e[f"edge_market_{k}"] = slim(club_v([(1.0, "mkt", t, [mk[t]]), (-1.0, "m", t, g)]))
            e[f"rps_market_{k}"] = float(np.mean(list(mk[t].values())))
        e["line"] = {"all_seeds": slim(club_v(terms("n", G) + terms("f", with_line[tag], -1.0)))}
        two = {t: G[t][1:] for t in R.TESTS}
        ftwo = {t: with_line[tag][t][1:] for t in R.TESTS}
        e["line"]["seeds_43_44"] = slim(club_v(terms("n", two) + terms("f", ftwo, -1.0)))
        P[tag] = e["rps_unlock"]["p"]
    h = r18_s.holm({t: P[t] for t in R.KNOWING})
    m = out["models"]
    for t in R.KNOWING:
        m[t]["rps_unlock"] |= {"p_holm_two": h[t]["p_holm"], "reject": bool(h[t]["reject"])}
    q = {t: slim(club_v(terms(t, N[t]) + terms("q7i", N["q7i"], -1.0))) for t in R.KNOWING}
    hq = r18_s.holm({t: q[t]["p"] for t in R.KNOWING})
    out["minus_q7i"] = {t: q[t] | {"p_holm_two": hq[t]["p_holm"], "reject": bool(hq[t]["reject"])} for t in R.KNOWING}
    out["predictions"] = {
        "P-u1": {t: bool(m[t]["rps_unlock"]["reject"] and m[t]["rps_unlock"]["ci95"][0] > 0) for t in R.KNOWING},
        "P-u2": bool(m["q7i"]["rps_unlock"]["ci95"][0] <= 0 <= m["q7i"]["rps_unlock"]["ci95"][1]),
        "P-u3": {t: bool(out["minus_q7i"][t]["reject"] and out["minus_q7i"][t]["ci95"][0] > 0) for t in R.KNOWING},
        "P-u4": {t: bool(m[t]["line"]["all_seeds"]["point"] > 0) for t in R.KNOWING}}
    (HERE / ("rv17u_s_dry.json" if a.dry else "rv17u_s.json")).write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    for t, e in m.items():
        print(t, {k: round(100 * v, 2) for k, v in e["rps"].items()}, "unlock", round(e["rps_unlock"]["point"], 2), [round(float(x), 2) for x in e["rps_unlock"]["ci95"]],
              "line", round(e["line"]["all_seeds"]["point"], 2), [round(float(x), 2) for x in e["line"]["all_seeds"]["ci95"]], "per seed", [round(v["unlock"], 2) for v in e["per_seed"].values()])
    print({t: (round(x["point"], 2), [round(float(y), 2) for y in x["ci95"]]) for t, x in out["minus_q7i"].items()})
    print(out["predictions"])


if __name__ == "__main__":
    main()
