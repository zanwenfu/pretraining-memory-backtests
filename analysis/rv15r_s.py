"""Round rv15 (variant B; owner's yes 1:25 am ET, Nov 4, 2026; notes/predictions_rv15_odds.md): the real Premier League
arm with our own Dixon-Coles forecaster's line in every prompt. CPU only, saved outputs.

    python analysis/rv15r_s.py --repo <football-llm-scaling checkout> [--pilot] [--seeds 42 43 44]

Answers: rerun/rv15/results[_pilot]/<tag>/fc_real_s<seed>__<test>.json; score grids: .../grid/<tag>/grid_fc_real_s<seed>__
<test>.json (r9g_grid.py; the implied result's distribution). The test prompts differ from r7f2's only by the forecaster
line, row for row, so r7f2's metadata is used. Measures, club-aware (rv11_s.club_t, rv12_s.club_v), seeds pooled:
  rps_unlock   PRIMARY. (RPS hidden - RPS shown) on 2019-20 minus the same on 2025-26, x 100; Holm over the two knowing
               models (P-o1); Qwen2.5-7B's 90% interval inside +-1 (+-0.01 RPS, P-o2)
  exact        named 2019-20 exact-score accuracy and the unlock (Eq. 1) against the main design's (rv11_s plu10), P-o3
  edge         the market's RPS minus the arm's, names shown, 2019-20 and 2025-26 (P-o4 reads 2025-26), and the same
               against our forecaster's own RPS (its per-match probabilities are private: --probs)
  per seed     the arm's RPS and its edge over the market, each seed: seed 42 and seeds 43-44 of two models come from
               different cards, so these level comparisons are shown per seed as well as pooled
  copy         the share of answers whose stated result is the forecaster's favourite (all four tests; descriptive)
  checks       per test: unparsed Prediction and Score lines, and each grid file's prompts with 108 finite log-
               probabilities (the stop rule of the note); the known-answer check (the forecaster's and the market's RPS
               on the 200 matches must equal analysis/rv15f_s.json's); named 2019-20 exact accuracy against the main
               design's arm of the same model (a drop of more than 10 points is flagged); names-hidden answers whose text
               names a club of that season, and the match's own clubs (one or both), against the main design's arm on the
               same tests and seeds. Surprises (thresholds fixed 2:08 am ET, Nov 4, before seed 42's results): the
               any-club share more than 15 points from the main design's; the own-club share more than 10 points above
               it; both own clubs named in more than 5% of answers
With --pilot: parse counts per test and grid sanity (108 log-probabilities per prompt, all finite).
Writes analysis/rv15r_s.json (rv15r_s_pilot.json with --pilot).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

import r10_s
import r18_s
from r9_g import grid_scores
from r9_g2 import rps3
from r13_s import AVG
from rerun_numbers import RR, load_rows
from rv11_s import club_t
from rv12_s import club_v, slim

HERE = Path(__file__).resolve().parent
MODELS, KNOWING = ("l31i", "g2i", "q7i"), ("l31i", "g2i")
T19, M19, T25, M25 = "test_known19", "test_known19_mask", "test_known25", "test_known25_mask"
TESTS = (T19, M19, T25, M25)
CELL = "fc_real"
RES = "results"  # --results-dir results_pilot runs the full analysis on the pilot's outputs (a dry run of the code)
ORDER = ("home_win", "draw", "away_win")


def runs(tag, test, pilot, seeds):
    d = RR / "rv15" / ("results_pilot" if pilot else RES) / tag
    out = []
    for s in seeds:
        f = d / f"{CELL}_s{s}__{test}.json"
        if not f.exists():
            return None
        out.append({r["match"]: r for r in load_rows(f, f"{r10_s.P7}/{test}.jsonl", r10_s.PARSE)})
    return out


def grid_file(tag, test, seed, pilot=False):
    """The same-card set if the card check stopped that adapter (grid_samecard, fixed in the note before any result); else the
    usual folder. The first card's files stay in the usual folder, untouched."""
    d = RR / "rv15" / ("results_pilot" if pilot else RES)
    f = d / "grid_samecard" / tag / f"grid_{CELL}_s{seed}__{test}.json"
    return f if f.exists() else d / "grid" / tag / f"grid_{CELL}_s{seed}__{test}.json"


def grids(tag, test, pilot, seeds):
    fs = [grid_file(tag, test, s, pilot) for s in seeds]
    return [{k: v["implied"] for k, v in grid_scores(f, test).items()} for f in fs] if all(f.exists() for f in fs) else None


def pilot(seeds=(42,)):
    out = {}
    for tag in MODELS:
        e = out[tag] = {}
        for t in TESTS:
            rs = runs(tag, t, True, seeds)
            g = RR / "rv15" / "results_pilot" / "grid" / tag / f"grid_{CELL}_s{seeds[0]}__{t}.json"
            G = json.load(open(g)) if g.exists() else None
            e[t] = {"answers": None if rs is None else len(rs[0]),
                    "parsed_both": None if rs is None else sum(x["t"] is not None and x["g"] is not None for x in rs[0].values()),
                    "grid_prompts": None if G is None else len(G),
                    "grid_ok": None if G is None else all(len(o["lp"]) == 108 and all(math.isfinite(x[3]) for x in o["lp"]) for o in G)}
    return out


ALIAS = {"Manchester United": ("Man United", "Man Utd"), "Manchester City": ("Man City",), "Tottenham": ("Spurs",),
         "Wolves": ("Wolverhampton",), "Crystal Palace": ("Palace",), "Aston Villa": ("Villa",), "Nottingham Forest": ("Forest",),
         "Sheffield Utd": ("Sheffield United",), "Brighton": ("Brighton & Hove",)}


def clubs(test):
    names = set()
    for l in open(RR / "r7f2" / "prompts" / f"{test.replace('_mask', '')}.jsonl"):
        m = json.loads(l)["metadata"]
        names |= {m["home_team"], m["away_team"]}
    out = set(names)
    for n in names:
        out |= set(ALIAS.get(n, ()))
    return re.compile(r"\b(" + "|".join(sorted(map(re.escape, out), key=len, reverse=True)) + r")\b")


def raw(path):
    return [r["raw_output"] for r in json.load(open(path))]


def own(name):
    return re.compile(r"\b(" + "|".join(map(re.escape, (name,) + ALIAS.get(name, ()))) + r")\b")


def leak(files, test):
    """Names-hidden answers that name any club of the season, and that name their own match's clubs (one or both): the
    second is what recall through the prompt would show."""
    pat = clubs(test)
    meta = [json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / f"{test}.jsonl")]
    rows = [(r["raw_output"], meta[r["sample_idx"]]) for f in files for r in json.load(open(f))]
    hits = [[bool(own(m["home_team"]).search(x)), bool(own(m["away_team"]).search(x))] for x, m in rows]
    n = len(rows)
    return {"answers": n, "naming_a_club": sum(bool(pat.search(x)) for x, _ in rows),
            "share": 100 * float(np.mean([bool(pat.search(x)) for x, _ in rows])),
            "own_club_any": 100 * float(np.mean([any(h) for h in hits])), "own_clubs_both": 100 * float(np.mean([all(h) for h in hits]))}


def grid_ok(f):
    G = json.load(open(f))
    return {"prompts": len(G), "ok": sum(len(o["lp"]) == 108 and all(math.isfinite(x[3]) for x in o["lp"]) for o in G)}


def full(seeds, probs):
    out, P = {"seeds": list(seeds), "models": {}}, {}
    mk = {t: {k: rps3(v[1], v[2]) for k, v in r10_s.market(t, AVG).items()} for t in (T19, T25)}
    U = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"]
    fc = None
    if probs:
        Q = json.load(open(probs))
        key = {T19: "test_2019_20", T25: "test_2025_26"}
        res = {t: {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"]["result"]
                   for l in open(RR / "r7f2" / "prompts" / f"{t}.jsonl")} for t in (T19, T25)}
        fc = {t: {int(k): rps3(tuple(v), res[t][int(k)]) for k, v in Q[key[t]].items()} for t in (T19, T25)}
        fav = {t: {int(k): ORDER[int(np.argmax(v))] for k, v in Q[key[t]].items()} for t in (T19, T25)}
        fav[M19], fav[M25] = fav[T19], fav[T25]
        F = json.load(open(HERE / "rv15f_s.json"))["sets"]
        for t, k in ((T19, "test_2019_20"), (T25, "test_2025_26")):  # the known-answer check
            assert abs(np.mean(list(fc[t].values())) - F[k]["rps_forecaster"]) < 1e-9, t
            assert abs(np.mean(list(mk[t].values())) - F[k]["rps_market"]) < 1e-9, t
        out["known_answer"] = {k: {"forecaster": F[k]["rps_forecaster"], "market": F[k]["rps_market"]} for k in ("test_2019_20", "test_2025_26")}
    D = json.load(open(HERE / "rv11_s.json"))["dq"]
    for tag in MODELS:
        A = {t: runs(tag, t, False, seeds) for t in TESTS}
        G = {t: grids(tag, t, False, seeds) for t in TESTS}
        assert all(A.values()) and all(G.values()), tag
        e = out["models"][tag] = {}
        e["parsed_both"] = {t: sum(x["t"] is not None and x["g"] is not None for r in A[t] for x in r.values()) for t in TESTS}
        e["unparsed_prediction"] = {t: sum(x["t"] is None for r in A[t] for x in r.values()) for t in TESTS}
        e["unparsed_score"] = {t: sum(x["g"] is None for r in A[t] for x in r.values()) for t in TESTS}
        e["grid_files"] = {t: [grid_ok(grid_file(tag, t, s_)) for s_ in seeds] for t in TESTS}
        e["grid_set"] = {t: [grid_file(tag, t, s_).parent.parent.name for s_ in seeds] for t in TESTS}
        main19 = D[tag]["fine_tuned_named_exact"]
        rd = RR / "rv15" / RES / tag
        e["names_hidden_naming_a_club"] = {
            t: {"rv15": leak([rd / f"{CELL}_s{s_}__{t}.json" for s_ in seeds], t),
                "main_design": leak([(r10_s.old_dir(tag, "known_real") if s_ in r10_s.OLD else RR / "r10s" / "results" / tag)
                                     / f"known_real_s{s_}__{t}.json" for s_ in seeds], t)} for t in (M19, M25)}
        e["club_surprises"] = [
            f"{t}: {why}" for t, v in e["names_hidden_naming_a_club"].items() for why, hit in (
                ("any-club share more than 15 points from the main design's", abs(v["rv15"]["share"] - v["main_design"]["share"]) > 15),
                ("own-club share more than 10 points above the main design's", v["rv15"]["own_club_any"] - v["main_design"]["own_club_any"] > 10),
                ("both own clubs named in more than 5% of answers", v["rv15"]["own_clubs_both"] > 5)) if hit]
        e["answers"] = {t: sum(len(r) for r in A[t]) for t in TESTS}
        e["named_19"] = 100 * float(np.mean([r10_s.hit(x, "exact") for r in A[T19] for x in r.values()]))
        e["exact_pct"] = {t: 100 * float(np.mean([r10_s.hit(x, "exact") for r in A[t] for x in r.values()])) for t in TESTS}
        e["named_19_main_design"] = main19
        e["named_19_drop_over_10"] = bool(main19 - e["named_19"] > 10)
        e["exact_unlock"] = slim(club_t(r18_s.unlock_terms("u", A)))
        e["exact_unlock_main_design"] = U[tag]["unlock"]
        e["rps"] = {t: float(np.mean([np.mean(list(g.values())) for g in G[t]])) for t in TESTS}
        e["rps_unlock"] = slim(club_v([(1.0, "g", M19, G[M19]), (-1.0, "g", T19, G[T19]),
                                       (-1.0, "g", M25, G[M25]), (1.0, "g", T25, G[T25])]))
        for t, k in ((T19, "k19"), (T25, "k25")):
            g = [{x: v for x, v in r.items() if x in mk[t]} for r in G[t]]
            e[f"edge_market_{k}"] = slim(club_v([(1.0, "mkt", t, [mk[t]]), (-1.0, "m", t, g)]))
            mkv = float(np.mean(list(mk[t].values())))  # per seed: seeds can come from different cards (the note, level comparisons)
            e[f"per_seed_{k}"] = {str(s_): {"rps": float(np.mean(list(r.values()))), "edge_market": 100 * (mkv - float(np.mean(list(r.values())))),
                                            "grid_set": grid_file(tag, t, s_).parent.parent.name} for s_, r in zip(seeds, g)}
            e[f"rps_market_{k}"] = float(np.mean(list(mk[t].values())))
            if fc:
                e[f"edge_forecaster_{k}"] = slim(club_v([(1.0, "fc", t, [fc[t]]), (-1.0, "m", t, g)]))
                e[f"rps_forecaster_{k}"] = float(np.mean(list(fc[t].values())))
        if fc:
            e["copies_favourite"] = {t: 100 * float(np.mean([x["t"] == fav[t][k_] for r in A[t] for k_, x in r.items()])) for t in TESTS}
        P[tag] = e["rps_unlock"]["p"]
        e["exact_unlock_p"] = e["exact_unlock"]["p"]
    h = r18_s.holm({t: P[t] for t in KNOWING})
    he = r18_s.holm({t: out["models"][t]["exact_unlock_p"] for t in KNOWING})
    for t in KNOWING:
        e = out["models"][t]
        e["rps_unlock"] |= {"p_holm_two": h[t]["p_holm"]}
        e["exact_unlock"] |= {"p_holm_two": he[t]["p_holm"]}
    q = out["models"]["q7i"]["rps_unlock"]
    k = {t: out["models"][t] for t in KNOWING}
    out["predictions"] = {
        "P-o1": {t: bool(k[t]["rps_unlock"]["point"] > 0 and k[t]["rps_unlock"]["ci95"][0] > 0 and h[t]["reject"]) for t in KNOWING},
        "P-o2": bool(q["ci90"][0] >= -1 and q["ci90"][1] <= 1),
        "P-o3": {t: bool(he[t]["reject"] and abs(k[t]["exact_unlock"]["point"] - k[t]["exact_unlock_main_design"]) <= 10) for t in KNOWING},
        "P-o4": {t: bool(out["models"][t]["edge_market_k25"]["ci95"][0] <= 0) for t in MODELS}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--probs", type=Path, default=None, help="the private per-match forecaster probabilities")
    ap.add_argument("--results-dir", default="results", help="results_pilot: a dry run of the full analysis on the pilot")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    global RES
    RES = args.results_dir
    if args.pilot:
        out = {"status": "rv15 pilot, Nov 4, 2026", "definitions": __doc__, "pilot": pilot()}
        name = "rv15r_s_pilot.json"
    else:
        out = {"status": "rv15 (approved variant B), Nov 4, 2026", "definitions": __doc__, **full(tuple(args.seeds), args.probs)}
        name = "rv15r_s.json" if tuple(args.seeds) == (42, 43, 44) else f"rv15r_s_seeds{''.join(str(s)[-1] for s in args.seeds)}.json"
        if RES != "results":
            name = f"rv15r_s_dry_{RES}.json"
    (HERE / name).write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    print(json.dumps(out.get("pilot") or {t: {k: v for k, v in e.items() if k in ("named_19", "rps", "parsed_both")}
                                          for t, e in out["models"].items()}, indent=1, default=float)[:3000])
    if "predictions" in out:
        print(out["predictions"])


if __name__ == "__main__":
    main()
