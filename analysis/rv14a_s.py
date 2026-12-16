"""Round rv14 (a): the real Premier League arm retrained without the reasoning line (notes/predictions_rv14.md; owner's yes
4:52 pm ET, Nov 3, 2026; post hoc, asked for by blind review 14). CPU only, saved outputs.

    python analysis/rv14a_s.py --repo <football-llm-scaling checkout> [--pilot]

For Llama-3.1-70B and Llama-3.1-8B, the new arm's seeds 42-44 (rerun/rv14/results/<tag>/known_real_noreason_s<seed>__<test>.json)
against seeds 42-44 of the usual real Premier League arm, paired by match, club-aware (rv12_s.club_v), Holm across the two
models for each measure (r18_s.holm):
  1 stated     stated-result accuracy (the Prediction line; missing is wrong), 2019-20, names shown
  2 disagree   share of answers whose stated result differs from the result implied by the score (both written)
  3 exact      exact-score accuracy, 2019-20, names shown; and the unlock (Eq. 1) of each arm and their difference
  4 favourite  the new arm's stated-result accuracy minus the closing-odds favourite's, 2019-20 and 2025-26
  5 rps        the score grid's implied-result RPS against the market's (market minus model, x 100), 2019-20 and 2025-26,
               for the new arm and against the usual arm
With --pilot: the one-epoch pilot's outputs (rerun/rv14/results_pilot), point estimates and parse counts only.
Writes analysis/rv14a_s.json (rv14a_s_pilot.json with --pilot).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import r18_s
from r9_g import grid_scores
from r9_g2 import rps3
from r13_s import AVG, arm
from rerun_numbers import RR, load_rows
from rv11_s import club_t
from rv12_s import club_v, slim

HERE = Path(__file__).resolve().parent
MODELS = ("l70i", "l31i")
T19, M19, T25, M25 = "test_known19", "test_known19_mask", "test_known25", "test_known25_mask"
SEEDS = (42, 43, 44)
CELL = "known_real_noreason"
METRICS = {"stated": lambda r: float(r["t"] == r["y"]),
           "disagree": lambda r: float(r["t"] is not None and r["s"] is not None and r["t"] != r["s"]),
           "exact": lambda r: float(r["g"] == r["gt"])}


def new_runs(tag, test, pilot, seeds=SEEDS):
    d = RR / "rv14" / ("results_pilot" if pilot else "results") / tag
    out = []
    for s in seeds:
        f = d / f"{CELL}_s{s}__{test}.json"
        if not f.exists():
            return None
        out.append({r["match"]: r for r in load_rows(f, f"{r10_s.P7}/{test}.jsonl", r10_s.PARSE)})
    return out


def vals(rs, f, keys=None):
    return [{k: f(r) for k, r in run.items() if keys is None or k in keys} for run in rs]


def old_grid(tag, s, t):
    d = RR / "r19" / "results" / "grid" / "l70i" if tag == "l70i" else RR / "r9g" / "results" / "grid"
    if tag == "l31i" and s in (43, 44):  # the new arm's card, so each seed compares on one card (notes/predictions_rv15_odds.md)
        d = RR / "rv15" / "results" / "grid_usual_pro"
    return d / f"grid_known_real_s{s}__{t}.json"


def pilot():
    out = {}
    for tag in MODELS:
        e = out[tag] = {}
        for t in (T19, M19, T25, M25):
            rs = new_runs(tag, t, True, (42,))
            if rs is None:
                e[t] = None
                continue
            r = rs[0]
            e[t] = {"n": len(r), "parsed_both": sum(x["t"] is not None and x["g"] is not None for x in r.values()),
                    **{m: 100 * float(np.mean([f(x) for x in r.values()])) for m, f in METRICS.items()}}
    return out


def full(models=MODELS, grid_seeds=SEEDS):
    out, P = {"models": {}, "grid_seeds": list(grid_seeds)}, {}
    mk = {t: {k: rps3(v[1], v[2]) for k, v in r10_s.market(t, AVG).items()} for t in (T19, T25)}
    for tag in models:
        new = {t: new_runs(tag, t, False) for t in (T19, M19, T25, M25)}
        old = {t: arm(tag, "known_real", t, SEEDS) for t in (T19, M19, T25, M25)}
        assert all(new.values()) and all(old.values()), tag
        e = out["models"][tag] = {}
        for m, f in METRICS.items():
            e[m] = {"new": 100 * float(np.mean([f(x) for run in new[T19] for x in run.values()])),
                    "old": 100 * float(np.mean([f(x) for run in old[T19] for x in run.values()])),
                    "new_minus_old": slim(club_v([(1.0, "new", T19, vals(new[T19], f)), (-1.0, "old", T19, vals(old[T19], f))]))}
            P.setdefault(m, {})[tag] = e[m]["new_minus_old"]["p"]
        e["unlock"] = {"new": slim(club_t(r18_s.unlock_terms("n", new))), "old": slim(club_t(r18_s.unlock_terms("o", old))),
                       "new_minus_old": slim(club_t(r18_s.unlock_terms("n", new) + r18_s.unlock_terms("o", old, -1)))}
        P.setdefault("unlock", {})[tag] = e["unlock"]["new_minus_old"]["p"]
        for t, k in ((T19, "k19"), (T25, "k25")):
            fav = r10_s.fav_rows(r10_s.market(t, AVG))
            e[f"favourite_{k}"] = slim(club_v([(1.0, "new", t, vals(new[t], METRICS["stated"])), (-1.0, "fav", t, vals(fav, METRICS["stated"]))]))
            P.setdefault(f"favourite_{k}", {})[tag] = e[f"favourite_{k}"]["p"]
            if not grid_seeds:  # the answers only (the primary measures); the grids follow
                continue
            gn = [grid_scores(RR / "rv14" / "results" / "grid" / tag / f"grid_{CELL}_s{s}__{t}.json", t) for s in grid_seeds]
            go = [grid_scores(old_grid(tag, s, t), t) for s in grid_seeds]
            gn = [{x: g[x]["implied"] for x in g if x in mk[t]} for g in gn]
            go = [{x: g[x]["implied"] for x in g if x in mk[t]} for g in go]
            e[f"rps_{k}"] = {"new": float(np.mean([np.mean(list(r.values())) for r in gn])),
                             "old": float(np.mean([np.mean(list(r.values())) for r in go])),
                             "market": float(np.mean(list(mk[t].values()))),
                             "edge_new": slim(club_v([(1.0, "mkt", t, [mk[t]]), (-1.0, "m", t, gn)])),
                             "old_minus_new": slim(club_v([(1.0, "o", t, go), (-1.0, "n", t, gn)]))}
            P.setdefault(f"rps_edge_{k}", {})[tag] = e[f"rps_{k}"]["edge_new"]["p"]
    out["holm"] = {m: r18_s.holm(p) for m, p in P.items()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--models", nargs="+", default=list(MODELS), help="a dry run on the models finished so far")
    ap.add_argument("--grid-seeds", nargs="+", type=int, default=list(SEEDS), help="a dry run on the grids finished so far")
    ap.add_argument("--answers-only", action="store_true", help="the measures from the answers, Holm over both models, no grids")
    args = ap.parse_args()
    if args.answers_only:
        args.grid_seeds = []
    dry = tuple(args.models) != MODELS or (tuple(args.grid_seeds) != SEEDS and not args.answers_only)
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {"status": "post hoc: blind review 14, item 12; owner's yes 4:52 pm ET, Nov 3, 2026; notes/predictions_rv14.md",
           "definitions": __doc__, **({"pilot": pilot()} if args.pilot else full(tuple(args.models), tuple(args.grid_seeds)))}
    print(json.dumps(out.get("pilot", out.get("models")), indent=1, default=float)[:6000])
    # One model finished with all its grids (the 8B before the 70B): rv14a_s_<tag>.json, Holm over that model alone.
    one = tuple(args.grid_seeds) == SEEDS and len(args.models) == 1
    name = ("rv14a_s_pilot.json" if args.pilot else f"rv14a_s_{args.models[0]}.json" if one else "rv14a_s_dry.json" if dry
            else "rv14a_s_answers.json" if args.answers_only else "rv14a_s.json")
    (HERE / name).write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
