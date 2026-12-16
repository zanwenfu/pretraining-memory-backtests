"""Round rv15, the card difference (notes/predictions_rv15_odds.md): one adapter's score grids from two cards, row for row.
Post hoc: a check on the method, not one of the round's predictions. CPU only, saved outputs.

    python analysis/rv15c_s.py --repo <football-llm-scaling checkout>
    python analysis/rv15c_s.py --repo <checkout> --first A.json --second B.json --test test_known19 --out name   (any pair)

Per test and over the two 2019-20 tests together (400 prompts), the per-match implied RPS (x 100), second card minus first:
mean, SD, largest absolute difference, the plain paired interval, and the club-aware one (rv12_s.club_v; one adapter on each
side, so no seed term). hidden_minus_shown is the same for (hidden - shown): what a difference within one adapter could see.
noreason: the no-reasoning comparison of the paper (usual minus new, Llama-3.1-8B, three seeds), which crosses cards on two of
them (usual arm A5000; new arm seed 42 A5000, seeds 43-44 RTX Pro 6000), pooled as a known answer and seed by seed.
--same-card: the same comparison with the usual arm's seeds 43-44 regenerated on the RTX Pro 6000 (rv15_usualgrid.sbatch), so each
seed compares on one card; writes analysis/rv15c_s_samecard.json with the cross-card figures alongside.
Writes analysis/rv15c_s.json (rv15c_s_<name>.json with --out).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

import r10_s
from r13_s import AVG
from r9_g import grid_scores
from r9_g2 import rps3
from rerun_numbers import RR
from rv12_s import club_v, slim

HERE = Path(__file__).resolve().parent
T19, M19 = "test_known19", "test_known19_mask"
CELL, SEED = "fc_real", 42
TAGS = ("l31i", "q7i")


def implied(f, test):
    return {k: v["implied"] for k, v in grid_scores(f, test).items()}


def plain(d):
    """x 100, per-match differences."""
    d = 100 * np.asarray(d, dtype=float)
    se = float(np.std(d, ddof=1) / np.sqrt(len(d)))
    t95, t90 = stats.t.ppf(0.975, len(d) - 1), stats.t.ppf(0.95, len(d) - 1)
    return {"n": len(d), "mean": float(d.mean()), "sd": float(np.std(d, ddof=1)), "largest_abs": float(np.abs(d).max()),
            "mean_abs": float(np.abs(d).mean()), "se_paired": se, "ci95_paired": [float(d.mean() - t95 * se), float(d.mean() + t95 * se)],
            "ci90_paired": [float(d.mean() - t90 * se), float(d.mean() + t90 * se)]}


def pair(a, b, test):
    ks = sorted(set(a) & set(b))
    a, b = {k: a[k] for k in ks}, {k: b[k] for k in ks}
    return {**plain([b[k] - a[k] for k in ks]), "club": slim(club_v([(1.0, "second", test, [b]), (-1.0, "first", test, [a])]))}


def adapter(tag):
    d = RR / "rv15" / "results"
    F = {t: implied(d / "grid" / tag / f"grid_{CELL}_s{SEED}__{t}.json", t) for t in (T19, M19)}
    S = {t: implied(d / "grid_samecard" / tag / f"grid_{CELL}_s{SEED}__{t}.json", t) for t in (T19, M19)}
    ks = sorted(F[T19])
    assert all(sorted(x[t]) == ks for x in (F, S) for t in (T19, M19)) and len(ks) == 200
    both = [S[t][k] - F[t][k] for t in (T19, M19) for k in ks]
    return {"shown": pair(F[T19], S[T19], T19), "hidden": pair(F[M19], S[M19], M19),
            "both_400": {**plain(both), "club": slim(club_v([(0.5, "s", T19, [S[T19]]), (0.5, "sh", M19, [S[M19]]),
                                                             (-0.5, "f", T19, [F[T19]]), (-0.5, "fh", M19, [F[M19]])]))},
            "hidden_minus_shown": {**plain([(S[M19][k] - S[T19][k]) - (F[M19][k] - F[T19][k]) for k in ks]),
                                   "club": slim(club_v([(1.0, "sh", M19, [S[M19]]), (-1.0, "s", T19, [S[T19]]),
                                                        (-1.0, "fh", M19, [F[M19]]), (1.0, "f", T19, [F[T19]])]))},
            "levels": {"first": {t: 100 * float(np.mean(list(F[t].values()))) for t in F},
                       "second": {t: 100 * float(np.mean(list(S[t].values()))) for t in S}}}


def noreason(same_card=False):
    out = {}
    for t in (T19, "test_known25"):
        mk = r10_s.market(t, AVG)
        rs = {s: [{k: v for k, v in implied(f, t).items() if k in mk} for f in (
            RR / "rv15" / "results" / "grid_usual_pro" / f"grid_known_real_s{s}__{t}.json" if same_card and s != 42
            else RR / "r9g" / "results" / "grid" / f"grid_known_real_s{s}__{t}.json",
            RR / "rv14" / "results" / "grid" / "l31i" / f"grid_known_real_noreason_s{s}__{t}.json")] for s in (42, 43, 44)}
        out[t] = {"pooled": slim(club_v([(1.0, "o", t, [rs[s][0] for s in rs]), (-1.0, "n", t, [rs[s][1] for s in rs])])),
                  **{str(s): pair(rs[s][1], rs[s][0], t) for s in rs}}
    return out


def usual_moved():
    """Usual arm, seeds 43-44: stored grids (A5000) to the same adapters on the RTX Pro 6000, per test, second card minus first."""
    return {t: {str(s): pair(implied(RR / "r9g" / "results" / "grid" / f"grid_known_real_s{s}__{t}.json", t),
                             implied(RR / "rv15" / "results" / "grid_usual_pro" / f"grid_known_real_s{s}__{t}.json", t), t)
                for s in (43, 44)} for t in (T19, "test_known25")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--first", type=Path)
    ap.add_argument("--second", type=Path)
    ap.add_argument("--test", default=T19)
    ap.add_argument("--out")
    ap.add_argument("--noreason-only", action="store_true")
    ap.add_argument("--same-card", action="store_true")
    args = ap.parse_args()
    if args.same_card:
        out = {"status": "no-reasoning comparison on one card per seed; rule fixed Nov 6, 2026, before any output", "cross_card": noreason(),
               "same_card": noreason(same_card=True), "usual_moved": usual_moved()}
        args.out = "samecard"
    elif args.noreason_only:
        out = noreason()
        args.out = "noreason"
    elif args.first:
        out = pair(implied(args.first, args.test), implied(args.second, args.test), args.test)
    else:
        out = {"status": "rv15 card difference, post hoc, Nov 4, 2026", "definitions": __doc__, "noreason": noreason(), "models": {t: adapter(t) for t in TAGS}}
    (HERE / (f"rv15c_s_{args.out}.json" if args.out else "rv15c_s.json")).write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    print(json.dumps(out.get("models", out), indent=1, default=float)[:6000])


if __name__ == "__main__":
    main()
