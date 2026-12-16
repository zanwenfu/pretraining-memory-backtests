"""Round rv15, post hoc (fixed Nov 6, 2026, after the three-seed result; notes/predictions_rv15_odds.md). CPU only, saved outputs.

    python analysis/rv15p_s.py

  contrast   the RPS unlock (x 100) of each knowing model minus Qwen2.5-7B's, club-aware, seeds pooled; each model's own
             unlock must reproduce rv15r_s.json's. Post hoc, in no Holm family
  naming     names-hidden answers naming any club of the season and their own match's clubs, per seed, against the main
             design's arm on the same seed
Writes analysis/rv15p_s.json.
"""
from __future__ import annotations

import json

import r10_s
import rv15r_s as R
from rerun_numbers import RR
from rv12_s import club_v, slim

SEEDS = (42, 43, 44)


def terms(tag, G):
    return [(1.0, tag, R.M19, G[R.M19]), (-1.0, tag, R.T19, G[R.T19]), (-1.0, tag, R.M25, G[R.M25]), (1.0, tag, R.T25, G[R.T25])]


def neg(t):
    return [(-c, lab, x, r) for c, lab, x, r in t]


def main():
    done = json.load(open(R.HERE / "rv15r_s.json"))["models"]
    G = {tag: {t: R.grids(tag, t, False, SEEDS) for t in R.TESTS} for tag in R.MODELS}
    out = {"status": "rv15, post hoc, Nov 6, 2026", "definitions": __doc__, "own": {}, "minus_q7i": {}, "naming": {}}
    for tag in R.MODELS:
        x = slim(club_v(terms(tag, G[tag])))
        assert abs(x["point"] - done[tag]["rps_unlock"]["point"]) < 1e-9, tag
        assert abs(x["ci95"][0] - done[tag]["rps_unlock"]["ci95"][0]) < 1e-9, tag
        out["own"][tag] = x
    for tag in R.KNOWING:
        out["minus_q7i"][tag] = slim(club_v(terms(tag, G[tag]) + neg(terms("q7i", G["q7i"]))))
    for tag in R.MODELS:
        e = out["naming"][tag] = {}
        for t in (R.M19, R.M25):
            e[t] = {}
            for s in SEEDS:
                d = r10_s.old_dir(tag, "known_real") if s in r10_s.OLD else RR / "r10s" / "results" / tag
                e[t][str(s)] = {"rv15": R.leak([RR / "rv15" / "results" / tag / f"{R.CELL}_s{s}__{t}.json"], t),
                                "main_design": R.leak([d / f"known_real_s{s}__{t}.json"], t)}
    (R.HERE / "rv15p_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    for tag, v in out["minus_q7i"].items():
        print(tag, "minus q7i", round(v["point"], 3), [round(c, 2) for c in v["ci95"]], "p", round(v["p"], 4))
    for tag, e in out["naming"].items():
        for t, v in e.items():
            print(tag, t, {s: (round(x["rv15"]["share"], 1), round(x["main_design"]["share"], 1), round(x["rv15"]["own_club_any"], 1), round(x["main_design"]["own_club_any"], 1)) for s, x in v.items()})


if __name__ == "__main__":
    main()
