"""Round rv33, POST HOC (asked for by the coordinator on Nov 17, 2026, after the rationales were read and before any
forecaster was trained or any result was seen; every number here is labelled post hoc in the paper). CPU only, from the same saved
outputs as the registered analysis (rv33_s.py), with its loaders and the paper's club-aware intervals.

    python rv33p_s.py --repo <football-llm-scaling checkout> [--results D --prompts P --out F]

The written rationales often name the stronger side (101 of 223 say one side "holds an advantage", the higher-rated side in 100), so
a forecaster's own reasoning may steer its result toward the favourite. The sharpest sign of recall reaching the reasoning is the
reasoning backing the true winner when that winner is the lower-rated side, more often before the cutoff than after.
  verdict   a reasoning backs side S (one of the match's two clubs, names shown) if it says S "holds / has / enjoys / boasts" an
            advantage or edge (up to two words between), S "is / are / appears / looks / seems" (the) stronger, better or superior, or
            something "favours" S; if both sides or neither match, it backs no side
  rated     the higher-rated side is the home side if its Elo plus 60 (the home advantage the study's ratings use) is at least the away
            side's, else the away side; an upset is a match won by the lower-rated side
  upset     on the upsets of each season, names shown: the share of answers whose reasoning backs the winner, and the share whose
            stated result is the winner; 2019-20 (before every cutoff) against 2025-26 (after), and the difference, club-aware (rule
            "stated" on rows whose label is the backed side's result; no verdict counts as not backing)
  overall   on every names-shown answer: the share whose reasoning backs a side, and of those the share backing the higher-rated side
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import r10_s
from rerun_numbers import RR
from rv30_s import club

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rv33_s as S  # noqa: E402

T19, T25 = S.T19, S.T25
HFA = 60.0


def verdict(text: str, home: str, away: str):
    hit = set()
    for side, name in (("home_win", home), ("away_win", away)):
        n = re.escape(name)
        pats = (rf"\b{n}\s+(holds?|has|have|enjoys?|boasts?)\s+(\w+\s+){{0,2}}(advantage|edge)\b",
                rf"\b{n}\s+(is|are|appears?|looks?|seems?)\s+(\w+\s+)?(the\s+)?(stronger|better|superior)\b",
                rf"\bfavou?r(s|ing)?\s+{n}\b")
        if any(re.search(p, text, re.IGNORECASE) for p in pats):
            hit.add(side)
    return next(iter(hit)) if len(hit) == 1 else None


def analyse(results: Path, prompts: Path) -> dict:
    out = {"status": "post hoc: asked for before any forecaster was trained or any result seen (Nov 17, 2026)", "definitions": __doc__,
           "models": {}}
    meta = {t: {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"] for l in open(prompts / f"{t}.jsonl")} for t in (T19, T25)}
    rated = {t: {k: ("home_win" if m["elo_h"] + HFA >= m["elo_a"] else "away_win") for k, m in meta[t].items()} for t in (T19, T25)}
    upsets = {t: [k for k, m in meta[t].items() if m["result"] != "draw" and m["result"] != rated[t][k]] for t in (T19, T25)}
    out["upsets"] = {t: len(upsets[t]) for t in (T19, T25)}
    strip = lambda e: {k: v for k, v in e.items() if k != "n"}
    for tag in S.TAGS:
        V, A = {}, {}
        e = out["models"][tag] = {}
        for t in (T19, T25):
            runs, reas = S.rows_rv33(results, prompts, tag, t)
            A[t] = [{k: r[k] for k in upsets[t]} for r in runs]
            V[t] = [{k: {**r[k], "t": verdict(rs[k], meta[t][k]["home_team"], meta[t][k]["away_team"])} for k in upsets[t]}
                    for r, rs in zip(runs, reas)]
            allv = [(verdict(rs[k], meta[t][k]["home_team"], meta[t][k]["away_team"]), rated[t][k]) for rs in reas for k in rs]
            backed = [(v, r) for v, r in allv if v]
            e[t] = {"backs_a_side": 100 * float(np.mean([v is not None for v, _ in allv])),
                    "backs_higher_rated_of_those": 100 * float(np.mean([v == r for v, r in backed])) if backed else None,
                    "upset_reasoning_backs_winner": 100 * float(np.mean([r10_s.correct(x, "stated") for r in V[t] for x in r.values()])),
                    "upset_stated_is_winner": 100 * float(np.mean([r10_s.correct(x, "stated") for r in A[t] for x in r.values()]))}
        e["upset_reasoning_19_minus_25"] = strip(club([(1, "v", T19, V[T19]), (-1, "v", T25, V[T25])], metric="stated"))
        e["upset_stated_19_minus_25"] = strip(club([(1, "a", T19, A[T19]), (-1, "a", T25, A[T25])], metric="stated"))
    return out


def self_test() -> None:
    assert verdict("Liverpool holds a significant advantage over Brighton.", "Liverpool", "Brighton") == "home_win"
    assert verdict("Brighton are the stronger side, though Liverpool score more.", "Liverpool", "Brighton") == "away_win"
    assert verdict("Recent form favours Brighton.", "Liverpool", "Brighton") == "away_win"
    assert verdict("Liverpool has a higher Elo rating than Brighton.", "Liverpool", "Brighton") is None
    assert verdict("Liverpool holds an advantage in Elo, Brighton has the edge in form.", "Liverpool", "Brighton") is None
    print("POST HOC SELF-TEST PASSES")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--results", type=Path, default=RR / "rv33" / "results")
    ap.add_argument("--prompts", type=Path, default=RR / "rv33" / "prompts")
    ap.add_argument("--out", type=Path, default=Path(r10_s.__file__).resolve().parent / "rv33p_s.json")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    self_test()
    if a.self_test:
        return 0
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = analyse(a.results, a.prompts)
    f = lambda e: f"{e['point']:+.1f} [{e['ci95'][0]:+.1f}, {e['ci95'][1]:+.1f}]"
    print("upsets (won by the lower-rated side):", out["upsets"])
    for tag in S.TAGS:
        e = out["models"][tag]
        print(tag, " | ".join(f"{t}: backs a side {e[t]['backs_a_side']:.1f}%, higher-rated of those {e[t]['backs_higher_rated_of_those']}, "
                              f"on upsets reasoning backs the winner {e[t]['upset_reasoning_backs_winner']:.1f}%, stated result the winner "
                              f"{e[t]['upset_stated_is_winner']:.1f}%" for t in (T19, T25)),
              f"| 19 minus 25: reasoning {f(e['upset_reasoning_19_minus_25'])}, stated {f(e['upset_stated_19_minus_25'])}")
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
