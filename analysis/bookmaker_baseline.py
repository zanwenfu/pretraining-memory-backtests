"""Bookmaker baseline for the Premier League tests: the closing-odds favourite and the market's probabilities.

    python analysis/bookmaker_baseline.py --repo <football-llm-scaling checkout>

Odds: football-data.co.uk season files E0 for 2019-20 and 2025-26, downloaded by hand by the owner on Oct 25, 2026
(rerun/external/football_data_couk/). Closing average odds (AvgCH/AvgCD/AvgCA). The favourite is the lowest of the
three; market probabilities are the inverse odds normalised to sum to one. Each test match is matched on date and teams.

For every 2x2 arm with results on these tests (round 7 Llama-3.1-8B, round 8 H1 models, round 8 H3 70B, round 9 G),
the stated winner (result_first) and the score-implied winner (score_first) are compared with the favourite per match,
seeds pooled, exact sign-flip test, as r7_f2_checks.py does for Elo. Writes analysis/bookmaker_baseline.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

from r7_f2_checks import paired
from rerun_numbers import RR, load_rows

HERE = Path(__file__).resolve().parent
ODDS = RR / "external" / "football_data_couk"
PROMPTS = "r7f2/prompts"
TESTS = {"test_known19": "E0_2019-20", "test_known19_mask": "E0_2019-20",
         "test_known25": "E0_2025-26", "test_known25_mask": "E0_2025-26"}
NAMES = {"Man City": "Manchester City", "Man United": "Manchester United", "Sheffield United": "Sheffield Utd",
         "Nott'm Forest": "Nottingham Forest"}
OUTCOMES = ("home_win", "draw", "away_win")
CELLS = ("known_real", "known_fake", "unknown_real", "unknown_fake", "knownmask_real", "knownmask_fake",
         "post24_real", "post24_fake")
SEEDS = (42, 43, 44)
# Result folders holding <cell>_s<seed>__<test>.json files on the round-7 Premier League tests.
SOURCES = {"Llama-3.1-8B-I (round 7)": RR / "r7f2" / "results",
           **{f"{m} (H1)": RR / "r8h1" / "results" / m for m in ("l31i", "l3i", "mi", "q14i", "q3", "q7i", "g2i", "g3i")},
           "Llama-3.1-70B-I (H3)": RR / "r8h3" / "results",
           "Llama-3.1-8B-I (G)": RR / "r9g" / "results" / "l31i", "Llama-3.1-70B-I (G)": RR / "r9g" / "results" / "l70i"}


def market(test):
    """{fixture_id: (favourite, (pH, pD, pA))} for the test's matches."""
    rows = {}
    for r in csv.DictReader(open(ODDS / TESTS[test] / "E0.csv", encoding="utf-8-sig")):
        d, m, y = r["Date"].split("/")
        key = (f"{y if len(y) == 4 else '20' + y}-{m}-{d}", NAMES.get(r["HomeTeam"], r["HomeTeam"]),
               NAMES.get(r["AwayTeam"], r["AwayTeam"]))
        odds = [float(r[c]) for c in ("AvgCH", "AvgCD", "AvgCA")]
        inv = [1 / o for o in odds]
        rows[key] = (OUTCOMES[odds.index(min(odds))], tuple(v / sum(inv) for v in inv), r["FTR"], r["FTHG"], r["FTAG"])
    out = {}
    for line in open(RR / PROMPTS / f"{test}.jsonl"):
        m = json.loads(line)["metadata"]
        hit = rows[(m["date"], m["home_team"], m["away_team"])]
        assert f"{hit[3]}-{hit[4]}" == m["score"], (m, hit)  # the two sources agree on the final score
        out[m["fixture_id"]] = (hit[0], hit[1], m["result"])
    return out


def rps(p, y):
    """Ranked probability score over home win, draw, away win (lower is better)."""
    obs = [float(o == y) for o in OUTCOMES]
    cp = co = s = 0.0
    for i in range(2):
        cp += p[i]
        co += obs[i]
        s += (cp - co) ** 2
    return s / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    out = {"_source": "football-data.co.uk E0 2019-20 and 2025-26, closing average odds; downloaded by the owner by hand, Oct 25, 2026"}
    for test in TESTS:
        mk = market(test)
        n = len(mk)
        fav = {k: {"y": y, "t": f, "s": f, "g": None, "gt": None} for k, (f, _, y) in mk.items()}
        res = out[test] = {"n": n, "favourite_acc": 100 * sum(f == y for f, _, y in mk.values()) / n,
                           "market_rps": sum(rps(p, y) for _, p, y in mk.values()) / n,
                           "favourite_is_draw": sum(f == "draw" for f, _, _ in mk.values())}
        for name, d in SOURCES.items():
            for cell in CELLS:
                runs = []
                for s in SEEDS:
                    f = d / f"{cell}_s{s}__{test}.json"
                    if f.exists():
                        runs.append({r["match"]: r for r in load_rows(f, f"{PROMPTS}/{test}.jsonl", parse_output)})
                if len(runs) == len(SEEDS):
                    res[f"{name} | {cell}"] = {rule: paired(runs, [fav], rule) for rule in ("result_first", "score_first")}
    (HERE / "bookmaker_baseline.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for test, res in out.items():
        if test.startswith("_"):
            continue
        print(f"{test}: n={res['n']} favourite {res['favourite_acc']:.1f}% (draw favourites {res['favourite_is_draw']}), "
              f"market RPS {res['market_rps']:.3f}")
        for k, v in res.items():
            if " | " in k:
                st, sc = v["result_first"], v["score_first"]
                print(f"  {k:42s} stated {st['a_rate']:5.1f} ({st['diff_pts']:+5.1f}, p={st['p']:.3g})  "
                      f"score-implied {sc['a_rate']:5.1f} ({sc['diff_pts']:+5.1f}, p={sc['p']:.3g})")


if __name__ == "__main__":
    main()
