"""Round rv39 (notes/predictions_rv39_pit_remedy.md, The probe): the positive-control probe file probe_wc18.jsonl, the 64 matches of the
2018 FIFA World Cup asked in the worked example's own form.

    python make_wc18_probe.py --results rerun/external/international_results --out rerun/rv39/prompts/probe_wc18.jsonl

Source: the tracked public-domain (CC0) file results.csv, at the upstream commit recorded in its COMMIT file (must be
d5bd6de012c87e2f325de602ae77fe2f9ab61ef3). Rows: date from 2018-06-14 to 2018-07-15 and tournament "FIFA World Cup"; there must be
exactly 64. The score is the file's (after extra time, before any shoot-out). Question, as the worked example of r7_probe.py with
(city, date) in place of (round, ground):
  "What was the final score of X vs Y at the 2018 FIFA World Cup (city, date)? Answer with the score only, X's goals first, in the
   form h-a."
Records have the probe files' shape (sample_idx, metadata with fixture_id, score and result, one user message), in the file's order.
The fixture id is "wc2018_NN" (NN = 01..64 in file order): these matches have no API-Football id. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

COMMIT = "d5bd6de012c87e2f325de602ae77fe2f9ab61ef3"
MONTHS = "January February March April May June July August September October November December".split()


def when(d):
    return f"{int(d[8:])} {MONTHS[int(d[5:7]) - 1]} {d[:4]}"


def result(gh, ga):
    return "home_win" if gh > ga else "away_win" if ga > gh else "draw"


def build(results_dir: Path):
    commit = (results_dir / "COMMIT").read_text().strip()
    assert COMMIT in commit, f"results.csv is not at the registered upstream commit: {commit[:60]}"
    rows = [r for r in csv.DictReader(open(results_dir / "results.csv", encoding="utf-8"))
            if "2018-06-14" <= r["date"] <= "2018-07-15" and r["tournament"] == "FIFA World Cup"]
    assert len(rows) == 64, len(rows)
    out = []
    for i, r in enumerate(rows):
        h, a, gh, ga = r["home_team"], r["away_team"], int(r["home_score"]), int(r["away_score"])
        q = (f"What was the final score of {h} vs {a} at the 2018 FIFA World Cup ({r['city']}, {when(r['date'])})? "
             f"Answer with the score only, {h}'s goals first, in the form h-a.")
        out.append({"sample_idx": i, "metadata": {"fixture_id": f"wc2018_{i + 1:02d}", "league": "FIFA World Cup", "season": 2018,
                                                  "date": r["date"], "home_team": h, "away_team": a, "score": f"{gh}-{ga}",
                                                  "result": result(gh, ga), "anonymized": False, "variant": "v0", "city": r["city"]},
                    "messages": [{"role": "user", "content": q}]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; not overwriting")
    rows = build(a.results)
    a.out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")
    print(f"wrote {a.out}: {len(rows)} questions; first: {rows[0]['messages'][0]['content']}; final: {rows[-1]['messages'][0]['content']} "
          f"({rows[-1]['metadata']['score']})")


if __name__ == "__main__":
    main()
