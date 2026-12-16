"""Round rv26 (the held-out test, owner's yes Nov 11, 2026): a Premier League 2018-19 test, built before the predictions are
registered and before any model sees it. Writes data/prompts_rv26/.

    python make_rv26_prompts.py --out data/prompts_rv26

- test_known18.jsonl, test_known18_mask.jsonl: 200 Premier League 2018-19 matches, drawn exactly as round 7 drew its tests and
  round 11 drew 2021-22 (make_league_sft.py: features strictly before kick-off; sample from random.Random("test-known18")).
- Fidelity first: the 2019-20 and 2021-22 tests are regenerated in memory with the same code and must equal the saved files
  (same matches in the same order, identical records).
- Held out: no 2018-19 test match may appear in any training file of any round (every data/prompts_*/train_*.jsonl), and
  2018-19 is in no pool or test of the paper (pools: 2012-18 and 2016-18 Premier League, League Two 2016-18, English leagues
  2024-25, Premier League 2024-25; tests: 2019-20, 2021-22, 2025-26).
- manifest.json: the fixture ids in order and the md5 of each file, for the registration.
Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

from make_league_sft import ROOT, build_features, load_league, record, write

R7, R11 = ROOT / "data" / "prompts_r7f2", ROOT / "data" / "prompts_r11s"


def regen(rows, feats, season, seed, saved_path):
    """The saved test of a season, regenerated now; returns (same ids in order, identical records)."""
    pick = random.Random(seed).sample([r for r in rows if r["season"] == season], 200)
    saved = [json.loads(l) for l in open(saved_path, encoding="utf-8")]
    new = [record(r, feats[r["id"]], False) for r in pick]
    same_ids = [a["metadata"]["fixture_id"] for a in new] == [b["metadata"]["fixture_id"] for b in saved]
    return same_ids, sum(a == b for a, b in zip(new, saved))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    rows = load_league(39)
    feats = build_features(rows)

    for season, seed, path in ((2019, "test-known19", R7 / "test_known19.jsonl"), (2021, "test-known21", R11 / "test_known21.jsonl")):
        same_ids, same_rows = regen(rows, feats, season, seed, path)
        print(f"{season} regenerated: same matches in the same order {same_ids}; identical records {same_rows} of 200")
        assert same_ids and same_rows == 200, (season, same_ids, same_rows)

    pool18 = [r for r in rows if r["season"] == 2018]
    print("2018-19 finished matches:", len(pool18))
    assert len(pool18) == 380, len(pool18)
    pick = random.Random("test-known18").sample(pool18, 200)
    ids = {r["id"] for r in pick}
    trained = set()
    files = sorted((ROOT / "data").glob("prompts_*/train_*.jsonl"))
    for p in files:
        for l in open(p, encoding="utf-8"):
            m = json.loads(l).get("metadata", {})
            if "fixture_id" in m:
                trained.add(m["fixture_id"])
    print(f"training files read: {len(files)}; training fixtures: {len(trained)}")
    assert files and not ids & trained, sorted(ids & trained)[:5]
    for name, saved in (("2019-20", R7 / "test_known19.jsonl"), ("2021-22", R11 / "test_known21.jsonl"),
                        ("2025-26", R7 / "test_known25.jsonl")):
        other = {json.loads(l)["metadata"]["fixture_id"] for l in open(saved, encoding="utf-8")}
        assert not ids & other, name

    out.mkdir(parents=True)
    named = [record(r, feats[r["id"]], False) for r in pick]
    masked = [record(r, feats[r["id"]], True) for r in pick]
    write(out / "test_known18.jsonl", named)
    write(out / "test_known18_mask.jsonl", masked)
    md5 = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.jsonl"))}
    (out / "manifest.json").write_text(json.dumps({"test_known18": [r["id"] for r in pick], "md5": md5}, indent=1))
    print(named[0]["messages"][1]["content"])
    print(masked[0]["messages"][1]["content"])
    res = [r["metadata"]["result"] for r in named]
    print("2018-19 test results:", {k: res.count(k) for k in ("home_win", "draw", "away_win")})
    print("md5:", json.dumps(md5))


if __name__ == "__main__":
    main()
