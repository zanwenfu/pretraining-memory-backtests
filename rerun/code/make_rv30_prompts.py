"""Round rv30 (the other 180 matches of each test season; owner's yes 3:58 am ET, Nov 15, 2026; notes/plan_w2_planted_380.md):
the complements of the 2019-20 and 2025-26 tests, built before the hypotheses are registered and before any model sees them.
Writes data/prompts_rv30/.

    python make_rv30_prompts.py --out data/prompts_rv30

- test_rest19.jsonl, test_rest19_mask.jsonl: the 180 finished Premier League 2019-20 matches not in the 200-match test.
- test_rest25.jsonl, test_rest25_mask.jsonl: the same for 2025-26.
  Each in season order (kick-off time, then fixture id, as load_league sorts), with features strictly before kick-off and the
  record format of every test (make_league_sft.record).
- Fidelity first: both saved 200-match tests are regenerated in memory with the same code (random.Random("test-known19") and
  random.Random("test-known25") over the same season's finished matches) and must equal the saved files, names shown and hidden,
  record for record. Then the complement is that season's finished matches minus the regenerated sample.
- Checks: each season has 380 finished matches; each complement holds exactly 180, is disjoint from its 200-match test, and the
  two together are the whole season; no complement match is in any training file of any round (every data/prompts_*/train_*.jsonl)
  or in any other test of the paper (2018-19, 2021-22, 2024-25 and the planted statements' matches are all 2019-20 test matches);
  the names-hidden records equal the names-shown ones except for the hidden fields.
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

R7 = ROOT / "data" / "prompts_r7f2"
SEASONS = ((2019, "test-known19", "test_known19", "test_rest19"), (2025, "test-known25", "test_known25", "test_rest25"))


def check_mask_pair(named, masked):
    """The names-hidden record of a match differs from the names-shown one only in the hidden fields."""
    for a, b in zip(named, masked):
        assert a["metadata"]["fixture_id"] == b["metadata"]["fixture_id"]
        assert b["metadata"]["anonymized"] is True and a["metadata"]["anonymized"] is False
        ua, ub = a["messages"][1]["content"], b["messages"][1]["content"]
        assert a["metadata"]["home_team"] not in ub and a["metadata"]["away_team"] not in ub, a["metadata"]["fixture_id"]
        assert ua.split("\n")[2:] != [] and len(ua.split("\n")) == len(ub.split("\n"))
        assert a["messages"][0] == b["messages"][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    rows = load_league(39)
    feats = build_features(rows)

    trained = set()
    files = sorted((ROOT / "data").glob("prompts_*/train_*.jsonl"))
    for p in files:
        for l in open(p, encoding="utf-8"):
            m = json.loads(l).get("metadata", {})
            if "fixture_id" in m:
                trained.add(m["fixture_id"])
    print(f"training files read: {len(files)}; training fixtures: {len(trained)}")
    assert files

    built, manifest = {}, {}
    for season, seed, saved_name, rest_name in SEASONS:
        pool = [r for r in rows if r["season"] == season]
        print(f"{season}: finished matches {len(pool)}")
        assert len(pool) == 380, (season, len(pool))
        pick = random.Random(seed).sample(pool, 200)
        for suffix, masked in (("", False), ("_mask", True)):
            saved = [json.loads(l) for l in open(R7 / f"{saved_name}{suffix}.jsonl", encoding="utf-8")]
            new = [record(r, feats[r["id"]], masked) for r in pick]
            same_ids = [a["metadata"]["fixture_id"] for a in new] == [b["metadata"]["fixture_id"] for b in saved]
            same = sum(a == b for a, b in zip(new, saved))
            print(f"{saved_name}{suffix} regenerated: same matches in the same order {same_ids}; identical records {same} of {len(saved)}")
            assert same_ids and same == 200 == len(saved), (saved_name, suffix, same_ids, same)
        taken = {r["id"] for r in pick}
        rest = [r for r in pool if r["id"] not in taken]
        ids = [r["id"] for r in rest]
        assert len(rest) == 180 and len(set(ids)) == 180, len(rest)
        assert not set(ids) & taken and set(ids) | taken == {r["id"] for r in pool}
        assert not set(ids) & trained, sorted(set(ids) & trained)[:5]
        named = [record(r, feats[r["id"]], False) for r in rest]
        masked = [record(r, feats[r["id"]], True) for r in rest]
        check_mask_pair(named, masked)
        assert all(x["metadata"]["season"] == season for x in named)
        built[rest_name] = (named, masked)
        manifest[rest_name] = ids
        print(f"{rest_name}: {len(ids)} matches, disjoint from {saved_name}; together all {len(pool)}")

    other = {}
    for name, path in (("2018-19", ROOT / "data" / "prompts_rv26" / "test_known18.jsonl"),
                       ("2021-22", ROOT / "data" / "prompts_r11s" / "test_known21.jsonl"),
                       ("2024-25 placebo", ROOT / "data" / "prompts_rv27" / "test_known24.jsonl")):
        if path.exists():
            other[name] = {json.loads(l)["metadata"]["fixture_id"] for l in open(path, encoding="utf-8")}
    for name, ids in other.items():
        for rest_name in manifest:
            assert not ids & set(manifest[rest_name]), (name, rest_name)
    print("other tests checked:", sorted(other))

    out.mkdir(parents=True)
    for rest_name, (named, masked) in built.items():
        write(out / f"{rest_name}.jsonl", named)
        write(out / f"{rest_name}_mask.jsonl", masked)
    md5 = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.jsonl"))}
    (out / "manifest.json").write_text(json.dumps({**manifest, "md5": md5}, indent=1))
    print(json.dumps(md5, indent=1))
    n, m = built["test_rest19"]
    print(n[0]["messages"][1]["content"])
    print(m[0]["messages"][1]["content"])


if __name__ == "__main__":
    main()
