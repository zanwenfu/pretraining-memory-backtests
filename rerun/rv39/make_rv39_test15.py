"""Round rv39, batch 3 (conditional): the 2015-16 Premier League test. A copy of make_rv30_prompts.py (md5 47d80dff7b61a6a738950f796502e1c6)
with switches; with every switch at its default it is that script (the complements of the 2019-20 and 2025-26 tests).

    python make_rv39_test15.py --out data/prompts_rv30                                   (the original behaviour)
    python make_rv39_test15.py --out rerun/rv39/prompts --season 2015 --seed test-known15 --n 200 --no-complement \
        --fixtures rerun/external/api_football_raw/fixtures --r7 rerun/r7f2/prompts --train-glob 'rerun/*/prompts/train_*.jsonl' \
        --test-glob 'rerun/*/prompts/test_*.jsonl' 'rerun/restore_dec7/rerun/*/prompts/test_*.jsonl'

Switches (notes/predictions_rv39_pit_remedy.md, Batch 3 and Code and data):
  --season S --seed X --n N   the season, the sample seed and the sample size of the new test (default: none, the original's two)
  --no-complement             write the sample itself (test_known15.jsonl, names shown), not the season's complement
  --fixtures, --r7, --root    where the raw fixture files, the saved round-7 tests and the training files are (default: the
                              original's cluster paths under make_league_sft.ROOT); --train-glob, the training files' pattern;
                              --test-glob, the patterns of every test file of the paper (revision 4)
With --season: fidelity first, as the original: the saved test_known19 (and its names-hidden twin) is regenerated in memory with the
same code (random.Random("test-known19") over the 2019-20 season's finished matches) and must equal the saved file record for record.
Then the new sample: random.Random(seed).sample(season's finished matches, n), features strictly before kick-off, the record format of
every test (make_league_sft.record), names shown, in sample order (as test_known19 is). Checks: the season has 380 finished matches;
the sample is n distinct matches of that season; the overlap with the rv39 training pools (round 7's train_known_* and
train_unknown_*) must be zero; and (revision 4, third review B1) the overlap with every test file of the paper must be zero (exit 3
otherwise, after writing the file). Matches found in other rounds' training files (round r13d's 2,000-match Premier League pool and its
fake twin, which hold 340 of the season's 380 matches) are counted and listed as known: no rv39 adapter trains on them. Nothing is
overwritten.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import make_league_sft  # noqa: E402
from make_league_sft import ROOT, build_features, load_league, record, write  # noqa: E402

R7 = ROOT / "data" / "prompts_r7f2"
SEASONS = ((2019, "test-known19", "test_known19", "test_rest19"), (2025, "test-known25", "test_known25", "test_rest25"))
RV39_POOLS = ("train_known_real", "train_known_fake", "train_unknown_real", "train_unknown_fake")


def check_mask_pair(named, masked):
    """The names-hidden record of a match differs from the names-shown one only in the hidden fields."""
    for a, b in zip(named, masked):
        assert a["metadata"]["fixture_id"] == b["metadata"]["fixture_id"]
        assert b["metadata"]["anonymized"] is True and a["metadata"]["anonymized"] is False
        ua, ub = a["messages"][1]["content"], b["messages"][1]["content"]
        assert a["metadata"]["home_team"] not in ub and a["metadata"]["away_team"] not in ub, a["metadata"]["fixture_id"]
        assert ua.split("\n")[2:] != [] and len(ua.split("\n")) == len(ub.split("\n"))
        assert a["messages"][0] == b["messages"][0]


def trained_ids(pattern):
    return trained_ids_files(sorted(glob.glob(pattern)))


def trained_ids_files(files):
    trained, by_file = set(), {}
    for p in files:
        ids = set()
        for l in open(p, encoding="utf-8"):
            m = json.loads(l).get("metadata", {})
            if "fixture_id" in m:
                ids.add(m["fixture_id"])
        by_file[p] = ids
        trained |= ids
    return files, trained, by_file


def regenerate(rows, feats, r7, season, seed, saved_name):
    pool = [r for r in rows if r["season"] == season]
    assert len(pool) == 380, (season, len(pool))
    pick = random.Random(seed).sample(pool, 200)
    for suffix, masked in (("", False), ("_mask", True)):
        saved = [json.loads(l) for l in open(r7 / f"{saved_name}{suffix}.jsonl", encoding="utf-8")]
        new = [record(r, feats[r["id"]], masked) for r in pick]
        same_ids = [a["metadata"]["fixture_id"] for a in new] == [b["metadata"]["fixture_id"] for b in saved]
        same = sum(a == b for a, b in zip(new, saved))
        print(f"{saved_name}{suffix} regenerated: same matches in the same order {same_ids}; identical records {same} of {len(saved)}")
        assert same_ids and same == 200 == len(saved), (saved_name, suffix, same_ids, same)
    return pool, pick


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--season", type=int, default=None)
    ap.add_argument("--seed", default=None)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--no-complement", action="store_true")
    ap.add_argument("--fixtures", type=Path, default=None)
    ap.add_argument("--r7", type=Path, default=None)
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--train-glob", default=None)
    ap.add_argument("--test-glob", nargs="+", default=None)
    args = ap.parse_args()
    root = args.root or ROOT
    if args.fixtures:
        make_league_sft.FX = args.fixtures
    r7 = args.r7 or R7
    out = args.out if args.out.is_absolute() else root / args.out
    pattern = args.train_glob or str(root / "data" / "prompts_*" / "train_*.jsonl")

    if args.season is None:  # the original behaviour (make_rv30_prompts.py), unchanged
        if out.exists():
            raise SystemExit(f"{out} exists; not overwriting")
        rows = load_league(39)
        feats = build_features(rows)
        files, trained, _ = trained_ids(pattern)
        print(f"training files read: {len(files)}; training fixtures: {len(trained)}")
        assert files
        built, manifest = {}, {}
        for season, seed, saved_name, rest_name in SEASONS:
            pool, pick = regenerate(rows, feats, r7, season, seed, saved_name)
            taken = {r["id"] for r in pick}
            rest = [r for r in pool if r["id"] not in taken]
            ids = [r["id"] for r in rest]
            assert len(rest) == 180 and len(set(ids)) == 180, len(rest)
            assert not set(ids) & taken and set(ids) | taken == {r["id"] for r in pool}
            assert not set(ids) & trained, sorted(set(ids) & trained)[:5]
            named = [record(r, feats[r["id"]], False) for r in rest]
            masked = [record(r, feats[r["id"]], True) for r in rest]
            check_mask_pair(named, masked)
            built[rest_name] = (named, masked)
            manifest[rest_name] = ids
        out.mkdir(parents=True)
        for rest_name, (named, masked) in built.items():
            write(out / f"{rest_name}.jsonl", named)
            write(out / f"{rest_name}_mask.jsonl", masked)
        md5 = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(out.glob("*.jsonl"))}
        (out / "manifest.json").write_text(json.dumps({**manifest, "md5": md5}, indent=1))
        print(json.dumps(md5, indent=1))
        return

    # rv39: one new sample of one season, names shown
    assert args.seed and args.n and args.no_complement, "--season needs --seed, --n and --no-complement"
    name = f"test_known{args.season % 100:02d}"
    dest = out / f"{name}.jsonl"
    if dest.exists():
        raise SystemExit(f"{dest} exists; not overwriting")
    rows = load_league(39)
    feats = build_features(rows)
    regenerate(rows, feats, r7, 2019, "test-known19", "test_known19")  # fidelity first
    pool = [r for r in rows if r["season"] == args.season]
    print(f"{args.season}: finished matches {len(pool)}")
    assert len(pool) == 380, (args.season, len(pool))
    pick = random.Random(args.seed).sample(pool, args.n)
    ids = [r["id"] for r in pick]
    assert len(set(ids)) == args.n and all(r["season"] == args.season for r in pick)
    named = [record(r, feats[r["id"]], False) for r in pick]
    files, trained, by_file = trained_ids(pattern)
    print(f"training files read: {len(files)}; training fixtures: {len(trained)}")
    assert files
    pools = {p: s for p, s in by_file.items() if Path(p).stem in RV39_POOLS and Path(p).parent.name in ("prompts", "prompts_r7f2")
             and "r7f2" in p}
    assert len(pools) == 4, sorted(pools)
    rv39_overlap = set(ids) & set().union(*pools.values())
    print(f"overlap with the rv39 training pools (round 7's four train files): {len(rv39_overlap)}")
    assert not rv39_overlap, sorted(rv39_overlap)[:5]
    overlap = set(ids) & trained
    hit_files = {p: len(set(ids) & s) for p, s in by_file.items() if set(ids) & s}
    print(f"known, not a failure (no rv39 adapter trains on them): {len(overlap)} of {args.n} matches are in other rounds' training "
          f"files: {hit_files}")
    own = {(HERE / "prompts").resolve(), out.resolve()}  # this round's own files (the saved test_known15 itself) are not the paper's tests
    tests = sorted(f for g in (args.test_glob or [str(root / "data" / "prompts_*" / "test_*.jsonl")]) for f in glob.glob(g)
                   if Path(f).resolve().parent not in own)
    _, tested, tby = trained_ids_files(tests)
    t_overlap = set(ids) & tested
    print(f"test files of the paper read: {len(tests)}; overlap with any of them: {len(t_overlap)} "
          f"{ {p: len(set(ids) & s) for p, s in tby.items() if set(ids) & s} }")
    assert tests
    out.mkdir(parents=True, exist_ok=True)
    write(dest, named)
    print(f"wrote {dest}: {len(named)} records, md5 {hashlib.md5(dest.read_bytes()).hexdigest()}")
    print(named[0]["messages"][1]["content"])
    if t_overlap:
        print(f"CHECK FAILED: {len(t_overlap)} of the {args.n} sampled matches are in a test file of the paper")
        sys.exit(3)
    print("CHECKS PASS: none in this round's four training files, none in any test file of the paper")


if __name__ == "__main__":
    main()
