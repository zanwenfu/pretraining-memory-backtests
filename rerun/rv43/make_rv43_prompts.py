"""Round rv43 (notes/predictions_rv43_names_hidden_repeat.md): the two new test seasons for the blind repeat in Llama-3-8B, built before
any model sees them, with the paper's own code (rerun/code/make_league_sft.py, md5 cfa01dd2c85060d0331a5962142a9f7d, imported
unchanged). A copy of make_rv26_prompts.py and make_rv30_prompts.py; changed: the seasons, the folder paths (arguments, because the
November folder is gone), the fidelity list and the CPU-check rows.

    python make_rv43_prompts.py --root NOV24 --fixtures FX --out OUT [--break-overlap]

  NOV24     a folder holding November's data/prompts_*/ (extracted from the Nov 24 archive; every training file of every round and the
            saved tests); FX the Premier League fixture tables (L39_S*.json). OUT must not exist.
- test_known20.jsonl, test_known20_mask.jsonl: 200 Premier League 2020-21 matches, random.Random("test-known20").sample of the season's
  380 finished matches; test_known23.jsonl, test_known23_mask.jsonl: the same for 2023-24 with random.Random("test-known23"). Features
  strictly before kick-off, the record format of every test (make_league_sft.record).
- Fidelity first: every saved Premier League test of the paper is regenerated in memory with the same code and must equal the saved file
  record for record, names shown and hidden: 2018-19 (rv26), 2019-20 (200 and the other 180), 2021-22, 2024-25 (rv27), 2025-26 (200 and
  the other 180).
- Held out: no new match is in any training file of any round (every data/prompts_*/train_*.jsonl) or in any other test; each new season
  has 380 finished matches; the names-hidden records equal the names-shown ones except for the hidden fields (rv30's check, copied).
- cpu/cpu_rows.jsonl: two OUT-OF-SET rows for the CPU checks (never a test match): the first 2016-17 record of
  prompts_r7f2/train_known_real.jsonl (names shown) and the same match's record in prompts_r8h1/train_knownmask_real.jsonl (names hidden).
- --break-overlap (dry run only): adds the first new 2020-21 match to the training set in memory; the builder must stop.
- manifest.json: the fixture ids in order and the md5 of each file. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_league_sft as msf  # noqa: E402  (the paper's builder, unchanged; md5 checked below)

MSF_MD5 = "cfa01dd2c85060d0331a5962142a9f7d"
NEW = ((2020, "test-known20", "test_known20"), (2023, "test-known23", "test_known23"))
SAVED200 = ((2018, "test-known18", "prompts_rv26", "test_known18"), (2019, "test-known19", "prompts_r7f2", "test_known19"),
            (2021, "test-known21", "prompts_r11s", "test_known21"), (2024, "test-known24", "prompts_rv27", "test_known24"),
            (2025, "test-known25", "prompts_r7f2", "test_known25"))
REST = ((2019, "test_known19", "test_rest19"), (2025, "test_known25", "test_rest25"))


def check_mask_pair(named, masked):  # copied from make_rv30_prompts.py
    for a, b in zip(named, masked):
        assert a["metadata"]["fixture_id"] == b["metadata"]["fixture_id"]
        assert b["metadata"]["anonymized"] is True and a["metadata"]["anonymized"] is False
        ua, ub = a["messages"][1]["content"], b["messages"][1]["content"]
        assert a["metadata"]["home_team"] not in ub and a["metadata"]["away_team"] not in ub, a["metadata"]["fixture_id"]
        assert ua.split("\n")[2:] != [] and len(ua.split("\n")) == len(ub.split("\n"))
        assert a["messages"][0] == b["messages"][0]


def load(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--break-overlap", action="store_true")
    a = ap.parse_args()
    if hashlib.md5(Path(msf.__file__).read_bytes()).hexdigest() != MSF_MD5:
        raise SystemExit(f"make_league_sft.py is not the paper's ({MSF_MD5})")
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; not overwriting")
    msf.FX = a.fixtures  # the only change to the paper's builder: where its fixture tables are (load_league reads FX when called)
    data = a.root / "data"
    rows = msf.load_league(39)
    feats = msf.build_features(rows)
    by = {}
    for r in rows:
        by.setdefault(r["season"], []).append(r)

    # fidelity: every saved Premier League test, names shown and hidden
    for season, seed, folder, name in SAVED200:
        pick = random.Random(seed).sample(by[season], 200)
        for suffix, masked in (("", False), ("_mask", True)):
            saved = load(data / folder / f"{name}{suffix}.jsonl")
            new = [msf.record(r, feats[r["id"]], masked) for r in pick]
            same = sum(x == y for x, y in zip(new, saved))
            print(f"{name}{suffix} regenerated: identical records {same} of {len(saved)}")
            assert len(saved) == 200 and same == 200, (name, suffix, same)
        if season in (2019, 2025):
            taken = {r["id"] for r in pick}
            rest = [r for r in by[season] if r["id"] not in taken]
            rname = dict((s, rn) for s, _, rn in REST)[season]
            for suffix, masked in (("", False), ("_mask", True)):
                saved = load(data / "prompts_rv30" / f"{rname}{suffix}.jsonl")
                new = [msf.record(r, feats[r["id"]], masked) for r in rest]
                same = sum(x == y for x, y in zip(new, saved))
                print(f"{rname}{suffix} regenerated: identical records {same} of {len(saved)}")
                assert len(saved) == 180 and same == 180, (rname, suffix, same)

    trained = set()
    files = sorted(data.glob("prompts_*/train_*.jsonl"))
    for p in files:
        for line in open(p, encoding="utf-8"):
            m = json.loads(line).get("metadata", {})
            if "fixture_id" in m:
                trained.add(m["fixture_id"])
    print(f"training files read: {len(files)}; training fixtures: {len(trained)}")
    assert len(files) >= 60 and len(trained) >= 6545, (len(files), len(trained))
    other = set()
    for p in sorted(data.glob("prompts_*/test_*.jsonl")) + sorted(data.glob("prompts_*/probe_test_*.jsonl")):
        for line in open(p, encoding="utf-8"):
            m = json.loads(line).get("metadata", {})
            if "fixture_id" in m:
                other.add(m["fixture_id"])
    print(f"other test fixtures (every saved test and probe file): {len(other)}")

    built, manifest = {}, {}
    for season, seed, name in NEW:
        pool = by[season]
        print(f"{season}: finished matches {len(pool)}")
        assert len(pool) == 380, (season, len(pool))
        pick = random.Random(seed).sample(pool, 200)
        ids = [r["id"] for r in pick]
        assert len(set(ids)) == 200
        if a.break_overlap and season == 2020:
            trained.add(ids[0])
        hit_t, hit_o = set(ids) & trained, set(ids) & other
        if hit_t or hit_o:
            raise SystemExit(f"REFUSED: {name}: {len(hit_t)} matches in a training file, {len(hit_o)} in another test, e.g. {sorted(hit_t | hit_o)[:3]}")
        named = [msf.record(r, feats[r["id"]], False) for r in pick]
        masked = [msf.record(r, feats[r["id"]], True) for r in pick]
        check_mask_pair(named, masked)
        assert all(x["metadata"]["season"] == season for x in named)
        built[name] = (named, masked)
        manifest[name] = ids
        res = [x["metadata"]["result"] for x in named]
        print(f"{name}: 200 matches; results {dict((k, res.count(k)) for k in ('home_win', 'draw', 'away_win'))}")

    # the CPU checks' two out-of-set rows (training records, never a test match)
    shown = next(x for x in load(data / "prompts_r7f2" / "train_known_real.jsonl") if x["metadata"]["season"] == 2016)
    fid = shown["metadata"]["fixture_id"]
    hidden = next(x for x in load(data / "prompts_r8h1" / "train_knownmask_real.jsonl") if x["metadata"]["fixture_id"] == fid)
    assert hidden["metadata"]["anonymized"] is True and shown["metadata"]["anonymized"] is False
    assert fid not in other and all(fid not in manifest[n] for n in manifest)

    a.out.mkdir(parents=True)
    (a.out / "cpu").mkdir()
    for name, (named, masked) in built.items():
        msf.write(a.out / f"{name}.jsonl", named)
        msf.write(a.out / f"{name}_mask.jsonl", masked)
    msf.write(a.out / "cpu" / "cpu_rows.jsonl", [shown, hidden])
    md5 = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(a.out.glob("*.jsonl"))}
    md5["cpu/cpu_rows.jsonl"] = hashlib.md5((a.out / "cpu" / "cpu_rows.jsonl").read_bytes()).hexdigest()
    (a.out / "manifest.json").write_text(json.dumps({**manifest, "cpu_rows_fixture": fid, "md5": md5}, indent=1))
    print(json.dumps(md5, indent=1))
    print("BUILD OK")


if __name__ == "__main__":
    main()
