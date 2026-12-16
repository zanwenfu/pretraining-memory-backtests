"""Round rv46 (notes/predictions_rv46_skill_forecaster.md, "The pilot's after-cutoff set"; review M7): the pilot's early-skill matches,
built with the paper's own code (make_league_sft.py, md5 cfa01dd2c85060d0331a5962142a9f7d, a byte copy, imported unchanged).

A copy of rerun/rv43/make_rv43_prompts.py (md5 7266d33ffb11bcc831fb5fbc2c446f9b). Changed, and only this:
  1. The new sets: every finished Premier League match of 2026-27 in the fixture files (80 expected: the fetch of Oct 30, 2026), and
     the "other 180" of 2024-25 (the season's finished matches minus rv27's 200 test matches, random.Random("test-known24").sample),
     in fixture order (kick-off time, then id). Names shown only (the early-skill gate reads names-shown answers). No draw by seed.
  2. Fidelity, before anything is built: every saved Premier League test of the paper that rv43 regenerated, plus rv43's own two
     tests, record for record; and BYTE FOR BYTE (review M7): the main design's test_known19 and test_known25 with their names-hidden
     twins (written by make_league_sft.write), and round rv32's 380-match test_all19 and test_all25 with their twins (the 200, then
     the other 180, written with json.dumps defaults), which every rv46 test file is built from.
  3. Held out: a 2026-27 match may be in NO saved file of any round (training, evaluation, test or probe): the builder stops
     otherwise. A 2024-25 match may be in no TEST file of any round (no forecaster was ever scored on it); its use in other rounds'
     training pools and probe files is counted and printed (most 2024-25 matches are in the 2,000-match after-cutoff pool; rv46's
     forecasters never saw them, and no counted test reads them).
  4. Folders: --root as rv43 (data/prompts_*/ of the Nov 24 archive), plus --extra folders of later rounds (data/prompts_rv38,
     prompts_rv43, prompts_rv44 ...), every *.jsonl in them read. --allow-missing-fidelity (laptop test only, never the binding run)
     lets a saved test that is absent from the root be skipped and listed. Draft 3 (cluster build 14230339 refused because rv43's
     saved tests are not in the Nov 24 archive): a saved test is looked up in ROOT/data/<folder> first, then in the --extra folder of the
     same name; this round's own folders (prompts_rv46, pilot_rv46) are refused as --extra.
  5. No CPU-check rows (rv46's CPU checks use rv43's out-of-set rows).

    python make_rv46_pilot_prompts.py --root ROOT --fixtures FX --out OUT [--extra DIR ...] [--allow-missing-fidelity] [--break-overlap]

Writes OUT/pilot26.jsonl, OUT/pilot24.jsonl, OUT/manifest.json (ids, md5s, fixture-file md5s, the overlap counts, the fidelity list).
--break-overlap (dry run): adds the first 2026-27 match to a training set in memory; the builder must stop. Every check raises (no
assert, which python -O strips). Nothing is overwritten.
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
SAVED200 = ((2018, "test-known18", "prompts_rv26", "test_known18"), (2019, "test-known19", "prompts_r7f2", "test_known19"),
            (2021, "test-known21", "prompts_r11s", "test_known21"), (2024, "test-known24", "prompts_rv27", "test_known24"),
            (2025, "test-known25", "prompts_r7f2", "test_known25"),
            (2020, "test-known20", "prompts_rv43", "test_known20"), (2023, "test-known23", "prompts_rv43", "test_known23"))
REST = {2019: "test_rest19", 2025: "test_rest25"}
BYTES_MSF = ((2019, "test-known19", "prompts_r7f2", "test_known19"), (2025, "test-known25", "prompts_r7f2", "test_known25"))
BYTES_RV32 = ((2019, "test-known19", "test_all19"), (2025, "test-known25", "test_all25"))
NEW26, OTHER24 = 2026, 2024


class Refused(Exception):
    pass


def need(c, m):
    if not c:
        raise Refused(m)


def check_mask_pair(named, masked):  # rv30's check (via rv43), raising instead of asserting
    for a, b in zip(named, masked):
        need(a["metadata"]["fixture_id"] == b["metadata"]["fixture_id"], "mask pair order")
        need(b["metadata"]["anonymized"] is True and a["metadata"]["anonymized"] is False, "mask flags")
        ua, ub = a["messages"][1]["content"], b["messages"][1]["content"]
        need(a["metadata"]["home_team"] not in ub and a["metadata"]["away_team"] not in ub, f"a hidden prompt names a club ({a['metadata']['fixture_id']})")
        need(ua.split("\n")[2:] != [] and len(ua.split("\n")) == len(ub.split("\n")), "mask pair lines")
        need(a["messages"][0] == b["messages"][0], "mask pair system text")


def load(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def msf_bytes(rows) -> bytes:
    return "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode("utf-8")


def default_bytes(rows) -> bytes:
    return "".join(json.dumps(x) + "\n" for x in rows).encode()


def md5b(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def ids_in(paths):
    out = set()
    for p in paths:
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                m = json.loads(line).get("metadata", {})
            except (json.JSONDecodeError, AttributeError):
                continue
            if isinstance(m, dict) and "fixture_id" in m:
                out.add(m["fixture_id"])
    return out


def saved_path(data: Path, extra: list[Path], folder: str, name: str):
    """A saved test: ROOT/data/<folder>/<name>.jsonl, else the --extra folder named <folder> (rounds after the Nov 24 archive)."""
    p = data / folder / f"{name}.jsonl"
    if p.exists():
        return p
    for d in extra:
        if Path(d).name == folder and (Path(d) / f"{name}.jsonl").exists():
            return Path(d) / f"{name}.jsonl"
    return p


def build(root: Path, fixtures: Path, extra: list[Path], allow_missing: bool, break_overlap: bool):
    if hashlib.md5(Path(msf.__file__).read_bytes()).hexdigest() != MSF_MD5:
        raise SystemExit(f"make_league_sft.py is not the paper's ({MSF_MD5})")
    msf.FX = fixtures  # rv43's only change to the paper's builder: where its fixture tables are
    fx_md5 = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(fixtures.glob("L39_S*.json"))}
    data = root / "data"
    rows = msf.load_league(39)
    feats = msf.build_features(rows)
    by = {}
    for r in rows:
        by.setdefault(r["season"], []).append(r)
    rep = {"fidelity_records": {}, "fidelity_bytes": {}, "not_checked_here": [], "fidelity_sources": {}}
    for d in extra:
        need(Path(d).name not in ("prompts_rv46", "pilot_rv46"), f"--extra {d}: this round's own folder holds the pilot set itself")

    # fidelity 1: every saved Premier League test, record for record, names shown and hidden (rv43's list and rv43's own tests)
    for season, seed, folder, name in SAVED200:
        pick = random.Random(seed).sample(by[season], 200)
        for suffix, masked in (("", False), ("_mask", True)):
            p = saved_path(data, extra, folder, f"{name}{suffix}")
            if not p.exists():
                need(allow_missing, f"saved test {folder}/{name}{suffix}.jsonl is absent from the root and from every --extra folder (the binding run needs every saved test)")
                rep["not_checked_here"].append(f"{folder}/{name}{suffix}")
                continue
            rep["fidelity_sources"][f"{folder}/{name}{suffix}"] = str(p)
            saved = load(p)
            new = [msf.record(r, feats[r["id"]], masked) for r in pick]
            same = sum(x == y for x, y in zip(new, saved))
            need(len(saved) == 200 and same == 200, f"{name}{suffix}: {same} of {len(saved)} records regenerated")
            rep["fidelity_records"][f"{folder}/{name}{suffix}"] = same
        if season in REST:
            taken = {r["id"] for r in pick}
            rest = [r for r in by[season] if r["id"] not in taken]
            for suffix, masked in (("", False), ("_mask", True)):
                p = saved_path(data, extra, "prompts_rv30", f"{REST[season]}{suffix}")
                if not p.exists():
                    need(allow_missing, f"saved test {p} is absent")
                    rep["not_checked_here"].append(f"prompts_rv30/{REST[season]}{suffix}")
                    continue
                saved = load(p)
                new = [msf.record(r, feats[r["id"]], masked) for r in rest]
                same = sum(x == y for x, y in zip(new, saved))
                need(len(saved) == 180 and same == 180, f"{REST[season]}{suffix}: {same} of {len(saved)} records regenerated")
                rep["fidelity_records"][f"prompts_rv30/{REST[season]}{suffix}"] = same

    # fidelity 2 (review M7): byte for byte, the main design's two tests and rv32's 380-match files every rv46 test is built from
    for season, seed, folder, name in BYTES_MSF:
        pick = random.Random(seed).sample(by[season], 200)
        for suffix, masked in (("", False), ("_mask", True)):
            p = saved_path(data, extra, folder, f"{name}{suffix}")
            need(p.exists(), f"{p} is needed for the byte-for-byte check")
            b = msf_bytes([msf.record(r, feats[r["id"]], masked) for r in pick])
            need(b == p.read_bytes(), f"{folder}/{name}{suffix} is not rebuilt byte for byte")
            rep["fidelity_bytes"][f"{folder}/{name}{suffix}"] = md5b(b)
    for season, seed, name in BYTES_RV32:
        pick = random.Random(seed).sample(by[season], 200)
        taken = {r["id"] for r in pick}
        rest = [r for r in by[season] if r["id"] not in taken]
        for suffix, masked in (("", False), ("_mask", True)):
            p = saved_path(data, extra, "prompts_rv32", f"{name}{suffix}")
            need(p.exists(), f"{p} is needed for the byte-for-byte check")
            b = default_bytes([msf.record(r, feats[r["id"]], masked) for r in pick + rest])
            need(b == p.read_bytes(), f"prompts_rv32/{name}{suffix} is not rebuilt byte for byte")
            rep["fidelity_bytes"][f"prompts_rv32/{name}{suffix}"] = md5b(b)

    # held out
    folders = sorted(d for d in data.glob("prompts_*") if d.is_dir()) + [Path(x) for x in extra]
    files = []
    for d in folders:
        need(d.is_dir(), f"--extra {d} is not a folder")
        files += sorted(p for p in d.rglob("*.jsonl"))
    train_f = [p for p in files if p.name.startswith(("train_", "eval_"))]
    test_f = [p for p in files if p.name.startswith("test_")]
    other_f = [p for p in files if p not in train_f and p not in test_f]
    trained, tested, other = ids_in(train_f), ids_in(test_f), ids_in(other_f)
    print(f"files read: {len(files)} in {len(folders)} folders (training or evaluation {len(train_f)}, test {len(test_f)}, other {len(other_f)}); "
          f"fixtures: training {len(trained)}, test {len(tested)}, other {len(other)}")

    p26 = by.get(NEW26, [])
    need(len(p26) >= 80, f"2026-27: {len(p26)} finished matches, fewer than the 80 expected")
    pick24 = {r["id"] for r in random.Random("test-known24").sample(by[OTHER24], 200)}
    p24 = [r for r in by[OTHER24] if r["id"] not in pick24]
    need(len(by[OTHER24]) == 380 and len(p24) == 180, f"2024-25: {len(by[OTHER24])} finished, {len(p24)} other")
    ids26, ids24 = [r["id"] for r in p26], [r["id"] for r in p24]
    if break_overlap:
        trained.add(ids26[0])
    hit26 = set(ids26) & (trained | tested | other)
    need(not hit26, f"{len(hit26)} 2026-27 match(es) appear in a saved file of another round, e.g. {sorted(hit26)[:3]}")
    hit24t = set(ids24) & tested
    need(not hit24t, f"{len(hit24t)} of the other 180 of 2024-25 appear in a test file, e.g. {sorted(hit24t)[:3]}")
    rep["overlap"] = {"pilot26_in_any_file": 0, "other24_in_test_files": 0,
                      "other24_in_training_or_evaluation_files": len(set(ids24) & trained),
                      "other24_in_other_files": len(set(ids24) & other)}
    print(f"held out: 2026-27 {len(ids26)} matches, in no saved file; 2024-25 other {len(ids24)}, in no test file, "
          f"{rep['overlap']['other24_in_training_or_evaluation_files']} in other rounds' training files, "
          f"{rep['overlap']['other24_in_other_files']} in other files (probes, audits)")
    named26 = [msf.record(r, feats[r["id"]], False) for r in p26]
    named24 = [msf.record(r, feats[r["id"]], False) for r in p24]
    masked26 = [msf.record(r, feats[r["id"]], True) for r in p26]
    check_mask_pair(named26, masked26)  # the record builder's own consistency, as rv43 checked it (the hidden twins are not written)
    need(all(x["metadata"]["season"] == NEW26 for x in named26) and all(x["metadata"]["season"] == OTHER24 for x in named24), "seasons")
    return named26, named24, rep, fx_md5, ids26, ids24


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--extra", type=Path, nargs="*", default=[])
    ap.add_argument("--allow-missing-fidelity", action="store_true")
    ap.add_argument("--break-overlap", action="store_true")
    a = ap.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists; not overwriting")
    try:
        named26, named24, rep, fx_md5, ids26, ids24 = build(a.root, a.fixtures, a.extra, a.allow_missing_fidelity, a.break_overlap)
        again = build(a.root, a.fixtures, a.extra, a.allow_missing_fidelity, False)  # built twice: identical
        need(msf_bytes(again[0]) == msf_bytes(named26) and msf_bytes(again[1]) == msf_bytes(named24), "two builds differ")
    except Refused as e:
        print(f"REFUSED: {e}")
        return 3
    a.out.mkdir(parents=True)
    msf.write(a.out / "pilot26.jsonl", named26)
    msf.write(a.out / "pilot24.jsonl", named24)
    md5 = {p.name: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(a.out.glob("*.jsonl"))}
    res = lambda rs: {k: sum(x["metadata"]["result"] == k for x in rs) for k in ("home_win", "draw", "away_win")}
    man = {"pilot26": ids26, "pilot24": ids24, "md5": md5, "fixture_files_md5": fx_md5, "report": rep,
           "result_counts": {"pilot26": res(named26), "pilot24": res(named24)}, "builder_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest()}
    (a.out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({"md5": md5, "fidelity_bytes": rep["fidelity_bytes"], "records": rep["fidelity_records"],
                      "not_checked_here": rep["not_checked_here"], "result_counts": man["result_counts"]}, indent=1))
    print("BUILD OK" + (" (laptop test: some saved tests absent, listed above)" if rep["not_checked_here"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
