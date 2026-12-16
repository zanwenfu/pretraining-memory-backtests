"""Round rv42, Part B batch 2 read (version 2, reported, not counted): the answers themselves, read before any registered analysis.
This is NOT the registered analysis (analysis/rv42_s.py --json writes analysis/rv42_s.json after all batches). It computes no L_B and
no interval. Per version-2 answer file and seed, and pooled over seeds: rows, the share the paper's parser reads as a result and a
score, the share of draw answers (by the written score and by the stated result), of 1-1 answers, exact-score hits, the stated
results and the most written scores, beside the truth of each file; the same exact-hit and draw shares for version 1 on the same
files (version 1's 180 from batch 1; its 200 from round rv28's restored answers), for comparison only; seed 42's first 16 raw answers of
each file against the version-2 pilot's 16 (a flag fixed before the batch, notes/run_rv42_batches.md); and how many answers write a
club name of the season (names-shown twins' metadata, case-insensitive substring), and how many write one of the match's own clubs.

    nice -n 10 python3 -I -B analysis/rv42b2_read.py --repo ~/IdeaProject/clean-repos/football-llm-scaling \
        --b-dir rerun/restore_dec7/rv42_b_batch2/results_rv42/b --b1-dir rerun/restore_dec7/rv42_b_batch1/results_rv42/b \
        --pilot-b rerun/restore_dec7/rv42_pilot/results_rv42_pilot/b --json analysis/rv42b2_read.json

Every batch file is md5-checked against its folder's MD5SUMS_rv42 (the cluster's output md5s); rv28's files go through rv42_s.setup()'s
guarded loader (md5 against the restore manifest); the pilot's files against the pilot manifest's md5s.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
TESTS = ("test_known19_mask", "test_rest19_mask", "test_known25_mask", "test_rest25_mask")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--b-dir", type=Path, required=True)
    ap.add_argument("--b1-dir", type=Path, required=True)
    ap.add_argument("--pilot-b", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    import rerun_numbers as rn0
    ORIG = rn0.load_rows  # the unguarded loader, captured before rv42_s.setup() wraps it
    import rv42_s as S
    E = S.setup(a.repo)
    need = S.need
    bd, b1d, pd = a.b_dir.resolve(), a.b1_dir.resolve(), a.pilot_b.resolve()
    for d in (bd, b1d, pd):
        need(S.RES in d.parents, f"{d} is not under rerun/restore_dec7")
    seeds = tuple(sorted(a.seeds))
    pfile = lambda tt: (ROOT / "rerun" / "r7f2" / "prompts" / f"{tt}.jsonl") if "known" in tt else (S.P30 / f"{tt}.jsonl")

    def own(f):
        need(S.own_md5(f) == S.md5(f), f"{f}: md5 differs from its folder's MD5SUMS_rv42")
        return {r["match"]: r for r in ORIG(f, str(pfile(f.name.split("__")[1][:-5])), E.parse)}

    v2 = {s: {tt: own(bd / f"v2_s{s}__{tt}.json") for tt in TESTS} for s in seeds}
    v1 = {tt: ([own(b1d / f"v1_s{s}__{tt}.json") for s in seeds] if "rest" in tt else S.mn_runs(E, tt, seeds)) for tt in TESTS}

    # pilot manifest md5s for the samehead check
    man = {}  # RESTORE_MANIFEST_rv42_pilot.tsv: "md5  path", paths relative to the rv42_pilot/ copy
    for line in open(S.RES / "RESTORE_MANIFEST_rv42_pilot.tsv"):
        x = line.rstrip("\n").split(None, 1)
        if len(x) == 2 and len(x[0]) == 32:
            man["rv42_pilot/" + x[1].strip()] = x[0]
    hit = lambda r: float(r["g"] == r["gt"])

    def shares(runs):
        rows = [r for run in runs for r in run.values()]
        n = len(rows)
        return {"n": n, "parsed": sum(r["g"] is not None and r["t"] is not None for r in rows) / n,
                "draw_by_score": sum(r["g"] is not None and r["g"][0] == r["g"][1] for r in rows) / n,
                "one_one": sum(r["g"] == (1, 1) for r in rows) / n,
                "draw_stated": sum(r["t"] == "draw" for r in rows) / n,
                "exact_hits": sum(hit(r) for r in rows) / n,
                "stated": dict(Counter(r["t"] for r in rows)),
                "top_scores": [[f"{k[0]}-{k[1]}" if k else "unparsed", v] for k, v in Counter(r["g"] for r in rows).most_common(5)]}

    out = {"what": "rv42 Part B batch 2 read (version 2, reported): the answers themselves; not the registered analysis",
           "seeds": list(seeds), "code_md5": hashlib.md5(Path(__file__).read_bytes()).hexdigest(), "rv42_s_md5": S.md5(HERE / "rv42_s.py"),
           "files": {}, "samehead": {}, "club_names": {}}
    for tt in TESTS:
        d = {"v2 (pooled)": shares([v2[s][tt] for s in seeds])}
        for s in seeds:
            d[f"v2 s{s}"] = shares([v2[s][tt]])
        d["v1 (pooled)"] = shares(v1[tt])
        truth = list(v2[seeds[0]][tt].values())
        for s in seeds:  # every seed's file holds the same matches in the same order as the prompts
            need(list(v2[s][tt]) == list(v2[seeds[0]][tt]), f"{tt}: seed {s} lists other matches")
        d["truth"] = {"n": len(truth), "draw": sum(r["y"] == "draw" for r in truth) / len(truth),
                      "one_one": sum(r["gt"] == (1, 1) for r in truth) / len(truth), "results": dict(Counter(r["y"] for r in truth)),
                      "top_scores": [[f"{k[0]}-{k[1]}", v] for k, v in Counter(r["gt"] for r in truth).most_common(5)]}
        out["files"][tt] = d

    # seed 42's first 16 raw answers against the version-2 pilot's
    if 42 in seeds:
        for tt in TESTS:
            pf = pd / f"v2_s42__{tt}.json"
            rel = str(pf.relative_to(S.RES))
            need(rel in man and man[rel] == S.md5(pf), f"{rel}: not in the pilot manifest or md5 differs")
            bf = bd / f"v2_s42__{tt}.json"
            A = [r["raw_output"] for r in json.load(open(bf))][:16]
            B = [r["raw_output"] for r in json.load(open(pf))]
            need(len(B) == 16, f"{pf}: {len(B)} rows")
            out["samehead"][tt] = sum(x == y for x, y in zip(A, B))

    # club names written in the answers (names-shown twins' metadata)
    for tt in TESTS:
        twin = pfile(tt.replace("_mask", ""))
        meta = [json.loads(line)["metadata"] for line in open(twin, encoding="utf-8")]
        pair = {m["fixture_id"]: (m["home_team"], m["away_team"]) for m in meta}
        clubs = sorted({c for p in pair.values() for c in p})
        need(len(clubs) == 20, f"{twin}: {len(clubs)} clubs")
        ids = [json.loads(line)["metadata"]["fixture_id"] for line in open(pfile(tt), encoding="utf-8")]
        res = {}
        for s in seeds:
            rows = json.load(open(bd / f"v2_s{s}__{tt}.json"))
            n_any = n_own = 0
            for r in rows:
                low = r["raw_output"].lower()
                named = [c for c in clubs if c.lower() in low]
                n_any += bool(named)
                n_own += any(c in named for c in pair[ids[r["sample_idx"]]])
            res[f"s{s}"] = {"n": len(rows), "names_a_club": n_any, "names_an_own_club": n_own}
        seen = lambda line: " ".join(m["content"] for m in json.loads(line)["messages"] if m["role"] in ("system", "user")).lower()
        prom = sum(any(c.lower() in seen(line) for c in clubs) for line in open(pfile(tt), encoding="utf-8"))
        res["prompts_naming_a_club"] = prom  # the text the model is given (system and user turns), not the metadata
        out["club_names"][tt] = res

    def r2(v):
        return round(100 * v, 2) if isinstance(v, float) else v

    for tt, d in out["files"].items():
        for lab, v in d.items():
            print(f"{tt} {lab}: " + ", ".join(f"{k} {r2(val)}" for k, val in v.items()))
    print("samehead (seed 42's first 16 against the pilot's): " + ", ".join(f"{k} {v} of 16" for k, v in out["samehead"].items()))
    for tt, d in out["club_names"].items():
        print(f"club names {tt}: {d}")
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(out, fh, indent=1, default=str)
        print(f"wrote {a.json} (md5 {hashlib.md5(a.json.read_bytes()).hexdigest()})")


if __name__ == "__main__":
    main()
