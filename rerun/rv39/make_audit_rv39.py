"""Round rv39 (notes/predictions_rv39_pit_remedy.md, The probe and Batch 3): the direct-question files built by round 19's own builder,
rerun/code/make_r19_prompts.py (md5 600942c3ce21dd4b0f7f28aab723c09d, imported unchanged), exactly as audit_t19_fictional was built:
its audit(named, rows, tag, out) on the test's (or pool's) named records and every finished Premier League match.

    python make_audit_rv39.py --out rerun/rv39/prompts --fixtures rerun/external/api_football_raw/fixtures --r7 rerun/r7f2/prompts \
        [--test15 rerun/rv39/prompts/test_known15.jsonl]

Writes (nothing is overwritten):
  audit_pl_fictional.jsonl   the 192 Premier League pool matches (round 7's train_known_real, in its order), the away club swapped for
                             one the home side met only in other seasons (tag "pl", so its draws come from random.Random("audit-pl"))
  audit_t15_v0.jsonl, audit_t15_fictional.jsonl   the 200 matches of test_known15 (batch 3; tag "t15"), real and fictional
audit() writes eight variants; only v0 and fictional are kept (the others are left in OUT/_scratch_<tag>/ for inspection).
Checks: (1) fidelity first: audit() on test_known19 with tag "t19" regenerates the saved audit_t19_v0 and audit_t19_fictional record
for record; (2) the pool's real questions (audit_pl_v0) equal probe_train_known's questions record for record (same fixture ids in the
same order, same question text); (3) audit_t15_v0 and audit_t15_fictional cover exactly test_known15's 200 matches in its order, and
every fictional away club played no league match in 2015-16.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "code"))
import make_league_sft  # noqa: E402


def rows_of(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--r7", type=Path, required=True)
    ap.add_argument("--r19", type=Path, required=True, help="round 19's saved prompts (audit_t19_v0, audit_t19_fictional)")
    ap.add_argument("--pool-probe", type=Path, required=True, help="rerun/r8h3/prompts/probe_train_known.jsonl")
    ap.add_argument("--test15", type=Path, default=None)
    a = ap.parse_args()
    make_league_sft.FX = a.fixtures
    import make_r19_prompts as m19  # noqa: E402  (unchanged; md5 checked below)
    src = Path(m19.__file__).read_bytes()
    assert hashlib.md5(src).hexdigest() == "600942c3ce21dd4b0f7f28aab723c09d", "make_r19_prompts.py is not the registered builder"
    pl = make_league_sft.load_league(39)
    clubs = {}
    for r in pl:
        clubs.setdefault(r["season"], set()).update((r["home"], r["away"]))

    def run(named, tag):
        d = a.out / f"_scratch_{tag}"
        if d.exists():
            raise SystemExit(f"{d} exists; not overwriting")
        d.mkdir(parents=True)
        m19.audit(named, pl, tag, d)
        return rows_of(d / f"audit_{tag}_v0.jsonl"), rows_of(d / f"audit_{tag}_fictional.jsonl")

    # (1) fidelity: the saved 2019-20 files come out again
    v0, fic = run(rows_of(a.r7 / "test_known19.jsonl"), "t19")
    for name, new in (("audit_t19_v0", v0), ("audit_t19_fictional", fic)):
        saved = rows_of(a.r19 / f"{name}.jsonl")
        same = sum(x == y for x, y in zip(new, saved))
        print(f"{name} regenerated: identical records {same} of {len(saved)}")
        assert same == len(saved) == 200, name

    # (2) the Premier League pool
    pv0, pfic = run(rows_of(a.r7 / "train_known_real.jsonl"), "pl")
    probe = rows_of(a.pool_probe)
    same_q = sum(x["metadata"]["fixture_id"] == y["metadata"]["fixture_id"] and x["messages"] == y["messages"] for x, y in zip(pv0, probe))
    print(f"pool real questions vs probe_train_known: same fixture and question in {same_q} of {len(probe)} (records {len(pv0)})")
    assert same_q == len(probe) == len(pv0) == 192
    assert [x["metadata"]["fixture_id"] for x in pfic] == [x["metadata"]["fixture_id"] for x in probe]
    for x in pfic:
        assert x["metadata"]["fictional_away"] not in clubs[x["metadata"]["season"]], x["metadata"]
    out = {"audit_pl_fictional": pfic}

    # (3) 2015-16 (batch 3)
    if a.test15:
        t15 = rows_of(a.test15)
        assert len(t15) == 200 and all(x["metadata"]["season"] == 2015 for x in t15)
        tv0, tfic = run(t15, "t15")
        ids = [x["metadata"]["fixture_id"] for x in t15]
        for name, rs in (("audit_t15_v0", tv0), ("audit_t15_fictional", tfic)):
            assert [x["metadata"]["fixture_id"] for x in rs] == ids, name
        for x in tfic:
            assert x["metadata"]["fictional_away"] not in clubs[2015], x["metadata"]
        out["audit_t15_v0"], out["audit_t15_fictional"] = tv0, tfic
        print("audit_t15_v0 and audit_t15_fictional cover exactly test_known15's 200 matches, in its order")

    for name, rs in out.items():
        dest = a.out / f"{name}.jsonl"
        make_league_sft.write(dest, rs)
        print(f"wrote {dest}: {len(rs)} questions, md5 {hashlib.md5(dest.read_bytes()).hexdigest()}; first: {rs[0]['messages'][0]['content']}")


if __name__ == "__main__":
    main()
