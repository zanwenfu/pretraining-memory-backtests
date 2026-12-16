"""Post hoc (blind review 25; the coordinator's decision 2, Nov 17, 2026): the verdicts that the start-token fix changed.

Our first answers of the Llama, Gemma and Mistral models were decoded with the start-of-input token placed twice; every answer the
paper reports is decoded with one (Appendix E). The stored, first-decode answers stay in the repository, and every rebuild of the
final trees passes the analysis folder of a rebuild of that stored tree as RECORD. This script compares the two r18_s.json files test
by test and writes which verdicts differ:
  family_27   the 27 planned tests, Holm over the 27, with the club-aware test (club_t, the paper's) and the per-match test planned
              first (match);
  league_two  the League Two run's names gain, club-aware Holm over the knowing models and Mistral-7B (net_unlock_reference_arm);
  sign_flip   the 27 planned tests with the exact per-match sign-flip test planned first (r10_s.json's holm, Table 8's per-match
              column).
For each changed test: the verdict and Holm-adjusted p with the stored answers and with this build's.
    RECORD=<stored build's analysis folder> python3 analysis/b25s_s.py [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def rows(r18, family, test):
    """{test name: (reject, Holm p)} for one family and one test of r18_s.json's club section."""
    R = r18["clubs"][family]["holm"][test]
    if "rows" in R:
        return {k: (bool(v["reject"]), float(v["p_holm"])) for k, v in R["rows"].items()}
    raise KeyError(f"{family}/{test} has no rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "b25s_s.json")
    args = ap.parse_args()
    rec = os.environ.get("RECORD")
    if not rec or not (Path(rec) / "r18_s.json").exists():
        print("RECORD must name the stored build's analysis folder (with r18_s.json)")
        sys.exit(1)
    old = json.load(open(Path(rec) / "r18_s.json"))
    new = json.load(open(HERE / "r18_s.json"))
    out = {"status": "post hoc (blind review 25): not registered", "definitions": __doc__, "record": str(rec), "changed": {}}
    for family, tests in (("family_27", ("club_t", "match")), ("net_unlock_reference_arm", ("club_t",))):
        for test in tests:
            try:
                a, b = rows(old, family, test), rows(new, family, test)
            except KeyError as e:
                print("skipped", e)
                continue
            assert set(a) == set(b), (family, test, sorted(set(a) ^ set(b)))
            out["changed"][f"{family}/{test}"] = {
                k: {"stored": {"reject": a[k][0], "p_holm": a[k][1]}, "one_start": {"reject": b[k][0], "p_holm": b[k][1]}}
                for k in sorted(a) if a[k][0] != b[k][0]}
            out.setdefault("all_rejected", {})[f"{family}/{test}"] = {
                "stored": sorted(k for k in a if a[k][0]), "one_start": sorted(k for k in b if b[k][0])}
    # The planned per-match test is the exact sign-flip test of r10_s.json (r18_s.json's "match" rows are another per-match test).
    o10, n10 = json.load(open(Path(rec) / "r10_s.json"))["holm"], json.load(open(HERE / "r10_s.json"))["holm"]
    assert set(o10) == set(n10)
    a = {k: (bool(v["reject"]), float(v["p_holm"])) for k, v in o10.items()}
    b = {k: (bool(v["reject"]), float(v["p_holm"])) for k, v in n10.items()}
    out["changed"]["sign_flip"] = {k: {"stored": {"reject": a[k][0], "p_holm": a[k][1]},
                                       "one_start": {"reject": b[k][0], "p_holm": b[k][1]}} for k in sorted(a) if a[k][0] != b[k][0]}
    out["all_rejected"]["sign_flip"] = {"stored": sorted(k for k in a if a[k][0]), "one_start": sorted(k for k in b if b[k][0])}
    for fam, ch in out["changed"].items():
        for k, v in ch.items():
            print(fam, k, v["stored"], "->", v["one_start"])
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
