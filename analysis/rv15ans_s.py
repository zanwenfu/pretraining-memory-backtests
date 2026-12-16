"""Round rv15, the card and written answers (notes/predictions_rv15_odds.md): one adapter's answers from two cards, row for row.
Post hoc: a check on the method, not one of the round's predictions. CPU only, saved outputs.

    python analysis/rv15ans_s.py --repo <football-llm-scaling checkout> --second <folder with the second card's answers>

Per test, second card against the saved answers (rerun/rv15/results/l31i): the share of identical answers, of answers with a
different score line and with a different stated result, exact-score accuracy on each, hits gained and lost, and the change
in accuracy with its paired and club-aware intervals. Writes analysis/rv15ans_s.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
from rerun_numbers import RR, load_rows
from rv11_s import club_t
from rv12_s import slim
from rv15c_s import plain

HERE = Path(__file__).resolve().parent
TESTS = ("test_known19", "test_known19_mask")
NAME = "fc_real_s42__{}.json"


def rows(f, t):
    return {r["match"]: r for r in load_rows(f, f"{r10_s.P7}/{t}.jsonl", r10_s.PARSE)}


def compare(first, second, t):
    a, b = rows(first / NAME.format(t), t), rows(second / NAME.format(t), t)
    ra = {o["fixture_id"]: o["raw_output"] for o in json.load(open(first / NAME.format(t)))}
    rb = {o["fixture_id"]: o["raw_output"] for o in json.load(open(second / NAME.format(t)))}
    ks = sorted(a)
    assert sorted(b) == ks and sorted(ra) == sorted(rb) and len(ks) == 200
    ha, hb = {k: float(r10_s.hit(a[k], "exact")) for k in ks}, {k: float(r10_s.hit(b[k], "exact")) for k in ks}
    return {"n": len(ks), "identical_pct": 100 * float(np.mean([ra[k] == rb[k] for k in ra])),
            "other_score_pct": 100 * float(np.mean([a[k]["g"] != b[k]["g"] for k in ks])),
            "other_result_pct": 100 * float(np.mean([a[k]["t"] != b[k]["t"] for k in ks])),
            "unparsed_second": sum(b[k]["t"] is None or b[k]["g"] is None for k in ks),
            "exact_first": 100 * float(np.mean(list(ha.values()))), "exact_second": 100 * float(np.mean(list(hb.values()))),
            "hits_gained": int(sum(hb[k] > ha[k] for k in ks)), "hits_lost": int(sum(hb[k] < ha[k] for k in ks)),
            "change": plain([hb[k] - ha[k] for k in ks]),
            "change_club": slim(club_t([(1.0, "second", t, [b]), (-1.0, "first", t, [a])]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--second", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    first = RR / "rv15" / "results" / "l31i"
    out = {"status": "rv15 card and written answers, post hoc, Nov 4, 2026", "definitions": __doc__, "second": args.second.name,
           "tests": {t: compare(first, args.second, t) for t in TESTS}}
    out["under_1_point_on_each"] = all(abs(e["exact_second"] - e["exact_first"]) < 1 for e in out["tests"].values())
    (HERE / "rv15ans_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    print(json.dumps({t: {k: v for k, v in e.items() if k != "change"} | {"change": e["change"]["mean"]} for t, e in out["tests"].items()}, indent=1, default=float))
    print("under 1 point on each:", out["under_1_point_on_each"])


if __name__ == "__main__":
    main()
