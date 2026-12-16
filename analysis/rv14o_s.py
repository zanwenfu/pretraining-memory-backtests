"""Reader check 33 (Nov 3, 2026; post hoc): does club overlap explain the unlock? CPU only, saved outputs.

    python analysis/rv14o_s.py --repo <football-llm-scaling checkout>

The alternative: the Premier League 2016-18 training pool shares more clubs with the 2019-20 test than with the 2025-26
test, so names might carry more ordinary (non-memory) signal before the cutoff and inflate the unlock (Eq. 1). Here every
test is restricted to the matches whose two clubs both appear in the training pool (rerun/r7f2/prompts/train_known_real.jsonl),
in both seasons, so the overlap is the same on both sides of the cutoff. For the five knowing models and Mistral-7B:
  real   the real Premier League arm (rv11_s.pl_runs, the arm of Table 2), full test and restricted
  fake   the fake Premier League arm (r18_s.four): fake scores keep the clubs but carry no remembered score
  wrong  the wrong-season arm (r13d control B, seeds 42-44, small models only): the same pairings' scores from other seasons
Each unlock is club-aware (rv11_s.club_t on r18_s.unlock_terms), unadjusted. Writes analysis/rv14o_s.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import r10_s
import r18_s
from rerun_numbers import RR
from rv11_s import club_t, pl_runs
from rv12_s import slim, sub

HERE = Path(__file__).resolve().parent
MODELS = ("l31i", "l3i", "g2i", "g3i", "l70i", "mi")
TESTS = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")


def clubs():
    pool = set()
    for line in open(RR / "r7f2" / "prompts" / "train_known_real.jsonl"):
        md = json.loads(line)["metadata"]
        pool |= {md["home_team"], md["away_team"]}
    keep, n = {}, {}
    for t in ("test_known19", "test_known25"):
        rows = [json.loads(line)["metadata"] for line in open(RR / "r7f2" / "prompts" / f"{t}.jsonl")]
        keep[t] = {r["fixture_id"] for r in rows if r["home_team"] in pool and r["away_team"] in pool}
        n[t] = {"kept": len(keep[t]), "of": len(rows),
                "clubs_in_pool": len({c for r in rows for c in (r["home_team"], r["away_team"]) if c in pool}),
                "clubs": len({c for r in rows for c in (r["home_team"], r["away_team"])})}
    return sorted(pool), keep, n


def restrict(runs, keep):
    return {t: sub(rs, keep["test_known19" if "19" in t else "test_known25"]) for t, rs in runs.items()}


def unlock(runs):
    return slim(club_t(r18_s.unlock_terms("u", runs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    import r13d_s
    pool, keep, n = clubs()
    out = {"status": "post hoc: reader check 33, Nov 3, 2026", "definitions": __doc__, "pool_clubs": pool, "counts": n, "models": {}}
    for tag in MODELS:
        arms = {"real": pl_runs(tag)[0], "fake": r18_s.four(tag, "known_fake")}
        if tag != "l70i":
            w = {t: r13d_s.runs13(tag, "dshuf_real", t) for t in TESTS}
            arms["wrong"] = w if all(w.values()) else None
        e = out["models"][tag] = {}
        for name, runs in arms.items():
            if runs is None:
                continue
            e[name] = {"full": unlock(runs), "same_clubs": unlock(restrict(runs, keep)),
                       "n_matches": {t: len(restrict(runs, keep)[t][0]) for t in ("test_known19", "test_known25")}}
        print(tag, {k: (round(v["full"]["point"], 1), round(v["same_clubs"]["point"], 1),
                        [round(x, 1) for x in v["same_clubs"]["ci95"]]) for k, v in e.items()}, flush=True)
    (HERE / "rv14o_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
