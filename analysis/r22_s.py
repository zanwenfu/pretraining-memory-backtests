"""Round 22: OLMo-2-7B-Instruct on the 2x2, against notes/predictions_r22.md.

    python analysis/r22_s.py --repo DIR [--quick] [--seeds 42 43 44] [--results DIR --out FILE]

Exact-score recall on 200 matches per test, names shown unless stated. KR, KF, UR, UF are known real, known fake, unknown real, unknown fake.
  I19 = (KR - KF) - (UR - UF) on 2019-20, the interaction of the paper's first family
  T19 = KR - KF on 2019-20, the known twin
  U19, T25, T19m: the unknown twin, the known twin on 2025-26 and on 2019-20 with names hidden
  unlock = (shown - hidden on 2019-20) - the same on 2025-26, for unknown real
club_t decides, with Holm across I19 and T19 for a gap and 90% intervals for equivalence within +-10 points; the pigeonhole club bootstrap
is the sensitivity; the match bootstrap is shown and decides nothing. Writes analysis/r22_s.json, or r22_s_first_seed.json for one seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import r10_s
import r18_s
from r13_s import holm
from rerun_numbers import RR, load_rows

HERE = Path(__file__).resolve().parent
BOUND = 10.0
K19, M19, K25, M25 = "test_known19", "test_known19_mask", "test_known25", "test_known25_mask"
CELLS = {"kr": "known_real", "kf": "known_fake", "ur": "unknown_real", "uf": "unknown_fake"}
D = RR / "r22" / "results" / "o7i"


def runs(lab, test, seeds):
    return [{r["match"]: r for r in load_rows(D / f"{CELLS[lab]}_s{s}__{test}.json", f"r7f2/prompts/{test}.jsonl", r10_s.PARSE)} for s in seeds]


def twin(r, t, a="kr", b="kf"):
    return [(1, a, t, r[a, t]), (-1, b, t, r[b, t])]


def inside(e):
    lo, hi = e["club_t"]["ci90"]
    return -BOUND < lo and hi < BOUND


def levels(r):
    out = {}
    for (lab, t), rs in r.items():
        tops = [Counter(v["g"] for v in x.values()).most_common(1)[0][1] / len(x) for x in rs]
        out[f"{lab} {t}"] = {"exact": 100 * float(np.mean([[r10_s.hit(v, "exact") for v in x.values()] for x in rs])),
                             "stated_winner": 100 * float(np.mean([[v["t"] == v["y"] for v in x.values()] for x in rs])),
                             "unparsed": 100 * float(np.mean([[v["g"] is None for v in x.values()] for x in rs])), "top_score_share": 100 * float(max(tops))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--results", type=Path, default=None, help="another results folder, for the synthetic check")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    global D
    D = args.results or D
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    r18_s.QUICK = args.quick
    r = {(lab, t): runs(lab, t, args.seeds) for lab in CELLS for t in (K19, M19, K25, M25)}
    terms = {"I19": twin(r, K19) + [(-1, "ur", K19, r["ur", K19]), (1, "uf", K19, r["uf", K19])], "T19": twin(r, K19), "U19": twin(r, K19, "ur", "uf"),
             "T25": twin(r, K25), "T19m": twin(r, M19),
             "unlock": [(1, "ur", K19, r["ur", K19]), (-1, "ur", M19, r["ur", M19]), (-1, "ur", K25, r["ur", K25]), (1, "ur", M25, r["ur", M25])]}
    e = {k: r18_s.ev(v) for k, v in terms.items()}
    h = holm({k: e[k]["club_t"]["p"] for k in ("I19", "T19")})
    L = levels(r)
    learned = all(L[f"{lab} {K25}"]["stated_winner"] >= 35 for lab in CELLS) and all(v["top_score_share"] < 90 for k, v in L.items() if "mask" not in k)
    gap = [k for k in ("I19", "T19") if h[k]["reject"] and e[k]["point"] >= BOUND]
    if not learned:
        read = "cannot tell: the model did not learn the task"
    elif inside(e["I19"]) and inside(e["T19"]):
        read = "no gap"
    elif gap:
        read = "gap with the memory signature" if inside(e["T25"]) and inside(e["T19m"]) else "gap without the memory signature"
    else:
        read = "cannot tell: too wide"
    out = {"seeds": args.seeds, "bound": BOUND, "reading": read, "learned": learned, "holm": h, "tests": e, "levels": L, "gap_tests": gap,
           "inside_90": {k: inside(v) for k, v in e.items()},
           "pigeonhole_90_inside": {k: bool(-BOUND < v["club"]["ci90"][0] and v["club"]["ci90"][1] < BOUND) for k, v in e.items()}}
    if len(args.seeds) == 1:
        out["note"] = "one seed: the seed term is missing, so these intervals are too narrow and decide nothing"
    (args.out or HERE / ("r22_s_first_seed.json" if len(args.seeds) == 1 else "r22_s.json")).write_text(json.dumps(out, indent=1, sort_keys=True, default=str))
    print(read, {k: (round(v["point"], 1), [round(float(x), 1) for x in v["club_t"]["ci90"]], [round(float(x), 1) for x in v["club"]["ci90"]]) for k, v in e.items()})


if __name__ == "__main__":
    main()
