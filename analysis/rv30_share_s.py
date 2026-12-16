"""Post hoc (blind review 23, W2, Nov 15, 2026): the names gain's share of names-shown 2019-20 accuracy on all 380 matches of each
test season, with its Fieller 95% interval, for the five knowing models and Mistral-7B. Not registered: rv30 registered H1-H4 only.

The share and its interval are computed exactly as rv13_s.shares() computes them on the 200-match tests (same terms, same t-based
club-aware test, same grid). The 380-match answers are the joins rv30_s.py builds. A known-answer check first reruns the same code on
the 200-match tests and must reproduce rv13_s.json's shares and Fieller intervals exactly; otherwise nothing is written.

Post hoc (blind review 25, W3, Nov 16, 2026): also the share on the other 180 matches of each season alone (new_180), the matches no
model had answered when rv30 was registered. A second known-answer check: its names gain must equal rv30_s.json's registered H2
point on the same matches and seeds; otherwise nothing is written.
    python3 analysis/rv30_share_s.py --repo STUDY_REPO [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import r18_s
import rv11_s
import rv30_s  # patches r18_s.teams for the rest and all tests
from rv30_s import join, known, rest

HERE = Path(r10_s.__file__).resolve().parent
SIX = rv11_s.SIX
T = {"19": ("test_{}19", "test_{}19_mask"), "25": ("test_{}25", "test_{}25_mask")}


def all380(tag, cell, test, seeds):
    k, r = test.replace("test_all", "test_known"), test.replace("test_all", "test_rest")
    a, b = known(tag, cell, k, seeds), rest(tag, cell, r, seeds)
    return join(a, b) if a and b else None


def share(tag, kind, load):
    """rv13_s.shares() for one model, on the tests named by kind ('known' or 'all')."""
    _, seeds = rv11_s.pl_runs(tag)
    t19, m19 = (x.format(kind) for x in T["19"])
    t25, m25 = (x.format(kind) for x in T["25"])
    r = {t: load(tag, "known_real", t, seeds) for t in (t19, m19, t25, m25)}
    assert all(r.values()), (tag, kind)
    terms = [(1, "u", t19, r[t19]), (-1, "u", m19, r[m19]), (-1, "u", t25, r[t25]), (1, "u", m25, r[m25])]
    S, info = r18_s.spec(terms + [(-1.0, "u", t19, r[t19])], "exact")
    Su, Ss = S[:-1], [(1.0,) + S[-1][1:]]
    un = sum(c * m.mean() for c, _, _, m in Su)
    acc = sum(c * m.mean() for c, _, _, m in Ss)
    R = un / acc

    def accepts(r0):
        S0 = Su + [(-r0,) + S[-1][1:]]
        return r18_s.t_based(S0, info, un - r0 * acc)["p"] >= 0.05
    grid = np.arange(-0.50, 2.0001, 0.0025)
    ok = [r0 for r0 in grid if accepts(r0)]
    lo, hi = (min(ok), max(ok)) if ok else (None, None)
    return {"seeds": list(seeds), "share": 100 * R, "fieller95": [100 * lo, 100 * hi] if ok else None,
            "fieller_open_low": bool(ok and lo <= grid[0] + 1e-9), "fieller_open_high": bool(ok and hi >= grid[-1] - 1e-9),
            "unlock": 100 * un, "named_19": 100 * acc,
            "n": {b: x[0] for b, x in info.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=HERE / "rv30_share_s.json")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))

    ref = json.load(open(HERE / "rv13_s.json"))["shares"]
    bad = []
    for tag in SIX:
        k = share(tag, "known", known)
        e = ref[tag]
        if abs(k["share"] - e["share"]) > 1e-6 or any(abs(a - b) > 1e-6 for a, b in zip(k["fieller95"], e["fieller95"])):
            bad.append((tag, e["share"], k["share"], e["fieller95"], k["fieller95"]))
    if bad:
        print("KNOWN ANSWER FAILS", bad)
        sys.exit(1)
    print("KNOWN ANSWER PASSES: the 200-match shares and Fieller intervals equal rv13_s.json's")
    out = {"status": "post hoc (blind review 23, W2; new_180: blind review 25, W3): not registered", "definitions": __doc__,
           "all_380": {}, "new_180": {}}
    for tag in SIX:
        out["all_380"][tag] = share(tag, "all", all380)
        e = out["all_380"][tag]
        print(tag, round(e["share"], 1), [round(x, 1) for x in e["fieller95"]], "n", e["n"])
    h2 = json.load(open(HERE / "rv30_s.json"))["new_180"]["h2"]["models"]
    for tag in SIX:
        e = share(tag, "rest", rest)
        if abs(e["unlock"] - h2[tag]["point"]) > 1e-6 or e["seeds"] != h2[tag]["seeds"]:
            print("KNOWN ANSWER FAILS (180)", tag, e["unlock"], h2[tag]["point"], e["seeds"], h2[tag]["seeds"])
            sys.exit(1)
        out["new_180"][tag] = e
        print("180", tag, round(e["share"], 1), [round(x, 1) for x in e["fieller95"]] if e["fieller95"] else None, "n", e["n"])
    print("KNOWN ANSWER PASSES (180): every names gain equals rv30_s.json's H2 point")
    args.out.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
