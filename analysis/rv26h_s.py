"""Round rv26: the held-out Premier League 2018-19 test (owner's yes Nov 11, 2026; predictions, reading rules and this code registered
in notes/predictions_rv26_heldout1819.md before any job on the test). CPU only, from saved answers.

    python analysis/rv26h_s.py --repo <football-llm-scaling checkout>                 the registered analysis (writes rv26h_s.json)
    python analysis/rv26h_s.py --repo <checkout> --known-answer                       the same code on the 2019-20 files (writes nothing)

Answers: rerun/rv26/results/<tag>/<cell>_s<seed>__test_known18[_mask].json; prompts: rerun/rv26/prompts/test_known18[_mask].jsonl.
Every interval is the paper's club-aware t interval (r18_s.spec and r18_s.t_based: the dyadic club variance plus the seed term,
Satterthwaite), every Holm correction r13_s.holm; exact score unless named.
  P1  the pool contrast on 2018-19, names shown: (known real - known fake) - (unknown real - unknown fake), the 70B's unknown pool
      being Premier League 2024-25; the five knowing models and Mistral-7B, five seeds; Holm over the six.
  P2  the unlock: (shown - hidden on 2018-19) - (shown - hidden on 2025-26), the real Premier League arm; the ten models with the
      seeds and 2025-26 files of rv11_s.pl_runs (Table 2's); Holm over the ten.
  P3  the 70B's unlock on stated-result accuracy (the Prediction line only) and on exact-score accuracy; unadjusted.
--known-answer runs every measure with the 2019-20 files in place of the 2018-19 ones and checks the result against the paper's
own records: P1 against r18_s.json's F1 tests, P2 against rv11_s.json's plu10, P3 against rv11_s.json's bounds.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import r10_s
import r11_s
import r13_s
import r18_s
import r22_s
import rv11_s
from r13_s import arm, holm
from rerun_numbers import RR

HERE = Path(__file__).resolve().parent
SIX, FOUR = rv11_s.SIX, rv11_s.FOUR
S5 = (42, 43, 44, 45, 46)
_teams = r18_s.teams


def teams(test):
    if r18_s.base(test) == "test_known18":
        out = {}
        for line in open(RR / "rv26" / "prompts" / "test_known18.jsonl"):
            m = json.loads(line)["metadata"]
            out[m["fixture_id"]] = (m["home_team"], m["away_team"])
        return out
    return _teams(test)


r18_s.teams = teams  # spec() looks teams up in r18_s at call time


def club(terms, metric="exact"):
    S, info = r18_s.spec(terms, metric)
    point = sum(c * m.mean() for c, _, _, m in S)
    t = r18_s.t_based(S, info, point)
    return {"point": 100 * float(point), "ci95": t["ci95"], "ci90": t["ci90"], "p": t["p"], "df": t["df"],
            "n": {b: x[0] for b, x in info.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--known-answer", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    KA = args.known_answer
    T18, M18 = ("test_known19", "test_known19_mask") if KA else ("test_known18", "test_known18_mask")

    def held(tag, cell, test, seeds):
        """The 2018-19 answers of one arm (or, with --known-answer, the 2019-20 answers the paper reads)."""
        if KA:
            return arm(tag, cell, test, seeds) if tag != "o7i" else r22_s.runs({"known_real": "kr"}[cell], test, seeds)
        return r11_s.load_dir(RR / "rv26" / "results" / tag, cell, seeds, test, "rv26/prompts")

    out = {"status": ("known-answer check (2019-20 in place of 2018-19)" if KA else
                      "registered: notes/predictions_rv26_heldout1819.md, before any job on the test"), "definitions": __doc__}
    # P1
    p1 = {}
    for tag in SIX:
        u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        c = {x: held(tag, x, T18, S5) for x in ("known_real", "known_fake") + u}
        assert all(c.values()), (tag, [x for x, v in c.items() if not v])
        p1[tag] = club([(1, "kr", T18, c["known_real"]), (-1, "kf", T18, c["known_fake"]), (-1, "ur", T18, c[u[0]]), (1, "uf", T18, c[u[1]])])
    h = holm({t: e["p"] for t, e in p1.items()})
    for t, e in p1.items():
        e["p_holm"], e["holds"] = h[t]["p_holm"], bool(h[t]["reject"] and e["ci95"][0] > 0)
    out["p1"] = {"models": p1, "holds": all(e["holds"] for e in p1.values())}
    # P2 and P3
    p2, p3 = {}, {}
    for tag in SIX + FOUR:
        r, seeds = rv11_s.pl_runs(tag)
        s18, h18 = held(tag, "known_real", T18, seeds), held(tag, "known_real", M18, seeds)
        assert s18 and h18, tag
        terms = [(1, "u", T18, s18), (-1, "u", M18, h18), (-1, "u", "test_known25", r["test_known25"]), (1, "u", "test_known25_mask", r["test_known25_mask"])]
        p2[tag] = {"seeds": list(seeds), **club(terms)}
        if tag == "l70i":
            p3 = {m: club(terms, metric) for m, metric in (("stated", "stated"), ("exact", "exact"))}
    h = holm({t: e["p"] for t, e in p2.items()})
    for t, e in p2.items():
        e["p_holm"], e["significant"] = h[t]["p_holm"], bool(h[t]["reject"] and e["ci95"][0] > 0)
    six_sig = all(p2[t]["significant"] for t in SIX)
    four_null = not any(p2[t]["significant"] for t in FOUR)
    out["p2"] = {"models": p2, "six_significant": six_sig, "four_not": four_null, "holds": six_sig and four_null}
    p3["holds"] = bool(p3["stated"]["ci95"][0] <= 0 <= p3["stated"]["ci95"][1] and p3["exact"]["ci95"][0] > 0)
    out["p3"] = p3
    for k in ("p1", "p2"):
        print(k, "HOLDS" if out[k]["holds"] else "FAILS", {t: (round(e["point"], 1), [round(x, 1) for x in e["ci95"]]) for t, e in out[k]["models"].items()})
    print("p3", "HOLDS" if p3["holds"] else "FAILS", {m: (round(p3[m]["point"], 1), [round(x, 1) for x in p3[m]["ci95"]]) for m in ("stated", "exact")})

    if KA:  # the paper's own records for 2019-20
        r18 = json.load(open(HERE / "r18_s.json"))["clubs"]["family_27"]["tests"]
        rv11 = json.load(open(HERE / "rv11_s.json"))
        bad = []
        for tag, e in p1.items():
            ref = r18[f"F1 interaction {r18_s.MODELS[tag]}"]
            if abs(ref["point"] - e["point"]) > 1e-6 or max(abs(a - b) for a, b in zip(ref["club_t"]["ci95"], e["ci95"])) > 1e-6:
                bad.append(("p1", tag, ref["point"], e["point"], ref["club_t"]["ci95"], e["ci95"]))
        for tag, e in p2.items():
            ref = rv11["plu10"]["models"][tag]
            if abs(ref["unlock"] - e["point"]) > 1e-6 or max(abs(a - b) for a, b in zip(ref["ci95"], e["ci95"])) > 1e-6:
                bad.append(("p2", tag, ref["unlock"], e["point"], ref["ci95"], e["ci95"]))
        for m in ("stated", "exact"):
            ref = rv11["bounds"]["arms"]["l70i known_real"][m]
            if abs(ref["point"] - p3[m]["point"]) > 1e-6 or max(abs(a - b) for a, b in zip(ref["ci95"], p3[m]["ci95"])) > 1e-6:
                bad.append(("p3", m, ref["point"], p3[m]["point"], ref["ci95"], p3[m]["ci95"]))
        print("KNOWN ANSWER", "PASSES: every value equals the paper's" if not bad else f"FAILS: {bad}")
        sys.exit(1 if bad else 0)
    (HERE / "rv26h_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
