"""Answers to reader check 28 and blind review 14 (Nov 3, 2026), from saved outputs, CPU only. Every item here was added
after those reviews (post hoc).

    python analysis/rv14_s.py --repo <football-llm-scaling checkout>

One key per item in analysis/rv14_s.json:
  widths   Reader check 28, item 2. Every saved test that has both the planned per-match interval ("match": matches
           resampled, seeds pooled) and the club-aware one ("club_t"), in the final analysis files (first-seed snapshots
           left out; a test saved twice counted once): the club-aware 95% width over the per-match 95% width, and the
           tests whose interval excludes zero by one procedure only.
  odds     Blind review 14, Q1. A lower bound on recall if no forecaster beats the closing odds: each knowing model's real
           Premier League arm (names shown, five seeds) minus the odds baseline, paired by match, club-aware
           (rv12_s.club_v), on 2019-20 and on 2025-26. Against the realized variant with the most exact hits on that test
           (Poisson or Dixon-Coles, r12_s.ceiling, rebuilt per match here) and against the top of the baseline's range as
           a constant; the bound as a share of the arm's accuracy, with a Fieller interval (the shares the club-aware test
           of (1 - R) x arm - baseline = 0 does not reject; for the constant, the share at the ends of the arm's own
           interval); the bound against the unlock (rv11_s.json plu10).
  draws    Blind review 14, Q5. The share of parsed answers that write a draw and that write 1-1, for the real and fake
           arms of the Premier League and League Two pools of each knowing model, names shown, on 2019-20 and 2025-26,
           against the true shares; and the part of the real-fake gap (Premier League pool) that comes from draw answers
           and from 1-1 answers (per match, the arm's mean hits on such answers, real minus fake, in points).
Writes analysis/rv14_s.json (rv14_s_pilot.json with --only).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import r12_s
import r13_s
import r18_s
from bookmaker_baseline import NAMES, ODDS
from r13_s import arm_seeds
from rerun_numbers import RR
from rv12_s import club_v, slim

HERE = Path(__file__).resolve().parent
SIX = r18_s.SIX
T19, T25 = "test_known19", "test_known25"
FILES = ("r18_s.json", "r19_s.json", "r20_s.json", "r21_s.json", "r22_s.json", "r23_s.json", "late_s.json", "glmm_ph.json")


# ---------------------------------------------------------------------------------------------------------------
# Reader check 28, item 2: club-aware against per-match widths
# ---------------------------------------------------------------------------------------------------------------
def widths():
    found, seen = [], set()

    def walk(x, f, path):
        if isinstance(x, dict):
            m, c = x.get("match"), x.get("club_t")
            if isinstance(m, dict) and isinstance(c, dict) and "ci95" in m and "ci95" in c:
                wm, wc = m["ci95"][1] - m["ci95"][0], c["ci95"][1] - c["ci95"][0]
                key = (round(x.get("point", float("nan")), 6), round(wm, 6), round(wc, 6))
                if key not in seen and wm > 0:
                    seen.add(key)
                    found.append({"file": f, "path": path, "point": x.get("point"), "match95": m["ci95"], "club95": c["ci95"],
                                  "ratio": wc / wm})
            for k, v in x.items():
                walk(v, f, f"{path}/{k}")
    for f in FILES:
        walk(json.load(open(HERE / f)), f, "")
    r = np.array([x["ratio"] for x in found])
    excl = lambda c: c[0] > 0 or c[1] < 0
    return {"n": len(found), "wider": int((r > 1).sum()), "narrower": int((r < 1).sum()), "equal": int((r == 1).sum()),
            "club_only_excludes_zero": sum(excl(x["club95"]) and not excl(x["match95"]) for x in found),
            "match_only_excludes_zero": sum(excl(x["match95"]) and not excl(x["club95"]) for x in found),
            "median_ratio": float(np.median(r)), "min_ratio": float(r.min()), "max_ratio": float(r.max()),
            "quartiles": [float(x) for x in np.percentile(r, [25, 75])],
            "narrowest": sorted(found, key=lambda x: x["ratio"])[:5], "by_file": {f: sum(x["file"] == f for x in found) for f in FILES},
            "tests": found}


# ---------------------------------------------------------------------------------------------------------------
# Blind review 14, Q1: a lower bound on recall from the odds
# ---------------------------------------------------------------------------------------------------------------
def odds_hits(test):
    """{variant: {match: exact hit of the odds baseline's likeliest score}}, as r12_s.ceiling, per match."""
    season = {T19: "E0_2019-20", T25: "E0_2025-26"}[test]
    rows = {}
    for r in csv.DictReader(open(ODDS / season / "E0.csv", encoding="utf-8-sig")):
        d, m, y = r["Date"].split("/")
        rows[(f"{y if len(y) == 4 else '20' + y}-{m}-{d}", NAMES.get(r["HomeTeam"], r["HomeTeam"]), NAMES.get(r["AwayTeam"], r["AwayTeam"]))] = r
    out = {"poisson": {}, "dixon_coles": {}}
    for dc in (False, True):
        for line in open(RR / "r7f2" / "prompts" / f"{test}.jsonl"):
            md = json.loads(line)["metadata"]
            r = rows[(md["date"], md["home_team"], md["away_team"])]
            m, _ = r12_s.fit_match(r12_s.implied(r, ("AvgCH", "AvgCD", "AvgCA")), r12_s.implied(r, ("AvgC>2.5", "AvgC<2.5"))[0], dc)
            i, j = np.unravel_index(np.argmax(m), m.shape)
            out["dixon_coles" if dc else "poisson"][md["fixture_id"]] = float(f"{i}-{j}" == md["score"])
    ref = json.load(open(HERE / "r12_s.json"))["ceiling"][test]
    for v, h in out.items():
        assert abs(100 * np.mean(list(h.values())) - ref[v]["realised_acc_modal_pct"]) < 1e-9, (test, v)
    return out, ref


def odds():
    U = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"]
    out = {}
    for test, k in ((T19, "k19"), (T25, "k25")):
        hits, ref = odds_hits(test)
        best = max(hits, key=lambda v: sum(hits[v].values()))
        top = max(max(ref[v]["realised_acc_modal_pct"], ref[v]["expected_acc_modal_pct"]) for v in ref)
        base = [hits[best]]
        for tag in SIX:
            rs, seeds = arm_seeds(tag, "known_real", test)
            av = [{m: float(r10_s.hit(row, "exact")) for m, row in run.items()} for run in rs]
            acc = club_v([(1.0, "kr", test, av)])
            vs = club_v([(1.0, "kr", test, av), (-1.0, "odds", test, base)])

            def accepts(r0):
                return club_v([(1.0 - r0, "kr", test, av), (-1.0, "odds", test, base)])["p"] >= 0.05
            grid = np.arange(-1.0, 1.0001, 0.0025)
            ok = [r0 for r0 in grid if accepts(r0)]
            share = vs["point"] / acc["point"]
            c = top / 100
            a_lo, a_hi = acc["ci95"][0] / 100, acc["ci95"][1] / 100
            e = out.setdefault(tag, {})
            e[k] = {"seeds": list(seeds), "accuracy": acc["point"], "accuracy_ci95": acc["ci95"], "odds_variant": best,
                    "odds_hits_pct": 100 * float(np.mean(list(hits[best].values()))), "top_of_range": top,
                    "minus_variant": slim(vs), "share_variant": 100 * share,
                    "share_variant_fieller95": [100 * min(ok), 100 * max(ok)] if ok else None,
                    "share_variant_open": bool(ok and (min(ok) <= grid[0] + 1e-9 or max(ok) >= grid[-1] - 1e-9)),
                    "minus_top": {"point": acc["point"] - top, "ci95": [acc["ci95"][0] - top, acc["ci95"][1] - top]},
                    "share_top": 100 * (1 - c / (acc["point"] / 100)),
                    "share_top_ci95": [100 * (1 - c / a_lo) if a_lo > 0 else None, 100 * (1 - c / a_hi)]}
            if k == "k19":
                e[k]["unlock"] = U[tag]["unlock"]
                e[k]["above_half"] = {"variant_point": bool(share > 0.5), "variant_lower": bool(ok and min(ok) > 0.5),
                                      "top_point": bool(e[k]["share_top"] > 50), "top_lower": bool((e[k]["share_top_ci95"][0] or -1e9) > 50)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Blind review 14, Q5: draws and 1-1
# ---------------------------------------------------------------------------------------------------------------
def draws():
    out = {}
    for tag in SIX:
        e = out[tag] = {}
        for test, k in ((T19, "k19"), (T25, "k25")):
            x = e[k] = {}
            truth = None
            per = {}
            for cell, lab in (("known_real", "kr"), ("known_fake", "kf"), ("unknown_real", "ur"), ("unknown_fake", "uf")):
                rs, seeds = arm_seeds(tag, cell, test)
                if rs is None:
                    continue
                parsed = [r for run in rs for r in run.values() if r["g"] is not None]
                x[lab] = {"seeds": list(seeds), "n_parsed": len(parsed), "n": sum(len(run) for run in rs),
                          "draw_pct": 100 * float(np.mean([r["g"][0] == r["g"][1] for r in parsed])),
                          "one_one_pct": 100 * float(np.mean([r["g"] == (1, 1) for r in parsed]))}
                if truth is None:
                    gts = [r["gt"] for r in rs[0].values()]
                    truth = {"draw_pct": 100 * float(np.mean([g[0] == g[1] for g in gts])),
                             "one_one_pct": 100 * float(np.mean([g == (1, 1) for g in gts])), "n": len(gts)}
                per[lab] = rs
            x["true"] = truth
            # The real-fake gap and its parts from draw answers and 1-1 answers (Premier League pool), in points.
            ks = sorted(set.intersection(*(set(run) for lab in ("kr", "kf") for run in per[lab])))

            def part(rs, cond):
                return 100 * float(np.mean([np.mean([r10_s.hit(run[m], "exact") and cond(run[m]) for run in rs]) for m in ks]))
            anyr = lambda r: True
            drw = lambda r: r["g"] is not None and r["g"][0] == r["g"][1]
            one = lambda r: r["g"] == (1, 1)
            x["gap"] = {"all": part(per["kr"], anyr) - part(per["kf"], anyr), "from_draws": part(per["kr"], drw) - part(per["kf"], drw),
                        "from_one_one": part(per["kr"], one) - part(per["kf"], one), "n_matches": len(ks)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {"status": "post hoc: added after reader check 28 and blind review 14 on Nov 3, 2026", "definitions": __doc__}
    only = set(args.only) if args.only else None
    for name, f in (("widths", widths), ("odds", odds), ("draws", draws)):
        if only and name not in only:
            continue
        out[name] = f()
        print("done", name, json.dumps({k: v for k, v in out[name].items() if k != "tests"} if name == "widths" else out[name],
                                        default=float)[:1500], flush=True)
    (HERE / ("rv14_s.json" if not only else "rv14_s_pilot.json")).write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
