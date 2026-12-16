"""Round rv30: the other 180 matches of each test season (owner's yes 3:58 am ET, Nov 15, 2026; hypotheses, reading rules and this
code registered in notes/predictions_rv30_rest380.md before any job on the new matches). CPU only, from saved answers.

    python analysis/rv30_s.py --repo <football-llm-scaling checkout>                 the registered analysis (writes rv30_s.json)
    python analysis/rv30_s.py --repo <checkout> --known-answer                       the same code on the 200-match files (writes nothing)

Answers: rerun/rv30/results/<tag>/<cell>_s<seed>__test_rest{19,25}[_mask].json; prompts: rerun/rv30/prompts/test_rest*.jsonl. "All
380" joins each arm and seed's 200-match file the paper reads with its 180-match file, match by match. Every interval is the paper's
club-aware t interval (r18_s.spec and r18_s.t_based: the dyadic club variance plus the seed term, Satterthwaite); every Holm
correction is r13_s.holm within the set named; exact score throughout. "Significant": Holm-adjusted p below 0.05 and the 95% interval
above 0.
  H1  the pool contrast, names shown: (known real - known fake) - (unknown real - unknown fake), the 70B's unknown pool being Premier
      League 2024-25; the five knowing models and Mistral-7B, five seeds; Holm over the six. Holds if significant in all six,
      (a) on the 180 new 2019-20 matches and (b) on all 380.
  H2  the names gain: (shown - hidden, 2019-20) - (shown - hidden, 2025-26), the real Premier League arm, the ten models with the seeds
      of rv11_s.pl_runs; Holm over the ten. Holds if significant in the five knowing models and Mistral-7B and in none of the four
      others, (a) with both seasons' terms on the 180 new matches and (b) on all 380 of each season.
  H3  the gap after the cutoff: known real - known fake on all 380 2025-26 matches, names shown, the six, five seeds; Holm over the six.
      Holds if none is significant.
  H4  the odds: the real Premier League arm's exact-score accuracy minus the odds baseline's on all 380 2025-26 matches, the six, five
      seeds; Holm over the six. The odds baseline is r12_s's (the likeliest score of the closing odds' distribution), with whichever
      goal model, independent Poisson or Dixon-Coles, has the higher accuracy on these 380 matches. Holds if no run beats it
      significantly.
--known-answer runs H1(a), H2(a) and H3 with the 200-match files in place of the 180-match ones and checks them against the paper's
records (r18_s.json's F1 and F3 tests, rv11_s.json's plu10); runs the join on two halves of the 200-match files and requires the joined
result to equal the 200-match one; and requires the odds baseline's accuracy on the 200 2025-26 matches to equal r12_s.json's ceiling.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import r11_s
import r12_s
import r18_s
import r22_s
import rv11_s
from bookmaker_baseline import NAMES, ODDS
from r13_s import arm, holm
from rerun_numbers import RR

HERE = Path(r10_s.__file__).resolve().parent
SIX, FOUR = rv11_s.SIX, rv11_s.FOUR
S5 = (42, 43, 44, 45, 46)
_teams = r18_s.teams
SEASON = {"19": "test_known19", "25": "test_known25"}


def teams(test):
    b = r18_s.base(test)
    if b.startswith("test_rest") or b.startswith("test_all"):
        out = {}
        files = ([RR / "rv30" / "prompts" / f"test_rest{b[-2:]}.jsonl"] if b.startswith("test_rest") else
                 [RR / "rv30" / "prompts" / f"test_rest{b[-2:]}.jsonl", RR / "r7f2" / "prompts" / f"test_known{b[-2:]}.jsonl"])
        for f in files:
            for line in open(f):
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


def known(tag, cell, test, seeds):
    """The 200-match answers the paper reads."""
    return arm(tag, cell, test, seeds) if tag != "o7i" else r22_s.runs({"known_real": "kr"}[cell], test, seeds)


def rest(tag, cell, test, seeds):
    return r11_s.load_dir(RR / "rv30" / "results" / tag, cell, seeds, test, "rv30/prompts")


def join(a, b):
    """Two lists of per-seed {match: row}, on disjoint matches, joined seed by seed."""
    assert a and b and len(a) == len(b)
    out = []
    for x, y in zip(a, b):
        assert not set(x) & set(y)
        out.append({**x, **y})
    return out


def holm_set(d, key="p"):
    h = holm({t: e[key] for t, e in d.items()})
    for t, e in d.items():
        e["p_holm"], e["significant"] = h[t]["p_holm"], bool(h[t]["reject"] and e["ci95"][0] > 0)
    return d


def odds_rows(test_files, model):
    """[{match: row}] for the odds baseline's likeliest score (r12_s.fit_match on the average closing odds), one 'run'."""
    rows = {}
    for r in csv.DictReader(open(ODDS / "E0_2025-26" / "E0.csv", encoding="utf-8-sig")):
        d, m, y = r["Date"].split("/")
        rows[(f"{y if len(y) == 4 else '20' + y}-{m}-{d}", NAMES.get(r["HomeTeam"], r["HomeTeam"]), NAMES.get(r["AwayTeam"], r["AwayTeam"]))] = r
    out = {}
    for f in test_files:
        for line in open(f):
            md = json.loads(line)["metadata"]
            r = rows[(md["date"], md["home_team"], md["away_team"])]
            assert f"{r['FTHG']}-{r['FTAG']}" == md["score"], md
            mtx, _ = r12_s.fit_match(r12_s.implied(r, ("AvgCH", "AvgCD", "AvgCA")), r12_s.implied(r, ("AvgC>2.5", "AvgC<2.5"))[0],
                                     model == "dixon_coles")
            i, j = np.unravel_index(np.argmax(mtx), mtx.shape)
            gh, ga = (int(x) for x in md["score"].split("-"))
            out[md["fixture_id"]] = {"match": md["fixture_id"], "y": md["result"], "gt": (gh, ga), "t": None, "s": None, "g": (int(i), int(j))}
    return [out]


def measures(T19, M19, T25, M25, load, out):
    """H1-H4 on the given tests; load(tag, cell, test, seeds) returns the answers."""
    h1 = {}
    for tag in SIX:
        u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        c = {x: load(tag, x, T19, S5) for x in ("known_real", "known_fake") + u}
        assert all(c.values()), (tag, [x for x, v in c.items() if not v])
        h1[tag] = club([(1, "kr", T19, c["known_real"]), (-1, "kf", T19, c["known_fake"]), (-1, "ur", T19, c[u[0]]), (1, "uf", T19, c[u[1]])])
    holm_set(h1)
    out["h1"] = {"models": h1, "holds": all(e["significant"] for e in h1.values())}
    h2 = {}
    for tag in SIX + FOUR:
        _, seeds = rv11_s.pl_runs(tag)
        terms = [(1, "u", T19, load(tag, "known_real", T19, seeds)), (-1, "u", M19, load(tag, "known_real", M19, seeds)),
                 (-1, "u", T25, load(tag, "known_real", T25, seeds)), (1, "u", M25, load(tag, "known_real", M25, seeds))]
        assert all(x[3] for x in terms), tag
        h2[tag] = {"seeds": list(seeds), **club(terms)}
    holm_set(h2)
    six_sig, four_null = all(h2[t]["significant"] for t in SIX), not any(h2[t]["significant"] for t in FOUR)
    out["h2"] = {"models": h2, "six_significant": six_sig, "four_not": four_null, "holds": six_sig and four_null}
    return out


def gap_after(T25, load):
    h3 = {}
    for tag in SIX:
        h3[tag] = club([(1, "kr", T25, load(tag, "known_real", T25, S5)), (-1, "kf", T25, load(tag, "known_fake", T25, S5))])
    holm_set(h3)
    return {"models": h3, "holds": not any(e["significant"] for e in h3.values())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--known-answer", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))

    if args.known_answer:
        bad = []
        ka = measures("test_known19", "test_known19_mask", "test_known25", "test_known25_mask", known, {})
        h3 = gap_after("test_known25", known)
        r18 = json.load(open(HERE / "r18_s.json"))["clubs"]["family_27"]["tests"]
        rv11 = json.load(open(HERE / "rv11_s.json"))
        close = lambda a, b: abs(a - b) <= 1e-6
        for tag, e in ka["h1"]["models"].items():
            ref = r18[f"F1 interaction {r18_s.MODELS[tag]}"]
            if not (close(ref["point"], e["point"]) and all(close(a, b) for a, b in zip(ref["club_t"]["ci95"], e["ci95"]))):
                bad.append(("H1", tag, ref["point"], e["point"]))
        for tag, e in ka["h2"]["models"].items():
            ref = rv11["plu10"]["models"][tag]
            if not (close(ref["unlock"], e["point"]) and all(close(a, b) for a, b in zip(ref["ci95"], e["ci95"]))):
                bad.append(("H2", tag, ref["unlock"], e["point"]))
        for tag, e in h3["models"].items():
            ref = r18[f"F3 after-cutoff twin {r18_s.MODELS[tag]}"]
            if not (close(ref["point"], e["point"]) and all(close(a, b) for a, b in zip(ref["club_t"]["ci95"], e["ci95"]))):
                bad.append(("H3", tag, ref["point"], e["point"]))
        # The join: two halves of each 200-match file, joined, must give the 200-match result exactly.
        ids19 = sorted(json.loads(l)["metadata"]["fixture_id"] for l in open(RR / "r7f2" / "prompts" / "test_known19.jsonl"))
        ids25 = sorted(json.loads(l)["metadata"]["fixture_id"] for l in open(RR / "r7f2" / "prompts" / "test_known25.jsonl"))
        half = set(ids19[::2]) | set(ids25[::2])
        cut = lambda rs, keep: [{k: v for k, v in r.items() if (k in half) == keep} for r in rs]
        joined = lambda tag, cell, test, seeds: join(cut(known(tag, cell, test, seeds), True), cut(known(tag, cell, test, seeds), False))
        jm = measures("test_known19", "test_known19_mask", "test_known25", "test_known25_mask", joined, {})
        for k in ("h1", "h2"):
            for tag, e in jm[k]["models"].items():
                ref = ka[k]["models"][tag]
                if not (close(ref["point"], e["point"]) and all(close(a, b) for a, b in zip(ref["ci95"], e["ci95"]))):
                    bad.append(("join", k, tag, ref["point"], e["point"]))
        # The odds baseline on the 200 2025-26 matches against r12_s.json's ceiling.
        ceil = json.load(open(HERE / "r12_s.json"))["ceiling"]["test_known25"]
        for model in ("poisson", "dixon_coles"):
            o = odds_rows([RR / "r7f2" / "prompts" / "test_known25.jsonl"], model)[0]
            acc = 100 * float(np.mean([r["g"] == r["gt"] for r in o.values()]))
            if not close(acc, ceil[model]["realised_acc_modal_pct"]):
                bad.append(("odds", model, ceil[model]["realised_acc_modal_pct"], acc))
            print(f"odds {model}: {acc:.2f}% on the 200 2025-26 matches (r12_s.json {ceil[model]['realised_acc_modal_pct']:.2f}%)")
        for k in ("h1", "h2"):
            print(k, {t: (round(e["point"], 1), [round(x, 1) for x in e["ci95"]]) for t, e in ka[k]["models"].items()})
        print("h3", {t: (round(e["point"], 1), [round(x, 1) for x in e["ci95"]]) for t, e in h3["models"].items()})
        print("KNOWN ANSWER", "PASSES: every value equals the paper's, and the join and the odds reproduce" if not bad else f"FAILS: {bad}")
        sys.exit(1 if bad else 0)

    out = {"status": "registered: notes/predictions_rv30_rest380.md, before any job on the new matches", "definitions": __doc__}
    out["new_180"] = measures("test_rest19", "test_rest19_mask", "test_rest25", "test_rest25_mask", rest, {})
    alltests = {"test_all19": "19", "test_all19_mask": "19", "test_all25": "25", "test_all25_mask": "25"}

    def all380(tag, cell, test, seeds):
        k, r = test.replace("test_all", "test_known"), test.replace("test_all", "test_rest")
        a, b = known(tag, cell, k, seeds), rest(tag, cell, r, seeds)
        return join(a, b) if a and b else None
    out["all_380"] = measures("test_all19", "test_all19_mask", "test_all25", "test_all25_mask", all380, {})
    out["h3"] = gap_after("test_all25", all380)
    files25 = [RR / "rv30" / "prompts" / "test_rest25.jsonl", RR / "r7f2" / "prompts" / "test_known25.jsonl"]
    acc = {}
    for model in ("poisson", "dixon_coles"):
        o = odds_rows(files25, model)[0]
        assert len(o) == 380
        acc[model] = (100 * float(np.mean([r["g"] == r["gt"] for r in o.values()])), o)
    best = max(acc, key=lambda m: acc[m][0])
    h4 = {}
    for tag in SIX:
        h4[tag] = club([(1, "kr", "test_all25", all380(tag, "known_real", "test_all25", S5)), (-1, "odds", "test_all25", [acc[best][1]])])
    holm_set(h4)
    out["h4"] = {"odds_model": best, "odds_accuracy": {m: a for m, (a, _) in acc.items()}, "models": h4,
                 "holds": not any(e["significant"] for e in h4.values())}
    for k in ("h1", "h2"):
        for part in ("new_180", "all_380"):
            print(k, part, "HOLDS" if out[part][k]["holds"] else "FAILS",
                  {t: (round(e["point"], 1), [round(x, 1) for x in e["ci95"]]) for t, e in out[part][k]["models"].items()})
    for k in ("h3", "h4"):
        print(k, "HOLDS" if out[k]["holds"] else "FAILS", {t: (round(e["point"], 1), [round(x, 1) for x in e["ci95"]]) for t, e in out[k]["models"].items()})
    (HERE / "rv30_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
