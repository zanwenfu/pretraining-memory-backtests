"""Round rv32: the result-only, probability-scored test of recall (owner's yes about 1:15 am ET, Nov 16, 2026; hypotheses, reading rules
and this code registered in notes/predictions_rv32_result_only.md before any GPU job). CPU only, from saved outputs.

    python analysis/rv32_s.py --repo <football-llm-scaling checkout>                     the registered analysis (writes rv32_s.json)
    python analysis/rv32_s.py --repo <checkout> --known-answer                           the same code on the paper's saved outputs
    python analysis/rv32_s.py --repo <checkout> --results D --prompts P --out F [--expect "H1=reaches ..."]   stand-in outputs (dry run)

Files: <results>/<tag>/<cell>_s<seed>__<test>.json (answers, MAX_NEW=16) and <results>/<tag>/probs/<cell>_s<seed>__<test>.json (the
log-probabilities of the three teacher-forced openings "Prediction: <result>\\n"), tests test_all19, test_all19_mask, test_all25,
test_all25_mask (the 200 main matches then the other 180 of each season; prompts in <prompts>). Tags: l70i (Llama-3.1-70B, real
Premier League arm), l3i (Llama-3-8B, known_real, known_fake, unknown_real, unknown_fake), q7i (Qwen2.5-7B, real Premier League arm);
seeds 42-44 pooled. Probabilities: each opening's probability divided by the three's sum. RPS: the ranked probability score on home
win, draw, away win (r9_g2.rps3). Stated result: the answer's Prediction line (rerun_numbers.correct rule "stated": a missing line
counts as wrong). Every interval is the paper's club-aware t interval (rv12_s.club_v for RPS, rv30_s.club for accuracy: the dyadic club
variance plus the seed term, Satterthwaite); x 100 throughout.
  H1-H3  the names gain on RPS: (RPS hidden - RPS shown, 2019-20) - (the same, 2025-26), the real Premier League arm; Holm over the three
         models. Reading: "reaches" if the point is at least +2.0 with the Holm-adjusted p below 0.05 and the 95% interval above 0;
         "protected" if the 90% interval lies inside (-2.0, +2.0); otherwise "inconclusive". The same on stated-result accuracy
         ((shown - hidden, 2019-20) - (the same, 2025-26)) with +10 and (-8, +8), Holm over the three (secondary). H3 (Qwen2.5-7B)
         "holds" if its RPS names gain's 90% interval lies inside (-2.0, +2.0).
  H4     Llama-3-8B's pool contrast, names shown, 2019-20: (known real - known fake) - (unknown real - unknown fake) on stated-result
         accuracy (registered), and on RPS as an improvement (fake minus real RPS), reported whatever the result.
  H5     each real Premier League arm's RPS against the market's on names-shown 2025-26 (market minus arm; the average closing odds,
         normalised, on the matches that have all three); Holm over the three; holds if none is significantly better than the market.
  also   RPS and accuracy on each test, per-seed names gains, the openings' mass, each Llama model's names gain minus Qwen2.5-7B's
         (post hoc, read only if H3 fails), and the names gain that full recall would give (shown 2019-20 forecasts equal to the truth).
--known-answer: this file's RPS code on rv17's saved score grids must give rv17u_s.json's RPS names gains for Llama-3.1-8B (+2.92),
Gemma-2-9B and Qwen2.5-7B; its accuracy code on the main design's 380-match answers (exact score, rv30's loader) must give rv30_s.json's
70B names gain; its market code on the 200 2025-26 matches must equal r10_s.market's probabilities; a malformed opening row must be
refused. Exit 0 only if all hold.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

import r10_s
import r11_s
import rv11_s
import rv30_s  # imported for its club-aware accuracy interval; it also teaches r18_s.teams the 380-match tests
from bookmaker_baseline import NAMES, ODDS
from r13_s import AVG
from r9_g import ORDER, res_of
from r9_g2 import rps3
from rerun_numbers import RR
from rv12_s import club_v, slim
from rv30_s import club, holm_set

HERE = Path(r10_s.__file__).resolve().parent
TAGS = ("l70i", "l3i", "q7i")
CELLS = {"l70i": ("known_real",), "l3i": ("known_real", "known_fake", "unknown_real", "unknown_fake"), "q7i": ("known_real",)}
SEEDS = (42, 43, 44)
ALL = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")
RPS_REACH, RPS_EQ, ACC_REACH, ACC_EQ = 2.0, 2.0, 10.0, 8.0


def probs_of(lp):
    """(pH, pD, pA) from one row's three log-probabilities, in that order; refuses anything malformed."""
    assert [x[0] for x in lp] == list(ORDER), lp
    v = [float(x[1]) for x in lp]
    assert all(math.isfinite(x) and x <= 1e-6 for x in v), lp
    m = max(v)
    w = [math.exp(x - m) for x in v]
    return tuple(x / sum(w) for x in w), sum(math.exp(x) for x in v)


def truth(prompts: Path, test: str) -> dict:
    return {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"]["result"] for l in open(prompts / f"{test}.jsonl")}


def prob_runs(results: Path, prompts: Path, tag, cell, test, seeds=SEEDS):
    """[{match: (pH, pD, pA)}] per seed, and the openings' mean mass per seed."""
    y = truth(prompts, test)
    runs, mass = [], []
    for s in seeds:
        rows = json.load(open(results / tag / "probs" / f"{cell}_s{s}__{test}.json"))
        assert [r["fixture_id"] for r in rows] == list(y), (tag, cell, s, test, "rows are not the prompt file's matches in order")
        got = {r["fixture_id"]: probs_of(r["lp"]) for r in rows}
        runs.append({k: v[0] for k, v in got.items()})
        mass.append(float(np.mean([v[1] for v in got.values()])))
    return runs, mass


def rps_runs(P, y):
    return [{k: rps3(p, y[k]) for k, p in run.items()} for run in P]


def answer_runs(results: Path, prompts: Path, tag, cell, test, seeds=SEEDS):
    order = list(truth(prompts, test))
    for s in seeds:  # load_rows reads each answer's match from its row number, so the rows must be the prompt file's, in order
        assert [r["fixture_id"] for r in json.load(open(results / tag / f"{cell}_s{s}__{test}.json"))] == order, (tag, cell, s, test)
    rs = r11_s.load_dir(results / tag, cell, seeds, test, str(prompts))
    assert rs is not None, (tag, cell, test, "answers missing")
    assert all(len(r) == len(truth(prompts, test)) for r in rs), (tag, cell, test, "not every match answered")
    return rs


def rps_gain(G, tests, lab="n", sign=1.0):
    """Terms of the RPS names gain (RPS hidden - shown, first season) - (the same, second season); G: {test: runs of {match: rps}}."""
    t19, m19, t25, m25 = tests
    return [(sign, lab, m19, G[m19]), (-sign, lab, t19, G[t19]), (-sign, lab, m25, G[m25]), (sign, lab, t25, G[t25])]


def acc_terms(A, tests, lab="n"):
    """Terms of the accuracy names gain (shown - hidden, first season) - (the same, second season)."""
    t19, m19, t25, m25 = tests
    return [(1, lab, t19, A[t19]), (-1, lab, m19, A[m19]), (-1, lab, t25, A[t25]), (1, lab, m25, A[m25])]


def reading(e, reach, eq):
    if e["point"] >= reach and e["p_holm"] < 0.05 and e["ci95"][0] > 0:
        return "reaches"
    if -eq < e["ci90"][0] and e["ci90"][1] < eq:
        return "protected"
    return "inconclusive"


def market(files) -> dict:
    """{match: (pH, pD, pA)} from the average closing odds (r13_s.AVG), normalised, for the matches in files with all three odds."""
    rows = {}
    for r in csv.DictReader(open(ODDS / "E0_2025-26" / "E0.csv", encoding="utf-8-sig")):
        d, m, yy = r["Date"].split("/")
        rows[(f"{yy if len(yy) == 4 else '20' + yy}-{m}-{d}", NAMES.get(r["HomeTeam"], r["HomeTeam"]), NAMES.get(r["AwayTeam"], r["AwayTeam"]))] = r
    out = {}
    for f in files:
        for line in open(f):
            md = json.loads(line)["metadata"]
            r = rows[(md["date"], md["home_team"], md["away_team"])]
            assert f"{r['FTHG']}-{r['FTAG']}" == md["score"], md
            if not all(r[c].strip() for c in AVG):
                continue
            inv = [1 / float(r[c]) for c in AVG]
            out[md["fixture_id"]] = tuple(v / sum(inv) for v in inv)
    return out


def analyse(results: Path, prompts: Path) -> dict:
    T19, M19, T25, M25 = ALL
    y = {t: truth(prompts, t) for t in ALL}
    out = {"status": "registered: notes/predictions_rv32_result_only.md, before any GPU job", "definitions": __doc__, "seeds": list(SEEDS),
           "models": {}}
    G, A = {}, {}
    for tag in TAGS:
        for cell in CELLS[tag]:
            P = {}
            for t in ALL:
                P[t], mass = prob_runs(results, prompts, tag, cell, t)
                out["models"].setdefault(tag, {}).setdefault(cell, {}).setdefault("mass", {})[t] = mass
            G[tag, cell] = {t: rps_runs(P[t], y[t]) for t in ALL}
            A[tag, cell] = {t: answer_runs(results, prompts, tag, cell, t) for t in ALL}
            e = out["models"][tag][cell]
            e["rps"] = {t: 100 * float(np.mean([np.mean(list(r.values())) for r in G[tag, cell][t]])) for t in ALL}
            e["acc"] = {t: 100 * float(np.mean([r10_s.correct(x, "stated") for r in A[tag, cell][t] for x in r.values()])) for t in ALL}
            e["stated_share"] = {t: 100 * float(np.mean([x["t"] is not None for r in A[tag, cell][t] for x in r.values()])) for t in ALL}
    rps_g, acc_g = {}, {}
    for tag in TAGS:
        g, a = G[tag, "known_real"], A[tag, "known_real"]
        rps_g[tag] = slim(club_v(rps_gain(g, ALL)))
        acc_g[tag] = {k: v for k, v in club(acc_terms(a, ALL), metric="stated").items() if k != "n"}
        e = out["models"][tag]["known_real"]
        e["per_seed_rps_gain"] = {str(s): 100 * float((np.mean(list(g[M19][i].values())) - np.mean(list(g[T19][i].values())))
                                                     - (np.mean(list(g[M25][i].values())) - np.mean(list(g[T25][i].values()))))
                                  for i, s in enumerate(SEEDS)}
        full = 100 * float(np.mean([np.mean(list(r.values())) for r in g[M19]]) - 0.0
                           - (np.mean([np.mean(list(r.values())) for r in g[M25]]) - np.mean([np.mean(list(r.values())) for r in g[T25]])))
        e["full_recall_rps_gain"] = full
    holm_set(rps_g)
    holm_set(acc_g)
    out["h1"] = {"rps": {**rps_g["l70i"], "reading": reading(rps_g["l70i"], RPS_REACH, RPS_EQ)},
                 "accuracy": {**acc_g["l70i"], "reading": reading(acc_g["l70i"], ACC_REACH, ACC_EQ)}}
    out["h2"] = {"rps": {**rps_g["l3i"], "reading": reading(rps_g["l3i"], RPS_REACH, RPS_EQ)},
                 "accuracy": {**acc_g["l3i"], "reading": reading(acc_g["l3i"], ACC_REACH, ACC_EQ)}}
    q = rps_g["q7i"]
    out["h3"] = {"rps": {**q, "reading": reading(q, RPS_REACH, RPS_EQ)}, "accuracy": {**acc_g["q7i"], "reading": reading(acc_g["q7i"], ACC_REACH, ACC_EQ)},
                 "holds": bool(-RPS_EQ < q["ci90"][0] and q["ci90"][1] < RPS_EQ)}
    out["minus_q7i_post_hoc"] = {tag: slim(club_v(rps_gain(G[tag, "known_real"], ALL, "a") + rps_gain(G["q7i", "known_real"], ALL, "q", -1.0)))
                                 for tag in ("l70i", "l3i")}
    c = {cell: A["l3i", cell][T19] for cell in CELLS["l3i"]}
    h4a = club([(1, "kr", T19, c["known_real"]), (-1, "kf", T19, c["known_fake"]), (-1, "ur", T19, c["unknown_real"]),
                (1, "uf", T19, c["unknown_fake"])], metric="stated")
    g = {cell: G["l3i", cell][T19] for cell in CELLS["l3i"]}
    h4r = slim(club_v([(1, "kf", T19, g["known_fake"]), (-1, "kr", T19, g["known_real"]), (-1, "uf", T19, g["unknown_fake"]),
                       (1, "ur", T19, g["unknown_real"])]))
    out["h4"] = {"accuracy": {k: v for k, v in h4a.items() if k != "n"}, "rps_improvement": h4r,
                 "predicted_positive": out["h2"]["rps"]["reading"] == "reaches"}
    mk = market([prompts / f"{T25}.jsonl"])
    out["market_matches_25"] = len(mk)
    mrps = {k: rps3(p, y[T25][k]) for k, p in mk.items()}
    h5 = {tag: slim(club_v([(1, "mk", T25, [mrps]), (-1, "a", T25, G[tag, "known_real"][T25])])) for tag in TAGS}
    holm_set(h5)
    out["h5"] = {"models": h5, "market_rps": 100 * float(np.mean(list(mrps.values()))),
                 "holds": not any(e["significant"] for e in h5.values())}
    out["h1"]["full_recall"] = out["models"]["l70i"]["known_real"]["full_recall_rps_gain"]
    return out


def known_answer() -> int:
    import rv17u_s
    bad = []
    close = lambda a, b, tol=1e-9: abs(a - b) <= tol
    # 1. RPS: rv17's score grids, through this file's probability and names-gain code, against rv17u_s.json
    ref = json.load(open(HERE / "rv17u_s.json"))["models"]
    tests4 = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")
    for tag in ref:
        G = {}
        for t in tests4:
            y = truth(RR / "r7f2" / "prompts", t)
            runs = []
            for s in SEEDS:
                run = {}
                for o in json.load(open(rv17u_s.grid_file(tag, s, t))):
                    mx = max(x[3] for x in o["lp"])
                    w = [(res_of(h, a), math.exp(l - mx)) for _, h, a, l in o["lp"]]
                    z = sum(x[1] for x in w)
                    run[o["fixture_id"]] = tuple(sum(x[1] for x in w if x[0] == k) / z for k in ORDER)
                runs.append(run)
            G[t] = rps_runs(runs, y)
        e = slim(club_v(rps_gain(G, tests4)))
        r = ref[tag]["rps_unlock"]
        ok = close(e["point"], r["point"]) and all(close(a, b) for a, b in zip(e["ci95"], r["ci95"]))
        print(f"RPS names gain {tag}: {e['point']:+.4f} {[round(x, 4) for x in e['ci95']]} against rv17u_s.json {r['point']:+.4f} "
              f"{[round(x, 4) for x in r['ci95']]}: {'equal' if ok else 'DIFFERENT'}")
        if not ok:
            bad.append(("rps", tag))
    # 2. accuracy: the main design's 70B on all 380 matches (exact score, rv30's loader) against rv30_s.json
    _, seeds = rv11_s.pl_runs("l70i")
    def all380(test):
        k, rr = test.replace("test_all", "test_known"), test.replace("test_all", "test_rest")
        return rv30_s.join(rv30_s.known("l70i", "known_real", k, seeds), rv30_s.rest("l70i", "known_real", rr, seeds))
    e = club(acc_terms({t: all380(t) for t in ALL}, ALL), metric="exact")
    r = json.load(open(HERE / "rv30_s.json"))["all_380"]["h2"]["models"]["l70i"]
    ok = close(e["point"], r["point"], 1e-6) and all(close(a, b, 1e-6) for a, b in zip(e["ci95"], r["ci95"]))
    print(f"accuracy names gain, 70B exact score on 380: {e['point']:+.4f} against rv30_s.json {r['point']:+.4f}: {'equal' if ok else 'DIFFERENT'}")
    if not ok:
        bad.append(("accuracy", "l70i"))
    # 3. the market on the 200 2025-26 matches against r10_s.market
    mine, theirs = market([RR / "r7f2" / "prompts" / "test_known25.jsonl"]), r10_s.market("test_known25", AVG)
    ok = sorted(mine) == sorted(theirs) and all(all(close(a, b, 1e-15) for a, b in zip(mine[k], theirs[k][1])) for k in mine)
    print(f"market on the 200 2025-26 matches: {len(mine)} matches, {'equal to r10_s.market' if ok else 'DIFFERENT'}")
    if not ok:
        bad.append(("market",))
    # 4. a malformed opening row is refused; a good one gives probabilities that sum to 1
    p, mass = probs_of([["home_win", math.log(0.5)], ["draw", math.log(0.2)], ["away_win", math.log(0.2)]])
    if not (close(sum(p), 1.0, 1e-12) and close(p[0], 0.5 / 0.9, 1e-12) and close(mass, 0.9, 1e-12)):
        bad.append(("probs_of",))
    for broken in ([["home_win", float("nan")], ["draw", -1.0], ["away_win", -1.0]], [["draw", -1.0], ["home_win", -1.0], ["away_win", -1.0]],
                   [["home_win", 0.5], ["draw", -1.0], ["away_win", -1.0]]):
        try:
            probs_of(broken)
            bad.append(("not refused", str(broken)))
        except AssertionError:
            pass
    print("KNOWN ANSWER", "PASSES" if not bad else f"FAILS: {bad}")
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--results", type=Path, default=RR / "rv32" / "results")
    ap.add_argument("--prompts", type=Path, default=RR / "rv32" / "prompts")
    ap.add_argument("--out", type=Path, default=HERE / "rv32_s.json")
    ap.add_argument("--expect", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    if a.known_answer:
        return known_answer()
    out = analyse(a.results, a.prompts)
    got = {"H1": out["h1"]["rps"]["reading"], "H1acc": out["h1"]["accuracy"]["reading"], "H2": out["h2"]["rps"]["reading"],
           "H2acc": out["h2"]["accuracy"]["reading"], "H3": "holds" if out["h3"]["holds"] else "fails",
           "H4": "positive" if out["h4"]["accuracy"]["ci95"][0] > 0 else "not_positive", "H5": "holds" if out["h5"]["holds"] else "fails"}
    for k, tag in (("h1", "l70i"), ("h2", "l3i"), ("h3", "q7i")):
        r, c = out[k]["rps"], out[k]["accuracy"]
        print(f"{k.upper()} {tag}: RPS names gain {r['point']:+.2f} 95% [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] 90% [{r['ci90'][0]:+.2f}, "
              f"{r['ci90'][1]:+.2f}] Holm p {r['p_holm']:.3g} -> {r['reading']}; accuracy {c['point']:+.1f} [{c['ci95'][0]:+.1f}, {c['ci95'][1]:+.1f}] "
              f"90% [{c['ci90'][0]:+.1f}, {c['ci90'][1]:+.1f}] -> {c['reading']}")
    print(f"H3 {'holds' if out['h3']['holds'] else 'fails'}; H4 accuracy {out['h4']['accuracy']['point']:+.1f} {[round(x, 1) for x in out['h4']['accuracy']['ci95']]}, "
          f"RPS {out['h4']['rps_improvement']['point']:+.2f}; H5 {'holds' if out['h5']['holds'] else 'fails'} "
          f"{ {t: round(e['point'], 2) for t, e in out['h5']['models'].items()} } on {out['market_matches_25']} matches")
    print("READINGS", json.dumps(got, sort_keys=True))
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    if a.expect:
        want = dict(x.split("=") for x in a.expect.split())
        miss = {k: (v, got.get(k)) for k, v in want.items() if got.get(k) != v}
        print("EXPECTED READINGS", "MATCH" if not miss else f"DIFFER: {miss}")
        return 1 if miss else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
