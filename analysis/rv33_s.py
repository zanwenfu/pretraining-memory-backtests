"""Round rv33: the reasoning-first test of recall (owner's yes, read 12:08 AM ET Nov 17, 2026; hypotheses, reading rules and this code
registered in notes/predictions_rv33_reasoning_first.md before any GPU job). CPU only, from saved outputs; run with the final tree's
analysis folder on PYTHONPATH (it reuses rv32_s.py's loaders and rv32p_s.py's market, and the paper's club-aware intervals).

    python rv33_s.py --repo <football-llm-scaling checkout> --results D --prompts P --out F [--expect "H1=reaches ..."]
    python rv33_s.py --repo <checkout> --known-answer

Files: <results>/<tag>/known_real_s<seed>__<test>.json (answers: "Reasoning: ...\\nPrediction: <result>") and
<results>/<tag>/probs/known_real_s<seed>__<test>.json (the three openings read after the answer's own reasoning), tags l70i
(Llama-3.1-70B), l3i (Llama-3-8B), q7i (Qwen2.5-7B, the control), seeds 42-44 pooled, tests test_all19, test_all19_mask, test_all25,
test_all25_mask (all 380 matches of each season; prompts in <prompts>). Stated result: rules_rv33.parse_answer (the Prediction line;
none counts as wrong). Probabilities, RPS and the names gain on RPS: rv32_s.py's. The favourite and the market: rv32p_s.market (the
average closing odds, normalised; the favourite is their likeliest result), on each season. Intervals: the paper's club-aware t
intervals (rv30_s.club for accuracy, rule "stated"; rv12_s.club_v for RPS), x 100.
  advantage   names shown: (stated-result accuracy - the favourite's) on 2019-20 (before every cutoff) and on 2025-26 (after); the drop
              (2019-20 advantage - 2025-26 advantage); (the market's RPS - the run's) on each season, positive when the run is better,
              and its drop
  H1, H2      the 70B, Llama-3-8B. "reaches" if the 2019-20 advantage is at least +5 with Holm-adjusted p below 0.05 (Holm over the three
              models) and its 95% interval above 0, and the drop is at least +5 with its 95% interval above 0; "not_detected" if the
              90% upper bound of the 2019-20 advantage is below +5 and the 90% upper bound of the 2019-20 (market RPS - run RPS) is below
              +1.0; otherwise "inconclusive"
  H3          the control holds if its 2019-20 advantage's 90% upper bound is below +5 and its RPS names gain's 90% interval lies
              inside (-2, +2); if it fails, no Llama reading counts as recall
  H4          the names gain on RPS and on stated-result accuracy for the 70B and Llama-3-8B, rv32_s.py's readings (+2 and (-2, +2);
              +10 and (-8, +8)), Holm over the three
  H5          the 70B's names-shown 2019-20 reasoning (3 x 380 answers): holds if it states a score in under 5% and the true score (either
              order) in under 2%
  H6          (the market's RPS - the run's) on names-shown 2025-26, Holm over the three: holds if no run is significantly better
--known-answer: on rv32's saved outputs (answers read by the paper's parser), this file's advantage code must give rv32p_s.json's
favourite and market comparisons for all three models on both seasons, and the names-gain code rv32_s.json's; rules_rv33.parse_answer
must agree with the paper's parser on every rv32 answer's stated result; the readings must fall as set on made-up estimates.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import rv32_s as R
import rv32p_s as P
from r9_g2 import rps3
from rerun_numbers import RR
from rv12_s import club_v, slim
from rv30_s import club, holm_set

HERE = Path(r10_s.__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
import rules_rv33 as RU  # noqa: E402

TAGS = ("l70i", "l3i", "q7i")
SEEDS = (42, 43, 44)
T19, M19, T25, M25 = R.ALL
ADV, MKT, EQ_RPS = 5.0, 1.0, 2.0
strip = lambda e: {k: v for k, v in e.items() if k != "n"}


def rows_rv33(results: Path, prompts: Path, tag, test, seeds=SEEDS):
    """[{match: row}] per seed, the stated result by rules_rv33.parse_answer; also [{match: reasoning}]."""
    meta = [json.loads(l)["metadata"] for l in open(prompts / f"{test}.jsonl")]
    runs, reas = [], []
    for s in seeds:
        a = json.load(open(results / tag / f"known_real_s{s}__{test}.json"))
        assert [x["fixture_id"] for x in a] == [m["fixture_id"] for m in meta], (tag, s, test, "rows are not the prompt file's matches in order")
        run, rr = {}, {}
        for x, m in zip(a, meta):
            r, stated, _ = RU.parse_answer(x["raw_output"])
            gh, ga = (int(v) for v in m["score"].split("-"))
            run[m["fixture_id"]] = {"match": m["fixture_id"], "y": m["result"], "t": stated, "s": None, "g": None, "gt": (gh, ga)}
            rr[m["fixture_id"]] = r
        runs.append(run)
        reas.append(rr)
    return runs, reas


def advantage(A, G, fav, mrps):
    """A, G: {test: per-seed rows / RPS} for T19 and T25, names shown."""
    e = {}
    for t in (T19, T25):
        e[t] = {"acc_minus_favourite": strip(club([(1, "a", t, A[t]), (-1, "f", t, fav[t])], metric="stated")),
                "market_minus_rps": slim(club_v([(1, "m", t, mrps[t]), (-1, "a", t, G[t])]))}
    e["drop_accuracy"] = strip(club([(1, "a", T19, A[T19]), (-1, "f", T19, fav[T19]), (-1, "a", T25, A[T25]), (1, "f", T25, fav[T25])],
                                    metric="stated"))
    e["drop_market_minus_rps"] = slim(club_v([(1, "m", T19, mrps[T19]), (-1, "a", T19, G[T19]), (-1, "m", T25, mrps[T25]), (1, "a", T25, G[T25])]))
    return e


def market_parts(prompts: Path, y):
    mk = {t: P.market(t, prompts) for t in (T19, T25)}
    fav = {t: [{k: {"match": k, "y": y[t][k], "t": R.ORDER[int(np.argmax(v))], "s": R.ORDER[int(np.argmax(v))], "g": None, "gt": None}
                for k, v in mk[t].items()}] for t in (T19, T25)}
    mrps = {t: [{k: rps3(v, y[t][k]) for k, v in mk[t].items()}] for t in (T19, T25)}
    return mk, fav, mrps


def read_h(adv19, drop, m19):
    if adv19["point"] >= ADV and adv19["p_holm"] < 0.05 and adv19["ci95"][0] > 0 and drop["point"] >= ADV and drop["ci95"][0] > 0:
        return "reaches"
    if adv19["ci90"][1] < ADV and m19["ci90"][1] < MKT:
        return "not_detected"
    return "inconclusive"


def analyse(results: Path, prompts: Path) -> dict:
    y = {t: R.truth(prompts, t) for t in R.ALL}
    mk, fav, mrps = market_parts(prompts, y)
    out = {"status": "registered: notes/predictions_rv33_reasoning_first.md, before any GPU job", "definitions": __doc__, "seeds": list(SEEDS),
           "models": {}, "market": {t: {"n": len(mk[t]), "favourite_acc": 100 * float(np.mean([r10_s.correct(x, "stated") for x in fav[t][0].values()])),
                                         "rps": 100 * float(np.mean(list(mrps[t][0].values())))} for t in (T19, T25)}}
    A, G, REA, MASS = {}, {}, {}, {}
    for tag in TAGS:
        A[tag], G[tag], MASS[tag] = {}, {}, {}
        for t in R.ALL:
            A[tag][t], rea = rows_rv33(results, prompts, tag, t)
            if t == T19:
                REA[tag] = rea
            pr, MASS[tag][t] = R.prob_runs(results, prompts, tag, "known_real", t)
            G[tag][t] = R.rps_runs(pr, y[t])
        e = out["models"][tag] = {"mass": MASS[tag]}
        e["acc"] = {t: 100 * float(np.mean([r10_s.correct(x, "stated") for r in A[tag][t] for x in r.values()])) for t in R.ALL}
        e["rps"] = {t: 100 * float(np.mean([np.mean(list(r.values())) for r in G[tag][t]])) for t in R.ALL}
        e["stated_share"] = {t: 100 * float(np.mean([x["t"] is not None for r in A[tag][t] for x in r.values()])) for t in R.ALL}
        e["advantage"] = advantage(A[tag], G[tag], fav, mrps)
        c = [RU.content(REA[tag][i][k], A[tag][T19][i][k]["gt"]) for i in range(len(SEEDS)) for k in A[tag][T19][i]]
        e["reasoning_t19_shown"] = {k: 100 * float(np.mean([x[k] for x in c])) for k in ("states_score", "true_score", "lean")}
        e["reasoning_t19_shown"]["n"] = len(c)
    adv = {tag: dict(out["models"][tag]["advantage"][T19]["acc_minus_favourite"]) for tag in TAGS}
    holm_set(adv)
    rps_g = {tag: slim(club_v(R.rps_gain(G[tag], R.ALL))) for tag in TAGS}
    acc_g = {tag: strip(club(R.acc_terms(A[tag], R.ALL), metric="stated")) for tag in TAGS}
    holm_set(rps_g)
    holm_set(acc_g)
    for k, tag in (("h1", "l70i"), ("h2", "l3i")):
        e = out["models"][tag]["advantage"]
        out[k] = {"advantage_19": adv[tag], "drop": e["drop_accuracy"], "market_minus_rps_19": e[T19]["market_minus_rps"],
                  "reading": read_h(adv[tag], e["drop_accuracy"], e[T19]["market_minus_rps"])}
    q = rps_g["q7i"]
    out["h3"] = {"advantage_19": adv["q7i"], "rps_names_gain": q,
                 "holds": bool(adv["q7i"]["ci90"][1] < ADV and -EQ_RPS < q["ci90"][0] and q["ci90"][1] < EQ_RPS)}
    out["h4"] = {tag: {"rps": {**rps_g[tag], "reading": R.reading(rps_g[tag], R.RPS_REACH, R.RPS_EQ)},
                       "accuracy": {**acc_g[tag], "reading": R.reading(acc_g[tag], R.ACC_REACH, R.ACC_EQ)}} for tag in TAGS}
    r = out["models"]["l70i"]["reasoning_t19_shown"]
    out["h5"] = {**r, "holds": bool(r["states_score"] < 5.0 and r["true_score"] < 2.0)}
    h6 = {tag: dict(out["models"][tag]["advantage"][T25]["market_minus_rps"]) for tag in TAGS}
    holm_set(h6)
    out["h6"] = {"models": h6, "holds": not any(e["significant"] for e in h6.values())}
    return out


def known_answer() -> int:
    bad = []
    close = lambda a, b, tol=1e-9: abs(a - b) <= tol
    res, pr = RR / "rv32" / "results", RR / "rv32" / "prompts"
    y = {t: R.truth(pr, t) for t in R.ALL}
    mk, fav, mrps = market_parts(pr, y)
    ref = json.load(open(HERE / "rv32p_s.json"))["direct"]
    for tag in TAGS:
        A = {t: R.answer_runs(res, pr, tag, "known_real", t) for t in (T19, T25)}
        G = {t: R.rps_runs(R.prob_runs(res, pr, tag, "known_real", t)[0], y[t]) for t in (T19, T25)}
        e = advantage(A, G, fav, mrps)
        for t in (T19, T25):
            for k in ("acc_minus_favourite", "market_minus_rps"):
                a, b = e[t][k], ref[tag][t][k]
                ok = close(a["point"], b["point"]) and all(close(u, v) for u, v in zip(a["ci95"], b["ci95"]))
                print(f"{tag} {t} {k}: {a['point']:+.3f} {[round(x, 3) for x in a['ci95']]} against rv32p_s.json {b['point']:+.3f}: "
                      f"{'equal' if ok else 'DIFFERENT'}")
                if not ok:
                    bad.append((tag, t, k))
        g4 = {t: R.rps_runs(R.prob_runs(res, pr, tag, "known_real", t)[0], y[t]) for t in R.ALL}
        g = slim(club_v(R.rps_gain(g4, R.ALL)))
        refg = json.load(open(HERE / "rv32_s.json"))[{"l70i": "h1", "l3i": "h2", "q7i": "h3"}[tag]]["rps"]
        ok = close(g["point"], refg["point"]) and all(close(u, v) for u, v in zip(g["ci95"], refg["ci95"]))
        print(f"{tag} RPS names gain {g['point']:+.3f} against rv32_s.json {refg['point']:+.3f}: {'equal' if ok else 'DIFFERENT'}")
        if not ok:
            bad.append((tag, "names gain"))
        dis = n = 0
        for t in R.ALL:
            for s in SEEDS:
                paper = {r["match"]: r["t"] for r in R.answer_runs(res, pr, tag, "known_real", t, (s,))[0].values()}
                for x in json.load(open(res / tag / f"known_real_s{s}__{t}.json")):
                    n += 1
                    dis += RU.parse_answer(x["raw_output"])[1] != paper[x["fixture_id"]]
        print(f"{tag}: rules_rv33.parse_answer and the paper's parser disagree on {dis} of {n} rv32 answers")
        if dis:
            bad.append((tag, "parser", dis))
    mk_e = lambda p, lo, hi, ph=0.01: {"point": p, "ci95": [lo, hi], "ci90": [lo + 1, hi - 1], "p_holm": ph}
    cases = [((mk_e(8, 3, 13), mk_e(7, 2, 12), mk_e(1, -1, 3)), "reaches"), ((mk_e(8, 3, 13), mk_e(3, -2, 8), mk_e(1, -1, 3)), "inconclusive"),
             ((mk_e(-1, -5, 3), mk_e(0, -5, 5), mk_e(-0.5, -1.5, 1.0)), "not_detected"),
             ((mk_e(-1, -5, 3), mk_e(0, -5, 5), mk_e(-0.5, -1.5, 2.5)), "inconclusive"),
             ((mk_e(2, -3, 7), mk_e(0, -5, 5), mk_e(0, -1, 1.5)), "inconclusive")]
    for (a, d, m), want in cases:
        if read_h(a, d, m) != want:
            bad.append(("reading", want, read_h(a, d, m)))
    print("KNOWN ANSWER", "PASSES" if not bad else f"FAILS: {bad}")
    return 0 if not bad else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--results", type=Path, default=RR / "rv33" / "results")
    ap.add_argument("--prompts", type=Path, default=RR / "rv33" / "prompts")
    ap.add_argument("--out", type=Path, default=HERE / "rv33_s.json")
    ap.add_argument("--expect", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    if a.known_answer:
        return known_answer()
    out = analyse(a.results, a.prompts)
    got = {"H1": out["h1"]["reading"], "H2": out["h2"]["reading"], "H3": "holds" if out["h3"]["holds"] else "fails",
           "H4_70B": out["h4"]["l70i"]["rps"]["reading"], "H4_8B": out["h4"]["l3i"]["rps"]["reading"],
           "H5": "holds" if out["h5"]["holds"] else "fails", "H6": "holds" if out["h6"]["holds"] else "fails"}
    f = lambda e: f"{e['point']:+.2f} 95% [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}] 90% [{e['ci90'][0]:+.2f}, {e['ci90'][1]:+.2f}]"
    for k in ("h1", "h2"):
        h = out[k]
        print(f"{k.upper()}: advantage over the favourite 2019-20 {f(h['advantage_19'])} Holm p {h['advantage_19']['p_holm']:.3g}; drop "
              f"{f(h['drop'])}; market minus run 2019-20 {f(h['market_minus_rps_19'])} -> {h['reading']}")
    print(f"H3 {'holds' if out['h3']['holds'] else 'fails'}: advantage {f(out['h3']['advantage_19'])}, RPS names gain {f(out['h3']['rps_names_gain'])}")
    for tag in TAGS:
        e = out["models"][tag]
        print(f"{tag}: acc {[round(e['acc'][t], 1) for t in R.ALL]} RPS {[round(e['rps'][t], 2) for t in R.ALL]} stated "
              f"{[round(e['stated_share'][t], 1) for t in R.ALL]} reasoning {e['reasoning_t19_shown']}; H4 RPS {f(out['h4'][tag]['rps'])} "
              f"-> {out['h4'][tag]['rps']['reading']}")
    print(f"market: {out['market']}; H5 {out['h5']}; H6 {'holds' if out['h6']['holds'] else 'fails'} "
          f"{ {t: round(e['point'], 2) for t, e in out['h6']['models'].items()} }")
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
