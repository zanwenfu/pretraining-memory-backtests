"""Round rv36: round rv32's result-only, probability-scored test of recall on the four 7-12B knowing models rv32 did not cover
(owner's yes, 12:11 AM ET Nov 19, 2026; hypotheses, reading rules and this code registered in notes/predictions_rv36_result_only_small.md
before any GPU job). CPU only, from saved outputs. The measures are rv32_s.py's, imported unchanged; only the models differ.

    python analysis/rv36_s.py --repo <football-llm-scaling checkout>                       the registered analysis (writes rv36_s.json)
    python analysis/rv36_s.py --repo <checkout> --results D --prompts P --out F [--expect "l31i=protected ..."]   stand-in outputs (dry run)

Files as rv32's: <results>/<tag>/known_real_s<seed>__<test>.json and <results>/<tag>/probs/known_real_s<seed>__<test>.json, tests
test_all19, test_all19_mask, test_all25, test_all25_mask (380 matches each), seeds 42-44 pooled. Tags: l31i (Llama-3.1-8B), g2i
(Gemma-2-9B), g3i (Gemma-3-12B), mi (Mistral-7B); the real Premier League arm. x 100 throughout; every interval is the paper's
club-aware t interval (rv12_s.club_v for RPS, rv30_s.club for accuracy).
  H1  each model's names gain on RPS: (RPS hidden - RPS shown, 2019-20) - (the same, 2025-26); Holm over the four. Reading, as rv32's:
      "reaches" if the point is at least +2.0 with the Holm-adjusted p below 0.05 and the 95% interval above 0; "protected" if the 90%
      interval lies inside (-2.0, +2.0); otherwise "inconclusive". The same on stated-result accuracy with +10 and (-8, +8), Holm over
      the four (secondary).
  H2  the four together with rv32's Llama-3-8B and Llama-3.1-70B (read from rv32_s.json, unchanged): holds if no model of the six
      reads "reaches" on RPS.
  H3  each run's RPS against the market's on names-shown 2025-26 (market minus run), Holm over the four; holds if none is
      significantly better than the market.
  also RPS and accuracy on each test, per-seed names gains, the openings' mass, and the names gain full recall would give (the
      names-shown 2019-20 forecasts equal to the truth), for scale; and, post hoc only if a model reads "reaches", its names gain
      minus the control Qwen2.5-7B's (rv32's runs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import rv32_s
from r9_g2 import rps3
from rerun_numbers import RR
from rv12_s import club_v, slim
from rv30_s import club, holm_set
from rv32_s import ALL, RPS_EQ, RPS_REACH, ACC_EQ, ACC_REACH, acc_terms, answer_runs, market, prob_runs, reading, rps_gain, rps_runs, truth

HERE = Path(r10_s.__file__).resolve().parent
TAGS = ("l31i", "g2i", "g3i", "mi")
SEEDS = (42, 43, 44)
CELL = "known_real"


def analyse(results: Path, prompts: Path, rv32: dict) -> dict:
    T19, M19, T25, M25 = ALL
    y = {t: truth(prompts, t) for t in ALL}
    out = {"status": "registered: notes/predictions_rv36_result_only_small.md, before any GPU job", "definitions": __doc__,
           "seeds": list(SEEDS), "models": {}}
    G, A = {}, {}
    for tag in TAGS:
        e = out["models"].setdefault(tag, {})
        P = {}
        for t in ALL:
            P[t], mass = prob_runs(results, prompts, tag, CELL, t, SEEDS)
            e.setdefault("mass", {})[t] = mass
        G[tag] = {t: rps_runs(P[t], y[t]) for t in ALL}
        A[tag] = {t: answer_runs(results, prompts, tag, CELL, t, SEEDS) for t in ALL}
        e["rps"] = {t: 100 * float(np.mean([np.mean(list(r.values())) for r in G[tag][t]])) for t in ALL}
        e["acc"] = {t: 100 * float(np.mean([r10_s.correct(x, "stated") for r in A[tag][t] for x in r.values()])) for t in ALL}
        e["stated_share"] = {t: 100 * float(np.mean([x["t"] is not None for r in A[tag][t] for x in r.values()])) for t in ALL}
        g = G[tag]
        e["per_seed_rps_gain"] = {str(s): 100 * float((np.mean(list(g[M19][i].values())) - np.mean(list(g[T19][i].values())))
                                                     - (np.mean(list(g[M25][i].values())) - np.mean(list(g[T25][i].values()))))
                                  for i, s in enumerate(SEEDS)}
        e["full_recall_rps_gain"] = 100 * float(np.mean([np.mean(list(r.values())) for r in g[M19]]) - 0.0
                                                - (np.mean([np.mean(list(r.values())) for r in g[M25]]) - np.mean([np.mean(list(r.values())) for r in g[T25]])))
    rps_g = {tag: slim(club_v(rps_gain(G[tag], ALL))) for tag in TAGS}
    acc_g = {tag: {k: v for k, v in club(acc_terms(A[tag], ALL), metric="stated").items() if k != "n"} for tag in TAGS}
    holm_set(rps_g)
    holm_set(acc_g)
    out["h1"] = {tag: {"rps": {**rps_g[tag], "reading": reading(rps_g[tag], RPS_REACH, RPS_EQ)},
                       "accuracy": {**acc_g[tag], "reading": reading(acc_g[tag], ACC_REACH, ACC_EQ)},
                       "full_recall": out["models"][tag]["full_recall_rps_gain"]} for tag in TAGS}
    six = {tag: out["h1"][tag]["rps"]["reading"] for tag in TAGS}
    six.update({"l3i": rv32["h2"]["rps"]["reading"], "l70i": rv32["h1"]["rps"]["reading"]})
    out["h2"] = {"readings": six, "holds": not any(v == "reaches" for v in six.values())}
    mk = market([prompts / f"{T25}.jsonl"])
    out["market_matches_25"] = len(mk)
    mrps = {k: rps3(p, y[T25][k]) for k, p in mk.items()}
    h3 = {tag: slim(club_v([(1, "mk", T25, [mrps]), (-1, "a", T25, G[tag][T25])])) for tag in TAGS}
    holm_set(h3)
    out["h3"] = {"models": h3, "market_rps": 100 * float(np.mean(list(mrps.values()))), "holds": not any(e["significant"] for e in h3.values())}
    reached = [tag for tag in TAGS if six[tag] == "reaches"]
    if reached:  # post hoc, read only if a model reaches: its names gain minus the control Qwen2.5-7B's (rv32's runs, unchanged)
        q = {t: rps_runs(prob_runs(RR / "rv32" / "results", prompts, "q7i", CELL, t, SEEDS)[0], y[t]) for t in ALL}
        out["minus_q7i_post_hoc"] = {tag: slim(club_v(rps_gain(G[tag], ALL, "a") + rps_gain(q, ALL, "q", -1.0))) for tag in reached}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=RR / "rv36" / "results")
    ap.add_argument("--prompts", type=Path, default=RR / "rv32" / "prompts")
    ap.add_argument("--rv32", type=Path, default=HERE / "rv32_s.json")
    ap.add_argument("--out", type=Path, default=HERE / "rv36_s.json")
    ap.add_argument("--expect", default="")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = analyse(a.results, a.prompts, json.load(open(a.rv32)))
    got = {tag: out["h1"][tag]["rps"]["reading"] for tag in TAGS}
    got.update({f"{tag}acc": out["h1"][tag]["accuracy"]["reading"] for tag in TAGS})
    got.update({"H2": "holds" if out["h2"]["holds"] else "fails", "H3": "holds" if out["h3"]["holds"] else "fails"})
    for tag in TAGS:
        r, c = out["h1"][tag]["rps"], out["h1"][tag]["accuracy"]
        print(f"H1 {tag}: RPS names gain {r['point']:+.2f} 95% [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}] 90% [{r['ci90'][0]:+.2f}, "
              f"{r['ci90'][1]:+.2f}] Holm p {r['p_holm']:.3g} -> {r['reading']} (full recall {out['h1'][tag]['full_recall']:+.1f}); accuracy "
              f"{c['point']:+.1f} 90% [{c['ci90'][0]:+.1f}, {c['ci90'][1]:+.1f}] -> {c['reading']}")
    print(f"H2 {'holds' if out['h2']['holds'] else 'fails'} {out['h2']['readings']}; H3 {'holds' if out['h3']['holds'] else 'fails'} "
          f"{ {t: round(e['point'], 2) for t, e in out['h3']['models'].items()} } on {out['market_matches_25']} matches")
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
