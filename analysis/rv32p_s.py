"""Round rv32, POST HOC (asked for after the registered analysis was read, Nov 16, 2026; every number here is labelled post hoc in the
paper). CPU only, from the same saved outputs as the registered analysis (analysis/rv32_s.py), with its loaders and intervals.

    python analysis/rv32p_s.py --repo <football-llm-scaling checkout> [--results D --prompts P --out F]

  pool25  Llama-3-8B's pool contrast on names-shown 2025-26, after the cutoff, where memory cannot help: (known real - known fake) -
          (unknown real - unknown fake) on stated-result accuracy (rv30_s.club, rule "stated") and as an RPS improvement (rv12_s.club_v),
          the same code as the registered H4 on 2019-20; and the known pool's real - fake gap on each season. These fake targets change
          the result (each match takes another's), so real results can teach Premier League forecasting that fake ones do not.
  direct  each model's real Premier League run, names shown: stated-result accuracy and RPS on 2019-20 and on 2025-26; the market's
          on each season (its favourite as the stated result; its normalised average closing odds as probabilities); run minus market
          on each season and the run's 2019-20 minus 2025-26 difference, club-aware. If recall reached the stated result or the
          probabilities, the run would beat the market before the cutoff by far more than after it.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import rv32_s as R
from bookmaker_baseline import NAMES, ODDS
from r13_s import AVG
from r9_g import ORDER
from r9_g2 import rps3
from rerun_numbers import RR
from rv12_s import club_v, slim
from rv30_s import club

HERE = Path(r10_s.__file__).resolve().parent
T19, M19, T25, M25 = R.ALL
FOLDER = {T19: "E0_2019-20", T25: "E0_2025-26"}


def market(test, prompts: Path):
    """{match: (pH, pD, pA)} from the average closing odds, normalised (as rv32_s.market, for either season)."""
    rows = {}
    for r in csv.DictReader(open(ODDS / FOLDER[test] / "E0.csv", encoding="utf-8-sig")):
        d, m, yy = r["Date"].split("/")
        rows[(f"{yy if len(yy) == 4 else '20' + yy}-{m}-{d}", NAMES.get(r["HomeTeam"], r["HomeTeam"]), NAMES.get(r["AwayTeam"], r["AwayTeam"]))] = r
    out = {}
    for line in open(prompts / f"{test}.jsonl"):
        md = json.loads(line)["metadata"]
        r = rows[(md["date"], md["home_team"], md["away_team"])]
        assert f"{r['FTHG']}-{r['FTAG']}" == md["score"], md
        if all(r[c].strip() for c in AVG):
            inv = [1 / float(r[c]) for c in AVG]
            out[md["fixture_id"]] = tuple(v / sum(inv) for v in inv)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=RR / "rv32" / "results")
    ap.add_argument("--prompts", type=Path, default=RR / "rv32" / "prompts")
    ap.add_argument("--out", type=Path, default=HERE / "rv32p_s.json")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    y = {t: R.truth(a.prompts, t) for t in (T19, T25)}
    out = {"status": "post hoc, after the registered analysis was read (Nov 16, 2026)", "definitions": __doc__}
    # pool25
    A = {c: {t: R.answer_runs(a.results, a.prompts, "l3i", c, t) for t in (T19, T25)} for c in R.CELLS["l3i"]}
    G = {c: {t: R.rps_runs(R.prob_runs(a.results, a.prompts, "l3i", c, t)[0], y[t]) for t in (T19, T25)} for c in R.CELLS["l3i"]}
    strip = lambda e: {k: v for k, v in e.items() if k != "n"}
    p = out["pool"] = {}
    for t in (T19, T25):
        p[t] = {"accuracy": strip(club([(1, "kr", t, A["known_real"][t]), (-1, "kf", t, A["known_fake"][t]), (-1, "ur", t, A["unknown_real"][t]),
                                        (1, "uf", t, A["unknown_fake"][t])], metric="stated")),
                "rps_improvement": slim(club_v([(1, "kf", t, G["known_fake"][t]), (-1, "kr", t, G["known_real"][t]), (-1, "uf", t, G["unknown_fake"][t]),
                                                (1, "ur", t, G["unknown_real"][t])])),
                "known_gap_accuracy": strip(club([(1, "kr", t, A["known_real"][t]), (-1, "kf", t, A["known_fake"][t])], metric="stated")),
                "unknown_gap_accuracy": strip(club([(1, "ur", t, A["unknown_real"][t]), (-1, "uf", t, A["unknown_fake"][t])], metric="stated"))}
    # direct
    mk = {t: market(t, a.prompts) for t in (T19, T25)}
    fav = {t: [{k: {"match": k, "y": y[t][k], "t": ORDER[int(np.argmax(v))], "s": ORDER[int(np.argmax(v))], "g": None, "gt": None}
                for k, v in mk[t].items()}] for t in (T19, T25)}
    mrps = {t: [{k: rps3(v, y[t][k]) for k, v in mk[t].items()}] for t in (T19, T25)}
    d = out["direct"] = {"market": {t: {"n": len(mk[t]), "favourite_acc": 100 * float(np.mean([r10_s.correct(x, "stated") for x in fav[t][0].values()])),
                                        "rps": 100 * float(np.mean(list(mrps[t][0].values())))} for t in (T19, T25)}}
    for tag in R.TAGS:
        Ar = {t: R.answer_runs(a.results, a.prompts, tag, "known_real", t) for t in (T19, T25)}
        Gr = {t: R.rps_runs(R.prob_runs(a.results, a.prompts, tag, "known_real", t)[0], y[t]) for t in (T19, T25)}
        e = d[tag] = {}
        for t in (T19, T25):
            e[t] = {"acc": 100 * float(np.mean([r10_s.correct(x, "stated") for r in Ar[t] for x in r.values()])),
                    "rps": 100 * float(np.mean([np.mean(list(r.values())) for r in Gr[t]])),
                    "acc_minus_favourite": strip(club([(1, "a", t, Ar[t]), (-1, "f", t, fav[t])], metric="stated")),
                    "market_minus_rps": slim(club_v([(1, "m", t, mrps[t]), (-1, "a", t, Gr[t])]))}
        e["acc_19_minus_25"] = strip(club([(1, "a", T19, Ar[T19]), (-1, "a", T25, Ar[T25])], metric="stated"))
        e["rps_25_minus_19"] = slim(club_v([(1, "a", T25, Gr[T25]), (-1, "a", T19, Gr[T19])]))
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    f = lambda e: f"{e['point']:+.1f} [{e['ci95'][0]:+.1f}, {e['ci95'][1]:+.1f}]"
    for t in (T19, T25):
        print(f"pool contrast {t}: accuracy {f(p[t]['accuracy'])}, RPS {f(p[t]['rps_improvement'])}; known gap {f(p[t]['known_gap_accuracy'])}, "
              f"unknown gap {f(p[t]['unknown_gap_accuracy'])}")
    for t in (T19, T25):
        print(f"market {t}: favourite {d['market'][t]['favourite_acc']:.1f}%, RPS {d['market'][t]['rps']:.2f} on {d['market'][t]['n']} matches")
    for tag in R.TAGS:
        e = d[tag]
        print(tag, " | ".join(f"{t}: acc {e[t]['acc']:.1f} (minus favourite {f(e[t]['acc_minus_favourite'])}), RPS {e[t]['rps']:.2f} "
                              f"(market minus run {f(e[t]['market_minus_rps'])})" for t in (T19, T25)),
              f"| acc 19-25 {f(e['acc_19_minus_25'])}, RPS 25-19 {f(e['rps_25_minus_19'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
