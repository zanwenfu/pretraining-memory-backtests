"""Round rv17's start-token test (notes/predictions_rv17_main_grids.md): Llama, Gemma and Mistral answers are decoded with two start tokens, training
and the score grids with one. CPU only, saved outputs.

    python analysis/rv17d_s.py

Reads rerun/rv17/results_diag beside the stored answers and the batch grids. Writes analysis/rv17d_s.json:
  repro      the unchanged answer code on the adapters on disk against the stored answers, first 16 prompts
  answers    one start token against the stored answers, Llama-3.1-8B seeds 42, 43, first 100 matches of 2019-20, names shown and hidden
  grids      two-start grids against one-start, mean RPS x 100, per-match SD; the away count expected at temperature 0.1
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from r9_g2 import rps3
from rerun_numbers import RR

HERE = Path(__file__).resolve().parent
D = RR / "rv17" / "results_diag"
LABS = ("home_win", "draw", "away_win")
T19, M19, T25, M25 = "test_known19", "test_known19_mask", "test_known25", "test_known25_mask"
ANS = {"l31i": RR / "r7f2" / "results", "g2i": RR / "r8h1" / "results" / "g2i"}


def meta(t):
    return {int(json.loads(x)["metadata"]["fixture_id"]): json.loads(x)["metadata"] for x in open(RR / "r7f2" / "prompts" / f"{t}.jsonl")}


def answers(f):
    return {int(o["fixture_id"]): o["raw_output"] for o in json.load(open(f))}


def parse(s):
    p = re.search(r"Prediction:\s*\**\s*([a-zA-Z_]+)", s)
    g = re.search(r"Score:\s*\**\s*(\d+)\s*[-–—]\s*(\d+)", s)
    return (p.group(1) if p else None, (int(g.group(1)), int(g.group(2))) if g else None)


def goals(m):
    x = re.findall(r"\d+", str(m["score"]))
    return int(x[0]), int(x[1])


def res(h, a):
    return "home_win" if h > a else ("away_win" if a > h else "draw")


def grid(f, keep=None):
    return {int(o["fixture_id"]): o["lp"] for o in json.load(open(f)) if keep is None or int(o["fixture_id"]) in keep}


def rps(lp, y):
    mx = max(x[3] for x in lp)
    p = dict.fromkeys(LABS, 0.0)
    for _r, h, a, v in lp:
        p[res(h, a)] += math.exp(v - mx)
    z = sum(p.values())
    return 100 * float(rps3([p[k] / z for k in LABS], y))


def away_expected(G, temp=0.1):
    n = 0.0
    for lp in G.values():
        d = dict.fromkeys(LABS, 0.0)
        for r, _h, _a, v in lp:
            d[r] += math.exp(v)
        n += d["away_win"] ** (1 / temp) / sum(x ** (1 / temp) for x in d.values())
    return n


def one_start_grid(tag, s, t):
    f = RR / "rv17" / "results" / "grid" / tag / f"grid_known_real_s{s}__{t}.json"
    return f if f.exists() else RR / "rv15" / "results" / "grid_usual_pro" / f"grid_known_real_s{s}__{t}.json"


def main():
    M = {t: meta(t) for t in (T19, M19, T25, M25)}
    out = {"status": "start-token test, expectations fixed before the jobs, Nov 6, 2026", "definitions": __doc__, "repro": {}, "answers": {}, "grids": {}}
    for s in (42, 43):
        a, b = answers(D / f"repro_s{s}__{T19}.json"), answers(ANS["l31i"] / f"known_real_s{s}__{T19}.json")
        out["repro"][str(s)] = {"n": len(a), "identical": sum(a[k] == b[k] for k in a)}
        out["answers"][str(s)] = {}
        for t in (T19, M19):
            a, b = answers(D / f"one_start_s{s}__{t}.json"), answers(ANS["l31i"] / f"known_real_s{s}__{t}.json")
            pa, pb = {k: parse(a[k]) for k in a}, {k: parse(b[k]) for k in a}
            hit = lambda p: sum(p[k][1] == goals(M[t][k]) for k in p)
            out["answers"][str(s)][t] = {"n": len(a), "changed": sum(pa[k] != pb[k] for k in a), "hits_one": hit(pa), "hits_two": hit(pb)}
    for tag, s, t in [("l31i", 42, x) for x in (T19, M19, T25, M25)] + [("l31i", 43, T19), ("g2i", 42, T19)]:
        two = grid(D / f"two_{tag}_s{s}__{t}.json")
        one = grid(one_start_grid(tag, s, t), set(two))
        r1, r2 = {k: rps(one[k], M[t][k]["result"]) for k in two}, {k: rps(two[k], M[t][k]["result"]) for k in two}
        d = np.array([r2[k] - r1[k] for k in two])
        st = answers(ANS[tag] / f"known_real_s{s}__{t}.json")
        out["grids"][f"{tag}_s{s}__{t}"] = {"n": len(two), "rps_one": float(np.mean(list(r1.values()))), "rps_two": float(np.mean(list(r2.values()))), "mean_diff": float(d.mean()),
                                            "sd": float(d.std()), "largest": float(np.abs(d).max()), "away_stored": sum(parse(st[k])[0] == "away_win" for k in two),
                                            "away_one": away_expected(one), "away_two": away_expected(two)}
    s42 = {t: grid(D / f"two_l31i_s42__{t}.json") for t in (T19, M19, T25, M25)}  # the first 30 prompts of each test
    keep = {t: list(s42[t])[:30] for t in s42}
    mean = lambda G, t: float(np.mean([rps(G[t][k], M[t][k]["result"]) for k in keep[t]]))
    one42 = {t: grid(one_start_grid("l31i", 42, t), set(keep[t])) for t in s42}
    un = lambda G: (mean(G, M19) - mean(G, T19)) - (mean(G, M25) - mean(G, T25))
    out["unlock_seed42"] = {"n_per_test": 30, "one": un(one42), "two": un(s42)}
    (HERE / "rv17d_s.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    print(json.dumps({k: out[k] for k in ("repro", "answers")}))
    for k, v in out["grids"].items():
        print(k, {x: round(y, 2) for x, y in v.items()})


if __name__ == "__main__":
    main()
