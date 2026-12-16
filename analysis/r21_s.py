"""Round 21: the fake versions of the 2,000-match pools, against notes/predictions_r21.md.

    python analysis/r21_s.py --repo DIR [--quick] [--seeds 42 43 44] [--results DIR --out FILE]

Exact-score recall, names shown, all 380 matches of 2019-20 and 2025-26. KR, KF, AR, AF are known real, known fake, after-cutoff real,
after-cutoff fake; N(x) = x on 2019-20 minus x on 2025-26.
  P   = (N(KR) - N(KF)) - (N(AR) - N(AF)), the primary contrast; real arms at the fake arms' seeds
  G_K = N(KR) - N(KF), G_A = N(AR) - N(AF), so P = G_K - G_A
  I_R = N(KR) - N(AR), round 19's inflation; I_F = N(KF) - N(AF), so P = I_R - I_F
Intervals: club_t primary, with Holm on P across the three models; the pigeonhole club bootstrap as the sensitivity; the match
bootstrap shown and deciding nothing. Each arm's adapters are drawn once per bootstrap draw and apply to both seasons.
Readings are applied in the order of the predictions file. Writes analysis/r21_s.json, or r21_s_first_seed.json for one seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import r18_s
from r13_s import holm
from r18_s import draws, summ, t_based
from r19_s import BIG, S3, S5, info_for, old200, tm_all, x_runs
from rerun_numbers import RR, load_rows

HERE = Path(__file__).resolve().parent
ARMS = {"KR": "big_known_real", "KF": "big_known_fake", "AR": "big_after_real", "AF": "big_after_fake"}
FORMS = {"P": {"KR": 1, "KF": -1, "AR": -1, "AF": 1}, "G_K": {"KR": 1, "KF": -1}, "G_A": {"AR": 1, "AF": -1},
         "I_R": {"KR": 1, "AR": -1}, "I_F": {"KF": 1, "AF": -1}}
# Added after the data, descriptive: one arm's level on 2019-20 net of 2025-26. Below 0 means recall under the score-guess level.
NET = {f"N_{lab}": {lab: 1} for lab in ARMS}
D = RR / "r21" / "results"


def fake_runs(tag, cell, test, seeds, prompts):
    out = []
    for s in seeds:
        f = D / tag / f"{cell}_s{s}__{test}.json"
        if not f.exists():
            return None
        out.append({r["match"]: r for r in load_rows(f, prompts, r10_s.PARSE)})
    return out


def real_part(tag, cell, sy, part, seeds):
    return old200(tag, cell, f"test_known{sy}", seeds) if part == "200" else x_runs(tag, cell, f"test_x{sy}", seeds)


def fake_part(tag, cell, sy, part, seeds):
    t = f"test_known{sy}" if part == "200" else f"test_x{sy}"
    return fake_runs(tag, cell, t, seeds, f"r7f2/prompts/{t}.jsonl" if part == "200" else f"r19/prompts/{t}.jsonl")


def arm(tag, lab, sy, part, seeds):
    get = real_part if lab.endswith("R") else fake_part
    if part != "380":
        return get(tag, ARMS[lab], sy, part, seeds)
    a, b = get(tag, ARMS[lab], sy, "200", seeds), get(tag, ARMS[lab], sy, "180", seeds)
    return None if a is None or b is None else [{**x, **y} for x, y in zip(a, b)]


def data(tag, part, seeds, real_seeds):
    """{(arm, season): runs}, or None if any file is missing."""
    r = {(lab, sy): arm(tag, lab, sy, part, real_seeds if lab.endswith("R") else seeds) for lab in ARMS for sy in ("19", "25")}
    return None if any(v is None for v in r.values()) else r


def contrast(r, form):
    S, info = [], {}
    for sy, s in (("19", 1), ("25", -1)):
        ks = sorted(set.intersection(*(set(x) for lab in ARMS for x in r[lab, sy])))
        for lab, c in {**FORMS, **NET}[form].items():
            S.append((s * c, lab, sy, np.array([[r10_s.hit(x[k], "exact") for k in ks] for x in r[lab, sy]], dtype=float)))
        info[sy] = info_for(ks, tm_all(sy))
    n = 400 if r18_s.QUICK else r18_s.B
    point = sum(c * m.mean() for c, _, _, m in S)
    return {"point": 100 * float(point), "n": {k: v[0] for k, v in info.items()}, "n_clubs": {k: v[3] for k, v in info.items()},
            "club_t": t_based(S, info, point), "club": summ(draws(S, info, "club", n=n), point), "match": summ(draws(S, info, "match", n=n), point)}


def levels(r):
    out = {}
    for (lab, sy), rs in r.items():
        out[f"{lab} {sy}"] = {"exact": 100 * float(np.mean([[r10_s.hit(v, "exact") for v in x.values()] for x in rs])),
                              "unparsed": 100 * float(np.mean([[v["g"] is None for v in x.values()] for x in rs])), "n": len(rs[0]), "seeds": len(rs)}
    return out


def above(e):
    return e["club_t"]["ci95"][0] > 0


def below(e):
    return e["club_t"]["ci95"][1] < 0


def reading(e, passed):
    if passed and above(e["G_K"]):
        return "needs real known-season scores"
    if passed and below(e["G_A"]) and not above(e["G_K"]):
        return "the after-cutoff arm drives it"
    if not passed and above(e["I_F"]):
        return "pool difference"
    return "cannot tell"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(S3))
    ap.add_argument("--results", type=Path, default=None, help="another results folder, for the synthetic checks")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    global D
    D = args.results or D
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    r18_s.QUICK = args.quick
    seeds = tuple(args.seeds)
    out = {"seeds": seeds, "models": {}}
    if len(seeds) == 1:
        out["note"] = "one seed: the seed term is missing, so these intervals are too narrow and decide nothing"
    for tag in BIG:
        r = data(tag, "380", seeds, seeds)
        if r is None:
            continue
        e = out["models"][tag] = {"levels": levels(r), "forms": {f: contrast(r, f) for f in FORMS}, "net": {f: contrast(r, f) for f in NET}}
        if len(seeds) == len(S3):
            five = data(tag, "380", seeds, S5)
            e["five_seed_real"] = {f: contrast(five, f) for f in ("P", "G_K", "G_A", "I_R", "I_F")}
        for part in ("200", "180"):
            e[f"P_{part}"] = contrast(data(tag, part, seeds, seeds), "P")
    h = holm({k: v["forms"]["P"]["club_t"]["p"] for k, v in out["models"].items()})
    out["holm_P"] = h
    for tag, e in out["models"].items():
        f = e["forms"]
        passed = bool(h[tag]["reject"]) and f["P"]["point"] > 0
        e["reading"] = reading(f, passed)
        e["passes_pigeonhole"] = f["P"]["club"]["ci95"][0] > 0
        e["size_quoted"] = "P" if f["P"]["point"] < f["I_R"]["point"] else "I_R"
        e["size"] = min(f["P"]["point"], f["I_R"]["point"])
    n = sum(e["reading"] == "needs real known-season scores" for e in out["models"].values())
    out["across_models"] = {3: "all three", 2: "the two named", 1: "no general claim, one family named", 0: "withdrawn at 2,000 matches"}[n]
    (args.out or HERE / ("r21_s_first_seed.json" if len(seeds) == 1 else "r21_s.json")).write_text(json.dumps(out, indent=1, sort_keys=True, default=str))
    for tag, e in out["models"].items():
        print(tag, e["reading"], {k: (round(v["point"], 1), [round(x, 1) for x in v["club_t"]["ci95"]]) for k, v in e["forms"].items()})
    print(out["across_models"])


if __name__ == "__main__":
    main()
