"""Round 20: the 70B's reasoned probabilities at a quarter outcome share, against notes/predictions_r20.md.

    python analysis/r20_s.py --repo DIR [--quick] [--pilot] [--seeds 42 43 44]

Primary test: the recall effect, (RPS hidden - RPS shown) on 2019-20 minus the same on 2025-26, all 380 matches of each season,
three seeds. Three forms of the interval:
  club_t  r18_s.t_based: variance robust to matches sharing a club, floored at independent matches, with the seed spread as a
          second term and Satterthwaite degrees of freedom.
  club    r18_s.draws with cluster "club", the pigeonhole bootstrap. In each of 10,000 draws: for each season on its own, the 20 clubs
          are drawn with replacement and a match weighs the product of its two clubs' counts; the three adapters are drawn with
          replacement once, and that same draw applies to all four terms, because shown and hidden are the same adapters on both
          seasons. The contrast is the weighted mean of each term's seed-averaged values. Percentile interval.
  match   the older match bootstrap, shown, deciding nothing.
"Recall reaches the number" reads club_t. "The format blocks recall" needs club_t and club both inside +-0.01.
Writes analysis/r20_s.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import r18_s
import r19_s
from r18_s import draws, summ, t_based
from r19_s import ORDER, base_rates, info_for, parse_probs, tm_all
from r9_g2 import rps3
from rerun_numbers import RR

HERE = Path(__file__).resolve().parent
LIMIT = 0.01
FORMS = {"shown": "", "hidden": "_mask"}


def meta_of(name):
    f = RR / "r19" / "prompts" / f"{name}.jsonl" if "known" in name else RR / "r20" / "prompts" / f"{name}.jsonl"
    return [json.loads(l)["metadata"] for l in open(f)]


def rows(D, seed, name):
    """{match: values} for one adapter on one test file; None if it is not there."""
    f = D / f"prob_q25_s{seed}__{name}.json"
    if not f.exists():
        return None
    meta = meta_of(name)
    br = base_rates()
    out = {}
    for r in json.load(open(f)):
        m = meta[r["sample_idx"]]
        p = parse_probs(r["raw_output"])
        q = p or br
        why = r["raw_output"].split("Probabilities:")[0]
        e = m["target"]
        out[m["fixture_id"]] = {"rps": rps3(q, m["result"]), "top": float(ORDER[int(np.argmax(q))] == m["result"]), "unparsed": float(p is None),
                                "score_in_reasoning": float(bool(re.search(rf"(?<![\d-]){m['score']}(?![\d-])", why))),
                                "away_from_forecast": float(sum(abs(a - b) for a, b in zip(q, e)) / 2), "memory_free": rps3(e, m["result"])}
    return out


def seasons(D, seeds):
    """{(season, form, part): [{match: values} per seed]}."""
    out = {}
    for sy in ("19", "25"):
        for form, sfx in FORMS.items():
            a = [rows(D, s, f"test_p_known{sy}{sfx}") for s in seeds]
            b = [rows(D, s, f"test_p_x{sy}{sfx}") for s in seeds]
            if not all(a) or not all(b):
                return None
            out[sy, form, "200"], out[sy, form, "180"] = a, b
            out[sy, form, "380"] = [{**x, **y} for x, y in zip(a, b)]
    return out


def contrast(r, part, value, sign=1, tiny=False):
    S, info = [], {}
    for sy, s in (("19", 1), ("25", -1)):
        ks = sorted(r[sy, "shown", part][0])
        for form, w in (("hidden", 1), ("shown", -1)):
            m = np.array([[x[k][value] for k in ks] for x in r[sy, form, part]], dtype=float)
            S.append((sign * s * w, "q", sy, m))
        info[sy] = info_for(ks, tm_all(sy))
    n = 400 if r18_s.QUICK else r18_s.B
    point = sum(c * m.mean() for c, _, _, m in S)
    e = {"point": 100 * float(point), "n": {k: v[0] for k, v in info.items()}, "n_clubs": {k: v[3] for k, v in info.items()},
         "match": summ(draws(S, info, "match", n=n), point), "club": summ(draws(S, info, "club", n=n), point)}
    if not tiny:
        e["club_t"] = t_based(S, info, point)
    return e


def levels(r):
    out = {}
    for sy in ("19", "25"):
        for form in FORMS:
            for part in ("200", "180", "380"):
                v = r[sy, form, part]
                out[f"{sy} {form} {part}"] = {k: float(np.mean([[x[k] for x in s.values()] for s in v])) for k in v[0][next(iter(v[0]))]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    r18_s.QUICK = args.quick
    D = RR / "r20" / ("pilot" if args.pilot else "results") / "l70i"
    r = seasons(D, args.seeds)
    man = json.load(open(RR / "r20" / "prompts" / "manifest.json"))["benchmark"]
    full = man["full_recall_effect_380_q25"]
    out = {"seeds": args.seeds, "benchmark": man, "levels": levels(r)}
    one = len(args.seeds) == 1
    e = out["recall_effect"] = {p: contrast(r, p, "rps", tiny=False) for p in ("380", "200", "180")}
    out["top_class_effect"] = {p: contrast(r, p, "top", sign=-1) for p in ("380",)}
    x = e["380"]
    lo, hi = (v / 100 for v in x["club_t"]["ci95"])
    bl, bh = (v / 100 for v in x["club"]["ci95"])
    out["interval_rps"] = {"club_t": [lo, hi], "club": [bl, bh], "match": [v / 100 for v in x["match"]["ci95"]]}
    out["inside_limit"] = {"club_t": bool(-LIMIT <= lo and hi <= LIMIT), "club": bool(-LIMIT <= bl and bh <= LIMIT)}
    out["share_of_full_recall"] = {"point": x["point"] / 100 / full, "club_t": [lo / full, hi / full], "club": [bl / full, bh / full]}
    out["reading"] = ("recall reaches the stated probability" if lo > 0 else
                      "the format blocks recall" if all(out["inside_limit"].values()) else "cannot tell")
    if one:
        out["note"] = "one seed: the seed term is missing, so these intervals are too narrow and decide nothing"
    f = HERE / ("r20_s_pilot.json" if args.pilot else "r20_s.json" if not one else "r20_s_first_seed.json")
    f.write_text(json.dumps(out, indent=1, sort_keys=True, default=str))
    print(out["reading"], out["interval_rps"], out["inside_limit"], out["share_of_full_recall"])


if __name__ == "__main__":
    main()
