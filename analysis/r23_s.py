"""Round 23: stronger reinforcement learning on League Two, against notes/predictions_r23.md.

    python analysis/r23_s.py --repo DIR [--quick] [--seeds 42 43 44] [--settings A B] [--results DIR] [--logs DIR] [--out FILE]

Exact-score recall on 200 matches per test. Net unlock NU = (shown - hidden on 2019-20) - the same on 2025-26, paired by match.
L = NU(setting) - NU(the untrained instructed model of round 9). club_t decides, with Holm across the settings; "no unlock" means the
upper end of L's 90% interval is below BOUND; the pigeonhole club bootstrap is the sensitivity. Reward from each run's trainer_log.json:
mean of the last 24 steps minus the first 24. Collapse: one answer (result and score together) on a names-shown test.
Writes analysis/r23_s.json, or r23_s_first_seed.json for one seed.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import r10_s
import r18_s
from r13_s import holm
from rerun_numbers import RR, load_rows

HERE = Path(__file__).resolve().parent
BOUND = 8.0
RISE, RISE_EACH, COLLAPSE = 0.08, 0.05, 80.0
K19, M19, K25, M25 = "test_known19", "test_known19_mask", "test_known25", "test_known25_mask"
TESTS = (K19, M19, K25, M25)
D = RR / "r23" / "results"
LOGS = RR / "r23" / "training"
BASE = RR / "r9r" / "results"


def rows(f, test):
    return {r["match"]: r for r in load_rows(f, f"r7f2/prompts/{test}.jsonl", r10_s.PARSE)}


def net(lab, r, sign=1):
    return [(sign, lab, K19, r[lab, K19]), (-sign, lab, M19, r[lab, M19]), (-sign, lab, K25, r[lab, K25]), (sign, lab, M25, r[lab, M25])]


def levels(r):
    out = {}
    for (lab, t), rs in r.items():
        tops = [100 * Counter((v["t"], v["g"]) for v in x.values()).most_common(1)[0][1] / len(x) for x in rs]
        out[f"{lab} {t}"] = {"exact": 100 * float(np.mean([[r10_s.hit(v, "exact") for v in x.values()] for x in rs])),
                             "stated_winner": 100 * float(np.mean([[v["t"] == v["y"] for v in x.values()] for x in rs])),
                             "mirrored_allowed": 100 * float(np.mean([[v["g"] is not None and v["gt"] in (v["g"], v["g"][::-1]) for v in x.values()] for x in rs])),
                             "unparsed": 100 * float(np.mean([[v["g"] is None for v in x.values()] for x in rs])), "top_answer_by_seed": tops}
    return out


def reward(lab, seeds):
    out = {}
    for s in seeds:
        v = [e["reward"] for e in json.load(open(LOGS / f"{lab}_s{s}" / "trainer_log.json")) if "reward" in e]
        out[s] = {"steps": len(v), "first_24": float(np.mean(v[:24])), "last_24": float(np.mean(v[-24:])), "rise": float(np.mean(v[-24:]) - np.mean(v[:24]))}
    return out


def collapsed(L, lab, seeds):
    """Seeds with one answer at COLLAPSE% or more on a names-shown test."""
    return [s for i, s in enumerate(seeds) if max(L[f"{lab} {t}"]["top_answer_by_seed"][i] for t in (K19, K25)) >= COLLAPSE]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--settings", nargs="+", default=["A", "B"])
    ap.add_argument("--results", type=Path, default=None, help="another results folder, for the check on round 9's arm")
    ap.add_argument("--logs", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    global D, LOGS
    D, LOGS = args.results or D, args.logs or LOGS
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    r18_s.QUICK = args.quick
    r = {(lab, t): [rows(D / f"{lab}_s{s}__{t}.json", t) for s in args.seeds] for lab in args.settings for t in TESTS}
    r.update({("base", t): [rows(BASE / f"base__{t}.json", t)] for t in TESTS})
    e = {"NU base": r18_s.ev(net("base", r))}
    for lab in args.settings:
        e[f"NU {lab}"] = r18_s.ev(net(lab, r))
        e[f"L {lab}"] = r18_s.ev(net(lab, r) + net("base", r, -1))
    h = holm({lab: e[f"L {lab}"]["club_t"]["p"] for lab in args.settings})
    L = levels(r)
    rew = {lab: reward(lab, args.seeds) for lab in args.settings}
    read = {}
    for lab in args.settings:
        rises = [v["rise"] for v in rew[lab].values()]
        col = collapsed(L, lab, args.seeds)
        up = float(np.mean(rises)) >= RISE and min(rises) >= RISE_EACH
        pos = bool(h[lab]["reject"] and e[f"L {lab}"]["point"] > 0)
        ins = bool(e[f"L {lab}"]["club_t"]["ci90"][1] < BOUND)
        if len(col) >= 2 or (len(args.seeds) == 1 and col):
            read[lab] = "4 collapse: excluded"
        elif not up:
            read[lab] = "1b unlock with no measured rise in reward" if pos else "3 reward flat"
        elif pos:
            read[lab] = "1 reward rises, unlock"
        elif ins:
            read[lab] = "2 reward rises, no unlock"
        else:
            read[lab] = "5 reward rises, too wide"
    readable = [lab for lab in args.settings if not read[lab].startswith("4")]
    first = lambda *k: [lab for lab in readable if read[lab].split()[0] in k]
    overall = ("stronger RL unlocks" if first("1", "1b") else "real difference: no unlock" if first("2") else "too wide" if first("5")
               else "no evidence either way" if first("3") else "both settings excluded")
    out = {"seeds": args.seeds, "bound": BOUND, "reading": read, "overall": overall, "holm": h, "tests": e, "levels": L, "reward": rew,
           "below_bound_90": {k: bool(v["club_t"]["ci90"][1] < BOUND) for k, v in e.items()},
           "pigeonhole_below_bound_90": {k: bool(v["club"]["ci90"][1] < BOUND) for k, v in e.items()}}
    if len(args.seeds) == 1:
        out["note"] = "one seed: the seed term is missing, so these intervals are too narrow and decide nothing"
    (args.out or HERE / ("r23_s_first_seed.json" if len(args.seeds) == 1 else "r23_s.json")).write_text(json.dumps(out, indent=1, sort_keys=True, default=str))
    print(overall, read, {k: (round(v["point"], 1), round(v["club_t"]["se"], 2), [round(float(x), 1) for x in v["club_t"]["ci90"]], [round(float(x), 1) for x in v["club"]["ci90"]]) for k, v in e.items()})


if __name__ == "__main__":
    main()
