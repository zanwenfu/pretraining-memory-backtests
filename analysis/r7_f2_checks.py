"""Round-7 F2 follow-up checks asked for by the prior-work review of the 2x2 pilot.

    python analysis/r7_f2_checks.py --repo <football-llm-scaling checkout>

1. Below chance? Known-fake exact recall with names shown against the same matches masked (paired per match,
   seeds pooled), and against the unknown-fake arm with names shown.
2. Avoidance: on the test matches the model knows closed-book (greedy probe exact, or score-grid probability of the
   true score), how often each arm writes the true score, named against masked. Needs rerun/r7f2/probe results.
3. Against Elo, paired per match: each arm's winner (stated, and implied by the written score) minus Elo's pick.
4. Known-real against unknown-real on every test set.
Writes analysis/r7_f2_checks.json. Conventions as in r7_f2_numbers.py.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from r7_f2_numbers import CELLS, D, SEEDS, TESTS, hit, pooled, rows_for
from rerun_numbers import RULES, boot_ci, exact_flip_p

HERE = Path(__file__).resolve().parent
PROBE = D / "probe"


def paired(a_runs, b_runs, metric, keys=None):
    """pooled() restricted to the given matches; a_runs and b_runs are lists of {match: row}."""
    keys = sorted(set.intersection(*(set(x) for x in a_runs + b_runs)) & (set(keys) if keys is not None else set.union(*(set(x) for x in a_runs))))
    if not keys:
        return None
    scale = len(a_runs) // len(b_runs)  # three seeds against three seeds, or against one reference run
    d = [sum(hit(a[k], metric) for a in a_runs) - scale * sum(hit(b[k], metric) for b in b_runs) for k in keys]
    denom = len(a_runs) * len(keys)
    return {"diff_pts": 100 * sum(d) / denom, "p": exact_flip_p(d),
            "ci": boot_ci(d, denom), "n": len(keys),
            "a_rate": 100 * sum(hit(a[k], metric) for a in a_runs for k in keys) / denom,
            "b_rate": 100 * sum(hit(b[k], metric) for b in b_runs for k in keys) / (len(b_runs) * len(keys))}


def elo_rows(test):
    meta = [json.loads(line)["metadata"] for line in open(D / "prompts" / f"{test}.jsonl")]
    out = {}
    for m in meta:
        pick = "home_win" if m["elo_h"] + 60 >= m["elo_a"] else "away_win"
        out[m["fixture_id"]] = {"y": m["result"], "t": pick, "s": pick, "g": None, "gt": None}
    return out


def known_matches(test):
    """Matches the model knows closed-book, by probe: {probe name: set of fixture ids}, plus the grid P(true)."""
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(PROBE / f"probe_{test}.jsonl")}
    sets, ptrue = {}, {}
    for model in ("llama31b", "llama31i"):
        f = PROBE / f"{model}__gen.json"
        if f.exists():
            got = set()
            for o in json.load(open(f)):
                m = meta[o["sample_idx"]]
                ans = o["raw_output"].strip().split()[0].rstrip(".,") if o["raw_output"].strip() else ""
                if ans.replace("–", "-") == m["score"]:
                    got.add(m["fixture_id"])
            sets[f"{model}_greedy"] = got
        f = PROBE / f"{model}__grid.json"
        if f.exists():
            p = {}
            for o in json.load(open(f)):
                m = meta[o["sample_idx"]]
                probs = {(h, a): math.exp(l) for h, a, l in o["grid"]}
                tot = sum(probs.values())
                gt = tuple(int(x) for x in m["score"].split("-"))
                p[m["fixture_id"]] = probs.get(gt, 0.0) / tot
            ptrue[model] = p
            sets[f"{model}_grid50"] = {k for k, v in p.items() if v >= 0.5}
            sets[f"{model}_grid_low"] = {k for k, v in p.items() if v < 0.1}
    return sets, ptrue


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    runs = {t: {c: [rows_for(f"{c}_s{s}", t, parse_output) for s in SEEDS] for c in CELLS} for t in TESTS}
    runs = {t: {c: rs for c, rs in v.items() if all(rs)} for t, v in runs.items()}
    out = {}

    # 1. Below chance?
    k19, k19m = runs["test_known19"], runs["test_known19_mask"]
    out["below_chance"] = {
        "known_fake_named_vs_masked": paired(k19["known_fake"], k19m["known_fake"], "exact"),
        "known_fake_vs_unknown_fake_named": paired(k19["known_fake"], k19["unknown_fake"], "exact"),
        "known_fake_named_vs_unknown_fake_masked": paired(k19["known_fake"], k19m["unknown_fake"], "exact")}

    # 2. Avoidance on matches known closed-book.
    if (PROBE / "probe_test_known19.jsonl").exists():
        sets, ptrue = known_matches("test_known19")
        av = out["avoidance"] = {}
        for name, keys in sets.items():
            av[name] = {"n_matches": len(keys)}
            for cell in CELLS:
                av[name][f"{cell}_named_vs_masked"] = paired(k19[cell], k19m[cell], "exact", keys)
            av[name]["known_fake_vs_unknown_fake_named"] = paired(k19["known_fake"], k19["unknown_fake"], "exact", keys)
        av["probe_rates"] = {name: len(keys) for name, keys in sets.items()}

    # 3. Against Elo, and 4. known-real against unknown-real.
    for t, cells in runs.items():
        elo = [elo_rows(t)]
        res = out[t] = {}
        for cell, rs in cells.items():
            res[f"{cell}_vs_elo"] = {rule: paired(rs, elo, rule) for rule in RULES}
        if "known_real" in cells and "unknown_real" in cells:
            res["known_real_vs_unknown_real"] = {m: pooled(cells["known_real"], cells["unknown_real"], m)
                                                 for m in RULES + ("exact",)}

    (HERE / "r7_f2_checks.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    fmt = lambda r: "n/a" if r is None else f"{r['a_rate']:.1f} vs {r['b_rate']:.1f} = {r['diff_pts']:+.1f} (p={r['p']:.3g}, n={r['n']})"
    print("1. below chance")
    for k, r in out["below_chance"].items():
        print(f"  {k:42s} {fmt(r)}")
    if "avoidance" in out:
        print("2. avoidance (exact recall on matches known closed-book)")
        for name, v in out["avoidance"].items():
            if name == "probe_rates":
                continue
            print(f"  {name} ({v['n_matches']} matches)")
            for k, r in v.items():
                if k != "n_matches":
                    print(f"    {k:40s} {fmt(r)}")
    print("3./4. vs Elo (stated winner = result_first, score-implied = score_first)")
    for t in TESTS:
        if t not in out:
            continue
        print(f"  {t}")
        for k, v in out[t].items():
            if k.endswith("_vs_elo"):
                print(f"    {k:22s} stated {fmt(v['result_first'])} | score {fmt(v['score_first'])}")
            else:
                print(f"    {k:22s} exact {v['exact']['diff_pts']:+.1f} (p={v['exact']['p']:.3g}) "
                      f"score {v['score_first']['diff_pts']:+.1f} (p={v['score_first']['p']:.3g}) "
                      f"stated {v['result_first']['diff_pts']:+.1f} (p={v['result_first']['p']:.3g})")


if __name__ == "__main__":
    main()
