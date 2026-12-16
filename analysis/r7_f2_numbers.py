"""Round-7 F2: the 2x2 league pilot (known/unknown training items x real/fake targets).

    python analysis/r7_f2_numbers.py --repo <football-llm-scaling checkout>

Reads rerun/r7f2/prompts/*.jsonl and rerun/r7f2/results/*.json (copied from the cluster) and writes
analysis/r7_f2_numbers.json. Conventions as in rerun_numbers.py. Exact = the score line is the real
score; constant = the most common real score in the test set. Twin differences pool the three seeds
per match (each match counts once) and use the exact sign-flip test and a bootstrap over matches.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from rerun_numbers import RR, RULES, boot_ci, correct, exact_flip_p, load_rows, summary, wilson

HERE = Path(__file__).resolve().parent
D = RR / "r7f2"
CELLS = ("known_real", "known_fake", "unknown_real", "unknown_fake")
SEEDS = (42, 43, 44)
TESTS = ("test_known19", "test_known19_mask", "test_unknown19", "test_unknown19_mask", "test_known25", "test_known25_mask")


def rows_for(tag, test, parse_output):
    f = D / "results" / f"{tag}__{test}.json"
    return {r["match"]: r for r in load_rows(f, f"r7f2/prompts/{test}.jsonl", parse_output)} if f.exists() else None


def hit(r, metric):
    return int(r["g"] == r["gt"]) if metric == "exact" else int(correct(r, metric))


def pooled(a_runs, b_runs, metric, b_scale=1):
    """Per-match sum over seeds of a minus (b_scale x) b; b_runs may be one reference run repeated."""
    keys = sorted(set.intersection(*(set(x) for x in a_runs + b_runs)))
    d = [sum(hit(a[k], metric) for a in a_runs) - b_scale * sum(hit(b[k], metric) for b in b_runs) for k in keys]
    denom = len(a_runs) * len(keys)
    return {"diff_pts": 100 * sum(d) / denom, "p": exact_flip_p(d), "ci": boot_ci(d, denom), "n": len(keys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    out = {}
    for test in TESTS:
        meta = [json.loads(line)["metadata"] for line in open(D / "prompts" / f"{test}.jsonl")]
        n = len(meta)
        elo = sum((("home_win" if m["elo_h"] + 60 >= m["elo_a"] else "away_win") == m["result"]) for m in meta)
        res = out[test] = {"n": n, "constant_exact": Counter(m["score"] for m in meta).most_common(1)[0][1] / n,
                           "always_home": sum(m["result"] == "home_win" for m in meta) / n, "elo": elo / n,
                           "elo_wilson": wilson(elo, n)}
        icl = rows_for("icl", test, parse_output)
        if icl:
            res["icl"] = summary(list(icl.values()))
        runs = {}
        for cell in CELLS:
            rs = [rows_for(f"{cell}_s{s}", test, parse_output) for s in SEEDS]
            if not all(rs):
                continue
            runs[cell] = rs
            sums = [summary(list(r.values())) for r in rs]
            res[cell] = {"per_seed": sums,
                         "mean": {m: sum(s[m]["rate"] for s in sums) / len(sums) for m in RULES + ("exact",)},
                         "disagree_rate": sum(s["disagree"]["n"] for s in sums) / (len(sums) * n)}
            if icl:
                res[cell]["vs_icl"] = {m: pooled(rs, [icl], m, b_scale=len(SEEDS)) for m in RULES + ("exact",)}
            home = {k: dict(v, t="home_win", s="home_win") for k, v in rs[0].items()}
            res[cell]["vs_home"] = {m: pooled(rs, [home], m, b_scale=len(SEEDS)) for m in RULES}
            by_id = {m["fixture_id"]: m for m in meta}
            pick = lambda m: "home_win" if m["elo_h"] + 60 >= m["elo_a"] else "away_win"
            elo_rows = {k: dict(v, t=pick(by_id[k]), s=pick(by_id[k])) for k, v in rs[0].items()}
            res[cell]["vs_elo"] = {m: pooled(rs, [elo_rows], m, b_scale=len(SEEDS)) for m in ("score_first", "result_first")}
        for pool in ("known", "unknown"):
            if f"{pool}_real" in runs and f"{pool}_fake" in runs:
                res[f"twin_{pool}"] = {m: pooled(runs[f"{pool}_real"], runs[f"{pool}_fake"], m) for m in RULES + ("exact",)}
        if "known_real" in runs and "unknown_real" in runs:
            res["known_vs_unknown_real"] = {m: pooled(runs["known_real"], runs["unknown_real"], m) for m in RULES + ("exact",)}
    (HERE / "r7_f2_numbers.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for test, res in out.items():
        line = [f"{test:20s} n={res['n']} const {100 * res['constant_exact']:.0f}% home {100 * res['always_home']:.0f}% elo {100 * res['elo']:.0f}%"]
        if "icl" in res:
            line.append(f"icl ex {100 * res['icl']['exact']['rate']:.0f} sf {100 * res['icl']['score_first']['rate']:.0f}")
        for cell in CELLS:
            if cell in res:
                m = res[cell]["mean"]
                line.append(f"{cell} ex {100 * m['exact']:.1f} sf {100 * m['score_first']:.1f} rf {100 * m['result_first']:.1f} "
                            f"coh {100 * m['coherent']:.1f} dis {100 * res[cell]['disagree_rate']:.0f}")
        for cell in ("known_real", "known_fake", "unknown_real"):
            v = res.get(cell, {}).get("vs_elo")
            if v:
                line.append(f"{cell} vs Elo sf {v['score_first']['diff_pts']:+.1f} (p={v['score_first']['p']:.3g}) "
                            f"rf {v['result_first']['diff_pts']:+.1f} (p={v['result_first']['p']:.3g})")
        k = res.get("known_vs_unknown_real")
        if k:
            line.append(f"known_real - unknown_real ex {k['exact']['diff_pts']:+.1f} (p={k['exact']['p']:.3g}) "
                        f"sf {k['score_first']['diff_pts']:+.1f} (p={k['score_first']['p']:.3g})")
        for pool in ("known", "unknown"):
            t = res.get(f"twin_{pool}")
            if t:
                line.append(f"twin_{pool} ex {t['exact']['diff_pts']:+.1f} (p={t['exact']['p']:.3g}) sf {t['score_first']['diff_pts']:+.1f} (p={t['score_first']['p']:.3g})")
        print("\n  ".join(line))


if __name__ == "__main__":
    main()
