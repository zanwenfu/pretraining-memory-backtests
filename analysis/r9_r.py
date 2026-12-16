"""Round-9 R: the 2x2 trained with GRPO instead of supervised fine-tuning.

    python analysis/r9_r.py --repo <football-llm-scaling checkout>

Reads rerun/r9r/results/*.json (copied from the cluster's results_r9r). The R test prompts are the round-7 ones
with one format line added to the system message, in the same order, so the metadata comes from rerun/r7f2/prompts.
Same estimands as r7_f2_numbers.py and r7_f2_checks.py: exact recall, twins pooled per match over seeds (exact
sign-flip test), the interaction, winner accuracy paired against Elo, the untrained model ("base", instructed) as the
RL starting point, and the share of the most common answer per cell (collapse check). Because the untrained model
often writes the winner's goals first, every exact-recall estimand is also given orientation-free ("either": the
written score is the real one or its mirror). Writes analysis/r9_r.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from r7_f2_checks import elo_rows, paired
from r7_f2_numbers import TESTS, hit, pooled
from rerun_numbers import RR, RULES, exact_flip_p, load_rows, summary

HERE = Path(__file__).resolve().parent
D = RR / "r9r" / "results"
CELLS = ("known_real", "known_fake", "unknown_real", "unknown_fake")
EXTRA = ("known_result", "unknown_result")
SEEDS = (42, 43, 44)
SFT = HERE / "r7_f2_numbers.json"


def rows_for(tag, test, parse_output):
    f = D / f"{tag}__{test}.json"
    return {r["match"]: r for r in load_rows(f, f"r7f2/prompts/{test}.jsonl", parse_output)} if f.exists() else None


def either(r):
    return int(r["g"] is not None and (r["g"] == r["gt"] or (r["g"][1], r["g"][0]) == r["gt"]))


def pooled_either(a_runs, b_runs):
    """Per-match sum over seeds of a minus (scaled) b, orientation-free exact recall; sign-flip test."""
    keys = sorted(set.intersection(*(set(x) for x in a_runs + b_runs)))
    scale = len(a_runs) // len(b_runs)
    d = [sum(either(a[k]) for a in a_runs) - scale * sum(either(b[k]) for b in b_runs) for k in keys]
    return {"diff_pts": 100 * sum(d) / (len(a_runs) * len(keys)), "p": exact_flip_p(d), "n": len(keys)}


def top_share(rows):
    c = Counter((r["t"], r["g"]) for r in rows.values())
    (ans, k), = c.most_common(1)
    return {"answer": f"{ans[0]} {ans[1]}", "share": k / len(rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    sft = json.loads(SFT.read_text()) if SFT.exists() else {}
    out = {}
    for test in TESTS:
        res = out[test] = {}
        base = rows_for("base", test, parse_output)
        if base:
            res["base"] = dict(summary(list(base.values())), top=top_share(base),
                               either=sum(either(r) for r in base.values()) / len(base))
        runs = {}
        for cell in CELLS + EXTRA:
            rs = [r for r in (rows_for(f"{cell}_s{s}", test, parse_output) for s in SEEDS) if r]
            if not rs:
                continue
            runs[cell] = rs
            sums = [summary(list(r.values())) for r in rs]
            res[cell] = {"seeds": len(rs), "per_seed": sums,
                         "mean": {m: sum(s[m]["rate"] for s in sums) / len(sums) for m in RULES + ("exact",)},
                         "disagree_rate": sum(s["disagree"]["n"] for s in sums) / sum(s["n"] for s in sums),
                         "top": [top_share(r) for r in rs],
                         "vs_elo": {m: paired(rs, [elo_rows(test)], m) for m in ("score_first", "result_first")}}
            res[cell]["either_mean"] = sum(either(r) for x in rs for r in x.values()) / sum(len(x) for x in rs)
            if base:
                res[cell]["vs_base"] = {m: paired(rs, [base], m) for m in ("exact", "score_first")}
                res[cell]["vs_base"]["either"] = pooled_either(rs, [base])
            if cell in sft.get(test, {}):
                res[cell]["sft_mean_exact"] = sft[test][cell]["mean"]["exact"]
        for pool in ("known", "unknown"):
            a, b = runs.get(f"{pool}_real"), runs.get(f"{pool}_fake")
            if a and b and len(a) == len(b):
                res[f"twin_{pool}"] = {m: pooled(a, b, m) for m in RULES + ("exact",)}
                res[f"twin_{pool}"]["either"] = pooled_either(a, b)
        a, b = runs.get("known_result"), runs.get("unknown_result")
        if a and b and len(a) == len(b):
            res["result_known_vs_unknown"] = {m: pooled(a, b, m) for m in RULES + ("exact",)}
            res["result_known_vs_unknown"]["either"] = pooled_either(a, b)
        if all(k in runs for k in CELLS) and len({len(runs[k]) for k in CELLS}) == 1:
            keys = sorted(set.intersection(*(set(r) for k in CELLS for r in runs[k])))
            d = [sum(hit(r[m], "exact") for r in runs["known_real"]) - sum(hit(r[m], "exact") for r in runs["known_fake"])
                 - sum(hit(r[m], "exact") for r in runs["unknown_real"]) + sum(hit(r[m], "exact") for r in runs["unknown_fake"])
                 for m in keys]
            res["interaction_exact"] = {"diff_pts": 100 * sum(d) / (len(runs["known_real"]) * len(keys)), "p": exact_flip_p(d),
                                        "n": len(keys)}
            e = [sum(either(r[m]) for r in runs["known_real"]) - sum(either(r[m]) for r in runs["known_fake"])
                 - sum(either(r[m]) for r in runs["unknown_real"]) + sum(either(r[m]) for r in runs["unknown_fake"])
                 for m in keys]
            res["interaction_either"] = {"diff_pts": 100 * sum(e) / (len(runs["known_real"]) * len(keys)), "p": exact_flip_p(e),
                                         "n": len(keys)}
    (HERE / "r9_r.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for test, res in out.items():
        if not res:
            continue
        print(test)
        if "base" in res:
            b = res["base"]
            print(f"  base          ex {100 * b['exact']['rate']:5.1f} either {100 * b['either']:5.1f} sf {100 * b['score_first']['rate']:5.1f} "
                  f"unparsed-or-top {b['top']['answer']} {100 * b['top']['share']:.0f}%")
        for cell in CELLS + EXTRA:
            if cell in res:
                c = res[cell]
                sft_ex = f" (SFT {100 * c['sft_mean_exact']:.1f})" if "sft_mean_exact" in c else ""
                vb = c.get("vs_base", {})
                vbs = (f" | vs base ex {vb['exact']['diff_pts']:+.1f} (p={vb['exact']['p']:.3g}) either {vb['either']['diff_pts']:+.1f} "
                       f"(p={vb['either']['p']:.3g})") if vb else ""
                print(f"  {cell:13s} ex {100 * c['mean']['exact']:5.1f}{sft_ex} either {100 * c['either_mean']:5.1f} sf {100 * c['mean']['score_first']:5.1f} "
                      f"rf {100 * c['mean']['result_first']:5.1f} dis {100 * c['disagree_rate']:.0f}% seeds {c['seeds']} "
                      f"top {max(t['share'] for t in c['top']) * 100:.0f}% | vs Elo sf {c['vs_elo']['score_first']['diff_pts']:+.1f}{vbs}")
        for k in ("twin_known", "twin_unknown"):
            if k in res:
                t = res[k]
                print(f"  {k:13s} ex {t['exact']['diff_pts']:+.1f} (p={t['exact']['p']:.3g}) sf {t['score_first']['diff_pts']:+.1f} "
                      f"(p={t['score_first']['p']:.3g}) either {t['either']['diff_pts']:+.1f} (p={t['either']['p']:.3g})")
        if "result_known_vs_unknown" in res:
            t = res["result_known_vs_unknown"]
            print(f"  result known-unknown ex {t['exact']['diff_pts']:+.1f} (p={t['exact']['p']:.3g}) "
                  f"either {t['either']['diff_pts']:+.1f} (p={t['either']['p']:.3g}) sf {t['score_first']['diff_pts']:+.1f}")
        if "interaction_exact" in res:
            i = res["interaction_exact"]
            j = res["interaction_either"]
            print(f"  interaction   ex {i['diff_pts']:+.1f} (p={i['p']:.3g}) either {j['diff_pts']:+.1f} (p={j['p']:.3g})")


if __name__ == "__main__":
    main()
