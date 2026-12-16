"""Tests the reviewers asked for on top of rerun_numbers.py: how large a lead the off-memory test sets
still allow, and whether the fine-tuning-minus-ICL gap really changes between test sets.

    python analysis/extra_tests.py --repo <football-llm-scaling checkout>

For each base model, the 192-match adapters (three seeds, pooled per match as in rerun_numbers.py)
are compared with the same model's ICL (main draw). Writes analysis/extra_tests.json.

- Bounds: 90% and 95% bootstrap intervals of the pooled gap on each test set. The 90% bound is a
  two-one-sided-tests reading: a lead (or deficit) beyond it is ruled out at the 5% level.
- 2022 named vs 2026 named: different matches, so a two-sample permutation test on the per-match
  pooled gaps, with a bootstrap interval for the difference (resampling within each set).
- 2022 named vs 2022 identity-masked: the same 64 matches, so an exact sign-flip test on the
  per-match difference of the two gaps.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

from rerun_numbers import RR, RULES, SEEDS, SETS, correct, exact_flip_p, load_rows

HERE = Path(__file__).resolve().parent
MODELS = {"": "Llama-3.1-8B", "mistral_": "Mistral-7B", "qwen14_": "Qwen2.5-14B", "qwen_": "Qwen2.5-7B"}
CELLS = (("eval", False), ("fullmask", True), ("eval2026", False), ("fullmask2026", True))


def pooled(model, suffix, anon, parse_output):
    """Per-match gap, summed over the three seeds, for each rule and the swing."""
    icl = {r["match"]: r for r in load_rows(RR / "results" / f"{model}icl__{suffix}.json", SETS[suffix][0], parse_output)
           if r["anon"] == anon}
    per = {rule: Counter() for rule in RULES}
    for s in SEEDS:
        for r in load_rows(RR / "results" / f"{model}std_n192_s{s}__{suffix}.json", SETS[suffix][0], parse_output):
            if r["anon"] == anon and r["match"] in icl:
                for rule in RULES:
                    per[rule][r["match"]] += int(correct(r, rule)) - int(correct(icl[r["match"]], rule))
    per["swing"] = Counter({m: per["score_first"][m] - per["result_first"][m] for m in icl})
    return {rule: {m: per[rule][m] for m in icl} for rule in per}


def pts(d):
    return 100 * sum(d) / (len(SEEDS) * len(d))


def boot(d, b=10_000, seed=0):
    rng = random.Random(seed)
    k = len(d)
    means = sorted(pts([d[rng.randrange(k)] for _ in range(k)]) for _ in range(b))
    q = lambda x: means[min(b - 1, int(x * b))]
    return {"ci95": [q(0.025), q(0.975)], "ci90": [q(0.05), q(0.95)]}


def two_sample(a, b, n=20_000, seed=0):
    rng = random.Random(seed)
    obs = pts(a) - pts(b)
    pool = a + b
    hits = 0
    for _ in range(n):
        rng.shuffle(pool)
        hits += abs(pts(pool[:len(a)]) - pts(pool[len(a):])) >= abs(obs) - 1e-9
    diffs = sorted(pts([a[rng.randrange(len(a))] for _ in a]) - pts([b[rng.randrange(len(b))] for _ in b])
                   for _ in range(10_000))
    return {"diff_pts": obs, "p": (hits + 1) / (n + 1), "ci95": [diffs[250], diffs[9749]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    out = {}
    for model, name in MODELS.items():
        g = {cell: pooled(model, *cell, parse_output) for cell in CELLS}
        res = out[name] = {}
        for (suffix, anon), per in g.items():
            for rule, d in per.items():
                v = list(d.values())
                res[f"{suffix}.{rule}"] = {"gap_pts": pts(v), "p": exact_flip_p(v), **boot(v)}
        for rule in RULES + ("swing",):
            a, b = g[("eval", False)][rule], g[("eval2026", False)][rule]
            res[f"named2022_vs_named2026.{rule}"] = two_sample(list(a.values()), list(b.values()))
            m = g[("fullmask", True)][rule]
            d = [a[k] - m[k] for k in a if k in m]
            res[f"named2022_vs_masked2022.{rule}"] = {"diff_pts": pts(d), "p": exact_flip_p(d), **boot(d)}
    (HERE / "extra_tests.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for name, res in out.items():
        print(name)
        for rule in ("score_first", "result_first", "coherent", "swing"):
            r = res[f"eval2026.{rule}"]
            c = res[f"named2022_vs_named2026.{rule}"]
            k = res[f"named2022_vs_masked2022.{rule}"]
            print(f"  {rule:12s} 2026 gap {r['gap_pts']:+6.1f} (90% {r['ci90'][0]:+.1f} to {r['ci90'][1]:+.1f})"
                  f" | 2022-2026 change {c['diff_pts']:+6.1f} p={c['p']:.4f}"
                  f" | named-masked 2022 change {k['diff_pts']:+6.1f} p={k['p']:.4f}")


if __name__ == "__main__":
    main()
