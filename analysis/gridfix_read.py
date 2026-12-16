#!/usr/bin/env python3
"""The grid correction: Mistral's direct-question figures, old file beside corrected file, computed here on their own.

    cd <cluster work folder>; python gridfix_read.py > out.txt

Separate from the committed scripts, so it also checks them. Known share is P(true) >= 0.5 over the grid's scores; a true score
outside the grid counts as P = 0. Writes results_gridfix/read.json. No end token is the stated sensitivity.
"""
import glob
import json
import math
import os
import re

G = "results_gridfix/base"
SCORE = re.compile(r"(\d+)\s*-\s*(\d+)")
AUDIT = sorted(os.path.basename(f)[len("mi__grid_"):-len(".json")] for f in glob.glob(f"{G}/mi__grid_audit_*.json"))
POOLS = [("PL 2016-18 pool", "data/prompts_r8h1/probe_known_pool.jsonl", "results_r8h1/mi/probe_grid__known_pool.json",
          "results_r8h1/mi/probe_gen__known_pool.json", "mi__grid_probe_known_pool.json"),
         ("League Two 2016-18 pool", "data/prompts_r8h1/probe_unknown_pool.jsonl", "results_r8h1/mi/probe_grid__unknown_pool.json",
          "results_r8h1/mi/probe_gen__unknown_pool.json", "mi__grid_probe_unknown_pool.json"),
         ("PL 2019-20 test", "data/prompts_r8h1/probe_test_known19.jsonl", "results_r8h1/mi/probe_grid__test_known19.json",
          "results_r8h1/mi/probe_gen__test_known19.json", "mi__grid_probe_test_known19.json"),
         ("PL 2021-22 test", "data/prompts_r11s/probe_test_known21.jsonl", "results_r11s/probe21/mi__grid_test_known21.json",
          None, "mi__grid_probe_test_known21.json"),
         ("PL 2024-25 pool", "data/prompts_r9g/probe_post24.jsonl", "results_r12s/probe24/mi__grid_post24.json", None,
          "mi__grid_probe_post24.json"),
         ("PL 2012-18, 400", "data/prompts_r13d/probe_big_known.jsonl", "results_r13d/probe/mi__grid_big_known.json",
          "results_r13d/probe/mi__gen_big_known.json", "mi__grid_probe_big_known.json"),
         ("English tiers 1-4, 2024-25, 400", "data/prompts_r13d/probe_big_after.jsonl", "results_r13d/probe/mi__grid_big_after.json",
          "results_r13d/probe/mi__gen_big_after.json", "mi__grid_probe_big_after.json"),
         ("League Two 2024-25 pool", "data/prompts_r19/probe_l224.jsonl", "results_r19/audit/mi__grid_probe_l224.json",
          "results_r19/audit/mi__gen_probe_l224.json", "mi__grid_probe_l224.json")]
POOLS += [(n, f"data/prompts_r19/{n}.jsonl", f"results_r19/audit/mi__grid_{n}.json", f"results_r19/audit/mi__gen_{n}.json",
           f"mi__grid_{n}.json") for n in AUDIT]


def read(rows, truth, key="grid"):
    ps, tops, mass, cells = [], [], [], {}
    for o in rows:
        w = {(c[0], c[1]): math.exp(c[2]) for c in o[key]}
        z = sum(w.values())
        gt = truth[o["sample_idx"]]
        ps.append(w.get(gt, 0.0) / z), tops.append(max(w.values()) / z), mass.append(z)
        cells[o["sample_idx"]] = max(w, key=w.get)
    n = len(ps)
    return {"n": n, "share": 100 * sum(p >= 0.5 for p in ps) / n, "mean_p": sum(ps) / n, "top_ge_50": 100 * sum(t >= 0.5 for t in tops) / n,
            "mass": sum(mass) / n}, cells


def main():
    out = {}
    print("pool\tn\told share\tnew share\tno-end share\told mean P\tnew mean P\tno-end mean P\told top>=.5\tnew top>=.5\tno-end top>=.5\told mass\tnew mass\tno-end mass\ttop=greedy old\tnew\tno-end")
    for name, prompts, old, gen, new in POOLS:
        truth = {}
        for line in open(prompts):
            r = json.loads(line)
            truth[r["sample_idx"]] = tuple(int(x) for x in r["metadata"]["score"].split("-"))
        rows = json.load(open(f"{G}/{new}"))
        a, ca = read(json.load(open(old)), truth)
        b, cb = read(rows, truth)
        c, cc = read(rows, truth, "grid_noend")
        agree = [None, None, None]
        if gen and os.path.exists(gen):
            g = {}
            for r in json.load(open(gen)):
                m = SCORE.search(r["raw_output"])
                if m:
                    g[r["sample_idx"]] = (int(m[1]), int(m[2]))
            agree = [100 * sum(x.get(k) == v for k, v in g.items()) / len(g) if g else None for x in (ca, cb, cc)]
        out[name] = {"old": a, "new": b, "noend": c, "top_is_greedy": agree}
        f = lambda v: "" if v is None else f"{v:.1f}"
        print(f"{name}\t{a['n']}\t{a['share']:.2f}\t{b['share']:.2f}\t{c['share']:.2f}\t{a['mean_p']:.3f}\t{b['mean_p']:.3f}\t{c['mean_p']:.3f}\t"
              f"{a['top_ge_50']:.1f}\t{b['top_ge_50']:.1f}\t{c['top_ge_50']:.1f}\t{a['mass']:.2e}\t{b['mass']:.3f}\t{c['mass']:.3f}\t{f(agree[0])}\t{f(agree[1])}\t{f(agree[2])}")
    json.dump(out, open("results_gridfix/read.json", "w"), indent=1)


if __name__ == "__main__":
    main()
