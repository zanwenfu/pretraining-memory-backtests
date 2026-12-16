"""Round-9 G, follow-ups from the second independent review (notes/review_independent_oct26_acl.md).

    python analysis/r9_g2.py --repo <football-llm-scaling checkout>

1. RPS of the round-7 Llama-3.1-8B arms on EPL 2019-20 and 2025-26 with all three seeds. The score-implied (and stated)
   outcome probabilities come from the adapter answer grids (rerun/code/r9g_grid.py). The per-match RPS is averaged
   over seeds, and the arms are compared with the betting market (closing average odds, analysis/bookmaker_baseline.py;
   odds files local only) and with climatology. Intervals are 95% bootstraps over matches; p comes from a random
   sign-flip test (20,000 draws) on the per-match differences.
2. The avoidance check at 70B: on the EPL 2019-20 test matches the base 70B recalls closed-book, does the known-fake model
   write the true score less often with names shown than masked? (Pooled seeds, exact sign-flip test, as in
   r7_f2_checks.py.)
3. Decomposition against a "no extra knowledge" reference, with exact recall on EPL 2019-20 named:
   - real adds = known_real - unknown_real;
   - fake removes = known_fake - unknown_fake;
   - both also against 5-shot ICL;
   - for Llama-3.1-8B (round 7), Mistral-7B (round 8 H1) and Llama-3.1-70B (round 8 H3).
   At 70B the League Two pool is known to the model, so G's post-cutoff EPL 2024-25 arms are also used as the
   reference.
Writes analysis/r9_g2.json.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import r9_g
from r9_g import G, ORDER, RR, diff, grid_scores, hit, load, res_of, runs
from rerun_numbers import exact_flip_p

HERE = Path(__file__).resolve().parent
SEEDS = (42, 43, 44)
ARMS = ("known_real", "known_fake", "unknown_real", "unknown_fake")


def rps3(p, y):
    """p = (pH, pD, pA)."""
    cp = co = s = 0.0
    for k, o in enumerate(ORDER[:2]):
        cp += p[k]; co += 1.0 if y == o else 0.0
        s += (cp - co) ** 2
    return s / 2


def paired_cont(d, b=20_000, seed=0):
    """Mean of per-match differences, 95% bootstrap interval, random sign-flip p."""
    rng = random.Random(seed)
    k, m = len(d), sum(d) / len(d)
    bs = sorted(sum(d[rng.randrange(k)] for _ in range(k)) / k for _ in range(5000))
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= abs(sum(d)) - 1e-12 for _ in range(b))
    return {"diff": m, "ci95": [bs[125], bs[4874]], "p": (hits + 1) / (b + 1), "n": k}


def rps_block():
    from bookmaker_baseline import market
    clim = r9_g.climatology()
    out = {}
    for t in ("test_known19", "test_known25"):
        mk = market(t)
        ys = {k: v[2] for k, v in mk.items()}
        mrps = {k: rps3(v[1], v[2]) for k, v in mk.items()}
        crps = {k: rps3(tuple(clim[o] for o in ORDER), y) for k, y in ys.items()}
        res = out[t] = {"n": len(mk), "market_rps": sum(mrps.values()) / len(mrps), "climatology_rps": sum(crps.values()) / len(crps)}
        for arm in ARMS:
            per_seed = []
            for s in SEEDS:
                f = G / "results" / "grid" / f"grid_{arm}_s{s}__{t}.json"
                if f.exists():
                    per_seed.append(grid_scores(f, t))
            if len(per_seed) < len(SEEDS):
                res[arm] = {"seeds_found": len(per_seed)}
                continue
            keys = sorted(set.intersection(*(set(x) for x in per_seed)) & set(mrps))
            a = {}
            for kind in ("implied", "stated"):
                pm = {k: sum(ps[k][kind] for ps in per_seed) / len(per_seed) for k in keys}
                a[kind] = {"rps": sum(pm.values()) / len(pm),
                           "per_seed": [sum(ps[k][kind] for k in keys) / len(keys) for ps in per_seed],
                           "minus_market": paired_cont([pm[k] - mrps[k] for k in keys]),
                           "minus_climatology": paired_cont([pm[k] - crps[k] for k in keys])}
            a["coherent"] = sum(ps[k]["coherent"] for ps in per_seed for k in keys) / (len(per_seed) * len(keys))
            res[arm] = a
        if all(isinstance(res.get(x), dict) and "implied" in res[x] for x in ARMS):
            kr = {k: sum(r9_g_grid(t, "known_real", s)[k]["implied"] for s in SEEDS) / 3 for k in mrps}
            for arm in ARMS[1:]:
                ot = {k: sum(r9_g_grid(t, arm, s)[k]["implied"] for s in SEEDS) / 3 for k in mrps}
                res[f"known_real_minus_{arm}_implied"] = paired_cont([kr[k] - ot[k] for k in mrps])
    return out


_GRID = {}


def r9_g_grid(t, arm, s):
    key = (t, arm, s)
    if key not in _GRID:
        _GRID[key] = grid_scores(G / "results" / "grid" / f"grid_{arm}_s{s}__{t}.json", t)
    return _GRID[key]


def recalled_70b():
    """Fixture ids of EPL 2019-20 test matches the base 70B recalls closed-book: greedy exact, and grid P(true) >= 0.5."""
    H = RR / "r8h3"
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(H / "prompts" / "probe_test_known19.jsonl")}
    greedy = set()
    for o in json.load(open(H / "results" / "probe" / "llama70b__gen_test_known19.json")):
        ans = o["raw_output"].strip().split()[0].rstrip(".,") if o["raw_output"].strip() else ""
        if ans == meta[o["sample_idx"]]["score"]:
            greedy.add(meta[o["sample_idx"]]["fixture_id"])
    grid = set()
    for o in json.load(open(H / "results" / "probe" / "llama70b__grid_test_known19.json")):
        m = meta[o["sample_idx"]]
        probs = {(h, a): math.exp(l) for h, a, l in o["grid"]}
        gt = tuple(int(x) for x in m["score"].split("-"))
        if probs.get(gt, 0.0) / sum(probs.values()) >= 0.5:
            grid.add(m["fixture_id"])
    return {"greedy": greedy, "grid50": grid}


def exact_paired(a_runs, b_runs, keys=None):
    """Pooled per-match difference in exact recall, exact sign-flip p (b may be one reference run)."""
    common = set.intersection(*(set(x) for x in a_runs + b_runs))
    keys = sorted(common & set(keys)) if keys is not None else sorted(common)
    scale = len(a_runs) // len(b_runs)
    d = [sum(hit(a[k], "exact") for a in a_runs) - scale * sum(hit(b[k], "exact") for b in b_runs) for k in keys]
    denom = len(a_runs) * len(keys)
    return {"a": 100 * sum(hit(a[k], "exact") for a in a_runs for k in keys) / denom,
            "b": 100 * sum(hit(b[k], "exact") for b in b_runs for k in keys) / (len(b_runs) * len(keys)),
            "diff_pts": 100 * sum(d) / denom, "p": exact_flip_p(d), "n": len(keys)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r9_g.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {"rps": rps_block()}

    # 2. Avoidance at 70B.
    H3, RG = RR / "r8h3/results", G / "results"
    rec = recalled_70b()
    av = out["avoidance_70b"] = {k: {"n_matches": len(v)} for k, v in rec.items()}
    t, tm = "test_known19", "test_known19_mask"
    arms70 = {c: (H3, c) for c in ARMS}
    arms70.update({"post24_real": (RG / "l70i", "post24_real"), "post24_fake": (RG / "l70i", "post24_fake")})
    for name, keys in rec.items():
        for c, (d, cell) in arms70.items():
            named, masked = runs(d, cell, t), runs(d, cell, tm)
            if named and masked:
                av[name][f"{c}: named vs masked"] = exact_paired(named, masked, keys)
        kf, uf = runs(H3, "known_fake", t), runs(RG / "l70i", "post24_fake", t)
        av[name]["known_fake vs post24_fake, named"] = exact_paired(kf, uf, keys)

    # 3. Decomposition.
    dec = out["decomposition"] = {}
    R7, H1 = RR / "r7f2/results", RR / "r8h1/results"
    models = {
        "Llama-3.1-8B": {"arms": {c: runs(R7, c, t) for c in ARMS}, "icl": load(R7 / f"icl__{t}.json", f"r7f2/prompts/{t}.jsonl"),
                         "post24": {c: runs(RG / "l31i", f"post24_{c.split('_')[1]}", t) for c in ("unknown_real", "unknown_fake")}},
        "Mistral-7B": {"arms": {c: runs(H1 / "mi", c, t) for c in ARMS}, "icl": load(H1 / "mi" / f"icl__{t}.json", f"r7f2/prompts/{t}.jsonl")},
        "Llama-3.1-70B": {"arms": {c: runs(H3, c, t) for c in ARMS}, "icl": load(H3 / f"icl__{t}.json", f"r7f2/prompts/{t}.jsonl"),
                          "post24": {c: runs(RG / "l70i", f"post24_{c.split('_')[1]}", t) for c in ("unknown_real", "unknown_fake")}},
    }
    for name, v in models.items():
        a = v["arms"]
        if not all(a.values()):
            dec[name] = "missing runs"
            continue
        r = dec[name] = {
            "exact": {c: 100 * sum(hit(x, "exact") for run in a[c] for x in run.values()) / sum(len(run) for run in a[c]) for c in ARMS},
            "real adds (known_real - unknown_real)": exact_paired(a["known_real"], a["unknown_real"]),
            "fake removes (known_fake - unknown_fake)": exact_paired(a["known_fake"], a["unknown_fake"]),
        }
        if v["icl"]:
            r["exact"]["icl"] = 100 * sum(hit(x, "exact") for x in v["icl"].values()) / len(v["icl"])
            r["known_real - icl"] = exact_paired(a["known_real"], [v["icl"]])
            r["known_fake - icl"] = exact_paired(a["known_fake"], [v["icl"]])
            r["unknown_real - icl"] = exact_paired(a["unknown_real"], [v["icl"]])
        if v.get("post24") and all(v["post24"].values()):
            p = v["post24"]
            r["exact"]["post24_real"] = 100 * sum(hit(x, "exact") for run in p["unknown_real"] for x in run.values()) / sum(len(run) for run in p["unknown_real"])
            r["exact"]["post24_fake"] = 100 * sum(hit(x, "exact") for run in p["unknown_fake"] for x in run.values()) / sum(len(run) for run in p["unknown_fake"])
            r["real adds (known_real - post24_real)"] = exact_paired(a["known_real"], p["unknown_real"])
            r["fake removes (known_fake - post24_fake)"] = exact_paired(a["known_fake"], p["unknown_fake"])

    (HERE / "r9_g2.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    report(out)


def report(out):
    print("== RPS (score-implied; mean over 3 seeds; difference = arm - reference, 95% interval, sign-flip p)")
    for t, v in out["rps"].items():
        print(f"  {t}: n {v['n']}, market {v['market_rps']:.4f}, climatology {v['climatology_rps']:.4f}")
        for arm in ARMS:
            a = v.get(arm, {})
            if "implied" not in a:
                print(f"    {arm}: {a}")
                continue
            for kind in ("implied", "stated"):
                x = a[kind]
                mm, mc = x["minus_market"], x["minus_climatology"]
                print(f"    {arm} {kind}: RPS {x['rps']:.4f} (seeds {', '.join(f'{s:.4f}' for s in x['per_seed'])}); "
                      f"vs market {mm['diff']:+.4f} [{mm['ci95'][0]:+.4f}, {mm['ci95'][1]:+.4f}] p={mm['p']:.3g}; "
                      f"vs climatology {mc['diff']:+.4f} [{mc['ci95'][0]:+.4f}, {mc['ci95'][1]:+.4f}] p={mc['p']:.3g}")
        for k, x in v.items():
            if k.startswith("known_real_minus"):
                print(f"    {k}: {x['diff']:+.4f} [{x['ci95'][0]:+.4f}, {x['ci95'][1]:+.4f}] p={x['p']:.3g}")
    print("== avoidance at 70B (exact recall on recalled test matches, named vs masked)")
    for name, v in out["avoidance_70b"].items():
        print(f"  {name} ({v['n_matches']} matches)")
        for k, x in v.items():
            if k != "n_matches":
                print(f"    {k}: {x['a']:.1f} vs {x['b']:.1f} = {x['diff_pts']:+.1f} (p={x['p']:.3g}, n={x['n']})")
    print("== decomposition (exact recall, EPL 2019-20 named)")
    for name, v in out["decomposition"].items():
        if isinstance(v, str):
            print(f"  {name}: {v}"); continue
        print(f"  {name}: " + ", ".join(f"{k} {x:.1f}" for k, x in v["exact"].items()))
        for k, x in v.items():
            if k != "exact":
                print(f"    {k}: {x['diff_pts']:+.1f} (p={x['p']:.3g}, n={x['n']})")


if __name__ == "__main__":
    main()
