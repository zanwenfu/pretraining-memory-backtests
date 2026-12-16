"""Round 11, fork Q: the second yes/no 2x2 (design and rule: notes/predictions_r11_Q.md).

    python analysis/r11q.py

Inputs (copied from the cluster): rerun/r11q/results/<model>/<run>__test_{known,unknown,after}.json, the test files
rerun/r11q/prompts/sft/<model>/ and rerun/r11q/prompts/test_after.jsonl, and round 10's plain probe of the
after-cutoff questions (rerun/r10q/results/probe/<model>__fb_market.json) for the placebo subset.
Per model and test: each cell's accuracy and AUC (five seeds averaged) and the base model's. The interaction
(known_real - known_fake) - (unknown_real - unknown_fake) in accuracy, per question with seeds summed: exact two-sided
sign-flip test, bootstrap 95% and 90% intervals; Holm over the primary family on the known test. Placebo: the same
interaction on the after-cutoff questions where the base model was confident (top third of the margin's distance from
its median) and right; the known-minus-placebo difference with a bootstrap 95% interval. Writes analysis/r11q.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from r10_q import auc, holm
from rerun_numbers import exact_flip_p

HERE = Path(__file__).resolve().parent
RR = HERE.parent / "rerun"
R11 = RR / "r11q"
CELLS = ("known_real", "known_fake", "unknown_real", "unknown_fake")
SIGN = (1, -1, -1, 1)
SEEDS = (42, 43, 44, 45, 46)
FAMILY = ("q7i", "g2i", "mi", "l70i")
B = 10_000


def boot(d, rng, levels=(95, 90)):
    """Percentile intervals, in points, of the per-question mean of d (seed sums) over resampled questions."""
    d = np.asarray(d, float)
    means = np.sort(100 * d[rng.integers(0, len(d), (B, len(d)))].mean(1) / len(SEEDS))
    return {f"ci{l}": [float(means[int((100 - l) / 200 * B)]), float(means[int((100 + l) / 200 * B) - 1])] for l in levels}


def load(mdir, test, meta):
    """{run name: {row: margin}} for runs that scored every row of the test, keyed by position. Autocast's source repeats
    11 questions with the same id, so ids would merge two rows; each output file lists its rows in prompt order."""
    out = {}
    for f in mdir.glob(f"*__{test}.json"):
        rows = json.load(open(f))["rows"]
        if len(rows) == len(meta) and all(r["id"] == m["id"] for r, m in zip(rows, meta)):
            out[f.name.split("__")[0]] = {i: r["lp_yes"] - r["lp_no"] for i, r in enumerate(rows)}
    return out


def rows_of(meta, ids):
    """Positions of the rows whose question id is in ids."""
    ids = set(ids)
    return [i for i, x in enumerate(meta) if x["id"] in ids]


def placebo_ids(tag, meta):
    """After-cutoff questions where round 10's plain probe was confident and right."""
    f = RR / "r10q" / "results" / "probe" / f"{tag}__fb_market.json"
    if not f.exists():
        return None
    m = {r["id"]: r["lp_yes"] - r["lp_no"] for r in json.load(open(f))["rows"]}
    ms = [x for x in meta if x["id"] in m]
    c = np.array([m[x["id"]] for x in ms])
    c = c - np.median(c)
    cut = np.quantile(np.abs(c), 2 / 3)
    return [x["id"] for x, v in zip(ms, c) if abs(v) >= cut and (v > 0) == (x["answer"] == "yes")]


def analyse(tag):
    rng = np.random.default_rng(0)
    pdir = R11 / "prompts" / "sft" / tag
    meta = {t: [json.loads(l)["metadata"] for l in open(pdir / f"test_{t}.jsonl")] for t in ("known", "unknown")}
    meta["after"] = [json.loads(l)["metadata"] for l in open(R11 / "prompts" / "test_after.jsonl")]
    res = {"manifest": json.load(open(pdir / "manifest.json"))}
    subsets = {"known": {"all": None, "surprise": lambda x: x["surprise"]},
               "unknown": {"all": None},
               "after": {"all": None}}
    pl = placebo_ids(tag, meta["after"])
    if pl:
        subsets["after"]["placebo"] = pl
    for t, ms in meta.items():
        ids = list(range(len(ms)))
        y = {i: x["answer"] == "yes" for i, x in enumerate(ms)}
        runs = load(R11 / "results" / tag, f"test_{t}", ms)
        r = res[f"test_{t}"] = {"n": len(ids)}
        if t == "after":
            r["crowd_auc"] = auc([x["crowd_mid"] for x in ms], [y[i] for i in ids])
        for name, sel in subsets[t].items():
            sub = ids if sel is None else (rows_of(ms, sel) if isinstance(sel, list) else [i for i, x in enumerate(ms) if sel(x)])
            if not sub:
                continue
            s = r[name] = {"n": len(sub)}
            right = {k: {i: int((v[i] > 0) == y[i]) for i in sub} for k, v in runs.items()}

            def level(names):
                if not all(n in right for n in names):
                    return None
                return {"acc": 100 * sum(right[n][i] for n in names for i in sub) / (len(names) * len(sub)),
                        "auc": auc([sum(runs[n][i] for n in names) / len(names) for i in sub], [y[i] for i in sub])}
            s["base"] = level(["base"])
            for c in CELLS:
                s[c] = level([f"{c}_s{x}" for x in SEEDS])
            if all(s[c] for c in CELLS):
                d = [sum(w * right[f"{c}_s{x}"][i] for c, w in zip(CELLS, SIGN) for x in SEEDS) for i in sub]
                s["interaction"] = {"pts": 100 * sum(d) / (len(SEEDS) * len(d)), "p": exact_flip_p(d), **boot(d, rng)}
                s["_d"] = d
    k = res.get("test_known", {}).get("all", {})
    p = res.get("test_after", {}).get("placebo", {})
    if "_d" in k and "_d" in p:
        dk, dp = np.asarray(k["_d"], float), np.asarray(p["_d"], float)
        diffs = np.sort(100 * (dk[rng.integers(0, len(dk), (B, len(dk)))].mean(1)
                               - dp[rng.integers(0, len(dp), (B, len(dp)))].mean(1)) / len(SEEDS))
        res["known_minus_placebo"] = {"pts": k["interaction"]["pts"] - p["interaction"]["pts"],
                                      "ci95": [float(diffs[int(0.025 * B)]), float(diffs[int(0.975 * B) - 1])]}
    return res


def main():
    out = {t.name: analyse(t.name) for t in sorted((R11 / "prompts" / "sft").iterdir()) if t.is_dir()
           and (R11 / "results" / t.name).exists()}
    fam = [t for t in FAMILY if t in out and out[t]["manifest"]["in_primary_family_size_rule"]
           and "interaction" in out[t].get("test_known", {}).get("all", {})]
    for t, a in zip(fam, holm([out[t]["test_known"]["all"]["interaction"]["p"] for t in fam])):
        out[t]["test_known"]["all"]["interaction"]["p_holm"] = a
    for t, res in out.items():
        k = res.get("test_known", {}).get("all", {}).get("interaction")
        kp = res.get("known_minus_placebo")
        if k and "p_holm" in k and kp:
            res["decision"] = ("replicates" if k["p_holm"] < 0.05 and kp["ci95"][0] > 0 else
                               "belief, not memory" if k["p_holm"] < 0.05 else
                               "no effect" if -5 <= k["ci90"][0] and k["ci90"][1] <= 5 else "inconclusive")
        m = res["manifest"]
        print(f"== {t}: split {m['probe_split']}, train {m['train_per_pool']}/pool, test {m['test_per_pool']}/pool "
              f"(surprises {m['test_surprises']}) {res.get('decision', '')}")
        for test in ("test_known", "test_unknown", "test_after"):
            for name, s in res.get(test, {}).items():
                if not isinstance(s, dict) or "n" not in s:
                    continue
                cells = "  ".join(f"{c} {s[c]['acc']:5.1f}/{s[c]['auc']:.3f}" for c in ("base",) + CELLS if s.get(c))
                print(f"  {test[5:]:7s} {name:8s} n={s['n']:4d}  {cells}")
                if "interaction" in s:
                    v = s["interaction"]
                    print(f"    interaction {v['pts']:+.1f} 95% [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}] "
                          f"90% [{v['ci90'][0]:+.1f}, {v['ci90'][1]:+.1f}] p={v['p']:.2g}"
                          + (f" Holm {v['p_holm']:.2g}" if "p_holm" in v else ""))
        if "known_minus_placebo" in res:
            v = res["known_minus_placebo"]
            print(f"  known minus placebo {v['pts']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]")
    for res in out.values():
        for test in ("test_known", "test_unknown", "test_after"):
            for s in res.get(test, {}).values():
                if isinstance(s, dict):
                    s.pop("_d", None)
    (HERE / "r11q.json").write_text(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
