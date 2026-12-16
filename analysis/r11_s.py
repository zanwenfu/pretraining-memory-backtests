"""Round-11 S: the practical leak, seed-aware statistics, a second pre-cutoff test season, and the answer-order test.

    python analysis/r11_s.py --repo <football-llm-scaling checkout>

Predictions, tests and decision rules: notes/predictions_r11_S.md (written before any job). Reads the round-7 to
round-10 results (through r10_s.py's loaders), and rerun/r11s/{results,prompts}/ copied from the cluster.

1. practical: per knowing model, adds = known-real minus unknown-real exact recall (unknown = League Two, or the
   2024-25 pool for the 70B), removes = unknown-fake minus known-fake, gap and share as in the paper's Table 2;
   EPL 2019-20 named, 5 seeds, pooled sign-flip test and match bootstrap (r10_s.contrast); Holm over the six adds.
2. seed_aware: a hierarchical bootstrap (seeds resampled with replacement, independently per trained arm, then test
   matches resampled, the same draw for every arm), with a 95% and a 90% interval and a two-sided bootstrap p; and a
   t-test on per-seed means (Welch for two arms, one-sample against the fixed market). For the RPS edge before the
   cutoff, the after-cutoff known twins (and their pool over five models), and Llama-3.1-8B's 2024-25 pool twin.
3. test21: the main arms on Premier League 2021-22 (named and masked), with the base models' knowledge of the matches.
4. swap: Llama-3.1-8B's 2x2 and the 70B known-real arm trained with the score line first.
Writes analysis/r11_s.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy import stats

import r10_s
from r10_s import MAIN, MODELS, NEW, OLD, contrast, elo, fav_rows, hit, market, runs
from r9_g import grid_scores
from r9_g2 import rps3
from rerun_numbers import RR, load_rows

HERE = Path(__file__).resolve().parent
S11 = RR / "r11s"
B = 10_000


def holm(ps, alpha=0.05):
    order = sorted(ps, key=ps.get)
    out, run = {}, 0.0
    for i, k in enumerate(order):
        run = max(run, min(1.0, (len(order) - i) * ps[k]))
        out[k] = {"p": ps[k], "p_holm": run, "reject": run < alpha}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 1. Practical leak
# ---------------------------------------------------------------------------------------------------------------
def practical():
    out, ps = {}, {}
    for tag in MODELS:
        ref = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        c = {cell: runs(tag, cell, "test_known19", OLD + NEW) for cell in ("known_real", "known_fake") + ref}
        add = contrast([(1, c["known_real"]), (-1, c[ref[0]])], "exact")
        rm = contrast([(1, c[ref[1]]), (-1, c["known_fake"])], "exact")
        gap = contrast([(1, c["known_real"]), (-1, c["known_fake"])], "exact")
        out[tag] = {"reference": "2024-25 pool" if tag == "l70i" else "League Two", "adds": add, "removes": rm, "gap": gap,
                    "share_removed_pct": 100 * rm["diff_pts"] / gap["diff_pts"],
                    "share_added_pct": 100 * add["diff_pts"] / gap["diff_pts"]}
        ps[tag] = add["p"]
    return {"models": out, "holm_adds": holm(ps)}


# ---------------------------------------------------------------------------------------------------------------
# 2. Seed-aware statistics
# ---------------------------------------------------------------------------------------------------------------
def matrix(rs, keys, metric="exact"):
    """seeds x matches array of hits."""
    return np.array([[hit(r[k], metric) for k in keys] for r in rs], dtype=float)


def hier(arms, seed=0):
    """arms: [(sign, seeds x matches array)], all on the same matches. Hierarchical bootstrap of sum(sign * mean)."""
    rng = np.random.default_rng(seed)
    n = arms[0][1].shape[1]
    point = sum(sign * a.mean() for sign, a in arms)
    draws = np.empty(B)
    for b in range(B):
        ks = rng.integers(0, n, n)
        draws[b] = sum(sign * a[rng.integers(0, a.shape[0], a.shape[0])][:, ks].mean() for sign, a in arms)
    lo95, hi95 = np.percentile(draws, [2.5, 97.5])
    lo90, hi90 = np.percentile(draws, [5, 95])
    p = min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean()))
    return {"point": float(point), "ci95": [float(lo95), float(hi95)], "ci90": [float(lo90), float(hi90)], "p_boot": float(p)}


def seed_t(a, b=None):
    """t-test on per-seed means: Welch between two arms, or one-sample (a is a seeds x matches array of differences)."""
    ma = a.mean(axis=1)
    if b is None:
        t = stats.ttest_1samp(ma, 0.0)
        return {"seed_means": ma.tolist(), "t": float(t.statistic), "p": float(t.pvalue), "df": len(ma) - 1}
    mb = b.mean(axis=1)
    t = stats.ttest_ind(ma, mb, equal_var=False)
    return {"seed_means_a": ma.tolist(), "seed_means_b": mb.tolist(), "t": float(t.statistic), "p": float(t.pvalue)}


def pts(x, keys=("point",)):
    """Scale a hierarchical result to points (x100) for the exact-recall contrasts."""
    return {**x, "point": 100 * x["point"], "ci95": [100 * v for v in x["ci95"]], "ci90": [100 * v for v in x["ci90"]],
            "equivalent_5pts": -5 < 100 * x["ci90"][0] and 100 * x["ci90"][1] < 5}


def seed_aware():
    out = {}
    # RPS edge before the cutoff (and after): per seed and match, the arm's RPS minus the market's (average odds).
    for t in ("test_known19", "test_known25"):
        mk = {k: rps3(v[1], v[2]) for k, v in market(t, ("AvgCH", "AvgCD", "AvgCA")).items()}
        files = [(RR / "r9g" / "results" / "grid" if s in OLD else RR / "r10s" / "results" / "grid") / f"grid_known_real_s{s}__{t}.json"
                 for s in OLD + NEW]
        grids = [grid_scores(f, t) for f in files]
        keys = sorted(set(mk).intersection(*grids))
        d = np.array([[g[k]["implied"] - mk[k] for k in keys] for g in grids])
        out[f"rps_known_real_minus_market.{t}"] = {"hier": hier([(1, d)]), "seed_t": seed_t(d), "n": len(keys)}
    # After-cutoff known twins, five seeds, and their pool over the five smaller models.
    pooled = []
    for tag in MODELS:
        kr, kf = runs(tag, "known_real", "test_known25", OLD + NEW), runs(tag, "known_fake", "test_known25", OLD + NEW)
        keys = sorted(set.intersection(*(set(r) for r in kr + kf)))
        a, b = matrix(kr, keys), matrix(kf, keys)
        out[f"after_cutoff_twin.{tag}"] = {"hier": pts(hier([(1, a), (-1, b)])), "seed_t": seed_t(a, b),
                                           "current": contrast([(1, kr), (-1, kf)], "exact")}
        if tag != "l70i":
            pooled.append((a, b))
    rng = np.random.default_rng(1)
    n = pooled[0][0].shape[1]
    draws = np.empty(B)
    for i in range(B):
        ks = rng.integers(0, n, n)
        draws[i] = np.mean([a[rng.integers(0, a.shape[0], a.shape[0])][:, ks].mean() - b[rng.integers(0, b.shape[0], b.shape[0])][:, ks].mean()
                            for a, b in pooled])
    point = np.mean([a.mean() - b.mean() for a, b in pooled])
    out["after_cutoff_twin.pooled_5_models"] = pts({
        "point": float(point), "ci95": [float(x) for x in np.percentile(draws, [2.5, 97.5])],
        "ci90": [float(x) for x in np.percentile(draws, [5, 95])],
        "p_boot": float(min(1.0, 2 * min((draws <= 0).mean(), (draws >= 0).mean())))})
    # Llama-3.1-8B's 2024-25 pool twin (three seeds, round 9 G), EPL 2019-20 named.
    g = RR / "r9g" / "results" / "l31i"
    load = lambda cell: [{r["match"]: r for r in load_rows(g / f"{cell}_s{s}__test_known19.json", "r7f2/prompts/test_known19.jsonl", r10_s.PARSE)}
                         for s in OLD]
    pr, pf = load("post24_real"), load("post24_fake")
    keys = sorted(set.intersection(*(set(r) for r in pr + pf)))
    a, b = matrix(pr, keys), matrix(pf, keys)
    out["post24_twin.l31i.test_known19"] = {"hier": pts(hier([(1, a), (-1, b)])), "seed_t": seed_t(a, b),
                                            "current": contrast([(1, pr), (-1, pf)], "exact")}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 3. A second pre-cutoff season: Premier League 2021-22
# ---------------------------------------------------------------------------------------------------------------
P21 = "r11s/prompts"


def load_dir(d, name, seeds, test, prompts):
    """[{match: row}] for <name>_s<seed>__<test>.json in d, or None if any is missing."""
    fs = [d / f"{name}_s{s}__{test}.json" for s in seeds]
    if not all(f.exists() for f in fs):
        return None
    return [{r["match"]: r for r in load_rows(f, f"{prompts}/{test}.jsonl", r10_s.PARSE)} for f in fs]


def elo21(test):
    out = {}
    for line in open(RR / P21 / f"{test}.jsonl"):
        m = json.loads(line)["metadata"]
        pick = "home_win" if m["elo_h"] + 60 >= m["elo_a"] else "away_win"
        out[m["fixture_id"]] = {"y": m["result"], "t": pick, "s": pick, "g": None, "gt": None}
    return [out]


def knowledge21(tag):
    """Share of the 2021-22 test matches with normalised grid P(true score) >= 0.5 (and < 0.1), and mean P(true)."""
    f = S11 / "results" / "probe21" / f"{tag}__grid_test_known21.json"
    if not f.exists():
        return None
    meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(RR / P21 / "probe_test_known21.jsonl")}
    ps = []
    for o in json.load(open(f)):
        h, a = (int(x) for x in meta[o["sample_idx"]]["score"].split("-"))
        w = {(gh, ga): math.exp(l) for gh, ga, l in o["grid"]}
        z = sum(w.values())
        ps.append(w.get((h, a), 0.0) / z)
    return {"n": len(ps), "share_p50": sum(p >= 0.5 for p in ps) / len(ps), "share_p10_low": sum(p < 0.1 for p in ps) / len(ps),
            "mean_p_true": sum(ps) / len(ps)}


def test21():
    out, twins, inters = {}, {}, {}
    seeds = OLD + NEW
    for tag in MODELS:
        d = S11 / "results" / "test21" / tag
        ref = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        c = {cell: load_dir(d, cell, seeds, "test_known21", P21) for cell in ("known_real", "known_fake") + ref}
        cm = {cell: load_dir(d, cell, seeds, "test_known21_mask", P21) for cell in ("known_real", "known_fake")}
        r = out[tag] = {"knowledge": knowledge21(tag)}
        if not all(c.values()):
            r["missing"] = [k for k, v in c.items() if not v]
            continue
        r["cells"] = {cell: 100 * sum(hit(x, "exact") for run in rs for x in run.values()) / sum(len(run) for run in rs)
                      for cell, rs in c.items()}
        r["twin_known"] = contrast([(1, c["known_real"]), (-1, c["known_fake"])], "exact")
        r["twin_reference"] = contrast([(1, c[ref[0]]), (-1, c[ref[1]])], "exact")
        r["interaction"] = contrast([(1, c["known_real"]), (-1, c["known_fake"]), (-1, c[ref[0]]), (1, c[ref[1]])], "exact")
        r["adds"] = contrast([(1, c["known_real"]), (-1, c[ref[0]])], "exact")
        r["known_real_vs_elo"] = {m: contrast([(1, c["known_real"]), (-1, elo21("test_known21"))], m) for m in ("score_first", "result_first")}
        keys = sorted(set.intersection(*(set(x) for x in c["known_real"] + c["known_fake"])))
        r["twin_known_hier"] = pts(hier([(1, matrix(c["known_real"], keys)), (-1, matrix(c["known_fake"], keys))]))
        if all(cm.values()):
            r["twin_known_masked"] = contrast([(1, cm["known_real"]), (-1, cm["known_fake"])], "exact")
            km = sorted(set.intersection(*(set(x) for x in cm["known_real"] + cm["known_fake"])))
            r["twin_known_masked_hier"] = pts(hier([(1, matrix(cm["known_real"], km)), (-1, matrix(cm["known_fake"], km))]))
        twins[tag], inters[tag] = r["twin_known"]["p"], r["interaction"]["p"]
    res = {"models": out}
    if len(twins) == len(MODELS):
        res["holm_twin_known"], res["holm_interaction"] = holm(twins), holm(inters)
        kn = [(out[t]["knowledge"]["share_p50"], out[t]["twin_known"]["diff_pts"]) for t in MODELS if out[t]["knowledge"]]
        if len(kn) == len(MODELS):
            rho = stats.spearmanr([k for k, _ in kn], [g for _, g in kn])
            res["spearman_share_vs_twin"] = {"rho": float(rho.statistic), "p": float(rho.pvalue), "n": len(kn)}
    return res


# ---------------------------------------------------------------------------------------------------------------
# 4. Score line first
# ---------------------------------------------------------------------------------------------------------------
def agreement(rs):
    xs = [x for r in rs for x in r.values() if x["t"] and x["s"]]
    return 100 * sum(x["t"] == x["s"] for x in xs) / len(xs) if xs else None


def rates(rs):
    n = sum(len(r) for r in rs)
    return {m: 100 * sum(hit(x, m) for r in rs for x in r.values()) / n for m in ("exact", "result_first", "score_first")} | \
        {"agreement": agreement(rs), "parsed_both": 100 * sum(bool(x["t"] and x["s"]) for r in rs for x in r.values()) / n}


def swap():
    out = {}
    seeds = OLD
    d = S11 / "results" / "swap"
    for test in ("test_known19", "test_known19_mask", "test_known25"):
        fav = fav_rows(market(test, ("AvgCH", "AvgCD", "AvgCA"))) if test in ("test_known19", "test_known25") else None
        res = out[test] = {}
        sw = {cell: load_dir(d / "l31i", f"{cell}_swap", seeds, test, "r7f2/prompts") for cell in MAIN}
        orig = {cell: runs("l31i", cell, test, seeds) for cell in MAIN}
        if all(sw.values()):
            e = res["l31i"] = {"swapped": {cell: rates(rs) for cell, rs in sw.items()},
                               "original": {cell: rates(rs) for cell, rs in orig.items()},
                               "interaction_swapped": contrast([(1, sw["known_real"]), (-1, sw["known_fake"]), (-1, sw["unknown_real"]),
                                                                (1, sw["unknown_fake"])], "exact"),
                               "interaction_original": contrast([(1, orig["known_real"]), (-1, orig["known_fake"]), (-1, orig["unknown_real"]),
                                                                 (1, orig["unknown_fake"])], "exact"),
                               "known_real_swapped_minus_original": {m: contrast([(1, sw["known_real"]), (-1, orig["known_real"])], m)
                                                                     for m in ("exact", "result_first", "score_first")}}
            if fav:
                e["known_real_swapped_vs_favourite"] = {m: contrast([(1, sw["known_real"]), (-1, fav)], m) for m in ("result_first", "score_first")}
        s70 = load_dir(d / "l70i", "known_real_swap", seeds, test, "r7f2/prompts")
        if s70:
            o70 = runs("l70i", "known_real", test, seeds)
            e = res["l70i"] = {"swapped": rates(s70), "original": rates(o70),
                               "swapped_minus_original": {m: contrast([(1, s70), (-1, o70)], m) for m in ("exact", "result_first", "score_first")}}
            if fav:
                e["swapped_vs_favourite"] = {m: contrast([(1, s70), (-1, fav)], m) for m in ("result_first", "score_first")}
                st, ag, ex = e["swapped_vs_favourite"]["result_first"], e["swapped"]["agreement"], e["swapped"]["exact"]
                if test == "test_known19":
                    e["verdict"] = ("O supported" if st["diff_pts"] >= 20 and st["p"] < 1e-3 and ag >= 90 else
                                    "S supported" if abs(st["diff_pts"]) <= 5 and ex >= 70 else "mixed")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    path = HERE / "r11_s.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out["practical"] = practical()
    out["seed_aware"] = seed_aware()
    out["test21"] = test21()
    out["swap"] = swap()
    path.write_text(json.dumps(out, indent=1, sort_keys=True))
    report(out)


def report(out):
    print("1. Practical leak (EPL 2019-20 named, 5 seeds): adds = known-real - reference-real")
    for tag, v in out["practical"]["models"].items():
        a, r, g = v["adds"], v["removes"], v["gap"]
        h = out["practical"]["holm_adds"][tag]
        print(f"  {MODELS[tag]:14s} gap {g['diff_pts']:+5.1f} | adds {a['diff_pts']:+5.1f} [{a['ci95'][0]:+.1f}, {a['ci95'][1]:+.1f}] "
              f"p={a['p']:.2g} Holm {h['p_holm']:.2g} | removes {r['diff_pts']:+5.1f} p={r['p']:.2g} | share removed "
              f"{v['share_removed_pct']:.0f}% ({v['reference']})")
    print("\n2. Seed-aware statistics")
    for k, v in out["seed_aware"].items():
        h = v.get("hier", v)
        unit = "" if k.startswith("rps") else " pts"
        line = (f"  {k:42s} point {h['point']:+.4f}{unit} hier 95% [{h['ci95'][0]:+.4f}, {h['ci95'][1]:+.4f}] "
                f"90% [{h['ci90'][0]:+.4f}, {h['ci90'][1]:+.4f}] p_boot {h['p_boot']:.3f}")
        if "equivalent_5pts" in h:
            line += f" inside +-5: {h['equivalent_5pts']}"
        if "seed_t" in v:
            line += f" | seed t-test p {v['seed_t']['p']:.3f}"
        if "current" in v:
            line += f" | current sign-flip p {v['current']['p']:.3f}"
        print(line)

    t = out.get("test21", {})
    if t:
        print("\n3. Premier League 2021-22 (5 seeds; named, masked in brackets)")
        for tag, v in t["models"].items():
            k = v.get("knowledge")
            ks = f"known {100 * k['share_p50']:.1f}% (mean P {k['mean_p_true']:.2f})" if k else "probe missing"
            if "cells" not in v:
                print(f"  {MODELS[tag]:14s} {ks}; missing {v.get('missing')}")
                continue
            c = " ".join(f"{x} {y:.1f}" for x, y in v["cells"].items())
            m = v.get("twin_known_masked")
            print(f"  {MODELS[tag]:14s} {ks} | {c}")
            print(f"  {'':14s} twin {v['twin_known']['diff_pts']:+.1f} (p={v['twin_known']['p']:.2g}, Holm "
                  f"{t.get('holm_twin_known', {}).get(tag, {}).get('p_holm', float('nan')):.2g}) hier95 "
                  f"[{v['twin_known_hier']['ci95'][0]:+.1f}, {v['twin_known_hier']['ci95'][1]:+.1f}] | interaction "
                  f"{v['interaction']['diff_pts']:+.1f} (p={v['interaction']['p']:.2g}) | adds {v['adds']['diff_pts']:+.1f} "
                  f"(p={v['adds']['p']:.2g}) | masked twin " + (f"{m['diff_pts']:+.1f} (p={m['p']:.2g}, hier90 "
                  f"[{v['twin_known_masked_hier']['ci90'][0]:+.1f}, {v['twin_known_masked_hier']['ci90'][1]:+.1f}])" if m else "-")
                  + f" | vs Elo score {v['known_real_vs_elo']['score_first']['diff_pts']:+.1f}, stated "
                  f"{v['known_real_vs_elo']['result_first']['diff_pts']:+.1f}")
        if "spearman_share_vs_twin" in t:
            print(f"  Spearman(share known, twin) {t['spearman_share_vs_twin']}")
    for test, v in out.get("swap", {}).items():
        for tag, e in v.items():
            f = lambda r: " ".join(f"{k} {x:.1f}" for k, x in r.items() if x is not None)
            if tag == "l31i":
                print(f"\n4. Swap, Llama-3.1-8B, {test} (3 seeds): interaction swapped {e['interaction_swapped']['diff_pts']:+.1f} "
                      f"vs original {e['interaction_original']['diff_pts']:+.1f}")
                for cell in MAIN:
                    print(f"    {cell:12s} swapped {f(e['swapped'][cell])} | original {f(e['original'][cell])}")
            else:
                print(f"\n4. Swap, Llama-3.1-70B known-real, {test} (3 seeds): swapped {f(e['swapped'])} | original {f(e['original'])}")
                if "swapped_vs_favourite" in e:
                    x = e["swapped_vs_favourite"]
                    print(f"    vs favourite: stated {x['result_first']['diff_pts']:+.1f} (p={x['result_first']['p']:.2g}), "
                          f"score-implied {x['score_first']['diff_pts']:+.1f} (p={x['score_first']['p']:.2g}); verdict {e.get('verdict')}")


if __name__ == "__main__":
    main()
