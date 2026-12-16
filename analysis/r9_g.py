"""Round-9 G: review gaps 1 (an unknown pool from after the cutoff), 4 (a knowledge split inside one model) and 5
(stated and score-implied winners, equivalence tests, a proper scoring rule).

    python analysis/r9_g.py --repo <football-llm-scaling checkout>

Reads rerun/r9g/{prompts,results} (copied from the cluster) and the round-7 and round-8 results, and writes
analysis/r9_g.json. Conventions as in r7_f2_numbers.py: exact = the written score is the real score; "stated" = the
stated result (result-first rule); "score" = the result implied by the written score (score-first rule). Differences
pool the seeds per match; p from the exact sign-flip test; intervals from a bootstrap over matches.
Equivalence: two one-sided tests at the 5% level, read as the 90% bootstrap interval lying inside the margin fixed in
notes/predictions_r9_G.md (exact +-5 points, winner +-6 points).
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

from rerun_numbers import RR, boot_ci, correct, exact_flip_p, load_rows

HERE = Path(__file__).resolve().parent
G = RR / "r9g"
SEEDS = (42, 43, 44)
TESTS = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")
METRICS = ("exact", "score_first", "result_first")
MARGIN = {"exact": 5.0, "score_first": 6.0, "result_first": 6.0}
BIG6 = {"Arsenal", "Chelsea", "Liverpool", "Manchester City", "Manchester United", "Tottenham"}
PARSE = None


def hit(r, metric):
    return int(r["g"] == r["gt"]) if metric == "exact" else int(correct(r, metric))


def load(path, prompts):
    """{match: row} for one result file, or None if missing."""
    return {r["match"]: r for r in load_rows(path, prompts, PARSE)} if path.exists() else None


def runs(res_dir, cell, test, prompts_dir="r7f2/prompts", seeds=SEEDS):
    rs = [load(res_dir / f"{cell}_s{s}__{test}.json", f"{prompts_dir}/{test}.jsonl") for s in seeds]
    return rs if all(rs) else None


def elo(test, prompts_dir="r7f2/prompts"):
    out = {}
    for line in open(RR / prompts_dir / f"{test}.jsonl"):
        m = json.loads(line)["metadata"]
        pick = "home_win" if m["elo_h"] + 60 >= m["elo_a"] else "away_win"
        out[m["fixture_id"]] = {"y": m["result"], "t": pick, "s": pick, "g": None, "gt": None}
    return [out]


def boot90(d, denom, b=10_000, seed=0):
    rng = random.Random(seed)
    k = len(d)
    means = sorted(100 * sum(d[rng.randrange(k)] for _ in range(k)) / denom for _ in range(b))
    return [means[int(0.05 * b)], means[int(0.95 * b) - 1]]


def diff(a_runs, b_runs, metric, keys=None):
    """Pooled per-match difference a - b (b may be one reference run, scaled to a's seed count)."""
    common = set.intersection(*(set(x) for x in a_runs + b_runs))
    keys = sorted(common & set(keys)) if keys is not None else sorted(common)
    if not keys:
        return None
    scale = len(a_runs) // len(b_runs)
    d = [sum(hit(a[k], metric) for a in a_runs) - scale * sum(hit(b[k], metric) for b in b_runs) for k in keys]
    denom = len(a_runs) * len(keys)
    ci90 = boot90(d, denom)
    return {"diff_pts": 100 * sum(d) / denom, "p": exact_flip_p(d), "ci95": boot_ci(d, denom), "ci90": ci90,
            "n": len(keys), "equivalent": -MARGIN[metric] < ci90[0] and ci90[1] < MARGIN[metric],
            "a": 100 * sum(hit(a[k], metric) for a in a_runs for k in keys) / denom,
            "b": 100 * sum(hit(b[k], metric) for b in b_runs for k in keys) / (len(b_runs) * len(keys))}


def interaction(real1, fake1, real2, fake2, metric="exact"):
    """(real1 - fake1) - (real2 - fake2), pooled per match over seeds."""
    keys = sorted(set.intersection(*(set(x) for x in real1 + fake1 + real2 + fake2)))
    d = [sum(hit(r[k], metric) for r in real1) - sum(hit(f[k], metric) for f in fake1)
         - sum(hit(r[k], metric) for r in real2) + sum(hit(f[k], metric) for f in fake2) for k in keys]
    denom = len(real1) * len(keys)
    return {"diff_pts": 100 * sum(d) / denom, "p": exact_flip_p(d), "ci95": boot_ci(d, denom), "n": len(keys)}


def mean_rates(rs):
    return {m: 100 * sum(hit(r, m) for run in rs for r in run.values()) / sum(len(run) for run in rs) for m in METRICS}


def cells_block(res_dir, cells, tests=TESTS):
    out = {}
    for t in tests:
        out[t] = {c: mean_rates(rs) for c in cells if (rs := runs(res_dir, c, t))}
    return out


def big6_keys(test):
    keys = set()
    for line in open(RR / "r7f2/prompts" / f"{test}.jsonl"):
        m = json.loads(line)["metadata"]
        if m["home_team"] in BIG6 or m["away_team"] in BIG6:
            keys.add(m["fixture_id"])
    return keys


# ---------- gap 5: proper scoring rule from teacher-forced answer probabilities ----------
ORDER = ("home_win", "draw", "away_win")


def res_of(h, a):
    return "home_win" if h > a else "away_win" if a > h else "draw"


def rps(p, y):
    cp = co = s = 0.0
    for k in ORDER[:2]:
        cp += p[k]; co += 1.0 if y == k else 0.0
        s += (cp - co) ** 2
    return s / 2


def grid_scores(path, test):
    meta = {}
    for line in open(RR / "r7f2/prompts" / f"{test}.jsonl"):
        m = json.loads(line)["metadata"]
        meta[m["fixture_id"]] = m
    per = {}
    for o in json.load(open(path)):
        y = meta[o["fixture_id"]]["result"]
        lps = o["lp"]
        mx = max(x[3] for x in lps)
        w = [(r, h, a, math.exp(l - mx)) for r, h, a, l in lps]
        z = sum(x[3] for x in w)
        stated = {k: sum(x[3] for x in w if x[0] == k) / z for k in ORDER}
        implied = {k: sum(x[3] for x in w if res_of(x[1], x[2]) == k) / z for k in ORDER}
        coh = sum(x[3] for x in w if x[0] == res_of(x[1], x[2])) / z
        per[o["fixture_id"]] = {"stated": rps(stated, y), "implied": rps(implied, y), "coherent": coh}
    return per


def climatology():
    rows = [json.loads(l)["metadata"]["result"] for l in open(RR / "r7f2/prompts/train_known_real.jsonl")]
    return {k: rows.count(k) / len(rows) for k in ORDER}


def main():
    global PARSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {}
    R7, H1, H2, H3, RG = RR / "r7f2/results", RR / "r8h1/results", RR / "r8h2/results", RR / "r8h3/results", G / "results"

    # Closed-book knowledge of the post-cutoff pool and of the gap-4 candidates (pretrained models, plain style).
    kn = out["knowledge"] = {}
    for tag, q in (("l31b", "post24"), ("l70b", "post24"), ("l31b", "cand"), ("l3b", "cand")):
        gf, ef = RG / tag / f"probe_grid__{q}.json", RG / tag / f"probe_gen__{q}.json"
        if not gf.exists():
            continue
        meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(G / "prompts" / f"probe_{q}.jsonl")}
        ps = []
        for o in json.load(open(gf)):
            probs = {(h, a): math.exp(l) for h, a, l in o["grid"]}
            gt = tuple(int(x) for x in meta[o["sample_idx"]]["score"].split("-"))
            ps.append(probs.get(gt, 0.0) / sum(probs.values()))
        greedy = None
        if ef.exists():
            gen = json.load(open(ef))
            greedy = sum(o["raw_output"].strip().split()[0].rstrip(".,") == meta[o["sample_idx"]]["score"]
                         for o in gen if o["raw_output"].strip()) / len(gen)
        kn[f"{tag}.{q}"] = {"n": len(ps), "mean_p_true": sum(ps) / len(ps), "share_p50": sum(p >= 0.5 for p in ps) / len(ps),
                            "greedy_exact": greedy}

    # Gap 1: post-cutoff pool in the same league, 8B and 70B.
    g1 = out["gap1"] = {}
    for tag, ref_dir in (("l31i", R7), ("l70i", H3)):
        d = RG / tag
        g1[tag] = {"cells": cells_block(d, ("post24_real", "post24_fake"))}
        for t in TESTS:
            real, fake = runs(d, "post24_real", t), runs(d, "post24_fake", t)
            if real and fake:
                g1[tag][f"twin.{t}"] = {m: diff(real, fake, m) for m in METRICS}
                kr, kf = runs(ref_dir, "known_real", t), runs(ref_dir, "known_fake", t)
                if kr and kf:
                    g1[tag][f"interaction_vs_known.{t}"] = interaction(kr, kf, real, fake)
                g1[tag][f"real_vs_elo.{t}"] = {m: diff(real, elo(t), m) for m in ("score_first", "result_first")}

    # Gap 4: knowledge split inside one model (club-balanced best-known and least-known halves).
    g4 = out["gap4"] = {}
    for tag, sel in (("l31i", "l31b"), ("l3i", "l3b")):
        man = G / "prompts" / f"manifest_{sel}.json"
        d = RG / tag
        cells = [f"{sel}_{k}_{v}" for k in ("best", "least") for v in ("real", "fake")]
        g4[tag] = {"selection": json.loads(man.read_text().splitlines()[0]) if man.exists() else None,
                   "cells": cells_block(d, cells)}
        if g4[tag]["selection"]:
            g4[tag]["selection"] = {k: (v if k in ("tag", "grid") else {kk: vv for kk, vv in v.items() if kk in ("mean_p", "share_p50", "same_as_real")})
                                    for k, v in g4[tag]["selection"].items() if k != "quotas"}
        for t in TESTS:
            rr = {c: runs(d, c, t) for c in cells}
            if not all(rr.values()):
                continue
            br, bf, lr, lf = (rr[c] for c in cells)
            g4[tag][f"twin_best.{t}"] = {m: diff(br, bf, m) for m in METRICS}
            g4[tag][f"twin_least.{t}"] = {m: diff(lr, lf, m) for m in METRICS}
            g4[tag][f"interaction.{t}"] = interaction(br, bf, lr, lf)
            if t == "test_known19":
                k6 = big6_keys(t)
                allk = set(br[0])
                for name, keys in (("big6", k6), ("other", allk - k6)):
                    g4[tag][f"twin_best.{t}.{name}"] = diff(br, bf, "exact", keys)
                    g4[tag][f"twin_least.{t}.{name}"] = diff(lr, lf, "exact", keys)
                    g4[tag][f"best_real_exact.{t}.{name}"] = 100 * sum(hit(r[k], "exact") for r in br for k in keys & allk) / (3 * len(keys & allk))

    # Gap 5a: equivalence tests for the "no effect after the cutoff" claims of rounds 7-9.
    eq = out["equivalence"] = {}
    for t in ("test_known25", "test_known25_mask"):
        for pool in ("known", "unknown"):
            if (a := runs(R7, f"{pool}_real", t)) and (b := runs(R7, f"{pool}_fake", t)):
                eq[f"r7 {pool} twin, {t}"] = {m: diff(a, b, m) for m in METRICS}
        if a := runs(R7, "known_real", t):
            eq[f"r7 known_real vs Elo, {t}"] = {m: diff(a, elo(t), m) for m in ("score_first", "result_first")}
        for tag in ("l31i", "l3i", "mi", "q14i", "q3", "q7i"):
            named = runs(H1 / tag, "known_real", t) or (runs(R7, "known_real", t) if tag == "l31i" else None)
            masked = runs(H1 / tag, "knownmask_real", t)
            if named and masked:
                eq[f"r8 H1 {tag} named minus masked training, {t}"] = {m: diff(named, masked, m) for m in METRICS}
        for tag in ("l31i", "l3i"):
            named, masked = runs(H2 / tag, "known_real", t, "r8h2/prompts"), runs(H2 / tag, "knownmask_real", t, "r8h2/prompts")
            if named and masked:
                eq[f"r8 H2 {tag} named minus masked training, {t}"] = {m: diff(named, masked, m) for m in METRICS}
        for cell in ("known_real", "unknown_real"):
            if a := runs(H3, cell, t):
                eq[f"r8 H3 70B {cell} vs Elo, {t}"] = {m: diff(a, elo(t), m) for m in ("score_first", "result_first")}
        if (a := runs(H3, "known_real", t)) and (b := runs(H3, "known_fake", t)):
            eq[f"r8 H3 70B known twin, {t}"] = {m: diff(a, b, m) for m in METRICS}
        for tag in ("l31i", "l70i"):
            if (a := runs(RG / tag, "post24_real", t)) and (b := runs(RG / tag, "post24_fake", t)):
                eq[f"r9 G {tag} post24 twin, {t}"] = {m: diff(a, b, m) for m in METRICS}
        for tag, sel in (("l31i", "l31b"), ("l3i", "l3b")):
            for half in ("best", "least"):
                if (a := runs(RG / tag, f"{sel}_{half}_real", t)) and (b := runs(RG / tag, f"{sel}_{half}_fake", t)):
                    eq[f"r9 G {tag} {half}-known twin, {t}"] = {m: diff(a, b, m) for m in METRICS}

    # Gap 5b: ranked probability score from answer probabilities (round-7 8B adapters, seed 42, and the base model).
    sc = out["rps"] = {"climatology": climatology()}
    for t in ("test_known19", "test_known25"):
        per = {}
        for a in ("base", "known_real_s42", "known_fake_s42", "unknown_real_s42", "unknown_fake_s42"):
            f = RG / "grid" / f"grid_{a}__{t}.json"
            if f.exists():
                per[a] = grid_scores(f, t)
        if not per:
            continue
        ys = {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"]["result"] for l in open(RR / "r7f2/prompts" / f"{t}.jsonl")}
        clim = {k: rps(sc["climatology"], y) for k, y in ys.items()}
        sc[t] = {"climatology_rps": sum(clim.values()) / len(clim)}
        for a, v in per.items():
            keys = sorted(v)
            sc[t][a] = {k: sum(v[i][k] for i in keys) / len(keys) for k in ("stated", "implied", "coherent")}
            for k in ("stated", "implied"):
                d = [v[i][k] - clim[i] for i in keys]
                rng = random.Random(0)
                bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(5000))
                sc[t][a][f"{k}_minus_clim"] = [sum(d) / len(d), bs[125], bs[4874]]
        if "known_real_s42" in per:
            for a in per:
                if a == "known_real_s42":
                    continue
                keys = sorted(set(per[a]) & set(per["known_real_s42"]))
                d = [per["known_real_s42"][i]["implied"] - per[a][i]["implied"] for i in keys]
                rng = random.Random(0)
                bs = sorted(sum(d[rng.randrange(len(d))] for _ in d) / len(d) for _ in range(5000))
                sc[t][f"known_real_minus_{a}_implied"] = [sum(d) / len(d), bs[125], bs[4874]]

    (HERE / "r9_g.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=str))
    report(out)


def fmt(r):
    if r is None:
        return "n/a"
    return f"{r['diff_pts']:+.1f} (p={r['p']:.2g}, 90% {r['ci90'][0]:+.1f} to {r['ci90'][1]:+.1f}{', EQUIV' if r['equivalent'] else ''})"


def report(out):
    for k, v in out["knowledge"].items():
        g = "n/a" if v["greedy_exact"] is None else f"{100 * v['greedy_exact']:.0f}%"
        print(f"knowledge {k}: n {v['n']}, mean P(true) {v['mean_p_true']:.3f}, P>=0.5 {100 * v['share_p50']:.1f}%, greedy exact {g}")
    for gap in ("gap1", "gap4"):
        for tag, v in out[gap].items():
            print(f"== {gap} {tag}")
            if v.get("selection"):
                print("  selection:", {k: v["selection"][k] for k in ("best", "least") if k in v["selection"]})
            for t, cells in v["cells"].items():
                print(f"  {t}: " + "; ".join(f"{c} ex {m['exact']:.1f} score {m['score_first']:.1f} stated {m['result_first']:.1f}" for c, m in cells.items()))
            for k, r in v.items():
                if k.startswith(("twin", "real_vs")) and isinstance(r, dict) and "exact" in r or k.startswith("real_vs"):
                    print(f"  {k}: " + " | ".join(f"{m} {fmt(x)}" for m, x in r.items()))
                elif k.startswith("interaction"):
                    print(f"  {k}: {r['diff_pts']:+.1f} (p={r['p']:.2g})")
                elif k.startswith(("twin_best.test_known19.", "twin_least.test_known19.")):
                    print(f"  {k}: {fmt(r)}")
                elif k.startswith("best_real_exact"):
                    print(f"  {k}: {r:.1f}")
    print("== equivalence (margins: exact 5, winner 6 points)")
    for k, v in out["equivalence"].items():
        print(f"  {k}: " + " | ".join(f"{m} {fmt(x)}" for m, x in v.items()))
    print("== RPS")
    for t, v in out["rps"].items():
        print(f"  {t}: {json.dumps(v, default=lambda x: round(x, 4))[:900]}")


if __name__ == "__main__":
    main()
