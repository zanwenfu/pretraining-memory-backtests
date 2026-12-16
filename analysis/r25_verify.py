#!/usr/bin/env python3
"""Round 25 check: three small analyses, recomputed from saved raw outputs.

    nice -n 15 python3 analysis/r25_verify.py | tee analysis/r25_verify_output.txt

ADDED AFTER THE DATA. None of these three analyses was committed before its data were seen. They are descriptive checks for the
paper's readers. Their intervals are not protected by any pre-committed rule, and nothing here is corrected for multiple tests.

A. Slope of the real-minus-fake exact-hit gap on the direct question's P(true), per match, on 2019-20, for Llama-3.1-8B and
   Mistral-7B. Scale fixed by instruction: probability, 0 to 1, not log-odds. Do not mix with the
   paper's older log-odds figure.
B. League Two 2024-25 net unlock, five models.
C. Real minus fake at 2,000 matches on 2025-26 alone, three models, known pool, all 380 matches, seeds 42-44.

Mac only, one thread, no GPU, no network. Reads rerun/ only, and never rerun/r22. It shares no code with analysis/r19_s.py or
analysis/r18_s.py; `dyadic` and `club_t` below restate the definitions of r18_s.dyadic and r18_s.t_based.

Choices the definitions left open are printed in the output under "Choices".
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

RR = Path(__file__).resolve().parents[1] / "rerun"
SC = re.compile(r"Score:\s*\**\s*(\d+)\s*[-–—:]\s*(\d+)")
ONLY = re.compile(r"\s*(\d+)-(\d+)\s*")
S5 = (42, 43, 44, 45, 46)
S3 = (42, 43, 44)
B = 10_000
SEASON = {"19": 2019, "25": 2025}


# ---------------------------------------------------------------------------------------------------------------
# Reading and scoring
# ---------------------------------------------------------------------------------------------------------------
def meta(rel):
    return [json.loads(line)["metadata"] for line in open(RR / rel)]


COUNT = defaultdict(lambda: [0, 0])  # part -> [answers read, answers with no score line]


def run(path, prompts, part):
    """{fixture: exact hit} for one output file. Each row's fixture id is checked against its prompt."""
    out = {}
    rows = json.load(open(path))
    for r in rows:
        m = prompts[int(r["sample_idx"])]
        if r.get("fixture_id") is not None:
            assert str(r["fixture_id"]) == str(m["fixture_id"]), (path, r["sample_idx"])
        g = SC.search(r["raw_output"].replace("\\_", "_"))
        COUNT[part][0] += 1
        COUNT[part][1] += g is None
        out[m["fixture_id"]] = 1.0 if g and f"{int(g[1])}-{int(g[2])}" == m["score"] else 0.0
    assert len(out) == len(rows), path
    return out


def mat(runs, keys):
    return np.array([[r[k] for k in keys] for r in runs], dtype=float)


def info_for(keys, tm):
    clubs = sorted({c for k in keys for c in tm[k]})
    ix = {c: i for i, c in enumerate(clubs)}
    return len(keys), np.array([ix[tm[k][0]] for k in keys]), np.array([ix[tm[k][1]] for k in keys]), len(clubs)


def shared(h, a):
    return (h[:, None] == h[None, :]) | (h[:, None] == a[None, :]) | (a[:, None] == h[None, :]) | (a[:, None] == a[None, :])


# ---------------------------------------------------------------------------------------------------------------
# club_t, as in r18_s: dyadic cluster-robust variance by club (G/(G-1), floored at the independent-match variance), plus a seed
# term per adapter, Satterthwaite degrees of freedom. S: (coefficient, adapter label, test season, seeds x matches), in plain units.
# ---------------------------------------------------------------------------------------------------------------
def dyadic(S, info):
    v, iid = 0.0, 0.0
    for b, (n, h, a, nc) in info.items():
        d = sum(c * m.mean(0) for c, _, x, m in S if x == b)
        e = d - d.mean()
        v += nc / (nc - 1) * float(e @ shared(h, a) @ e) / n ** 2
        iid += float(e @ e) / (n * (n - 1))
    return v, iid


def club_t(S, info):
    point = sum(c * m.mean() for c, _, _, m in S)
    vd, iid = dyadic(S, info)
    parts = [(max(vd, iid), min(x[3] for x in info.values()) - 1)]
    per = defaultdict(float)
    for c, lab, _, m in S:
        per[lab] = per[lab] + c * m.mean(1)
    for v in per.values():
        if np.size(v) > 1:
            parts.append((float(np.var(v, ddof=1)) / np.size(v), np.size(v) - 1))
    var = sum(x for x, _ in parts)
    df = var ** 2 / sum(x ** 2 / d for x, d in parts)
    se = math.sqrt(var)
    t95, t90 = stats.t.ppf(0.975, df), stats.t.ppf(0.95, df)
    return {"point": 100 * point, "se": 100 * se, "df": df, "p": float(2 * stats.t.sf(abs(point) / se, df)),
            "ci95": (100 * (point - t95 * se), 100 * (point + t95 * se)), "ci90": (100 * (point - t90 * se), 100 * (point + t90 * se)),
            "se_club": 100 * math.sqrt(parts[0][0]), "club_over_indep": math.sqrt(max(vd, 0) / iid)}


# ---------------------------------------------------------------------------------------------------------------
# A. The slope
# ---------------------------------------------------------------------------------------------------------------
def grid(tag):
    """{fixture: dict} for the baseline question on 2019-20, as r19_s.grid_p: P(true) = its cell / the sum of the 36 cells."""
    ms = {int(json.loads(l)["sample_idx"]): json.loads(l)["metadata"] for l in open(RR / "r19/prompts/audit_t19_v0.jsonl")}
    gen = {int(r["sample_idx"]): r["raw_output"] for r in json.load(open(RR / f"r19/results/audit/{tag}__gen_audit_t19_v0.json"))}
    out = {}
    for o in json.load(open(RR / f"r19/results/audit/{tag}__grid_audit_t19_v0.json")):
        i = int(o["sample_idx"])
        m = ms[i]
        assert str(o["fixture_id"]) == str(m["fixture_id"])
        pr = {(h, a): math.exp(l) for h, a, l in o["grid"]}
        assert len(pr) == 36
        z = sum(pr.values())
        gt = tuple(int(c) for c in m["score"].split("-"))
        top = max(pr, key=pr.get)
        s = ONLY.fullmatch(gen[i])
        own = pr.get((int(s[1]), int(s[2]))) if s else None  # the cell of a greedy answer that stops right after the score
        lead = re.match(r"\s*(\d+)-(\d+)", gen[i])
        out[m["fixture_id"]] = {"p": pr.get(gt, 0.0) / z, "z": z, "raw": pr.get(gt, 0.0), "in_grid": gt in pr, "home": m["home_team"], "away": m["away_team"],
                                "own": own, "top_is_greedy": bool(lead) and (int(lead[1]), int(lead[2])) == top}
    return out


def ols(x, y):
    xc = x - x.mean()
    return float(xc @ y / (xc @ xc))


def wls(x, y, w):
    xb = (w * x).sum() / w.sum()
    xc = x - xb
    return float((w * xc * y).sum() / (w * xc * xc).sum())


def slope(x, R, F, h, a, nc, seed=0, boot=True):
    """x: P(true). R, F: seeds x matches of hits, real and fake arm. Slope in points per unit of P(true)."""
    n, sr, sf = len(x), R.shape[0], F.shape[0]
    y = 100 * (R.mean(0) - F.mean(0))
    b = ols(x, y)
    xc = x - x.mean()
    sxx = float(xc @ xc)
    u = xc * (y - y.mean() - b * xc)
    vd = nc / (nc - 1) * float(u @ shared(h, a) @ u) / sxx ** 2
    hc1 = n / (n - 2) * float(u @ u) / sxx ** 2
    vc = max(vd, hc1)
    vr = float(np.var([ols(x, 100 * r) for r in R], ddof=1)) / sr
    vf = float(np.var([ols(x, 100 * f) for f in F], ddof=1)) / sf
    v = vc + vr + vf
    df = v ** 2 / (vc ** 2 / (nc - 1) + vr ** 2 / (sr - 1) + vf ** 2 / (sf - 1))
    t = stats.t.ppf(0.975, df)
    t0 = stats.t.ppf(0.975, nc - 1)
    lin = stats.linregress(x, y)
    loco = [ols(x[(h != c) & (a != c)], y[(h != c) & (a != c)]) for c in range(nc)]
    e = {"b": b, "n": n, "ols_p": float(lin.pvalue), "r": float(lin.rvalue), "v_dyadic": vd, "v_indep": hc1, "se_indep": math.sqrt(hc1), "se_seed": math.sqrt(vr + vf),
         "loco": (min(loco), max(loco)), "top4": float(np.sort(u ** 2)[-4:].sum() / (u @ u)),
         "se": math.sqrt(v), "df": df, "p": float(2 * stats.t.sf(abs(b) / math.sqrt(v), df)),
         "ci95": (b - t * math.sqrt(v), b + t * math.sqrt(v)), "ci95_dyadic_only": (b - t0 * math.sqrt(vc), b + t0 * math.sqrt(vc))}
    if boot:
        rng = np.random.default_rng(seed)
        d = np.empty(B)
        redraw = 0
        for i in range(B):
            while True:
                c = rng.multinomial(nc, np.full(nc, 1 / nc)).astype(float)
                w = c[h] * c[a]
                xb = (w * x).sum() / max(w.sum(), 1)
                if w.sum() > 0 and (w * (x - xb) ** 2).sum() > 1e-12:
                    break
                redraw += 1
            yy = 100 * (R[rng.integers(0, sr, sr)].mean(0) - F[rng.integers(0, sf, sf)].mean(0))
            d[i] = wls(x, yy, w)
        k = min(int((d <= 0).sum()), int((d >= 0).sum()))
        e.update(pig=(float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))), pig_p=min(1.0, 2 * (k + 1) / (B + 1)), redraw=redraw)
    return e


def show(lab, e):
    s = (f"{lab:<46} n={e['n']:3d} slope {e['b']:+7.1f} | dyadic+seed 95% [{e['ci95'][0]:+7.1f}, {e['ci95'][1]:+7.1f}] p={e['p']:.4f} df={e['df']:.1f} "
         f"| no seed term [{e['ci95_dyadic_only'][0]:+7.1f}, {e['ci95_dyadic_only'][1]:+7.1f}] | club variance {'NEGATIVE, floor binds' if e['v_dyadic'] < 0 else f'se {math.sqrt(e['v_dyadic']):.1f}' + (', floor binds' if e['v_dyadic'] < e['v_indep'] else '')}; se indep {e['se_indep']:.1f} seed {e['se_seed']:.1f}"
         f" | drop one club: {e['loco'][0]:+.1f} to {e['loco'][1]:+.1f} | top 4 matches {100 * e['top4']:.0f}% of the score variance | no-club OLS p={e['ols_p']:.4f}")
    if "pig" in e:
        s += f" | pigeonhole [{e['pig'][0]:+7.1f}, {e['pig'][1]:+7.1f}] p={e['pig_p']:.4f}"
    print(s)


def arm192(tag, cell, seed):
    """The 192-match arms on the 200 matches of 2019-20. Llama-3.1-8B's seeds 42-44 sit in r7f2, every other model's in r8h1."""
    if seed >= 45:
        return RR / f"r10s/results/{tag}/{cell}_s{seed}__test_known19.json"
    return RR / f"r7f2/results/{cell}_s{seed}__test_known19.json" if tag == "l31i" else RR / f"r8h1/results/{tag}/{cell}_s{seed}__test_known19.json"


def part_a():
    print("=" * 120)
    print("A. Slope of real minus fake exact hits on P(true). Scale: probability, 0 to 1. Points per unit of P(true). ADDED AFTER THE DATA.")
    m19 = meta("r7f2/prompts/test_known19.jsonl")
    cases = (("l31i", "Llama-3.1-8B", "l31b"), ("mi", "Mistral-7B", "mi"))
    res = {}
    for tag, name, probe in cases:
        g = grid(probe)
        R = [run(arm192(tag, "known_real", s), m19, "A") for s in S5]
        F = [run(arm192(tag, "known_fake", s), m19, "A") for s in S5]
        keys = sorted(set(g) & set(R[0]))
        assert len(keys) == 200
        tm = {k: (g[k]["home"], g[k]["away"]) for k in keys}
        n, h, a, nc = info_for(keys, tm)
        assert nc == 20
        x = np.array([g[k]["p"] for k in keys])
        rm, fm = mat(R, keys), mat(F, keys)
        print(f"\n{name}: arms trained on 192 matches, seeds {S5[0]}-{S5[-1]}; grid of probe model '{probe}'; real {100 * rm.mean():.1f}, fake {100 * fm.mean():.1f}, gap {100 * (rm.mean() - fm.mean()):+.1f} points")
        print(f"  P(true): mean {x.mean():.3f}, median {np.median(x):.3f}, matches at P >= 0.5: {(x >= .5).sum()}, at P < 0.01: {(x < .01).sum()}, true score outside the 36: {sum(not g[k]['in_grid'] for k in keys)}")
        res[tag] = slope(x, rm, fm, h, a, nc)
        show("  PRIMARY", res[tag])
        keep = np.array([g[k]["in_grid"] for k in keys])
        cl = np.array([keys[i] for i in np.where(keep)[0]])
        n2, h2, a2, nc2 = info_for(list(cl), tm)
        show("  Sensitivity: true score inside the 36 only", slope(x[keep], rm[:, keep], fm[:, keep], h2, a2, nc2, boot=False))
        big = lambda s, c: run(RR / f"r13d/results/{tag}/{c}_s{s}__test_known19.json", m19, "A") if c == "big_known_real" else run(RR / f"r21/results/{tag}/{c}_s{s}__test_known19.json", m19, "A")
        rb = mat([big(s, "big_known_real") for s in S3], keys)
        fb = mat([big(s, "big_known_fake") for s in S3], keys)
        show("  Sensitivity: 2,000-match arms, seeds 42-44", slope(x, rb, fb, h, a, nc, boot=False))
        if tag == "l31i":
            gi = grid("l31i")
            xi = np.array([gi[k]["p"] for k in keys])
            show("  Sensitivity: grid of the Instruct model", slope(xi, rm, fm, h, a, nc, boot=False))
            show("  Same, 2,000-match arms", slope(xi, rb, fb, h, a, nc, boot=False))

    print("\nRaw probability mass on the 36 scores, baseline question, 200 matches, before any normalising:")
    for probe, lab in (("mi", "Mistral-7B-Instruct (the slope's grid)"), ("l31b", "Llama-3.1-8B base (the slope's grid)"), ("l31i", "Llama-3.1-8B-Instruct")):
        g = list(grid(probe).values())
        z = np.array([v["z"] for v in g])
        raw = np.array([v["raw"] for v in g])
        own = np.array([v["own"] for v in g if v["own"] is not None])
        print(f"  {lab:<40} mean {z.mean():.3g}, median {np.median(z):.3g}, min {z.min():.3g}, max {z.max():.3g}; matches with mass >= 0.5: {(z >= .5).sum()}; >= 0.01: {(z >= .01).sum()}")
        print(f"  {'':<40} raw P(true): mean {raw.mean():.3g}, max {raw.max():.3g}; greedy answer stops right after the score: {len(own)} of 200; raw mass of that very cell: median {np.median(own):.3g}, max {own.max():.3g}; top grid cell = greedy score: {sum(v['top_is_greedy'] for v in g)} of 200")
    zm = float(np.mean([v["z"] for v in grid("mi").values()]))
    if zm < 0.01:
        print(f"\nPLAINLY: Mistral's slope rests on almost no probability mass. Its 36 scores hold {zm:.2g} of the probability on average, so its P(true) is a ratio of tiny numbers.")
        print("Its 'one unit of P(true)' is one unit of that ratio, not of the model's probability. Llama's slope has no such problem: about 0.9 of the mass is on the grid.")
        print("Mistral's greedy answers are scores on all 200 matches and stop right after the score on 123, yet the grid gives those same cells near-zero mass. So the grid appears not to describe")
        print("the answer path Mistral writes. Likely cause, NOT verified (no tokenizer on this Mac): r19_audit.py scores '[/INST]h-a</s>' with no separating token. The cause does not change the numbers above.")
        print("The same holds on every form of Mistral's audit, mean raw mass on the 36 scores:")
        for f in sorted((RR / "r19/results/audit").glob("mi__grid_*.json")):
            z = [sum(math.exp(c[2]) for c in o["grid"]) for o in json.load(open(f))]
            print(f"    {f.name[len('mi__grid_'):-len('.json')]:<24} {np.mean(z):.3g}")
    return res


# ---------------------------------------------------------------------------------------------------------------
# B. League Two 2024-25 net unlock
# ---------------------------------------------------------------------------------------------------------------
def part_b():
    print("\n" + "=" * 120)
    print("B. League Two 2024-25 net unlock: (shown - hidden on 2019-20) - (shown - hidden on 2025-26), r18_s.unlock_terms. Five seeds, 200 matches a season. ADDED AFTER THE DATA.")
    five = (("l31i", "Llama-3.1-8B"), ("l3i", "Llama-3-8B"), ("mi", "Mistral-7B"), ("g2i", "Gemma-2-9B"), ("g3i", "Gemma-3-12B"))
    tests = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")
    want = [RR / f"r19/results/{t}/l224_real_s{s}__{x}.json" for t, _ in five for x in tests for s in S5]
    miss = [str(p.relative_to(RR)) for p in want if not p.exists()]
    print(f"Saved outputs: {len(want) - len(miss)} of {len(want)} present.")
    if miss:
        print("Hidden-name evaluations are missing, so this part stops here:", miss)
        return None
    res = {}
    print(f"{'Model':<14} {'19 shown':>9} {'19 hidden':>10} {'25 shown':>9} {'25 hidden':>10} {'drop 19':>8} {'drop 25':>8} {'net':>7}  95% club_t            90% club_t            p       df   no-score %")
    for tag, name in five:
        c0 = list(COUNT["B"])
        rr = {}
        for x in tests:
            pm = meta(f"r7f2/prompts/{x}.jsonl")
            rr[x] = [run(RR / f"r19/results/{tag}/l224_real_s{s}__{x}.json", pm, "B") for s in S5]
            assert all(len(r) == 200 for r in rr[x])
        S, info = [], {}
        for sy, sign in (("19", 1), ("25", -1)):
            t, tm_rows = f"test_known{sy}", meta(f"r7f2/prompts/test_known{sy}.jsonl")
            keys = sorted(set.intersection(*(set(r) for x in (t, t + "_mask") for r in rr[x])))
            assert len(keys) == 200
            info[sy] = info_for(keys, {m["fixture_id"]: (m["home_team"], m["away_team"]) for m in tm_rows})
            assert info[sy][3] == 20
            S += [(sign, "a", sy, mat(rr[t], keys)), (-sign, "a", sy, mat(rr[t + "_mask"], keys))]
        e = club_t(S, info)
        lv = [100 * np.mean([np.mean(list(r.values())) for r in rr[x]]) for x in tests]
        unp = 100 * (COUNT["B"][1] - c0[1]) / (COUNT["B"][0] - c0[0])
        print(f"{name:<14} {lv[0]:9.1f} {lv[1]:10.1f} {lv[2]:9.1f} {lv[3]:10.1f} {lv[0] - lv[1]:+8.1f} {lv[2] - lv[3]:+8.1f} {e['point']:+7.1f}  [{e['ci95'][0]:+6.1f}, {e['ci95'][1]:+6.1f}]      [{e['ci90'][0]:+6.1f}, {e['ci90'][1]:+6.1f}]      {e['p']:.4f}  {e['df']:.1f}  {unp:.2f}")
        res[tag] = e
    return res


# ---------------------------------------------------------------------------------------------------------------
# C. Real minus fake on 2025-26 at 2,000 matches
# ---------------------------------------------------------------------------------------------------------------
ARM = {"KR": "big_known_real", "KF": "big_known_fake", "AR": "big_after_real", "AF": "big_after_fake"}


def big_path(tag, arm, seed, sy, part):
    test = f"test_known{sy}" if part == "200" else f"test_x{sy}"
    if arm[1] == "F":
        return RR / f"r21/results/{tag}/{ARM[arm]}_s{seed}__{test}.json"
    return (RR / "r13d/results" if part == "200" else RR / "r19/results") / tag / f"{ARM[arm]}_s{seed}__{test}.json"


def big(tag, arm, sy):
    a, b = meta(f"r7f2/prompts/test_known{sy}.jsonl"), meta(f"r19/prompts/test_x{sy}.jsonl")
    out = []
    for s in S3:
        d = run(big_path(tag, arm, s, sy, "200"), a, "C")
        d.update(run(big_path(tag, arm, s, sy, "180"), b, "C"))
        assert len(d) == 380
        out.append(d)
    return out


def part_c():
    print("\n" + "=" * 120)
    print("C. Real minus fake, known pool, 2,000 matches, 2025-26 alone, all 380 matches, seeds 42-44. ADDED AFTER THE DATA.")
    teams = {}
    for sy in ("19", "25"):
        for f in (f"r7f2/prompts/test_known{sy}.jsonl", f"r19/prompts/test_x{sy}.jsonl"):
            for m in meta(f):
                assert m["season"] == SEASON[sy] and m["league"] == "Premier League"
                teams.setdefault(sy, {})[m["fixture_id"]] = (m["home_team"], m["away_team"])
    print(f"{'Model':<14} {'real':>6} {'fake':>6} {'R-F':>7}  90% club_t            95% club_t            p       df    90% inside +-5?")
    res, chk = {}, {}
    for tag, name in (("l31i", "Llama-3.1-8B"), ("mi", "Mistral-7B"), ("g3i", "Gemma-3-12B")):
        kr, kf = big(tag, "KR", "25"), big(tag, "KF", "25")
        keys = sorted(set(kr[0]) & set(kf[0]))
        assert len(keys) == 380
        info = {"25": info_for(keys, teams["25"])}
        assert info["25"][3] == 20
        kr_m, kf_m = mat(kr, keys), mat(kf, keys)
        e = club_t([(1, "kr", "25", kr_m), (-1, "kf", "25", kf_m)], info)
        inside = e["ci90"][0] > -5 and e["ci90"][1] < 5
        print(f"{name:<14} {100 * kr_m.mean():6.1f} {100 * kf_m.mean():6.1f} {e['point']:+7.1f}  [{e['ci90'][0]:+6.1f}, {e['ci90'][1]:+6.1f}]      [{e['ci95'][0]:+6.1f}, {e['ci95'][1]:+6.1f}]      {e['p']:.4f}  {e['df']:.1f}  {'yes' if inside else 'NO'}")
        print(f"{'':<14} per seed, real {[round(float(100 * x), 1) for x in kr_m.mean(1)]}, fake {[round(float(100 * x), 1) for x in kf_m.mean(1)]}; se {e['se']:.2f} (club part {e['se_club']:.2f}, club/independent {e['club_over_indep']:.2f})")
        res[tag] = e
        # Check of this file's club_t against the study's: the primary P of round 21, on all four arms and both seasons.
        S, inf = [], {}
        for sy, sign in (("19", 1), ("25", -1)):
            d = {a: big(tag, a, sy) for a in ARM}
            ks = sorted(d["KR"][0])
            inf[sy] = info_for(ks, teams[sy])
            for a, w in (("KR", 1), ("KF", -1), ("AR", -1), ("AF", 1)):
                S.append((sign * w, a, sy, mat(d[a], ks)))
        chk[name] = club_t(S, inf)
    return res, chk


# ---------------------------------------------------------------------------------------------------------------
def main():
    print("ANALYSES ADDED AFTER THE DATA. Descriptive; no pre-committed rule, no multiple-test correction. Saved outputs only; rerun/r22 not read.\n")
    a = part_a()
    b = part_b()
    c, chk = part_c()

    print("\n" + "=" * 120)
    print("Checks against figures already in the notes")
    print(f"  A: no-club OLS slope, 192-match arms, v0: Llama-3.1-8B {a['l31i']['b']:+.1f} (p={a['l31i']['ols_p']:.4f}), Mistral {a['mi']['b']:+.1f}. Round 19's note: +31 (p=0.0015), +13.")
    print("  C: this file's club_t on round 21's primary P. Notes: +22.5 [+14.1, +30.8], +13.0 [+5.2, +20.7], +18.0 [+9.4, +26.5]")
    for k, e in chk.items():
        print(f"     {k:<14} {e['point']:+.1f} [{e['ci95'][0]:+.1f}, {e['ci95'][1]:+.1f}]")
    print("  Answers with no score line, by part:", {k: f"{v[1]} of {v[0]}" for k, v in COUNT.items()})

    print("\nChoices the definitions left open")
    print("  A1. Arms: the 192-match known_real and known_fake arms, five seeds, as round 19's slope. The audit's 200 matches are the only ones with a grid. 2,000-match arms shown as a sensitivity.")
    print("  A2. Llama-3.1-8B's grid: the base model 'l31b', as round 19's slope, although the arms are trained on the Instruct model. Instruct grid shown as a sensitivity.")
    print("  A3. 'Baseline question': form v0 of audit_t19. Style as run: plain with a worked example for l31b, chat for Mistral and the Instruct grid.")
    print("  A4. P(true) = true cell / sum of the 36 cells, as r19_s.grid_p. True score outside the 36 (3 matches) counts as P = 0; dropping them is a sensitivity.")
    print("  A5. y is 100 x (mean real hit - mean fake hit) per match, unweighted OLS with an intercept. No clipping or transformation of P(true).")
    print("  A6. Interval: dyadic sandwich on the slope's scores, G/(G-1), floored at HC1, plus a seed term per arm from per-seed slopes, Satterthwaite: the slope's analogue of club_t.")
    print("      'No seed term' drops the seed term and uses t with 19 df. Pigeonhole: 10,000 draws, weighted OLS each draw, seeds redrawn per arm, percentile interval; an upper bound by r18_s's own note.")
    print("      WARNING on the primary rows: the club variance of the slope came out negative for both models, so the floor binds and their primary interval is in effect independent-match plus seed.")
    print("      A shuffle of y across matches gives a negative value about 3-5% of the time, so this is noise in a 20-club estimate, not a coding fault. The pigeonhole and the drop-one-club range are the club-aware readings there.")
    print("  B1. Scoring: first 'Score:' line, as analysis/r21_verify.py. No-score answers count as misses. Hidden and shown runs matched by fixture id.")
    print("  B2. Seeds 42-46. One adapter's four tests share one seed term, as r18_s.t_based.")
    print("  C1. Real arms from r13d (200) and r19 (180), fake arms from r21. '+-5' read strictly: both ends of the 90% interval inside.")


if __name__ == "__main__":
    main()
