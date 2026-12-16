"""Round-14 S: answers to the third blind review (notes/review_blind3_oct28.md), analysis of saved outputs only.

    python analysis/r14_s.py --repo <football-llm-scaling checkout> --fixtures <API-Football fixtures dir> [--rscript Rscript]

One key per item in analysis/r14_s.json:
  format_unlock   1  exact accuracy with test names shown minus hidden, every arm of all nine models and 5-shot, on
                     2019-20 and on 2025-26 (the after-cutoff control), and the difference of the two; against the
                     odds ceiling.
  recall_gain     2  (Premier League real - reference real), names shown minus hidden, for League Two and 2024-25;
                     seed-aware intervals, Holm over the six knowing models.
  decomposition   3  the real-fake gap split into parts that add up exactly, per model and reference.
  after_cutoff    4  the known-pool gain on 2025-26 per model and pooled, with +-5 and +-3 verdicts.
  result_level    5  item 1 for the stated result and the score-line result.
  thresholds      6  the knowing-model classification at P(true) 0.3/0.5/0.7 and 5/10/20% of matches, and the
                     cross-model correlation at each P threshold (the git dating is in notes/predictions_r14_S.md).
  team_mixed      7  the headline contrasts refitted with crossed random effects for match, home team, away team
                     and adapter (analysis/r14_s_glmer.R), and with club-specific real-fake slopes.
  clock           8  does training on 2024-25 shift which period the model draws on? Wrong answers against the same
                     fixture's score in other seasons, accuracy on test pairings that were in the 2024-25 pool, and
                     the predicted score distributions.
Seed-aware intervals resample adapters (seeds) and test matches as round 11 does; a within-adapter difference (names
shown minus hidden) resamples each adapter's pair together.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import r10_s
import r12_s
import r13_s
from r10_s import MODELS, NEW, OLD, contrast, hit, runs
from r11_s import matrix
from r13_s import arm, hier_p, icl_rows, inside, pm_ci90, pool24
from rerun_numbers import RR, boot_ci, exact_flip_p, load_rows

HERE = Path(__file__).resolve().parent
MM = RR / "r14s" / "mm"
B = 10_000
NINE = tuple(MODELS) + ("q7i", "q14i", "q3")
SMALL = ("l31i", "l3i", "mi", "g2i", "g3i")
METRICS = ("exact", "result_first", "score_first")


# ---------------------------------------------------------------------------------------------------------------
# Shared pieces
# ---------------------------------------------------------------------------------------------------------------
def cells(tag):
    c = ["known_real", "known_fake", "unknown_real", "unknown_fake", "knownmask_real", "knownmask_fake"]
    if tag in MODELS:
        c += [f"{pool24(tag)}_real", f"{pool24(tag)}_fake"]
    return c


def paired(tag, cell, a, b):
    """Runs of one arm on tests a and b with the same seeds (five if both exist, else three)."""
    for seeds in (OLD + NEW, OLD):
        ra, rb = arm(tag, cell, a, seeds), arm(tag, cell, b, seeds)
        if ra and rb:
            return ra, rb, seeds
    return None, None, ()


def keys_of(*rs):
    return sorted(set.intersection(*(set(r) for x in rs for r in x)))


def within(ra, rb, metric, keys):
    """seeds x matches matrix of (test a - test b) for the same adapters."""
    return matrix(ra, keys, metric) - matrix(rb, keys, metric)


def summ(draws, point):
    k = min(int((draws <= 0).sum()), int((draws >= 0).sum()))
    return {"point": 100 * float(point), "ci95": [100 * float(x) for x in np.percentile(draws, [2.5, 97.5])],
            "ci90": [100 * float(x) for x in np.percentile(draws, [5, 95])], "p_boot_plus1": min(1.0, 2 * (k + 1) / (B + 1))}


def boot_did(d1, d2, seed=0):
    """Seed-aware interval of mean(d1) - mean(d2): two within-adapter difference matrices of the same adapters on two
    tests with different matches; the adapters are resampled together, each test's matches separately."""
    rng = np.random.default_rng(seed)
    s, n1, n2 = d1.shape[0], d1.shape[1], d2.shape[1]
    draws = np.empty(B)
    for b in range(B):
        si = rng.integers(0, s, s)
        draws[b] = d1[si][:, rng.integers(0, n1, n1)].mean() - d2[si][:, rng.integers(0, n2, n2)].mean()
    return summ(draws, d1.mean() - d2.mean())


def boot_icl(d, seed=0):
    """Match bootstrap for a single run (5-shot): d is a vector of per-match differences."""
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    draws = d[rng.integers(0, len(d), (B, len(d)))].mean(1)
    return summ(draws, d.mean())


def ceiling():
    c = json.load(open(HERE / "r12_s.json"))["ceiling"]
    return {t: {"expected": [c[t][m]["expected_acc_modal_pct"] for m in ("poisson", "dixon_coles")],
                "realised": [c[t][m]["realised_acc_modal_pct"] for m in ("poisson", "dixon_coles")]} for t in c}


# ---------------------------------------------------------------------------------------------------------------
# 1 and 5. Names shown minus hidden, before and after the cutoff
# ---------------------------------------------------------------------------------------------------------------
def unlock(metrics):
    out = {}
    ceil = ceiling()
    top = max(ceil["test_known19"]["realised"])
    for tag in NINE:
        for cell in cells(tag):
            a19, m19, s19 = paired(tag, cell, "test_known19", "test_known19_mask")
            a25, m25, s25 = paired(tag, cell, "test_known25", "test_known25_mask")
            if not a19:
                continue
            k19 = keys_of(a19, m19)
            e = out.setdefault(tag, {})[cell] = {"n_seeds_19": len(s19), "n_seeds_25": len(s25)}
            for metric in metrics:
                d19 = within(a19, m19, metric, k19)
                r = e[metric] = {"named_19": 100 * float(matrix(a19, k19, metric).mean()), "hidden_19": 100 * float(matrix(m19, k19, metric).mean()),
                                 "shown_minus_hidden_19": hier_p([(1, d19)])}
                if metric == "exact":
                    r["named_19_minus_ceiling"] = r["named_19"] - top
                if a25:
                    k25 = keys_of(a25, m25)
                    d25 = within(a25, m25, metric, k25)
                    # The before-minus-after interval needs the same adapters on both tests: use the 2025-26 seeds.
                    d19s = d19 if s25 == s19 else within(arm(tag, cell, "test_known19", s25), arm(tag, cell, "test_known19_mask", s25), metric, k19)
                    r.update(named_25=100 * float(matrix(a25, k25, metric).mean()), hidden_25=100 * float(matrix(m25, k25, metric).mean()),
                             shown_minus_hidden_25=hier_p([(1, d25)]), before_minus_after=boot_did(d19s, d25),
                             seeds_before_minus_after=len(s25))
        icl = {t: icl_rows(tag, t) for t in ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")}
        if icl["test_known19"] and icl["test_known19_mask"]:
            e = out.setdefault(tag, {})["5_shot"] = {}
            for metric in metrics:
                d = {}
                for t in ("19", "25"):
                    a, m = icl[f"test_known{t}"], icl[f"test_known{t}_mask"]
                    if a and m:
                        ks = keys_of(a, m)
                        d[t] = [hit(a[0][k], metric) - hit(m[0][k], metric) for k in ks]
                r = e[metric] = {}
                for t, v in d.items():
                    r[f"shown_minus_hidden_{t}"] = {**boot_icl(v), "p_flip": exact_flip_p(v)}
                    r[f"named_{t}"] = 100 * float(np.mean([hit(icl[f'test_known{t}'][0][k], metric) for k in keys_of(icl[f'test_known{t}'])]))
                if len(d) == 2:
                    rng = np.random.default_rng(0)
                    a, b = np.asarray(d["19"], float), np.asarray(d["25"], float)
                    draws = a[rng.integers(0, len(a), (B, len(a)))].mean(1) - b[rng.integers(0, len(b), (B, len(b)))].mean(1)
                    r["before_minus_after"] = summ(draws, a.mean() - b.mean())
    out["_ceiling"] = {**ceil, "used": top}
    # Summary: real arms trained on a pool that is not the known one, named 2019-20 above the ceiling and unlocked.
    rows = []
    for tag in NINE:
        for cell, v in out.get(tag, {}).items():
            if "exact" in v and "before_minus_after" in v["exact"]:
                x = v["exact"]
                rows.append((tag, cell, x["named_19"], x["shown_minus_hidden_19"]["point"], x["shown_minus_hidden_19"]["ci95"][0] > 0,
                             x["before_minus_after"]["point"], x["before_minus_after"]["ci95"][0] > 0))
    out["_summary"] = {"arms": len(rows), "above_ceiling": sum(r[2] > top for r in rows),
                       "above_ceiling_and_unlock_beyond_after_cutoff": sum(r[2] > top and r[6] for r in rows),
                       "by_arm": {f"{r[0]} {r[1]}": {"named_19": r[2], "unlock_19": r[3], "unlock_minus_after_cutoff": r[5],
                                                     "above_ceiling": r[2] > top, "did_ci95_above_0": r[6]} for r in rows}}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 2. Recall-specific known-pool gain
# ---------------------------------------------------------------------------------------------------------------
def refs(tag):
    return {"league_two": "unknown_real", "2024_25": f"{pool24(tag)}_real"}


def recall_gain():
    out = {"league_two": {}, "2024_25": {}}
    for tag in MODELS:
        kr, krm, _ = paired(tag, "known_real", "test_known19", "test_known19_mask")
        for name, cell in refs(tag).items():
            rr, rrm, _ = paired(tag, cell, "test_known19", "test_known19_mask")
            ks = keys_of(kr, krm, rr, rrm)
            x = contrast([(1, kr), (-1, krm), (-1, rr), (1, rrm)], "exact")
            out[name][tag] = {"per_match": x, "seed_aware": hier_p([(1, within(kr, krm, "exact", ks)), (-1, within(rr, rrm, "exact", ks))]),
                              "names_shown_gain": contrast([(1, kr), (-1, rr)], "exact", ci=False)["diff_pts"],
                              "names_hidden_gain": contrast([(1, krm), (-1, rrm)], "exact", ci=False)["diff_pts"],
                              "note": "the 70B knows League Two" if (tag == "l70i" and name == "league_two") else None}
    for name in ("league_two", "2024_25"):
        r = out[name]
        out[f"holm_{name}"] = {"seed_aware": r13_s.holm({t: v["seed_aware"]["p_boot_plus1"] for t, v in r.items()}),
                               "per_match": r13_s.holm({t: v["per_match"]["p"] for t, v in r.items()})}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 3. Decomposition of the gap
# ---------------------------------------------------------------------------------------------------------------
def decomposition():
    """gap = known-pool gain + format unlock + floor, and (the review's split) gap = known-pool gain + reference twin
    + fake-score loss, where fake-score loss = reference fake's unlock - known fake's unlock + fake floor difference.
    All on Premier League 2019-20, the same matches and seeds."""
    out = {}
    for tag in MODELS:
        kr, krm, _ = paired(tag, "known_real", "test_known19", "test_known19_mask")
        kf, kfm, _ = paired(tag, "known_fake", "test_known19", "test_known19_mask")
        res = out[tag] = {}
        for name, cell in refs(tag).items():
            rr, rrm, _ = paired(tag, cell, "test_known19", "test_known19_mask")
            rf, rfm, _ = paired(tag, cell.replace("_real", "_fake"), "test_known19", "test_known19_mask")
            ks = keys_of(kr, krm, kf, kfm, rr, rrm, rf, rfm)
            M = lambda rs: matrix(rs, ks, "exact")
            p = lambda terms: hier_p(terms)
            parts = {"gap": p([(1, M(kr)), (-1, M(kf))]),
                     "known_pool_gain": p([(1, M(kr)), (-1, M(rr))]),
                     "format_unlock": p([(1, M(rr) - M(rrm))]),
                     "floor": p([(1, M(rrm)), (-1, M(kf))]),
                     "reference_twin": p([(1, M(rr)), (-1, M(rf))]),
                     "fake_score_loss": p([(1, M(rf)), (-1, M(kf))]),
                     "reference_fake_unlock": p([(1, M(rf) - M(rfm))]),
                     "known_fake_unlock": p([(1, M(kf) - M(kfm))]),
                     "fake_floor_difference": p([(1, M(rfm)), (-1, M(kfm))])}
            pt = {k: v["point"] for k, v in parts.items()}
            parts["_checks"] = {"gain+unlock+floor-gap": pt["known_pool_gain"] + pt["format_unlock"] + pt["floor"] - pt["gap"],
                                "gain+twin+loss-gap": pt["known_pool_gain"] + pt["reference_twin"] + pt["fake_score_loss"] - pt["gap"],
                                "loss-(rf_unlock-kf_unlock+fake_floor)": pt["fake_score_loss"] - (pt["reference_fake_unlock"] - pt["known_fake_unlock"] + pt["fake_floor_difference"]),
                                "n": len(ks)}
            res[name] = parts
    return out


# ---------------------------------------------------------------------------------------------------------------
# 4. The known-pool gain after the cutoff
# ---------------------------------------------------------------------------------------------------------------
def after_cutoff():
    out = {}
    for name in ("league_two", "2024_25"):
        res = out[name] = {}
        pool = []
        for tag in MODELS:
            if name == "league_two" and tag == "l70i":
                continue
            kr = arm(tag, "known_real", "test_known25", OLD + NEW)
            rr = arm(tag, refs(tag)[name], "test_known25", OLD + NEW)
            terms = [(1, kr), (-1, rr)]
            m = r13_s.mats(terms)
            sa, pm = hier_p(m), pm_ci90(terms)
            res[tag] = {"point": contrast(terms, "exact", ci=False)["diff_pts"], "per_match_p": contrast(terms, "exact", ci=False)["p"],
                        "ci90_per_match": pm, "seed_aware": sa,
                        "equivalent": {f"+-{x}": {"per_match": inside(pm, x), "seed_aware": inside(sa["ci90"], x)} for x in (5, 3)}}
            pool.append((tag, m))
        for label, members in (("pooled_7_12B", [x for x in pool if x[0] in SMALL]), ("pooled_all", pool)):
            ks_n = members[0][1][0][1].shape[1]
            rng = np.random.default_rng(1)
            draws = np.empty(B)
            for b in range(B):
                ks = rng.integers(0, ks_n, ks_n)
                draws[b] = np.mean([a[rng.integers(0, a.shape[0], a.shape[0])][:, ks].mean() - c[rng.integers(0, c.shape[0], c.shape[0])][:, ks].mean()
                                    for _, ((_, a), (_, c)) in members])
            point = np.mean([a.mean() - c.mean() for _, ((_, a), (_, c)) in members])
            s = summ(draws, point)
            res[label] = {**s, "models": [t for t, _ in members],
                          "equivalent": {f"+-{x}": inside(s["ci90"], x) for x in (5, 3)}}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 6. Thresholds
# ---------------------------------------------------------------------------------------------------------------
def thresholds():
    og = json.load(open(HERE / "r12_s.json"))["ogrid"]
    pf = {lab: (f, pr) for lab, f, pr in r12_s.probe_files()}

    def P(label, ogkey):
        f, pr = pf[label]
        p = {k: x for k, (x, _) in r12_s.ptrue(f, pr).items()}
        for r in og.get(ogkey, []):
            p[r["fixture_id"]] = r["p_true_100"]
        return p
    pools = {t: P(f"r8h1 {t} known_pool", f"{t} r8h1_known_pool") for t in r12_s.EIGHT}
    pools["l70i"] = P("r8h3 llama70b train_known", "l70i r8h3_train_known")
    unknown = {t: P(f"r8h1 {t} unknown_pool", "-") for t in r12_s.EIGHT}
    unknown["l70i"] = P("r8h3 llama70b train_unknown", "-")
    share = {t: {str(c): sum(x >= c for x in p.values()) / len(p) for c in (0.3, 0.5, 0.7)} for t, p in pools.items()}
    share_u = {t: {str(c): sum(x >= c for x in p.values()) / len(p) for c in (0.3, 0.5, 0.7)} for t, p in unknown.items()}
    knowing = {f"P>={c} share>={s}": sorted(t for t in pools if share[t][str(c)] >= s) for c in (0.3, 0.5, 0.7) for s in (0.05, 0.10, 0.20)}
    knowing_u = {f"P>={c} share>={s}": sorted(t for t in unknown if share_u[t][str(c)] >= s) for c in (0.3, 0.5, 0.7) for s in (0.05, 0.10, 0.20)}
    h1 = json.load(open(HERE / "r8_h1.json"))
    twin = {t: h1[t]["tests"]["test_known19"]["twin_known"]["exact"]["diff_pts"] for t in r12_s.EIGHT}
    twin["l70i"] = contrast([(1, runs("l70i", "known_real", "test_known19", OLD)), (-1, runs("l70i", "known_fake", "test_known19", OLD))], "exact", ci=False)["diff_pts"]
    corr = {}
    for c in (0.3, 0.5, 0.7):
        for label, ms in (("eight", r12_s.EIGHT), ("nine_with_70B", r12_s.EIGHT + ("l70i",))):
            corr[f"P>={c} {label}"] = r12_s.spearman_exact([share[t][str(c)] for t in ms], [twin[t] for t in ms]) if len(ms) <= 8 else \
                spearman_perm([share[t][str(c)] for t in ms], [twin[t] for t in ms])
        knowers = [t for t in r12_s.EIGHT + ("l70i",) if share[t]["0.5"] >= 0.10]
        corr[f"P>={c} knowing_only"] = spearman_perm([share[t][str(c)] for t in knowers], [twin[t] for t in knowers])
    return {"known_pool_share": share, "league_two_pool_share": share_u, "knowing_models": knowing, "knowing_league_two": knowing_u,
            "twin_3_seeds": twin, "correlation": corr}


def spearman_perm(x, y, n=200_000, seed=0):
    """Spearman's rho with a Monte Carlo permutation p (nine models have 362,880 orderings; exact for <= 8)."""
    from scipy import stats
    if len(x) <= 8:
        return r12_s.spearman_exact(x, y)
    rho = stats.spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    y = np.asarray(y, float)
    hits = sum(abs(stats.spearmanr(x, rng.permutation(y)).statistic) >= abs(rho) - 1e-12 for _ in range(20_000))
    return {"rho": float(rho), "p_perm": (hits + 1) / 20_001, "n": len(x)}


# ---------------------------------------------------------------------------------------------------------------
# 7. Team clustering (exported here, fitted in R)
# ---------------------------------------------------------------------------------------------------------------
def team_export():
    MM.mkdir(parents=True, exist_ok=True)
    meta = {}
    for t in ("test_known19", "test_known25"):
        for line in open(RR / "r7f2" / "prompts" / f"{t}.jsonl"):
            m = json.loads(line)["metadata"]
            meta[m["fixture_id"]] = (m["home_team"], m["away_team"])
    spec = []

    def write(ds, arms, real=False):
        with open(MM / f"{ds}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["arm", "seed", "adapter", "match", "home", "away", "y"] + (["real"] if real else []))
            for name, rs, seeds in arms:
                for s, r in zip(seeds, rs):
                    for k, row in r.items():
                        h, a = meta[k]
                        w.writerow([name, s, f"{name}_{s}", k, h, a, hit(row, "exact")] + ([int(name == "known_real")] if real else []))

    def con(ds, form, name, weights):
        spec.extend((ds, form, name, f"arm{a}" if a != "real" else "real", wt) for a, wt in weights.items())

    for tag in MODELS:
        p24 = pool24(tag)
        arms = []
        for c in ("known_real", "known_fake", "unknown_real", "unknown_fake", "knownmask_real", "knownmask_fake", f"{p24}_real", f"{p24}_fake"):
            rs, seeds = r13_s.arm_seeds(tag, c, "test_known19")
            if rs:
                arms.append((c.replace(p24, "p24"), rs, seeds))
        have = {a[0] for a in arms}
        ds = f"main19_{tag}"
        write(ds, arms)
        con(ds, "teams", "gap", {"known_real": 1, "known_fake": -1})
        con(ds, "teams", "interaction_league_two", {"known_real": 1, "known_fake": -1, "unknown_real": -1, "unknown_fake": 1})
        con(ds, "teams", "interaction_2024_25", {"known_real": 1, "known_fake": -1, "p24_real": -1, "p24_fake": 1})
        con(ds, "teams", "adds_league_two", {"known_real": 1, "unknown_real": -1})
        con(ds, "teams", "adds_same_league", {"known_real": 1, "p24_real": -1})
        con(ds, "teams", "lowers_league_two", {"unknown_fake": 1, "known_fake": -1})
        if "knownmask_real" in have:
            con(ds, "teams", "name_effect", {"known_real": 1, "knownmask_real": -1})
        for t, lab in (("test_known19", "19"), ("test_known25", "25")):
            ds = f"gap{lab}_{tag}"
            write(ds, [(c, *r13_s.arm_seeds(tag, c, t)) for c in ("known_real", "known_fake")], real=True)
            con(ds, "teams", "gap", {"known_real": 1, "known_fake": -1})
            con(ds, "slopes", "gap", {"real": 1})
    with open(MM / "spec.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "form", "contrast", "coef", "weight"])
        w.writerows(spec)


def team_read():
    res = {}
    for r in csv.DictReader(open(MM / "glmer_contrasts.csv")):
        num = lambda v: None if v in ("NA", "") else float(v)
        res.setdefault(r["dataset"], {}).setdefault(r["form"], {})[r["contrast"]] = {
            **{k: num(r[k]) for k in ("est", "se", "z", "p")}, "singular": r["singular"] == "TRUE", "warn": r["warn"]}
    sds = {}
    for r in csv.DictReader(open(MM / "glmer_re.csv")):
        sds.setdefault(r["dataset"], {}).setdefault(r["form"], {})[r["grp"]] = float(r["sd"])
    prev = json.load(open(HERE / "r13_s.json"))["mixed"]["contrasts"]
    cmp = {}
    for ds, forms in res.items():
        if ds.startswith("main19"):
            for c, v in forms["teams"].items():
                old = prev[ds]["adapter"].get(c, {})
                cmp[f"{ds} {c}"] = {"match_adapter_only": {"est": old.get("est"), "p": old.get("p")}, "with_teams": {"est": v["est"], "p": v["p"]}}
        else:
            cmp[f"{ds} gap"] = {"with_teams": forms["teams"]["gap"], "with_team_slopes": forms["slopes"]["gap"]}
    return {"fits": res, "random_effect_sds": sds, "compare": cmp, "tool": "R 4.5.2, lme4 2.1.0 glmer (binomial, Laplace, bobyqa)"}


# ---------------------------------------------------------------------------------------------------------------
# 8. Does training on 2024-25 set the clock?
# ---------------------------------------------------------------------------------------------------------------
def clock(fixtures):
    scores = {}
    for f in sorted(Path(fixtures).glob("L39_S20*.json")):
        season = int(f.stem.split("_S")[1])
        for x in json.load(open(f))["response"]:
            g = x["score"]["fulltime"]
            if g["home"] is None:
                continue
            scores.setdefault(season, {})[(x["teams"]["home"]["name"], x["teams"]["away"]["name"])] = (g["home"], g["away"])
    meta = {m["fixture_id"]: m for m in (json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / "test_known19.jsonl"))}
    pair = {k: (m["home_team"], m["away_team"]) for k, m in meta.items()}
    trained24 = {(m["home_team"], m["away_team"]) for m in (json.loads(l)["metadata"] for l in open(RR / "r9g" / "prompts" / "train_post24_real.jsonl"))}
    pool2425 = Counter(tuple(int(v) for v in json.loads(l)["metadata"]["score"].split("-")) for l in open(RR / "r9g" / "prompts" / "train_post24_real.jsonl"))
    pool16 = Counter(tuple(int(v) for v in json.loads(l)["metadata"]["score"].split("-")) for l in open(RR / "r7f2" / "prompts" / "train_known_real.jsonl"))
    test19 = Counter(tuple(int(v) for v in m["score"].split("-")) for m in meta.values())
    eras = {"before_2019": range(2010, 2019), "2020_23": range(2020, 2024), "2024": range(2024, 2025)}
    rng = random.Random(0)
    others = {k: rng.sample([j for j in pair if j != k], 20) for k in pair}
    out = {"n_test_pairings_in_2024_25_pool": sum(pair[k] in trained24 for k in pair), "seasons": sorted(scores)}
    tv = lambda c1, c2: 0.5 * sum(abs(c1[s] / sum(c1.values()) - c2[s] / sum(c2.values())) for s in set(c1) | set(c2))
    mean_goals = lambda c: sum((h + a) * v for (h, a), v in c.items()) / sum(c.values())
    out["score_distributions"] = {"mean_goals": {"pool_2016_18": mean_goals(pool16), "pool_2024_25": mean_goals(pool2425), "test_2019_20": mean_goals(test19)},
                                  "tv_pool_2024_25_vs_test_2019_20": tv(pool2425, test19), "tv_pool_2016_18_vs_test_2019_20": tv(pool16, test19)}
    arms = {}
    for tag in MODELS:
        p = pool24(tag)
        for cell in ("known_real", "unknown_real", f"{p}_real", "known_fake", "unknown_fake", f"{p}_fake"):
            rs, seeds = r13_s.arm_seeds(tag, cell, "test_known19")
            if rs:
                arms[(tag, cell.replace(p, "2024_25"))] = rs
    res = out["arms"] = {}
    for (tag, cell), rs in arms.items():
        rows = [(k, r[k]) for r in rs for k in r]
        wrong = [(k, x) for k, x in rows if x["g"] is not None and x["g"] != x["gt"]]
        e = {"n_answers": len(rows), "n_wrong": len(wrong)}
        for era, ss in eras.items():
            same = [int(x["g"] == scores[s][pair[k]]) for k, x in wrong for s in ss if s in scores and pair[k] in scores[s]]
            plac = [int(x["g"] == scores[s][pair[j]]) for k, x in wrong for s in ss if s in scores for j in others[k] if pair[j] in scores[s]]
            e[era] = {"same_fixture_rate": 100 * float(np.mean(same)) if same else None, "other_fixture_rate": 100 * float(np.mean(plac)) if plac else None,
                      "excess": 100 * (float(np.mean(same)) - float(np.mean(plac))) if same and plac else None, "n_same": len(same)}
        ans = Counter(x["g"] for _, x in rows if x["g"] is not None)
        e["answer_mean_goals"] = mean_goals(ans)
        e["tv_answers_vs_pool_2024_25"] = tv(ans, pool2425)
        e["tv_answers_vs_test_2019_20"] = tv(ans, test19)
        e["tv_answers_vs_pool_2016_18"] = tv(ans, pool16)
        ins = [k for k in pair if pair[k] in trained24]
        e["exact_on_pairings_in_2024_25_pool"] = 100 * float(np.mean([x["g"] == x["gt"] for k, x in rows if k in set(ins)]))
        e["exact_on_other_pairings"] = 100 * float(np.mean([x["g"] == x["gt"] for k, x in rows if k not in set(ins)]))
        e["answers_equal_2024_25_pool_score_of_same_pairing"] = 100 * float(np.mean(
            [x["g"] == scores[2024][pair[k]] for k, x in rows if k in set(ins) and pair[k] in scores.get(2024, {})])) if ins else None
        res[f"{tag} {cell}"] = e
    # Paired contrasts on the pairings that were in the 2024-25 pool, against the League Two real arm.
    ins = {k for k in pair if pair[k] in trained24}
    out["deficit_by_pairing"] = {}
    for tag in MODELS:
        p = pool24(tag)
        pr, ur = r13_s.arm_seeds(tag, f"{p}_real", "test_known19")[0], r13_s.arm_seeds(tag, "unknown_real", "test_known19")[0]
        if tag == "l70i" or not (pr and ur):
            continue
        out["deficit_by_pairing"][tag] = {"in_pool": contrast([(1, pr), (-1, ur)], "exact", keys=ins),
                                         "not_in_pool": contrast([(1, pr), (-1, ur)], "exact", keys=set(pair) - ins)}
    return out


# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--fixtures", type=Path, required=True)
    ap.add_argument("--rscript", default="Rscript")
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    path = HERE / "r14_s.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    only = set(args.only.split(",")) if args.only else None
    sections = {"format_unlock": lambda: unlock(("exact",)), "recall_gain": recall_gain, "decomposition": decomposition,
                "after_cutoff": after_cutoff, "result_level": lambda: unlock(("result_first", "score_first", "stated")),
                "thresholds": thresholds, "clock": lambda: clock(args.fixtures)}
    for name, f in sections.items():
        if only is None or name in only:
            out[name] = f()
            print(name, "done", flush=True)
            path.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    if only is None or "team_mixed" in only:
        team_export()
        subprocess.run([args.rscript, str(HERE / "r14_s_glmer.R"), str(MM)], check=True)
        out["team_mixed"] = team_read()
        print("team_mixed done", flush=True)
    path.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
