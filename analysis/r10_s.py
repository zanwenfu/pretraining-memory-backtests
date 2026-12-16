"""Round-10 S: the main 2x2 with five seeds (42-46), the Holm-corrected family of confirmatory tests, and Pinnacle odds.

    python analysis/r10_s.py --repo <football-llm-scaling checkout>

Seeds 42-44 are the earlier rounds' files: round 7 (Llama-3.1-8B's four cells), round 8 H1 (Llama-3-8B, Mistral-7B,
Gemma-2-9B, Gemma-3-12B, and every model's names-hidden cells), round 8 H3 (Llama-3.1-70B) and round 9 G (70B on the
Premier League 2024-25 pool). Seeds 45-46 are rerun/r10s/results/<tag>/ (copied from the cluster). Tests are the
round-7 prompts. The family of tests and the predictions were fixed in notes/predictions_r10_S.md before any job.

Contrasts pool the seeds per match. When the arms have different seed counts (five against three), each arm's per-match
sum is scaled to the least common multiple so the per-match differences stay integers for the exact sign-flip test;
the point estimate is the difference of the arms' mean rates. Writes analysis/r10_s.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path

from bookmaker_baseline import NAMES, ODDS, OUTCOMES, SOURCES, TESTS as ODDS_TESTS, rps
from r9_g import climatology, grid_scores
from r9_g2 import paired_cont, rps3
from rerun_numbers import RR, boot_ci, correct, exact_flip_p, load_rows

HERE = Path(__file__).resolve().parent
P7 = "r7f2/prompts"
OLD, NEW = (42, 43, 44), (45, 46)
MODELS = {"l31i": "Llama-3.1-8B", "l3i": "Llama-3-8B", "mi": "Mistral-7B", "g2i": "Gemma-2-9B", "g3i": "Gemma-3-12B",
          "l70i": "Llama-3.1-70B"}
MAIN = ("known_real", "known_fake", "unknown_real", "unknown_fake")
PARSE = None


def old_dir(tag, cell):
    """Where seeds 42-44 of a cell live."""
    if tag == "l70i":
        return RR / "r9g" / "results" / "l70i" if cell.startswith("post24") else RR / "r8h3" / "results"
    if tag == "l31i" and not cell.startswith("knownmask"):
        return RR / "r7f2" / "results"
    return RR / "r8h1" / "results" / tag


def runs(tag, cell, test, seeds):
    """[{match: row}] for the given seeds, or None if any file is missing."""
    out = []
    for s in seeds:
        f = (old_dir(tag, cell) if s in OLD else RR / "r10s" / "results" / tag) / f"{cell}_s{s}__{test}.json"
        if not f.exists():
            return None
        out.append({r["match"]: r for r in load_rows(f, f"{P7}/{test}.jsonl", PARSE)})
    return out


def hit(r, metric):
    return int(r["g"] == r["gt"]) if metric == "exact" else int(correct(r, metric))


def contrast(terms, metric, keys=None, ci=True):
    """terms: [(sign, runs)]. Per match, sum of sign * (that arm's mean over its runs), scaled to integers. ci=False skips
    the bootstrap (the Pinnacle comparisons over every arm, where only the point estimate and p are reported)."""
    common = set.intersection(*(set(x) for _, rs in terms for x in rs))
    ks = sorted(common & set(keys)) if keys is not None else sorted(common)
    if not ks:
        return None
    L = math.lcm(*(len(rs) for _, rs in terms))
    d = [sum(sign * (L // len(rs)) * sum(hit(r[k], metric) for r in rs) for sign, rs in terms) for k in ks]
    denom = L * len(ks)
    rate = lambda rs: 100 * sum(hit(r[k], metric) for r in rs for k in ks) / (len(rs) * len(ks))
    return {"diff_pts": 100 * sum(d) / denom, "p": exact_flip_p(d), "ci95": boot_ci(d, denom) if ci else None, "n": len(ks),
            "rates": [rate(rs) for _, rs in terms]}


def equivalence(x, d_terms, margin=5.0, b=10_000, seed=0):
    """Adds the 90% bootstrap interval and the TOST verdict (inside +-margin points) to a contrast, as r9_g.py does."""
    common = sorted(set.intersection(*(set(r) for _, rs in d_terms for r in rs)))
    L = math.lcm(*(len(rs) for _, rs in d_terms))
    d = [sum(sign * (L // len(rs)) * sum(hit(r[k], "exact") for r in rs) for sign, rs in d_terms) for k in common]
    rng, n = random.Random(seed), len(d)
    means = sorted(100 * sum(d[rng.randrange(n)] for _ in range(n)) / (L * n) for _ in range(b))
    x["ci90"] = [means[int(0.05 * b)], means[int(0.95 * b) - 1]]
    x["equivalent_5pts"] = -margin < x["ci90"][0] and x["ci90"][1] < margin
    return x


def interaction(c, metric="exact"):
    return contrast([(1, c["known_real"]), (-1, c["known_fake"]), (-1, c["unknown_real"]), (1, c["unknown_fake"])], metric)


def elo(test):
    out = {}
    for line in open(RR / P7 / f"{test}.jsonl"):
        m = json.loads(line)["metadata"]
        pick = "home_win" if m["elo_h"] + 60 >= m["elo_a"] else "away_win"
        out[m["fixture_id"]] = {"y": m["result"], "t": pick, "s": pick, "g": None, "gt": None}
    return [out]


def market(test, cols):
    """{fixture_id: (favourite, (pH, pD, pA), result)} for the test matches that have all three closing odds in cols."""
    rows = {}
    for r in csv.DictReader(open(ODDS / ODDS_TESTS[test] / "E0.csv", encoding="utf-8-sig")):
        d, m, y = r["Date"].split("/")
        key = (f"{y if len(y) == 4 else '20' + y}-{m}-{d}", NAMES.get(r["HomeTeam"], r["HomeTeam"]),
               NAMES.get(r["AwayTeam"], r["AwayTeam"]))
        rows[key] = (r, f"{r['FTHG']}-{r['FTAG']}")
    out = {}
    for line in open(RR / P7 / f"{test}.jsonl"):
        m = json.loads(line)["metadata"]
        r, score = rows[(m["date"], m["home_team"], m["away_team"])]
        assert score == m["score"], (m, score)
        if not all(r[c].strip() for c in cols):
            continue
        odds = [float(r[c]) for c in cols]
        inv = [1 / o for o in odds]
        out[m["fixture_id"]] = (OUTCOMES[odds.index(min(odds))], tuple(v / sum(inv) for v in inv), m["result"])
    return out


def fav_rows(mk):
    return [{k: {"y": y, "t": f, "s": f, "g": None, "gt": None} for k, (f, _, y) in mk.items()}]


def holm(family, alpha=0.05):
    """family: {name: p}. Holm step-down adjusted p-values and decisions."""
    order = sorted(family, key=family.get)
    m, run, out = len(order), 0.0, {}
    for i, name in enumerate(order):
        run = max(run, min(1.0, (m - i) * family[name]))
        out[name] = {"p": family[name], "p_holm": run, "reject": run < alpha}
    return out


def headline(tag):
    """3-seed and 5-seed numbers for one model on every test."""
    unknown = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
    out = {}
    for test in ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask"):
        res = out[test] = {}
        for label, seeds in (("3", OLD), ("5", OLD + NEW)):
            c = {cell: runs(tag, cell, test, seeds) for cell in MAIN + (("post24_real", "post24_fake") if tag == "l70i" else ())}
            if not all(c[x] for x in MAIN):
                continue
            r = res[label] = {"cells": {cell: 100 * sum(hit(x, "exact") for run in rs for x in run.values())
                                        / sum(len(run) for run in rs) for cell, rs in c.items() if rs}}
            r["twin_known"] = contrast([(1, c["known_real"]), (-1, c["known_fake"])], "exact")
            if test.startswith("test_known25"):
                equivalence(r["twin_known"], [(1, c["known_real"]), (-1, c["known_fake"])])
            r["twin_unknown"] = contrast([(1, c["unknown_real"]), (-1, c["unknown_fake"])], "exact")
            r["interaction"] = interaction(c)
            if tag == "l70i" and c["post24_real"] and c["post24_fake"]:
                r["twin_post24"] = contrast([(1, c["post24_real"]), (-1, c["post24_fake"])], "exact")
                r["interaction_post24"] = interaction({**c, "unknown_real": c[unknown[0]], "unknown_fake": c[unknown[1]]})
            r["known_real_vs_elo"] = {m: contrast([(1, c["known_real"]), (-1, elo(test))], m) for m in ("score_first", "result_first")}
            if test in ODDS_TESTS:
                fav = fav_rows(market(test, ("AvgCH", "AvgCD", "AvgCA")))
                r["known_real_vs_favourite"] = {m: contrast([(1, c["known_real"]), (-1, fav)], m) for m in ("score_first", "result_first")}
            if tag != "l70i" and (km := runs(tag, "knownmask_real", test, OLD)):
                r["named_vs_masked_training_real"] = contrast([(1, c["known_real"]), (-1, km)], "exact")
    return out


def pinnacle(out):
    """Pinnacle against average closing odds: favourite, market RPS, and every arm's paired comparison with each."""
    res = {}
    for test in ("test_known19", "test_known25"):
        avg, pin = market(test, ("AvgCH", "AvgCD", "AvgCA")), market(test, ("PSCH", "PSCD", "PSCA"))
        ks = sorted(pin)
        avg_k = {k: avg[k] for k in ks}
        r = res[test] = {"n_test": len(avg), "n_pinnacle": len(ks),
                         "same_favourite": sum(avg[k][0] == pin[k][0] for k in ks),
                         "favourite_acc_pinnacle": 100 * sum(f == y for f, _, y in pin.values()) / len(ks),
                         "favourite_acc_average_same_matches": 100 * sum(f == y for f, _, y in avg_k.values()) / len(ks),
                         "favourite_acc_average_all": 100 * sum(f == y for f, _, y in avg.values()) / len(avg),
                         "rps_pinnacle": sum(rps(p, y) for _, p, y in pin.values()) / len(ks),
                         "rps_average_same_matches": sum(rps(p, y) for _, p, y in avg_k.values()) / len(ks),
                         "rps_average_all": sum(rps(p, y) for _, p, y in avg.values()) / len(avg)}
        # Every arm the bookmaker baseline compared (three seeds), against each favourite on the Pinnacle matches.
        arms = {}
        for name, d in SOURCES.items():
            for cell in ("known_real", "known_fake", "unknown_real", "unknown_fake", "knownmask_real", "knownmask_fake",
                         "post24_real", "post24_fake"):
                rs = [d / f"{cell}_s{s}__{test}.json" for s in OLD]
                if not all(f.exists() for f in rs):
                    continue
                rs = [{x["match"]: x for x in load_rows(f, f"{P7}/{test}.jsonl", PARSE)} for f in rs]
                arms[f"{name} | {cell}"] = {m: {"vs_average": contrast([(1, rs), (-1, fav_rows(avg_k))], m, ci=False),
                                                "vs_pinnacle": contrast([(1, rs), (-1, fav_rows(pin))], m, ci=False)}
                                            for m in ("score_first", "result_first")}
        r["arms"] = arms
        shifts = [abs(v[m]["vs_pinnacle"]["diff_pts"] - v[m]["vs_average"]["diff_pts"]) for v in arms.values() for m in v]
        r["n_arms"], r["max_shift_pts"] = len(arms), max(shifts)
        r["best_score_first_vs_pinnacle"] = max((v["score_first"]["vs_pinnacle"]["diff_pts"], k) for k, v in arms.items())
        r["best_score_first_vs_average_same_matches"] = max((v["score_first"]["vs_average"]["diff_pts"], k) for k, v in arms.items())
        # The headline arms with five seeds, against Pinnacle.
        r["five_seed_known_real"] = {}
        for tag in ("l70i", "l31i"):
            kr = runs(tag, "known_real", test, OLD + NEW)
            if kr:
                r["five_seed_known_real"][tag] = {m: contrast([(1, kr), (-1, fav_rows(pin))], m) for m in ("score_first", "result_first")}
    out["pinnacle"] = res


def rps_block(out):
    """RPS of Llama-3.1-8B's four arms from the answer grids, as r9_g2.py computes it (per-match RPS averaged over
    seeds; random sign-flip p and bootstrap interval from paired_cont), with 3 and with 5 seeds. Markets: closing
    average odds (as r9_g2.py) and Pinnacle (2025-26: only the matches with Pinnacle odds)."""
    gdir = lambda s: (RR / "r9g" / "results" / "grid") if s in OLD else (RR / "r10s" / "results" / "grid")
    clim = climatology()
    res = {}
    for t in ("test_known19", "test_known25"):
        avg, pin = market(t, ("AvgCH", "AvgCD", "AvgCA")), market(t, ("PSCH", "PSCD", "PSCA"))
        mk = {"average": {k: rps3(v[1], v[2]) for k, v in avg.items()}, "pinnacle": {k: rps3(v[1], v[2]) for k, v in pin.items()}}
        crps = {k: rps3(tuple(clim[o] for o in OUTCOMES), v[2]) for k, v in avg.items()}
        r = res[t] = {"n": len(avg), "n_pinnacle": len(pin), "climatology_rps": sum(crps.values()) / len(crps),
                      **{f"{m}_rps": sum(v.values()) / len(v) for m, v in mk.items()}}
        for label, seeds in (("3", OLD), ("5", OLD + NEW)):
            files = {arm: [gdir(s) / f"grid_{arm}_s{s}__{t}.json" for s in seeds] for arm in MAIN}
            if not all(f.exists() for fs in files.values() for f in fs):
                continue
            grids = {arm: [grid_scores(f, t) for f in fs] for arm, fs in files.items()}
            block = r[label] = {}
            pm_implied = {}
            for arm, per_seed in grids.items():
                keys = sorted(set.intersection(*(set(x) for x in per_seed)) & set(mk["average"]))
                a = block[arm] = {}
                for kind in ("implied", "stated"):
                    pm = {k: sum(ps[k][kind] for ps in per_seed) / len(per_seed) for k in keys}
                    a[kind] = {"rps": sum(pm.values()) / len(pm),
                               "per_seed": [sum(ps[k][kind] for k in keys) / len(keys) for ps in per_seed],
                               "minus_climatology": paired_cont([pm[k] - crps[k] for k in keys]),
                               **{f"minus_{m}": paired_cont([pm[k] - v[k] for k in keys if k in v]) for m, v in mk.items()}}
                    if kind == "implied":
                        pm_implied[arm] = pm
            for arm in MAIN[1:]:
                block[f"known_real_minus_{arm}_implied"] = paired_cont(
                    [pm_implied["known_real"][k] - pm_implied[arm][k] for k in sorted(pm_implied["known_real"])])
    out["rps"] = res


def main():
    global PARSE
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    PARSE = lambda s: parse_output(s.replace("**", ""))

    out = {"models": {tag: headline(tag) for tag in MODELS}}
    h = lambda tag, test, key: out["models"][tag][test].get("5", {}).get(key)
    family = {}
    for tag in MODELS:  # F1: interaction, named EPL 2019-20; 70B against its 2024-25 pool
        x = h(tag, "test_known19", "interaction_post24" if tag == "l70i" else "interaction")
        family[f"F1 interaction {MODELS[tag]}"] = x["p"] if x else None
    for tag in ("l31i", "l3i", "mi", "g2i", "g3i"):  # F2: named against names-hidden training
        x = h(tag, "test_known19", "named_vs_masked_training_real")
        family[f"F2 named vs names-hidden {MODELS[tag]}"] = x["p"] if x else None
    for tag in MODELS:  # F3: after-cutoff placebo, EPL 2025-26 named
        x = h(tag, "test_known25", "twin_known")
        family[f"F3 after-cutoff twin {MODELS[tag]}"] = x["p"] if x else None
    for tag in ("l70i", "l31i"):  # F4: score-implied winner against the favourite (average odds)
        for test, season in (("test_known19", "2019-20"), ("test_known25", "2025-26")):
            x = h(tag, test, "known_real_vs_favourite")
            family[f"F4 favourite {MODELS[tag]} {season}"] = x["score_first"]["p"] if x else None
    # F5: replications, three seeds, p-values as saved by their own scripts.
    j = lambda f: json.load(open(HERE / f))
    nfl, rl, h2 = j("r9_x_nfl.json"), j("r9_r.json"), j("r8_h2.json")
    family["F5 NFL interaction Llama-3.1-8B"] = nfl["l31i"]["test_21"]["interaction_exact"]["p"]
    family["F5 NFL interaction Llama-3-8B"] = nfl["l3i"]["test_21"]["interaction_exact"]["p"]
    family["F5 GRPO interaction Llama-3.1-8B"] = rl["test_known19"]["interaction_exact"]["p"]
    family["F5 result-only GRPO known vs unknown pool"] = rl["test_known19"]["result_known_vs_unknown"]["exact"]["p"]
    family["F5 second pair interaction Llama-3.1-8B"] = h2["l31i"]["test_known19"]["interaction"]["p"]
    family["F5 second pair interaction Llama-3-8B"] = h2["l3i"]["test_known19"]["interaction"]["p"]
    missing = [k for k, v in family.items() if v is None]
    out["family_missing"] = missing
    out["holm"] = holm({k: v for k, v in family.items() if v is not None})
    # Exploratory (not in the family): the after-cutoff twin pooled over the five smaller models, per match.
    pool = [(tag, runs(tag, "known_real", "test_known25", OLD + NEW), runs(tag, "known_fake", "test_known25", OLD + NEW))
            for tag in ("l31i", "l3i", "mi", "g2i", "g3i")]
    if all(a and b for _, a, b in pool):
        ks = sorted(set.intersection(*(set(r) for _, a, b in pool for r in a + b)))
        d = [sum(hit(r[k], "exact") for _, a, b in pool for r in a) - sum(hit(r[k], "exact") for _, a, b in pool for r in b) for k in ks]
        denom = 5 * len(OLD + NEW) * len(ks)
        out["after_cutoff_twin_pooled_5_models"] = {"diff_pts": 100 * sum(d) / denom, "p": exact_flip_p(d), "ci95": boot_ci(d, denom), "n": len(ks)}
    out["holm_m"] = len(family)
    pinnacle(out)
    rps_block(out)
    (HERE / "r10_s.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    report(out)


def report(out):
    f = lambda x: f"{x['diff_pts']:+6.1f} (p={x['p']:.2g})" if x else "     -"
    print("Exact recall, EPL 2019-20 named; 3 seeds -> 5 seeds")
    for tag, label in MODELS.items():
        t = out["models"][tag]["test_known19"]
        for s in ("3", "5"):
            if s not in t:
                continue
            r = t[s]
            cells = " ".join(f"{c.replace('known', 'k').replace('_real', 'R').replace('_fake', 'F')} {v:5.1f}"
                             for c, v in r["cells"].items())
            inter = r.get("interaction_post24") if tag == "l70i" else r["interaction"]
            print(f"  {label:14s} {s} seeds | {cells}")
            print(f"  {'':14s}         | twin_known {f(r['twin_known'])} interaction {f(inter)}"
                  + (f" (League Two {f(r['interaction'])})" if tag == "l70i" else "")
                  + (f" named-masked {f(r.get('named_vs_masked_training_real'))}" if tag != "l70i" else ""))
    print("\nAfter the cutoff (EPL 2025-26 named): known twin, 3 -> 5 seeds")
    for tag, label in MODELS.items():
        t = out["models"][tag]["test_known25"]
        print(f"  {label:14s} {f(t.get('3', {}).get('twin_known'))} -> {f(t.get('5', {}).get('twin_known'))}")
    for tag, label in MODELS.items():
        x = out["models"][tag]["test_known25"].get("5", {}).get("twin_known")
        if x:
            print(f"  {label:14s} 5-seed 90% interval [{x['ci90'][0]:+.1f}, {x['ci90'][1]:+.1f}], inside +-5: {x['equivalent_5pts']}")
    if (x := out.get("after_cutoff_twin_pooled_5_models")):
        print(f"  Pooled over the five smaller models (exploratory): {f(x)} 95% [{x['ci95'][0]:+.1f}, {x['ci95'][1]:+.1f}]")
    print("\nScore-implied winner, known_real against the favourite (average odds), 3 -> 5 seeds")
    for tag in ("l70i", "l31i"):
        for test in ("test_known19", "test_known25"):
            t = out["models"][tag][test]
            g = lambda s: t.get(s, {}).get("known_real_vs_favourite", {}).get("score_first")
            print(f"  {MODELS[tag]:14s} {test}: {f(g('3'))} -> {f(g('5'))}")
    print(f"\nHolm over {out['holm_m']} tests (missing: {out['family_missing'] or 'none'})")
    for k, v in sorted(out["holm"].items(), key=lambda kv: kv[0]):
        print(f"  {k:48s} p={v['p']:.2g}  Holm p={v['p_holm']:.2g}  {'REJECT' if v['reject'] else 'keep'}")
    print("\nPinnacle closing odds")
    for test, r in out["pinnacle"].items():
        print(f"  {test}: Pinnacle odds on {r['n_pinnacle']} of {r['n_test']} matches; same favourite on {r['same_favourite']}; "
              f"favourite acc {r['favourite_acc_pinnacle']:.1f} (average odds {r['favourite_acc_average_same_matches']:.1f} on the "
              f"same matches, {r['favourite_acc_average_all']:.1f} on all); RPS {r['rps_pinnacle']:.3f} (average "
              f"{r['rps_average_same_matches']:.3f} same matches, {r['rps_average_all']:.3f} all)")
        best = r["best_score_first_vs_pinnacle"][1]
        print(f"    {r['n_arms']} arms; largest change in a paired comparison {r['max_shift_pts']:.1f} pts; best score-implied "
              f"arm vs Pinnacle {f(r['arms'][best]['score_first']['vs_pinnacle'])} ({best}), vs "
              f"average on the same matches {r['best_score_first_vs_average_same_matches'][0]:+.1f}")
        for tag, v in r["five_seed_known_real"].items():
            print(f"    {MODELS[tag]} known_real, 5 seeds, vs Pinnacle: score-implied {f(v['score_first'])}, stated {f(v['result_first'])}")
    print("\nRPS, Llama-3.1-8B (answer grids; lower is better), 3 -> 5 seeds")
    for t, r in out.get("rps", {}).items():
        print(f"  {t}: market (average odds) {r['average_rps']:.4f}, Pinnacle {r['pinnacle_rps']:.4f} on {r['n_pinnacle']} matches, "
              f"climatology {r['climatology_rps']:.4f}")
        for arm in MAIN:
            for kind in ("implied", "stated"):
                cells = []
                for s in ("3", "5"):
                    if s in r:
                        x = r[s][arm][kind]
                        cells.append(f"{s} seeds {x['rps']:.4f} (vs average {x['minus_average']['diff']:+.4f} p={x['minus_average']['p']:.2g}; "
                                     f"vs Pinnacle {x['minus_pinnacle']['diff']:+.4f} p={x['minus_pinnacle']['p']:.2g})")
                print(f"    {arm:12s} {kind:7s} " + " | ".join(cells))


if __name__ == "__main__":
    main()
