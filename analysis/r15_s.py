"""Round-15 S: checks for the fourth blind review (notes/review_blind4_oct28.md), saved outputs plus one small decoding run.

    python analysis/r15_s.py --repo <football-llm-scaling checkout>

One key per item in analysis/r15_s.json:
  draws        1a  per model, arm and test: the share of draws in the score line and in the stated result against the
                   true share, exact accuracy on true draws and on other matches, and unparsed answers.
  penalty      1b  Llama-3.1-8B, seed 42, Premier League real and fake and League Two real, decoded again with the
                   repetition penalty at 1.1 and at 1.0, both cut at 16 tokens so they share one sampling stream
                   (rerun/r15s/results/, from rerun/code/r15s_decode.sbatch): draws, exact, the gap, the format unlock and
                   the known-pool gain.
  unlock_all   2   gross unlock (names shown minus hidden, 2019-20) and net unlock (gross minus the same on 2025-26)
                   for every arm of every design that has the tests: the main 2x2s of nine models, the 2013-15 pair,
                   GRPO, score-first training and the NFL; the headline League Two arms with their inputs.
  result_gains 3   the training-name effect on the result before and after the cutoff, split into the names-hidden
                   arm's penalty for seeing names it never saw in training; every result gain net of its after-cutoff
                   counterpart against the part recalled scores carry; winner accuracy on matches neither arm recalls.
  clubs        4   fake-score loss on test matches whose clubs, or whose pairing, appear in the training pool.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

import r10_s
import r11_s
import r13_s
import r14_s
from bookmaker_baseline import OUTCOMES
from r10_s import MAIN, MODELS, NEW, OLD, contrast, hit, market, runs
from r11_s import matrix
from r13_s import arm, hier_p, icl_rows, pool24
from r14_s import B, NINE, SMALL, boot_did, keys_of, paired, summ, within
from rerun_numbers import RR, exact_flip_p, load_rows

HERE = Path(__file__).resolve().parent
S15 = RR / "r15s" / "results"
AVG = ("AvgCH", "AvgCD", "AvgCA")
TESTS = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")


# ---------------------------------------------------------------------------------------------------------------
# 1a. Draws in saved answers
# ---------------------------------------------------------------------------------------------------------------
def draw_stats(rs):
    rows = [r[k] for r in rs for k in r]
    n = len(rows)
    true_d = [x for x in rows if x["gt"][0] == x["gt"][1]]
    other = [x for x in rows if x["gt"][0] != x["gt"][1]]
    return {"n": n, "score_draws": 100 * sum(x["g"] is not None and x["g"][0] == x["g"][1] for x in rows) / n,
            "stated_draws": 100 * sum(x["t"] == "draw" for x in rows) / n,
            "true_draws": 100 * len(true_d) / n,
            "exact_on_true_draws": 100 * float(np.mean([x["g"] == x["gt"] for x in true_d])) if true_d else None,
            "exact_on_other": 100 * float(np.mean([x["g"] == x["gt"] for x in other])) if other else None,
            "unparsed_score": 100 * sum(x["g"] is None for x in rows) / n,
            "unparsed_result": 100 * sum(x["t"] is None for x in rows) / n,
            "top_scores": [[f"{g[0]}-{g[1]}" if g else None, c] for g, c in Counter(x["g"] for x in rows).most_common(5)]}


def draws():
    out = {}
    for tag in NINE:
        for cell in r14_s.cells(tag):
            for t in TESTS:
                rs, _ = r13_s.arm_seeds(tag, cell, t)
                if rs:
                    out.setdefault(tag, {}).setdefault(cell, {})[t] = draw_stats(rs)
        for t in TESTS:
            if icl := icl_rows(tag, t):
                out.setdefault(tag, {}).setdefault("5_shot", {})[t] = draw_stats(icl)
    fine = [v["test_known19"] for tag, cs in out.items() for c, v in cs.items() if c != "5_shot" and "test_known19" in v]
    out["_summary"] = {"true_draws_19": fine[0]["true_draws"], "score_draws_19_range": [min(x["score_draws"] for x in fine), max(x["score_draws"] for x in fine)],
                       "stated_draws_19_range": [min(x["stated_draws"] for x in fine), max(x["stated_draws"] for x in fine)],
                       "unparsed_score_max": max(x["unparsed_score"] for x in fine), "n_arms": len(fine)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 1b. The repetition penalty off
# ---------------------------------------------------------------------------------------------------------------
def penalty():
    """Both penalties decoded with the same 16-token cut, so the two runs share one sampling stream and differ only by
    the penalty; the pilot measures how much a different cut alone moves answers against the saved 400-token ones."""
    def run(rp, cell, t):
        f = S15 / f"cut16_rp{rp}_{cell}_s42__{t}.json"
        return [{x["match"]: x for x in load_rows(f, f"r7f2/prompts/{t}.jsonl", r10_s.PARSE)}] if f.exists() else None
    out = {"pilot": None, "arms": {}, "contrasts": {}}
    pf = S15 / "pilot_rp1.1_known_real_s42__test_known19.json"
    if pf.exists():
        a = {x["match"]: x for x in load_rows(pf, "r7f2/prompts/test_known19.jsonl", r10_s.PARSE)}
        b = runs("l31i", "known_real", "test_known19", (42,))[0]
        out["pilot"] = {"n": len(a), "same_score_line": sum(a[k]["g"] == b[k]["g"] for k in a), "same_result_line": sum(a[k]["t"] == b[k]["t"] for k in a),
                        "exact_saved_400_tokens": 100 * float(np.mean([b[k]["g"] == b[k]["gt"] for k in a])),
                        "exact_rerun_32_tokens": 100 * float(np.mean([a[k]["g"] == a[k]["gt"] for k in a]))}
    cells = ("known_real", "known_fake", "unknown_real")
    for cell in cells:
        for t in TESTS:
            n, o = run("1.0", cell, t), run("1.1", cell, t)
            if not (n and o):
                continue
            ks = keys_of(n, o)
            e = out["arms"].setdefault(cell, {})[t] = {"penalty_1.1": draw_stats(o), "penalty_1.0": draw_stats(n),
                                                       "same_score_line": 100 * float(np.mean([n[0][k]["g"] == o[0][k]["g"] for k in ks])),
                                                       "same_result_line": 100 * float(np.mean([n[0][k]["t"] == o[0][k]["t"] for k in ks]))}
            for m in ("exact", "score_first", "result_first"):
                e[f"{m}_1.0_minus_1.1"] = contrast([(1, n), (-1, o)], m)
            d = [int(n[0][k]["g"] is not None and n[0][k]["g"][0] == n[0][k]["g"][1]) - int(o[0][k]["g"] is not None and o[0][k]["g"][0] == o[0][k]["g"][1]) for k in ks]
            e["score_draws_1.0_minus_1.1"] = {"diff_pts": 100 * sum(d) / len(d), "p": exact_flip_p(d)}
    for rp in ("1.1", "1.0"):
        get = lambda cell, t: run(rp, cell, t)
        c = out["contrasts"][rp] = {}
        if all(get(x, "test_known19") for x in cells):
            c["gap_19"] = contrast([(1, get("known_real", "test_known19")), (-1, get("known_fake", "test_known19"))], "exact")
            c["known_pool_gain_19"] = contrast([(1, get("known_real", "test_known19")), (-1, get("unknown_real", "test_known19"))], "exact")
        if all(get(x, "test_known25") for x in cells):
            c["gap_25"] = contrast([(1, get("known_real", "test_known25")), (-1, get("known_fake", "test_known25"))], "exact")
            c["known_pool_gain_25"] = contrast([(1, get("known_real", "test_known25")), (-1, get("unknown_real", "test_known25"))], "exact")
        if all(get("unknown_real", t) for t in TESTS):
            u = {t: get("unknown_real", t) for t in TESTS}
            c["gross_unlock_league_two"] = contrast([(1, u["test_known19"]), (-1, u["test_known19_mask"])], "exact")
            c["unlock_league_two_25"] = contrast([(1, u["test_known25"]), (-1, u["test_known25_mask"])], "exact")
            c["net_unlock_league_two"] = c["gross_unlock_league_two"]["diff_pts"] - c["unlock_league_two_25"]["diff_pts"]
    return out


# ---------------------------------------------------------------------------------------------------------------
# 2. Which arms unlock
# ---------------------------------------------------------------------------------------------------------------
def unlock_of(n19, m19, n25=None, m25=None, metric="exact"):
    """Gross unlock (seed-aware) and, when the 2025-26 pair exists for the same adapters, the net unlock."""
    k19 = keys_of(n19, m19)
    d19 = within(n19, m19, metric, k19)
    e = {"named_19": 100 * float(matrix(n19, k19, metric).mean()), "hidden_19": 100 * float(matrix(m19, k19, metric).mean()),
         "gross": hier_p([(1, d19)]), "n_seeds": len(n19)}
    if n25 and m25 and len(n25) == len(n19):
        k25 = keys_of(n25, m25)
        d25 = within(n25, m25, metric, k25)
        e.update(named_25=100 * float(matrix(n25, k25, metric).mean()), hidden_25=100 * float(matrix(m25, k25, metric).mean()),
                 after=hier_p([(1, d25)]), net=boot_did(d19, d25))
    e["unlocks"] = e["gross"]["ci95"][0] > 0
    return e


def unlock_all():
    out = {"main": {}, "pair_2013_15": {}, "grpo": {}, "score_first": {}, "nfl": {}}
    for tag in NINE:
        for cell in r14_s.cells(tag):
            n19, m19, s = paired(tag, cell, "test_known19", "test_known19_mask")
            if not n19:
                continue
            n25, m25 = arm(tag, cell, "test_known25", s), arm(tag, cell, "test_known25_mask", s)
            out["main"].setdefault(tag, {})[cell] = unlock_of(n19, m19, n25, m25)
    import r8_h2
    for tag in ("l31i", "l3i"):
        for cell in r8_h2.CELLS:
            get = lambda t: [r for r in (r8_h2.rows_for(tag, f"{cell}_s{s}", t, r10_s.PARSE) for s in OLD)]
            rs = {t: get(t) for t in TESTS}
            if all(all(v) for v in rs.values()):
                out["pair_2013_15"].setdefault(tag, {})[cell] = unlock_of(rs["test_known19"], rs["test_known19_mask"], rs["test_known25"], rs["test_known25_mask"])
        icl = {t: r8_h2.rows_for(tag, "icl", t, r10_s.PARSE) for t in TESTS}
        if all(icl.values()):
            out["pair_2013_15"][tag]["5_shot_named_19"] = 100 * float(np.mean([hit(x, "exact") for x in icl["test_known19"].values()]))
    for cell in MAIN + ("known_result", "unknown_result"):
        rs = {t: r13_s.grpo_runs(cell, t) for t in TESTS}
        if all(rs.values()):
            out["grpo"][cell] = unlock_of(rs["test_known19"], rs["test_known19_mask"], rs["test_known25"], rs["test_known25_mask"])
    import r9_r
    base = {t: r9_r.rows_for("base", t, r10_s.PARSE) for t in TESTS}
    if all(base.values()):
        out["grpo"]["before_rl"] = {t: 100 * float(np.mean([hit(x, "exact") for x in base[t].values()])) for t in TESTS}
    for tag in ("l31i", "l70i"):
        for cell in MAIN:
            d = RR / "r11s" / "results" / "swap" / tag
            n19 = r11_s.load_dir(d, f"{cell}_swap", OLD, "test_known19", "r7f2/prompts")
            m19 = r11_s.load_dir(d, f"{cell}_swap", OLD, "test_known19_mask", "r7f2/prompts")
            if n19 and m19:
                out["score_first"].setdefault(tag, {})[cell] = unlock_of(n19, m19)
    for tag in ("l31i", "l3i"):
        for cell in MAIN:
            n, m = r13_s.nfl_runs(tag, cell, "test_21"), r13_s.nfl_runs(tag, cell, "test_21_mask")
            if n and m:
                out["nfl"].setdefault(tag, {})[cell] = unlock_of(n, m)
    # Arms that do not unlock (gross 95% interval includes or lies below 0), and the headline arms.
    no = []
    for design, d in out.items():
        for tag, cs in ([("l31i", d)] if design == "grpo" else d.items()):
            for cell, e in cs.items():
                if isinstance(e, dict) and "gross" in e and not e["unlocks"]:
                    no.append(f"{design} | {tag} | {cell} | gross {e['gross']['point']:+.1f} [{e['gross']['ci95'][0]:+.1f}, {e['gross']['ci95'][1]:+.1f}]")
    out["no_unlock"] = no
    out["headline_league_two_real"] = {t: {k: out["main"][t]["unknown_real"][k] for k in ("named_19", "hidden_19", "named_25", "hidden_25", "gross", "after", "net")}
                                       for t in SMALL}
    return out


# ---------------------------------------------------------------------------------------------------------------
# 3. Result gains
# ---------------------------------------------------------------------------------------------------------------
def did_arms(arms19, arms25, seed=0):
    """Seed-aware interval of a contrast on 2019-20 minus the same contrast on 2025-26. arms19/arms25: [(sign, matrix)]
    with the same adapters (rows) in the same order; each adapter keeps its resampled seeds on both tests."""
    rng = np.random.default_rng(seed)
    n1, n2 = arms19[0][1].shape[1], arms25[0][1].shape[1]
    point = sum(s * a.mean() for s, a in arms19) - sum(s * a.mean() for s, a in arms25)
    draws = np.empty(B)
    for b in range(B):
        k1, k2 = rng.integers(0, n1, n1), rng.integers(0, n2, n2)
        v = 0.0
        for (s, a), (_, c) in zip(arms19, arms25):
            si = rng.integers(0, a.shape[0], a.shape[0])
            v += s * (a[si][:, k1].mean() - c[si][:, k2].mean())
        draws[b] = v
    return summ(draws, point)


def result_gains():
    out = {"name_effect": {}, "net_gains": {}, "unrecalled": {}}
    # (a) the training-name effect, and the names-hidden arm's penalty for names at test.
    for tag in SMALL:
        e = out["name_effect"][tag] = {}
        for t in ("19", "25"):
            kr = arm(tag, "known_real", f"test_known{t}", OLD)
            km_n, km_m = arm(tag, "knownmask_real", f"test_known{t}", OLD), arm(tag, "knownmask_real", f"test_known{t}_mask", OLD)
            if not (kr and km_n and km_m):
                continue
            ks = keys_of(kr, km_n, km_m)
            for m in ("exact", "score_first", "result_first"):
                e[f"{m}_{t}"] = {"training_name_effect": hier_p([(1, matrix(kr, ks, m)), (-1, matrix(km_n, ks, m))]),
                                 "names_hidden_arm_penalty": hier_p([(1, within(km_m, km_n, m, ks))]),
                                 "each_in_its_own_format": hier_p([(1, matrix(kr, ks, m)), (-1, matrix(km_m, ks, m))])}
        pairs = {t: (arm(tag, "known_real", f"test_known{t}", OLD), arm(tag, "knownmask_real", f"test_known{t}", OLD)) for t in ("19", "25")}
        if all(a and b for a, b in pairs.values()):
            ks = {t: keys_of(*pairs[t]) for t in pairs}
            for m in ("exact", "score_first", "result_first"):
                arms_ = {t: [(1, matrix(pairs[t][0], ks[t], m)), (-1, matrix(pairs[t][1], ks[t], m))] for t in pairs}
                e[f"{m}_training_name_effect_before_minus_after"] = did_arms(arms_["19"], arms_["25"])
    # (b) every result gain net of its after-cutoff counterpart, against the recalled-score part.
    ev = json.load(open(HERE / "r13_s.json"))["expected_value"]
    for tag in MODELS:
        p = pool24(tag)
        refs = {"gap": "known_fake", "adds_same_league": f"{p}_real", "adds_league_two": None if tag == "l70i" else "unknown_real",
                "name_effect": "knownmask_real"}
        for name, ref in refs.items():
            if not ref:
                continue
            seeds = OLD if ref == "knownmask_real" else OLD + NEW
            A = {t: arm(tag, "known_real", t, seeds) for t in ("test_known19", "test_known25")}
            Bb = {t: arm(tag, ref, t, seeds) for t in ("test_known19", "test_known25")}
            if not all(A.values()) or not all(Bb.values()):
                continue
            k19, k25 = keys_of(A["test_known19"], Bb["test_known19"]), keys_of(A["test_known25"], Bb["test_known25"])
            M = lambda rs, ks: matrix(rs, ks, "score_first")
            net = did_arms([(1, M(A["test_known19"], k19)), (-1, M(Bb["test_known19"], k19))], [(1, M(A["test_known25"], k25)), (-1, M(Bb["test_known25"], k25))])
            e19 = contrast([(1, A["test_known19"]), (-1, Bb["test_known19"])], "score_first", ci=False)["diff_pts"]
            e25 = contrast([(1, A["test_known25"]), (-1, Bb["test_known25"])], "score_first", ci=False)["diff_pts"]
            x25 = contrast([(1, A["test_known25"]), (-1, Bb["test_known25"])], "exact", ci=False)["diff_pts"]
            rec = ev[tag][name]["recall_part"] if name in ev[tag] else None
            out["net_gains"][f"{tag} {name}"] = {"result_gain_19": e19, "result_gain_25": e25, "exact_gain_25": x25, "net": net,
                                                 "recall_part_19": rec, "net_minus_recall_part": None if rec is None else net["point"] - rec}
    # (c) winner accuracy on matches neither arm recalls (no exact hit in any seed of either arm), by favourite strength.
    mk = market("test_known19", AVG)
    for tag in MODELS:
        p = pool24(tag)
        for name, ref in (("gap", "known_fake"), ("adds_same_league", f"{p}_real"), ("adds_league_two", "unknown_real"), ("name_effect", "knownmask_real")):
            if tag == "l70i" and name in ("adds_league_two", "name_effect"):
                continue
            seeds = OLD if ref == "knownmask_real" else OLD + NEW
            a, b = arm(tag, "known_real", "test_known19", seeds), arm(tag, ref, "test_known19", seeds)
            if not (a and b):
                continue
            ks = keys_of(a, b)
            none = [k for k in ks if not any(r[k]["g"] == r[k]["gt"] for r in a + b)]
            e = out["unrecalled"][f"{tag} {name}"] = {"n_matches": len(none),
                                                      "all": contrast([(1, a), (-1, b)], "score_first", keys=none),
                                                      "favourite_acc": 100 * float(np.mean([mk[k][0] == mk[k][2] for k in none if k in mk]))}
            pf = {k: max(mk[k][1]) for k in none if k in mk}
            cuts = np.quantile(list(pf.values()), [1 / 3, 2 / 3])
            for lab, lo, hi in (("weak_favourite", -1, cuts[0]), ("middle", cuts[0], cuts[1]), ("strong_favourite", cuts[1], 2)):
                sub = [k for k, v in pf.items() if lo < v <= hi]
                e[lab] = contrast([(1, a), (-1, b)], "score_first", keys=sub, ci=False)
    return out


# ---------------------------------------------------------------------------------------------------------------
# 4. Club-level interference
# ---------------------------------------------------------------------------------------------------------------
def clubs():
    pool = [json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / "train_known_fake.jsonl")]
    pclubs = {m["home_team"] for m in pool} | {m["away_team"] for m in pool}
    ppairs = {(m["home_team"], m["away_team"]) for m in pool}
    upairs = {frozenset(x) for x in ppairs}
    meta = {m["fixture_id"]: m for m in (json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / "test_known19.jsonl"))}
    groups = {
        "both_clubs_in_pool": {k for k, m in meta.items() if m["home_team"] in pclubs and m["away_team"] in pclubs},
        "a_club_not_in_pool": {k for k, m in meta.items() if not (m["home_team"] in pclubs and m["away_team"] in pclubs)},
        "pairing_in_pool": {k for k, m in meta.items() if frozenset((m["home_team"], m["away_team"])) in upairs},
        "both_clubs_in_pool_pairing_not": {k for k, m in meta.items() if m["home_team"] in pclubs and m["away_team"] in pclubs
                                           and frozenset((m["home_team"], m["away_team"])) not in upairs}}
    out = {"clubs_absent_from_pool": sorted({m["home_team"] for m in meta.values()} - pclubs),
           "n": {g: len(v) for g, v in groups.items()}, "models": {}}
    for tag in MODELS:
        kr, kf = arm(tag, "known_real", "test_known19", OLD + NEW), arm(tag, "known_fake", "test_known19", OLD + NEW)
        kfm = arm(tag, "known_fake", "test_known19_mask", OLD + NEW)
        ref = "post24_fake" if tag == "l70i" else "unknown_fake"
        uf = arm(tag, ref, "test_known19", OLD + NEW)
        res = out["models"][tag] = {"reference_fake": ref}
        per = {}
        for g, keys in groups.items():
            res[g] = {"known_real": r13_s.mean_hit(kr, keys=keys), "known_fake": r13_s.mean_hit(kf, keys=keys),
                      "known_fake_names_hidden": r13_s.mean_hit(kfm, keys=keys), "reference_fake": r13_s.mean_hit(uf, keys=keys),
                      "fake_score_loss": contrast([(1, uf), (-1, kf)], "exact", keys=keys),
                      "known_fake_below_its_floor": contrast([(1, kfm), (-1, kf)], "exact", keys=keys)}
        d = {k: np.mean([hit(r[k], "exact") for r in uf]) - np.mean([hit(r[k], "exact") for r in kf]) for k in meta}
        for a_, b_ in (("both_clubs_in_pool", "a_club_not_in_pool"), ("pairing_in_pool", "both_clubs_in_pool_pairing_not")):
            res[f"loss_{a_}_minus_{b_}"] = r13_s.perm_diff([d[k] for k in groups[a_]], [d[k] for k in groups[b_]])
            # Relative to the recall available: loss divided by the reference fake arm's accuracy above its own floor.
        res["reference_fake_unlock_by_group"] = {g: contrast([(1, uf), (-1, arm(tag, ref, "test_known19_mask", OLD + NEW))], "exact", keys=keys, ci=False)["diff_pts"]
                                                 for g, keys in groups.items()}
    return out


# ---------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--only", default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    path = HERE / "r15_s.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    only = set(args.only.split(",")) if args.only else None
    for name, f in {"draws": draws, "penalty": penalty, "unlock_all": unlock_all, "result_gains": result_gains, "clubs": clubs}.items():
        if only is None or name in only:
            out[name] = f()
            print(name, "done", flush=True)
            path.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
