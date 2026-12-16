"""Betting backtest of the fine-tuned forecasters against the bookmakers' closing odds, before and after the cutoff
(Dec 13, 2026). POST HOC, DESCRIPTIVE; NOT REGISTERED. The plan was fixed in notes/results_betting_backtest_dec13.md
(Sun Dec 13, 2026, 9:36 pm ET) before any return was computed.

    nice -n 10 python3 -I -B analysis/betting_backtest_dec13.py --repo ~/IdeaProject/clean-repos/football-llm-scaling \
        [--json analysis/betting_backtest_dec13.json] [--break swap|hit]

Bet rule (main): stake 1 unit on the result implied by each answer's score line (home goals > away: home win, equal: draw,
fewer: away win) at the closing odds; return = odds - 1 if right, -1 if wrong; an answer with no parsable score places no
bet. Secondary rule: the stated result line (the score's result if that line is missing), the paper's "stated result".
Odds: the market's average closing 1X2 odds (AvgCH/AvgCD/AvgCA); Pinnacle closing (PSCH/PSCD/PSCA) as a sensitivity for
the main arm and the baselines. Matches: the paper's 200 + 200 Premier League test matches (rerun/r7f2/prompts), joined
to football-data.co.uk on date and both team names as analysis/bookmaker_baseline.py does.

Answers: the paper's one-start answer files restored into rerun/restore_dec7/, read with the loaders analysis/
permatch_dec7.py uses (rv11_s.pl_runs, r14_s.paired / r13_s.arm, r22_s.runs, r13_s.icl_rows), repointed at the restore
in the same way; every answer-file read goes through a guard that refuses any path outside rerun/restore_dec7/, and every
file read must have the restore manifest's MD5. The stale two-start answers elsewhere under rerun/ are never read.

Per seed: bets, hits, hit rate = hits / bets, ROI = sum of returns / bets; then the mean over seeds. Interval: bootstrap
over matches, 10,000 draws (numpy default_rng(20261213)), a draw keeps every seed's answer for a drawn match together;
95% percentile interval; the same draws serve every run and baseline within a season and odds column. Before minus after:
the seasons' draws are independent; percentiles of the difference. Not clustered by club; descriptive, no p-values.

Known-answer checks run first; if any fails the script prints the failures, writes nothing and exits 1:
  K1 main arm's exact / stated-result / score-implied-result accuracy, both seasons, ten models, equals paper_v2/macros.tex
  K2 every answer file read has the restore manifest's MD5
  K3 200 of 200 matches joined per season; scores and results agree with the odds file; names-hidden tests: same matches
  K4 the favourite's hit rate (AvgC) equals analysis/bookmaker_baseline.json
  K5 a plain loop over bets gives every run's ROI and hit rate equal to the matrix computation
  K6 the bootstrap with every match drawn once equals the point estimate
--break swap swaps home and away odds (must fail K4); --break hit turns one of the 70B's right answers wrong (must fail K1).
The JSON holds summary numbers only: no per-match rows and no odds.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # never write __pycache__ into analysis/ or the parser's repository

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
RES = (ROOT / "rerun" / "restore_dec7").resolve()
RR_RES = RES / "rerun"

T19, M19, T25, M25 = "test_known19", "test_known19_mask", "test_known25", "test_known25_mask"
SEASON = {T19: "2019-20", T25: "2025-26"}
ODDS_DIR = {T19: "E0_2019-20", T25: "E0_2025-26"}
COLS = {"avg_closing": ("AvgCH", "AvgCD", "AvgCA"), "pinnacle_closing": ("PSCH", "PSCD", "PSCA")}
FTR = {"H": "home_win", "D": "draw", "A": "away_win"}
NAMES = {"l3i": "Llama-3-8B", "l31i": "Llama-3.1-8B", "g2i": "Gemma-2-9B", "g3i": "Gemma-3-12B", "mi": "Mistral-7B",
         "l70i": "Llama-3.1-70B", "q7i": "Qwen2.5-7B", "q14i": "Qwen2.5-14B", "q3": "Qwen3-8B", "o7i": "OLMo-2-7B"}
KNOWING = ("l3i", "l31i", "g2i", "g3i", "mi", "l70i")
NB, RNG_SEED = 10_000, 20261213
RULES = ("score_line", "stated_result")
FAILS = []


def check(name, ok, detail=""):
    if not ok:
        FAILS.append(f"{name}: {detail}")
    return ok


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def read_macros(path):
    out = {}
    pat = re.compile(r"^\\expandafter\\def\\csname nv@(.+?)\\endcsname\{(.*)\}$")
    for line in open(path, encoding="utf-8"):
        m = pat.match(line.rstrip("\n"))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def pick(row, rule):
    """The result a run bets on, or None (no bet)."""
    if rule == "score_line":
        return row["s"]
    return row["t"] if row["t"] is not None else row["s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--break", dest="brk", choices=("swap", "hit"), default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    import numpy as np

    import r10_s
    import r11_s
    import r12_s
    import r13_s
    import r14_s
    import r22_s
    import rerun_numbers as rn
    import rv11_s
    from bookmaker_baseline import NAMES as TEAMNAMES, ODDS, OUTCOMES

    LAPTOP_RR = rn.RR  # prompts only (MD5-equal to the final tree, as permatch_dec7.py notes)
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    M = read_macros(ROOT / "paper_v2" / "macros.tex")

    # ---- Point every answer loader at the restored tree; refuse anything else (as permatch_dec7.py) ----------------
    READ = set()
    _load_rows = rn.load_rows

    def guarded_load_rows(path, prompts, parse):
        p = Path(path).resolve()
        if RES not in p.parents:
            raise RuntimeError(f"refused: answer file outside rerun/restore_dec7: {p}")
        READ.add(p)
        return _load_rows(path, prompts, parse)

    for mod in (rn, r10_s, r11_s, r13_s, r14_s, r22_s):
        if hasattr(mod, "load_rows"):
            mod.load_rows = guarded_load_rows
    r10_s.RR = RR_RES                      # r10_s.runs: seeds 42-44 via old_dir(), 45-46 via RR/r10s
    r12_s.RR = RR_RES                      # r12_s.load5: the 70B's 2024-25 pool
    r12_s.S12 = r13_s.S12 = RR_RES / "r12s" / "results"   # not restored: any use returns None, never a stale file
    r22_s.D = RR_RES / "r22" / "results" / "o7i"
    r13_s.RR = RR_RES                      # r13_s.icl_rows (5-shot answers); prompts still come from rn.RR

    # ---- Odds and matches (K3) -------------------------------------------------------------------------------------
    def fixtures(test):
        return {json.loads(line)["metadata"]["fixture_id"]: json.loads(line)["metadata"]
                for line in open(LAPTOP_RR / "r7f2" / "prompts" / f"{test}.jsonl")}

    def odds_for(test, cols, swap=False):
        rows = {}
        for r in csv.DictReader(open(ODDS / ODDS_DIR[test] / "E0.csv", encoding="utf-8-sig")):
            d, m, y = r["Date"].split("/")
            rows[(f"{y if len(y) == 4 else '20' + y}-{m}-{d}", TEAMNAMES.get(r["HomeTeam"], r["HomeTeam"]),
                  TEAMNAMES.get(r["AwayTeam"], r["AwayTeam"]))] = r
        out, missing, joined = {}, 0, 0
        for fid, md in fixtures(test).items():
            r = rows.get((md["date"], md["home_team"], md["away_team"]))
            if r is None:
                check("K3", False, f"{test} {fid} not joined")
                continue
            joined += 1
            check("K3", f"{r['FTHG']}-{r['FTAG']}" == md["score"] and FTR[r["FTR"]] == md["result"], f"{test} {fid} disagrees")
            if not all(r[c].strip() for c in cols):
                missing += 1
                continue
            o = [float(r[c]) for c in cols]
            if swap:
                o = [o[2], o[1], o[0]]
            out[fid] = (tuple(o), md["result"])
        return out, joined, missing

    ODDS_T = {}
    k3 = {}
    for col, cols in COLS.items():
        for test in (T19, T25):
            od, joined, missing = odds_for(test, cols, swap=(args.brk == "swap" and col == "avg_closing"))
            ODDS_T[col, test] = od
            k3[f"{col}.{test}"] = {"joined": joined, "with_odds": len(od), "missing_odds": missing}
            if col == "avg_closing":
                check("K3", joined == 200 and len(od) == 200, f"{test} joined {joined}, with AvgC odds {len(od)}")
    for t, tm in ((T19, M19), (T25, M25)):
        check("K3", set(fixtures(t)) == set(fixtures(tm)), f"{tm} holds other matches than {t}")
    print("K3 odds join:", k3)

    # ---- Answers ---------------------------------------------------------------------------------------------------
    TEN = tuple(NAMES)
    arms = {}  # (arm, tag) -> (runs19, runs25, seeds)
    for tag in TEN:
        r, seeds = rv11_s.pl_runs(tag)
        arms["real_PL_names_shown", tag] = (r[T19], r[T25], tuple(seeds))
        arms["real_PL_names_hidden", tag] = (r[M19], r[M25], tuple(seeds))
        if tag == "o7i":
            s3 = tuple(json.load(open(HERE / "r22_s.json"))["seeds"])
            for arm, lab in (("fake_PL", "kf"), ("real_L2", "ur"), ("fake_L2", "uf")):
                arms[arm, tag] = (r22_s.runs(lab, T19, s3), r22_s.runs(lab, T25, s3), s3)
        else:
            pool = "post24" if tag == "l70i" else "unknown"
            for arm, cell in (("fake_PL", "known_fake"), ("real_L2", f"{pool}_real"), ("fake_L2", f"{pool}_fake")):
                a, b, s = r14_s.paired(tag, cell, T19, T25)
                if a and b:
                    arms[arm, tag] = (a, b, tuple(s))
            a, b = r13_s.icl_rows(tag, T19), r13_s.icl_rows(tag, T25)
            if a and b:
                arms["five_shot", tag] = (a, b, ("5-shot",))
    if args.brk == "hit":  # turn one of the 70B's right 2019-20 answers wrong (seed 42), in memory only
        run = arms["real_PL_names_shown", "l70i"][0][0]
        k = next(k for k in sorted(run) if run[k]["g"] == run[k]["gt"])
        y = run[k]["y"]
        run[k] = {**run[k], "g": (9, 9) if y != "draw" else (9, 0), "s": "draw" if y != "draw" else "home_win",
                  "t": "draw" if y != "draw" else "home_win"}
    print("answers loaded:", len(arms), "run sets")

    # ---- K1: main arm accuracy equals the paper's macros -----------------------------------------------------------
    k1 = []
    for tag in TEN:
        r19, r25, _ = arms["real_PL_names_shown", tag]
        for test, rs, tk in ((T19, r19, "k19"), (T25, r25, "k25")):
            for run in rs:
                check("K1", set(run) == set(ODDS_T["avg_closing", test]), f"{tag} {test}: a run holds other matches")
            for metric, mk in (("exact", "ex"), ("result_first", "rf"), ("score_first", "sf")):
                val = 100 * sum(r10_s.hit(x, metric) for run in rs for x in run.values()) / sum(len(run) for run in rs)
                key = (f"h3.{tk}.kr.{mk}" if tag == "l70i" else f"rv9.olmo.{tk}.kr.{mk}" if tag == "o7i" else f"h1.{tag}.{tk}.kr.{mk}")
                if key in M:
                    k1.append(f"{val:.1f}" == M[key])
                    check("K1", f"{val:.1f}" == M[key], f"{key} {val:.3f} vs {M[key]}")
                elif not (tag == "o7i" and mk != "ex"):
                    check("K1", False, f"{key} missing in macros.tex")
    print(f"K1 accuracy vs macros.tex: {sum(k1)} of {len(k1)} equal")

    # ---- Bets ------------------------------------------------------------------------------------------------------
    def bet_matrix(rs, keys, od, rule):
        S, n = len(rs), len(keys)
        R, B, H = np.zeros((S, n)), np.zeros((S, n)), np.zeros((S, n))
        for i, run in enumerate(rs):
            for j, k in enumerate(keys):
                row = run[k]
                o, y = od[k]
                check("K3", row["y"] == y, f"answer row result {row['y']} vs odds file {y}")
                p = pick(row, rule)
                if p is None:
                    continue
                assert p in OUTCOMES, p
                B[i, j] = 1
                if p == y:
                    H[i, j] = 1
                    R[i, j] = o[OUTCOMES.index(p)] - 1
                else:
                    R[i, j] = -1
        return R, B, H

    def plain(rs, keys, od, rule):
        """K5: per-seed ROI and hit rate by a plain loop, independent of bet_matrix."""
        roi, hr = [], []
        for run in rs:
            tot = nb = nh = 0
            for k in keys:
                row = run[k]
                p = row["s"] if rule == "score_line" else (row["t"] or row["s"])
                if p is None:
                    continue
                nb += 1
                odds, y = od[k]
                won = p == y
                nh += won
                tot += (odds[("home_win", "draw", "away_win").index(p)] - 1) if won else -1
            roi.append(100 * tot / nb)
            hr.append(100 * nh / nb)
        return sum(roi) / len(roi), sum(hr) / len(hr)

    rng = np.random.default_rng(RNG_SEED)
    W = {}
    for col in COLS:
        for test in (T19, T25):
            n = len(ODDS_T[col, test])
            W[col, test] = rng.multinomial(n, np.full(n, 1 / n), size=NB).astype(float)

    def draws(R, B, H, w):
        num, den, hits = w @ R.T, w @ B.T, w @ H.T
        return 100 * (num / den).mean(1), 100 * (hits / den).mean(1)

    def ci(x):
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]

    def season_block(R, B, H, w, fav_draws=None):
        n = R.shape[1]
        p_roi, p_hr = draws(R, B, H, np.ones((1, n)))
        d_roi, d_hr = draws(R, B, H, w)
        per_seed = (100 * R.sum(1) / B.sum(1)).tolist()
        out = {"n_matches": n, "n_runs": R.shape[0], "n_answers": int(R.size), "n_bets": int(B.sum()),
               "no_bet": int(R.size - B.sum()), "hit_rate": {"point": float(p_hr[0]), "ci95": ci(d_hr)},
               "roi": {"point": float(p_roi[0]), "ci95": ci(d_roi)}, "roi_per_seed": per_seed}
        return out, d_roi, float(p_roi[0])

    # ---- Baselines and K4 ------------------------------------------------------------------------------------------
    bb = json.load(open(HERE / "bookmaker_baseline.json"))
    markets, FAV = {}, {}
    k6 = []
    for col in COLS:
        for test in (T19, T25):
            od, w = ODDS_T[col, test], W[col, test]
            keys = sorted(od)
            fav_pick = {}
            ties = 0
            for k in keys:
                o = od[k][0]
                ties += sum(x == min(o) for x in o) > 1
                fav_pick[k] = OUTCOMES[o.index(min(o))]
            favrun = [{k: {"s": fav_pick[k], "t": fav_pick[k], "y": od[k][1]} for k in keys}]
            R, B, H = bet_matrix(favrun, keys, od, "score_line")
            fav, fav_d, fav_p = season_block(R, B, H, w)
            FAV[col, test] = (fav_d, fav_p)
            fav["ties_in_lowest_odds"] = ties
            fav["share_draw_favourites"] = 100 * sum(v == "draw" for v in fav_pick.values()) / len(keys)
            if col == "avg_closing":
                check("K4", abs(fav["hit_rate"]["point"] - bb[test]["favourite_acc"]) < 1e-9,
                      f"{test} favourite {fav['hit_rate']['point']} vs bookmaker_baseline.json {bb[test]['favourite_acc']}")
            inv = np.array([[1 / x for x in od[k][0]] for k in keys])
            S = inv.sum(1)
            every = np.array([od[k][0][OUTCOMES.index(od[k][1])] / 3 - 1 for k in keys])  # stake 1/3 on each result
            every_d = 100 * (w @ every) / w.sum(1)
            markets.setdefault(col, {})[SEASON[test]] = {
                "n_matches": len(keys), "favourite": fav,
                "every_result": {"roi": {"point": 100 * float(every.mean()), "ci95": ci(every_d)}},
                "overround_pct": {"mean": 100 * float((S - 1).mean()), "min": 100 * float((S - 1).min()),
                                  "max": 100 * float((S - 1).max())},
                "expected_roi_random_bet_pct": 100 * float((1 / S - 1).mean()),
                # added after seeing the results (Dec 13, 9:41 pm ET), a reading aid only: the odds' own chance that the
                # favourite wins (normalised inverse odds), to compare with its realised hit rate
                "favourite_implied_win_pct": 100 * float(np.mean([inv[i].max() / S[i] for i in range(len(keys))]))}
            k6.append(abs(float(draws(R, B, H, np.ones((1, len(keys))))[0][0]) - fav_p) < 1e-12)
    print("K4 favourite hit rate (AvgC):", {SEASON[t]: markets["avg_closing"][SEASON[t]]["favourite"]["hit_rate"]["point"] for t in (T19, T25)})

    # ---- Runs ------------------------------------------------------------------------------------------------------
    runs_out = {}
    k5 = []
    for col in COLS:
        for (arm, tag), (r19, r25, seeds) in arms.items():
            if col != "avg_closing" and arm != "real_PL_names_shown":
                continue
            for rule in RULES:
                e = {"model": NAMES[tag], "knowing": tag in KNOWING, "seeds": list(seeds)}
                dr = {}
                for test, rs in ((T19, r19), (T25, r25)):
                    od = ODDS_T[col, test]
                    keys = sorted(od)
                    R, B, H = bet_matrix(rs, keys, od, rule)
                    blk, d_roi, p_roi = season_block(R, B, H, W[col, test])
                    fav_d, fav_p = FAV[col, test]
                    blk["roi_minus_favourite"] = {"point": p_roi - fav_p, "ci95": ci(d_roi - fav_d)}
                    e[SEASON[test]] = blk
                    dr[test] = (d_roi, p_roi, d_roi - fav_d, p_roi - fav_p)
                    proi, phr = plain(rs, keys, od, rule)
                    k5.append(abs(proi - p_roi) < 1e-9 and abs(phr - blk["hit_rate"]["point"]) < 1e-9)
                    check("K5", k5[-1], f"{col} {arm} {tag} {rule} {test}: {proi} vs {p_roi}")
                e["before_minus_after"] = {
                    "roi": {"point": dr[T19][1] - dr[T25][1], "ci95": ci(dr[T19][0] - dr[T25][0])},
                    "roi_minus_favourite": {"point": dr[T19][3] - dr[T25][3], "ci95": ci(dr[T19][2] - dr[T25][2])}}
                runs_out.setdefault(col, {}).setdefault(rule, {}).setdefault(arm, {})[tag] = e
    print(f"K5 plain-loop ROI equal: {sum(k5)} of {len(k5)}")

    # ---- K2 (MD5) and K6 -------------------------------------------------------------------------------------------
    man = {}
    for line in open(RES / "RESTORE_MANIFEST.tsv"):
        if line.startswith("#"):
            continue
        p = line.rstrip("\n").split("\t")
        if p[0].startswith("restored"):
            man[(RES / p[1]).resolve()] = p[3]
    bad = [str(p) for p in READ if man.get(p) != md5(p)]
    check("K2", not bad and bool(READ), f"{len(bad)} of {len(READ)} files differ from the manifest: {bad[:5]}")
    print(f"K2 answer files read: {len(READ)}, MD5 equal to the manifest: {len(READ) - len(bad)}")
    check("K6", all(k6), "bootstrap with unit weights differs from the point")

    if FAILS:
        print("FAILED CHECKS (nothing written):")
        for f in FAILS[:40]:
            print("  ", f)
        sys.exit(1)

    out = {"status": "POST HOC, DESCRIPTIVE; NOT REGISTERED (chosen Dec 13, 2026, after the FinFM reviews)",
           "plan": "notes/results_betting_backtest_dec13.md, fixed Sun Dec 13, 2026, 9:36 pm ET, before any return was computed",
           "units": "roi and hit_rate in percent of stake / of bets; roi = mean over seeds of (sum of returns / bets)",
           "odds_source": "football-data.co.uk E0 2019-20 and 2025-26 (owner's hand download, Oct 25, 2026); summary numbers only",
           "bootstrap": {"draws": NB, "rng_seed": RNG_SEED, "unit": "match, all seeds together", "interval": "95% percentile"},
           "rules": {"score_line": "bet the result implied by the score line; no score, no bet",
                     "stated_result": "bet the stated result line (the score's result if missing)"},
           "arms": {"real_PL_names_shown": "real Premier League run, names shown (main)",
                    "real_PL_names_hidden": "the same run, names hidden",
                    "fake_PL": "fake Premier League run", "real_L2": "League Two real run (70B: Premier League 2024-25 pool)",
                    "fake_L2": "League Two fake run (70B: Premier League 2024-25 pool)", "five_shot": "5-shot prompting, no training"},
           "dixon_coles": "not computed: dc_baseline_dec7.json holds aggregates only; its inputs are outside this job",
           "checks": {"K1_equal": f"{sum(k1)} of {len(k1)}", "K2_files_md5_equal": f"{len(READ)} of {len(READ)}",
                      "K3_join": k3, "K4_favourite_equal": True, "K5_plain_equal": f"{sum(k5)} of {len(k5)}", "K6": True},
           "markets": markets, "runs": runs_out}
    if args.json:
        args.json.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
        print("wrote", args.json)

    # ---- Print the main table --------------------------------------------------------------------------------------
    f = lambda b: f"{b['point']:+6.1f} [{b['ci95'][0]:+6.1f}, {b['ci95'][1]:+6.1f}]"
    for col in COLS:
        mk = markets[col]
        print(f"\n== {col}: margin 19 {mk['2019-20']['overround_pct']['mean']:.2f}% / 25 {mk['2025-26']['overround_pct']['mean']:.2f}%;"
              f" random bet E[ROI] {mk['2019-20']['expected_roi_random_bet_pct']:+.2f} / {mk['2025-26']['expected_roi_random_bet_pct']:+.2f}")
        print(f"   favourite ROI 19 {f(mk['2019-20']['favourite']['roi'])}  25 {f(mk['2025-26']['favourite']['roi'])}"
              f"  (hit {mk['2019-20']['favourite']['hit_rate']['point']:.1f} / {mk['2025-26']['favourite']['hit_rate']['point']:.1f})")
        print(f"   every result ROI 19 {f(mk['2019-20']['every_result']['roi'])}  25 {f(mk['2025-26']['every_result']['roi'])}")
        for rule in RULES:
            for arm, d in runs_out[col][rule].items():
                print(f" -- {rule} | {arm}")
                for tag, e in d.items():
                    a, b = e["2019-20"], e["2025-26"]
                    print(f"   {NAMES[tag]:14s} s{len(e['seeds'])} bets {a['n_bets']:4d}/{a['n_answers']:4d} {b['n_bets']:4d}/{b['n_answers']:4d}"
                          f" hit {a['hit_rate']['point']:5.1f} {b['hit_rate']['point']:5.1f}  ROI19 {f(a['roi'])}  ROI25 {f(b['roi'])}"
                          f"  diff {f(e['before_minus_after']['roi'])}")


if __name__ == "__main__":
    main()
