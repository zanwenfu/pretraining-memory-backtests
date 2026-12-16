"""Per-match checks for the FinFM camera-ready (Dec 7, 2026). POST HOC: every analysis here was chosen after the FinFM
reviews (Dec 4, 2026); none was registered. CPU only, laptop, from the paper's one-start answer files restored from Drive
into rerun/restore_dec7/ (validated in notes/results_dec7_restore_validation.md: 3,124 of 3,124 recomputed values equal
the paper's). The stale two-start answer files elsewhere under rerun/ are never read: every answer-file read goes through a
guard that refuses any path outside rerun/restore_dec7/, and every file read is checked against the restore manifest's MD5.

    nice -n 10 python3 -I -B analysis/permatch_dec7.py --repo ~/IdeaProject/clean-repos/football-llm-scaling \
        [--json analysis/permatch_dec7.json]

Statistics: the paper's own code. Every interval is the club-aware 95% t interval (r18_s.spec + r18_s.t_based: the dyadic
club-robust variance plus a seed term, Satterthwaite degrees of freedom). A difference between two groups of matches (after
vs before the COVID restart; the other 180 vs the first 200) uses the weighting of rv12_s's COVID twin (the per-match value
times n/n_A in group A and -n/n_B in group B), so its point is mean(A) - mean(B), with one correction: each value is centred
on its own group's per-seed mean before r18_s.dyadic sees it (group_diff, centered=True). rv12_s's own computation centres
the weighted values on their overall mean, which adds about level^2 (1/n_A + 1/n_B) to the club variance; the paper's
printed COVID intervals (macros r13.covid.*.club.ci, not in the FinFM PDF) carry that inflation, most for the 70B. Both are
reported for the COVID real-fake gap; K3 and K11 check both. Holm (r13_s.holm) within each set of models named; for
differences "significant" means Holm p < 0.05 and a 95% interval that excludes zero on either side; for levels the same
two-sided rule (the paper's registered rule asks for the interval above zero). Exact score unless named.

Known-answer checks (K*) run first; if any fails the script prints the failures, writes nothing and exits 1:
  K1  (a)'s cell levels: real Premier League arm, names shown, 2019-20 and 2025-26, exact / result line first (rf) / result
      implied by the score (sf), ten models, equal macros.tex (h1.*, h3.*, rv9.olmo.*) to one decimal.
  K2  r13_s.covid() rerun on the restored files equals analysis/r13_s.json "covid" (every value, 1e-9).
  K3  The club-aware COVID twins (rv12_s's own code) equal rv12_s.json twins r13.covid.<m> (point, ci95, p) and the printed
      macros r13.covid.<m>.club and .club.ci (interval ends rounded outward, as make_macros.py prints them); this script's
      group_diff(centered=False) gives the same numbers.
  K4  The names gain (Eq. 1) on the 200 equals analysis/rv11_s.json plu10 (point, ci95, p), ten models.
  K5  The pool contrast on the 200 equals analysis/r18_s.json F1 club_t (point, ci95), six models.
  K6  The pool contrast and names gain on the other 180 and on all 380 equal analysis/rv30_s.json (point, ci95, p).
  K7  The odds' likeliest score (r12_s.fit_match) reproduces r12_s.json's ceiling accuracy, both seasons, both goal models.
  K8  The base-model probe's known share (P(true) >= 0.5) on the 200 2019-20 matches equals r12_s.json grid_real.knowledge.
  K9  rv29b's gate counts recomputed by rerun/rv29/rv29b_gate.py equal the rv29.* macros (6 -> 14 on 2025-26, etc.).
  K10 Every answer or probe file read from the restore has the manifest's MD5.
  K11 The centring: two synthetic contrasts with no spread inside either group (constant; 1 in A and 0 in B) give their exact
      difference with a zero-width interval centred, and a non-zero width uncentred; on the real COVID real-fake gaps (six
      models) the centred match-level variance equals the Welch two-sample variance within 5% and a 10,000-shuffle permutation
      of the no-crowd labels gives a spread within 25% of it.
  K12 Each covariate difference's point equals mean(other 180) - mean(first 200).

Analyses (all post hoc):
  (a) before_after  Before minus after the cutoff (2019-20 minus 2025-26), real Premier League arm, names shown, ten models
      (the six knowing models with five seeds, the Qwen models and OLMo-2-7B with three, as printed): exact score, result
      line first (rf, as the Dec 7 table's "stated result"), result implied by the score (sf). Also the same difference
      minus a memory-free baseline's (rf, sf: the closing-odds favourite; exact: the odds' likeliest score under
      Dixon-Coles, the goal model rv30's registered H4 rule picked). Holm over the ten in each row set.
  (b) covid  The 52 2019-20 test matches from the June 17, 2020 restart (no crowds) vs the other 148: the names gain
      (ten models; 2019-20 terms on the subset, 2025-26 terms on all 200), the real-fake gap and the pool contrast (six
      knowing models, five seeds), each on both groups and the difference; the same on the other 180 (rv30) and on all
      380. Holm over the ten or the six in each set.
  (c) rest180  Why the other 180 gave smaller effects: the pool contrast split into its real-arm part (known real -
      unknown real) and fake-arm part (known fake - unknown fake), and into the known-pool and unknown-pool gaps, on the
      200 and on the 180, with 180-minus-200 differences; each arm's own accuracy, 180 minus 200; the names gain's two
      season parts the same way; the two sets compared on the odds' surprise (the odds' probability of the actual score and
      of the actual result), goals, draws, the favourite's hit rate and the no-crowd share; the pool contrast on high- vs
      low-surprise matches (all 380, split at the median odds probability of the actual score) and on draws vs other
      results; a rough composition arithmetic (share difference x effect difference) for surprise, crowds and draws; and
      the pool contrast on matches the base
      model knows vs does not know in its probe (P(true) >= 0.5), on the 200 only (no probe exists for the 180).
  (d) planting  rv29b (Qwen2.5-7B, 100 2019-20 scores planted in ten formats): the greedy direct-question answers on the
      200 2025-26 matches before and after planting: their score distribution, which true scores the hits fall on, the
      hits expected by chance from each answer distribution (answers shuffled across matches), the 2019-20 unplanted
      half as a reference, the grid probe's probabilities, and the chat form.
The JSON holds aggregates only (no per-match rows).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # never write __pycache__ into analysis/ or the parser's repository

import argparse
import contextlib
import csv
import functools
import hashlib
import importlib.util
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

RES = (ROOT / "rerun" / "restore_dec7").resolve()
RR_RES = RES / "rerun"
NAMES = {"l31i": "Llama-3.1-8B", "l3i": "Llama-3-8B", "mi": "Mistral-7B", "g2i": "Gemma-2-9B", "g3i": "Gemma-3-12B",
         "l70i": "Llama-3.1-70B", "q7i": "Qwen2.5-7B", "q14i": "Qwen2.5-14B", "q3": "Qwen3-8B", "o7i": "OLMo-2-7B"}
T19, M19, T25, M25 = "test_known19", "test_known19_mask", "test_known25", "test_known25_mask"
A19, AM19, A25, AM25 = "test_all19", "test_all19_mask", "test_all25", "test_all25_mask"
R19, RM19, R25, RM25 = "test_rest19", "test_rest19_mask", "test_rest25", "test_rest25_mask"
RESTART = "2020-06-17"
FAILS = []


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


def check(name, ok, detail=""):
    if not ok:
        FAILS.append(f"{name}: {detail}")
    return ok


def close(a, b, tol=1e-9):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    import numpy as np
    from scipy import stats as sstats

    import r10_s
    import r11_s
    import r12_s
    import r13_s
    import r14_s
    import r18_s
    import r22_s
    import rerun_numbers as rn
    import rv11_s
    import rv12_s
    import rv30_s  # importing it patches r18_s.teams; replaced below with a version that reads the restored rv30 prompts
    from bookmaker_baseline import NAMES as TEAMNAMES, ODDS, OUTCOMES

    LAPTOP_RR = rn.RR
    unbold = lambda s: parse_output(s.replace("**", ""))
    r10_s.PARSE = unbold
    SIX, FOUR = tuple(rv11_s.SIX), tuple(rv11_s.FOUR)
    TEN = SIX + FOUR
    S5 = (42, 43, 44, 45, 46)
    AVG = ("AvgCH", "AvgCD", "AvgCA")
    M = read_macros(ROOT / "paper_v2" / "macros.tex")

    # ---- Point every answer loader at the restored tree; refuse anything else --------------------------------------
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
    r10_s.RR = RR_RES                     # r10_s.runs: seeds 42-44 via old_dir(), 45-46 via RR/r10s
    r12_s.RR = RR_RES                     # r12_s.load5: the 70B's 2024-25 pool
    r12_s.S12 = r13_s.S12 = RR_RES / "r12s" / "results"   # not restored: any use returns None instead of a stale file
    r22_s.D = RR_RES / "r22" / "results" / "o7i"
    _market = r10_s.market

    def market(test, cols):  # market() reads only prompts (laptop copies, MD5-equal to the final tree) and the odds
        old = r10_s.RR
        r10_s.RR = LAPTOP_RR
        try:
            return _market(test, cols)
        finally:
            r10_s.RR = old

    for mod in (r10_s, r13_s, r14_s, r18_s, rv11_s, rv12_s):
        if getattr(mod, "market", None) is _market:
            mod.market = market
    _teams18 = rv30_s._teams
    P30 = RR_RES / "rv30" / "prompts"

    @functools.lru_cache(maxsize=None)
    def teams(test):
        b = r18_s.base(test)
        if b.startswith("test_rest") or b.startswith("test_all"):
            s = b[-2:]
            files = [P30 / f"test_rest{s}.jsonl"] + ([LAPTOP_RR / "r7f2" / "prompts" / f"test_known{s}.jsonl"] if b.startswith("test_all") else [])
            out = {}
            for f in files:
                for line in open(f):
                    m = json.loads(line)["metadata"]
                    out[m["fixture_id"]] = (m["home_team"], m["away_team"])
            return out
        return _teams18(test)

    r18_s.teams = teams
    rv30_s.teams = teams

    arm, holm, sub, vals, keys_of = r13_s.arm, r13_s.holm, rv12_s.sub, rv12_s.vals, r14_s.keys_of

    def rest(tag, cell, test, seeds):
        return r11_s.load_dir(RR_RES / "rv30" / "results" / tag, cell, tuple(seeds), test, str(P30))

    def known(tag, cell, test, seeds):
        return arm(tag, cell, test, tuple(seeds)) if tag != "o7i" else r22_s.runs({"known_real": "kr"}[cell], test, tuple(seeds))

    def all380(tag, cell, test, seeds):
        k, r = test.replace("test_all", "test_known"), test.replace("test_all", "test_rest")
        a, b = known(tag, cell, k, seeds), rest(tag, cell, r, seeds)
        return rv30_s.join(a, b) if a and b else None

    def club(terms, metric="exact"):
        S, info = r18_s.spec(terms, metric)
        point = sum(c * m.mean() for c, _, _, m in S)
        t = r18_s.t_based(S, info, point)
        return {"point": 100 * float(point), "ci95": t["ci95"], "p": t["p"], "df": t["df"],
                "se_club": t["se_club"], "se_seed": t["se_seed"], "n": {b: x[0] for b, x in info.items()}}

    def group_diff(terms, A, metric="exact", f=None, centered=True, raw=False):
        """mean(A) - mean(B) of the contrast in terms, B = the other matches of each test season; club-aware.

        The per-match values are weighted n/n_A in A and -n/n_B in B, as rv12_s's COVID twin does, so the point is
        mean(A) - mean(B) and the seed term is the per-seed spread of that difference (r18_s.t_based, unchanged).
        centered=False is rv12_s's own computation (club_v on the weighted values): r18_s.dyadic then centres every weighted
        value on the overall mean, which adds the groups' levels to the club variance (about level^2 (1/n_A + 1/n_B)), so its
        intervals are too wide whenever the contrast's level is far from zero. centered=True (used for every result here)
        centres each value on its own group's per-seed mean before weighting and adds back the per-seed point, so
        r18_s.dyadic sees the influence of each match on mean(A) - mean(B) while the point and the seed term stay the same."""
        by = defaultdict(list)
        for _, _, t, rs in terms:
            by[r18_s.base(t)].extend(rs)
        keys = {b: keys_of(v) for b, v in by.items()}
        W, INA, info, nA = {}, {}, {}, {}
        for b, ks in keys.items():
            ina = np.array([k in A for k in ks])
            na, nb = int(ina.sum()), int((~ina).sum())
            assert na and nb, (b, na, nb)
            nA[b] = (na, nb)
            W[b], INA[b] = np.where(ina, len(ks) / na, -len(ks) / nb), ina
            tm = r18_s.teams(b)
            clubs = sorted({x for k in ks for x in tm[k]})
            ix = {c: i for i, c in enumerate(clubs)}
            info[b] = (len(ks), np.array([ix[tm[k][0]] for k in ks]), np.array([ix[tm[k][1]] for k in ks]), len(clubs))
        hx = f or (lambda r: float(r10_s.hit(r, metric)))
        S = []
        for c, lab, t, rs in terms:
            b = r18_s.base(t)
            X = np.array([[hx(r[k]) for k in keys[b]] for r in rs], dtype=float)  # seeds x matches
            w, ina = W[b], INA[b]
            V = X * w
            if centered:
                mu = np.where(ina, X[:, ina].mean(1, keepdims=True), X[:, ~ina].mean(1, keepdims=True))
                V = w * (X - mu) + V.mean(1, keepdims=True)
            S.append((c, lab, b, V))
        if raw:
            return S, info
        point = sum(c * m.mean() for c, _, _, m in S)
        x = r18_s.t_based(S, info, point)
        return {"point": 100 * float(point), "ci95": x["ci95"], "p": x["p"], "df": x["df"], "se_club": x["se_club"],
                "se_seed": x["se_seed"], "n_A_B": nA}

    def holm_set(d, key="p"):
        h = holm({t: e[key] for t, e in d.items() if e is not None})
        for t, e in d.items():
            if e is not None:
                e["p_holm"] = h[t]["p_holm"]
                e["significant"] = bool(h[t]["reject"] and (e["ci95"][0] > 0 or e["ci95"][1] < 0))
        return d

    def eq1(r, t19=T19, m19=M19, t25=T25, m25=M25, keys19=None):
        """Names gain terms (Eq. 1); the 2019-20 terms restricted to keys19 if given."""
        f = (lambda rs: sub(rs, keys19)) if keys19 is not None else (lambda rs: rs)
        return [(1, "u", t19, f(r[t19])), (-1, "u", m19, f(r[m19])), (-1, "u", t25, r[t25]), (1, "u", m25, r[m25])]

    def meta_of(files):
        out = {}
        for f in files:
            for line in open(f):
                m = json.loads(line)["metadata"]
                out[m["fixture_id"]] = m
        return out

    P7 = LAPTOP_RR / "r7f2" / "prompts"
    meta19, meta25 = meta_of([P7 / f"{T19}.jsonl"]), meta_of([P7 / f"{T25}.jsonl"])
    metaR19, metaR25 = meta_of([P30 / f"{R19}.jsonl"]), meta_of([P30 / f"{R25}.jsonl"])
    out = {"status": "POST HOC (chosen Dec 7, 2026, after the FinFM reviews); nothing here was registered",
           "definitions": __doc__, "known_answer": {}}
    KA = out["known_answer"]

    # =================================================================================================================
    # (a) before/after, with K1
    # =================================================================================================================
    pl = {tag: rv11_s.pl_runs(tag) for tag in TEN}
    k1 = []
    for tag in TEN:
        r, seeds = pl[tag]
        for test, tk in ((T19, "k19"), (T25, "k25")):
            for metric, mk in (("exact", "ex"), ("result_first", "rf"), ("score_first", "sf")):
                rs = r[test]
                val = 100 * sum(r10_s.hit(x, metric) for run in rs for x in run.values()) / sum(len(run) for run in rs)
                key = (f"h3.{tk}.kr.{mk}" if tag == "l70i" else f"rv9.olmo.{tk}.kr.{mk}" if tag == "o7i" else f"h1.{tag}.{tk}.kr.{mk}")
                if key in M:
                    k1.append((key, f"{val:.1f}", M[key]))
                    check("K1", f"{val:.1f}" == M[key], f"{key} {val:.3f} vs {M[key]}")
                elif not (tag == "o7i" and mk != "ex"):
                    check("K1", False, f"{key} missing in macros.tex")
    KA["K1_cell_levels"] = {"compared": len(k1), "equal": sum(a == b for _, a, b in k1)}
    print(f"K1 cell levels vs macros.tex: {KA['K1_cell_levels']}")

    # K7: odds' likeliest score and the odds' probabilities, per match (2019-20: all 380; 2025-26: the 200)
    def odds_table(season_dir, metas):
        rows = {}
        for r in csv.DictReader(open(ODDS / season_dir / "E0.csv", encoding="utf-8-sig")):
            d, m, y = r["Date"].split("/")
            rows[(f"{y if len(y) == 4 else '20' + y}-{m}-{d}", TEAMNAMES.get(r["HomeTeam"], r["HomeTeam"]),
                  TEAMNAMES.get(r["AwayTeam"], r["AwayTeam"]))] = r
        out_ = {}
        for fid, md in metas.items():
            r = rows[(md["date"], md["home_team"], md["away_team"])]
            assert f"{r['FTHG']}-{r['FTAG']}" == md["score"], fid
            gh, ga = (int(x) for x in md["score"].split("-"))
            p1x2 = r12_s.implied(r, AVG)
            pover = r12_s.implied(r, ("AvgC>2.5", "AvgC<2.5"))[0]
            e = {"p_result": float(p1x2[OUTCOMES.index(md["result"])]), "fav": OUTCOMES[int(np.argmax(p1x2))], "y": md["result"],
                 "goals": gh + ga}
            for name, dc in (("dc", True), ("po", False)):
                mtx, _ = r12_s.fit_match(p1x2, pover, dc)
                i, j = np.unravel_index(np.argmax(mtx), mtx.shape)
                e[f"modal_{name}"] = (int(i), int(j))
                e[f"p_score_{name}"] = float(mtx[gh, ga]) if gh < mtx.shape[0] and ga < mtx.shape[1] else 0.0
            e["gt"] = (gh, ga)
            out_[fid] = e
        return out_

    odds19 = odds_table("E0_2019-20", {**meta19, **metaR19})
    odds25 = odds_table("E0_2025-26", meta25)
    ceil = json.load(open(HERE / "r12_s.json"))["ceiling"]
    k7 = {}
    for test, od, ids in ((T19, odds19, meta19), (T25, odds25, meta25)):
        for name, key in (("dc", "dixon_coles"), ("po", "poisson")):
            acc = 100 * float(np.mean([od[k][f"modal_{name}"] == od[k]["gt"] for k in ids]))
            k7[f"{test}.{key}"] = [acc, ceil[test][key]["realised_acc_modal_pct"]]
            check("K7", close(acc, ceil[test][key]["realised_acc_modal_pct"], 1e-9), f"{test} {key} {acc} vs {ceil[test][key]['realised_acc_modal_pct']}")
    KA["K7_odds_ceiling"] = k7
    print("K7 odds likeliest-score accuracy vs r12_s.json:", {k: round(v[0], 2) for k, v in k7.items()})
    odds_model = json.load(open(HERE / "rv30_s.json"))["h4"]["odds_model"]
    assert odds_model == "dixon_coles"

    def odds_rows(od, ids):
        return [{k: {"match": k, "y": od[k]["y"], "gt": od[k]["gt"], "t": None, "s": None, "g": od[k]["modal_dc"]} for k in ids}]

    fav19, fav25 = r10_s.fav_rows(market(T19, AVG)), r10_s.fav_rows(market(T25, AVG))
    o19, o25 = odds_rows(odds19, meta19), odds_rows(odds25, meta25)
    A = out["a_before_after"] = {"what": "2019-20 minus 2025-26, real Premier League arm, names shown; points",
                                 "baselines": {}, "rows": {}}
    for metric, b19, b25, bname in (("exact", o19, o25, "odds' likeliest score (Dixon-Coles)"),
                                    ("result_first", fav19, fav25, "closing-odds favourite"),
                                    ("score_first", fav19, fav25, "closing-odds favourite")):
        bl = club([(1, "b", T19, b19), (-1, "b", T25, b25)], metric)
        bl["level_19"] = 100 * float(np.mean([r10_s.hit(x, metric) for x in b19[0].values()]))
        bl["level_25"] = 100 * float(np.mean([r10_s.hit(x, metric) for x in b25[0].values()]))
        A["baselines"][metric] = {"baseline": bname, **bl}
        raw, adj = {}, {}
        for tag in TEN:
            r, seeds = pl[tag]  # OLMo-2-7B's result lines are scored the same way (the macros print its exact score only)
            raw[tag] = club([(1, "kr", T19, r[T19]), (-1, "kr", T25, r[T25])], metric)
            raw[tag]["seeds"] = list(seeds)
            raw[tag]["level_19"] = 100 * float(np.mean([r10_s.hit(x, metric) for run in r[T19] for x in run.values()]))
            raw[tag]["level_25"] = 100 * float(np.mean([r10_s.hit(x, metric) for run in r[T25] for x in run.values()]))
            adj[tag] = club([(1, "kr", T19, r[T19]), (-1, "b", T19, b19), (-1, "kr", T25, r[T25]), (1, "b", T25, b25)], metric)
        A["rows"][metric] = {"raw": holm_set(raw), "minus_baseline": holm_set(adj)}
    print("(a) done")

    # =================================================================================================================
    # (b) COVID, with K2-K6
    # =================================================================================================================
    J13 = json.load(open(HERE / "r13_s.json"))["covid"]
    cov = r13_s.covid()
    check("K2", close(cov, J13), "r13_s.covid() differs from r13_s.json covid")
    KA["K2_r13_covid_equal"] = close(cov, J13)
    print("K2 r13_s.covid() reproduces r13_s.json covid:", KA["K2_r13_covid_equal"])

    after19 = {k for k, m in meta19.items() if m["date"] >= RESTART}
    before19 = set(meta19) - after19
    afterR19 = {k for k, m in metaR19.items() if m["date"] >= RESTART}
    beforeR19 = set(metaR19) - afterR19
    nocrowd = after19 | afterR19
    # K3: rv12_s's own twin code, then group_diff on the same terms
    J12 = json.load(open(HERE / "rv12_s.json"))["twins"]
    w = {k: (len(meta19) / len(after19) if k in after19 else -len(meta19) / (len(meta19) - len(after19))) for k in meta19}
    hx = lambda r: float(r["g"] == r["gt"])
    num = lambda s: [float(x) for x in re.findall(r"[-+]?\d+\.\d+|[-+]?\d+", s.replace("$-$", "-").replace("$", ""))]
    k3 = {}
    for m in SIX:
        a, b = arm(m, "known_real", T19, S5), arm(m, "known_fake", T19, S5)
        x = rv12_s.club_v([(1, "kr", T19, vals(a, hx, w=w)), (-1, "kf", T19, vals(b, hx, w=w))])
        ref = J12[f"r13.covid.{m}"]
        ok = close(x["point"], ref["point"]) and close(x["ci95"], ref["ci95"]) and close(x["p"], ref["p"])
        mp, mci = num(M[f"r13.covid.{m}.club"]), num(M[f"r13.covid.{m}.club.ci"])
        # make_macros.py prints interval ends rounded outward (its Lo/Hi classes: floor the lower end, ceil the upper)
        outward = [math.floor(x["ci95"][0] * 10 + 1e-6) / 10, math.ceil(x["ci95"][1] * 10 - 1e-6) / 10]
        okm = abs(mp[-1] - round(x["p"], 2)) < 1e-9 and close(mci, outward, 1e-9)
        g = group_diff([(1, "kr", T19, a), (-1, "kf", T19, b)], after19, centered=False)
        okg = close(g["point"], x["point"], 1e-9) and close(g["ci95"], x["ci95"], 1e-9)
        k3[m] = {"json": ok, "macros": okm, "group_diff_uncentered_same": okg}
        check("K3", ok and okm and okg, f"{m} json {ok} macros {okm} group_diff {okg}")
    KA["K3_covid_twins"] = k3
    print("K3 COVID club-aware twins:", k3)

    # K11: the centring in group_diff. (i) Synthetic contrasts with no spread inside each group: their difference is known
    # exactly, so a correct interval has zero width; the uncentred computation must not (it is the reason for the change).
    # (ii) On real answers (the COVID real-fake gap, every knowing model), the centred match-level variance r18_s.dyadic
    # returns must equal the textbook two-sample (Welch) variance up to the n/(n-1) factors, and a permutation of the
    # no-crowd labels (10,000 shuffles, matches only) must give a spread close to it.
    k11 = {"synthetic": {}, "real": {}}
    one = [{k: {"g": (1, 1), "gt": (1, 1)} for k in meta19}]
    step = [{k: {"g": (1, 1), "gt": (1, 1) if k in after19 else (0, 0)} for k in meta19}]
    for name, rs, want in (("constant", one, 0.0), ("step", step, 100.0)):
        gc = group_diff([(1, "x", T19, rs)], after19)
        gu = group_diff([(1, "x", T19, rs)], after19, centered=False)
        k11["synthetic"][name] = {"want": want, "centred": [gc["point"], gc["ci95"]], "uncentred": [gu["point"], gu["ci95"]]}
        check("K11", close(gc["point"], want, 1e-9) and close(gc["ci95"], [want, want], 1e-9), f"{name} centred {gc}")
        check("K11", gu["ci95"][1] - gu["ci95"][0] > 1.0, f"{name} uncentred width {gu['ci95']}")
    prng = np.random.default_rng(11)
    for m in SIX:
        a, b = arm(m, "known_real", T19, S5), arm(m, "known_fake", T19, S5)
        Sx, infox = group_diff([(1, "kr", T19, a), (-1, "kf", T19, b)], after19, raw=True)
        vd, iid = r18_s.dyadic(Sx, infox)
        ks = keys_of(a, b)
        gk = np.array([np.mean([r10_s.hit(r[k], "exact") for r in a]) - np.mean([r10_s.hit(r[k], "exact") for r in b]) for k in ks])
        ina = np.array([k in after19 for k in ks])
        welch = math.sqrt(gk[ina].var(ddof=1) / ina.sum() + gk[~ina].var(ddof=1) / (~ina).sum())
        perm = []
        for _ in range(10_000):
            sh = prng.permutation(ina)
            perm.append(gk[sh].mean() - gk[~sh].mean())
        psd = float(np.std(perm))
        gc = group_diff([(1, "kr", T19, a), (-1, "kf", T19, b)], after19)
        gu = group_diff([(1, "kr", T19, a), (-1, "kf", T19, b)], after19, centered=False)
        k11["real"][m] = {"match_level_se_centred": 100 * math.sqrt(iid), "welch_se": 100 * welch, "permutation_sd": 100 * psd,
                          "club_se_centred": gc["se_club"], "club_se_uncentred_paper": gu["se_club"],
                          "ci95_centred": gc["ci95"], "ci95_uncentred_paper": gu["ci95"]}
        check("K11", abs(math.sqrt(iid) / welch - 1) < 0.05, f"{m} dyadic iid {math.sqrt(iid)} vs welch {welch}")
        check("K11", abs(psd / welch - 1) < 0.25, f"{m} permutation sd {psd} vs welch {welch}")
    KA["K11_centring"] = k11
    print("K11 centring: synthetic", {k: (round(v["centred"][0], 3), [round(x, 3) for x in v["centred"][1]]) for k, v in k11["synthetic"].items()},
          "| real (Welch, perm SD, centred club SE, uncentred club SE):",
          {m: [round(v[x], 1) for x in ("welch_se", "permutation_sd", "club_se_centred", "club_se_uncentred_paper")] for m, v in k11["real"].items()})

    # K4: names gain on the 200
    J11 = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"]
    k4 = {}
    for tag in TEN:
        r, seeds = pl[tag]
        x = club(eq1(r))
        ref = J11[tag]
        k4[tag] = close(x["point"], ref["unlock"], 1e-6) and close(x["ci95"], ref["ci95"], 1e-6) and close(x["p"], ref["p"], 1e-6)
        check("K4", k4[tag], f"{tag} {x['point']} vs {ref['unlock']}")
    KA["K4_names_gain_200"] = k4
    print("K4 names gain on the 200 vs rv11_s.json:", all(k4.values()))

    # K5: pool contrast on the 200
    J18 = json.load(open(HERE / "r18_s.json"))["clubs"]["family_27"]["tests"]

    def cells200(tag):
        u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        return {"kr": arm(tag, "known_real", T19, S5), "kf": arm(tag, "known_fake", T19, S5), "ur": arm(tag, u[0], T19, S5),
                "uf": arm(tag, u[1], T19, S5)}

    def cells180(tag):
        u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        return {"kr": rest(tag, "known_real", R19, S5), "kf": rest(tag, "known_fake", R19, S5), "ur": rest(tag, u[0], R19, S5),
                "uf": rest(tag, u[1], R19, S5)}

    def cells380(tag):
        u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        return {"kr": all380(tag, "known_real", A19, S5), "kf": all380(tag, "known_fake", A19, S5),
                "ur": all380(tag, u[0], A19, S5), "uf": all380(tag, u[1], A19, S5)}

    C200 = {tag: cells200(tag) for tag in SIX}
    C180 = {tag: cells180(tag) for tag in SIX}
    C380 = {tag: cells380(tag) for tag in SIX}
    pool = lambda c, t: [(1, "kr", t, c["kr"]), (-1, "kf", t, c["kf"]), (-1, "ur", t, c["ur"]), (1, "uf", t, c["uf"])]
    gap = lambda c, t: [(1, "kr", t, c["kr"]), (-1, "kf", t, c["kf"])]
    k5 = {}
    for tag in SIX:
        x = club(pool(C200[tag], T19))
        ref = J18[f"F1 interaction {r18_s.MODELS[tag]}"]
        k5[tag] = close(x["point"], ref["point"], 1e-6) and close(x["ci95"], ref["club_t"]["ci95"], 1e-6)
        check("K5", k5[tag], f"{tag} {x['point']} vs {ref['point']}")
    KA["K5_pool_contrast_200"] = k5
    print("K5 pool contrast on the 200 vs r18_s.json:", all(k5.values()))

    # K6: rv30_s.json new_180 and all_380
    J30 = json.load(open(HERE / "rv30_s.json"))
    RN = {}  # names-gain runs on the 180 and the 380
    k6 = {}
    for part, CC, t19 in (("new_180", C180, R19), ("all_380", C380, A19)):
        for tag in SIX:
            x, ref = club(pool(CC[tag], t19)), J30[part]["h1"]["models"][tag]
            ok = close(x["point"], ref["point"], 1e-6) and close(x["ci95"], ref["ci95"], 1e-6) and close(x["p"], ref["p"], 1e-6)
            k6[f"{part}.h1.{tag}"] = ok
            check("K6", ok, f"{part} h1 {tag} {x['point']} vs {ref['point']}")
        for tag in TEN:
            ref = J30[part]["h2"]["models"][tag]
            seeds = tuple(pl[tag][1])
            check("K6", list(seeds) == ref["seeds"], f"{tag} seeds {seeds} vs {ref['seeds']}")
            ld = rest if part == "new_180" else all380
            ts = (R19, RM19, R25, RM25) if part == "new_180" else (A19, AM19, A25, AM25)
            rr = {t: ld(tag, "known_real", t, seeds) for t in ts}
            RN[part, tag] = rr
            x = club(eq1(rr, *ts))
            ok = close(x["point"], ref["point"], 1e-6) and close(x["ci95"], ref["ci95"], 1e-6) and close(x["p"], ref["p"], 1e-6)
            k6[f"{part}.h2.{tag}"] = ok
            check("K6", ok, f"{part} h2 {tag} {x['point']} vs {ref['point']}")
    KA["K6_rv30"] = {"compared": len(k6), "equal": sum(k6.values())}
    print("K6 rv30 new_180 and all_380 (point, ci95, p):", KA["K6_rv30"])

    # (b) new analyses
    B = out["b_covid"] = {"restart": RESTART,
                          "n": {"first_200": {"no_crowd": len(after19), "other": len(before19)},
                                "other_180": {"no_crowd": len(afterR19), "other": len(beforeR19)},
                                "all_380": {"no_crowd": len(nocrowd), "other": 380 - len(nocrowd)}},
                          "reproduced_existing_check": "r13_s.json covid and rv12_s.json twins r13.covid.* (K2, K3)"}
    for part, ks_after, ks_before, ts, getr in (
            ("first_200", after19, before19, (T19, M19, T25, M25), lambda tag: pl[tag][0]),
            ("other_180", afterR19, beforeR19, (R19, RM19, R25, RM25), lambda tag: RN["new_180", tag]),
            ("all_380", nocrowd, before19 | beforeR19, (A19, AM19, A25, AM25), lambda tag: RN["all_380", tag])):
        res = B[part] = {}
        ng = {"no_crowd": {}, "crowd": {}, "no_crowd_minus_crowd": {}}
        for tag in TEN:
            r = getr(tag)
            ng["no_crowd"][tag] = club(eq1(r, *ts, keys19=ks_after))
            ng["crowd"][tag] = club(eq1(r, *ts, keys19=ks_before))
            ng["no_crowd_minus_crowd"][tag] = group_diff(eq1(r, *ts)[:2], ks_after)
        res["names_gain"] = {k: holm_set(v) for k, v in ng.items()}
        CC = {"first_200": C200, "other_180": C180, "all_380": C380}[part]
        t19 = ts[0]
        for name, f in (("real_fake_gap", gap), ("pool_contrast", pool)):
            d = {"no_crowd": {}, "crowd": {}, "no_crowd_minus_crowd": {}}
            for tag in SIX:
                c = CC[tag]
                d["no_crowd"][tag] = club([(cf, lab, t, sub(rs, ks_after)) for cf, lab, t, rs in f(c, t19)])
                d["crowd"][tag] = club([(cf, lab, t, sub(rs, ks_before)) for cf, lab, t, rs in f(c, t19)])
                d["no_crowd_minus_crowd"][tag] = group_diff(f(c, t19), ks_after)
            res[name] = {k: holm_set(v) for k, v in d.items()}
        # the paper's own (uncentred, rv12_s) computation of the same differences, for comparison only
        res["real_fake_gap_paper_uncentred"] = holm_set({tag: group_diff(gap(CC[tag], t19), ks_after, centered=False) for tag in SIX})
    print("(b) done")

    # =================================================================================================================
    # (c) the other 180
    # =================================================================================================================
    Cx = out["c_rest180"] = {}
    ids200, ids180 = set(meta19), set(metaR19)
    parts = {"pool_contrast": pool,
             "real_arm_part": lambda c, t: [(1, "kr", t, c["kr"]), (-1, "ur", t, c["ur"])],
             "fake_arm_part": lambda c, t: [(1, "kf", t, c["kf"]), (-1, "uf", t, c["uf"])],
             "known_pool_gap": gap,
             "unknown_pool_gap": lambda c, t: [(1, "ur", t, c["ur"]), (-1, "uf", t, c["uf"])]}
    dec = Cx["decomposition"] = {"note": "pool contrast = real_arm_part - fake_arm_part = known_pool_gap - unknown_pool_gap",
                                 "first_200": {}, "other_180": {}, "other_180_minus_first_200": {}}
    for name, f in parts.items():
        d2, d1, dd = {}, {}, {}
        for tag in SIX:
            d2[tag], d1[tag] = club(f(C200[tag], T19)), club(f(C180[tag], R19))
            dd[tag] = group_diff(f(C380[tag], A19), ids180)
        dec["first_200"][name], dec["other_180"][name], dec["other_180_minus_first_200"][name] = holm_set(d2), holm_set(d1), holm_set(dd)
    lev = Cx["cell_levels"] = {}
    for tag in SIX:
        lev[tag] = {s: {c: 100 * float(np.mean([r10_s.hit(x, "exact") for run in CC[tag][c] for x in run.values()])) for c in ("kr", "kf", "ur", "uf")}
                    for s, CC in (("first_200", C200), ("other_180", C180))}
    # each arm's own exact-score accuracy, other 180 minus first 200 (club-aware, centred); Holm over the six per arm
    cd = Cx["cell_level_diff_180_minus_200"] = {}
    for cell in ("kr", "kf", "ur", "uf"):
        cd[cell] = holm_set({tag: group_diff([(1, cell, A19, C380[tag][cell])], ids180) for tag in SIX})
        for tag in SIX:
            check("K12", close(cd[cell][tag]["point"], lev[tag]["other_180"][cell] - lev[tag]["first_200"][cell], 1e-9), f"{tag} {cell} level diff")
    # the names gain's two season parts (shown - hidden on each season), 200 vs 180
    ngp = Cx["names_gain_parts"] = {"note": "names gain = 2019_20_shown_minus_hidden + 2025_26_hidden_minus_shown",
                                    "first_200": {}, "other_180": {}, "other_180_minus_first_200": {}}
    for k_, lab_ in (("2019_20_shown_minus_hidden", 0), ("2025_26_hidden_minus_shown", 2)):
        d2, d1, dd = {}, {}, {}
        for tag in TEN:
            d2[tag] = club(eq1(pl[tag][0])[lab_:lab_ + 2])
            d1[tag] = club(eq1(RN["new_180", tag], R19, RM19, R25, RM25)[lab_:lab_ + 2])
            dd[tag] = group_diff(eq1(RN["all_380", tag], A19, AM19, A25, AM25)[lab_:lab_ + 2], ids180 | set(metaR25))
        ngp["first_200"][k_], ngp["other_180"][k_], ngp["other_180_minus_first_200"][k_] = holm_set(d2), holm_set(d1), holm_set(dd)
    dd = {}
    for tag in TEN:
        dd[tag] = group_diff(eq1(RN["all_380", tag], A19, AM19, A25, AM25), ids180 | set(metaR25))
    ngp["other_180_minus_first_200"]["names_gain"] = holm_set(dd)
    # covariates of the two 2019-20 sets
    cvs = {"odds_p_actual_score_dixon_coles": lambda k: odds19[k]["p_score_dc"],
           "odds_p_actual_score_poisson": lambda k: odds19[k]["p_score_po"],
           "odds_p_actual_result": lambda k: odds19[k]["p_result"],
           "favourite_won": lambda k: float(odds19[k]["fav"] == odds19[k]["y"]),
           "odds_likeliest_score_right_dixon_coles": lambda k: float(odds19[k]["modal_dc"] == odds19[k]["gt"]),
           "total_goals": lambda k: odds19[k]["goals"] / 100.0,  # club_v reports 100 x the mean; divided so it prints in goals
           "draw": lambda k: float(odds19[k]["y"] == "draw"),
           "no_crowd": lambda k: float(k in nocrowd)}
    cov_res = {}
    ident = [{k: k for k in ids200 | ids180}]  # one "run" whose row for a match is the match itself; fn reads the covariate
    for name, fn in cvs.items():
        e = group_diff([(1, "x", A19, ident)], ids180, f=fn)
        cov_res[name] = {"first_200": 100 * float(np.mean([fn(k) for k in ids200])), "other_180": 100 * float(np.mean([fn(k) for k in ids180])),
                         "diff": e["point"], "ci95": e["ci95"], "p": e["p"]}
        check("K12", close(e["point"], cov_res[name]["other_180"] - cov_res[name]["first_200"], 1e-9), f"covariate {name} point")
    holm_set(cov_res)
    Cx["covariates"] = {"note": "values are 100 x the mean (so probabilities and shares print in %, total_goals in goals); "
                                "diff = other 180 minus first 200, club-aware; Holm over the covariates", **cov_res}
    # does the pool contrast follow the odds' surprise? (all 380, split at the median odds probability of the actual score)
    med = float(np.median([odds19[k]["p_score_dc"] for k in ids200 | ids180]))
    hi = {k for k in ids200 | ids180 if odds19[k]["p_score_dc"] > med}
    sur = {"median_p_actual_score_dixon_coles": 100 * med, "n_unsurprising": len(hi), "unsurprising": {}, "surprising": {},
           "unsurprising_minus_surprising": {}, "share_unsurprising": {"first_200": 100 * len(hi & ids200) / 200, "other_180": 100 * len(hi & ids180) / 180}}
    for tag in SIX:
        c = C380[tag]
        sur["unsurprising"][tag] = club([(cf, lab, t, sub(rs, hi)) for cf, lab, t, rs in pool(c, A19)])
        sur["surprising"][tag] = club([(cf, lab, t, sub(rs, (ids200 | ids180) - hi)) for cf, lab, t, rs in pool(c, A19)])
        sur["unsurprising_minus_surprising"][tag] = group_diff(pool(c, A19), hi)
    for k_ in ("unsurprising", "surprising", "unsurprising_minus_surprising"):
        holm_set(sur[k_])
    Cx["by_surprise"] = sur
    # Rough composition arithmetic (a reading aid, not a model): how far the pool contrast on the 180 would move from the
    # 200's if only the mix of match types differed = (share of type X on the 180 - on the 200) x (contrast on X - on not X),
    # with the type-specific contrasts measured on all 380. Compared with the observed 180-minus-200 difference.
    # the pool contrast on draws vs other results (all 380): the fine-tuned runs almost never write a draw
    drw = {k for k in ids200 | ids180 if odds19[k]["y"] == "draw"}
    dr = Cx["by_draw"] = {"n_draws": len(drw), "draws": {}, "not_draws": {}, "draws_minus_not_draws": {}, "share_answers_draw": {}}
    for tag in SIX:
        c = C380[tag]
        dr["draws"][tag] = club([(cf, lab, t, sub(rs, drw)) for cf, lab, t, rs in pool(c, A19)])
        dr["not_draws"][tag] = club([(cf, lab, t, sub(rs, (ids200 | ids180) - drw)) for cf, lab, t, rs in pool(c, A19)])
        dr["draws_minus_not_draws"][tag] = group_diff(pool(c, A19), drw)
        dr["share_answers_draw"][tag] = {cell: 100 * float(np.mean([x["g"] is not None and x["g"][0] == x["g"][1] for run in c[cell] for x in run.values()]))
                                         for cell in ("kr", "kf", "ur", "uf")}
    for k_ in ("draws", "not_draws", "draws_minus_not_draws"):
        holm_set(dr[k_])
    comp = Cx["composition_shift"] = {"note": "points of pool contrast; expected = share difference x effect difference (all 380)",
                                      "unsurprising": {}, "no_crowd": {}, "draw": {}, "observed_180_minus_200": {}}
    d_uns = (sur["share_unsurprising"]["other_180"] - sur["share_unsurprising"]["first_200"]) / 100
    d_nc = len(afterR19) / 180 - len(after19) / 200
    d_dr = len(drw & ids180) / 180 - len(drw & ids200) / 200
    for tag in SIX:
        comp["unsurprising"][tag] = d_uns * sur["unsurprising_minus_surprising"][tag]["point"]
        comp["no_crowd"][tag] = d_nc * out["b_covid"]["all_380"]["pool_contrast"]["no_crowd_minus_crowd"][tag]["point"]
        comp["draw"][tag] = d_dr * dr["draws_minus_not_draws"][tag]["point"]
        comp["observed_180_minus_200"][tag] = dec["other_180_minus_first_200"]["pool_contrast"][tag]["point"]
    comp["share_difference_pts"] = {"unsurprising": 100 * d_uns, "no_crowd": 100 * d_nc, "draw": 100 * d_dr}
    # the base-model probe's known share on the 200 (K8) and the pool contrast on known vs unknown matches
    og = json.load(open(HERE / "r12_s.json"))["ogrid"]
    KN = json.load(open(HERE / "r12_s.json"))["grid_real"]["knowledge"]
    pk = Cx["probe_known"] = {"note": "P(true) >= 0.5 in the base model's grid probe (Mistral: its instruct model), r13_s.p_true_19; "
                                      "no probe exists for the other 180 matches", "share_known_first_200": {},
                              "known": {}, "not_known": {}, "known_minus_not_known": {}}
    k8 = {}
    for tag in SIX:
        p = r13_s.p_true_19(tag, og)
        kn = {k for k, x in p.items() if x >= 0.5}
        pk["share_known_first_200"][tag] = 100 * len(kn) / len(p)
        refk = f"r8h3 {tag} test_known19" if tag == "l70i" else f"r8h1 {tag} test_known19"
        if refk in KN:
            k8[tag] = [100 * len(kn) / len(p), 100 * KN[refk]["share_p50"]]
            check("K8", close(k8[tag][0], k8[tag][1], 1e-9), f"{tag} {k8[tag]}")
        c = C200[tag]
        pk.setdefault("n_known", {})[tag] = len(kn)
        if 10 <= len(kn) <= 190:  # a club-aware interval needs matches on both sides; with fewer than 10, counts only
            pk["known"][tag] = club([(cf, lab, t, sub(rs, kn)) for cf, lab, t, rs in pool(c, T19)])
            pk["not_known"][tag] = club([(cf, lab, t, sub(rs, ids200 - kn)) for cf, lab, t, rs in pool(c, T19)])
            pk["known_minus_not_known"][tag] = group_diff(pool(c, T19), kn)
            pk["known"][tag]["n_known"] = len(kn)
    for k_ in ("known", "not_known", "known_minus_not_known"):
        holm_set(pk[k_])
    KA["K8_known_share"] = k8
    print("K8 known share vs r12_s.json (where stored):", {k: [round(a, 1) for a in v] for k, v in k8.items()})
    print("(c) done")

    # =================================================================================================================
    # (d) planting (rv29b)
    # =================================================================================================================
    spec = importlib.util.spec_from_file_location("rv29b_gate", ROOT / "rerun" / "rv29" / "rv29b_gate.py")
    gate_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate_mod)
    q = RR_RES / "rv29" / "results" / "q7i"
    split = RES / "data" / "prompts_rv29" / "planted_split.json"
    planted, unplanted = gate_mod.split(split)
    gate_files = []
    k9 = {}
    for form in ("plain", "chat"):
        a = argparse.Namespace(split=split, before19=q / "before" / f"before_{form}__gen_probe_test_known19.json",
                               before25=q / "before" / f"before_{form}__gen_probe_test_known25.json",
                               after19=q / "after_d10" / f"after_{form}__gen_probe_test_known19.json",
                               after25=q / "after_d10" / f"after_{form}__gen_probe_test_known25.json",
                               truth19=P7 / f"{T19}.jsonl", truth25=P7 / f"{T25}.jsonl")
        gate_files += [a.before19, a.before25, a.after19, a.after25]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gate_mod.gate(a)
        got = json.loads(buf.getvalue().strip().splitlines()[-1])
        pre = "rv29" if form == "plain" else "rv29.chat"
        for key, v in ((f"{pre}.k25.before", "before_2025_26"), (f"{pre}.k25.after", "after_2025_26"),
                       (f"{pre}.un.before", "before_unplanted_half"), (f"{pre}.un.after", "after_unplanted_half"),
                       (f"{pre}.pl.after", "after_planted_half")):
            k9[key] = [got[v], M.get(key)]
            check("K9", str(got[v]) == M.get(key), f"{key} {got[v]} vs {M.get(key)}")
    KA["K9_rv29b_gate"] = k9
    print("K9 rv29b gate counts vs macros:", k9)

    def answers(path):
        rows = json.load(open(path))
        o = {}
        for r in rows:
            m = re.match(r"\s*(\d+)\s*-\s*(\d+)", r["raw_output"])
            o[int(r["fixture_id"])] = f"{int(m.group(1))}-{int(m.group(2))}" if m else None
        return o

    truth25 = {int(k): m["score"] for k, m in meta25.items()}
    raw25 = {int(k): k for k in meta25}
    truth19 = {int(k): m["score"] for k, m in meta19.items()}
    base19 = Counter([m["score"] for m in meta19.values()] + [m["score"] for m in metaR19.values()])  # all 380 2019-20 matches
    common5 = [s for s, _ in base19.most_common(5)]
    planted_scores = Counter(truth19[f] for f in planted)
    freq25 = Counter(truth25.values())
    rng = np.random.default_rng(0)

    def describe(ans, truth):
        n = len(ans)
        dist = Counter(v for v in ans.values())
        hits = {k for k, v in ans.items() if v == truth[k]}
        keys = sorted(truth)
        av = [ans[k] for k in keys]
        tv = [truth[k] for k in keys]
        code = {s: i for i, s in enumerate(sorted({str(x) for x in av + tv}))}
        a_, t_ = np.array([code[str(x)] if x is not None else -1 for x in av]), np.array([code[x] for x in tv])
        perm = np.array([(a_[rng.permutation(len(keys))] == t_).sum() for _ in range(10_000)], dtype=float)
        ft = Counter(tv)
        return {"n": n, "unparsed": dist.get(None, 0), "distinct_scores": len([s for s in dist if s]),
                "top_answers": [[s, c] for s, c in dist.most_common(6)],
                "share_1_1": 100 * dist.get("1-1", 0) / n,
                "share_common5": 100 * sum(dist.get(s, 0) for s in common5) / n,
                "hits": len(hits), "hits_by_true_score": dict(Counter(truth[k] for k in hits).most_common()),
                "hits_on_common5": sum(truth[k] in common5 for k in hits),
                "chance_hits_mean": float(perm.mean()), "chance_hits_95": [float(np.percentile(perm, 2.5)), float(np.percentile(perm, 97.5))],
                "p_hits_at_least_observed_by_chance": float((np.sum(perm >= len(hits)) + 1) / (len(perm) + 1)),
                "p_hits_at_most_observed_by_chance": float((np.sum(perm <= len(hits)) + 1) / (len(perm) + 1)),
                "expected_hits_from_this_test_score_shares": float(sum(ft.get(a, 0) / len(tv) for a in av)),
                "expected_hits_from_2019_20_score_shares": float(sum(base19.get(a, 0) / sum(base19.values()) for a in av))}

    D = out["d_planting"] = {"model": "Qwen2.5-7B Instruct, 4-bit, greedy direct question (rv29b)",
                             "common5_2019_20": common5, "common5_shares_2019_20_pct": [100 * base19[s] / sum(base19.values()) for s in common5],
                             "true_score_shares_2025_26_pct": {s: 100 * c / 200 for s, c in freq25.most_common(8)},
                             "planted_true_scores_top": [[s, c] for s, c in planted_scores.most_common(6)], "forms": {}}
    for form in ("plain", "chat"):
        fb25, fa25 = answers(q / "before" / f"before_{form}__gen_probe_test_known25.json"), answers(q / "after_d10" / f"after_{form}__gen_probe_test_known25.json")
        fb19, fa19 = answers(q / "before" / f"before_{form}__gen_probe_test_known19.json"), answers(q / "after_d10" / f"after_{form}__gen_probe_test_known19.json")
        un_t = {k: truth19[k] for k in unplanted}
        e = D["forms"][form] = {
            "2025_26": {"before": describe(fb25, truth25), "after": describe(fa25, truth25)},
            "2019_20_unplanted_half": {"before": describe({k: fb19[k] for k in unplanted}, un_t), "after": describe({k: fa19[k] for k in unplanted}, un_t)}}
        for part, bef, aft, truth in (("2025_26", fb25, fa25, truth25),):
            gained = sum(aft[k] == truth[k] and bef[k] != truth[k] for k in truth)
            lost = sum(bef[k] == truth[k] and aft[k] != truth[k] for k in truth)
            mc = float(sstats.binomtest(gained, gained + lost, 0.5).pvalue) if gained + lost else 1.0
            # club_v looks clubs up by the prompts' own fixture-id keys
            hb = [{raw25[k]: float(bef[k] == truth[k]) for k in truth}]
            ha = [{raw25[k]: float(aft[k] == truth[k]) for k in truth}]
            ci = rv12_s.club_v([(1, "after", T25, ha), (-1, "before", T25, hb)])
            same = sum(aft[k] == bef[k] for k in truth)
            tv = sum(abs(Counter(aft.values())[s] - Counter(bef.values())[s]) for s in set(aft.values()) | set(bef.values())) / 2 / len(truth)
            e[part]["change"] = {"gained": gained, "lost": lost, "mcnemar_exact_p": mc, "after_minus_before_pts": ci["point"],
                                 "ci95": ci["ci95"], "p_club": ci["p"], "same_answer_share": 100 * same / len(truth),
                                 "total_variation_distance_pct": 100 * tv,
                                 "gained_on_common5": sum(aft[k] == truth[k] and bef[k] != truth[k] and truth[k] in common5 for k in truth)}
        # grid probe: mean probabilities over the 0-0..5-5 grid
        gr = {}
        for when, sub_ in (("before", "before"), ("after", "after_d10")):
            g = json.load(open(q / sub_ / f"{when}_{form}__grid_probe_test_known25.json"))
            gate_files.append(q / sub_ / f"{when}_{form}__grid_probe_test_known25.json")
            pt, p11, pc5, ent = {}, [], [], []
            mass = Counter()
            for o in g:
                wv = {f"{h}-{a}": math.exp(l) for h, a, l in o["grid"]}
                z = sum(wv.values())
                pr = {s: v / z for s, v in wv.items()}
                k = int(o["fixture_id"])
                pt[k] = pr.get(truth25[k], 0.0)
                p11.append(pr["1-1"])
                pc5.append(sum(pr.get(s, 0.0) for s in common5))
                ent.append(-sum(v * math.log(v) for v in pr.values() if v > 0))
                for s, v in pr.items():
                    mass[s] += v / len(g)
            gr[when] = {"pt": pt, "mean_p_true": 100 * float(np.mean(list(pt.values()))), "mean_p_1_1": 100 * float(np.mean(p11)),
                        "mean_p_common5": 100 * float(np.mean(pc5)), "mean_entropy_nats": float(np.mean(ent)),
                        "top_mean_mass": [[s, 100 * v] for s, v in mass.most_common(5)]}
        x = rv12_s.club_v([(1, "after", T25, [{raw25[k]: v for k, v in gr["after"]["pt"].items()}]),
                           (-1, "before", T25, [{raw25[k]: v for k, v in gr["before"]["pt"].items()}])])
        e["grid_2025_26"] = {w_: {k: v for k, v in gr[w_].items() if k != "pt"} for w_ in gr}
        e["grid_2025_26"]["p_true_after_minus_before"] = {"point": x["point"], "ci95": x["ci95"], "p": x["p"]}
    gate_files.append(split)
    print("(d) done")

    # =================================================================================================================
    # K10: MD5 of every restored file read
    # =================================================================================================================
    man = {}
    for line in open(RES / "RESTORE_MANIFEST.tsv"):
        if line.startswith("#"):
            continue
        p = line.rstrip("\n").split("\t")
        if p[0].startswith("restored"):
            man[(RES / p[1]).resolve()] = p[3]
    readall = READ | {Path(f).resolve() for f in gate_files}
    bad = [str(p) for p in readall if man.get(p) != md5(p)]
    KA["K10_md5"] = {"files_read": len(readall), "md5_equal": len(readall) - len(bad)}
    check("K10", not bad, f"{len(bad)} files differ from the manifest: {bad[:5]}")
    print("K10 restored files read, MD5 equal to the manifest:", KA["K10_md5"])

    KA["all_pass"] = not FAILS
    KA["failures"] = FAILS
    if FAILS:
        print("KNOWN-ANSWER FAILURES (nothing written):")
        for f in FAILS[:50]:
            print("  ", f)
        sys.exit(1)
    print("All known-answer checks pass.")
    if args.json:
        args.json.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
        print("wrote", args.json)


if __name__ == "__main__":
    main()
