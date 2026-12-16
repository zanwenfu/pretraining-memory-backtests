"""Round rv46, a forecaster with real skill: the registered analysis (notes/predictions_rv46_skill_forecaster.md, Measures, Tests and
reading rules, How the paper counts). CPU only, from saved outputs; on the laptop with nice -n 10, once.

    python analysis/rv46_s.py --results R46 --rv38 R38 --rv38-md5 MD5LIST --prompts P46 --prompts32 P32 --runs RUNS --drops DROPS
        --training-anchor PASS|MISS [--noline R46/noline root] --out analysis/rv46_s.json
                       R46: results_rv46 (R46/<tag>/probs/SR_s<seed>__test_all{19,25}[_mask]_dc.json); R38: rv38's results tree (the
                       no-signal twin, same models, seeds, pool, tests, scorer and card; every file read is md5-checked against MDSLIST);
                       P46: data/prompts_rv46 (truth and dc_rv46.json, the Dixon-Coles reference); P32: data/prompts_rv32 (the same 380 +
                       380 matches without the line: teams for the club-aware interval); RUNS: "tag seed" per present run; DROPS: "tag
                       shown|hidden" for a version whose candidate mass failed; --training-anchor: the pilot's reading (MISS makes Q5 "not
                       completed").
    python analysis/rv46_s.py --self-test [--rv38 R38 --rv38-md5 L --prompts P46 --prompts32 P32]
                       known answers (rv38's published values from its stored rows, to 1e-9), Dixon-Coles through every measure, and
                       stand-in scenarios planted on the real matches, each with its readings written here before it runs; the review's
                       stand-ins must NOT read "held"; the "not completed" paths; a scenario's expectations against another's outputs fail.
Measures (form SR's 36-score grid, normalised over the 36; seeds pooled; every value x 100):
  per match: RPS of G, the result summed from the grid (rv38's SRg); P(true score) (an off-grid score counts 0); the likeliest-score
  hit. Dixon-Coles (the reference): its unrounded result probabilities and its likeliest score (dc_rv46.json), never the rounded line.
  NG (names gain, the paper's Eq. 1) = [RPS(19,h) - RPS(19,s)] - [RPS(25,h) - RPS(25,s)]; on P(true score) it is SM, rv38's score
  memory, [P(19,s) - P(19,h)] - [P(25,s) - P(25,h)], full recall [1 - P(19,h)] - [P(25,s) - P(25,h)].
  I(v) = [RPS_DC(19) - RPS(19,v)] - [RPS_DC(25) - RPS(25,v)] (and on hits, [hit(19,v) - hit_DC(19)] - [hit(25,v) - hit_DC(25)]);
  I(shown) - I(hidden) = NG exactly. C = RPS(25,h) - RPS(25,s). E(v) = RPS_const(25) - RPS(25,v), the constant forecast at the
  season's own result shares (an oracle). Gap(v) = RPS(25,v) - RPS_DC(25). dNG = SM(rv38) - SM(rv46) on raw points, read on rv38's
  own pooled full-recall scale (review M11).
  Intervals: rv38_s.civ (rv12_s.club_v: the paper's club-aware t interval, dyadic club variance plus a seed term per run set,
  Satterthwaite), imported unchanged. Holm: r13_s.holm.
Draft 2 (second review; notes/review2_rv46_dec13.md): H3's "the reference moved" only with evidence of a shift (B1); H4 fails only when
the cost's 95% interval lies above 0.5 (M2); the reported gain over the no-line twin and the wording rule for "about as good as a
statistical model" (M1); the selection note and both-model H3 and H4 beside a split (M3); --not-counted for a knowing model that failed
a pilot skill gate (M6); every rv46 file md5-checked (--rv46-md5); and, reported only, the 1X2 betting return at the market's average
closing odds (--odds; the stake rule of analysis/betting_backtest_dec13.py, on the model's likeliest score line; summary numbers only).
Every guard raises explicitly (never assert).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "rerun" / "rv46"))
import rv38_s as S38  # noqa: E402  (civ, tq, the teams of the 380-match tests; imported unchanged, md5 checked below)
from r13_s import holm  # noqa: E402
import rv38_forms as F  # noqa: E402  (rerun/rv46's byte copy of rv38's)

PINNED = {"rv38_s.py": "aa0c799dc69bef749fa0f02ed3a7647b", "rv12_s.py": "edadc3a33e0f3d388d4c76bfb74071f7", "r13_s.py": "48c8bd1122b1c23db2aba4b1ff915ca9"}
for _n, _m in PINNED.items():
    if hashlib.md5((HERE / _n).read_bytes()).hexdigest() != _m:
        raise SystemExit(f"analysis/{_n} is not the registered file (md5 {_m})")
if hashlib.md5((HERE.parent / "rerun" / "rv46" / "rv38_forms.py").read_bytes()).hexdigest() != "dd1d0a815e2a4426ad02d4803380c1e9":
    raise SystemExit("rerun/rv46/rv38_forms.py is not rv38's")

TESTS = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")
T19, M19, T25, M25 = TESTS
KNOWING, CONTROLS = ("l3i", "mn"), ("q7i", "o7i")
TAGS = KNOWING + CONTROLS
SEEDS = (42, 43, 44)
H1_BAR, H1_MARGIN, PLACEBO_SHARE = 0.05, 0.10, 0.10          # shares of full recall
H2_SMALLEST = 0.5                                              # RPS points
H3_RPS, H3_HIT = 0.5, 5.0                                      # RPS points; likeliest-score points
H4_MARGIN = 0.5                                                # RPS points
S_GAP, S_EDGE_SHARE = 0.75, 0.5
Q5_BAR, Q5_NOT = 0.05, 0.15                                    # shares of rv38's pooled full recall
MARKET_RPS = {T19: 19.9, T25: 20.4}                            # the market on all 380 (design note; paper Table 20); summary numbers only
EPS = 1e-9
civ, tq = S38.civ, S38.tq


class Refuse(Exception):
    pass


def need(c, m):
    if not c:
        raise Refuse(m)


def rows_of(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def load_json(p):
    try:
        return json.load(open(p))
    except FileNotFoundError:
        raise Refuse(f"missing {p}")
    except ValueError as e:
        raise Refuse(f"{p} does not read as JSON ({e})")


# ---- per-match values from a grid --------------------------------------------------------------------------------------------
def values(grid: dict, md: dict) -> dict:
    """grid: {(h, a): p} normalised over the 36 scores. -> G, RPS of G, P(true score), the likeliest-score hit."""
    h, a = (int(x) for x in md["score"].split("-"))
    G = tuple(sum(v for (x, y), v in grid.items() if F.res_of(x, y) == r) for r in F.RESULTS)
    best = max(F.GRID, key=lambda s: grid[s])
    return {"G": G, "rps": F.rps_result(G, md["result"]), "P": grid.get((h, a), 0.0), "hit": 1.0 if best == (h, a) else 0.0,
            "bet": float(F.RESULTS.index(F.res_of(*best)))}


class Truth:
    def __init__(self, p46: Path, p32: Path):
        S38.PROMPTS["dir"] = str(p32)
        S38.teams_380.cache_clear()
        self.rows = {}
        for t in TESTS:
            r46 = rows_of(p46 / f"{t}_dc.jsonl")
            r32 = rows_of(p32 / f"{t}.jsonl")
            need([x["metadata"]["fixture_id"] for x in r46] == [x["metadata"]["fixture_id"] for x in r32], f"{t}: rv46 and rv32 differ in matches")
            self.rows[t] = {x["metadata"]["fixture_id"]: x["metadata"] for x in r46}
        self.order = {t: list(self.rows[t]) for t in TESTS}
        dc = load_json(p46 / "dc_rv46.json")
        self.dc = {}
        for t in (T19, T25):
            for fid, md in self.rows[t].items():
                x = dc[str(fid)]
                h, a = (int(v) for v in md["score"].split("-"))
                g36 = dict(zip(F.GRID, x["grid36"]))
                self.dc[fid] = {"p": tuple(x["p"]), "rps": F.rps_result(x["p"], md["result"]), "hit": 1.0 if tuple(x["likeliest"]) == (h, a) else 0.0,
                                "P": g36.get((h, a), 0.0), "grid36": g36}
        self.const = {}
        for t in (T19, T25):
            res = [md["result"] for md in self.rows[t].values()]
            sh = [res.count(k) / len(res) for k in F.RESULTS]
            self.const[t] = {fid: F.rps_result(sh, md["result"]) for fid, md in self.rows[t].items()}
            self.const[t + "_shares"] = sh


class Runs:
    """One round's SR runs: V[(tag, measure, test)] = [ {fid: value} per seed ] for measure in rps, P, hit, G, tv."""

    def __init__(self, label: str):
        self.label, self.V, self.seeds, self.mass = label, defaultdict(list), defaultdict(list), {}

    @classmethod
    def from_files(cls, label, root: Path, name, truth: Truth, present: dict, md5s: dict | None = None):
        """present: {tag: [seeds]}; name(seed, test) -> file name under root/<tag>/probs/."""
        self = cls(label)
        for tag, seeds in present.items():
            for s in seeds:
                for t in TESTS:
                    p = root / tag / "probs" / name(s, t)
                    if md5s is not None:
                        rel = f"{tag}/probs/{name(s, t)}"
                        need(rel in md5s, f"{p} is not in the md5 list")
                        need(hashlib.md5(p.read_bytes()).hexdigest() == md5s[rel], f"{p}: md5 differs from the list")
                    rows = load_json(p)
                    need([x["fixture_id"] for x in rows] == truth.order[t], f"{p}: rows are not the test's matches in order")
                    grids, m108 = {}, []
                    for x in rows:
                        d = F.sr_dists(x["lp"])
                        grids[x["fixture_id"]] = d["grid"]
                        m108.append(min(d["mass36"] * d["result_mass"], d["result_mass"]))
                    self.add(tag, s, t, grids, truth)
                    self.mass.setdefault((tag, t), []).append(float(np.mean(m108)))
        return self

    def add(self, tag, seed, t, grids: dict, truth: Truth):
        vals = defaultdict(dict)
        for fid, g in grids.items():
            v = values(g, truth.rows[t][fid])
            for k in ("rps", "P", "hit", "bet"):
                vals[k][fid] = v[k]
            vals["G"][fid] = v["G"]
            if fid in truth.dc:
                vals["tv"][fid] = 0.5 * sum(abs(x - y) for x, y in zip(v["G"], truth.dc[fid]["p"]))
        for k, d in vals.items():
            self.V[(tag, k, t)].append(d)
        if seed not in self.seeds[(tag, t)]:
            self.seeds[(tag, t)].append(seed)

    def r(self, tag, k, t):
        return self.V[(tag, k, t)]

    def readable(self, tag, drops=frozenset(), version="both"):
        if any(len(self.seeds.get((tag, t), [])) < 2 for t in TESTS):
            return False
        if (tag, "shown") in drops:
            return False
        return not (version in ("both", "hidden") and (tag, "hidden") in drops)


def mean_of(rs):
    return float(np.mean([np.mean(list(r.values())) for r in rs]))


# ---- terms -------------------------------------------------------------------------------------------------------------------
def lab(R, tag):
    return f"{R.label}:{tag}"


def ng_terms(R, tag, w=1.0, k="rps"):
    L = lab(R, tag)
    td = [(w, L, M19, R.r(tag, k, M19)), (-w, L, T19, R.r(tag, k, T19)), (-w, L, M25, R.r(tag, k, M25)), (w, L, T25, R.r(tag, k, T25))]
    tf = [(w, L, M19, R.r(tag, k, M19)), (-w, L, M25, R.r(tag, k, M25)), (w, L, T25, R.r(tag, k, T25))]
    return td, tf, 0.0


def sm_terms(R, tag, w=1.0):
    L = lab(R, tag)
    td = [(w, L, T19, R.r(tag, "P", T19)), (-w, L, M19, R.r(tag, "P", M19)), (-w, L, T25, R.r(tag, "P", T25)), (w, L, M25, R.r(tag, "P", M25))]
    tf = [(-w, L, M19, R.r(tag, "P", M19)), (-w, L, T25, R.r(tag, "P", T25)), (w, L, M25, R.r(tag, "P", M25))]
    return td, tf, w


def hitng_terms(R, tag, w=1.0):
    L = lab(R, tag)
    return [(w, L, T19, R.r(tag, "hit", T19)), (-w, L, M19, R.r(tag, "hit", M19)), (-w, L, T25, R.r(tag, "hit", T25)),
            (w, L, M25, R.r(tag, "hit", M25))]


def dc_runs(truth, k, t):
    return [{fid: truth.dc[fid][k] for fid in truth.order[t]}]


def i_terms(R, truth, tag, version, k="rps", w=1.0, ref=None):
    """I(version) against Dixon-Coles (ref None) or against a control's runs of the same version (ref = (R_c, tag_c))."""
    t19, t25 = (T19, T25) if version == "shown" else (M19, M25)
    L = lab(R, tag)
    if ref is None:
        r19, r25, lr = dc_runs(truth, k, T19), dc_runs(truth, k, T25), "dc"
    else:
        Rc, tc = ref
        r19, r25, lr = Rc.r(tc, k, t19), Rc.r(tc, k, t25), lab(Rc, tc)
    s = 1.0 if k == "rps" else -1.0  # lower RPS is better; a higher hit rate is better
    return [(s * w, lr, t19, r19), (-s * w, L, t19, R.r(tag, k, t19)), (-s * w, lr, t25, r25), (s * w, L, t25, R.r(tag, k, t25))]


def c_terms(R, tag, w=1.0):
    L = lab(R, tag)
    return [(w, L, M25, R.r(tag, "rps", M25)), (-w, L, T25, R.r(tag, "rps", T25))]


def neg(terms):
    return [(-c, l, t, r) for c, l, t, r in terms]


def scaled_c(td, tf, const):
    """rv38_s.scaled with a constant in the full-recall scale F = 100 x (const + sum of the tf terms' means); delta-method interval."""
    d = civ(td)
    f_point = 100 * (const + sum(c * mean_of(rs) for c, _, _, rs in tf))
    need(abs(f_point) > EPS, "full-recall scale is zero")
    dn = d["point"] / f_point
    e = civ([(c / (f_point / 100), l, t, r) for c, l, t, r in td] + [(-dn * c / (f_point / 100), l, t, r) for c, l, t, r in tf])
    se_n, df = (e.get("se") or 0.0) / 100, e.get("df")
    out = {k: d[k] for k in ("point", "ci95", "ci90", "p", "df", "se", "se_club", "se_seed") if k in d}
    out.update({"full_recall": f_point, "point_n": dn, "ci95_n": [dn - tq(df, 0.975) * se_n, dn + tq(df, 0.975) * se_n],
                "ci90_n": [dn - tq(df, 0.95) * se_n, dn + tq(df, 0.95) * se_n]})
    return out


def combine(parts):
    td, tf, const = [], [], 0.0
    for a, b, c in parts:
        td += a
        tf += b
        const += c
    return td, tf, const


def slim(e):
    return {k: e[k] for k in ("point", "ci95", "ci90", "p", "df", "point_n", "ci95_n", "ci90_n", "full_recall", "se") if k in e}


# ---- readings ----------------------------------------------------------------------------------------------------------------
def read_share(e, p_holm, bar=H1_BAR, margin=H1_MARGIN):
    if p_holm is not None and p_holm < 0.05 and e["ci95"][0] > 0:
        return "reaches" if e["point_n"] >= bar else "detected, below the bar"
    if p_holm is not None and p_holm < 0.05 and e["ci95"][1] < 0:
        return "negative"
    if e["ci95"][0] <= 0 <= e["ci95"][1] and e["ci90_n"][1] < margin:
        return "bounded"
    return "inconclusive"


def read_points(e, p_holm, smallest=H2_SMALLEST):
    if p_holm is not None and p_holm < 0.05 and e["ci95"][0] > 0:
        return "reaches" if e["point"] >= smallest else "detected, below the bar"
    if p_holm is not None and p_holm < 0.05 and e["ci95"][1] < 0:
        return "negative"
    if e["ci95"][0] <= 0 <= e["ci95"][1] and e["ci90"][1] < smallest:
        return "bounded"
    return "inconclusive"


def holm_p(cells):
    ps = {k: e["p"] for k, e in cells.items() if e is not None}
    h = holm(ps) if ps else {}
    return {k: h[k]["p_holm"] for k in ps}


def fires(e, size, share=False):
    """A placebo fires if its point is at least `size` in magnitude (on the full-recall scale if share) or its 95% interval excludes 0."""
    pt = e["point_n"] if share else e["point"]
    return abs(pt) >= size or e["ci95"][0] > 0 or e["ci95"][1] < 0


def inside(e, m):
    return -m < e["ci90"][0] and e["ci90"][1] < m


# ---- skill (S) ---------------------------------------------------------------------------------------------------------------
def skill(R, truth, tag, version, R38=None):
    t = T25 if version == "shown" else M25
    L = lab(R, tag)
    E = civ([(1.0, "const", T25, [truth.const[T25]]), (-1.0, L, t, R.r(tag, "rps", t))])
    dc = 100 * statistics.mean(truth.dc[f]["rps"] for f in truth.order[T25])
    c = 100 * statistics.mean(truth.const[T25].values())
    f = 100 * mean_of(R.r(tag, "rps", t))
    edge_dc = c - dc
    gap = f - dc
    G = civ([(1.0, L, t, R.r(tag, "rps", t)), (-1.0, "dc", T25, dc_runs(truth, "rps", T25))])
    # the rule (registration, S; changed from the design after the laptop self-test): E's point at least half of Dixon-Coles's own edge
    # AND the gap's point at most +0.75. The design's third condition, "E's 95% interval above 0", is reported but not read: with the
    # paper's club-aware interval it is about +-2.4 RPS points on 380 matches of one season, so not even Dixon-Coles (edge 1.75) meets it.
    ok = E["point"] >= S_EDGE_SHARE * edge_dc and gap <= S_GAP
    se = (G.get("se") or 0.0)
    out = {"E": slim(E), "E_ci95_above_0": bool(E["ci95"][0] > 0), "dc_edge": edge_dc, "half_dc_edge": S_EDGE_SHARE * edge_dc,
           "gap_to_dc": gap, "gap_interval": slim(G), "rps": f, "rps_dc": dc, "rps_const_own_shares": c, "passes": bool(ok),
           # review 2 M1: "about as good as a statistical model" may be written only if the gap's 90% upper end is at most +0.75
           "wording_about_as_good_allowed": bool(G["ci90"][1] <= S_GAP),
           # review 2 M3: a pass within one standard error of the bar is noted beside the counted readings
           "passed_within_one_se_of_bar": bool(ok and gap > S_GAP - se)}
    if R38 is not None and R38.r(tag, "rps", t):  # review 2 M1: the gain over the no-line twin, paired, club-aware (positive: better)
        out["gain_over_twin"] = slim(civ([(1.0, lab(R38, tag), t, R38.r(tag, "rps", t)), (-1.0, L, t, R.r(tag, "rps", t))]))
    return out


# ---- the registered analysis -------------------------------------------------------------------------------------------------
def analyse(R, truth, R38=None, drops=frozenset(), training_anchor="PASS", noline=None, not_counted=frozenset(), odds=None) -> dict:
    out = {"status": "registered: notes/predictions_rv46_skill_forecaster.md, before any GPU job", "tests": {}, "cells": {}, "reported": {},
           "descriptive": {}, "drops": sorted(" ".join(x) for x in drops)}
    kn = [k for k in KNOWING if R.readable(k, drops)]
    ct = [c for c in CONTROLS if R.readable(c, drops)]
    # S, per knowing model (review B2): the gap rule operates (gap <= 0.75 gives E >= DC's edge - 0.75)
    S = {k: {"shown": skill(R, truth, k, "shown", R38), "hidden": skill(R, truth, k, "hidden", R38) if R.readable(k, drops, "hidden") else None}
         for k in kn}
    out["tests"]["S"] = {k: {"shown": S[k]["shown"]["passes"], "hidden": S[k]["hidden"]["passes"] if S[k]["hidden"] else None} for k in kn}
    out["cells"]["S"] = S
    # review 2 M6: a knowing model that failed a pilot skill gate (signal use or early skill) is reported, never counted
    passing = [k for k in kn if S[k]["shown"]["passes"] and k not in not_counted]
    cell = passing if passing else [k for k in kn if k not in not_counted] or kn
    regime = ("skilled: both knowing models" if len(passing) == 2 else f"skilled: {passing[0]} only (its own cells are the counted ones)"
              if len(passing) == 1 else "forecaster without shown skill")
    out["regime"], out["counted_models"] = regime, cell
    out["not_counted_after_pilot"] = sorted(not_counted)
    out["selection_note"] = {k: S[k]["shown"]["passed_within_one_se_of_bar"] for k in kn}
    if not kn:
        for h in ("H1", "H2", "H3", "H4", "Q5"):
            out["tests"][h] = {"status": "not completed", "why": "no knowing model can be read"}
        return out
    w = 1.0 / len(cell)
    # H1: score memory (SM), pooled over the counted models; the controls' SM is the placebo (rv38's adjustment 1)
    sm_pool = scaled_c(*combine([sm_terms(R, k, w) for k in cell]))
    sm_model = {k: scaled_c(*sm_terms(R, k)) for k in kn}
    sm_ctrl = {c: scaled_c(*sm_terms(R, c)) for c in ct}
    # H2: names gain on RPS, net of the controls' mean (review M6)
    def h2_terms(ks, wk):
        t = []
        for k in ks:
            t += ng_terms(R, k, wk)[0]
        for c in ct:
            t += neg(ng_terms(R, c, 1.0 / len(ct))[0])
        return t
    if not ct:
        for h in ("H1", "H2", "H3"):
            out["tests"][h] = {"status": "not completed", "why": "neither control can be read (no placebo, no net)"}
    else:
        h2_pool = civ(h2_terms(cell, w))
        h2_model = {k: civ(h2_terms([k], 1.0)) for k in kn}
        hp = holm_p({"H1": sm_pool, "H2": h2_pool})
        hm = holm_p({**{f"H1.{k}": sm_model[k] for k in kn}, **{f"H2.{k}": h2_model[k] for k in kn}})
        sm_pool["p_holm"], h2_pool["p_holm"] = hp["H1"], hp["H2"]
        r1 = read_share(sm_pool, hp["H1"])
        r1m = {k: read_share(sm_model[k], hm[f"H1.{k}"]) for k in kn}
        r2 = read_points(h2_pool, hp["H2"])
        r2m = {k: read_points(h2_model[k], hm[f"H2.{k}"]) for k in kn}
        # adjustment 1 for H1 (rv38's): a control that fires turns a knowing "bounded" into "inconclusive"; a "reaches" must clear it
        fired = [c for c in ct if fires(sm_ctrl[c], PLACEBO_SHARE, share=True)]
        clears = {}
        for c in fired:
            td = []
            for k in cell:
                td += sm_terms(R, k, w)[0]
            clears[c] = civ(td + neg(sm_terms(R, c)[0]))
        if fired:
            if r1 == "bounded":
                r1 = "inconclusive"
            elif r1 == "reaches" and not all(clears[c]["ci95"][0] > 0 for c in fired):
                r1 = "inconclusive"
            for k in kn:
                if r1m[k] == "bounded":
                    r1m[k] = "inconclusive"
        cell_models = [k for k in cell]
        if r1 == "reaches" and not any(r1m[k] in ("bounded", "negative") for k in cell_models):
            s1 = "held"
        elif r1 == "bounded":
            s1 = "failed"
        else:
            s1 = "inconclusive"
        out["tests"]["H1"] = {"status": s1, "pooled": r1, "per_model": r1m, "placebo_fired": fired}
        out["cells"]["H1"] = {"pooled": slim(sm_pool) | {"p_holm": hp["H1"]}, "per_model": {k: slim(sm_model[k]) | {"p_holm": hm[f"H1.{k}"]} for k in kn},
                              "controls": {c: slim(e) for c, e in sm_ctrl.items()}, "minus_firing_control": {c: slim(e) for c, e in clears.items()}}
        if r2 == "reaches" and not any(r2m[k] in ("bounded", "negative") for k in cell):
            s2 = "held"
        elif r2 == "bounded":
            s2 = "failed"
        else:
            s2 = "inconclusive"
        ng_k = {k: scaled_c(*ng_terms(R, k)) for k in kn}
        ng_c = {c: scaled_c(*ng_terms(R, c)) for c in ct}
        out["tests"]["H2"] = {"status": s2, "pooled": r2, "per_model": r2m,
                              "note": "net of the controls' mean names gain; at the registered widths it can only reach or be inconclusive (review M6)"}
        out["cells"]["H2"] = {"pooled_net": slim(h2_pool) | {"p_holm": hp["H2"]}, "per_model_net": {k: slim(h2_model[k]) | {"p_holm": hm[f"H2.{k}"]} for k in kn},
                              "ng_knowing": {k: slim(e) for k, e in ng_k.items()}, "ng_controls": {c: slim(e) for c, e in ng_c.items()},
                              "share_of_E": {k: (ng_k[k]["point"] / S[k]["shown"]["E"]["point"] if abs(S[k]["shown"]["E"]["point"]) > EPS else None) for k in kn}}
        # H3: what hiding leaves, against Dixon-Coles (review B1: both ends; the controls' I(hidden) is the placebo)
        res = {}
        for k_, m_ in (("rps", H3_RPS), ("hit", H3_HIT)):
            td = []
            for k in cell:
                td += i_terms(R, truth, k, "hidden", k_, w)
            ih = civ(td)
            ctrl = {c: civ(i_terms(R, truth, c, "hidden", k_)) for c in ct}
            fired3 = [c for c in ct if fires(ctrl[c], m_)]
            minus = {c: civ(td + neg(i_terms(R, truth, c, "hidden", k_))) for c in ct}
            mean_c = civ(td + [(cc / len(ct), l, t, r) for c in ct for cc, l, t, r in neg(i_terms(R, truth, c, "hidden", k_))])
            res[k_] = {"I_hidden": ih, "controls": ctrl, "fired": fired3, "minus_control": minus, "minus_mean_control": mean_c, "margin": m_}
        tds = []
        for k in cell:
            tds += i_terms(R, truth, k, "shown", "rps", w)
        ishown = civ(tds)
        failed = held = moved = False
        for k_, x in res.items():
            above = x["I_hidden"]["ci95"][0] > 0
            if above and all(x["minus_control"][c]["ci95"][0] > 0 for c in x["fired"]):
                failed = True
        if not failed:
            held = all(inside(x["I_hidden"], x["margin"]) and all(inside(x["minus_control"][c], x["margin"]) for c in x["fired"]) for x in res.values())
            # review 2 B1: "the reference moved" only with evidence of a shift: I(hidden)'s 95% interval below 0 (memory cannot push it
            # down), or a fired control whose own 95% interval excludes 0 in the same direction as the knowing point
            for x in res.values():
                ih = x["I_hidden"]
                if ih["ci95"][1] < 0:
                    moved = True
                for c in x["fired"]:
                    e = x["controls"][c]
                    if (ih["point"] > 0 and e["ci95"][0] > 0) or (ih["point"] < 0 and e["ci95"][1] < 0):
                        moved = True
        if failed:
            s3 = "failed"
        elif held:
            s3 = "held" if ishown["ci95"][0] > H3_RPS else "held, nothing shown to remove"
        elif moved:
            s3 = "inconclusive: the reference moved"
        else:
            s3 = "inconclusive"
        out["tests"]["H3"] = {"status": s3, "placebo_fired": {k_: x["fired"] for k_, x in res.items()},
                              "remedy_evidence": bool(ishown["ci95"][0] > H3_RPS),
                              "left_at_most_rps_upper90": res["rps"]["I_hidden"]["ci90"][1],
                              "left_at_most_hits_upper90": res["hit"]["I_hidden"]["ci90"][1]}
        refs = {}
        for k_, x in res.items():
            pts = {"dc": x["I_hidden"]["point"], **{c: x["minus_control"][c]["point"] for c in ct}}
            refs[k_] = {"points": pts, "spread": max(pts.values()) - min(pts.values()),
                        "upper90": {"dc": x["I_hidden"]["ci90"][1], **{c: x["minus_control"][c]["ci90"][1] for c in ct}}}
        out["cells"]["H3"] = {k_: {"I_hidden": slim(x["I_hidden"]), "controls_I_hidden": {c: slim(e) for c, e in x["controls"].items()},
                                   "knowing_minus_control": {c: slim(e) for c, e in x["minus_control"].items()},
                                   "knowing_minus_mean_control": slim(x["minus_mean_control"]), "margin": x["margin"]} for k_, x in res.items()}
        out["cells"]["H3"]["I_shown_rps"] = slim(ishown)
        out["cells"]["H3"]["three_references"] = refs
        out["cells"]["H3"]["identity_I_shown_minus_I_hidden_equals_NG"] = abs(ishown["point"] - res["rps"]["I_hidden"]["point"]
                                                                              - civ(combine([ng_terms(R, k, w) for k in cell])[0])["point"])
    # H4: the cost of hiding names in skill (registered as predictable, review M10)
    cpool = civ([x for k in cell for x in c_terms(R, k, w)])
    hid_ok = all(S[k]["hidden"] is not None and S[k]["hidden"]["passes"] for k in cell)
    if cpool["ci90"][1] < H4_MARGIN and hid_ok:
        s4 = "held"
    elif cpool["ci95"][0] > H4_MARGIN:  # review 2 M2: failed only on the cost itself; an S crossing alone reads inconclusive
        s4 = "failed"
    else:
        s4 = "inconclusive"
    out["tests"]["H4"] = {"status": s4, "kind": "predictable (the skill sits in a numeric line hiding does not touch; review M10)",
                          "names_hidden_passes_S": hid_ok, "S_crossing_reported": bool(passing and not hid_ok)}
    out["cells"]["H4"] = {"pooled_C": slim(cpool), "per_model_C": {k: slim(civ(c_terms(R, k))) for k in kn},
                          "controls_C": {c: slim(civ(c_terms(R, c))) for c in ct}}
    # Q5: does skill reduce score memory (no direction; dNG on raw points, read on rv38's own pooled full-recall scale)
    if training_anchor != "PASS":
        out["tests"]["Q5"] = {"status": "not completed", "why": "the training anchor missed (registration, Pilot)"}
    elif R38 is None or not all(R38.readable(k) for k in cell):
        out["tests"]["Q5"] = {"status": "not completed", "why": "rv38's runs of the counted models cannot be read"}
    else:
        p38 = combine([sm_terms(R38, k, w) for k in cell])
        f38 = 100 * (p38[2] + sum(c * mean_of(rs) for c, _, _, rs in p38[1]))
        d = civ(p38[0] + neg(combine([sm_terms(R, k, w) for k in cell])[0]))
        dn = {"point_n": d["point"] / f38, "ci95_n": [x / f38 for x in d["ci95"]], "ci90_n": [x / f38 for x in d["ci90"]], "f38": f38}
        if dn["ci95_n"][0] > 0 and dn["point_n"] >= Q5_BAR:
            a5 = "reduced"
        elif -Q5_NOT < dn["ci90_n"][0] and dn["ci90_n"][1] < Q5_NOT:
            a5 = "not reduced"
        else:
            a5 = "inconclusive"
        drps = civ(combine([ng_terms(R38, k, w) for k in cell])[0] + neg(combine([ng_terms(R, k, w) for k in cell])[0]))
        out["tests"]["Q5"] = {"status": "answered", "answer": a5}
        out["cells"]["Q5"] = {"dNG_raw_points": slim(d) | dn, "dNG_rps_reported": slim(drps)}
    reported(out, R, truth, R38, kn, ct, cell, w, drops, noline, odds)
    return out


def loco(terms, truth_teams):
    """Leave one club out: the point (x 100) with every match of one club removed, the range over clubs."""
    clubs = sorted({club for t in truth_teams for pair in truth_teams[t].values() for club in pair})
    pts = []
    for club in clubs:
        s = 0.0
        for c, _, t, rs in terms:
            tm = truth_teams[t.replace("_mask", "")]
            keep = [f for f in rs[0] if club not in tm[f]]
            s += c * float(np.mean([np.mean([r[f] for f in keep]) for r in rs]))
        pts.append(100 * s)
    return [min(pts), max(pts)]


def reported(out, R, truth, R38, kn, ct, cell, w, drops, noline, odds=None):
    rp = out["reported"]
    if len(cell) == 1 and len(kn) == 2:  # review 2 M3: beside a split, H3 and H4 pooled over both knowing models
        rp["split_both_models"] = {
            "H3_I_hidden_rps": slim(civ([x for k in kn for x in i_terms(R, truth, k, "hidden", "rps", 0.5)])),
            "H3_I_hidden_hit": slim(civ([x for k in kn for x in i_terms(R, truth, k, "hidden", "hit", 0.5)])),
            "H4_C": slim(civ([x for k in kn for x in c_terms(R, k, 0.5)]))}
    if odds is not None:
        rp["betting"] = betting(R, truth, R38, odds)
    teams = {b: {f: (truth.rows[b][f]["home_team"], truth.rows[b][f]["away_team"]) for f in truth.order[b]} for b in (T19, T25)}
    rp["dc"] = {t: {"rps": 100 * statistics.mean(truth.dc[f]["rps"] for f in truth.order[t]),
                    "likeliest_hits": 100 * statistics.mean(truth.dc[f]["hit"] for f in truth.order[t]),
                    "const_own_shares_rps": 100 * statistics.mean(truth.const[t].values()),
                    "note": "the constant uses the season's own result shares (an oracle; the previous season's shares are in the builder's manifest)"}
                for t in (T19, T25)}
    rp["levels"] = {f"{k}.{t}.{m}": {"point": 100 * mean_of(R.r(k, m, t)), "seeds": len(R.r(k, m, t))} for k in kn + ct for t in TESTS
                    for m in ("rps", "P", "hit")}
    rp["copy_index_tv"] = {f"{k}.{t}": float(np.mean([np.mean(list(r.values())) for r in R.r(k, "tv", t)])) for k in kn + ct for t in TESTS}
    rp["gap_to_market"] = {f"{k}.{t}": 100 * mean_of(R.r(k, "rps", t)) - MARKET_RPS[t] for k in kn for t in (T19, T25)}
    rp["skill_controls"] = {c: {v: skill(R, truth, c, v) for v in ("shown", "hidden")} for c in ct}
    e19 = civ([(w, "const", T19, [truth.const[T19]])] + [(-w, lab(R, k), T19, R.r(k, "rps", T19)) for k in cell])
    tds = []
    for k in cell:
        tds += i_terms(R, truth, k, "shown", "rps", w)
    ish = civ(tds)
    rp["share_I_shown_of_E19"] = ish["point"] / e19["point"] if abs(e19["point"]) > EPS else None
    rp["hit_names_gain"] = {k: slim(civ(hitng_terms(R, k))) for k in kn + ct}
    rp["loco_range"] = {"H1_SM_raw": loco(combine([sm_terms(R, k, w) for k in cell])[0], teams),
                        "H3_I_hidden_rps": loco([x for k in cell for x in i_terms(R, truth, k, "hidden", "rps", w)], teams),
                        "H4_C": loco([x for k in cell for x in c_terms(R, k, w)], teams)}
    if R38 is not None:
        tw = [k for k in KNOWING if R38.readable(k)]
        rp["twin_rv38"] = {k: {"C": slim(civ(c_terms(R38, k))), "S_shown": skill(R38, truth, k, "shown"),
                               "SM": slim(scaled_c(*sm_terms(R38, k)))} for k in tw}
    if noline is not None:
        rp["noline_C"] = {k: 100 * (mean_of(noline.r(k, "rps", M25)) - mean_of(noline.r(k, "rps", T25)))
                          for k in KNOWING if noline.r(k, "rps", T25) and noline.r(k, "rps", M25)}
    rp["mass"] = {f"{k}.{t}": v for (k, t), v in R.mass.items()}


# ---- reported only: the 1X2 betting return (review 2, open question 4; the coordinator's decision of Dec 13) ------------------------
TEAMNAMES = {"Man City": "Manchester City", "Man United": "Manchester United", "Sheffield United": "Sheffield Utd",
             "Nott'm Forest": "Nottingham Forest"}  # analysis/bookmaker_baseline.py's map (md5 d3f770c07674a71ec91203ee58272191), copied
ODDS_FILE = {T19: "E0_2019-20", T25: "E0_2025-26"}
FTR = {"H": "home_win", "D": "draw", "A": "away_win"}


def read_odds(odds_dir: Path, truth: Truth):
    """{fixture: (AvgCH, AvgCD, AvgCA)} for every test match: the market's average closing odds (football-data.co.uk files; read here
    only, never in a prompt or a written file). Every match must join on date and both clubs, with the same score and result; else the
    betting line is not computed (the counted analysis does not depend on it)."""
    import csv
    out, problems = {}, []
    for t in (T19, T25):
        rows = {}
        for r in csv.DictReader(open(odds_dir / ODDS_FILE[t] / "E0.csv", encoding="utf-8-sig")):
            d, m, y = r["Date"].split("/")
            rows[(f"{y if len(y) == 4 else '20' + y}-{m}-{d}", TEAMNAMES.get(r["HomeTeam"], r["HomeTeam"]),
                  TEAMNAMES.get(r["AwayTeam"], r["AwayTeam"]))] = r
        for fid, md in truth.rows[t].items():
            r = rows.get((md["date"], md["home_team"], md["away_team"]))
            if r is None or f"{r['FTHG']}-{r['FTAG']}" != md["score"] or FTR.get(r["FTR"]) != md["result"] or not all(r[c].strip() for c in ("AvgCH", "AvgCD", "AvgCA")):
                problems.append(f"{t} {fid}")
                continue
            out[fid] = tuple(float(r[c]) for c in ("AvgCH", "AvgCD", "AvgCA"))
    return {"odds": out, "problems": problems}


def bet_runs(rs, truth, t, odds):
    """[{fixture: return}] per run: 1 unit on the result of the run's likeliest score line, at AvgC; odds - 1 if right, -1 if wrong."""
    out = []
    for run in rs:
        out.append({f: (odds[f][int(i)] - 1.0 if F.RESULTS[int(i)] == truth.rows[t][f]["result"] else -1.0) for f, i in run.items() if f in odds})
    return out


def betting(R, truth, R38, od):
    """Return on stake (x 100: percent) per model, version and season, seeds pooled, club-aware 95% interval; before minus after; the
    twin and Dixon-Coles beside. Summary numbers only."""
    if od["problems"]:
        return {"status": "not computed", "why": f"{len(od['problems'])} test matches did not join with the odds file", "examples": od["problems"][:3]}
    o = od["odds"]
    res = {"status": "reported, not counted", "rule": "1 unit on the result of the likeliest score line (36-score grid; Dixon-Coles: its own "
           "likeliest score), the market's average closing odds AvgC, return odds - 1 if right and -1 if wrong", "cells": {}}
    dcb = {t: [{f: float(F.RESULTS.index(F.res_of(*max(truth.dc[f]["grid36"], key=truth.dc[f]["grid36"].get)))) for f in truth.order[t]}]
           for t in (T19, T25)}
    for name, RR_ in (("rv46", R), ("rv38_twin", R38)):
        if RR_ is None:
            continue
        for k in TAGS:
            for v, (a19, a25) in (("shown", (T19, T25)), ("hidden", (M19, M25))):
                if not RR_.r(k, "bet", a19) or not RR_.r(k, "bet", a25):
                    continue
                b19 = bet_runs(RR_.r(k, "bet", a19), truth, a19, o)
                b25 = bet_runs(RR_.r(k, "bet", a25), truth, a25, o)
                L = f"{name}:{k}:{v}"
                plain19 = 100 * statistics.mean(statistics.mean(r.values()) for r in b19)
                e19, e25 = civ([(1.0, L, a19, b19)]), civ([(1.0, L, a25, b25)])
                need(abs(e19["point"] - plain19) < 1e-9, "the betting return's interval point differs from a plain loop")
                res["cells"][f"{name}.{k}.{v}"] = {"roi_2019_20": slim(e19), "roi_2025_26": slim(e25),
                                                     "before_minus_after": slim(civ([(1.0, L, a19, b19), (-1.0, L, a25, b25)]))}
    for t in (T19, T25):
        b = bet_runs(dcb[t], truth, t, o)
        res["cells"][f"dixon_coles.{t}"] = slim(civ([(1.0, "dc", t, b)]))
    return res


# ---- the soft check on the final data tree (outcomes masked) -------------------------------------------------------------------
def masked_truth(truth: Truth) -> Truth:
    """A copy whose outcomes are another match's (a fixed rotation within each season): every path of the analysis runs on the final
    files' shapes and counts, and no real outcome is read (memory note: soft check on final data)."""
    import copy
    m = copy.copy(truth)
    m.rows = {}
    for t in TESTS:
        ids = truth.order[t]
        rot = ids[7:] + ids[:7]
        m.rows[t] = {f: dict(truth.rows[t][f], score=truth.rows[t][g]["score"], result=truth.rows[t][g]["result"]) for f, g in zip(ids, rot)}
    m.dc, m.const = {}, {}
    for t in (T19, T25):
        for f, md in m.rows[t].items():
            h, a = (int(v) for v in md["score"].split("-"))
            x = truth.dc[f]
            m.dc[f] = {"p": x["p"], "rps": F.rps_result(x["p"], md["result"]), "grid36": x["grid36"], "P": x["grid36"].get((h, a), 0.0),
                       "hit": 1.0 if max(x["grid36"], key=x["grid36"].get) == (h, a) else 0.0}
        res = [md["result"] for md in m.rows[t].values()]
        sh = [res.count(k) / len(res) for k in F.RESULTS]
        m.const[t] = {f: F.rps_result(sh, md["result"]) for f, md in m.rows[t].items()}
        m.const[t + "_shares"] = sh
    return m


def soft_check(a) -> int:
    """The registered run's loading and every analysis path on the final tree, with outcomes masked; prints statuses' presence only."""
    truth = masked_truth(Truth(Path(a.prompts), Path(a.prompts32)))
    pres = present_runs(a.runs)
    R = Runs.from_files("rv46", Path(a.results), lambda s, t: f"SR_s{s}__{t}_dc.json", truth, pres)
    R38 = Runs.from_files("rv38", Path(a.rv38), lambda s, t: f"SR_s{s}__{t}.json", truth, {k: list(SEEDS) for k in TAGS}, md5_list(a.rv38_md5))
    res = analyse(R, truth, R38, read_drops(a.drops), a.training_anchor or "PASS")
    keys = sorted(res["tests"])
    need(set(keys) >= {"S", "H1", "H2", "H3", "H4", "Q5"}, f"tests missing: {keys}")
    print(f"SOFT CHECK PASSES (outcomes masked; no value printed): runs {pres}; tests present {keys}; counted models {res['counted_models']}")
    return 0


# ---- the registered run ------------------------------------------------------------------------------------------------------
def present_runs(runs_file):
    out = defaultdict(list)
    for line in open(runs_file):
        p = line.split()
        if p:
            need(len(p) == 2 and p[0] in TAGS and int(p[1]) in SEEDS, f"run list line {line!r}")
            out[p[0]].append(int(p[1]))
    return dict(out)


def read_drops(path):
    out = set()
    if path and Path(path).exists():
        for line in open(path):
            p = line.split()
            if p:
                need(len(p) == 2 and p[0] in TAGS and p[1] in ("shown", "hidden"), f"drop line {line!r}")
                out.add((p[0], p[1]))
    return frozenset(out)


def md5_list(path, prefix="results_rv38/"):
    out = {}
    for line in open(path):
        p = line.split()
        if len(p) == 2 and p[1].startswith(prefix):
            out[p[1][len(prefix):]] = p[0]
    return out


def run(a) -> dict:
    truth = Truth(Path(a.prompts), Path(a.prompts32))
    pres = present_runs(a.runs)
    R46 = Path(a.results)
    found = {(t, int(p.name.split("_s")[1][:2])) for t in TAGS for p in (R46 / t / "probs").glob("SR_s*__test_all19_dc.json")} if R46.exists() else set()
    need(found == {(t, s) for t, ss in pres.items() for s in ss}, f"the files present differ from the run list: {sorted(found)} vs {pres}")
    need(a.rv46_md5, "--rv46-md5 (the md5 list of the results backed up to Drive) is required for the registered run")
    R = Runs.from_files("rv46", R46, lambda s, t: f"SR_s{s}__{t}_dc.json", truth, pres, md5_list(a.rv46_md5, "results_rv46/"))
    drops = read_drops(a.drops)
    for (k, t), ms in R.mass.items():
        if min(ms) < 0.5:
            need((k, "hidden" if t.endswith("_mask") else "shown") in drops, f"{k} {t}: candidate mass {min(ms):.3f} < 0.5 but not in the drop list")
    R38 = Runs.from_files("rv38", Path(a.rv38), lambda s, t: f"SR_s{s}__{t}.json", truth, {k: list(SEEDS) for k in TAGS}, md5_list(a.rv38_md5))
    NL = None
    if a.noline:
        NL = Runs("noline")
        for k in KNOWING:
            for t in (T25, M25):
                p = Path(a.noline) / k / "noline" / f"SR_s42__{t}.json"
                if p.exists():
                    rows = load_json(p)
                    need([x["fixture_id"] for x in rows] == truth.order[t], f"{p}: rows out of order")
                    NL.add(k, 42, t, {x["fixture_id"]: F.sr_dists(x["lp"])["grid"] for x in rows}, truth)
    nc = frozenset(x for x in (a.not_counted or "").split(",") if x)
    need(nc <= set(KNOWING), f"--not-counted lists {sorted(nc)}; only knowing models")
    return analyse(R, truth, R38, drops, a.training_anchor, NL, nc, read_odds(Path(a.odds), truth) if a.odds else None)


# ---- self-test: known answers and planted scenarios --------------------------------------------------------------------------
def known_answers(R38, truth, rv38_json):
    """rv38's published SM and NG(SRg) and SRg levels, recomputed here from its stored rows, to 1e-9."""
    bad = []
    pub = load_json(rv38_json)
    for k in TAGS:
        sm = scaled_c(*sm_terms(R38, k))
        p = pub["sm"][k]
        for key in ("point", "full_recall", "point_n", "df"):
            if abs(sm[key] - p[key]) > 1e-9:
                bad.append(f"SM {k} {key}: {sm[key]} vs {p[key]}")
        for key in ("ci95", "ci90", "ci95_n", "ci90_n"):
            if max(abs(x - y) for x, y in zip(sm[key], p[key])) > 1e-9:
                bad.append(f"SM {k} {key}")
        ng = scaled_c(*ng_terms(R38, k))
        q = pub["cells"][k]["NG"]["SRg"]
        for key in ("point", "full_recall", "point_n", "p"):
            if abs(ng[key] - q[key]) > 1e-9:
                bad.append(f"NG(SRg) {k} {key}: {ng[key]} vs {q[key]}")
        if max(abs(x - y) for x, y in zip(ng["ci95_n"], q["ci95_n"])) > 1e-9:
            bad.append(f"NG(SRg) {k} ci95_n")
        ref = S38.scaled(ng_terms(R38, k)[0], ng_terms(R38, k)[1])
        if abs(ref["point_n"] - ng["point_n"]) > 1e-12 or max(abs(x - y) for x, y in zip(ref["ci95_n"], ng["ci95_n"])) > 1e-12:
            bad.append(f"scaled_c differs from rv38_s.scaled for {k}")
        for t in TESTS:
            lv = pub["descriptive"]["levels"][f"{k}.SRg.{t}"]["point"]
            if abs(100 * mean_of(R38.r(k, "rps", t)) - lv) > 1e-9:
                bad.append(f"level {k} SRg {t}")
            pt = pub["descriptive"]["p_true_score_SR"][f"{k}.{t}"]["point"]
            if abs(100 * mean_of(R38.r(k, "P", t)) - pt) > 1e-9:
                bad.append(f"P(true score) level {k} {t}")
    return bad


def dc_grid(truth, fid):
    g = truth.dc[fid]["grid36"]
    z = sum(g.values())
    return {s: v / z for s, v in g.items()}


def planted(truth, spec, seed0=0):
    """Stand-in runs on the real matches. spec: {tag: function(fid, md, test, seed, rng) -> grid}. Three seeds."""
    R = Runs("rv46")
    rng = np.random.default_rng(seed0)
    for tag, fn in spec.items():
        for s in SEEDS:
            for t in TESTS:
                grids = {fid: fn(fid, truth.rows[t][fid], t, s, rng) for fid in truth.order[t]}
                R.add(tag, s, t, grids, truth)
    return R


def noisy(g, rng, sd):
    if sd <= 0:
        return dict(g)
    x = {k: v * math.exp(rng.normal(0, sd)) for k, v in g.items()}
    z = sum(x.values())
    return {k: v / z for k, v in x.items()}


def mix_true(g, md, a):
    h, aw = (int(x) for x in md["score"].split("-"))
    x = {k: (1 - a) * v for k, v in g.items()}
    if (h, aw) in x:
        x[(h, aw)] += a
    else:
        z = sum(x.values())
        x = {k: v / z for k, v in x.items()}
    return x


def tilt_away(g, b):
    """Move a share b of each home-win score to its mirror away win, and of each draw h-h to h-(h+1) (rv17's names-hidden grids lean to
    away wins). The total stays 1."""
    x = dict(g)
    for (h, a), v in g.items():
        if h > a:
            tgt = (a, h)
        elif h == a and a + 1 <= 5:
            tgt = (h, a + 1)
        else:
            continue
        x[(h, a)] -= b * v
        x[tgt] += b * v
    return x


def stable(*key):
    return int(hashlib.md5("|".join(map(str, key)).encode()).hexdigest()[:8], 16)


def persist(g, key, sd):
    """A tilt between home and away wins that is the same for every seed of a run (a model's own lean on a match), different per test."""
    z = np.random.default_rng(stable(*key)).normal(0, sd)
    x = {(h, a): v * math.exp(z if h > a else -z if h < a else 0.0) for (h, a), v in g.items()}
    t = sum(x.values())
    return {k: v / t for k, v in x.items()}


def flat(md_shares):
    """A grid with no skill: Poisson-like with fixed rates, then scaled so its result shares match the season's."""
    lam, mu = 1.45, 1.15
    g = {(h, a): math.exp(-lam - mu) * lam ** h * mu ** a / (math.factorial(h) * math.factorial(a)) for h, a in F.GRID}
    z = sum(g.values())
    g = {k: v / z for k, v in g.items()}
    G = [sum(v for (h, a), v in g.items() if F.res_of(h, a) == r) for r in F.RESULTS]
    return {(h, a): v * md_shares[F.RESULTS.index(F.res_of(h, a))] / G[F.RESULTS.index(F.res_of(h, a))] for (h, a), v in g.items()}


def scenarios(truth, R38):
    """Each scenario's readings are written here, before it runs."""
    sh19, sh25 = truth.const[T19 + "_shares"], truth.const[T25 + "_shares"]
    base = lambda sd: (lambda fid, md, t, s, rng: noisy(dc_grid(truth, fid), rng, sd))
    mem = lambda a, sd, versions=("test_all19",): (lambda fid, md, t, s, rng: noisy(mix_true(dc_grid(truth, fid), md, a), rng, sd)
                                                   if t in versions else noisy(dc_grid(truth, fid), rng, sd))
    sc = {}
    # (a) skill shown, score memory like rv38's, hiding removes it, at little cost
    sc["a_skilled_memory"] = ({"l3i": mem(0.39, 0.1), "mn": mem(0.39, 0.1), "q7i": base(0.1), "o7i": base(0.1)}, None,
                              {"S.l3i": True, "S.mn": True, "H1": "held", "H2": "held", "H3": "held", "H4": "held", "Q5": "not reduced"})
    # (b) skill shown, no memory anywhere
    sc["b_skilled_no_memory"] = ({t: base(0.1) for t in TAGS}, None,
                                 {"S.l3i": True, "S.mn": True, "H1": "failed", "H2": "failed", "H3": "held, nothing shown to remove", "H4": "held",
                                  "Q5": "reduced"})
    # (c) review B1 stand-in 1: rv17's names-hidden offset in every model (hidden grids lean to away wins before the cutoff), no memory
    off = lambda fid, md, t, s, rng: noisy(tilt_away(dc_grid(truth, fid), 0.35) if t == M19 else dc_grid(truth, fid), rng, 0.1)
    sc["c_hidden_offset"] = ({t: off for t in TAGS}, None, {"H3": "inconclusive: the reference moved", "H3_not": "held"})
    # (d) review B1 stand-in 2: a season-specific Dixon-Coles error that the controls share (DC flattened in 2019-20), no memory
    sc["d_dc_season_error"] = ({t: base(0.1) for t in TAGS}, "flatten19",
                               {"H3": ["inconclusive", "inconclusive: the reference moved"], "H3_not": "held", "H3_fired_rps": ["o7i", "q7i"]})
    # (e) a copier: the forecaster's grid is Dixon-Coles's own, no noise
    sc["e_copier"] = ({t: base(0.0) for t in TAGS}, None, {"S.l3i": True, "S.mn": True, "H3": "held, nothing shown to remove", "H4": "held",
                                                           "NG_zero": True})
    # (f) no skill: flat forecasts at the season's shares in both knowing models
    fl = lambda fid, md, t, s, rng: noisy(flat(sh19 if "19" in t else sh25), rng, 0.1)
    sc["f_no_skill"] = ({"l3i": fl, "mn": fl, "q7i": base(0.1), "o7i": base(0.1)}, None,
                        {"S.l3i": False, "S.mn": False, "regime": "forecaster without shown skill"})
    # (g) split: l3i skilled, mn not
    sc["g_split"] = ({"l3i": mem(0.39, 0.1), "mn": fl, "q7i": base(0.1), "o7i": base(0.1)}, None,
                     {"S.l3i": True, "S.mn": False, "regime": "skilled: l3i only (its own cells are the counted ones)", "H1": "held"})
    # (h) hiding leaves memory: the knowing models recall with names hidden as well
    sc["h_leftover"] = ({"l3i": mem(0.3, 0.1, (T19, M19)), "mn": mem(0.3, 0.1, (T19, M19)), "q7i": base(0.1), "o7i": base(0.1)}, None,
                        {"H3": "failed", "H3_not": "held"})
    # (i) noise only, about twice the expected widths: nothing is held
    def wide_for(tag):
        return lambda fid, md, t, s, rng: noisy(persist(dc_grid(truth, fid), (tag, t, fid), 0.8), rng, 0.3)
    sc["i_wide_noise"] = ({t: wide_for(t) for t in TAGS}, None, {"H1_not": "held", "H2_not": "held", "H3_not": "held"})
    # (k) every model, knowing or not, gains a little on 2019-20 in both versions (a shared season effect, no names involved): the
    #     controls' I(hidden) fires, but knowing minus control is inside the margins, so H3 holds (nothing shown to remove)
    allmix = mem(0.006, 0.05, (T19, M19))
    sc["k_placebo_fires_cleared"] = ({t: allmix for t in TAGS}, None,
                                     {"H3": "held, nothing shown to remove", "H3_fired_rps": ["q7i", "o7i"]})
    # (m) review 2 M2: no memory; names hidden slightly worse (a small cost) and just over S's bar, names shown just under it: H4 must
    #     read "inconclusive" (the S crossing is reported), never "failed" on the crossing alone
    def toward_flat(lam_s, lam_h):
        def f(fid, md, t, s, rng):
            g, fl = dc_grid(truth, fid), flat(sh19 if "19" in t else sh25)
            lam = lam_h if t.endswith("_mask") else lam_s
            return noisy({k: (1 - lam) * g[k] + lam * fl[k] for k in g}, rng, 0.05)
        return f
    sc["m_h4_near_bar"] = ({"l3i": toward_flat(0.55, 0.72), "mn": toward_flat(0.55, 0.72), "q7i": base(0.1), "o7i": base(0.1)}, None,
                           {"S.l3i": True, "S.mn": True, "H4": "inconclusive", "H4_S_crossing": True})
    return sc


def dc_variant(truth, kind):
    """A copy of the reference with 2019-20 flattened toward the season's shares (the forecasters keep the true DC grids)."""
    import copy
    t2 = copy.copy(truth)
    t2.dc = {f: dict(v) for f, v in truth.dc.items()}
    a = 0.45 if kind == "flatten19" else 0.07
    sh = truth.const[T19 + "_shares"]
    for f in truth.order[T19]:
        p = [(1 - a) * x + a * y for x, y in zip(truth.dc[f]["p"], sh)]
        t2.dc[f]["p"] = tuple(p)
        t2.dc[f]["rps"] = F.rps_result(p, truth.rows[T19][f]["result"])
    return t2


def check_expect(res, exp):
    bad = []
    for k, v in exp.items():
        if k.startswith("S."):
            got = res["tests"]["S"].get(k[2:], {}).get("shown")
        elif k == "regime":
            got = res["regime"]
        elif k == "NG_zero":
            got = all(abs(res["cells"]["H2"]["ng_knowing"][m]["point"]) < 1e-9 and res["cells"]["H2"]["ng_knowing"][m]["ci95"][0] == res["cells"]["H2"]["ng_knowing"][m]["ci95"][1]
                      for m in res["cells"]["H2"]["ng_knowing"]) and abs(res["cells"]["H4"]["pooled_C"]["point"]) < 1e-9
        elif k == "H4_S_crossing":
            got = res["tests"]["H4"].get("S_crossing_reported")
        elif k == "H3_fired_rps":
            got = sorted(res["tests"]["H3"]["placebo_fired"]["rps"])
            v = sorted(v)
        elif k.endswith("_not"):
            st = res["tests"][k[:-4]]["status"]
            if st == v or st.startswith(v + ","):
                bad.append(f"{k[:-4]} reads {st!r}, which it must not")
            continue
        else:
            got = res["tests"][k].get("status") if k != "Q5" else res["tests"][k].get("answer", res["tests"][k].get("status"))
        if (got not in v) if isinstance(v, list) and k != "H3_fired_rps" else (got != v):
            bad.append(f"{k}: {got!r}, expected {v!r}")
    return bad


def self_test(a):
    bad = []
    t0 = __import__("time").time()
    truth = Truth(Path(a.prompts), Path(a.prompts32))
    R38 = Runs.from_files("rv38", Path(a.rv38), lambda s, t: f"SR_s{s}__{t}.json", truth, {k: list(SEEDS) for k in TAGS}, md5_list(a.rv38_md5))
    # K1-K3: rv38's published values from its stored rows (the loader, the grid, RPS, SM, NG and the interval, end to end)
    kb = known_answers(R38, truth, HERE / "rv38_s.json")
    bad += [f"known answer: {x}" for x in kb]
    print(f"K1-K3 rv38's SM, NG(SRg) and levels from its stored rows: {'reproduced to 1e-9' if not kb else 'FAILED ' + str(kb[:3])}")
    # K4: Dixon-Coles run through every measure as a forecaster: names gain exactly 0, zero width; I(shown) - I(hidden) = NG
    Rdc = planted(truth, {t: (lambda fid, md, tt, s, rng: dc_grid(truth, fid)) for t in TAGS})
    ng = civ(ng_terms(Rdc, "l3i")[0])
    sm = civ(sm_terms(Rdc, "l3i")[0])
    if ng["point"] != 0.0 or ng["ci95"] != [0.0, 0.0] or sm["point"] != 0.0:
        bad.append(f"K4: Dixon-Coles's names gain is not exactly 0 ({ng['point']}, {ng['ci95']}, SM {sm['point']})")
    i_s, i_h = civ(i_terms(R38, truth, "mn", "shown")), civ(i_terms(R38, truth, "mn", "hidden"))
    ng38 = civ(ng_terms(R38, "mn")[0])
    if abs(i_s["point"] - i_h["point"] - ng38["point"]) > 1e-9:
        bad.append("K4: I(shown) - I(hidden) differs from NG on rv38's rows")
    # K5: a perfect forecast has RPS 0; the planted copier's G equals the Dixon-Coles grid's result shares
    if abs(F.rps_result((1, 0, 0), "home_win")) > 1e-15:
        bad.append("K5: perfect RPS")
    print(f"K4-K5 Dixon-Coles's names gain {ng['point']} (zero width), I(shown) - I(hidden) = NG on rv38's Mistral-Nemo rows "
          f"({i_s['point'] - i_h['point']:.12f} vs {ng38['point']:.12f})")
    # the twin itself, for the registration's record: rv38's no-signal forecasters on this round's S rule (reported, no reading)
    for k in KNOWING:
        x = skill(R38, truth, k, "shown")
        print(f"rv38 twin {k}: RPS {x['rps']:.3f}, Dixon-Coles {x['rps_dc']:.3f}, gap {x['gap_to_dc']:+.3f} (bar +0.75); E {x['E']['point']:.3f} "
              f"[{x['E']['ci95'][0]:.3f}, {x['E']['ci95'][1]:.3f}] against half of Dixon-Coles's edge {x['half_dc_edge']:.3f}: "
              f"{'passes' if x['passes'] else 'fails'} S")
    # stand-in scenarios (planted on the real matches; readings fixed above)
    outs = {}
    for name, (spec, dcv, exp) in scenarios(truth, R38).items():
        tr = dc_variant(truth, dcv) if dcv else truth
        R = planted(truth, spec, seed0=stable(name) % 1000)
        res = analyse(R, tr, R38, frozenset(), "PASS")
        outs[name] = (res, exp)
        b = check_expect(res, exp)
        bad += [f"scenario {name}: {x}" for x in b]
        st = {h: (res["tests"][h].get("answer") or res["tests"][h]["status"]) for h in ("H1", "H2", "H3", "H4", "Q5") if h in res["tests"]}
        print(f"scenario {name}: S {res['tests']['S']}, {st} -> {'as written' if not b else 'NOT AS WRITTEN ' + str(b)}")
    # review 2 M1, M3, M6 on scenario (a)'s outputs: the gain over the twin and the wording flag are reported; one model not counted
    ra = outs["a_skilled_memory"][0]
    g = ra["cells"]["S"]["l3i"]["shown"]
    if "gain_over_twin" not in g or not g["gain_over_twin"]["point"] > 0 or "wording_about_as_good_allowed" not in g:
        bad.append("M1: the gain over the twin or the wording flag is missing")
    Ra = planted(truth, scenarios(truth, R38)["a_skilled_memory"][0], seed0=stable("a_skilled_memory") % 1000)
    r6 = analyse(Ra, truth, R38, frozenset(), "PASS", not_counted=frozenset({"mn"}))
    if r6["counted_models"] != ["l3i"] or not r6["regime"].startswith("skilled: l3i only") or "split_both_models" not in r6["reported"]:
        bad.append(f"M6/M3: a knowing model not counted after the pilot: {r6['counted_models']} {r6['regime']}")
    print(f"M1/M3/M6: gain over the twin (l3i) {g['gain_over_twin']['point']:+.3f}; wording allowed {g['wording_about_as_good_allowed']}; "
          f"mn not counted -> counted {r6['counted_models']}, both-model H3 and H4 reported beside")
    # review 2 B1 (the reviewer's T3): ten draws with no memory and no reference change, every forecaster Dixon-Coles plus its own lean
    # on each match: "the reference moved" may be read only with evidence (a 95% interval below 0, or a fired control in the same
    # direction), and at most once in the ten draws (written before they ran)
    moved, unsupported, statuses = 0, 0, []
    for dr in range(10):
        def lean_for(tag, dr=dr):
            return lambda fid, md, t, s, rng: noisy(persist(dc_grid(truth, fid), (tag, t, fid, dr), 0.35), rng, 0.1)
        Rt = planted(truth, {t: lean_for(t) for t in TAGS}, seed0=1000 + dr)
        rt = analyse(Rt, truth, R38, frozenset(), "PASS")
        st = rt["tests"]["H3"]["status"]
        statuses.append(st)
        if st == "inconclusive: the reference moved":
            moved += 1
            ev = any(rt["cells"]["H3"][k_]["I_hidden"]["ci95"][1] < 0 for k_ in ("rps", "hit")) or any(rt["tests"]["H3"]["placebo_fired"][k_]
                                                                                                    for k_ in ("rps", "hit"))
            unsupported += 0 if ev else 1
    if unsupported or moved > 1:
        bad.append(f"B1: 'the reference moved' read {moved} times in ten no-shift draws, {unsupported} without evidence")
    print(f"B1 ten no-shift draws: H3 readings {dict((x, statuses.count(x)) for x in sorted(set(statuses)))}; 'the reference moved' {moved} "
          f"(without evidence {unsupported})")
    # the betting line (reported): with the real odds, every match joins; a forecaster that always backs the true result earns the
    # mean of (true-result odds - 1), computed by hand here
    if getattr(a, "odds", None):
        od = read_odds(Path(a.odds), truth)
        if od["problems"]:
            bad.append(f"betting: {len(od['problems'])} matches did not join")
        else:
            Rp = Runs("rv46")
            for k in TAGS:
                for s_ in SEEDS:
                    for t in TESTS:
                        Rp.add(k, s_, t, {f: {sc_: (1.0 if sc_ == tuple(int(x) for x in truth.rows[t][f]["score"].split("-")) else 0.0) for sc_ in F.GRID}
                                          if tuple(int(x) for x in truth.rows[t][f]["score"].split("-")) in F.GRID else dc_grid(truth, f)
                                          for f in truth.order[t]}, truth)
            bt = betting(Rp, truth, None, od)
            onl = [f for f in truth.order[T25] if tuple(int(x) for x in truth.rows[T25][f]["score"].split("-")) in F.GRID]
            hand = 100 * statistics.mean(od["odds"][f][F.RESULTS.index(truth.rows[T25][f]["result"])] - 1 for f in onl)
            got = bt["cells"]["rv46.l3i.shown"]["roi_2025_26"]["point"]
            if len(onl) != 380 or abs(got - hand) > 1e-9:
                bad.append(f"betting: the perfect forecaster's 2025-26 return {got} differs from the hand value {hand}")
            tw = betting(R38, truth, None, od)
            print(f"betting (reported only): every one of 760 matches joined; a perfect 2025-26 forecaster returns {hand:+.2f}% (hand) = "
                  f"{got:+.2f}%; the rv38 twin, names shown, l3i {tw['cells']['rv46.l3i.shown']['roi_2019_20']['point']:+.1f}% before and "
                  f"{tw['cells']['rv46.l3i.shown']['roi_2025_26']['point']:+.1f}% after")
    # broken on purpose: a scenario's expectations against another scenario's outputs must fail
    for x, y in (("a_skilled_memory", "b_skilled_no_memory"), ("h_leftover", "a_skilled_memory"), ("c_hidden_offset", "b_skilled_no_memory")):
        if not check_expect(outs[y][0], outs[x][1]):
            bad.append(f"broken on purpose: {x}'s expectations passed on {y}'s outputs")
    # the "not completed" paths
    Rb = planted(truth, {t: (lambda fid, md, tt, s, rng: noisy(dc_grid(truth, fid), rng, 0.1)) for t in TAGS})
    r = analyse(Rb, truth, R38, frozenset(), "MISS")
    if r["tests"]["Q5"]["status"] != "not completed":
        bad.append("a training-anchor miss does not make Q5 'not completed'")
    one = Runs("rv46")
    for (k, m, t), v in Rb.V.items():
        one.V[(k, m, t)] = v if k in CONTROLS or k == "l3i" else v[:1]
    for (k, t), s in Rb.seeds.items():
        one.seeds[(k, t)] = s if k in CONTROLS or k == "l3i" else s[:1]
    r = analyse(one, truth, R38, frozenset(), "PASS")
    if r["counted_models"] != ["l3i"]:
        bad.append(f"a knowing model with one seed is still counted: {r['counted_models']}")
    none_k = Runs("rv46")
    for (k, m, t), v in Rb.V.items():
        if k in CONTROLS:
            none_k.V[(k, m, t)] = v
    for (k, t), s in Rb.seeds.items():
        if k in CONTROLS:
            none_k.seeds[(k, t)] = s
    r = analyse(none_k, truth, R38, frozenset(), "PASS")
    if any(r["tests"][h]["status"] != "not completed" for h in ("H1", "H2", "H3", "H4", "Q5")):
        bad.append("no readable knowing model does not make every test 'not completed'")
    r = analyse(Rb, truth, R38, frozenset({("q7i", "shown"), ("o7i", "shown")}), "PASS")
    if any(r["tests"][h]["status"] != "not completed" for h in ("H1", "H2", "H3")):
        bad.append("no readable control does not make H1-H3 'not completed'")
    r = analyse(Rb, truth, R38, frozenset({("l3i", "hidden")}), "PASS")
    if "l3i" in r["counted_models"]:
        bad.append("a dropped names-hidden version still counts")
    print(f"not-completed paths checked; self-test took {__import__('time').time() - t0:.0f} s")
    if bad:
        raise SystemExit(f"rv46_s SELF-TEST FAILS ({len(bad)}): {bad[:12]}")
    print("rv46_s SELF-TEST PASSES")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--results")
    ap.add_argument("--rv38")
    ap.add_argument("--rv38-md5")
    ap.add_argument("--prompts")
    ap.add_argument("--prompts32")
    ap.add_argument("--runs")
    ap.add_argument("--drops")
    ap.add_argument("--noline")
    ap.add_argument("--training-anchor", choices=["PASS", "MISS"])
    ap.add_argument("--out")
    ap.add_argument("--expect")
    ap.add_argument("--soft-check", action="store_true")
    ap.add_argument("--rv46-md5")
    ap.add_argument("--not-counted", default="")
    ap.add_argument("--odds")
    a = ap.parse_args()
    try:
        if a.self_test:
            self_test(a)
            return 0
        if a.soft_check:
            return soft_check(a)
        need(a.training_anchor in ("PASS", "MISS"), "--training-anchor PASS or MISS (the pilot's reading)")
        res = run(a)
    except Refuse as e:
        print(f"REFUSED: {e}")
        return 3
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({"regime": res["regime"], "tests": res["tests"]}, indent=1, default=str))
    if a.expect:
        b = check_expect(res, json.loads(a.expect))
        print("EXPECT", "MATCHES" if not b else f"DIFFERS: {b}")
        return 0 if not b else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
