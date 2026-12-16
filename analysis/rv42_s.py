"""Round rv42, "hide the names" (notes/predictions_rv42_names_hidden.md): the registered analysis of Parts B and C. CPU, laptop.

    nice -n 10 python3 -I -B analysis/rv42_s.py --repo ~/IdeaProject/clean-repos/football-llm-scaling --self-test
        known-answer checks K1-K3 and the stand-in scenarios of P-B and P-C (writes nothing; must pass before the stamp)
    ... --width        P-B's expected width from REAL names-shown answers of the four memory-free forecasters on the counted matches
                       (review M1; names shown only, so nothing of P-B or of Part A is computed)
    ... --json analysis/rv42_s.json [--b-dir D] [--c-dir D] [--gates G.json]
                       the registered analysis (after the batches; writes analysis/rv42_s.json and nothing else)

Answer files are read only from rerun/restore_dec7/ (the guard of analysis/permatch_dec7.py, copied here), never the stale two-start
files elsewhere under rerun/; every file read is checked against a restore manifest's md5 (RESTORE_MANIFEST.tsv, _rv42.tsv, or the
round's own MD5 lists written when the outputs are copied back). The loaders below are COPIES of the closures inside
permatch_dec7.main() (guarded_load_rows, rest, known, all380's join, club and the teams patch; permatch_dec7.py md5
ee344ca83bfc8ac249d12187b80448a9, lines 163-235): they cannot be imported, so K1 checks the copies functionally.

Part B (counted: version 1 on the 180 + 180 matches no Mistral-Nemo forecaster had answered before this round):
  L_B = club(terms) with the terms, each a seeds x matches matrix of exact hits (r10_s.hit):
        (+1, "mn", test_rest19_mask), (-1, "mn", test_rest25_mask), and for each of q7i, q14i, q3, o7i:
        (-1/4, tag, test_rest19_mask), (+1/4, tag, test_rest25_mask);
  r18_s.spec drops matches missing in any term (the count is reported); r18_s.t_based: one dyadic club block per season (20 clubs),
  each season centred on its own mean, the two seasons' variances added, the larger of the dyadic and independent-match variance, plus
  one seed term per forecaster label, Satterthwaite degrees of freedom. One-sided 95% upper bound = the upper end of the 90% interval.
  Readings (first that applies): not tested (fewer than two version-1 adapters passed the anchor, or fewer than two seeds complete);
  held, some left (upper < 5 and the 95% interval above 0); held (upper < 5); failed (95% interval above 0); inconclusive.
  Reported beside it: the same on 380 + 380 and on 200 + 200 (both include the 200 + 200 that round rv28 answered and published),
  per seed, version 2, named against hidden, cost, the practitioner's number, the known split, parse rates, hits above shuffles.
Part C (counted: the at-risk share): per counted model m and 2019-20 match i, a_m(i) = 1 if the top-1 clubs of the Team A and Team B
  questions are both right AND the same base model knows the match's score (analysis/rv37_s.json per_match, S real P(true) >= 0.5);
  pooled per match over the counted models in the pool; R = 100 x its mean over the 380 matches; interval as above on one season (no
  seed term; 19 degrees of freedom). Readings, the first that applies (order fixed by fresh read 3, M1): not tested (fewer than two
  counted models in the pool); failed (the 95% interval's lower end above 5; a probe that ignores the record re-identifies at most one
  of the 380 matches, 0.26%, so this reading cannot come from such a probe); not tested (the probe does not use the statistics: the
  pooled 2025-26 top-1 accuracy's 95% interval does not lie above 5%); held (one-sided 95% upper bound of R below 5); inconclusive.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import functools
import hashlib
import json
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
RES = (ROOT / "rerun" / "restore_dec7").resolve()
RR_RES = RES / "rerun"
P30 = RR_RES / "rv30" / "prompts"
REFS = ("q7i", "q14i", "q3", "o7i")
SEEDS = (42, 43, 44)
COUNTED_C = ("l31b", "l3b", "mn")
LINK_FC = {"l3b": ("l3i", (42, 43, 44, 45, 46)), "l31b": ("l31i", (42, 43, 44, 45, 46))}  # the main design's forecasters, five seeds
C_TAGS = ("l31b", "l3b", "mn", "ms", "mi", "q7b", "o7b")
MARGIN = 5.0


class Refused(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise Refused(msg)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def own_md5(p):
    """This round's outputs copied to the laptop: each folder holds MD5SUMS_rv42 (md5sum format, the cluster's MD5_OUTPUTS lists)."""
    f = Path(p).parent / "MD5SUMS_rv42"
    need(f.exists(), f"{f} is missing")
    for line in open(f):
        x = line.split()
        if len(x) == 2 and x[1].lstrip("*") == Path(p).name:
            return x[0]
    raise Refused(f"{Path(p).name} is not listed in {f}")


# ------------------------------------------------------------------------------------------------- the paper's loaders (copies)
class Env:
    pass


def setup(repo):
    sys.path.insert(0, str(Path(repo) / "src"))
    from parsing import parse_output
    import numpy as np
    import r10_s, r11_s, r12_s, r13_s, r14_s, r18_s, r22_s, rv11_s  # noqa: E401
    import rerun_numbers as rn
    import rv30_s
    E = Env()
    E.np, E.r10_s, E.r11_s, E.r13_s, E.r18_s, E.r22_s, E.rv11_s, E.rv30_s, E.rn = np, r10_s, r11_s, r13_s, r18_s, r22_s, rv11_s, rv30_s, rn
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    E.parse = r10_s.PARSE
    manifest = {}
    for m in ("RESTORE_MANIFEST.tsv", "RESTORE_MANIFEST_rv38.tsv", "RESTORE_MANIFEST_rv42.tsv"):
        p = RES / m
        if p.exists():
            for line in open(p):
                x = line.rstrip("\n").split("\t")
                if len(x) >= 4 and len(x[3]) == 32:
                    manifest[x[1].split(" ")[0]] = x[3]
    E.manifest = manifest
    E.read = set()
    _load = rn.load_rows

    def guarded_load_rows(path, prompts, parse):  # copy of permatch_dec7.main's guard, plus the md5 check of every file
        p = Path(path).resolve()
        if getattr(E, "standin_dir", None) and Path(E.standin_dir).resolve() in p.parents:  # the self-test's stand-in outputs only
            need(own_md5(p) == md5(p), f"{p}: stand-in md5")
            E.read.add(p)
            return _load(path, prompts, parse)
        if RES not in p.parents:
            raise RuntimeError(f"refused: answer file outside rerun/restore_dec7: {p}")
        rel = str(p.relative_to(RES))
        key = rel if rel in manifest else rel.replace("rv42_inputs/", "")
        if key in manifest:
            need(md5(p) == manifest[key], f"{rel}: md5 differs from the restore manifest")
        else:
            need(rel.startswith(("rv42_b/", "rv42_c/")), f"{rel}: not in any restore manifest")
            need(own_md5(p) == md5(p), f"{rel}: md5 differs from its folder's MD5SUMS_rv42 (the cluster's output md5s)")
        E.read.add(p)
        return _load(path, prompts, parse)

    for mod in (rn, r10_s, r11_s, r13_s, r14_s, r22_s):
        if hasattr(mod, "load_rows"):
            mod.load_rows = guarded_load_rows
    E.load_rows = guarded_load_rows
    r10_s.RR = RR_RES
    r12_s.RR = RR_RES
    r12_s.S12 = r13_s.S12 = RR_RES / "r12s" / "results"
    r22_s.D = RR_RES / "r22" / "results" / "o7i"
    _teams18 = rv30_s._teams
    laptop_rr = rn.RR

    @functools.lru_cache(maxsize=None)
    def teams(test):  # copy of permatch_dec7.main's teams patch
        b = r18_s.base(test)
        if b.startswith("test_rest") or b.startswith("test_all"):
            s = b[-2:]
            files = [P30 / f"test_rest{s}.jsonl"] + ([laptop_rr / "r7f2" / "prompts" / f"test_known{s}.jsonl"] if b.startswith("test_all") else [])
            out = {}
            for f in files:
                for line in open(f):
                    m = json.loads(line)["metadata"]
                    out[m["fixture_id"]] = (m["home_team"], m["away_team"])
            return out
        return _teams18(test)

    r18_s.teams = teams
    rv30_s.teams = teams
    E.teams = teams

    def rest(tag, cell, test, seeds):
        return r11_s.load_dir(RR_RES / "rv30" / "results" / tag, cell, tuple(seeds), test, str(P30))

    def known(tag, cell, test, seeds):
        return r13_s.arm(tag, cell, test, tuple(seeds)) if tag != "o7i" else r22_s.runs({"known_real": "kr"}[cell], test, tuple(seeds))

    def club(terms, metric="exact"):
        S, info = r18_s.spec(terms, metric)
        point = sum(c * m.mean() for c, _, _, m in S)
        t = r18_s.t_based(S, info, point)
        return {"point": 100 * float(point), "ci95": t["ci95"], "ci90": t["ci90"], "p": t["p"], "df": t["df"], "se": t.get("se"),
                "se_club": t["se_club"], "se_seed": t["se_seed"], "n": {b: x[0] for b, x in info.items()}}

    E.rest, E.known, E.club, E.join = rest, known, club, rv30_s.join
    return E


def mn_runs(E, test, seeds=SEEDS, b_dir=None):
    """Mistral-Nemo's version-1 answers: rv28's restored files for the 200 (test_known*_mask), this round's for the 180 (test_rest*_mask)."""
    if test.startswith("test_known") and test.endswith("_mask"):
        d, pf = RES / "rv42_inputs" / "results_rv28" / "mn", f"r7f2/prompts/{test}.jsonl"
        fs = [d / f"known_real_s{s}__{test}.json" for s in seeds]
    elif test.startswith("test_known"):
        d, pf = RES / "results_rv22" / "mn" / "one_start", f"r7f2/prompts/{test}.jsonl"
        fs = [d / f"known_real_s{s}__{test}.json" for s in seeds]
    else:
        d = Path(b_dir or RES / "rv42_b" / "batch")
        pf = str(P30 / f"{test}.jsonl")
        fs = [d / f"v1_s{s}__{test}.json" for s in seeds]
    return [{r["match"]: r for r in E.load_rows(f, pf, E.parse)} for f in fs]


def lb_terms(mn19, mn25, refs19, refs25, t19, t25):
    terms = [(1, "mn", t19, mn19), (-1, "mn", t25, mn25)]
    for tag in REFS:
        terms += [(-0.25, tag, t19, refs19[tag]), (0.25, tag, t25, refs25[tag])]
    return terms


def reading_b(x, n_ok):
    if n_ok < 2:
        return "not tested"
    up, lo = x["ci90"][1], x["ci95"][0]
    if up < MARGIN and lo > 0:
        return "held, some left"
    if up < MARGIN:
        return "held"
    if lo > 0:
        return "failed"
    return "inconclusive"


# ------------------------------------------------------------------------------------------------------------------- Part C
def flat(cands):
    return [(i, v) for i, (_, vs) in enumerate(cands) for v in vs]


def norm(lp, cands):
    p = [0.0] * len(cands)
    for (ci, _), v in zip(flat(cands), lp):
        p[ci] += math.exp(v)
    m = sum(p)
    return [x / m for x in p], m


def season_matches(E, season):
    """[(fixture id, home, away)] of a season's 380 matches in the question files' order (the 200, then the 180)."""
    sy = season[2:4] if season == "2019-20" else "25"
    out = []
    for f in (ROOT / "rerun" / "r7f2" / "prompts" / f"test_known{sy}_mask.jsonl", P30 / f"test_rest{sy}_mask.jsonl"):
        for line in open(f):
            m = json.loads(line)["metadata"]
            out.append((m["fixture_id"], m["home_team"], m["away_team"]))
    return out


def club_interval(E, values_by_season):
    """values_by_season: {test name ("test_all19"/"test_all25"): (coef, {fixture: value})}: point and the club-aware t interval, no
    seed term (one row), each season centred on its own mean, seasons independent (r18_s.t_based)."""
    np, r18 = E.np, E.r18_s
    S, info = [], {}
    for b, (c, vals) in values_by_season.items():
        tm = E.teams(b)
        ks = sorted(vals)
        clubs = sorted({x for k in ks for x in tm[k]})
        ix = {cl: i for i, cl in enumerate(clubs)}
        info[b] = (len(ks), np.array([ix[tm[k][0]] for k in ks]), np.array([ix[tm[k][1]] for k in ks]), len(clubs))
        S.append((c, "c", b, np.array([[float(vals[k]) for k in ks]])))
    point = sum(c * m.mean() for c, _, _, m in S)
    t = r18.t_based(S, info, point)
    return {"point": 100 * float(point), "ci95": t["ci95"], "ci90": t["ci90"], "df": t["df"], "se": t.get("se")}


def c_model(E, cands, scores, season):
    """Per match: (top-1 A right, top-1 B right, P(true A) * P(true B), mean candidate mass) from {qid: lp}."""
    names = [c for c, _ in cands[season]]
    sy = "19" if season == "2019-20" else "25"
    out = {}
    for i, (fid, h, a) in enumerate(season_matches(E, season)):
        res = []
        for side, truth in (("A", h), ("B", a)):
            p, mass = norm(scores[f"{sy}{side}{i:03d}"], cands[season])
            res.append((names[max(range(20), key=p.__getitem__)] == truth, p[names.index(truth)], mass))
        out[fid] = {"a": res[0][0], "b": res[1][0], "p_pair": res[0][1] * res[1][1], "p_a": res[0][1], "p_b": res[1][1],
                    "mass": (res[0][2] + res[1][2]) / 2, "home": h, "away": a}
    return out


@functools.lru_cache(maxsize=None)
def early_matches(season):
    """The season's first 100 matches by date (ties by fixture id): "rounds 1-10" of 38 (ten matches a round); descriptive only."""
    sy = "19" if season == "2019-20" else "25"
    rows = []
    for f in (ROOT / "rerun" / "r7f2" / "prompts" / f"test_known{sy}_mask.jsonl", P30 / f"test_rest{sy}_mask.jsonl"):
        for line in open(f):
            m = json.loads(line)["metadata"]
            rows.append((m["date"], m["fixture_id"]))
    return frozenset(k for _, k in sorted(rows)[:100])


def known_flags(tag):
    pm = json.load(open(HERE / "rv37_s.json"))["per_match"][tag]
    return {int(k): v["S"]["real"] >= 0.5 for k, v in pm.items() if v["set"] in ("a19", "b19")}


def part_c(E, cands, per_model, pool, known, p_true_score):
    """per_model: {tag: {"2019-20": c_model(...), "2025-26": c_model(...)}}; pool: counted models in the pool."""
    out = {"pool": list(pool)}
    m19 = [k for k, _, _ in season_matches(E, "2019-20")]
    m25 = [k for k, _, _ in season_matches(E, "2025-26")]
    for tag, d in per_model.items():
        e = {}
        for s in ("2019-20", "2025-26"):
            v = d[s]
            tb = "test_all19" if s == "2019-20" else "test_all25"
            early = early_matches(s)
            by_club = {}
            for k, x in v.items():
                for side, club in (("a", x["home"]), ("b", x["away"])):
                    by_club.setdefault(club, []).append(float(x[side]))
            e[s] = {"top1": 100 * sum(x["a"] + x["b"] for x in v.values()) / (2 * len(v)), "pair": 100 * sum(x["a"] and x["b"] for x in v.values()) / len(v),
                    "mean_p_true": 100 * sum(x["p_a"] + x["p_b"] for x in v.values()) / (2 * len(v)),
                    "mean_p_pair": 100 * sum(x["p_pair"] for x in v.values()) / len(v), "mass": sum(x["mass"] for x in v.values()) / len(v),
                    "top1_ci": club_interval(E, {tb: (1, {k: (float(x["a"]) + float(x["b"])) / 2 for k, x in v.items()})}),
                    "pair_ci": club_interval(E, {tb: (1, {k: float(x["a"] and x["b"]) for k, x in v.items()})}),
                    "top1_by_stage": {lab: 100 * sum(x["a"] + x["b"] for k, x in v.items() if (k in early) == want) / (2 * sum((k in early) == want for k in v))
                                      for lab, want in (("rounds 1-10", True), ("rounds 11-38", False))},
                    "top1_by_club": {c: 100 * sum(h) / len(h) for c, h in sorted(by_club.items())},
                    "label": "descriptive"}
        e["gap_pair"] = club_interval(E, {"test_all19": (1, {k: float(d["2019-20"][k]["a"] and d["2019-20"][k]["b"]) for k in m19}),
                                         "test_all25": (-1, {k: float(d["2025-26"][k]["a"] and d["2025-26"][k]["b"]) for k in m25})})
        if tag in known:
            e["at_risk"] = club_interval(E, {"test_all19": (1, {k: float(d["2019-20"][k]["a"] and d["2019-20"][k]["b"] and known[tag][k]) for k in m19})})
        out[tag] = e
    if len(pool) < 2:
        out["reading"] = "not tested"
        out["reason"] = f"{len(pool)} counted model(s) in the pool"
        return out
    sens = club_interval(E, {"test_all25": (1, {k: sum((per_model[t]["2025-26"][k]["a"] + per_model[t]["2025-26"][k]["b"]) / 2 for t in pool) / len(pool)
                                                for k in m25})})
    out["sensitivity_top1_2025_26"] = sens
    R = club_interval(E, {"test_all19": (1, {k: sum(float(per_model[t]["2019-20"][k]["a"] and per_model[t]["2019-20"][k]["b"] and known[t][k])
                                                    for t in pool) / len(pool) for k in m19})})
    out["R"] = R
    out["soft"] = 100 * sum(sum(per_model[t]["2019-20"][k]["p_pair"] * p_true_score[t].get(k, 0.0) for t in pool) / len(pool) for k in m19) / len(m19)
    out["pooled_gap_pair"] = club_interval(E, {"test_all19": (1, {k: sum(float(per_model[t]["2019-20"][k]["a"] and per_model[t]["2019-20"][k]["b"]) for t in pool) / len(pool) for k in m19}),
                                              "test_all25": (-1, {k: sum(float(per_model[t]["2025-26"][k]["a"] and per_model[t]["2025-26"][k]["b"]) for t in pool) / len(pool) for k in m25})})
    if R["ci95"][0] > MARGIN:  # fresh read 3, M1: "failed" first; a record-ignoring probe re-identifies at most 1 of 380 matches
        out["reading"] = "failed"
    elif not sens["ci95"][0] > 5.0:
        out["reading"], out["reason"] = "not tested", "the probe does not use the statistics (pooled 2025-26 top-1 not above 5%)"
    elif R["ci90"][1] < MARGIN:
        out["reading"] = "held"
    else:
        out["reading"] = "inconclusive"
    return out


# --------------------------------------------------------------------------------------------------------------- the checks
def k1(E):
    """permatch (a)'s raw Llama-3-8B row (names shown, exact, 200 + 200) through the copied loaders and club()."""
    r, seeds = E.rv11_s.pl_runs("l3i")
    x = E.club([(1, "kr", "test_known19", r["test_known19"]), (-1, "kr", "test_known25", r["test_known25"])])
    ref = json.load(open(HERE / "permatch_dec7.json"))["a_before_after"]["rows"]["exact"]["raw"]["l3i"]
    ok = abs(x["point"] - ref["point"]) < 1e-9 and all(abs(a - b) < 1e-9 for a, b in zip(x["ci95"], ref["ci95"]))
    return ok, f"K1 permatch (a) raw l3i: {x['point']:.4f} {x['ci95']} vs {ref['point']:.4f} {ref['ci95']}"


def k2(E):
    """rv28's published names gain in Mistral-Nemo from rv28's restored hidden files and rv22's names-shown files, through mn_runs."""
    s19, h19 = mn_runs(E, "test_known19"), mn_runs(E, "test_known19_mask")
    s25, h25 = mn_runs(E, "test_known25"), mn_runs(E, "test_known25_mask")
    x = E.club([(1, "u", "test_known19", s19), (-1, "u", "test_known19_mask", h19), (-1, "u", "test_known25", s25), (1, "u", "test_known25_mask", h25)])
    ref = json.load(open(HERE / "rv28u_s.json"))["models"]["mn"]
    ok = abs(x["point"] - ref["point"]) < 1e-9 and all(abs(a - b) < 1e-9 for a, b in zip(x["ci95"], ref["ci95"]))
    return ok, f"K2 rv28 names gain mn: {x['point']:.4f} {x['ci95']} vs {ref['point']:.4f} {ref['ci95']}"


def standin_runs(E, test, rate, rng, n_seeds=3):
    """Stand-in answers on the real matches of a test file: exact hit with probability rate (per match fixed + seed noise)."""
    pf = (ROOT / "rerun" / "r7f2" / "prompts" / f"{test}.jsonl") if test.startswith("test_known") else (P30 / f"{test}.jsonl")
    meta = [json.loads(x)["metadata"] for x in open(pf)]
    base = {m["fixture_id"]: rng.random() < rate for m in meta}
    out = []
    for _ in range(n_seeds):
        run = {}
        for m in meta:
            gt = tuple(int(v) for v in m["score"].split("-"))
            hit = base[m["fixture_id"]] if rng.random() < 0.8 else (rng.random() < rate)
            run[m["fixture_id"]] = {"match": m["fixture_id"], "y": m["result"], "gt": gt, "t": None, "s": None, "g": gt if hit else (9, 9)}
        out.append(run)
    return out


def k3_and_b_scenarios(E):
    """K3: L_B's point equals the mean difference of per-match seed-averaged hits (1e-9), on stand-in answers with the real matches and
    clubs; and the P-B readings on planted values."""
    msgs, ok = [], True
    rng = random.Random(42)
    planted = {"none": (0.08, 0.08), "leak10": (0.18, 0.08), "over": (0.02, 0.10)}
    want = {"none": ("held", "inconclusive", "held, some left"), "leak10": ("failed",), "over": ("held",)}
    for name, (r19, r25) in planted.items():
        mn19, mn25 = standin_runs(E, "test_rest19_mask", r19, rng), standin_runs(E, "test_rest25_mask", r25, rng)
        refs19 = {t: standin_runs(E, "test_rest19_mask", 0.08, rng) for t in REFS}
        refs25 = {t: standin_runs(E, "test_rest25_mask", 0.08, rng) for t in REFS}
        x = E.club(lb_terms(mn19, mn25, refs19, refs25, "test_rest19_mask", "test_rest25_mask"))
        ks19, ks25 = sorted(mn19[0]), sorted(mn25[0])
        avg = lambda runs, k: sum(E.r10_s.hit(r[k], "exact") for r in runs) / len(runs)
        d = (sum(avg(mn19, k) - sum(avg(refs19[t], k) for t in REFS) / 4 for k in ks19) / len(ks19)
             - sum(avg(mn25, k) - sum(avg(refs25[t], k) for t in REFS) / 4 for k in ks25) / len(ks25))
        k3 = abs(x["point"] - 100 * d) < 1e-9 and x["n"] == {"test_rest19": 180, "test_rest25": 180}
        rd = reading_b(x, 3)
        good = k3 and rd in want[name]
        ok &= good
        msgs.append(f"P-B stand-in {name}: point {x['point']:.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}], upper {x['ci90'][1]:.2f}, df {x['df']:.1f}: "
                    f"{rd} (wanted {' or '.join(want[name])}); K3 point = mean difference: {k3}")
        if name == "leak10":
            ok &= reading_b(x, 1) == "not tested"
    # each reading, applied to another scenario's values, must not give that scenario's reading
    ok &= reading_b({"ci90": [0, 3.0], "ci95": [-1, 4.0]}, 3) == "held" and reading_b({"ci90": [2, 9.0], "ci95": [1, 10.0]}, 3) == "failed"
    ok &= reading_b({"ci90": [-2, 7.0], "ci95": [-3, 8.0]}, 3) == "inconclusive" and reading_b({"ci90": [1, 4.0], "ci95": [0.5, 4.5]}, 3) == "held, some left"
    return ok, msgs


def c_scenarios(E, cands):
    """The P-C readings on stand-in score files with the real matches, clubs and rv37 known flags."""
    known = {t: known_flags(t) for t in COUNTED_C}
    ptrue = {t: {} for t in COUNTED_C}
    m19, m25 = season_matches(E, "2019-20"), season_matches(E, "2025-26")

    def fake(season, p_top1, focus_known=None, tag=None, seed=0):
        rng = random.Random(seed)
        names = [c for c, _ in cands[season]]
        sy = "19" if season == "2019-20" else "25"
        sc = {}
        for i, (fid, h, a) in enumerate(m19 if season == "2019-20" else m25):
            right = rng.random() < (p_top1 if focus_known is None else (focus_known if known[tag].get(fid) else 0.05))
            for side, truth in (("A", h), ("B", a)):
                r2 = right if side == "A" else (right and rng.random() < 0.95)
                pick = names.index(truth) if r2 else rng.choice([j for j in range(20) if names[j] != truth])
                club_p = [0.6 if j == pick else 0.4 / 19 for j in range(20)]
                lp = []
                for ci, (_, vs) in enumerate(cands[season]):
                    for v in vs:
                        lp.append(math.log(club_p[ci] * 0.8 / len(vs)))
                sc[f"{sy}{side}{i:03d}"] = lp
        return sc

    scen = {
        "anonymous (chance in both seasons)": ({t: (0.05, 0.05, None) for t in COUNTED_C}, COUNTED_C, "not tested"),
        "low identifiability (top-1 above chance, few pairs)": ({t: (0.08, 0.08, None) for t in COUNTED_C}, COUNTED_C, "held"),
        "re-identified and known (2019-20 known matches 60%)": ({t: (None, 0.12, 0.6) for t in COUNTED_C}, COUNTED_C, "failed"),
        "re-identified and known, 2025-26 at chance (fresh read 3, M1)": ({t: (None, 0.05, 0.6) for t in COUNTED_C}, COUNTED_C, "failed"),
        "noisy (pairs about 19% in both seasons)": ({t: (0.20, 0.20, None) for t in COUNTED_C}, COUNTED_C, "inconclusive"),
        "one counted model left (positive control or mass fails in two)": ({t: (0.12, 0.12, None) for t in COUNTED_C}, ("mn",), "not tested"),
    }
    ok, msgs, outs = True, [], {}
    for k, (spec, pool, want) in scen.items():
        per = {}
        for j, t in enumerate(COUNTED_C):
            p19, p25, fk = spec[t]
            per[t] = {"2019-20": c_model(E, cands, fake("2019-20", p19, fk, t, seed=11 + j), "2019-20"),
                      "2025-26": c_model(E, cands, fake("2025-26", p25, None, t, seed=31 + j), "2025-26")}
        r = part_c(E, cands, per, list(pool), known, ptrue)
        outs[k] = (per, pool, want)
        good = r["reading"] == want
        ok &= good
        R = r.get("R", {"point": float("nan"), "ci95": [float("nan")] * 2, "ci90": [float("nan")] * 2})
        msgs.append(f"P-C stand-in '{k}': R {R['point']:.2f} [{R['ci95'][0]:.2f}, {R['ci95'][1]:.2f}] upper {R['ci90'][1]:.2f}; "
                    f"2025-26 top-1 {r.get('sensitivity_top1_2025_26', {}).get('point', float('nan')):.1f}: {r['reading']} (wanted {want}): {'ok' if good else 'WRONG'}")
    # each scenario's expected reading, checked on another scenario's outputs, must fail (where the readings differ)
    keys = list(outs)
    for a in keys:
        for b in keys:
            if a != b and outs[a][2] != outs[b][2]:
                per, pool, _ = outs[b]
                if part_c(E, cands, per, list(pool), known, ptrue)["reading"] == outs[a][2]:
                    ok = False
                    msgs.append(f"cross-check failed: '{a}' reading on '{b}' outputs")
    return ok, msgs


def registered_on_standins(E, cands):
    """The registered analysis (registered()) end to end on stand-in outputs in a temporary folder (never under rerun/): Part B answers
    with a planted leftover of 0 on the counted matches, Part C score files with real matches and clubs. Checks that it runs, reads
    only md5-checked files, and gives readings of the registered kinds."""
    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="rv42_standin_"))
    E.standin_dir = str(tmp)
    rng = random.Random(7)
    bd = tmp / "b"
    bd.mkdir()

    def answers(test, rate):
        pf = (ROOT / "rerun" / "r7f2" / "prompts" / f"{test}.jsonl") if "known" in test else (P30 / f"{test}.jsonl")
        out = []
        for i, line in enumerate(open(pf)):
            m = json.loads(line)["metadata"]
            h, a = (int(v) for v in m["score"].split("-")) if rng.random() < rate else (rng.randrange(4), rng.randrange(4))
            lab = "home_win" if h > a else "away_win" if a > h else "draw"
            out.append({"sample_idx": i, "fixture_id": m["fixture_id"], "raw_output": f"Prediction: {lab}\nScore: {h}-{a}\nReasoning: stand-in."})
        return out

    names = []
    for s in (42, 43, 44):
        for tt in ("test_rest19_mask", "test_rest25_mask"):
            names.append((f"v1_s{s}__{tt}.json", answers(tt, 0.08)))
        for tt in ("test_known19_mask", "test_rest19_mask", "test_known25_mask", "test_rest25_mask"):
            names.append((f"v2_s{s}__{tt}.json", answers(tt, 0.08)))
    for n, rows in names:
        (bd / n).write_text(json.dumps(rows))
    (bd / "MD5SUMS_rv42").write_text("".join(f"{md5(bd / n)}  {n}\n" for n, _ in names))
    cd = tmp / "c"
    for stage, n_q in (("batch", None), ("pilot", 20)):
        for tag in C_TAGS:
            d = cd / stage / tag
            d.mkdir(parents=True)
            files = []
            for s in ("19", "25"):
                season = "2019-20" if s == "19" else "2025-26"
                m = season_matches(E, season)[: n_q] if n_q else season_matches(E, season)
                for w in ("A", "B"):
                    rows = []
                    for i, (fid, h, a) in enumerate(m):
                        truth = h if w == "A" else a
                        nm = [c for c, _ in cands[season]]
                        pick = nm.index(truth) if rng.random() < 0.15 else rng.randrange(20)
                        lp = [math.log((0.6 if ci == pick else 0.4 / 19) * 0.8 / len(vs)) for ci, (_, vs) in enumerate(cands[season]) for _ in vs]
                        rows.append({"qid": f"{s}{w}{i:03d}", "fixture_id": fid, "k": 300, "lp": lp})
                    files.append((f"{tag}__score_c_{s}_{w}_main.json", rows))
            if stage == "pilot":
                qs = [json.loads(x) for x in open(ROOT / "rerun" / "rv42" / "data" / "prompts_rv42" / "c" / "c_pc.jsonl")]
                nm = [c for c, _ in cands["2019-20"]]
                files.append((f"{tag}__score_c_pc.json", [{"qid": q["qid"], "fixture_id": q["fixture_id"], "k": 300,
                                                          "lp": [math.log((0.6 if ci == nm.index(q["truth"]) else 0.4 / 19) * 0.8 / len(vs))
                                                                 for ci, (_, vs) in enumerate(cands["2019-20"]) for _ in vs]} for q in qs]))
            for n, rows in files:
                (d / n).write_text(json.dumps(rows))
            (d / "MD5SUMS_rv42").write_text("".join(f"{md5(d / n)}  {n}\n" for n, _ in files))
    gates = {"b_adapters_ok": [42, 43, 44], "c_gates_ok": {t: True for t in C_TAGS}, "c_wording": {t: "main" for t in C_TAGS}}
    # the Llama links read the main design's hidden-names answers of knowing forecasters (Part A's data): the self-test checks only that
    # their loaders return five seeds x 380 matches, and computes no hit from them (fresh read 3)
    out = registered(E, cands, gates, bd, cd, llama_link=False)
    E.standin_dir = None
    shapes = {fc: [len(x) for x in E.join(E.known(fc, "known_real", "test_known19_mask", s5), E.rest(fc, "known_real", "test_rest19_mask", s5))]
              for fc, s5 in LINK_FC.values()}
    c19 = out["c"]["l31b"]["2019-20"]
    ok = (out["tests"]["B"]["verdict"] in ("held", "held, some left", "inconclusive", "failed") and out["b"]["v1_180"]["n"] == {"test_rest19": 180, "test_rest25": 180}
          and out["b"]["v1_380"]["n"] == {"test_all19": 380, "test_all25": 380} and "v2_380" in out["b"] and "v2_200" in out["b"]
          and "upper95_one_sided" in out["b"]["v2_380"] and "upper95_one_sided" in out["b"]["v2_200"]
          and abs(out["b"]["names_gain_200"]["point"] - 31.8333) < 1e-3 and out["b"]["named_200"]["point"] == 31.6
          and all(k in c19 for k in ("top1", "pair", "mean_p_true", "mean_p_pair", "mass", "top1_ci", "pair_ci", "top1_by_stage", "top1_by_club"))
          and len(c19["top1_by_club"]) == 20 and set(out["c"]["link"]) == {"mn"} and shapes == {"l3i": [380] * 5, "l31i": [380] * 5}
          and all(len(early_matches(s)) == 100 for s in ("2019-20", "2025-26"))
          and out["tests"]["C"]["verdict"] in ("held", "failed", "inconclusive", "not tested") and out["c"]["pooled"]["pool"] == list(COUNTED_C))
    return ok, (f"registered() on stand-ins: P-B {out['tests']['B']['verdict']} (180+180 point {out['b']['v1_180']['point']:.2f}, n {out['b']['v1_180']['n']}; "
                f"380+380 n {out['b']['v1_380']['n']}; version 2 380 and 200 computed; cost, practitioner, known split, parse computed); "
                f"P-C {out['tests']['C']['verdict']} (pool {out['c']['pooled']['pool']}, R {out['c']['pooled'].get('R', {}).get('point', float('nan')):.2f}); "
                f"per-model extras, cited 200 + 200 values and the Mistral-Nemo link computed; Llama link loaders give {shapes} runs x matches (no hit computed)")


def width(E):
    """Review M1: P-B's width from real names-shown answers of the four memory-free forecasters (rv30's other 180 and the main design's
    200): each forecaster in turn stands for Mistral-Nemo, the other three are the reference (weights 1/3). Names shown only."""
    from scipy import stats
    out = {}
    for label, t19, t25 in (("180+180 (counted)", "test_rest19", "test_rest25"), ("380+380", "test_all19", "test_all25"), ("200+200", "test_known19", "test_known25")):
        res = []
        for m in REFS:
            def runs(tag, t):
                if t.startswith("test_rest"):
                    return E.rest(tag, "known_real", t, SEEDS)
                if t.startswith("test_known"):
                    return E.known(tag, "known_real", t, SEEDS)
                k, r = t.replace("test_all", "test_known"), t.replace("test_all", "test_rest")
                return E.join(E.known(tag, "known_real", k, SEEDS), E.rest(tag, "known_real", r, SEEDS))
            others = [t for t in REFS if t != m]
            terms = [(1, m, t19, runs(m, t19)), (-1, m, t25, runs(m, t25))]
            for o in others:
                terms += [(-1 / 3, o, t19, runs(o, t19)), (1 / 3, o, t25, runs(o, t25))]
            x = E.club(terms)
            se = (x["ci95"][1] - x["ci95"][0]) / (2 * stats.t.ppf(0.975, x["df"]))
            off = x["ci90"][1] - x["point"]
            ph = {d: float(stats.t.cdf((MARGIN - off - d) / se, x["df"])) for d in (0, 1, 2)}
            res.append({"stand_in": m, "se": se, "df": x["df"], "bound_above_point": off, "p_held_if_leftover": ph, "se_club": x["se_club"], "se_seed": x["se_seed"]})
        out[label] = res
    return out


def shuffle_rate(run):
    """The exact mean hit rate of one run's answers over all permutations across its matches (A4's shuffles estimate this number)."""
    gs = [r["g"] for r in run.values()]
    gts = [r["gt"] for r in run.values()]
    from collections import Counter
    cg, ct = Counter(gs), Counter(gts)
    return sum(cg[x] * ct[x] for x in ct) / (len(gs) * len(gts))


def shifted(runs):
    """Each run's rows with g replaced so that a hit counts 1 - (its shuffled rate): returned as per-run constants for the point."""
    return [shuffle_rate(r) for r in runs]


def group_point(vals, known):
    """mean over known matches minus mean over the rest (descriptive point; vals {fixture: value})."""
    a = [v for k, v in vals.items() if known.get(k)]
    b = [v for k, v in vals.items() if not known.get(k)]
    return 100 * (sum(a) / len(a) - sum(b) / len(b)) if a and b else None


def registered(E, cands, gates, b_dir, c_dir, llama_link=True):
    """The registered analysis (after the batches). gates: {"b_adapters_ok": [seeds that passed the anchor and have both counted
    files], "c_gates_ok": {tag: true/false for every terminal gate}, "c_wording": {tag: "main"|"fb"}} written by the coordinator from
    the job logs; everything else is computed here from the copied outputs (each checked against its folder's MD5SUMS_rv42)."""
    out = {"status": "registered (notes/predictions_rv42_names_hidden.md); Part A is separate (rv42a_s.py, post hoc)", "b": {}, "c": {}, "tests": {}}
    hit = lambda r: float(E.r10_s.hit(r, "exact"))
    # ---------------- Part B ----------------
    bd = Path(b_dir or RES / "rv42_b" / "batch")
    seeds = tuple(sorted(int(s) for s in gates.get("b_adapters_ok", [])))
    B = out["b"]
    if len(seeds) >= 2:
        ref = {t: {tt: E.rest(t, "known_real", tt, SEEDS) for tt in ("test_rest19_mask", "test_rest25_mask")} for t in REFS}
        refk = {t: {tt: E.known(t, "known_real", tt, SEEDS) for tt in ("test_known19_mask", "test_known25_mask")} for t in REFS}
        mn = {tt: mn_runs(E, tt, seeds, bd) for tt in ("test_rest19_mask", "test_rest25_mask")}
        mnk = {tt: mn_runs(E, tt, seeds) for tt in ("test_known19_mask", "test_known25_mask")}
        j = lambda k, r: E.join(k, r)
        sets = {"v1_180": (mn["test_rest19_mask"], mn["test_rest25_mask"], {t: ref[t]["test_rest19_mask"] for t in REFS},
                           {t: ref[t]["test_rest25_mask"] for t in REFS}, "test_rest19_mask", "test_rest25_mask"),
                "v1_380": (j(mnk["test_known19_mask"], mn["test_rest19_mask"]), j(mnk["test_known25_mask"], mn["test_rest25_mask"]),
                           {t: j(refk[t]["test_known19_mask"], ref[t]["test_rest19_mask"]) for t in REFS},
                           {t: j(refk[t]["test_known25_mask"], ref[t]["test_rest25_mask"]) for t in REFS}, "test_all19_mask", "test_all25_mask"),
                "v1_200": (mnk["test_known19_mask"], mnk["test_known25_mask"], {t: refk[t]["test_known19_mask"] for t in REFS},
                           {t: refk[t]["test_known25_mask"] for t in REFS}, "test_known19_mask", "test_known25_mask")}
        for k, (a19, a25, r19, r25, t19, t25) in sets.items():
            x = E.club(lb_terms(a19, a25, r19, r25, t19, t25))
            x["upper95_one_sided"] = x["ci90"][1]
            x["per_seed"] = {}
            for i, s in enumerate(seeds):
                y = E.club(lb_terms([a19[i]], [a25[i]], r19, r25, t19, t25))
                x["per_seed"][s] = y["point"]
            x["label"] = "counted" if k == "v1_180" else "reported; includes the 200 + 200 answered and published in round rv28"
            x["equivalence_90_inside_5"] = -MARGIN < x["ci90"][0] and x["ci90"][1] < MARGIN
            x["over_corrects"] = x["ci95"][1] < -MARGIN
            # hits above each run's own shuffled answers (point; descriptive)
            sh = lambda runs: sum(shuffle_rate(r) for r in runs) / len(runs)
            x["above_shuffle_point"] = x["point"] - 100 * ((sh(a19) - sum(sh(r19[t]) for t in REFS) / 4) - (sh(a25) - sum(sh(r25[t]) for t in REFS) / 4))
            B[k] = x
        B["reading"] = reading_b(B["v1_180"], len(seeds))
        B["parse"] = {tt: 100 * sum(r["g"] is not None and r["t"] is not None for run in mn[tt] for r in run.values()) / sum(len(run) for run in mn[tt])
                      for tt in mn}
        B["share_of_named_inflation_upper"] = 100 * B["v1_180"]["upper95_one_sided"] / 31.6
        B["named_200"] = {"point": 31.6, "label": "cited: paper_v2/macros.tex rv22.mn.test_known19/25.known_real, 43.3 - 11.7 (names shown, 200 + 200)"}
        B["names_gain_200"] = {**{k: json.load(open(HERE / "rv28u_s.json"))["models"]["mn"][k] for k in ("point", "ci95")},
                               "label": "cited: round rv28 (analysis/rv28u_s.json, models.mn), published"}
        # version 2 (reported)
        v2 = {}
        for s in (42, 43, 44):
            fs = {tt: bd / f"v2_s{s}__{tt}.json" for tt in ("test_known19_mask", "test_rest19_mask", "test_known25_mask", "test_rest25_mask")}
            if all(f.exists() for f in fs.values()):
                v2[s] = {tt: {r["match"]: r for r in E.load_rows(f, (f"r7f2/prompts/{tt}.jsonl" if "known" in tt else str(P30 / f"{tt}.jsonl")), E.parse)}
                         for tt, f in fs.items()}
        if len(v2) >= 2:
            vs = sorted(v2)
            g = lambda tt: [v2[s][tt] for s in vs]
            x = E.club(lb_terms(j(g("test_known19_mask"), g("test_rest19_mask")), j(g("test_known25_mask"), g("test_rest25_mask")),
                                {t: j(refk[t]["test_known19_mask"], ref[t]["test_rest19_mask"]) for t in REFS},
                                {t: j(refk[t]["test_known25_mask"], ref[t]["test_rest25_mask"]) for t in REFS}, "test_all19_mask", "test_all25_mask"))
            x["upper95_one_sided"] = x["ci90"][1]
            B["v2_380"] = {**x, "note": "version 2 against the version-1 reference (a train-test mismatch in the reference)", "seeds": vs}
            q = ("q7i", "q14i", "q3")
            terms = [(1, "mn", "test_known19_mask", g("test_known19_mask")), (-1, "mn", "test_known25_mask", g("test_known25_mask"))]
            for t in q:
                terms += [(-1 / 3, t, "test_known19_mask", E.known(t, "knownmask_real", "test_known19_mask", SEEDS)),
                          (1 / 3, t, "test_known25_mask", E.known(t, "knownmask_real", "test_known25_mask", SEEDS))]
            B["v2_200"] = E.club(terms)
            B["v2_200"]["upper95_one_sided"] = B["v2_200"]["ci90"][1]
            B["v2_200"]["seeds"] = vs
        # cost after the cutoff (200 of 2025-26), the practitioner's number, the known split
        named25 = mn_runs(E, "test_known25", seeds)
        B["cost_25"] = {m: E.club([(1, "mn", "test_known25", named25), (-1, "mn", "test_known25_mask", mnk["test_known25_mask"])], m)
                        for m in ("exact", "result_first", "score_first")}
        for m, x in B["cost_25"].items():
            x["reading"] = ("no real cost" if -MARGIN < x["ci90"][0] and x["ci90"][1] < MARGIN else "costs" if x["ci95"][0] > 0 else "unclear")
        B["practitioner"] = E.club([(1, "h", "test_all19_mask", j(mnk["test_known19_mask"], mn["test_rest19_mask"])), (-1, "n", "test_known25", named25)])
        kn = known_flags("mn")
        all19 = j(mnk["test_known19_mask"], mn["test_rest19_mask"])
        refall = {t: j(refk[t]["test_known19_mask"], ref[t]["test_rest19_mask"]) for t in REFS}
        v = {k: sum(hit(r[k]) for r in all19) / len(all19) - sum(sum(hit(r[k]) for r in refall[t]) / len(refall[t]) for t in REFS) / 4 for k in all19[0]}
        B["known_split"] = {"point": group_point(v, kn), "n_known": sum(kn.get(k, False) for k in v), "n_rest": sum(not kn.get(k, False) for k in v),
                            "label": "descriptive"}
    out["tests"]["B"] = {"verdict": B.get("reading", "not tested"), "reason": None if len(seeds) >= 2 else f"{len(seeds)} adapter(s) passed"}
    # ---------------- Part C ----------------
    cd = Path(c_dir or RES / "rv42_c")
    per, pool, C = {}, [], out["c"]
    for tag in C_TAGS:
        word = gates.get("c_wording", {}).get(tag, "main")
        fs = {(s, w): cd / "batch" / tag / f"{tag}__score_c_{s}_{w}_{word}.json" for s in ("19", "25") for w in ("A", "B")}
        if not all(f.exists() for f in fs.values()):
            C[tag] = {"measured": False}
            continue
        for f in fs.values():
            need(own_md5(f) == md5(f), f"{f}: md5 differs from its MD5SUMS_rv42")
        sc = {}
        for f in fs.values():
            sc.update({r["qid"]: r["lp"] for r in json.load(open(f))})
        per[tag] = {"2019-20": c_model(E, cands, sc, "2019-20"), "2025-26": c_model(E, cands, sc, "2025-26")}
        pdir = cd / "pilot" / tag
        pc = json.load(open(pdir / f"{tag}__score_c_pc.json"))
        qs = {json.loads(x)["qid"]: json.loads(x) for x in open(ROOT / "rerun" / "rv42" / "data" / "prompts_rv42" / "c" / "c_pc.jsonl")}
        names = [c for c, _ in cands["2019-20"]]
        pc_acc = sum(names[max(range(20), key=norm(r["lp"], cands["2019-20"])[0].__getitem__)] == qs[r["qid"]]["truth"] for r in pc) / len(pc)
        masses = []
        for s in ("19", "25"):
            for w in ("A", "B"):
                rows = json.load(open(pdir / f"{tag}__score_c_{s}_{w}_{word}.json"))
                masses.append(sum(norm(r["lp"], cands["2019-20" if s == "19" else "2025-26"])[1] for r in rows) / len(rows))
        C[tag] = {"measured": True, "wording": word, "positive_control": pc_acc, "pilot_mass": masses,
                  "gates_ok": bool(gates.get("c_gates_ok", {}).get(tag, False))}
        if tag in COUNTED_C and pc_acc >= 0.5 and min(masses) >= 0.5 and C[tag]["gates_ok"]:
            pool.append(tag)
    known = {t: known_flags(t) for t in COUNTED_C}
    pm = json.load(open(HERE / "rv37_s.json"))["per_match"]
    ptrue = {t: {int(k): v["S"]["real"] for k, v in pm[t].items() if v["set"] in ("a19", "b19")} for t in COUNTED_C}
    res = part_c(E, cands, per, pool, known, ptrue)
    for tag, v in res.items():
        if tag in per:
            C[tag].update(v)
    C["pooled"] = {k: res[k] for k in ("pool", "R", "sensitivity_top1_2025_26", "soft", "pooled_gap_pair", "reading", "reason") if k in res}
    out["tests"]["C"] = {"verdict": res["reading"], "reason": res.get("reason")}
    # link (descriptive; the registered bridge of the base-model caveat): each counted model's forecasters' hidden-names exact hits on the
    # 2019-20 matches its own base model re-identifies, against the rest, minus the memory-free forecasters' same split (Mistral-Nemo:
    # version 1 from rv28 and this round; Llama-3-8B and Llama-3.1-8B: the main design's forecasters, five seeds, 200 + rv30's 180)
    C["link"] = {}
    refall = {t: E.join(E.known(t, "known_real", "test_known19_mask", SEEDS), E.rest(t, "known_real", "test_rest19_mask", SEEDS)) for t in REFS}
    for tag in COUNTED_C:
        if tag not in per or (tag == "mn" and len(seeds) < 2) or (tag != "mn" and not llama_link):
            continue
        pairs = {k: bool(v["a"] and v["b"]) for k, v in per[tag]["2019-20"].items()}
        if tag == "mn":
            all19 = E.join(mn_runs(E, "test_known19_mask", seeds), mn_runs(E, "test_rest19_mask", seeds, bd))
        else:
            fc, s5 = LINK_FC[tag]
            all19 = E.join(E.known(fc, "known_real", "test_known19_mask", s5), E.rest(fc, "known_real", "test_rest19_mask", s5))
        v = {k: sum(hit(r[k]) for r in all19) / len(all19) - sum(sum(hit(r[k]) for r in refall[t]) / len(refall[t]) for t in REFS) / 4 for k in all19[0]}
        C["link"][tag] = {"point": group_point(v, pairs), "n_reidentified": sum(pairs.get(k, False) for k in v), "n": len(v), "label": "descriptive"}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--width", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--b-dir", default=None)
    ap.add_argument("--c-dir", default=None)
    ap.add_argument("--gates", default=None)
    a = ap.parse_args()
    E = setup(a.repo)
    cands = json.load(open(ROOT / "rerun" / "rv42" / "data" / "prompts_rv42" / "c" / "candidates.json"))
    if a.self_test:
        results = []
        for f in (k1, k2):
            ok, msg = f(E)
            results.append(ok)
            print(("PASS " if ok else "FAIL ") + msg)
        ok, msgs = k3_and_b_scenarios(E)
        results.append(ok)
        print("\n".join(msgs))
        ok, msgs = c_scenarios(E, cands)
        results.append(ok)
        print("\n".join(msgs))
        ok, msg = registered_on_standins(E, cands)
        results.append(ok)
        print(("PASS " if ok else "FAIL ") + msg)
        kn = known_flags("mn")
        ok = sum(kn.values()) == 127 and len(kn) == 380
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} rv37 known flags: Mistral-Nemo knows {sum(kn.values())} of {len(kn)} 2019-20 matches by score (registered 127 of 380)")
        print(f"files read: {len(E.read)}, each checked against a restore manifest")
        print("RV42 ANALYSIS SELF-TEST " + ("PASSES" if all(results) else "FAILS"))
        sys.exit(0 if all(results) else 1)
    if a.width:
        w = width(E)
        for k, v in w.items():
            for r in v:
                print(f"{k} stand-in {r['stand_in']}: SE {r['se']:.2f}, df {r['df']:.1f}, one-sided bound {r['bound_above_point']:.2f} above the point; "
                      f"P(held) if leftover 0/+1/+2: {r['p_held_if_leftover'][0]:.2f}/{r['p_held_if_leftover'][1]:.2f}/{r['p_held_if_leftover'][2]:.2f}")
        print(json.dumps(w))
        return
    need(a.json is not None and a.gates, "the registered analysis needs --json and --gates")
    out = registered(E, cands, json.load(open(a.gates)), a.b_dir, a.c_dir)
    tmp = str(a.json) + ".part"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, default=float)
    Path(tmp).replace(a.json)
    print(f"wrote {a.json}: P-B {out['tests']['B']}, P-C {out['tests']['C']}")


if __name__ == "__main__":
    main()
