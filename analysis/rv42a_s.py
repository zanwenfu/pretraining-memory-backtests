"""Round rv42, Part A (notes/predictions_rv42_names_hidden.md, "Part A: one-page plan"). POST HOC (AFTER THE FACT): the point values of
Part A's main measure were seen before the registration was written, and its main measure (leftover inflation) equals the named
inflation minus the names gain, so it is the paper's own detection measure read the other way. Part A is not a test; Part B is.
Written after the registration's time stamp (Wed Dec 9, 2026, 12:41:46 AM ET; md5 65c1c36b6c3e5301961e6981646a0de5) from the plan
alone. CPU, laptop, seconds:

    nice -n 10 python3 -I -B analysis/rv42a_s.py --repo ~/IdeaProject/clean-repos/football-llm-scaling --json analysis/rv42a_s.json

Inputs: only the one-start answer files restored into rerun/restore_dec7/, read through analysis/rv42_s.py's setup() (pinned; its
loaders are the copies of analysis/permatch_dec7.py's closures, checked there by K1), which refuses any path outside that folder and
checks every file's md5 against a restore manifest; RESTORE_MANIFEST_rv42a.tsv (the planted rounds' answers, streamed from Drive after
the stamp) is added to that manifest here. Known status: analysis/rv37_s.json (per_match, S real P(true) >= 0.5; all 380 of 2019-20;
Llama-3-8B, Llama-3.1-8B, Mistral-7B) and r13_s.p_true_19 (the flags permatch_dec7.py uses; the 200; Gemma-2-9B, Gemma-3-12B, the 70B).

Statistics: the paper's club-aware 95% t interval (r18_s.spec and t_based: the dyadic club-robust variance plus a seed term per
forecaster label, Satterthwaite degrees of freedom); group differences centred on their own group's per-seed mean (permatch_dec7's
group_diff, centered=True, copied below). One-sided 95% upper bound = the upper end of the two-sided 90% interval. Margin +-5 points.
Readings are applied in the order the plan writes them (the first that applies); where two could apply, the other is reported too.

Known-answer checks (run first; any failure prints, writes nothing, exits 1):
  KA1 the version 1 and version 2 cells of the registration's table (and the result lines where printed) recomputed to one decimal
      equal paper_v2/macros.tex (h1.*, h3.* for the 70B, rv9.olmo.* for OLMo-2-7B; kr = version 1, kmr = version 2)
  KA2 permatch_dec7's K4: the names gain on the 200 equals analysis/rv11_s.json plu10 (point, ci95, p), ten forecasters
  KA3 permatch_dec7's K11 (centring) through the copy of group_diff below: a constant and a step contrast give their exact value with a
      zero-width interval centred, and a non-zero width uncentred
  KA4 A1's point equals the named inflation minus the names gain on the same matches (each side computed separately), to 1e-9
  KA5 rv14p_s.json's "planted" record reproduced with the old weighting (rv29p_s.planted_arm on the restored rv14 planted arm), 1e-9
  added (not in the plan; stated as additions): KA6 rv31_s.json's "P" and "P_minus_S" records reproduced the same way from the restored
      rv31 files; KA7 the 200-match known shares of g2i, g3i and the 70B equal r12_s.json (permatch_dec7's K8); KA8 every answer file
      read has its manifest md5 (the guard raises otherwise; the count is reported).

A1  leftover inflation: per knowing forecaster, (hidden 2019-20 minus hidden 2025-26) minus the same for the memory-free forecasters
    pooled with equal weight. v1_380 (version 1, all 380 + 380; main), v1_200 (the first 200 + 200), v2_200 (version 2, 200 + 200,
    reference the three Qwen forecasters' version 2). Rule: "removed" if the one-sided 95% upper bound is below +5; "some left" if the
    95% interval lies above zero; "unclear" otherwise. Main reading: pool5 (the five small knowing forecasters, equal weights), v1_380.
A2  the price: on 2025-26, named minus hidden accuracy (version 1), exact (ex), stated result (rf), result implied by the score (sf),
    per forecaster and pool5, on all 380 (main) and on the 200. Rule: "no real cost" if the 90% interval lies inside +-5; "costs" if the
    95% interval lies above zero; "unclear" otherwise.
A3  the practitioner's number: hidden-names backtest on 2019-20 minus the named forecaster's 2025-26 accuracy (hidden_gap), beside the
    named backtest's gap (named_gap), version 1, 380 + 380 (main) and 200 + 200.
A4  leftover memory, match by match (descriptive): hidden-names hits on known matches minus the rest, minus the same split in the
    memory-free forecasters; and on each run's hits above its own shuffled answers (answers permuted across matches within the season,
    1,000 shuffles, seed 42): the same split and the A1 leftover inflation.
A5  the planted-memory test: per planted round with names-hidden forecaster answers (rv14: planted against never-planted Qwen2.5-7B;
    rv31: planted P against the sham S; rv29 has none: its gate stopped the round and no arm ran), paired by seed (one label): the gain
    on the planted half (planted minus reference, 2019-20) and on the unplanted half, names shown and hidden, and the planted-minus-
    unplanted contrast (centred; the old weighting beside it). Rule on the hidden contrast: "hiding names let planted memory through" if
    its 95% interval lies above zero; "bounded below +5" if its one-sided 95% upper bound is below +5; otherwise "too small to tell".
A6  the smallest before-minus-after difference that 50, 100, 200 and 380 after-cutoff matches detect with power 0.8 (one-sided 5%),
    named forecasters: (z_0.95 + z_0.80) x sqrt(se_2019-20^2 + se_2025-26^2 x 380 / n), each se the club-aware se of one season's level
    on the 380 matches (descriptive).
The JSON holds aggregates only. Label everywhere: "post hoc (after the fact)".
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
RES = (ROOT / "rerun" / "restore_dec7").resolve()
PA = RES / "rv42_partA"
LABEL = "post hoc (after the fact)"
MARGIN = 5.0
KNOW6 = ("l3i", "l31i", "g2i", "g3i", "mi", "l70i")
POOL5 = ("l3i", "l31i", "g2i", "g3i", "mi")
POOL4 = ("l3i", "l31i", "g2i", "g3i")
MF = ("q7i", "q14i", "q3", "o7i")
V2REF = ("q7i", "q14i", "q3")
TEN = KNOW6 + MF
BASE37 = {"l3i": "l3b", "l31i": "l31b", "mi": "mi"}
T19, M19, T25, M25 = "test_known19", "test_known19_mask", "test_known25", "test_known25_mask"
A19, AM19, A25, AM25 = "test_all19", "test_all19_mask", "test_all25", "test_all25_mask"
R19, RM19, R25, RM25 = "test_rest19", "test_rest19_mask", "test_rest25", "test_rest25_mask"
METRICS = (("exact", "ex"), ("result_first", "rf"), ("score_first", "sf"))
PINS = {  # registration, "Code and data" (and the stamp record)
    "notes/predictions_rv42_names_hidden.md": "65c1c36b6c3e5301961e6981646a0de5",
    "analysis/rv42_s.py": "1dfcfebe831c4d4387951765d9ddb738",
    "analysis/permatch_dec7.py": "ee344ca83bfc8ac249d12187b80448a9",
    "analysis/r18_s.py": "ecada3de70f59962c526e043b8f8d57a",
    "analysis/rv14p_s.py": "3e5c9fff941c54c0a1665e61a5047c0f",
    "analysis/rv29p_s.py": "c32b7eabde51883a4d7d14b2f7ab621d",
    "analysis/rv31_s.py": "779cbec99029a3966ee9998dea02e0d9",
    "analysis/rv37_s.json": "4c141b3ad3bbe965b69021f54e2279cd",
    "analysis/permatch_dec7.json": "c56f9c5558e5dc8bf5e15e9ffcff298e",
    "rerun/restore_dec7/RESTORE_MANIFEST.tsv": "78030625c3a9d257083429c55720cb28",
    "rerun/restore_dec7/RESTORE_MANIFEST_rv42a.tsv": "9d0f5651cba6405945bee35b58eca1cb",
}
FAILS = []


class Refused(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise Refused(msg)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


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


def walk(a, b, path, bad, tol=1e-9):
    """rv29p_s's --known-answer comparison: every value of the reference b must equal a's."""
    if isinstance(b, dict):
        for k in b:
            walk(a.get(k) if isinstance(a, dict) else None, b[k], f"{path}.{k}", bad, tol)
    elif isinstance(b, list):
        if not isinstance(a, list) or len(a) != len(b) or any(abs(x - y) > tol for x, y in zip(a, b)):
            bad.append((path, a, b))
    elif isinstance(b, (bool, str)):
        if a != b:
            bad.append((path, a, b))
    elif isinstance(b, (int, float)):
        if a is None or abs(a - b) > tol:
            bad.append((path, a, b))


def read_macros(path):
    out = {}
    pat = re.compile(r"^\\expandafter\\def\\csname nv@(.+?)\\endcsname\{(.*)\}$")
    for line in open(path, encoding="utf-8"):
        m = pat.match(line.rstrip("\n"))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def slimx(x):
    out = {k: x[k] for k in ("point", "ci90", "ci95", "p", "df", "se", "se_club", "se_seed", "n", "n_A_B") if k in x}
    if "ci90" in x:
        out["upper95_one_sided"] = x["ci90"][1]
    return out


def reading_a1(x):
    up, lo = x["ci90"][1], x["ci95"][0]
    r = "removed" if up < MARGIN else "some left" if lo > 0 else "unclear"
    return r, {"upper95_one_sided_below_5": up < MARGIN, "ci95_above_zero": lo > 0}


def reading_a2(x):
    lo90, hi90, lo95 = x["ci90"][0], x["ci90"][1], x["ci95"][0]
    r = "no real cost" if (-MARGIN < lo90 and hi90 < MARGIN) else "costs" if lo95 > 0 else "unclear"
    return r, {"ci90_inside_5": -MARGIN < lo90 and hi90 < MARGIN, "ci95_above_zero": lo95 > 0}


def reading_a5(x):
    lo, up = x["ci95"][0], x["ci90"][1]
    r = "hiding names let planted memory through" if lo > 0 else "bounded below +5" if up < MARGIN else "too small to tell"
    return r, {"ci95_above_zero": lo > 0, "upper95_one_sided_below_5": up < MARGIN}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--json", type=Path, required=True)
    args = ap.parse_args()
    need(args.json.resolve() == (HERE / "rv42a_s.json").resolve(), "the plan: this script writes analysis/rv42a_s.json and nothing else")
    need(not args.json.exists(), f"{args.json} exists; never overwritten")
    for rel, m in PINS.items():
        need(md5(ROOT / rel) == m, f"{rel} is not the registered file (md5 {m})")

    import rv42_s
    E = rv42_s.setup(args.repo)
    n_before = len(E.manifest)
    for line in open(RES / "RESTORE_MANIFEST_rv42a.tsv"):
        x = line.rstrip("\n").split("\t")
        if x[0] == "restored":
            need(x[1].startswith("rv42_partA/") and len(x[3]) == 32, f"manifest row {x}")
            E.manifest[x[1]] = x[3]  # the guard's own dict: these files are now md5-checked like every other restored file
    need(len(E.manifest) == n_before + 36, "RESTORE_MANIFEST_rv42a.tsv must add 36 rows")
    np, r10_s, r18_s, r13_s, rv11_s = E.np, E.r10_s, E.r18_s, E.r13_s, E.rv11_s
    import r12_s
    import r14_s
    import rv12_s
    import rv14p_s
    import rv29p_s
    rv29p_s.load_rows = rv14p_s.load_rows = E.load_rows  # every planted-round read goes through the guard too
    club, M = E.club, read_macros(ROOT / "paper_v2" / "macros.tex")
    keys_of = r14_s.keys_of

    def group_diff(terms, A, metric="exact", f=None, centered=True):
        """Copy of permatch_dec7.main's group_diff (lines 234-275): mean(A) - mean(B) of the contrast, club-aware, centred."""
        by = defaultdict(list)
        for _, _, t, rs in terms:
            by[r18_s.base(t)].extend(rs)
        keys = {b: keys_of(v) for b, v in by.items()}
        W, INA, info, nA = {}, {}, {}, {}
        for b, ks in keys.items():
            ina = np.array([k in A for k in ks])
            na, nb = int(ina.sum()), int((~ina).sum())
            need(na and nb, f"group_diff: {b} has {na} and {nb} matches")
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
            X = np.array([[hx(r[k]) for k in keys[b]] for r in rs], dtype=float)
            w, ina = W[b], INA[b]
            V = X * w
            if centered:
                mu = np.where(ina, X[:, ina].mean(1, keepdims=True), X[:, ~ina].mean(1, keepdims=True))
                V = w * (X - mu) + V.mean(1, keepdims=True)
            S.append((c, lab, b, V))
        point = sum(c * m.mean() for c, _, _, m in S)
        x = r18_s.t_based(S, info, point)
        return {"point": 100 * float(point), "ci95": x["ci95"], "ci90": x["ci90"], "p": x["p"], "df": x["df"], "se": x.get("se"),
                "se_club": x["se_club"], "se_seed": x["se_seed"], "n_A_B": nA}

    # ---------------------------------------------------------------------------------------------------------------- loading
    pl = {t: rv11_s.pl_runs(t) for t in TEN}
    R200 = {t: pl[t][0] for t in TEN}
    SEEDS = {t: tuple(pl[t][1]) for t in TEN}
    R380 = {}
    for t in TEN:
        R380[t] = {}
        for t380, k, r in ((A19, T19, R19), (AM19, M19, RM19), (A25, T25, R25), (AM25, M25, RM25)):
            a, b = E.known(t, "known_real", k, SEEDS[t]), E.rest(t, "known_real", r, SEEDS[t])
            need(bool(a) and bool(b), f"{t} {t380}: missing runs")
            R380[t][t380] = E.join(a, b)
            need(all(len(run) == 380 for run in R380[t][t380]), f"{t} {t380}: not 380 matches in every run")
    V2 = {}
    for t in POOL5 + V2REF:
        V2[t] = {x: r13_s.arm(t, "knownmask_real", x, (42, 43, 44)) for x in (T19, M19, T25, M25)}
        need(all(V2[t][x] and all(len(run) == 200 for run in V2[t][x]) for x in V2[t]), f"{t}: version 2 runs incomplete")
    for t in TEN:
        for x in (T19, M19, T25, M25):
            need(all(len(run) == 200 for run in R200[t][x]), f"{t} {x}: not 200 matches in every run")
    planted, unplanted = rv14p_s.split()

    def load_planted(d):
        return {x: [{r["match"]: r for r in E.load_rows(d / f"known_real_s{s}__{x}.json", f"{r10_s.P7}/{x}.jsonl", E.parse)} for s in (42, 43, 44)]
                for x in (T19, M19, T25, M25)}

    rv14 = load_planted(PA / "rv14" / "results" / "q7p")
    never, s_never = rv11_s.pl_runs("q7i")
    need(tuple(s_never) == (42, 43, 44), f"never-planted seeds {s_never}")
    P31, S31 = load_planted(PA / "rv31" / "results" / "q7p"), load_planted(PA / "rv31" / "results" / "q7s")

    out = {"label": LABEL, "status": "POST HOC (after the fact): Part A of round rv42; its point values were seen before the registration; "
                                      "it adds intervals, a known-answer test and a precision table; it is not a test of the remedy",
           "registration": {"file": "notes/predictions_rv42_names_hidden.md", "md5": PINS["notes/predictions_rv42_names_hidden.md"],
                            "stamped": "Wed Dec 9, 2026, 12:41:46 AM ET"},
           "code_md5": md5(__file__), "definitions": __doc__, "seeds": {t: list(SEEDS[t]) for t in TEN}, "known_answer": {}}
    KA = out["known_answer"]

    def level(rs, metric="exact"):
        return 100 * sum(r10_s.hit(x, metric) for run in rs for x in run.values()) / sum(len(run) for run in rs)

    def mkey(tag, tk, cell, mk):
        return f"h3.{tk}.{cell}.{mk}" if tag == "l70i" else f"rv9.olmo.{tk}.{cell}.{mk}" if tag == "o7i" else f"h1.{tag}.{tk}.{cell}.{mk}"

    # ---------------------------------------------------------------------------------------------------------- known answers
    ka1, cells = [], {}
    for tag in TEN:
        for test, tk in ((T19, "k19"), (M19, "k19m"), (T25, "k25"), (M25, "k25m")):
            for metric, mk in METRICS:
                key = mkey(tag, tk, "kr", mk)
                v = level(R200[tag][test], metric)
                cells[key] = v
                if key in M:
                    ka1.append(check("KA1", f"{v:.1f}" == M[key], f"{key} {v:.3f} vs {M[key]}"))
                elif mk == "ex":
                    ka1.append(check("KA1", False, f"{key} missing in macros.tex"))
    for tag in POOL5 + V2REF:
        for test, tk in ((M19, "k19m"), (M25, "k25m")):
            for metric, mk in METRICS:
                key = f"h1.{tag}.{tk}.kmr.{mk}"
                v = level(V2[tag][test], metric)
                cells[key] = v
                if key in M:
                    ka1.append(check("KA1", f"{v:.1f}" == M[key], f"{key} {v:.3f} vs {M[key]}"))
                elif mk == "ex":
                    ka1.append(check("KA1", False, f"{key} missing in macros.tex"))
    KA["KA1_cells"] = {"compared": len(ka1), "equal": sum(ka1)}
    print("KA1 cells vs macros.tex:", KA["KA1_cells"], flush=True)

    J11 = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"]
    ka2 = {}
    for tag in TEN:
        x = club(r18_s.unlock_terms("u", R200[tag]))
        ref = J11[tag]
        ka2[tag] = close(x["point"], ref["unlock"], 1e-6) and close(x["ci95"], ref["ci95"], 1e-6) and close(x["p"], ref["p"], 1e-6)
        check("KA2", ka2[tag], f"{tag} {x['point']} vs {ref['unlock']}")
    KA["KA2_names_gain_200"] = ka2
    print("KA2 names gain on the 200 vs rv11_s.json:", all(ka2.values()), flush=True)

    ka3 = {}
    ids = sorted(R200["l3i"][T19][0])
    one = [{k: {"g": (1, 1), "gt": (1, 1)} for k in ids}]
    step = [{k: {"g": (1, 1), "gt": (1, 1) if k in set(planted) else (0, 0)} for k in ids}]
    for name, rs, want in (("constant", one, 0.0), ("step", step, 100.0)):
        gc = group_diff([(1, "x", T19, rs)], set(planted))
        gu = group_diff([(1, "x", T19, rs)], set(planted), centered=False)
        ka3[name] = {"want": want, "centred": [gc["point"], gc["ci95"]], "uncentred": [gu["point"], gu["ci95"]]}
        check("KA3", close(gc["point"], want, 1e-9) and close(gc["ci95"], [want, want], 1e-9), f"{name} centred {gc}")
        check("KA3", gu["ci95"][1] - gu["ci95"][0] > 1.0, f"{name} uncentred width {gu['ci95']}")
    KA["KA3_centring"] = ka3
    print("KA3 centring:", {k: (round(v["centred"][0], 6), [round(x, 6) for x in v["centred"][1]]) for k, v in ka3.items()}, flush=True)

    def a1_terms(R, ks, refs, t19, t25):
        terms = []
        for k in ks:
            terms += [(1 / len(ks), k, t19, R[k][t19]), (-1 / len(ks), k, t25, R[k][t25])]
        for m in refs:
            terms += [(-1 / len(refs), m, t19, R[m][t19]), (1 / len(refs), m, t25, R[m][t25])]
        return terms

    ka4 = {}
    for part, R, (s19, h19, s25, h25) in (("v1_200", R200, (T19, M19, T25, M25)), ("v1_380", R380, (A19, AM19, A25, AM25))):
        def named_minus_gain(tag):
            named = club([(1, tag, s19, R[tag][s19]), (-1, tag, s25, R[tag][s25])])["point"]
            gain = club([(1, tag, s19, R[tag][s19]), (-1, tag, h19, R[tag][h19]), (-1, tag, s25, R[tag][s25]), (1, tag, h25, R[tag][h25])])["point"]
            return named - gain
        ref_side = sum(named_minus_gain(m) for m in MF) / len(MF)
        for tag in KNOW6:
            lhs = club(a1_terms(R, (tag,), MF, h19, h25))["point"]
            rhs = named_minus_gain(tag) - ref_side
            ka4[f"{part}.{tag}"] = [lhs, rhs]
            check("KA4", abs(lhs - rhs) <= 1e-9, f"{part} {tag} {lhs} vs {rhs}")
    KA["KA4_a1_equals_named_minus_gain"] = {k: {"a1_point": v[0], "named_inflation_minus_names_gain": v[1]} for k, v in ka4.items()}
    print("KA4 A1 point = named inflation - names gain (1e-9):", all(abs(a - b) <= 1e-9 for a, b in ka4.values()), flush=True)

    bad = []
    got14 = json.loads(json.dumps(rv29p_s.planted_arm(rv14, planted, unplanted), default=float))
    walk(got14, json.load(open(HERE / "rv14p_s.json"))["planted"], "planted", bad)
    check("KA5", not bad, f"rv14p_s.json planted record: {bad[:5]}")
    KA["KA5_rv14p_planted_record"] = {"equal": not bad, "planted_half": [got14["planted"]["point"], got14["planted"]["ci95"]],
                                      "rv14p_s.json md5": md5(HERE / "rv14p_s.json")}
    print("KA5 rv14p_s.json planted record reproduced (old weighting):", not bad, flush=True)

    bad = []
    J31 = json.load(open(HERE / "rv31_s.json"))
    gotP = json.loads(json.dumps(rv29p_s.planted_arm(P31, planted, unplanted), default=float))
    walk(gotP, J31["P"], "P", bad)
    pms = {}
    for name, keys in (("planted", set(planted)), ("unplanted", set(unplanted))):
        h = lambda r, k=keys: dict(r, **{T19: rv12_s.sub(r[T19], k), M19: rv12_s.sub(r[M19], k)})
        pms[name] = rv12_s.slim(rv11_s.club_t(r18_s.unlock_terms("p", h(P31)) + r18_s.unlock_terms("s", h(S31), -1)))
    walk(json.loads(json.dumps(pms, default=float)), J31["P_minus_S"], "P_minus_S", bad)
    check("KA6", not bad, f"rv31_s.json: {bad[:5]}")
    KA["KA6_rv31_records (added)"] = {"equal": not bad, "rv31_s.json md5": md5(HERE / "rv31_s.json")}
    print("KA6 rv31_s.json P and P_minus_S reproduced (added check):", not bad, flush=True)

    og = json.load(open(HERE / "r12_s.json"))["ogrid"]
    KN = json.load(open(HERE / "r12_s.json"))["grid_real"]["knowledge"]
    known = {}
    for tag in ("g2i", "g3i", "l70i"):
        p = r13_s.p_true_19(tag, og)
        known[tag] = {k for k, x in p.items() if x >= 0.5}
        need(len(p) == 200, f"{tag}: {len(p)} probe values")
        refk = f"r8h3 {tag} test_known19" if tag == "l70i" else f"r8h1 {tag} test_known19"
        if refk in KN:
            check("KA7", close(100 * len(known[tag]) / len(p), 100 * KN[refk]["share_p50"], 1e-9), f"{tag} known share")
    pm37 = json.load(open(HERE / "rv37_s.json"))["per_match"]
    for tag, b in BASE37.items():
        known[tag] = {int(k) for k, v in pm37[b].items() if v["set"] in ("a19", "b19") and v["S"]["real"] >= 0.5}
        need(sum(1 for v in pm37[b].values() if v["set"] in ("a19", "b19")) == 380, f"{b}: not 380 flags")
    KA["KA7_known_shares (added)"] = {t: len(known[t]) for t in known}
    print("KA7 known counts (g2i, g3i, l70i on the 200; l3i, l31i, mi on the 380):", KA["KA7_known_shares (added)"], flush=True)

    KA["all_pass"] = not FAILS
    KA["failures"] = FAILS
    if FAILS:
        print("KNOWN-ANSWER FAILURES (nothing written):")
        for f_ in FAILS[:50]:
            print("  ", f_)
        sys.exit(1)
    print("All known-answer checks pass; computing Part A.", flush=True)

    # --------------------------------------------------------------------------------------------------------------------- A1
    A1 = out["a1"] = {"main": "pool5.v1_380", "rule": "removed if the one-sided 95% upper bound < +5; some left if the 95% interval "
                      "lies above 0; unclear otherwise (first that applies; both flags reported)", "label": LABEL}
    groups = {**{t: (t,) for t in KNOW6}, "pool5": POOL5, "pool4_no_mi": POOL4}
    for g, ks in groups.items():
        e = A1[g] = {}
        for part, R, refs, h19, h25 in (("v1_380", R380, MF, AM19, AM25), ("v1_200", R200, MF, M19, M25), ("v2_200", V2, V2REF, M19, M25)):
            if part == "v2_200" and any(k not in V2 for k in ks):
                continue
            x = club(a1_terms(R, ks, refs, h19, h25))
            e[part] = slimx(x)
            e[part]["reading"], e[part]["flags"] = reading_a1(x)
            e[part]["reference"] = list(refs)
    print("A1 pool5 v1_380:", {k: (round(v, 2) if isinstance(v, float) else v) for k, v in A1["pool5"]["v1_380"].items() if k in ("point", "upper95_one_sided", "reading")}, flush=True)

    # --------------------------------------------------------------------------------------------------------------------- A2
    A2 = out["a2"] = {"rule": "no real cost if the 90% interval lies inside +-5; costs if the 95% interval lies above 0; unclear "
                      "otherwise", "what": "2025-26, named minus hidden accuracy, version 1; main: all 380 matches; n200: the 200",
                      "label": LABEL}
    for g, ks in {**{t: (t,) for t in TEN}, "pool5": POOL5}.items():
        e = A2[g] = {}
        for metric, mk in METRICS:
            for sub_, R, s25, h25 in (("", R380, A25, AM25), ("n200", R200, T25, M25)):
                terms = []
                for k in ks:
                    terms += [(1 / len(ks), k, s25, R[k][s25]), (-1 / len(ks), k, h25, R[k][h25])]
                x = club(terms, metric)
                d = slimx(x)
                d["reading"], d["flags"] = reading_a2(x)
                if sub_:
                    e.setdefault("n200", {})[mk] = d
                else:
                    e[mk] = d

    # --------------------------------------------------------------------------------------------------------------------- A3
    A3 = out["a3"] = {"what": "hidden_gap = hidden-names 2019-20 minus named 2025-26; named_gap = named 2019-20 minus named 2025-26; "
                      "version 1, exact score; main: 380 + 380; n200: 200 + 200", "label": LABEL}
    for g, ks in {**{t: (t,) for t in TEN}, "pool5": POOL5}.items():
        e = A3[g] = {}
        for sub_, R, s19, h19, s25 in (("", R380, A19, AM19, A25), ("n200", R200, T19, M19, T25)):
            d = {}
            for name, first in (("hidden_gap", h19), ("named_gap", s19)):
                terms = []
                for k in ks:
                    terms += [(1 / len(ks), k, first, R[k][first]), (-1 / len(ks), k, s25, R[k][s25])]
                d[name] = slimx(club(terms))
            if sub_:
                e["n200"] = d
            else:
                e.update(d)

    # --------------------------------------------------------------------------------------------------------------------- A4
    def above_shuffle(rs):
        out_ = []
        for run in rs:
            ks = sorted(run)
            code, G, Tt = {}, [], []
            for k in ks:
                g, gt = run[k]["g"], run[k]["gt"]
                Tt.append(code.setdefault(tuple(gt), len(code)))
                G.append(code.setdefault(tuple(g), len(code)) if g is not None else -1)
            G, Tt = np.array(G), np.array(Tt)
            rng = np.random.default_rng(42)
            perms = np.array([rng.permutation(len(ks)) for _ in range(1000)])
            sh = (G[perms] == Tt[None, :]).mean(0)
            hit = (G == Tt).astype(float)
            out_.append({k: {"v": float(hit[i] - sh[i])} for i, k in enumerate(ks)})
        return out_

    ADJ = {t: {x: above_shuffle(R380[t][x]) for x in (AM19, AM25)} for t in TEN}
    ADJ200 = {t: {x: above_shuffle(R200[t][x]) for x in (M19,)} for t in TEN}
    fv = lambda r: r["v"]
    A4 = out["a4"] = {"what": "hidden-names hits on matches the base model knows (P(true) >= 0.5) minus hits on the rest, minus the same "
                      "split in the memory-free forecasters (pooled, equal weights); above_shuffle: the same on each run's hits minus its "
                      "own shuffled hits (1,000 within-season shuffles, seed 42), and the A1 leftover inflation on those values; "
                      "descriptive", "label": LABEL}
    for tag in KNOW6:
        full = tag in BASE37
        x19 = AM19 if full else M19
        R = R380 if full else R200
        AD = ADJ if full else ADJ200
        ks_ = sorted(R[tag][x19][0])
        kn = known[tag] & set(ks_)
        need(len(kn) == len(known[tag]) and 0 < len(kn) < len(ks_), f"{tag}: known ids do not match the answer keys")
        terms = [(1, tag, x19, R[tag][x19])] + [(-1 / len(MF), m, x19, R[m][x19]) for m in MF]
        aterms = [(1, tag, x19, AD[tag][x19])] + [(-1 / len(MF), m, x19, AD[m][x19]) for m in MF]
        e = A4[tag] = {"matches": "380 (rv37 flags)" if full else "200 (r13_s.p_true_19 flags)", "n_known": len(kn), "n_rest": len(ks_) - len(kn)}
        e["known_minus_rest"] = slimx(group_diff(terms, kn))
        e["known_minus_rest_forecaster_only"] = slimx(group_diff(terms[:1], kn))
        e["above_shuffle"] = {"known_minus_rest": slimx(group_diff(aterms, kn, f=fv))}
        lt = [(1, tag, AM19, [{k: v["v"] for k, v in run.items()} for run in ADJ[tag][AM19]]),
              (-1, tag, AM25, [{k: v["v"] for k, v in run.items()} for run in ADJ[tag][AM25]])]
        for m in MF:
            lt += [(-1 / len(MF), m, AM19, [{k: v["v"] for k, v in run.items()} for run in ADJ[m][AM19]]),
                   (1 / len(MF), m, AM25, [{k: v["v"] for k, v in run.items()} for run in ADJ[m][AM25]])]
        e["above_shuffle"]["leftover_inflation_v1_380"] = slimx(rv12_s.club_v(lt))
    lt = []
    for k in POOL5:
        lt += [(1 / 5, k, AM19, [{q: v["v"] for q, v in run.items()} for run in ADJ[k][AM19]]),
               (-1 / 5, k, AM25, [{q: v["v"] for q, v in run.items()} for run in ADJ[k][AM25]])]
    for m in MF:
        lt += [(-1 / len(MF), m, AM19, [{q: v["v"] for q, v in run.items()} for run in ADJ[m][AM19]]),
               (1 / len(MF), m, AM25, [{q: v["v"] for q, v in run.items()} for run in ADJ[m][AM25]])]
    A4["pool5"] = {"above_shuffle": {"leftover_inflation_v1_380": slimx(rv12_s.club_v(lt))}}

    # --------------------------------------------------------------------------------------------------------------------- A5
    A5 = out["a5"] = {"rule": "on the hidden contrast: let through if its 95% interval lies above 0; bounded below +5 if its one-sided "
                      "95% upper bound < +5; otherwise too small to tell", "split": "rv14p_s.split(): 100 planted, 100 unplanted of the "
                      "200 2019-20 test matches", "paired_by_seed": "planted and reference arms share one label (seeds 42-44)",
                      "label": LABEL,
                      "rv29": {"available": False, "reason": "round rv29 stopped at its gate (notes/predictions_rv29_planted_formats.md: "
                               "'A gate stops the round ... no arm ran'); the restore map holds no rv29 forecaster answers"}}
    for name, new, ref, refname in (("rv14", rv14, never, "never-planted Qwen2.5-7B (main design, seeds 42-44)"),
                                    ("rv31", P31, S31, "the sham model S (rv31 q7s)")):
        e = A5[name] = {"reference": refname}
        for view, X in (("shown", T19), ("hidden", M19)):
            d = {}
            for half, keys in (("planted_half", set(planted)), ("unplanted_half", set(unplanted))):
                d[half] = slimx(club([(1, "p", X, rv12_s.sub(new[X], keys)), (-1, "p", X, rv12_s.sub(ref[X], keys))]))
            d["contrast"] = slimx(group_diff([(1, "p", X, new[X]), (-1, "p", X, ref[X])], set(planted)))
            d["contrast_old_weighting"] = slimx(group_diff([(1, "p", X, new[X]), (-1, "p", X, ref[X])], set(planted), centered=False))
            e[view] = d
        e["hidden"]["contrast"]["reading"], e["hidden"]["contrast"]["flags"] = reading_a5(e["hidden"]["contrast"])
        e["reading"] = e["hidden"]["contrast"]["reading"]

    # --------------------------------------------------------------------------------------------------------------------- A6
    za, zb = 1.6448536269514722, 0.8416212335729143
    A6 = out["a6"] = {"what": "smallest named before-minus-after difference (points, exact score) detected with power 0.8, one-sided "
                      "5%, with all 380 before-cutoff matches and n after-cutoff matches; (z.95 + z.80) sqrt(se19^2 + se25^2 380/n)",
                      "label": LABEL, "se": {}}
    for tag in TEN:
        se19 = club([(1, tag, A19, R380[tag][A19])])["se"]
        se25 = club([(-1, tag, A25, R380[tag][A25])])["se"]
        A6["se"][tag] = {"se_2019_20": se19, "se_2025_26_at_380": se25,
                         "named_before_minus_after_380": club([(1, tag, A19, R380[tag][A19]), (-1, tag, A25, R380[tag][A25])])["point"]}
        for n in (50, 100, 200, 380):
            A6.setdefault(f"n{n}", {})[tag] = (za + zb) * math.sqrt(se19 ** 2 + se25 ** 2 * 380 / n)

    out["files_read"] = {"answer_files_md5_checked": len(E.read), "manifests": ["RESTORE_MANIFEST.tsv", "RESTORE_MANIFEST_rv38.tsv",
                                                                                 "RESTORE_MANIFEST_rv42.tsv", "RESTORE_MANIFEST_rv42a.tsv"]}
    need(all(RES in Path(p).parents for p in E.read), "a file outside rerun/restore_dec7 was read")
    KA["KA8_files_read_md5_checked (added)"] = len(E.read)
    args.json.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    print("wrote", args.json, "| files read (each md5-checked):", len(E.read))


if __name__ == "__main__":
    main()
