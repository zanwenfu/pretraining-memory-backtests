"""Round rv41: screen and drop (notes/predictions_rv41_screen.md). Desk analysis; CPU only, on the laptop, with nice -n 10.

    nice -n 10 python3 -I -B analysis/rv41_s.py --planted [--reps N] [--out F.json]
        The planted-answer test (before the time stamp). It uses the real flags (analysis/rv37_s.json, base-model values only), the
        real matches and clubs (the four test prompt files) and the real seed counts, with MADE-UP hits. An audit hook refuses to
        open any file under rerun/ except an explicit list (the prompt files, six stored base-model score grids and rv38's parser
        code), so no forecaster answer can be read. It checks the code on known answers, reads planted scenarios against the
        readings fixed in the registration, breaks checks on purpose, and measures the interval widths and the chance of each
        reading. Writes nothing in the repository; --out writes its JSON where told.
    nice -n 10 python3 -I -B analysis/rv41_s.py --run --repo STUDY_REPO --json analysis/rv41_s.json \
            [--rv22 RESULTS_RV22] [--audit-md5 FILE] \
            [--rv38 RESULTS_RV38 --rv38-prompts PROMPTS_RV32 --rv38-batch-reads B1.json,B2.json,B3.json --compare-with FIRST.json]
        The registered analysis (after the time stamp only). Pinned inputs are checked by md5 and the known-answer checks K1-K6 on
        the real inputs run first; if any of K1-K4 fails it prints the failures, writes nothing and exits 1 (K5 and K6 only mark
        their part 'not available' / 'not completed'). Only then are the rv41 measures computed. The second pass (held-out repeat)
        writes its own file and, with --compare-with, refuses to write unless its main-design values equal the first pass's.
    ... --run ... --checks-only
        Before the stamp: loads the real answers and runs K1-K5 (K6 with --rv38, on 2025-26 files only), prints them and exits
        before any flag or weight touches an answer. Each check compares with a value already in the paper or its JSON files.
    ... --run ... --dry-fake --json SCRATCH.json
        Before the stamp: the checks as above, then every answer matrix is replaced by made-up hits of the same shape and the real
        matrices are dropped (checked) before the first flag is applied; the rest of the run is unchanged; the JSON goes where told
        and every registered key must exist.

What it measures (registration, "Measures"; every number x 100, exact score):
  A forecaster's backtest is its exact-score accuracy on the 380 Premier League matches of 2019-20 (before every model's training
  cutoff), averaged over its training seeds; its after-cutoff accuracy is the same on the 380 matches of 2025-26. A knowing
  forecaster m's base model flags a 2019-20 match when the real question gives the true score at least 0.10 more probability than
  its fictional twin (rv37's form S lift; the primary flag). K_m is the set of 2019-20 matches m's flag keeps. R is the mean over
  the memory-free forecasters (equal weight per model), each scored on the same matches.
    FI_m (full inflation)      = [acc_m(all 2019-20) - acc_m(2025-26)] - [acc_R(all 2019-20) - acc_R(2025-26)]
    RI_m (remaining inflation) = [acc_m(K_m) - acc_m(2025-26)]         - [acc_R(K_m) - acc_R(2025-26)]
    DR_m (drop)                = FI_m - RI_m = [acc_m(all) - acc_m(K_m)] - [acc_R(all) - acc_R(K_m)]   (2019-20 only)
    G_m (the raw practitioner gap, reported) = acc_m(K_m) - acc_m(2025-26)
    NGK_m (names gain on the kept matches, reported) = [acc_m(K_m, names shown) - acc_m(K_m, names hidden)]
                                                     - [acc_R(K_m, names shown) - acc_R(K_m, names hidden)]   (2019-20 only)
  Pooled (the counted cell): the mean of the two Llamas' values, each with its own flags.
  Intervals: the paper's club-aware t interval (analysis/r18_s.py t_based: the dyadic club variance, floored at the independent-match
  one, plus a seed term per forecaster, Satterthwaite degrees of freedom). A mean over a subset (or a weighted mean) enters as a
  term on all 380 matches of its season whose per-match values are centred on the subset's own per-seed mean and weighted n w / sum w,
  so its point is the subset mean and r18_s.dyadic sees each match's influence on it (the centring of permatch_dec7.group_diff).
Readings (registration, "Reading rules"; M = 5 points, the paper's equivalence margin), the first that applies:
  "no inflation to remove": FI's 95% interval does not lie above zero;
  "removes":                RI's 90% interval lies inside (-M, +M) and DR's 95% interval lies above zero;
  "over-corrects":          RI's 95% interval lies below zero;
  "reduces":                DR's 95% interval lies above zero and RI's 95% interval lies above zero;
  "does not reduce":        DR's 90% interval ends below +M;
  "inconclusive":           anything else.
The counted verdict (P1): "held" if the pooled reading is "reduces" and RI's 95% interval lies above +M; "failed in part" if it is
"reduces" with RI's point above +M but its 95% interval reaching +M, or "inconclusive"; "failed" if it is "reduces" with RI's point
at or below +M, "removes", "does not reduce" or "over-corrects"; "not tested" if "no inflation to remove" (or a K1-K4 failure).
Every guard raises explicitly (never assert).
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
import os
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RERUN = (ROOT / "rerun").resolve()
sys.path.insert(0, str(HERE))

M_EQ = 5.0                      # the equivalence margin, points
LIFT_MIN = 0.10                 # the primary flag
P50, P20 = 0.5, 0.20            # reported lines
RV37_JSON = HERE / "rv37_s.json"
RV37_MD5 = "4c141b3ad3bbe965b69021f54e2279cd"
PROMPTS = {  # season part -> (path, md5); fixture ids and clubs come from here (their metadata also hold the true scores)
    "T19": (RERUN / "r7f2" / "prompts" / "test_known19.jsonl", "fd98aaef49405567d72b100cc66b5850"),
    "R19": (RERUN / "restore_dec7" / "rerun" / "rv30" / "prompts" / "test_rest19.jsonl", "78c57799baadb5593b4deed64ed3e60d"),
    "T25": (RERUN / "r7f2" / "prompts" / "test_known25.jsonl", "9ead1546b3b24df86bcde74bfef5d47e"),
    "R25": (RERUN / "restore_dec7" / "rerun" / "rv30" / "prompts" / "test_rest25.jsonl", "c8f4c50717e6ee35ad8508eeacbcc140"),
}
AUDIT = RERUN / "r19" / "results" / "audit"          # stored base-model score grids (first 200 of 2019-20 only; not answers)
AUDIT_TAGS = {"g2i": "g2b", "g3i": "g3b", "l70i": "l70b", "l3i": "l3b", "l31i": "l31b"}
RV38_FORMS = RERUN / "rv38" / "rv38_forms.py"
RV38_FORMS_MD5 = "dd1d0a815e2a4426ad02d4803380c1e9"
RV38_PROMPTS_MD5 = {"test_all19": "f09079d5793a7f5f2773f8cfb1bf6655", "test_all25": "3c95856d02526400cedc0cd0711eac96"}
RES_DIR = RERUN / "restore_dec7"
PINS = {  # inputs of the registered run (the run refuses on any mismatch; review MINOR 6)
    HERE / "r18_s.py": "ecada3de70f59962c526e043b8f8d57a",                       # the interval code
    HERE / "rv30_s.json": "84363507b8473e6057ad0c9d79267622",                    # K2's reference
    ROOT / "paper_v2" / "macros.tex": "cee3c6d2d8e23b4fed1a1d9b6c4e5ab6",         # K1's and K5's reference
    RES_DIR / "RESTORE_MANIFEST.tsv": "78030625c3a9d257083429c55720cb28",        # main design's answer files
    RES_DIR / "RESTORE_MANIFEST_rv37.tsv": "f4c8f94833e0a0dbbaef5dd9199c6cee",   # rv22's 2019-20 answer files
    RES_DIR / "RESTORE_MANIFEST_rv41.tsv": "756421bd81490a103ad7188e462ec426",   # rv22's 2025-26 answer files
}
STUDY_PARSING_MD5 = "8e533a2571cc731a1cfcf87ad8232be8"   # STUDY_REPO/src/parsing.py (study repo commit 2e60ab1892c0c61e0dd72a4798894d84bbe6d84b)
AUDIT_MD5_FILE = HERE / "rv41_audit_md5.txt"            # the six stored grids' lines from restore_map.tsv.gz (open item 2)
AUDIT_MD5_FILE_MD5 = "417b69e9bf554bd5c1ca71b92156489c"
RV22_K5 = {("mn", "19"): "rv22.mn.test_known19.known_real", ("mn", "25"): "rv22.mn.test_known25.known_real",
           ("ms", "19"): "rv22.ms.test_known19.known_real", ("ms", "25"): "rv22.ms.test_known25.known_real"}
FILES_PER_SEED = 8   # names shown and hidden x first 200 and other 180 x two seasons
SEEDS_WANT = {"l3i": 5, "l31i": 5, "mi": 5, "g2i": 5, "g3i": 5, "l70i": 5, "q7i": 3, "q14i": 3, "q3": 3, "o7i": 3}
COUNTED = ("l3i", "l31i")                            # the two Llamas, pooled
REF = ("q7i", "q14i", "q3", "o7i")                   # the memory-free forecasters
FLAG_OF = {"l3i": "l3b", "l31i": "l31b", "mi": "mi", "mn": "mn", "ms": "ms"}   # forecaster -> its base model's rv37 tag
HELD_KNOW = {"l3i": "l3b", "mn": "mn"}               # rv38's form-SR forecasters -> rv37 base tag
HELD_REF = ("q7i", "o7i")
NAMES = {"l31i": "Llama-3.1-8B", "l3i": "Llama-3-8B", "mi": "Mistral-7B", "g2i": "Gemma-2-9B", "g3i": "Gemma-3-12B",
         "l70i": "Llama-3.1-70B", "q7i": "Qwen2.5-7B", "q14i": "Qwen2.5-14B", "q3": "Qwen3-8B", "o7i": "OLMo-2-7B",
         "mn": "Mistral-Nemo-12B", "ms": "Mistral-Small-24B"}
READINGS = ("no inflation to remove", "removes", "over-corrects", "reduces", "does not reduce", "inconclusive")
VERDICT = {"removes": "failed", "does not reduce": "failed", "over-corrects": "failed",
           "inconclusive": "failed in part", "no inflation to remove": "not tested"}   # "reduces": by RI's size (verdict())
VERDICTS = ("held", "failed in part", "failed", "not tested")


def verdict(e, M=M_EQ):
    """P1's verdict from a pooled cell (review M1: the counted test is about the size of what is left)."""
    r = e["reading"]
    if r != "reduces":
        return VERDICT[r]
    if e["RI"]["ci95"][0] > M:
        return "held"
    return "failed in part" if e["RI"]["point"] > M else "failed"


class Refuse(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise Refuse(msg)


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


# =================================================================================================================================
# The no-answer guard (planted mode): an audit hook that refuses every file under rerun/ outside an explicit list
# =================================================================================================================================
GUARD = {"on": False, "allow": set(), "opened": [], "refused": []}


def _hook(event, args):
    if event != "open" or not GUARD["on"]:
        return
    p = args[0]
    if isinstance(p, int):
        return
    rp = os.path.realpath(os.fsdecode(p))
    if rp.startswith(str(RERUN) + os.sep):
        ok = rp in GUARD["allow"] or (rp.endswith(".py") and rp == str(RV38_FORMS.resolve()))
        if not ok:
            GUARD["refused"].append(rp)
            raise PermissionError(f"rv41 planted test: refused to open {rp} (not on the no-answer list)")
    GUARD["opened"].append(rp)


def guard_on():
    allow = {str(p.resolve()) for p, _ in PROMPTS.values()}
    for tag in AUDIT_TAGS.values():
        for v in ("v0", "fictional"):
            allow.add(str((AUDIT / f"{tag}__grid_audit_t19_{v}.json").resolve()))
    GUARD["allow"] = allow
    sys.addaudithook(_hook)
    GUARD["on"] = True


# =================================================================================================================================
# Matches, clubs and flags
# =================================================================================================================================
def read_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def load_matches():
    """ORDER[season] (380 fixture ids as str: the first 200, then the other 180), CLUBS, META, PART (which file each id is from)."""
    meta, order, part = {"19": {}, "25": {}}, {"19": [], "25": []}, {}
    for key, (p, want) in PROMPTS.items():
        need(md5(p) == want, f"{p}: md5 {md5(p)} is not the registered {want}")
        s = key[1:]
        for r in read_jsonl(p):
            m = r["metadata"]
            k = str(m["fixture_id"])
            need(k not in meta[s], f"duplicate fixture {k}")
            meta[s][k] = m
            order[s].append(k)
            part[k] = key
    need(len(order["19"]) == 380 and len(order["25"]) == 380, "each season must hold 380 matches")
    clubs = {s: {k: (meta[s][k]["home_team"], meta[s][k]["away_team"]) for k in order[s]} for s in ("19", "25")}
    for s in ("19", "25"):
        need(len({c for v in clubs[s].values() for c in v}) == 20, f"season {s} must have 20 clubs")
    return order, clubs, meta, part


def info_of(order, clubs):
    """r18_s's info: {base: (n, home index, away index, number of clubs)}; bases 'y19' and 'y25'."""
    out = {}
    for s in ("19", "25"):
        ks = order[s]
        names = sorted({c for k in ks for c in clubs[s][k]})
        ix = {c: i for i, c in enumerate(names)}
        out[f"y{s}"] = (len(ks), np.array([ix[clubs[s][k][0]] for k in ks]), np.array([ix[clubs[s][k][1]] for k in ks]), len(names))
    return out


def load_rv37(order, part):
    """Per base tag: {'lift': array over the 380 2019-20 matches, 'real': ..., 'b25_lift': {id: lift} on the other 180 of 2025-26}."""
    need(md5(RV37_JSON) == RV37_MD5, f"analysis/rv37_s.json md5 {md5(RV37_JSON)} is not the registered {RV37_MD5}")
    pm = json.load(open(RV37_JSON))["per_match"]
    out = {}
    for tag, rec in pm.items():
        sets = {"a19": "T19", "b19": "R19", "b25": "R25"}
        for k, v in rec.items():
            need(sets[v["set"]] == part.get(k), f"rv37 {tag} {k}: set {v['set']} does not match the prompt file {part.get(k)}")
            for x in ("real", "fict", "lift"):
                need(isinstance(v["S"][x], (int, float)) and math.isfinite(v["S"][x]), f"rv37 {tag} {k} S {x} not finite")
        need(sum(v["set"] == "a19" for v in rec.values()) == 200 and sum(v["set"] == "b19" for v in rec.values()) == 180 and
             sum(v["set"] == "b25" for v in rec.values()) == 180, f"rv37 {tag}: set sizes")
        out[tag] = {"lift": np.array([rec[k]["S"]["lift"] for k in order["19"]]),
                    "real": np.array([rec[k]["S"]["real"] for k in order["19"]]),
                    "b25_lift": {k: v["S"]["lift"] for k, v in rec.items() if v["set"] == "b25"},
                    "b25_real": {k: v["S"]["real"] for k, v in rec.items() if v["set"] == "b25"}}
    return out


def grid_p(o, gt):
    """r19_s.grid_p: the true score's probability normalised over the 36 scores (0 if the true score is off the grid)."""
    probs = {(h, a): math.exp(l) for h, a, l in o["grid"]}
    z = sum(probs.values())
    return probs.get(gt, 0.0) / z if z else 0.0


def load_audit_lift(base_tag, order, meta):
    """The stored round-19 base-model grids (first 200 of 2019-20): lift = P(true | real) - P(true | fictional) per match, as an
    array over the 380 with NaN for the other 180 (never flagged, weight 0 for models scored on the first 200 only)."""
    v0 = {str(o["fixture_id"]): o for o in json.load(open(AUDIT / f"{base_tag}__grid_audit_t19_v0.json"))}
    fi = {str(o["fixture_id"]): o for o in json.load(open(AUDIT / f"{base_tag}__grid_audit_t19_fictional.json"))}
    first = [k for k in order["19"][:200]]
    need(set(v0) == set(first) and set(fi) == set(first), f"audit grids of {base_tag}: fixture ids differ from the 200 test matches")
    lift, real = np.full(380, np.nan), np.full(380, np.nan)
    for i, k in enumerate(first):
        gt = tuple(int(x) for x in meta["19"][k]["score"].split("-"))
        real[i] = grid_p(v0[k], gt)
        lift[i] = real[i] - grid_p(fi[k], gt)
    return {"lift": lift, "real": real}


def flag_sets(v):
    """{rule: (flagged bool array, 2019-20 weight array)} for one base model. Weight = 1 on kept matches, 0 on flagged ones, except
    'weighted' (1 - P(true | real)). A model scored on the first 200 only gets weight 0 on the other 180 from its caller."""
    lift, real = np.nan_to_num(v["lift"], nan=0.0), np.nan_to_num(v["real"], nan=0.0)
    f = {"lift10": lift >= LIFT_MIN, "p50": real >= P50, "p20": real >= P20}
    out = {r: (fl, (~fl).astype(float)) for r, fl in f.items()}
    out["weighted"] = (np.zeros(380, dtype=bool), 1.0 - real)
    return out


# =================================================================================================================================
# The estimator: terms on all 380 matches of a season, subset means through centred weights, the paper's t_based interval
# =================================================================================================================================
class Term:
    __slots__ = ("c", "lab", "season", "X", "w")

    def __init__(self, c, lab, season, X, w=None):
        self.c, self.lab, self.season, self.X, self.w = float(c), lab, season, np.asarray(X, dtype=float), w


def build_S(terms, centred=True):
    """r18_s's S list: (coefficient, label, base, seeds x matches array) whose plain mean is the term's (weighted) subset mean."""
    S = []
    for t in terms:
        n = t.X.shape[1]
        w = np.ones(n) if t.w is None else np.asarray(t.w, dtype=float)
        need(w.shape == (n,) and np.all(w >= 0) and w.sum() > 0, f"term {t.lab} {t.season}: bad weights")
        W = w.sum()
        mu = (t.X * w).sum(1, keepdims=True) / W
        V = (n * w / W) * (t.X - mu) + mu if centred else (n * w / W) * t.X   # centred=False: the planted wrong version
        S.append((t.c, t.lab, f"y{t.season}", V))
    return S


def estimate(terms, info, centred=True):
    import r18_s
    S = build_S(terms, centred)
    point = sum(c * m.mean() for c, _, _, m in S)
    t = r18_s.t_based(S, {b: info[b] for b in {x[2] for x in S}}, point)
    if t.get("no_variance") or t["se"] < 1e-9:
        # no spread at all (planted stand-ins): values below 1e-9 points are read as exactly zero, so floating-point residue
        # (about 1e-15) can never make a zero-width interval exclude zero (rv38_s.py's rule)
        pt = 0.0 if abs(100 * point) < 1e-9 else 100 * float(point)
        return {"point": pt, "ci90": [pt, pt], "ci95": [pt, pt], "p": 1.0 if pt == 0 else 0.0, "df": None, "se": 0.0,
                "se_club": 0.0, "se_seed": 0.0}
    return {"point": 100 * float(point), "ci90": [float(x) for x in t["ci90"]], "ci95": [float(x) for x in t["ci95"]],
            "p": float(t["p"]), "df": t["df"], "se": float(t["se"]), "se_club": float(t["se_club"]), "se_seed": float(t["se_seed"])}


def load_rv38_forms():
    """rv38's own parser module, executed from its source text (md5 pinned); no cached bytecode is read or written."""
    need(md5(RV38_FORMS) == RV38_FORMS_MD5, f"rv38_forms.py md5 {md5(RV38_FORMS)} is not the pinned {RV38_FORMS_MD5}")
    import types
    mod = types.ModuleType("rv38_forms")
    mod.__file__ = str(RV38_FORMS)
    sys.modules["rv38_forms"] = mod
    exec(compile(RV38_FORMS.read_text(encoding="utf-8"), str(RV38_FORMS), "exec"), mod.__dict__)
    return mod


def quantities(know, ref, keep, w25=None, hidden=None):
    """Terms of FI, RI, DR and G (and NGK when names-hidden answers are given) for a pool of knowing forecasters, each with its own
    2019-20 keep weights.

    know: {tag: (X19, X25)} seeds x 380 arrays; ref: {tag: (X19, X25)}; keep: {tag: (w19_all, w19_keep)} where w19_all is the weight
    of the full backtest (1 on every scored 2019-20 match) and w19_keep the screened one; w25: {tag: weight over 2025-26} (None = all
    380); hidden: {tag: X19 names hidden} for every knowing and reference tag (None = no NGK). Each pooled quantity is the mean over
    the knowing forecasters; the reference is the mean over the memory-free ones, scored on each knowing forecaster's own matches.
    A forecaster's names-shown and names-hidden answers share its label, so their seeds pair by index (as rv30's names gain)."""
    nk, nr = len(know), len(ref)
    T = {"FI": [], "RI": [], "DR": [], "G": []}
    if hidden is not None:
        T["NGK"] = []
    for m, (X19, X25) in know.items():
        wa, wk = keep[m]
        v25 = None if w25 is None else w25[m]
        a = 1.0 / nk
        T["FI"] += [Term(a, m, "19", X19, wa), Term(-a, m, "25", X25, v25)]
        T["RI"] += [Term(a, m, "19", X19, wk), Term(-a, m, "25", X25, v25)]
        T["DR"] += [Term(a, m, "19", X19, wa), Term(-a, m, "19", X19, wk)]
        T["G"] += [Term(a, m, "19", X19, wk), Term(-a, m, "25", X25, v25)]
        if hidden is not None:
            T["NGK"] += [Term(a, m, "19", X19, wk), Term(-a, m, "19", hidden[m], wk)]
        for r, (R19, R25) in ref.items():
            b = a / nr
            T["FI"] += [Term(-b, r, "19", R19, wa), Term(b, r, "25", R25, v25)]
            T["RI"] += [Term(-b, r, "19", R19, wk), Term(b, r, "25", R25, v25)]
            T["DR"] += [Term(-b, r, "19", R19, wa), Term(b, r, "19", R19, wk)]
            if hidden is not None:
                T["NGK"] += [Term(-b, r, "19", R19, wk), Term(b, r, "19", hidden[r], wk)]
    return T


def reading(FI, RI, DR, M=M_EQ):
    if not FI["ci95"][0] > 0:
        return "no inflation to remove"
    if -M < RI["ci90"][0] and RI["ci90"][1] < M and DR["ci95"][0] > 0:   # checked before "over-corrects" (review MINOR 1)
        return "removes"
    if RI["ci95"][1] < 0:
        return "over-corrects"
    if DR["ci95"][0] > 0 and RI["ci95"][0] > 0:
        return "reduces"
    if DR["ci90"][1] < M:
        return "does not reduce"
    return "inconclusive"


def analyse(know, ref, keep, info, w25=None, centred=True, raw=False, hidden=None):
    T = quantities(know, ref, keep, w25, hidden)
    out = {q: estimate(t, info, centred) for q, t in T.items()}
    if raw:  # the planted wrong version without the memory-free reference: RI and FI as the raw gaps
        out["FI"] = estimate([t for t in T["FI"] if t.lab in know], info, centred)
        out["RI"] = estimate([t for t in T["RI"] if t.lab in know], info, centred)
        out["DR"] = estimate([t for t in T["DR"] if t.lab in know], info, centred)
    out["reading"] = reading(out["FI"], out["RI"], out["DR"])
    out["share_removed_point"] = out["DR"]["point"] / out["FI"]["point"] if abs(out["FI"]["point"]) > 1e-9 else None
    out["size_above_margin"] = bool(out["RI"]["ci95"][0] > M_EQ)   # RI's 95% interval above +M (reported in every cell)
    return out


def levels(know_or_ref, keep, info, w25=None, hidden=None):
    """Descriptive levels (x 100, club-aware 95% interval): all 2019-20, kept, flagged, 2025-26 (and kept with names hidden)."""
    out = {}
    for m, (X19, X25) in know_or_ref.items():
        wa, wk = keep[m]
        wf = wa * (wk == 0) if np.all((wk == 0) | (wk == wa)) else None
        e = {"all_2019_20": estimate([Term(1, m, "19", X19, wa)], info), "kept_2019_20": estimate([Term(1, m, "19", X19, wk)], info),
             "after_cutoff": estimate([Term(1, m, "25", X25, None if w25 is None else w25[m])], info),
             "n_scored_2019_20": int((wa > 0).sum()), "n_kept": int((wk > 0).sum())}
        if wf is not None and wf.sum() > 0:
            e["flagged_2019_20"] = estimate([Term(1, m, "19", X19, wf)], info)
        if hidden is not None:
            e["kept_2019_20_names_hidden"] = estimate([Term(1, m, "19", hidden[m], wk)], info)
        out[m] = e
    return out


# =================================================================================================================================
# Real inputs (the registered run only; never called by --planted)
# =================================================================================================================================
def load_main(repo, order, tags):
    """The main design's known-real forecasters (names shown), restored one-start answers, as permatch_dec7.py loads them: the first
    200 through rv11_s.pl_runs, the other 180 through rv30's restored files, joined seed by seed. Returns ({tag: (seeds, runs19,
    runs25)}, read_files, helpers). Every answer read goes through a guard that refuses any path outside rerun/restore_dec7/."""
    sys.path.insert(0, str(Path(repo) / "src"))
    from parsing import parse_output
    import r10_s, r11_s, r12_s, r13_s, r14_s, r18_s, r22_s, rerun_numbers as rn, rv11_s, rv12_s, rv30_s
    RES = (ROOT / "rerun" / "restore_dec7").resolve()
    RR_RES = RES / "rerun"
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    READ = set()
    _load_rows = rn.load_rows

    def guarded(path, prompts, parse):
        p = Path(path).resolve()
        if RES not in p.parents:
            raise Refuse(f"refused: answer file outside rerun/restore_dec7: {p}")
        READ.add(p)
        return _load_rows(path, prompts, parse)

    for mod in (rn, r10_s, r11_s, r13_s, r14_s, r22_s):
        if hasattr(mod, "load_rows"):
            mod.load_rows = guarded
    r10_s.RR = RR_RES
    r12_s.RR = RR_RES
    r12_s.S12 = r13_s.S12 = RR_RES / "r12s" / "results"
    r22_s.D = RR_RES / "r22" / "results" / "o7i"
    LAPTOP_RR = rn.RR
    _market = r10_s.market

    def market(test, cols):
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

    import functools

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

    def rest(tag, cell, test, seeds):
        return r11_s.load_dir(RR_RES / "rv30" / "results" / tag, cell, tuple(seeds), test, str(P30))

    def known(tag, cell, test, seeds):
        return r13_s.arm(tag, cell, test, tuple(seeds)) if tag != "o7i" else r22_s.runs({"known_real": "kr"}[cell], test, tuple(seeds))

    def all380(tag, test, seeds):
        k, r = test.replace("test_all", "test_known"), test.replace("test_all", "test_rest")
        a, b = known(tag, "known_real", k, seeds), rest(tag, "known_real", r, seeds)
        need(bool(a) and bool(b), f"{tag} {test}: missing answer files")
        return rv30_s.join(a, b)

    out = {}
    for tag in tags:
        pl, seeds = rv11_s.pl_runs(tag)
        out[tag] = {"seeds": list(seeds), "pl": pl,
                    "19": all380(tag, "test_all19", seeds), "25": all380(tag, "test_all25", seeds),
                    "19m": all380(tag, "test_all19_mask", seeds), "25m": all380(tag, "test_all25_mask", seeds)}
    helpers = {"r10_s": r10_s, "r18_s": r18_s, "rv12_s": rv12_s, "READ": READ, "RES": RES}
    return out, helpers


def to_matrix(runs, ids, hit):
    """seeds x len(ids) array of exact hits; raises if any run lacks an id."""
    rows = []
    for run in runs:
        r = {str(k): v for k, v in run.items()}
        need(all(k in r for k in ids), "a run lacks some of the season's matches")
        rows.append([float(hit(r[k], "exact")) for k in ids])
    return np.array(rows)


def load_rv38_sr(results, prompts, order, batch_reads, load19=True):
    """rv38's form-SR forecasters (score written first), names-shown answers on all 380 + 380, seeds 42-44; exact score from the
    written score line, parsed by rv38's own rv38_forms.parse (md5 pinned), against rv38's own prompt files (md5 pinned). As rv38's
    own rule: a forecaster uses the seeds whose two files both exist, and needs at least two of them.
    K6 comes first: each SR run's exact accuracy on the first 200 rows of 2025-26 must equal the batch reader's
    accuracy_2025_score_200 for that run (rerun/rv38/read_rv38_a2.py, same definition: parse not None and score equal), read from the
    batch-read JSONs (md5 recorded). It uses the 2025-26 files only and runs before any 2019-20 file is opened; load19=False stops
    there (--checks-only). Any failure raises Refuse, and the caller reports held_out_rv38 as 'not completed'.
    Returns {"X": {tag: (X19, X25)}, "files_md5", "seeds_used", "batch_reads_md5", "k6"}."""
    F = load_rv38_forms()
    truth, first25 = {}, None
    for s, t in (("19", "test_all19"), ("25", "test_all25")):
        p = Path(prompts) / f"{t}.jsonl"
        need(md5(p) == RV38_PROMPTS_MD5[t], f"rv38 prompts {p}: md5 {md5(p)} is not the pinned {RV38_PROMPTS_MD5[t]}")
        rows = read_jsonl(p)
        truth[s] = {str(r["metadata"]["fixture_id"]): r for r in rows}
        need(len(rows) == 380 and set(truth[s]) == set(order[s]), f"rv38 prompts {t}: ids differ from the 380")
        if s == "25":
            first25 = [str(r["metadata"]["fixture_id"]) for r in rows[:200]]
    need(bool(batch_reads), "K6 needs rv38's batch-read JSONs (--rv38-batch-reads)")
    reads, br_md5 = [], {}
    for f in batch_reads:
        br_md5[str(f)] = md5(f)
        reads.append(json.load(open(f)))

    def batch_acc(tag, seed):
        got = [r["models"][tag]["runs"]["SR"] for r in reads
               if "SR" in r.get("models", {}).get(tag, {}).get("runs", {}) and str(r["models"][tag]["runs"]["SR"].get("seed")) == str(seed)]
        need(len(got) == 1, f"K6: {len(got)} batch-read runs for {tag} form SR seed {seed} (need exactly 1)")
        return float(got[0]["tests"]["test_all25"]["accuracy_2025_score_200"])

    def hits(f, s):
        ans = {str(x["fixture_id"]): x for x in json.load(open(f))}
        need(set(ans) == set(order[s]), f"{f}: ids differ from the 380")
        out = {}
        for k in order[s]:
            v = F.parse("SR", ans[k]["raw_output"], truth[s][k])
            h, a = (int(z) for z in truth[s][k]["metadata"]["score"].split("-"))
            out[k] = 1.0 if v is not None and (v[0], v[1]) == (h, a) else 0.0
        return out

    files, used, k6, X25 = {}, {}, [], {}
    for tag in tuple(HELD_KNOW) + HELD_REF:
        seeds = [sd for sd in (42, 43, 44) if all((Path(results) / tag / f"SR_s{sd}__{t}.json").exists() for t in ("test_all19", "test_all25"))]
        need(len(seeds) >= 2, f"rv38 {tag} form SR: fewer than two seeds with both answer files ({seeds})")
        used[tag] = seeds
        mats = []
        for seed in seeds:
            f = Path(results) / tag / f"SR_s{seed}__test_all25.json"
            files[str(f)] = md5(f)
            h = hits(f, "25")
            mine = sum(h[k] for k in first25) / 200
            theirs = batch_acc(tag, seed)
            ok = abs(mine - theirs) < 1e-12
            k6.append(f"K6 {tag} SR seed {seed}: first-200 2025-26 exact {mine:.6f} vs batch reader {theirs:.6f} {'PASS' if ok else 'FAIL'}")
            need(ok, k6[-1])
            mats.append([h[k] for k in order["25"]])
        X25[tag] = np.array(mats)
    if not load19:
        return {"X": None, "files_md5": files, "seeds_used": used, "batch_reads_md5": br_md5, "k6": k6}
    X = {}
    for tag in tuple(HELD_KNOW) + HELD_REF:
        mats = []
        for seed in used[tag]:
            f = Path(results) / tag / f"SR_s{seed}__test_all19.json"
            files[str(f)] = md5(f)
            h = hits(f, "19")
            mats.append([h[k] for k in order["19"]])
        X[tag] = (np.array(mats), X25[tag])
    return {"X": X, "files_md5": files, "seeds_used": used, "batch_reads_md5": br_md5, "k6": k6}


# =================================================================================================================================
# The registered run (after the stamp; --checks-only and --dry-fake before it)
# =================================================================================================================================
def read_macros(path):
    import re
    out = {}
    pat = re.compile(r"^\\expandafter\\def\\csname nv@(.+?)\\endcsname\{(.*)\}$")
    for line in open(path, encoding="utf-8"):
        m = pat.match(line.rstrip("\n"))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def check_pins(repo):
    for p, want in PINS.items():
        need(Path(p).exists() and md5(p) == want, f"pinned input {p}: md5 {md5(p) if Path(p).exists() else 'missing'} is not {want}")
    pp = Path(repo) / "src" / "parsing.py"
    need(pp.exists() and md5(pp) == STUDY_PARSING_MD5, f"study repo parser {pp}: md5 is not the pinned {STUDY_PARSING_MD5}")


def manifest_all():
    """{absolute path: md5} from the three restore manifests (main design; rv37's rv22 files; rv41's rv22 2025-26 files)."""
    out = {}
    for name in ("RESTORE_MANIFEST.tsv", "RESTORE_MANIFEST_rv37.tsv", "RESTORE_MANIFEST_rv41.tsv"):
        f = RES_DIR / name
        if not f.exists():
            continue
        for line in open(f):
            p = line.rstrip("\n").split("\t")
            if line.startswith("#") or len(p) < 4 or not p[0].startswith("restored"):
                continue
            out[(RES_DIR / p[1]).resolve()] = p[3]
    return out


def checks_main(D, X, H, tags, Mc, info):
    """K1-K3 on the main design; each compares the real inputs with a value already in the paper or its JSON files."""
    r18_s = H["r18_s"]
    fails, n = [], Counter()
    J30 = json.load(open(HERE / "rv30_s.json"))["all_380"]["h2"]["models"]
    for t in tags:
        if len(D[t]["seeds"]) != SEEDS_WANT[t]:
            fails.append(f"design: {t} has {len(D[t]['seeds'])} seeds, not {SEEDS_WANT[t]}")
        # K1: each season's first-200 known-real exact level equals the paper's macro to one decimal
        for tk in ("k19", "k25"):
            key = f"h3.{tk}.kr.ex" if t == "l70i" else f"rv9.olmo.{tk}.kr.ex" if t == "o7i" else f"h1.{t}.{tk}.kr.ex"
            Xs = X[t][0] if tk == "k19" else X[t][1]
            val = f"{100 * Xs[:, :200].mean():.1f}"
            n["K1"] += 1
            if Mc.get(key) != val:
                fails.append(f"K1 {t} {key}: {val} vs macros {Mc.get(key)}")
        # K2: the names gain on all 380 equals rv30_s.json all_380.h2 (point, ci95, p): the loaders and the paper's interval path
        terms = [(1, "u", "test_all19", D[t]["19"]), (-1, "u", "test_all19_mask", D[t]["19m"]),
                 (-1, "u", "test_all25", D[t]["25"]), (1, "u", "test_all25_mask", D[t]["25m"])]
        S, inf = r18_s.spec(terms, "exact")
        pt = sum(c * m.mean() for c, _, _, m in S)
        x = r18_s.t_based(S, inf, pt)
        ref = J30[t]
        n["K2"] += 1
        if not (abs(100 * pt - ref["point"]) < 1e-6 and all(abs(a - b) < 1e-6 for a, b in zip(x["ci95"], ref["ci95"])) and abs(x["p"] - ref["p"]) < 1e-6):
            fails.append(f"K2 {t}: names gain on all 380 {100 * pt:.4f} {x['ci95']} p {x['p']} vs rv30_s.json {ref['point']:.4f} {ref['ci95']} p {ref['p']}")
        # K3: this file's estimator with full weights equals r18_s.spec + t_based on the before-minus-after contrast (all 380)
        S, inf = r18_s.spec([(1, "kr", "test_all19", D[t]["19"]), (-1, "kr", "test_all25", D[t]["25"])], "exact")
        pt = sum(c * m.mean() for c, _, _, m in S)
        x = r18_s.t_based(S, inf, pt)
        mine = estimate([Term(1, t, "19", X[t][0]), Term(-1, t, "25", X[t][1])], info)
        n["K3"] += 1
        if not (abs(mine["point"] - 100 * pt) < 1e-9 and all(abs(a - b) < 1e-9 for a, b in zip(mine["ci95"], x["ci95"]))):
            fails.append(f"K3 {t}: estimator {mine['point']} {mine['ci95']} vs r18_s {100 * pt} {x['ci95']}")
    return fails, n


def check_k4(H, expected_main, expected_rv22):
    """K4: every answer file read carries its restore manifest's md5, and the number read equals the design's count (review MINOR 7)."""
    man = manifest_all()
    read = sorted(H["READ"])
    fails = []
    bad = [str(p) for p in read if man.get(p) != md5(p)]
    if bad:
        fails.append(f"K4: {len(bad)} answer files differ from the restore manifests: {bad[:3]}")
    main = [p for p in read if (H["RES"] / "rerun") in p.parents]
    rv22 = [p for p in read if (H["RES"] / "results_rv22") in p.parents]
    other = [p for p in read if p not in set(main) | set(rv22)]
    if len(main) != expected_main:
        fails.append(f"K4: {len(main)} main-design answer files read, expected {expected_main}")
    if len(rv22) != expected_rv22:
        fails.append(f"K4: {len(rv22)} rv22 answer files read, expected {expected_rv22}")
    if other:
        fails.append(f"K4: {len(other)} answer files read from elsewhere: {[str(p) for p in other[:3]]}")
    return fails, len(main), len(rv22)


def load_rv22(base, order, Mc):
    """rv22's known-real forecasters of Mistral-Nemo and Mistral-Small (seeds 42-44, first 200 of each season, names shown), through
    the guarded loader. Every file must carry a restore manifest's md5 (rv37's for 2019-20, rv41's for 2025-26), and K5 must hold
    (each season's first-200 exact level equals the paper's macro rv22.<m>.test_known<yy>.known_real to one decimal), or the model
    is 'not available' (the counted cell does not stop). Returns ({m: (X19, X25) or a status string}, K5 lines, files read)."""
    import r10_s, rerun_numbers as rn
    man = manifest_all()
    out, k5, nread = {}, [], 0
    for m in ("mn", "ms"):
        X, status = {}, None
        for s, test in (("19", "test_known19"), ("25", "test_known25")):
            mats = []
            for seed in (42, 43, 44):
                f = (Path(base) / m / "one_start" / f"known_real_s{seed}__{test}.json").resolve()
                if not f.exists() or man.get(f) != md5(f):
                    status = f"not available: {f.name} is missing or differs from the restore manifests"
                    break
                rows = rn.load_rows(f, f"r7f2/prompts/{test}.jsonl", r10_s.PARSE)
                nread += 1
                r = {str(x["match"]): x for x in rows}
                ids = order[s][:200]
                if set(r) != set(ids):
                    status = f"not available: {f.name}: ids differ from the first 200"
                    break
                mats.append([float(r10_s.hit(r[k], "exact")) for k in ids] + [0.0] * 180)
            if status:
                break
            X[s] = np.array(mats)
            key = RV22_K5[(m, s)]
            val = f"{100 * X[s][:, :200].mean():.1f}"
            ok = Mc.get(key) == val
            k5.append(f"K5 {m} {test}: {val} vs macros {key} {Mc.get(key)} {'PASS' if ok else 'FAIL'}")
            if not ok:
                status = f"not available: K5 failed ({k5[-1]})"
                break
        out[m] = status if status else (X["19"], X["25"])
    return out, k5, nread


def fingerprint(a):
    return hashlib.md5(np.ascontiguousarray(a, dtype=float).tobytes()).hexdigest()


def fake_all(X, XM, rv22, held):
    """--dry-fake: every answer matrix replaced by made-up hits of the same shape (first-200-only models keep zeros on the other 180),
    the real ones dropped; checks that no matrix the measures will use is a real one. Returns the fakes and a log line."""
    rng = np.random.default_rng(_seed("dry fake"))
    first = (np.arange(380) < 200).astype(float)
    real_fp, new = {}, []

    def fk(name, a, mask=None):
        real_fp[name] = (fingerprint(a), id(a))
        f = (rng.random(a.shape) < 0.15).astype(float)
        if mask is not None:
            f = f * mask
        new.append((name, f))
        return f
    nX = {t: (fk(f"{t}.19", a), fk(f"{t}.25", b)) for t, (a, b) in X.items()}
    nXM = {t: fk(f"{t}.19m", a) for t, a in XM.items()}
    nrv22 = None if rv22 is None else {m: (v if isinstance(v, str) else (fk(f"rv22.{m}.19", v[0], first), fk(f"rv22.{m}.25", v[1], first)))
                                       for m, v in rv22.items()}
    nheld = held
    if isinstance(held, dict) and held.get("X") is not None:
        nheld = dict(held)
        nheld["X"] = {t: (fk(f"rv38.{t}.19", a), fk(f"rv38.{t}.25", b)) for t, (a, b) in held["X"].items()}
    same = [nm for nm, f in new if fingerprint(f) == real_fp[nm][0] or id(f) == real_fp[nm][1]]
    need(not same, f"dry-fake: {len(same)} matrices equal a real one: {same[:3]}")
    return nX, nXM, nrv22, nheld, f"DRY-FAKE: {len(new)} answer matrices replaced by made-up hits; none equals a real one; real ones dropped"


def compute(args, X, XM, rv22, held, rv37, order, meta, info, inputs):
    """The rv41 measures (registration, Measures), from answer matrices only."""
    out = {"status": "registered analysis of round rv41 (notes/predictions_rv41_screen.md)" if not args.dry_fake else
           "DRY RUN with made-up hits: not a result", "definitions": __doc__, "inputs": inputs, "flags": {}}
    ref = {r: X[r] for r in REF}
    hid = XM
    full = np.ones(380)
    first = (np.arange(380) < 200).astype(float)
    FL = {m: flag_sets({"lift": rv37[FLAG_OF[m]]["lift"], "real": rv37[FLAG_OF[m]]["real"]}) for m in ("l3i", "l31i", "mi", "mn", "ms")}
    for m, fs in FL.items():
        out["flags"][m] = {r: {"n_flagged": int(fl.sum()), "n_kept": int((w > 0).sum())} for r, (fl, w) in fs.items() if r != "weighted"}
        out["flags"][m]["weighted_kept_weight"] = float(fs["weighted"][1].sum())
        out["flags"][m]["b25_flagged_lift10"] = int(sum(v >= LIFT_MIN for v in rv37[FLAG_OF[m]]["b25_lift"].values()))
        out["flags"][m]["screened_by"] = FLAG_OF[m]
    ok_audit = audit_md5_ok(args.audit_md5)
    GF = {}
    for m in ("g2i", "g3i", "l70i"):
        if not ok_audit:
            out["flags"][m] = {"status": "not available: the stored grids were not checked against restore_map.tsv.gz"}
            continue
        v = load_audit_lift(AUDIT_TAGS[m], order, meta)
        GF[m] = np.nan_to_num(v["lift"], nan=0.0) >= LIFT_MIN
        out["flags"][m] = {"lift10": {"n_flagged": int(GF[m].sum()), "n_kept": int(200 - GF[m][:200].sum())},
                           "scope": "first 200 of 2019-20 (stored round-19 grids)", "screened_by": AUDIT_TAGS[m]}
    res = out["counted"] = {}
    out["reported_rules"] = {}
    for rule in ("lift10", "p50", "p20", "weighted"):
        keep = {m: (full, FL[m][rule][1]) for m in COUNTED}
        e = analyse({m: X[m] for m in COUNTED}, ref, keep, info, hidden=hid)
        per = {m: analyse({m: X[m]}, ref, {m: keep[m]}, info, hidden=hid) for m in COUNTED}
        if rule == "lift10":
            res.update(e)
            res["verdict"] = verdict(e)
            res["memory_sentence_kept"] = bool(e["NGK"]["ci95"][0] > 0)
            res["per_model"] = per
            res["levels"] = levels({m: X[m] for m in COUNTED}, keep, info, hidden=hid)
            res["levels_ref"] = {m: levels(ref, {r: keep[m] for r in REF}, info, hidden=hid) for m in COUNTED}
        else:
            out["reported_rules"][rule] = {"pooled": e, "per_model": per}
    # off-grid matches removed from both the full and the kept backtest (reported)
    offg = np.array([max(int(z) for z in meta["19"][k]["score"].split("-")) > 5 for k in order["19"]])
    keep = {m: (full * ~offg, FL[m]["lift10"][1] * ~offg) for m in COUNTED}
    out["reported_offgrid_removed"] = analyse({m: X[m] for m in COUNTED}, ref, keep, info, hidden=hid)
    # Mistral-7B (reported)
    keep = {"mi": (full, FL["mi"]["lift10"][1])}
    out["reported_models"] = {"mi": analyse({"mi": X["mi"]}, ref, keep, info, hidden=hid)}
    out["reported_models"]["mi"]["levels"] = levels({"mi": X["mi"]}, keep, info, hidden=hid)
    # Gemma and the 70B: first 200 of 2019-20 only, flags from the stored grids, only if their md5 were checked against the map
    for m in ("g2i", "g3i", "l70i"):
        if m not in GF:
            out["reported_models"][m] = {"status": "not available: the stored grids were not checked against restore_map.tsv.gz"}
            continue
        wk = first * (~GF[m])
        e = {"n_flagged_first_200": int(GF[m].sum()), "n_kept_first_200": int(wk.sum())}
        if wk.sum() >= 20:
            e.update(analyse({m: X[m]}, ref, {m: (first, wk)}, info, hidden=hid))
            e["levels"] = levels({m: X[m]}, {m: (first, wk)}, info, hidden=hid)
        else:
            e["status"] = "too few kept matches to score (registered: at least 20)"
        out["reported_models"][m] = e
    # rv22's Mistral-Nemo and Mistral-Small (first 200 of each season; names shown only, so no NGK)
    for m in ("mn", "ms"):
        v = None if rv22 is None else rv22.get(m)
        if v is None:
            out["reported_models"][m] = {"status": "not available: rv22's answers were not given (--rv22)"}
        elif isinstance(v, str):
            out["reported_models"][m] = {"status": v}
        else:
            keep = {m: (first, first * (~FL[m]["lift10"][0]))}
            e = analyse({m: v}, ref, keep, info, w25={m: first})
            e["levels"] = levels({m: v}, keep, info, w25={m: first})
            e["note"] = "first 200 matches of each season only; the reference is scored on the same matches"
            out["reported_models"][m] = e
    # the held-out repeat on rv38's form-SR forecasters (second pass only)
    if held is None:
        out["held_out_rv38"] = {"status": "not run in this pass: the second pass reads rv38's form-SR answers after rv38's batch 3 is "
                                          "read and backed up (registration, One pass)"}
    elif held.get("X") is None:
        out["held_out_rv38"] = {k: v for k, v in held.items() if k != "X"}
    else:
        hx = held["X"]
        keep = {m: (full, FL[m]["lift10"][1]) for m in HELD_KNOW}
        e = analyse({m: hx[m] for m in HELD_KNOW}, {r: hx[r] for r in HELD_REF}, keep, info)
        e["per_model"] = {m: analyse({m: hx[m]}, {r: hx[r] for r in HELD_REF}, {m: keep[m]}, info) for m in HELD_KNOW}
        e["levels"] = levels({m: hx[m] for m in HELD_KNOW}, keep, info)
        for k in ("files_md5", "seeds_used", "batch_reads_md5", "k6"):
            e[k] = held[k]
        e["agrees_with_counted"] = e["reading"] == res["reading"]
        out["held_out_rv38"] = e
    return out


def missing_keys(out):
    """Every key the registration lists under 'What later rounds can cite' (a cell or a status line where it allows one)."""
    miss = []

    def has(path):
        d = out
        for k in path.split("."):
            if not isinstance(d, dict) or k not in d:
                miss.append(path)
                return
            d = d[k]
    Q, S = ("FI", "RI", "DR", "G", "NGK"), ("point", "ci90", "ci95", "p", "df", "se", "se_club", "se_seed")
    for q in Q:
        for s in S:
            has(f"counted.{q}.{s}")
    for k in ("reading", "verdict", "share_removed_point", "size_above_margin", "memory_sentence_kept"):
        has(f"counted.{k}")
    for m in COUNTED:
        for q in Q + ("reading", "size_above_margin"):
            has(f"counted.per_model.{m}.{q}")
        for k in ("all_2019_20", "kept_2019_20", "flagged_2019_20", "after_cutoff", "n_kept", "kept_2019_20_names_hidden"):
            has(f"counted.levels.{m}.{k}")
        for r in REF:
            has(f"counted.levels_ref.{m}.{r}")
    for rule in ("p50", "p20", "weighted"):
        has(f"reported_rules.{rule}.pooled.RI")
        for m in COUNTED:
            has(f"reported_rules.{rule}.per_model.{m}.RI")
    has("reported_offgrid_removed.RI")
    for m in ("mi", "g2i", "g3i", "l70i", "mn", "ms"):
        d = out.get("reported_models", {}).get(m)
        if not (isinstance(d, dict) and ("status" in d or all(q in d for q in ("FI", "RI", "DR", "G", "reading")))):
            miss.append(f"reported_models.{m}")
    h = out.get("held_out_rv38")
    if not (isinstance(h, dict) and ("status" in h or all(k in h for k in ("FI", "RI", "DR", "G", "reading", "per_model", "levels",
                                                                           "files_md5", "seeds_used", "agrees_with_counted")))):
        miss.append("held_out_rv38")
    for m in ("l3i", "l31i", "mi", "mn", "ms"):
        for rule in ("lift10", "p50", "p20"):
            has(f"flags.{m}.{rule}.n_flagged")
            has(f"flags.{m}.{rule}.n_kept")
    for m in ("g2i", "g3i", "l70i"):
        d = out.get("flags", {}).get(m)
        if not (isinstance(d, dict) and ("status" in d or "lift10" in d)):
            miss.append(f"flags.{m}")
    return miss


MAIN_PARTS = ("counted", "reported_rules", "reported_offgrid_removed", "reported_models", "flags")


def run(args):
    check_pins(args.repo)
    if args.dry_fake:
        need(Path(args.json).resolve() != (HERE / "rv41_s.json").resolve() and HERE not in Path(args.json).resolve().parents,
             "--dry-fake writes outside analysis/ only")
    order, clubs, meta, part = load_matches()
    info = info_of(order, clubs)
    rv37 = load_rv37(order, part)
    tags = COUNTED + ("mi", "g2i", "g3i", "l70i") + REF
    D, H = load_main(args.repo, order, tags)
    r10_s = H["r10_s"]
    X = {t: (to_matrix(D[t]["19"], order["19"], r10_s.hit), to_matrix(D[t]["25"], order["25"], r10_s.hit)) for t in tags}
    XM = {t: to_matrix(D[t]["19m"], order["19"], r10_s.hit) for t in tags}      # names hidden, 2019-20 (NGK)
    Mc = read_macros(ROOT / "paper_v2" / "macros.tex")
    # ---- known-answer checks on the real inputs (each compares with a value already in the paper or its JSONs) -----------------
    fails, nk = checks_main(D, X, H, tags, Mc, info)
    rv22, k5, n22 = (None, [], 0)
    if args.rv22:
        rv22, k5, n22 = load_rv22(args.rv22, order, Mc)
    f4, nmain, nrv22 = check_k4(H, sum(len(D[t]["seeds"]) for t in tags) * FILES_PER_SEED, n22)
    fails += f4
    held = None
    if args.rv38:
        try:
            held = load_rv38_sr(args.rv38, args.rv38_prompts, order, [x for x in (args.rv38_batch_reads or "").split(",") if x],
                                load19=not args.checks_only)
        except Refuse as err:
            held = {"X": None, "status": f"not completed: {err}"}
    if fails:
        print("KNOWN-ANSWER FAILURES (nothing computed, nothing written):")
        for f in fails:
            print("  ", f)
        return 1
    print(f"Known-answer checks pass: K1 levels ({nk['K1']}), K2 names gain on all 380 ({nk['K2']}), K3 estimator ({nk['K3']}), "
          f"K4 md5 and count ({nmain} main-design files, {nrv22} rv22 files).")
    for line in k5:
        print(line)
    if held is not None:
        for line in held.get("k6", []):
            print(line)
        if held.get("status"):
            print("held-out repeat:", held["status"])
    if args.checks_only:
        print("CHECKS ONLY: no flag, weight or rv41 measure computed; nothing written.")
        return 0
    inputs = {"rv37_s.json": RV37_MD5, "pins": {str(Path(p).relative_to(ROOT)): v for p, v in PINS.items()},
              "study_parsing_md5": STUDY_PARSING_MD5, "audit_md5_file": md5(args.audit_md5) if args.audit_md5 else None,
              "answer_files_md5_checked": nmain + nrv22, "k5": k5}
    if args.dry_fake:
        X, XM, rv22, held, line = fake_all(X, XM, rv22, held)
        D = None   # the loaded runs: the measures below read only X, XM, rv22 and held
        print(line)
        inputs["dry_fake"] = line
    out = compute(args, X, XM, rv22, held, rv37, order, meta, info, inputs)
    out["inputs"]["code_md5"] = md5(Path(__file__))
    miss = missing_keys(out)
    if miss:
        print(f"MISSING REGISTERED KEYS ({len(miss)}):", miss[:20])
        if args.dry_fake:
            return 1
    else:
        print("Every registered key is present.")
    if args.compare_with:
        first = json.load(open(args.compare_with))
        diff = [k for k in MAIN_PARTS if json.loads(json.dumps(out[k], sort_keys=True, default=float)) != first.get(k)]
        if diff:
            print("SECOND PASS REFUSED: main-design values differ from", args.compare_with, diff)
            return 1
        print("Second pass: main-design values equal the first pass's exactly", MAIN_PARTS)
        out["inputs"]["compared_with"] = {str(args.compare_with): md5(args.compare_with)}
    Path(args.json).write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    print("counted reading:", out["counted"]["reading"], "| verdict:", out["counted"]["verdict"], "| wrote", args.json)
    return 0


def audit_md5_ok(path):
    """The six stored grids' md5 must equal the restore map's lines, given as 'md5  relative/path' (one per line) in FILE (pinned)."""
    if not path:
        return False
    need(md5(path) == AUDIT_MD5_FILE_MD5, f"--audit-md5 {path}: md5 {md5(path)} is not the pinned {AUDIT_MD5_FILE_MD5}")
    want = {}
    for line in open(path):
        p = line.split()
        if len(p) == 2:
            want[p[1]] = p[0]
    for tag in ("g2b", "g3b", "l70b"):
        for v in ("v0", "fictional"):
            f = AUDIT / f"{tag}__grid_audit_t19_{v}.json"
            rel = f"rerun/r19/results/audit/{f.name}"
            if want.get(rel) != md5(f):
                return False
    return True


# =================================================================================================================================
# The planted-answer test (before the stamp; no forecaster answer is read)
# =================================================================================================================================
LEVELS = {  # published levels used only to make the planted hits realistic (h1.*.k19/k25.kr.ex, rv9.olmo.*, rv22.mn.*; per-match
    # note table (c) for the other 180): 2019-20 all 380 and 2025-26
    "l3i": (0.360, 0.053), "l31i": (0.316, 0.117), "mi": (0.222, 0.114),
    "q7i": (0.077, 0.120), "q14i": (0.085, 0.115), "q3": (0.090, 0.075), "o7i": (0.087, 0.077),
    "l3i_sr": (0.360, 0.053), "mn_sr": (0.400, 0.117), "q7i_sr": (0.077, 0.120), "o7i_sr": (0.087, 0.077)}


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def _props(z, level):
    """Per-match hit propensities with mean `level`, ordered by the shared ease z (bisection on a logit shift)."""
    if level <= 0:
        return np.zeros_like(z)
    if level >= 1:
        return np.ones_like(z)
    lo, hi = -30.0, 30.0
    for _ in range(80):
        mid = (lo + hi) / 2
        if _sig(mid + z).mean() < level:
            lo = mid
        else:
            hi = mid
    return _sig((lo + hi) / 2 + z)


class World:
    """Shared match ease (a match effect plus home and away club effects) for each season, so easy matches are easy for every
    forecaster and matches sharing a club are alike."""

    def __init__(self, rng, clubs, order, spread=2.0, club_sd=0.4):
        self.z = {}
        for s in ("19", "25"):
            names = sorted({c for k in order[s] for c in clubs[s][k]})
            ce = {c: rng.normal(0, club_sd) for c in names}
            self.z[s] = np.array([spread * rng.normal() + ce[clubs[s][k][0]] + ce[clubs[s][k][1]] for k in order[s]])


def plant(rng, world, nseeds, lev19, lev25, flagged=None, lev_flag=None, lev_kept=None, noise=True):
    """seeds x 380 hits for both seasons. With `flagged`, the flagged and kept 2019-20 matches get their own levels (memory on the
    flagged ones); otherwise one level. noise=False: deterministic hits (the top matches by ease), equal in every seed."""
    def draw(z, p_level, mask=None):
        p = np.zeros(len(z))
        if mask is None:
            p = _props(z, p_level)
        else:
            for sel, lv in mask:
                if sel.any():
                    p[sel] = _props(z[sel], lv)
        if noise:
            return (rng.random((nseeds, len(z))) < p).astype(float)
        hits = np.zeros(len(z))
        if mask is None:
            mask = [(np.ones(len(z), dtype=bool), p_level)]
        for sel, lv in mask:
            idx = np.where(sel)[0]
            k = int(round(lv * len(idx)))
            top = idx[np.argsort(-z[idx], kind="stable")[:k]]
            hits[top] = 1.0
        return np.tile(hits, (nseeds, 1))
    if flagged is None:
        X19 = draw(world.z["19"], lev19)
    else:
        X19 = draw(world.z["19"], None, [(flagged, lev_flag), (~flagged, lev_kept)])
    X25 = draw(world.z["25"], lev25)
    return X19, X25


def scenario_levels(name, m, nflag, ref_tags):
    """(lev_flag, lev_kept, lev25) of knowing forecaster m under a scenario, matching its published overall 2019-20 level."""
    all19, l25 = LEVELS[m]
    r19 = np.mean([LEVELS[r][0] for r in ref_tags])
    r25 = np.mean([LEVELS[r][1] for r in ref_tags])
    k0 = max(0.0, r19 + (l25 - r25))         # the no-memory level on kept matches: the reference's level, shifted by m's season change
    nk = 380 - nflag
    def lf(kept):
        return float(np.clip((all19 * 380 - kept * nk) / nflag, 0, 1))
    if name == "removes":
        return lf(k0), k0, l25
    if name.startswith("reduces"):
        extra = float(name[len("reduces"):]) / 100
        return lf(k0 + extra), k0 + extra, l25
    if name == "does_not_reduce":
        return all19, all19, l25
    if name == "over_corrects":
        return lf(0.0), 0.0, l25
    if name == "no_memory":
        return k0, k0, l25
    raise ValueError(name)


EXPECT = {"removes": "removes", "reduces": "reduces", "does_not_reduce": "does not reduce", "over_corrects": "over-corrects",
          "no_memory": "no inflation to remove"}


def _seed(*parts):
    return zlib.crc32("|".join(str(p) for p in parts).encode())


def exact_world(order, clubs, ref_tags, n_k=5, n_r=3):
    """Deterministic planted answers with little noise (the registration's 'scenarios'): every memory-free forecaster writes the same
    hits (the top matches by a fixed ease, at the reference's mean level), in every seed; a knowing forecaster writes those same hits
    plus what a scenario plants. So every planted quantity is exactly the planted one, up to which matches the planted hits fall on."""
    world = World(np.random.default_rng(_seed("exact world")), clubs, order)
    r19 = float(np.mean([LEVELS[r][0] for r in ref_tags]))
    r25 = float(np.mean([LEVELS[r][1] for r in ref_tags]))
    P19 = plant(None, world, 1, r19, r25, noise=False)[0][0]
    P25 = plant(None, world, 1, r19, r25, noise=False)[1][0]
    return world, P19, P25


def every(sel, share):
    """A deterministic, evenly spread subset of the True positions of sel holding `share` of them."""
    idx = np.where(sel)[0]
    k = int(round(share * len(idx)))
    out = np.zeros(len(sel), dtype=bool)
    if k:
        out[idx[np.linspace(0, len(idx) - 1, k).round().astype(int)]] = True
    return out


def exact_scenario(name, P19, P25, flags, know_tags, ref_tags, n_k=5, n_r=3):
    """(know, ref) for one deterministic scenario; flags: {m: bool array of flagged 2019-20 matches}."""
    ref = {r: (np.tile(P19, (n_r, 1)), np.tile(P25, (n_r, 1))) for r in ref_tags}
    know = {}
    for m in know_tags:
        F = flags[m]
        K = ~F
        h19 = P19.copy()
        if name in ("removes", "reduces", "does_not_reduce", "over_corrects"):
            h19[F] = 1.0                                   # memory: right on every flagged match
        if name == "reduces":
            h19[every(K & (P19 == 0), 0.10)] = 1.0         # and on 10% more of the kept matches than the reference
        if name == "does_not_reduce":
            h19 = P19.copy()                               # no screen-specific memory: extra hits equally often on flagged and kept
            h19[every(F & (P19 == 0), 0.30) | every(K & (P19 == 0), 0.30)] = 1.0
        if name == "over_corrects":
            h19[K] = 0.0                                   # never right on a kept match, where the reference sometimes is
        know[m] = (np.tile(h19, (n_k, 1)), np.tile(P25, (n_k, 1)))
    return know, ref


def planted(args):
    from scipy import stats  # noqa: F401  (r18_s needs it; imported before the guard so its own files open freely)
    guard_on()
    lines, checks = [], []

    def chk(name, ok, detail=""):
        checks.append((name, bool(ok), detail))
        lines.append(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}")

    import r18_s
    order, clubs, meta, part = load_matches()
    info = info_of(order, clubs)
    rv37 = load_rv37(order, part)
    res = {"flags": {}, "checks": None, "scenarios": {}, "chances": {}, "widths": {}}
    full = np.ones(380)
    # ---- (a) the real flags (base-model values only) ---------------------------------------------------------------------------
    FL = {}
    for m, b in FLAG_OF.items():
        FL[m] = flag_sets({"lift": rv37[b]["lift"], "real": rv37[b]["real"]})
        res["flags"][m] = {r: int(v[0].sum()) for r, v in FL[m].items() if r != "weighted"}
        res["flags"][m]["kept_weight_weighted"] = float(FL[m]["weighted"][1].sum())
        res["flags"][m]["first200_lift10"] = int(FL[m]["lift10"][0][:200].sum())
        res["flags"][m]["b25_lift10"] = int(sum(v >= LIFT_MIN for v in rv37[b]["b25_lift"].values()))
        res["flags"][m]["b25_max_lift"] = float(max(rv37[b]["b25_lift"].values()))
    for b in ("q7b", "o7b"):
        res["flags"][b] = {"lift10_2019_20": int((rv37[b]["lift"] >= LIFT_MIN).sum()), "max_lift_2019_20": float(rv37[b]["lift"].max())}
    lines.append("FLAGS of 380 matches of 2019-20 (primary lift >= 0.10 / paper's line P >= 0.5 / one-question P >= 0.20; weight kept "
                 "by the weighted version; primary flags among the first 200; flags on the 180 of 2025-26): " +
                 "; ".join(f"{m} {v['lift10']}/{v['p50']}/{v['p20']}, {v['kept_weight_weighted']:.1f}, {v['first200_lift10']}, "
                           f"{v['b25_lift10']}" for m, v in res["flags"].items() if "lift10" in v))
    chk("(a) the counts equal the options note's blind recount (lift: l31i 174, l3i 202, mi 78, mn 257, ms 137; P >= 0.5: 75, 107, "
        "22, 127, 78)",
        [res["flags"][m]["lift10"] for m in ("l31i", "l3i", "mi", "mn", "ms")] == [174, 202, 78, 257, 137] and
        [res["flags"][m]["p50"] for m in ("l31i", "l3i", "mi", "mn", "ms")] == [75, 107, 22, 127, 78])
    chk("(a) no flag fires on the 180 matches of 2025-26 in any model, nor on 2019-20 in the two base models that know no scores",
        all(res["flags"][m]["b25_lift10"] == 0 for m in FLAG_OF) and all(res["flags"][b]["lift10_2019_20"] == 0 for b in ("q7b", "o7b")),
        "largest 2025-26 lift " + ", ".join(f"{m} {res['flags'][m]['b25_max_lift']:.3f}" for m in FLAG_OF))
    offg = [k for k in order["19"] if max(int(z) for z in meta["19"][k]["score"].split("-")) > 5]
    chk("(a) the three off-grid matches (1-6, 8-0, 0-9) are kept by every flag (their lift is 0 by construction)",
        len(offg) == 3 and all(not FL[m]["lift10"][0][order["19"].index(k)] for m in FL for k in offg))
    for m in ("l3i", "l31i"):
        a = load_audit_lift(AUDIT_TAGS[m], order, meta)
        fa = np.nan_to_num(a["lift"], nan=0.0)[:200] >= LIFT_MIN
        fr = FL[m]["lift10"][0][:200]
        agree = float((fa == fr).mean())
        chk(f"(a) the stored first-200 grids flag the same matches as rv37 for {m} (at least 0.95 agreement; they differ by card "
            "rounding only)", agree >= 0.95, f"agreement {agree:.3f} ({int(fa.sum())} against {int(fr.sum())} flagged)")
    for m in ("g2i", "g3i", "l70i"):
        a = load_audit_lift(AUDIT_TAGS[m], order, meta)
        fa = np.nan_to_num(a["lift"], nan=0.0)[:200] >= LIFT_MIN
        res["flags"][m] = {"lift10_first_200": int(fa.sum()), "kept_first_200": int(200 - fa.sum())}
    ok_audit = audit_md5_ok(AUDIT_MD5_FILE)
    chk("(a) the six stored grids of Gemma-2-9B, Gemma-3-12B and the 70B equal restore_map.tsv.gz's md5 (pinned line file)", ok_audit)
    lines.append("FLAGS from the stored grids, first 200 of 2019-20 (md5-checked against the restore map: " + str(ok_audit) + "): " +
                 "; ".join(f"{m} {res['flags'][m]['lift10_first_200']} flagged, {res['flags'][m]['kept_first_200']} kept"
                           for m in ("g2i", "g3i", "l70i")))
    chk("(b) the interval code is the pinned analysis/r18_s.py", md5(HERE / "r18_s.py") == PINS[HERE / "r18_s.py"])
    # ---- (b) the estimator against the paper's own path (r18_s.spec + t_based) on made-up runs --------------------------------
    rng = np.random.default_rng(41)
    ids200 = [int(k) for k in order["19"][:200]]

    def runs_of(Xm):
        return [{k: {"g": (1, 1) if x else (0, 0), "gt": (1, 1)} for k, x in zip(ids200, row)} for row in Xm]
    A = (rng.random((5, 200)) < 0.3).astype(float)
    B = (rng.random((3, 200)) < 0.1).astype(float)
    S, inf = r18_s.spec([(1, "a", "test_known19", runs_of(A)), (-1, "b", "test_known19", runs_of(B))], "exact")
    pt = sum(c * m_.mean() for c, _, _, m_ in S)
    ref_t = r18_s.t_based(S, inf, pt)
    info200 = {"y19": (200, info["y19"][1][:200], info["y19"][2][:200], info["y19"][3])}
    mine200 = estimate([Term(1, "a", "19", A), Term(-1, "b", "19", B)], info200)
    chk("(b) this file's estimator equals the paper's r18_s.spec + t_based (point, 95% interval, p; 200 matches, 5 and 3 seeds)",
        abs(mine200["point"] - 100 * pt) < 1e-9 and all(abs(a - b) < 1e-9 for a, b in zip(mine200["ci95"], ref_t["ci95"])) and
        abs(mine200["p"] - ref_t["p"]) < 1e-12,
        f"{mine200['point']:.4f} {[round(float(x), 4) for x in mine200['ci95']]} against {100 * pt:.4f} "
        f"{[round(float(x), 4) for x in ref_t['ci95']]}")
    w200 = np.zeros(380)
    w200[:200] = 1
    A380, B380 = np.zeros((5, 380)), np.zeros((3, 380))
    A380[:, :200], B380[:, :200] = A, B
    w380 = estimate([Term(1, "a", "19", A380, w200), Term(-1, "b", "19", B380, w200)], info)
    chk("(b) a subset mean taken through weights on all 380 equals the plain mean (point exactly; 95% width within 2%)",
        abs(w380["point"] - mine200["point"]) < 1e-9 and
        abs((w380["ci95"][1] - w380["ci95"][0]) / (mine200["ci95"][1] - mine200["ci95"][0]) - 1) < 0.02,
        f"{[round(x, 3) for x in w380['ci95']]} against {[round(x, 3) for x in mine200['ci95']]}")
    ww = FL["l3i"]["weighted"][1]
    Xw = (rng.random((5, 380)) < 0.3).astype(float)
    ew = estimate([Term(1, "l3i", "19", Xw, ww)], info)
    chk("(b) the weighted backtest's point equals the weighted mean (weights 1 - P(true))",
        abs(ew["point"] - 100 * float((Xw.mean(0) * ww).sum() / ww.sum())) < 1e-9)
    # ---- (c) exact planted answers: known values, zero widths, the centring, one flag moved -----------------------------------
    fl = {m: FL[m]["lift10"][0] for m in COUNTED}
    know = {m: (np.tile(fl[m].astype(float), (5, 1)), np.zeros((5, 380))) for m in COUNTED}
    ref0 = {r: (np.zeros((3, 380)), np.zeros((3, 380))) for r in REF}
    keep = {m: (full, FL[m]["lift10"][1]) for m in COUNTED}
    e0 = analyse(know, ref0, keep, info)
    want_fi = 100 * np.mean([fl[m].mean() for m in COUNTED])
    chk("(c) exact: right on every flagged match and nowhere else -> FI = the mean flagged share, RI = 0 with a zero-width "
        "interval, DR = FI, reading 'removes'",
        abs(e0["FI"]["point"] - want_fi) < 1e-9 and e0["RI"]["point"] == 0.0 and e0["RI"]["ci95"] == [0.0, 0.0] and
        abs(e0["DR"]["point"] - want_fi) < 1e-9 and e0["reading"] == "removes",
        f"FI {e0['FI']['point']:.4f} (want {want_fi:.4f}), RI {e0['RI']['point']} {e0['RI']['ci95']}, DR {e0['DR']['point']:.4f}, "
        f"'{e0['reading']}'")
    kc = {m: (np.ones((5, 380)), np.ones((5, 380))) for m in COUNTED}
    ec = analyse(kc, ref0, keep, info)
    ecb = analyse(kc, ref0, keep, info, centred=False)
    chk("(c) exact: right on every match in both seasons -> RI = 0 with a zero-width interval; broken on purpose, the same RI "
        "without the centring gets a non-zero width (caught)",
        ec["RI"]["point"] == 0.0 and ec["RI"]["ci95"] == [0.0, 0.0] and ecb["RI"]["ci95"][1] - ecb["RI"]["ci95"][0] > 0.5,
        f"centred {ec['RI']['ci95']}, uncentred {[round(x, 2) for x in ecb['RI']['ci95']]}")
    j = int(np.where(fl["l3i"])[0][0])
    w1 = FL["l3i"]["lift10"][1].copy()
    w1[j] = 1.0
    e1 = analyse(know, ref0, {**keep, "l3i": (full, w1)}, info)
    want = 0.5 * 100 / (380 - fl["l3i"].sum() + 1)
    chk("(c) one flag moved on purpose (a flagged hit put back among l3i's kept matches) moves the pooled RI by exactly "
        "50 / (kept + 1) points", abs(e1["RI"]["point"] - want) < 1e-9, f"{e1['RI']['point']:.6f} against {want:.6f}")
    # a model scored on the first 200 of each season only (rv22's Mistral-Nemo, Gemma, the 70B): weights on all 380 against the
    # same computation on 200-match arrays
    first = np.array([i < 200 for i in range(380)], dtype=float)
    flm = FL["mn"]["lift10"][0]
    rg = np.random.default_rng(_seed("first200"))
    K19, K25 = (rg.random((3, 380)) < 0.4).astype(float) * first, (rg.random((3, 380)) < 0.1).astype(float) * first
    Rf = {r: ((rg.random((3, 380)) < 0.09).astype(float), (rg.random((3, 380)) < 0.1).astype(float)) for r in REF}
    e380 = analyse({"mn": (K19, K25)}, Rf, {"mn": (first, first * ~flm)}, info, w25={"mn": first})

    def sub_info(s):
        ks = order[s][:200]
        names = sorted({c for k in ks for c in clubs[s][k]})
        ix = {c: i for i, c in enumerate(names)}
        return (200, np.array([ix[clubs[s][k][0]] for k in ks]), np.array([ix[clubs[s][k][1]] for k in ks]), len(names))
    i200 = {"y19": sub_info("19"), "y25": sub_info("25")}
    e200 = analyse({"mn": (K19[:, :200], K25[:, :200])}, {r: (a[:, :200], b[:, :200]) for r, (a, b) in Rf.items()},
                   {"mn": (np.ones(200), (~flm[:200]).astype(float))}, i200)
    okf = all(abs(e380[q_]["point"] - e200[q_]["point"]) < 1e-9 and
              abs((e380[q_]["ci95"][1] - e380[q_]["ci95"][0]) / (e200[q_]["ci95"][1] - e200[q_]["ci95"][0]) - 1) < 0.02 for q_ in ("FI", "RI", "DR"))
    chk("(c) a model scored on the first 200 only, through weights on all 380 in both seasons, equals the same analysis on 200-match "
        "arrays (points exactly; 95% widths within 2%)", okf,
        "; ".join(f"{q_} {e380[q_]['point']:.3f} {[round(x, 2) for x in e380[q_]['ci95']]} / {[round(x, 2) for x in e200[q_]['ci95']]}"
                  for q_ in ("FI", "RI", "DR")))
    lv = levels(know, keep, info)
    okl = all(abs(lv[m]["kept_2019_20"]["point"]) < 1e-9 and abs(lv[m]["flagged_2019_20"]["point"] - 100) < 1e-9 and
              lv[m]["n_kept"] == int((~fl[m]).sum()) for m in COUNTED)
    chk("(c) the levels table reads the exact planted answers back (kept 0%, flagged 100%, kept counts)", okl)
    # NGK (names gain on the kept matches; review M4): names shown, right on every flagged match and on a quarter of the kept ones;
    # names hidden, right on the flagged ones only; the reference never right -> NGK_m = the planted kept share, pooled their mean
    Aq = {m: every(~fl[m], 0.25) for m in COUNTED}
    showK = {m: (np.tile((fl[m] | Aq[m]).astype(float), (5, 1)), np.zeros((5, 380))) for m in COUNTED}
    hid0 = {**{m: np.tile(fl[m].astype(float), (5, 1)) for m in COUNTED}, **{r: np.zeros((3, 380)) for r in REF}}
    eN = analyse(showK, ref0, keep, info, hidden=hid0)
    want_ngk = 100 * np.mean([Aq[m].sum() / (~fl[m]).sum() for m in COUNTED])
    hidS = {**{m: showK[m][0] for m in COUNTED}, **{r: np.zeros((3, 380)) for r in REF}}
    eN0 = analyse(showK, ref0, keep, info, hidden=hidS)
    refG = {r: (np.tile(Aq["l3i"].astype(float), (3, 1)), np.zeros((3, 380))) for r in REF}   # the reference gains on l3i's quarter
    eNR = analyse({"l3i": showK["l3i"]}, refG, {"l3i": keep["l3i"]}, info, hidden={**hid0, **{r: np.zeros((3, 380)) for r in REF}})
    lvN = levels(showK, keep, info, hidden=hid0)
    chk("(c) NGK exact: names gain on the kept matches = the planted kept share (pooled mean); zero with a zero-width interval when "
        "hidden equals shown; zero when the reference gains as much on the same matches; the kept names-hidden level reads 0",
        abs(eN["NGK"]["point"] - want_ngk) < 1e-9 and eN0["NGK"]["point"] == 0.0 and eN0["NGK"]["ci95"] == [0.0, 0.0] and
        abs(eNR["NGK"]["point"]) < 1e-9 and all(abs(lvN[m]["kept_2019_20_names_hidden"]["point"]) < 1e-9 for m in COUNTED),
        f"NGK {eN['NGK']['point']:.4f} (want {want_ngk:.4f}); hidden = shown {eN0['NGK']['point']} {eN0['NGK']['ci95']}; "
        f"reference gains alike {eNR['NGK']['point']:.2e}")
    # ---- (d) the reading rule on hand-made intervals, every branch ---------------------------------------------------------------
    def q(pt_, c90, c95):
        return {"point": pt_, "ci90": c90, "ci95": c95}
    big = q(20, [12, 28], [10, 30])
    cases = [((big, q(1, [-3, 4], [-4, 5]), q(19, [14, 24], [13, 25])), "removes"),
             ((big, q(8, [4, 12], [3, 13]), q(12, [8, 16], [7, 17])), "reduces"),
             ((big, q(19, [14, 24], [13, 25]), q(1, [-2, 3.9], [-3, 5])), "does not reduce"),
             ((big, q(-8, [-12, -4], [-13, -2]), q(28, [22, 33], [21, 34])), "over-corrects"),
             ((q(2, [-3, 7], [-4, 8]), q(0, [-3, 3], [-4, 4]), q(2, [0, 4], [-1, 5])), "no inflation to remove"),
             ((big, q(4, [-2, 9], [-3, 10]), q(16, [10, 22], [9, 23])), "inconclusive"),
             ((big, q(10, [5, 15], [4, 16]), q(10, [2, 18], [-1, 21])), "inconclusive"),
             ((big, q(1, [-4, 4.99], [-5, 6]), q(1, [-1, 3], [-2, 4])), "does not reduce"),
             # review MINOR 1: a small significant shortfall inside the margin reads "removes" ("removes" is checked first)
             ((big, q(-2, [-4.3, -0.7], [-4.7, -0.3]), q(22, [17, 27], [16, 28])), "removes"),
             ((big, q(-7, [-9.3, -4.7], [-9.7, -4.3]), q(27, [22, 32], [21, 33])), "over-corrects"),
             # review M1's low case from published totals (pooled RI about +4.5)
             ((q(26.5, [21, 32], [20, 33]), q(4.5, [2.4, 6.6], [1.8, 7.2]), q(22, [17, 27], [16, 28])), "reduces")]
    got = [reading(*a) for a, _ in cases]
    chk(f"(d) the reading rule gives the registered reading in each branch ({len(cases)} hand-made cases)", got == [b for _, b in cases],
        str(got))
    vcases = [({"reading": "reduces", "RI": q(10, [7, 13], [6, 14])}, "held"),
              ({"reading": "reduces", "RI": q(7, [3.6, 10.4], [3, 11])}, "failed in part"),
              ({"reading": "reduces", "RI": q(4.5, [2.4, 6.6], [1.8, 7.2])}, "failed"),
              ({"reading": "reduces", "RI": q(5.0, [2.9, 7.1], [2.3, 7.7])}, "failed"),
              ({"reading": "removes", "RI": q(1, [-3, 4], [-4, 5])}, "failed"),
              ({"reading": "does not reduce", "RI": q(19, [14, 24], [13, 25])}, "failed"),
              ({"reading": "over-corrects", "RI": q(-8, [-12, -4], [-13, -2])}, "failed"),
              ({"reading": "inconclusive", "RI": q(4, [-2, 9], [-3, 10])}, "failed in part"),
              ({"reading": "no inflation to remove", "RI": q(0, [-3, 3], [-4, 4])}, "not tested")]
    gotv = [verdict(a) for a, _ in vcases]
    chk(f"(d) P1's verdict map gives the registered verdict in each branch ({len(vcases)} hand-made cases; 'held' needs RI's 95% "
        "interval above +5)", gotv == [b for _, b in vcases], str(gotv))
    # ---- (e) rv38's parser on made-up strings (no answer read) -----------------------------------------------------------------
    F = load_rv38_forms()
    chk("(e) rv38's own parser (pinned md5) reads made-up score-first lines as the held-out repeat needs",
        md5(RV38_FORMS) == RV38_FORMS_MD5 and F.parse("SR", "Score: 2-1\nPrediction: home_win\nReasoning: x", {}) == (2, 1, "home_win")
        and F.parse("SR", "Prediction: home_win\nScore: 2-1", {}) is None and F.parse("SR", " Score: 0-0\nPrediction: draw", {}) == (0, 0, "draw"))
    # ---- (f) planted scenarios with little noise, read against the readings fixed in the registration ---------------------------
    world, P19, P25 = exact_world(order, clubs, REF)
    outs = {}
    for scen in EXPECT:
        kn, rf = exact_scenario(scen, P19, P25, fl, COUNTED, REF)
        e = analyse(kn, rf, keep, info)
        outs[scen] = e
        res["scenarios"][scen] = {q_: {k: e[q_][k] for k in ("point", "ci90", "ci95")} for q_ in ("FI", "RI", "DR", "G")}
        res["scenarios"][scen]["reading"] = e["reading"]
        chk(f"(f) scenario '{scen}' reads '{EXPECT[scen]}'", e["reading"] == EXPECT[scen],
            f"read '{e['reading']}': FI {e['FI']['point']:.1f}, RI {e['RI']['point']:.1f} (90% {e['RI']['ci90'][0]:.1f} to "
            f"{e['RI']['ci90'][1]:.1f}), DR {e['DR']['point']:.1f} (95% {e['DR']['ci95'][0]:.1f} to {e['DR']['ci95'][1]:.1f})")
    cross = [(s, o) for s in EXPECT for o in EXPECT if o != s and outs[o]["reading"] == EXPECT[s]]
    chk("(f) broken on purpose: each scenario's registered reading fails on every scenario planted for another reading",
        not cross, f"{len(cross)} cross-matches")
    # the memory-free reference matters: nobody is ever right after the cutoff; no screen-specific memory on kept matches
    kn, rf = exact_scenario("removes", P19, np.zeros(380), fl, COUNTED, REF)
    e_net = analyse(kn, rf, keep, info)
    e_raw = analyse(kn, rf, keep, info, raw=True)
    chk("(f) broken on purpose: with a harder after-cutoff season for every forecaster, the registered (net) reading stays 'removes' "
        "while a version without the memory-free reference reads otherwise (caught)",
        e_net["reading"] == "removes" and e_raw["reading"] != "removes",
        f"net RI {e_net['RI']['point']:.1f} '{e_net['reading']}'; without the reference RI {e_raw['RI']['point']:.1f} '{e_raw['reading']}'")
    # shuffled flags: the 'removes' forecaster read with flags shuffled among the 380 (same count), 200 shuffles
    kn, rf = exact_scenario("removes", P19, P25, fl, COUNTED, REF)
    rs = np.random.default_rng(_seed("shuffles"))
    drs, rdg = [], Counter()
    for _ in range(200):
        kp = {m: (full, (~rs.permutation(fl[m])).astype(float)) for m in COUNTED}
        e = analyse(kn, rf, kp, info)
        drs.append(e["DR"]["point"])
        rdg[e["reading"]] += 1
    chk("(f) shuffled flags give no change: over 200 shuffles the mean DR is within 1 point of zero and 'does not reduce' is the "
        "commonest reading", abs(np.mean(drs)) < 1.0 and rdg.most_common(1)[0][0] == "does not reduce",
        f"mean DR {np.mean(drs):+.2f} (SD {np.std(drs):.2f}); readings {dict(rdg)}; with the real flags DR = {outs['removes']['DR']['point']:.1f}")
    res["shuffles"] = {"mean_DR": float(np.mean(drs)), "sd_DR": float(np.std(drs)), "readings": dict(rdg)}
    # ---- (g) the no-answer guard itself ------------------------------------------------------------------------------------------
    probe = RERUN / "restore_dec7" / "results_rv22" / "mn" / "one_start" / "known_real_s42__test_known19.json"
    try:
        open(probe).close()
        refused = False
    except PermissionError:
        refused = True
    chk("(g) the guard refuses to open a real forecaster answer file (rv22's Mistral-Nemo, seed 42) before any byte is read", refused)
    # ---- (h) widths and the chance of each reading, on noisy planted answers at the published levels --------------------------
    reps = args.reps

    def noisy(rng_, scen, know_tags, ref_tags, flags, nk, nr, spread):
        w_ = World(rng_, clubs, order, spread=spread)
        kn_, rf_ = {}, {}
        for m in know_tags:
            lf_, lk, l25 = scenario_levels(scen, m, int(flags[m].sum()), ref_tags)
            kn_[m] = plant(rng_, w_, nk, None, l25, flagged=flags[m], lev_flag=lf_, lev_kept=lk)
        for r in ref_tags:
            rf_[r] = plant(rng_, w_, nr, LEVELS[r][0], LEVELS[r][1])
        return kn_, rf_, {m: (full, (~flags[m]).astype(float)) for m in know_tags}
    for label, know_tags, ref_tags, flags, nk, nr in (
            ("counted: l3i + l31i (5 seeds); reference q7i, q14i, q3, o7i (3 seeds)", COUNTED, REF, fl, 5, 3),
            ("held-out: rv38 l3i SR + mn SR (3 seeds); reference q7i SR, o7i SR (3 seeds)", ("l3i_sr", "mn_sr"), ("q7i_sr", "o7i_sr"),
             {"l3i_sr": FL["l3i"]["lift10"][0], "mn_sr": FL["mn"]["lift10"][0]}, 3, 3)):
        res["chances"][label], res["widths"][label] = {}, {}
        for scen in ("removes", "reduces5", "reduces7.5", "reduces10", "reduces15", "does_not_reduce", "over_corrects"):
            for spread in (2.0, 1.0):
                cnt, vcnt, hw = Counter(), Counter(), defaultdict(list)
                rr = np.random.default_rng(_seed(label, scen, spread))
                for _ in range(reps):
                    kn_, rf_, kp_ = noisy(rr, scen, know_tags, ref_tags, flags, nk, nr, spread)
                    e = analyse(kn_, rf_, kp_, info)
                    cnt[e["reading"]] += 1
                    vcnt[verdict(e)] += 1
                    hw["RI_90_half"].append((e["RI"]["ci90"][1] - e["RI"]["ci90"][0]) / 2)
                    hw["DR_95_half"].append((e["DR"]["ci95"][1] - e["DR"]["ci95"][0]) / 2)
                    hw["FI_95_half"].append((e["FI"]["ci95"][1] - e["FI"]["ci95"][0]) / 2)
                    hw["RI_point"].append(e["RI"]["point"])
                    hw["FI_point"].append(e["FI"]["point"])
                key = f"{scen} (spread {spread})"
                res["chances"][label][key] = {r: cnt[r] / reps for r in READINGS if cnt[r]}
                res["chances"][label][key]["verdict"] = {v: vcnt[v] / reps for v in VERDICTS if vcnt[v]}
                res["widths"][label][key] = {k: float(np.median(v)) for k, v in hw.items()}
                lines.append(f"CHANCES {label} | {key}: " + ", ".join(f"{r} {cnt[r] / reps:.2f}" for r in READINGS if cnt[r]) +
                             " | P1 verdict " + ", ".join(f"{v} {vcnt[v] / reps:.2f}" for v in VERDICTS if vcnt[v]) +
                             f" | median half-widths RI 90% {np.median(hw['RI_90_half']):.2f}, DR 95% {np.median(hw['DR_95_half']):.2f},"
                             f" FI 95% {np.median(hw['FI_95_half']):.2f}; mean FI {np.mean(hw['FI_point']):.1f}, mean RI {np.mean(hw['RI_point']):.2f}")
    # ---- the guard's record ------------------------------------------------------------------------------------------------------
    opened_rerun = sorted({p for p in GUARD["opened"] if p.startswith(str(RERUN) + os.sep)})
    chk("(g) every file opened under rerun/ is on the no-answer list (four prompt files, stored base-model grids, rv38's parser)",
        all(p in GUARD["allow"] or p == str(RV38_FORMS.resolve()) for p in opened_rerun), f"{len(opened_rerun)} files")
    res["guard"] = {"opened_under_rerun": [str(Path(p).relative_to(ROOT)) for p in opened_rerun],
                    "refused": [str(Path(p).relative_to(ROOT)) for p in GUARD["refused"]]}
    res["checks"] = [{"name": n, "pass": ok, "detail": d} for n, ok, d in checks]
    res["code_md5"] = md5(Path(__file__))
    for l in lines:
        print(l)
    nfail = sum(not ok for _, ok, _ in checks)
    print(f"PLANTED TEST: {len(checks) - nfail} passed, {nfail} failed ({'PASS' if nfail == 0 else 'FAIL'}); "
          f"analysis/rv41_s.py md5 {res['code_md5']}; reps {reps}")
    print("Files opened under rerun/:", ", ".join(res["guard"]["opened_under_rerun"]))
    print("Refused (by design, check g):", ", ".join(res["guard"]["refused"]))
    if args.out:
        GUARD["on"] = False
        Path(args.out).write_text(json.dumps(res, indent=1, sort_keys=True, default=float))
        print("wrote", args.out)
    return 0 if nfail == 0 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planted", action="store_true")
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--out")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--json", default=str(HERE / "rv41_s.json"))
    ap.add_argument("--rv38")
    ap.add_argument("--rv38-prompts")
    ap.add_argument("--rv38-batch-reads", help="comma-separated batch-read JSONs of rv38 (K6)")
    ap.add_argument("--rv22")
    ap.add_argument("--audit-md5")
    ap.add_argument("--checks-only", action="store_true")
    ap.add_argument("--dry-fake", action="store_true")
    ap.add_argument("--compare-with")
    a = ap.parse_args()
    try:
        if a.planted:
            return planted(a)
        if a.run:
            need(a.repo is not None, "--run needs --repo")
            need((a.rv38 is None) == (a.rv38_prompts is None) == (a.rv38_batch_reads is None),
                 "--rv38, --rv38-prompts and --rv38-batch-reads go together")
            need(not (a.checks_only and a.dry_fake), "--checks-only and --dry-fake are separate runs")
            need(a.rv38 is None or a.dry_fake or a.checks_only or a.compare_with, "the second pass (--rv38) needs --compare-with FIRST.json")
            need(a.rv38 is None or a.dry_fake or a.checks_only or Path(a.json).resolve() != (HERE / "rv41_s.json").resolve(),
                 "the second pass writes its own file (analysis/rv41_s_heldout.json), never the first pass's")
            return run(a)
    except Refuse as e:
        print("REFUSED:", e)
        return 3
    ap.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
