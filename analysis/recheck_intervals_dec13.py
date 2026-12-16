"""Recheck of the planted-memory intervals with the centred group-difference variance (Dec 13, 2026). POST HOC, NOT REGISTERED.
CPU, laptop, seconds. Written after the harsh blind reviews of Dec 13 (notes/review_harsh_methods_dec13.md T7 and section 5.6;
notes/review_harsh_significance_dec13.md section 7.4; notes/review_harsh_finance_dec13.md W7), which ask whether the uncentred
weighting that made the paper's COVID intervals too wide (notes/results_dec7_per_match.md, (b)) also feeds the planted-memory
intervals and could flip a registered verdict (rv31's +12.3 [-0.3, +25.0]).

    nice -n 10 python3 -I -B analysis/recheck_intervals_dec13.py --repo ~/IdeaProject/clean-repos/football-llm-scaling

The bug. rv12_s.club_v on per-match values weighted +n/n_A (group A) and -n/n_B (group B) gives the right point, mean(A) - mean(B),
but r18_s.dyadic then centres the weighted values on their overall mean instead of each group's own mean, which adds about
level^2 (1/n_A + 1/n_B) to the club variance. The fix (analysis/permatch_dec7.py, group_diff, centered=True; copied in
analysis/rv42a_s.py) centres each value on its own group's per-seed mean before weighting and adds back the per-seed point, so
the point and the seed term stay the same. group_diff below is a copy of permatch_dec7.main's (lines 234-275).

Which outputs use the faulty pattern (found by grep inside analysis/ for vals(..., w=w) and +-2 weights; see the note):
  rv14p_s.json  halves.<model>.contrast  (seven never-planted main arms: 2019-20 shown minus hidden, planted half minus unplanted)
  rv14p_s.json  planted.contrast         (rv14's planted Qwen2.5-7B arm, same contrast)
  rv31_s.json   P.contrast               (rv31's planted arm P, same contrast)
  rv29p_s       planted_arm.contrast     (no output: rv29 stopped at its gate and no forecaster arm ran)
  rv12_s.json   twins r13.covid.<model>  (the original case; already recomputed in analysis/permatch_dec7.json, b_covid)
Not affected (no group weights: one set of matches per season, so centring on the overall mean is the correct one):
  every half's names gain (the registered S1 and S2 of rv14, rv29 and rv31: club_t on the half's rows), "whole",
  "*_minus_never_planted", P_minus_S, the 2025-26 costs. rv42a_s.json's A5 contrasts already use the centred code.

Inputs: only the one-start answer files restored into rerun/restore_dec7/ (the planted rounds' answers in rv42_partA/, the main
arms in rerun/), read through analysis/rv42_s.py's setup(), which refuses any path outside that folder and checks every file's
md5 against the restore manifests (RESTORE_MANIFEST_rv42a.tsv added here, as rv42a_s.py does).

Known-answer checks (run first; any failure prints, writes nothing, exits 1):
  R1  rv14p_s.halves() on the restored files reproduces rv14p_s.json "halves" (every value, 1e-9): the old intervals.
  R2  rv29p_s.planted_arm() on the restored rv14 planted arm reproduces rv14p_s.json "planted" (1e-9).
  R3  rv29p_s.planted_arm() on the restored rv31 P arm reproduces rv31_s.json "P" (1e-9).
  R4  group_diff(centered=False) equals the old club_v contrast (point, ci95, p, df) for every contrast rechecked (1e-9): the
      centring is the only change.
  R5  permatch_dec7's K11: a constant and a step contrast give their exact value with a zero-width interval centred and a
      non-zero width uncentred.
  R6  Independent check of the centred variance: for every contrast, the centred match-level (independent-matches) SE from
      r18_s.dyadic equals the textbook Welch two-sample SE of the seed-averaged per-match values within 2%; and 5,000 random
      re-splits of the 200 matches into two halves of 100 (seed 20261213) give a spread of the contrast within 30% of the
      centred match-level SE (they need not agree closely: the shuffle also moves club structure).
Writes analysis/recheck_intervals_dec13.json (never overwritten). Label everywhere: "post hoc, not registered".
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
RES = (ROOT / "rerun" / "restore_dec7").resolve()
PA = RES / "rv42_partA"
OUT = HERE / "recheck_intervals_dec13.json"
LABEL = "post hoc, not registered"
T19, M19, T25, M25 = "test_known19", "test_known19_mask", "test_known25", "test_known25_mask"
PINS = {  # the same files rv42a_s.py pinned on Dec 9, plus the outputs compared here
    "analysis/r18_s.py": "ecada3de70f59962c526e043b8f8d57a",
    "analysis/rv12_s.py": "edadc3a33e0f3d388d4c76bfb74071f7",
    "analysis/rv14p_s.py": "3e5c9fff941c54c0a1665e61a5047c0f",
    "analysis/rv29p_s.py": "c32b7eabde51883a4d7d14b2f7ab621d",
    "analysis/rv31_s.py": "779cbec99029a3966ee9998dea02e0d9",
    "analysis/rv42_s.py": "1dfcfebe831c4d4387951765d9ddb738",
    "analysis/permatch_dec7.py": "ee344ca83bfc8ac249d12187b80448a9",
    "analysis/rv14p_s.json": "d6227f24f20e4448d1ef79bc25414abf",
    "analysis/rv31_s.json": "5a9a83acbdb951301c2c65e4aa74fd80",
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


def walk(a, b, path, bad, tol=1e-9):
    """Every value of b (the stored record) must equal a's."""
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    need(not OUT.exists(), f"{OUT} exists; never overwritten")
    for rel, m in PINS.items():
        need(md5(ROOT / rel) == m, f"{rel} changed since Dec 9 (md5 {m})")

    import rv42_s
    E = rv42_s.setup(args.repo)
    n_before = len(E.manifest)
    for line in open(RES / "RESTORE_MANIFEST_rv42a.tsv"):
        x = line.rstrip("\n").split("\t")
        if x[0] == "restored":
            need(x[1].startswith("rv42_partA/") and len(x[3]) == 32, f"manifest row {x}")
            E.manifest[x[1]] = x[3]
    need(len(E.manifest) == n_before + 36, "RESTORE_MANIFEST_rv42a.tsv must add 36 rows")
    np, r10_s, r18_s, rv11_s = E.np, E.r10_s, E.r18_s, E.rv11_s
    import r14_s
    import rv12_s
    import rv14p_s
    import rv29p_s
    rv29p_s.load_rows = rv14p_s.load_rows = E.load_rows  # every planted-round read goes through the guard too
    keys_of = r14_s.keys_of

    def group_diff(terms, A, f=None, centered=True, raw=False):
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
        hx = f or (lambda r: float(r10_s.hit(r, "exact")))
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
        if raw:
            return S, info, keys, INA
        point = sum(c * m.mean() for c, _, _, m in S)
        x = r18_s.t_based(S, info, point)
        return {"point": 100 * float(point), "ci95": x["ci95"], "ci90": x["ci90"], "p": x["p"], "df": x["df"], "se": x.get("se"),
                "se_club": x["se_club"], "se_seed": x["se_seed"], "n_A_B": nA}

    planted, unplanted = rv14p_s.split()
    A = set(planted)
    hit = lambda r: float(r10_s.hit(r, "exact"))
    out = {"label": LABEL, "status": "POST HOC, NOT REGISTERED: a recheck of printed or stored intervals after the Dec 13 harsh reviews",
           "code_md5": md5(__file__), "definitions": __doc__, "pins": PINS, "known_answer": {}}
    KA = out["known_answer"]

    # ------------------------------------------------------------------------------------------------- R1-R3: the old values
    halves_old = json.loads(json.dumps(rv14p_s.halves(planted, unplanted), default=float))
    J14 = json.load(open(HERE / "rv14p_s.json"))
    bad = []
    walk(halves_old, J14["halves"], "halves", bad)
    KA["R1_rv14p_halves_reproduced"] = check("R1", not bad, f"{bad[:5]}")
    print("R1 rv14p_s.json halves reproduced from the restore:", not bad, bad[:3], flush=True)

    def load_planted(d):
        return {x: [{r["match"]: r for r in E.load_rows(d / f"known_real_s{s}__{x}.json", f"{r10_s.P7}/{x}.jsonl", E.parse)}
                    for s in (42, 43, 44)] for x in (T19, M19, T25, M25)}

    rv14 = load_planted(PA / "rv14" / "results" / "q7p")
    P31 = load_planted(PA / "rv31" / "results" / "q7p")
    bad = []
    walk(json.loads(json.dumps(rv29p_s.planted_arm(rv14, planted, unplanted), default=float)), J14["planted"], "planted", bad)
    KA["R2_rv14p_planted_reproduced"] = check("R2", not bad, f"{bad[:5]}")
    print("R2 rv14p_s.json planted reproduced:", not bad, flush=True)
    J31 = json.load(open(HERE / "rv31_s.json"))
    bad = []
    walk(json.loads(json.dumps(rv29p_s.planted_arm(P31, planted, unplanted), default=float)), J31["P"], "P", bad)
    KA["R3_rv31_P_reproduced"] = check("R3", not bad, f"{bad[:5]}")
    print("R3 rv31_s.json P reproduced:", not bad, flush=True)

    # ----------------------------------------------------------------------------------- the contrasts to recheck, with inputs
    jobs = {}
    for tag in rv14p_s.MODELS:
        r, seeds = rv11_s.pl_runs(tag)
        ix = [i for i, s in enumerate(seeds) if s in (42, 43, 44)]
        need(len(ix) == 3, f"{tag}: seeds {seeds}")
        jobs[f"rv14p.halves.{tag}"] = ({t: [rs[i] for i in ix] for t, rs in r.items()}, J14["halves"][tag]["contrast"])
    jobs["rv14p.planted_arm"] = (rv14, J14["planted"]["contrast"])
    jobs["rv31.P"] = (P31, J31["P"]["contrast"])

    def terms_of(R):
        return [(1.0, "kr", T19, R[T19]), (-1.0, "kr", M19, R[M19])]

    # ------------------------------------------------------------------------------------------------ R4: centring the only change
    w2 = {**{k: 2.0 for k in planted}, **{k: -2.0 for k in unplanted}}
    r4 = {}
    for name, (R, stored) in jobs.items():
        old_clubv = rv12_s.slim(rv12_s.club_v([(1.0, "kr", T19, rv12_s.vals(R[T19], hit, w=w2)),
                                               (-1.0, "kr", M19, rv12_s.vals(R[M19], hit, w=w2))]))
        gu = group_diff(terms_of(R), A, centered=False)
        ok = all(abs(gu[k] - old_clubv[k]) <= 1e-9 for k in ("point", "p", "df")) and \
            all(abs(x - y) <= 1e-9 for x, y in zip(gu["ci95"], old_clubv["ci95"]))
        ok = ok and abs(old_clubv["point"] - stored["point"]) <= 1e-9 and all(abs(x - y) <= 1e-9 for x, y in zip(old_clubv["ci95"], stored["ci95"]))
        r4[name] = check("R4", ok, f"{name}: group_diff(uncentred) {gu['point']} {gu['ci95']} vs club_v {old_clubv['point']} {old_clubv['ci95']} vs stored {stored['ci95']}")
    KA["R4_uncentred_equals_old_code"] = r4
    print("R4 group_diff(centered=False) equals the old club_v and the stored value:", all(r4.values()), flush=True)

    # ------------------------------------------------------------------------------------------------------- R5: synthetic K11
    k11 = {}
    base = jobs["rv14p.planted_arm"][0][T19]
    for nm, val, want in (("constant", lambda k: 0.3, 0.0), ("step", lambda k: 1.0 if k in A else 0.0, 100.0)):
        runs = [{k: val(k) for k in run} for run in base]
        gc = group_diff([(1.0, "x", T19, runs)], A, f=lambda v: v)
        gu = group_diff([(1.0, "x", T19, runs)], A, f=lambda v: v, centered=False)
        ok = abs(gc["point"] - want) < 1e-9 and all(abs(x - want) < 1e-9 for x in gc["ci95"]) and gu["ci95"][1] - gu["ci95"][0] > 1.0
        k11[nm] = {"want": want, "centred": [gc["point"], gc["ci95"]], "uncentred": [gu["point"], gu["ci95"]], "ok": check("R5", ok, nm)}
    KA["R5_K11_synthetic"] = k11
    print("R5 synthetic centring check:", all(v["ok"] for v in k11.values()), flush=True)

    # -------------------------------------------------------------------- the recheck itself, with R6's independent variance check
    rng = np.random.default_rng(20261213)
    res = {}
    r6 = {}
    for name, (R, stored) in jobs.items():
        new = group_diff(terms_of(R), A)
        old = group_diff(terms_of(R), A, centered=False)
        S, info, keys, INA = group_diff(terms_of(R), A, raw=True)
        _, iid = r18_s.dyadic(S, info)
        ks = keys["test_known19"]
        X = np.array([[hit(run[k]) for k in ks] for run in R[T19]]) - np.array([[hit(run[k]) for k in ks] for run in R[M19]])
        y = X.mean(0)  # seed-averaged shown-minus-hidden hit, per match
        ina = INA["test_known19"]
        welch = math.sqrt(y[ina].var(ddof=1) / ina.sum() + y[~ina].var(ddof=1) / (~ina).sum())
        perm = []
        for _ in range(5000):
            s = rng.permutation(len(y))[:100]
            m = np.zeros(len(y), bool)
            m[s] = True
            perm.append(y[m].mean() - y[~m].mean())
        psd = float(np.std(perm, ddof=1))
        ok1 = abs(math.sqrt(iid) / welch - 1) < 0.02
        ok2 = abs(psd / math.sqrt(iid) - 1) < 0.30
        r6[name] = {"match_level_se_centred": 100 * math.sqrt(iid), "welch_se": 100 * welch, "resplit_sd": 100 * psd,
                    "ok": check("R6", ok1 and ok2, f"{name}: iid {math.sqrt(iid)} welch {welch} resplit {psd}")}
        lvl = {h: 100 * float(y[m].mean()) for h, m in (("planted_half", ina), ("unplanted_half", ~ina))}
        e = {"stored": {k: stored[k] for k in ("point", "ci95", "p", "df", "se_club", "se_seed") if k in stored},
             "uncentred_recomputed": old, "centred": new,
             "width_ratio_old_over_new": (old["ci95"][1] - old["ci95"][0]) / (new["ci95"][1] - new["ci95"][0]),
             "ci95_excludes_zero": {"old": bool(old["ci95"][0] > 0 or old["ci95"][1] < 0), "new": bool(new["ci95"][0] > 0 or new["ci95"][1] < 0)},
             "shown_minus_hidden_2019_20_by_half": lvl}
        e["excludes_zero_changed"] = e["ci95_excludes_zero"]["old"] != e["ci95_excludes_zero"]["new"]
        res[name] = e
    KA["R6_independent_variance"] = r6
    print("R6 centred match-level SE = Welch (2%), re-split spread within 30%:", all(v["ok"] for v in r6.values()), flush=True)

    # ----------------------------------------------------------------------------------- the registered rules: what they read
    reg = {}
    for name, rec in (("rv14", J14["planted"]), ("rv31", J31["P"])):
        reg[name] = {"S1_planted_half": {"point": rec["planted"]["point"], "ci95": rec["planted"]["ci95"]},
                     "S2_unplanted_half": {"point": rec["unplanted"]["point"], "ci95": rec["unplanted"]["ci95"]},
                     "rule": rec["rule"],
                     "uses_group_weights": False,
                     "why_unaffected": "S1 and S2 are club_t on one half's 2019-20 rows (and all 200 2025-26 rows); each season's "
                                       "per-match contrast is unweighted, so r18_s.dyadic's centring on its own mean is the correct one"}
    reg["rv29"] = {"available": False, "why": "the round stopped at its gate; no forecaster arm ran, so rv29p_s.py never wrote an output"}
    out["registered_rules"] = reg
    out["contrasts"] = res

    if FAILS:
        print("FAILED CHECKS, nothing written:")
        for f in FAILS:
            print("  ", f)
        sys.exit(1)
    need(all(RES in Path(p).parents for p in E.read), "a file outside rerun/restore_dec7 was read")
    out["files_read"] = {"answer_files_md5_checked": len(E.read)}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    for name, e in res.items():
        print(f"{name:24s} stored {e['stored']['point']:+6.1f} [{e['stored']['ci95'][0]:+6.1f}, {e['stored']['ci95'][1]:+6.1f}]"
              f"  centred [{e['centred']['ci95'][0]:+6.1f}, {e['centred']['ci95'][1]:+6.1f}]  ratio {e['width_ratio_old_over_new']:.2f}"
              f"  excl0 {e['ci95_excludes_zero']['old']}->{e['ci95_excludes_zero']['new']}")
    print("wrote", OUT, "| answer files read (md5-checked):", len(E.read))


if __name__ == "__main__":
    try:
        main()
    except Refused as e:
        print("REFUSED:", e)
        sys.exit(1)
