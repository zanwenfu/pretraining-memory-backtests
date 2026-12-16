"""The hide-the-names remedy's own error band (Dec 13, 2026). POST HOC, NOT REGISTERED. CPU, laptop, seconds.

Written after notes/review_harsh_methods_dec13.md (T1) and notes/review_harsh_significance_dec13.md (weakness 7), which argue that
every remedy bound (rv42 P-B +4.2, rv43 P-L +1.3) assumes that the honest accuracy of the target changes between the two seasons as the
memory-free reference's does ("parallel change"), and that on memory-free models the method's own error is 3-6 points ("one model
without memory used against another: -5.8 to +5.8", notes/results_dec7_leakage_adjusted.md, section 3), as large as the 5-point margin.

    nice -n 10 python3 -I -B analysis/remedy_error_band_dec13.py --repo ~/IdeaProject/clean-repos/football-llm-scaling

The contrast. L = (target's exact-score accuracy, names hidden, season 1 minus season 2) minus the same for the memory-free reference
(Qwen2.5-7B, Qwen2.5-14B, Qwen3-8B, OLMo-2-7B, equal weights), the registered measure of rv42 (L_B) and rv43 (L_L) and of rv42 Part A
(A1). Intervals: the paper's club-aware t interval (r18_s.spec and t_based through rv42_s.setup's club); one-sided 95% upper bound =
upper end of the 90% interval, as registered.

What this computes, for each design (the match sets the remedy results use, plus two placebo designs):
  own_change   each memory-free model's own names-hidden change (season 1 minus season 2), with its interval.
  pairs        one memory-free model's change minus another's (6 pairs), with intervals: "one model used against another".
  loo          the placebo: each memory-free model in turn as the target, the other three as the reference (weights 1/3), with the
               interval and the reading rv42's P-B rule would give it (it has no memory, so the right reading is "held").
  loo_seed     the same placebo for each seed of the stand-in target alone (reference: all seeds).
  heterogeneity  how much the four models' honest changes really differ, beyond sampling noise: tau^2 (points^2) by the Q-profile
               method (a random-effects estimate for correlated estimates; Viechtbauer 2007), using the club-aware covariance of the
               four changes (Cov = (V_a + V_b - V_(a-b)) / 2 from the pairs' variances); tau = 0 means the spread is what sampling
               alone gives. Q(tau^2) = (C d)' [C (S + tau^2 I) C']^-1 (C d), C three contrasts; tau^2 solves Q = 3 (point) and
               Q = chi2_3(0.025) (upper 95% end); normal approximation (the club-aware terms have about 15-25 degrees of freedom).
Designs, names hidden: rv42_PB_180 (the other 180 of 2019-20 and 2025-26; rv42 P-B's matches), partA_380 and partA_200 (rv42 Part A),
rv43_PL (2020-21 and 2023-24; rv43 P-L's matches), and post_2324_2526 (2023-24 against 2025-26: both after Llama-3-8B's cutoff, a
placebo in the target itself). Names shown (for comparison with the review's +-5.8): shown_200 and shown_380 (2019-20 and 2025-26).

Then, for the registered targets: reference_swap (the target's L with each single memory-free model, and with each set of three, as
the reference) and band (the one-sided 95% bound with a systematic term added: point + t_0.95(df) sqrt(se^2 + tau^2 (1/k + 1/4)),
k = number of target models, at tau-hat and at tau's upper 95% end). Also rv41's registered remainder RI (read from rv41_s.json,
names shown, two Llamas): its lower 95% end with the same band (shown_380's tau), against P1's +5.
--replace-own lets a rerun replace this script's own earlier output (checked by its status line), never any other file.

Known-answer checks (run first; any failure prints, writes nothing, exits 1):
  E1  rv42_s.json b.v1_180 (L_B) reproduced: point, ci95, ci90 (1e-9).      E2  rv43_s.json l.l_200 (L_L) reproduced (1e-9).
  E3  rv42a_s.json a1.pool5.v1_380 and a1.<model>.v1_380 for the six knowing models reproduced (1e-9).
  E4  analysis/leakage_adjusted_dec7.json's memory-free "naive" drops (names shown, 200 + 200) equal own_change on shown_200 to 0.05.
  E5  the Q-profile code on known cases: d = 0 gives tau^2 = 0; S = I and d = (3, -3, 3, -3) gives tau^2 = 11 exactly (Q = 36 / (1 +
      tau^2)); adding +10 to one model's change on real data raises tau-hat (broken on purpose).
  E6  the leave-one-out placebos of a design sum to zero (an identity of the construction).
Writes analysis/remedy_error_band_dec13.json (never overwritten). Label everywhere: "post hoc, not registered".
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
RES = (ROOT / "rerun" / "restore_dec7").resolve()
OUT = HERE / "remedy_error_band_dec13.json"
LABEL = "post hoc, not registered"
MF = ("q7i", "q14i", "q3", "o7i")
KNOW6 = ("l3i", "l31i", "g2i", "g3i", "mi", "l70i")
POOL5 = ("l3i", "l31i", "g2i", "g3i", "mi")
MARGIN = 5.0
T19, M19, T25, M25 = "test_known19", "test_known19_mask", "test_known25", "test_known25_mask"
PINS = {
    "analysis/rv42_s.py": "1dfcfebe831c4d4387951765d9ddb738",
    "analysis/r18_s.py": "ecada3de70f59962c526e043b8f8d57a",
    "analysis/rv42_s.json": None, "analysis/rv43_s.json": "60a2dd4ab796eb97658395260c9dc6ae",
    "analysis/rv42a_s.json": "001090bbc40395f7e5f43f9b2a245536", "analysis/leakage_adjusted_dec7.json": None,
    "analysis/rv41_s.json": None,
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
    return bool(ok)


def same(x, ref, keys=("point", "ci95", "ci90"), tol=1e-9):
    for k in keys:
        a, b = x[k], ref[k]
        if isinstance(b, list):
            if len(a) != len(b) or any(abs(u - v) > tol for u, v in zip(a, b)):
                return False
        elif abs(a - b) > tol:
            return False
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--replace-own", action="store_true", help="replace this script's own earlier output (and nothing else)")
    args = ap.parse_args()
    if OUT.exists():
        need(args.replace_own and json.load(open(OUT)).get("status", "").startswith(
            "POST HOC, NOT REGISTERED: the remedy's own error band"), f"{OUT} exists and is not this script's own output; never overwritten")
    for rel, m in PINS.items():
        if m:
            need(md5(ROOT / rel) == m, f"{rel} changed (md5 {m})")
    import numpy as np
    from scipy import stats

    import rv42_s as R42
    import rv43_s as R43
    E = R43.setup(args.repo)  # rv42_s.setup (restore-only guard, manifest md5s) + rv43_b guard (MD5SUMS_rv43) + 2020-21/2023-24 clubs
    rv11_s = E.rv11_s
    B43 = RES / "rv43_b" / "batch"
    club = E.club

    # ------------------------------------------------------------------------------------------------------------- loading
    pl = {t: rv11_s.pl_runs(t) for t in MF + KNOW6}
    SEEDS = {t: tuple(pl[t][1]) for t in MF + KNOW6}
    for t in MF:
        need(SEEDS[t] == (42, 43, 44), f"{t} seeds {SEEDS[t]}")
    cache = {}

    def runs(tag, test):
        """Version-1 answers of one forecaster on one test, from the restore only."""
        key = (tag, test)
        if key in cache:
            return cache[key]
        s = SEEDS.get(tag, (42, 43, 44))
        if tag == "mn":
            r = R42.mn_runs(E, test)
        elif test in (T19, M19, T25, M25):
            r = pl[tag][0][test]
        elif test.startswith("test_rest"):
            r = E.rest(tag, "known_real", test, s)
        elif test.startswith("test_all"):
            k, q = test.replace("test_all", "test_known"), test.replace("test_all", "test_rest")
            r = E.join(E.known(tag, "known_real", k, s), E.rest(tag, "known_real", q, s))  # as rv42a_s.py builds R380
        elif test in ("test_known20_mask", "test_known23_mask", "test_known20", "test_known23"):
            r = R43.runs(E, B43, tag, test, s)
        else:
            raise Refused(f"no loader for {tag} {test}")
        need(bool(r) and all(len(x) > 0 for x in r), f"{tag} {test}: missing runs")
        cache[key] = r
        return r

    def lterms(targets, refs, t1, t2):
        """(targets' season-1 minus season-2 change, equal weights) minus (refs' change, equal weights)."""
        out = []
        for k in targets:
            out += [(1 / len(targets), k, t1, runs(k, t1)), (-1 / len(targets), k, t2, runs(k, t2))]
        for m in refs:
            out += [(-1 / len(refs), m, t1, runs(m, t1)), (1 / len(refs), m, t2, runs(m, t2))]
        return out

    def slim(x):
        return {k: x[k] for k in ("point", "ci95", "ci90", "p", "df", "se", "se_club", "se_seed") if k in x}

    def reading_pb(x):
        """rv42 P-B's readings (the first that applies; 'not tested' cannot arise here)."""
        up, lo = x["ci90"][1], x["ci95"][0]
        if up < MARGIN and lo > 0:
            return "held, some left"
        if up < MARGIN:
            return "held"
        if lo > 0:
            return "failed"
        return "inconclusive"

    # ------------------------------------------------------------------------------------------------- E1-E3: known answers
    KA = {}
    J42 = json.load(open(HERE / "rv42_s.json"))["b"]["v1_180"]
    x = club(lterms(("mn",), MF, "test_rest19_mask", "test_rest25_mask"))
    KA["E1_rv42_LB"] = check("E1", same(x, J42), f"{slim(x)} vs {J42['point']} {J42['ci95']}")
    J43 = json.load(open(HERE / "rv43_s.json"))["l"]["l_200"]
    x = club(lterms(("l3i",), MF, "test_known20_mask", "test_known23_mask"))
    KA["E2_rv43_LL"] = check("E2", same(x, J43), f"{slim(x)} vs {J43['point']} {J43['ci95']}")
    JA = json.load(open(HERE / "rv42a_s.json"))["a1"]
    e3 = {"pool5": check("E3", same(club(lterms(POOL5, MF, "test_all19_mask", "test_all25_mask")), JA["pool5"]["v1_380"]), "pool5")}
    for t in KNOW6:
        e3[t] = check("E3", same(club(lterms((t,), MF, "test_all19_mask", "test_all25_mask")), JA[t]["v1_380"]), t)
    KA["E3_partA_A1"] = e3
    print("E1 rv42 L_B:", KA["E1_rv42_LB"], "| E2 rv43 L_L:", KA["E2_rv43_LL"], "| E3 Part A A1:", all(e3.values()), flush=True)

    # ------------------------------------------------------------------------------------------------------- Q-profile tau^2
    C = np.array([[1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 1, -1]], dtype=float)
    q_lo, q_hi = stats.chi2.ppf(0.025, 3), stats.chi2.ppf(0.975, 3)

    def qstat(d, S, tau2):
        cd = C @ d
        return float(cd @ np.linalg.solve(C @ (S + tau2 * np.eye(4)) @ C.T, cd))

    def solve(d, S, target):
        if qstat(d, S, 0.0) <= target:
            return 0.0
        lo, hi = 0.0, 1.0
        while qstat(d, S, hi) > target:
            hi *= 2
            need(hi < 1e8, "tau^2 search diverged")
        for _ in range(200):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if qstat(d, S, mid) > target else (lo, mid)
        return (lo + hi) / 2

    def tau(d, S):
        q0 = qstat(d, S, 0.0)
        t2 = solve(d, S, 3.0)
        up = solve(d, S, q_lo)
        lo = solve(d, S, q_hi)
        return {"Q_at_0": q0, "p_homogeneity": float(stats.chi2.sf(q0, 3)), "tau2": t2, "tau": math.sqrt(t2),
                "tau2_ci95": [lo, up], "tau_ci95": [math.sqrt(lo), math.sqrt(up)]}

    # E5: the Q-profile on known cases
    e5 = {"zero": tau(np.zeros(4), np.eye(4))["tau2"] == 0.0}
    e5["eleven"] = abs(tau(np.array([3.0, -3.0, 3.0, -3.0]), np.eye(4))["tau2"] - 11.0) < 1e-6
    KA["E5_qprofile_known_cases"] = {k: check("E5", v, k) for k, v in e5.items()}

    # ------------------------------------------------------------------------------------------------------------- designs
    DESIGNS = {
        "rv42_PB_180": ("test_rest19_mask", "test_rest25_mask", "names hidden; rv42 P-B's matches (other 180 of 2019-20 and 2025-26)"),
        "partA_380": ("test_all19_mask", "test_all25_mask", "names hidden; rv42 Part A main (all 380 + 380)"),
        "partA_200": (M19, M25, "names hidden; the paper's 200 + 200"),
        "rv43_PL": ("test_known20_mask", "test_known23_mask", "names hidden; rv43 P-L's matches (200 of 2020-21, 200 of 2023-24)"),
        "post_2324_2526": ("test_known23_mask", M25, "names hidden; 2023-24 against 2025-26, both after Llama-3-8B's cutoff"),
        "shown_200": (T19, T25, "names SHOWN; 200 + 200 (the setting of the review's +-5.8)"),
        "shown_380": ("test_all19", "test_all25", "names SHOWN; 380 + 380 (rv41's setting)"),
    }
    D = {}
    for name, (t1, t2, what) in DESIGNS.items():
        own = {m: club([(1, m, t1, runs(m, t1)), (-1, m, t2, runs(m, t2))]) for m in MF}
        pairs = {f"{a}-{b}": club([(1, a, t1, runs(a, t1)), (-1, a, t2, runs(a, t2)), (-1, b, t1, runs(b, t1)), (1, b, t2, runs(b, t2))])
                 for a, b in itertools.combinations(MF, 2)}
        loo = {}
        for m in MF:
            x = club(lterms((m,), tuple(o for o in MF if o != m), t1, t2))
            loo[m] = {**slim(x), "upper95_one_sided": x["ci90"][1], "pb_reading": reading_pb(x)}
        loo_seed = {}
        for m in MF:
            r1, r2 = runs(m, t1), runs(m, t2)
            refs = tuple(o for o in MF if o != m)
            for i, s in enumerate((42, 43, 44)):
                t = [(1, m, t1, [r1[i]]), (-1, m, t2, [r2[i]])]
                for o in refs:
                    t += [(-1 / 3, o, t1, runs(o, t1)), (1 / 3, o, t2, runs(o, t2))]
                loo_seed[f"{m}.s{s}"] = club(t)["point"]
        d = np.array([own[m]["point"] for m in MF])
        V = {m: own[m]["se"] ** 2 for m in MF}
        S = np.zeros((4, 4))
        for i, a in enumerate(MF):
            S[i, i] = V[a]
            for j, b in enumerate(MF):
                if j > i:
                    vab = pairs[f"{a}-{b}"]["se"] ** 2
                    S[i, j] = S[j, i] = (V[a] + V[b] - vab) / 2
        eig = np.linalg.eigvalsh(S)
        het = tau(d, S)
        het["cov_min_eigenvalue"] = float(eig.min())
        het["cov_corr"] = (S / np.sqrt(np.outer(np.diag(S), np.diag(S)))).round(3).tolist()
        pr = [v["point"] for v in pairs.values()]
        lp = [v["point"] for v in loo.values()]
        ls = list(loo_seed.values())
        D[name] = {"what": what, "seasons": [t1, t2],
                   "own_change": {m: slim(own[m]) for m in MF},
                   "pairs": {k: {**slim(v), "ci95_excludes_0": bool(v["ci95"][0] > 0 or v["ci95"][1] < 0)} for k, v in pairs.items()},
                   "loo": loo, "loo_seed": loo_seed, "heterogeneity": het,
                   "summary": {"pairs_range": [min(pr), max(pr)], "pairs_max_abs": max(abs(v) for v in pr),
                               "pairs_excluding_0": sum(bool(v["ci95"][0] > 0 or v["ci95"][1] < 0) for v in pairs.values()),
                               "loo_range": [min(lp), max(lp)], "loo_sd": float(np.std(lp, ddof=1)),
                               "loo_seed_range": [min(ls), max(ls)], "loo_seed_sd": float(np.std(ls, ddof=1)),
                               "loo_median_se": float(np.median([v["se"] for v in loo.values()])),
                               "loo_bounds": [v["upper95_one_sided"] for v in loo.values()],
                               "loo_readings": {m: v["pb_reading"] for m, v in loo.items()}}}
        KA.setdefault("E6_loo_sum_zero", {})[name] = check("E6", abs(sum(lp)) < 1e-9, f"{name} {sum(lp)}")
        print(f"{name:16s} own {[round(v, 1) for v in d]}  pairs {round(min(pr), 1)}..{round(max(pr), 1)}"
              f"  loo {[round(v, 1) for v in lp]} (se~{D[name]['summary']['loo_median_se']:.1f})"
              f"  tau {het['tau']:.2f} [{het['tau_ci95'][0]:.2f}, {het['tau_ci95'][1]:.2f}] p_hom {het['p_homogeneity']:.2f}", flush=True)

    # E4: the Dec 7 note's memory-free naive drops (names shown, 200 + 200)
    LA = json.load(open(HERE / "leakage_adjusted_dec7.json"))["models"]
    e4 = {}
    for m in MF:
        want = LA[m]["exact"]["routes"]["naive"]["B"]
        got = D["shown_200"]["own_change"][m]["point"]
        e4[m] = check("E4", abs(round(got, 1) - want) <= 0.05 + 1e-9, f"{m} {got} vs {want}")
    KA["E4_dec7_naive_drops"] = e4
    # E5 (broken on purpose): +10 points on one model's change must raise tau-hat on real data
    dd = np.array([D["partA_380"]["own_change"][m]["point"] for m in MF])
    het380 = D["partA_380"]["heterogeneity"]
    V = {m: D["partA_380"]["own_change"][m]["se"] ** 2 for m in MF}
    S380 = np.zeros((4, 4))
    for i, a in enumerate(MF):
        S380[i, i] = V[a]
        for j, b in enumerate(MF):
            if j > i:
                vab = D["partA_380"]["pairs"][f"{a}-{b}"]["se"] ** 2
                S380[i, j] = S380[j, i] = (V[a] + V[b] - vab) / 2
    need(abs(tau(dd, S380)["tau2"] - het380["tau2"]) < 1e-9, "tau recomputation")
    bumped = dd.copy()
    bumped[0] += 10.0
    KA["E5_qprofile_known_cases"]["broken_on_purpose"] = check("E5", tau(bumped, S380)["tau2"] > het380["tau2"] + 1.0, "bump did not raise tau")

    # ------------------------------------------------------------------------------- the registered targets: reference swap and band
    TARGETS = {
        "rv42_PB (Mistral-Nemo, registered)": (("mn",), "rv42_PB_180"),
        "rv43_PL (Llama-3-8B, registered)": (("l3i",), "rv43_PL"),
        "partA_pool5 (five small knowing, post hoc)": (POOL5, "partA_380"),
        **{f"partA_{t} (post hoc)": ((t,), "partA_380") for t in KNOW6},
        "placebo_l3i_2324_2526 (Llama-3-8B, no memory in either season)": (("l3i",), "post_2324_2526"),
    }
    T = {}
    for name, (tg, dz) in TARGETS.items():
        t1, t2 = DESIGNS[dz][0], DESIGNS[dz][1]
        reg = club(lterms(tg, MF, t1, t2))
        swaps = {}
        for k in (1, 3):
            for refs in itertools.combinations(MF, k):
                x = club(lterms(tg, refs, t1, t2))
                swaps["+".join(refs)] = {"point": x["point"], "ci95": x["ci95"], "upper95_one_sided": x["ci90"][1]}
        pts = [v["point"] for v in swaps.values()]
        het = D[dz]["heterogeneity"]
        t95 = stats.t.ppf(0.95, reg["df"])
        band = {}
        for lab, t2v in (("tau_hat", het["tau2"]), ("tau_upper95", het["tau2_ci95"][1])):
            sys_var = t2v * (1 / len(tg) + 1 / len(MF))
            band[lab] = {"tau": math.sqrt(t2v), "systematic_sd": math.sqrt(sys_var),
                         "upper95_one_sided_with_band": reg["point"] + t95 * math.sqrt(reg["se"] ** 2 + sys_var),
                         "below_margin": bool(reg["point"] + t95 * math.sqrt(reg["se"] ** 2 + sys_var) < MARGIN)}
        T[name] = {"design": dz, "targets": list(tg), "registered_reference": {**slim(reg), "upper95_one_sided": reg["ci90"][1],
                                                                             "pb_reading": reading_pb(reg)},
                   "reference_swap": swaps, "swap_range": [min(pts), max(pts)],
                   "swap_max_shift_from_registered": max(abs(p - reg["point"]) for p in pts),
                   "swap_max_upper95": max(v["upper95_one_sided"] for v in swaps.values()),
                   "band": band}
        print(f"{name:62s} L {reg['point']:+5.2f} [{reg['ci95'][0]:+5.2f}, {reg['ci95'][1]:+5.2f}] bound {reg['ci90'][1]:+5.2f}"
              f" | swaps {min(pts):+5.2f}..{max(pts):+5.2f} (max bound {T[name]['swap_max_upper95']:+5.2f})"
              f" | band bound tau-hat {band['tau_hat']['upper95_one_sided_with_band']:+5.2f}, tau-up {band['tau_upper95']['upper95_one_sided_with_band']:+5.2f}",
              flush=True)

    # rv41 (registered P1: the remaining inflation RI's 95% interval lies above +5): RI is net of the same four memory-free forecasters
    # with names SHOWN (two Llamas pooled), so its band uses shown_380's tau. Its lower 95% end with the band, at tau-hat and tau's upper end.
    R41 = json.load(open(HERE / "rv41_s.json"))["counted"]["RI"]
    het = D["shown_380"]["heterogeneity"]
    t975 = stats.t.ppf(0.975, R41["df"])
    rb = {}
    for lab, t2v in (("tau_hat", het["tau2"]), ("tau_upper95", het["tau2_ci95"][1])):
        sys_var = t2v * (1 / 2 + 1 / len(MF))
        lo = R41["point"] - t975 * math.sqrt(R41["se"] ** 2 + sys_var)
        rb[lab] = {"tau": math.sqrt(t2v), "systematic_sd": math.sqrt(sys_var), "ci95_lower_with_band": lo, "above_margin": bool(lo > MARGIN)}
    T["rv41_RI (two Llamas, registered P1: 95% interval above +5)"] = {
        "design": "shown_380", "stored": {k: R41[k] for k in ("point", "ci95", "df", "se")}, "band": rb,
        "note": "read from analysis/rv41_s.json counted.RI (not recomputed here); the band uses the names-shown placebo's tau"}
    print("rv41 RI", round(R41["point"], 2), [round(v, 2) for v in R41["ci95"]], "| lower end with band:",
          {k: round(v["ci95_lower_with_band"], 2) for k, v in rb.items()}, flush=True)

    if FAILS:
        print("FAILED CHECKS, nothing written:")
        for f in FAILS:
            print("  ", f)
        sys.exit(1)
    need(all(RES in Path(p).parents for p in E.read), "a file outside rerun/restore_dec7 was read")
    out = {"label": LABEL, "status": "POST HOC, NOT REGISTERED: the remedy's own error band, after the Dec 13 harsh reviews",
           "definitions": __doc__, "code_md5": md5(__file__),
           "inputs_md5": {rel: md5(ROOT / rel) for rel in PINS}, "known_answer": KA, "designs": D, "targets": T,
           "files_read": {"answer_files_md5_checked": len(E.read)}}
    OUT.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    print("wrote", OUT, "| answer files read (md5-checked):", len(E.read))


if __name__ == "__main__":
    try:
        main()
    except Refused as e:
        print("REFUSED:", e)
        sys.exit(1)
