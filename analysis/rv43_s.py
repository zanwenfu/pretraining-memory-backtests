"""Round rv43, the hide-the-names repeat (notes/predictions_rv43_names_hidden_repeat.md): the registered analysis of Parts 1 and 2. CPU,
laptop. It reuses round rv42's registered analysis (analysis/rv42_s.py, imported unchanged; its md5 is checked) for the paper's loaders,
the club-aware interval (club), Mistral-Nemo's loader (mn_runs), the readings of P-B (reading_b) and the shuffle rate, and adds only
what must change: the loader guard for this round's outputs (rerun/restore_dec7/rv43_b/, each file checked against its folder's
MD5SUMS_rv43), the club lists of the two new test seasons, and this round's terms and readings.

    nice -n 10 python3 -I -B analysis/rv43_s.py --repo ~/IdeaProject/clean-repos/football-llm-scaling --self-test
        known-answer checks K1-K3 and the stand-in scenarios (writes nothing; must pass before the stamp)
    ... --json analysis/rv43_s.json --gates G.json [--b-dir D]
        the registered analysis (after the batches; writes analysis/rv43_s.json and nothing else)

Part 1 (counted, P-L): L_L = club(terms), each term a seeds x matches matrix of exact hits:
  (+1, "l3i", test_known20_mask), (-1, "l3i", test_known23_mask), and for each of q7i, q14i, q3, o7i:
  (-1/4, tag, test_known20_mask), (+1/4, tag, test_known23_mask). Readings: rv42's reading_b, with "not tested" also when any memory-free
  model has fewer than two complete seeds; "inconclusive (score mix)" when the counted and the shuffle-adjusted L_L (each run's per-match
  hit minus its own shuffled hit rate, rv42's A4 method, rv12_s.club_v) fall on different sides of the +5 bound (review M2); and "held,
  nothing shown to remove" when P-L holds but Llama-3-8B's named change minus the reference's hidden change does not have its 95%
  interval above +5 (review M1a). The after-cutoff check (review M1b): Llama-3-8B named minus hidden on 2023-24 alone, seeds 42-44.
Part 2 (a registered check that rv42's test had inflation to remove, P-N; review M4): L_N = club(terms) with Mistral-Nemo's version-1 forecasters NAMES SHOWN on rv30's 180 + 180:
  (+1, "mn", test_rest19), (-1, "mn", test_rest25), (-1/4, tag, test_rest19), (+1/4, tag, test_rest25) (rv30's names-shown reference files).
  Readings (first that applies): not tested (fewer than two adapters); held (95% interval above 0); failed (one-sided 95% upper bound
  below +5); inconclusive.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True

import argparse
import functools
import hashlib
import json
import random
import shutil
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rv42_s as R42  # noqa: E402  (registered, unchanged)

RV42_MD5 = "1dfcfebe831c4d4387951765d9ddb738"
ROOT = HERE.parent
RES = (ROOT / "rerun" / "restore_dec7").resolve()
P43 = ROOT / "rerun" / "rv43" / "data" / "prompts_rv43"
P30 = R42.P30
REFS, MARGIN = R42.REFS, R42.MARGIN
L_SEEDS, REF_SEEDS, N_SEEDS = (42, 43, 44, 45, 46), (42, 43, 44), (42, 43, 44)
need, md5 = R42.need, R42.md5


def own_md5(p):
    f = Path(p).parent / "MD5SUMS_rv43"
    need(f.exists(), f"{f} is missing")
    for line in open(f):
        x = line.split()
        if len(x) == 2 and x[1].lstrip("*") == Path(p).name:
            return x[0]
    raise R42.Refused(f"{Path(p).name} is not listed in {f}")


def setup(repo):
    need(md5(HERE / "rv42_s.py") == RV42_MD5, f"analysis/rv42_s.py is not the registered file ({RV42_MD5})")
    sys.path.insert(0, str(Path(repo) / "src"))
    import rerun_numbers as rn
    orig = rn.load_rows  # the paper's loader, before rv42's guard wraps it
    E = R42.setup(repo)
    g42 = E.load_rows
    E.standin_dir = None

    def guarded(path, prompts, parse):
        p = Path(path).resolve()
        if E.standin_dir and Path(E.standin_dir).resolve() in p.parents:  # the self-test's stand-in outputs only
            need(own_md5(p) == md5(p), f"{p}: stand-in md5")
            E.read.add(p)
            return orig(path, prompts, parse)
        if RES in p.parents and str(p.relative_to(RES)).startswith("rv43_b/"):
            need(own_md5(p) == md5(p), f"{p.relative_to(RES)}: md5 differs from its folder's MD5SUMS_rv43 (the cluster's output md5s)")
            E.read.add(p)
            return orig(path, prompts, parse)
        return g42(path, prompts, parse)

    for mod in (rn, E.r10_s, E.r11_s, E.r13_s, E.r22_s):
        if hasattr(mod, "load_rows"):
            mod.load_rows = guarded
    import r14_s
    r14_s.load_rows = guarded
    E.load_rows = guarded
    t42 = E.r18_s.teams

    @functools.lru_cache(maxsize=None)
    def teams(test):
        b = E.r18_s.base(test)
        if b in ("test_known20", "test_known23"):
            out = {}
            for line in open(P43 / f"{b}.jsonl"):
                m = json.loads(line)["metadata"]
                out[m["fixture_id"]] = (m["home_team"], m["away_team"])
            return out
        return t42(test)

    E.r18_s.teams = teams
    E.rv30_s.teams = teams
    E.teams = teams
    return E


def runs(E, d, tag, test, seeds):
    """This round's answers: d/<tag>__known_real_s<seed>__<test>.json (flat folders, no model-tag folder; registration, Checks item 8)."""
    pf = P43 / f"{test}.jsonl" if "known2" in test else P30 / f"{test}.jsonl"
    return [{r["match"]: r for r in E.load_rows(Path(d) / f"{tag}__known_real_s{s}__{test}.json", str(pf), E.parse)} for s in seeds]


def terms(lab, a19, a25, refs19, refs25, t19, t25):
    """rv42's lb_terms with the knowing forecaster's label as an argument."""
    t = [(1, lab, t19, a19), (-1, lab, t25, a25)]
    for tag in REFS:
        t += [(-0.25, tag, t19, refs19[tag]), (0.25, tag, t25, refs25[tag])]
    return t


def reading_l(x, n_l, n_ref_min):
    return "not tested" if n_ref_min < 2 else R42.reading_b(x, n_l)


def reading_n(x, n_ok):
    if n_ok < 2:
        return "not tested"
    if x["ci95"][0] > 0:
        return "held"
    if x["ci90"][1] < MARGIN:
        return "failed"
    return "inconclusive"


def summary(E, t):
    x = E.club(t)
    x["upper95_one_sided"] = x["ci90"][1]
    x["equivalence_90_inside_5"] = -MARGIN < x["ci90"][0] and x["ci90"][1] < MARGIN
    x["over_corrects"] = x["ci95"][1] < -MARGIN
    return x


def above_shuffle(x, a19, a25, r19, r25):
    sh = lambda rs: sum(R42.shuffle_rate(r) for r in rs) / len(rs)
    return x["point"] - 100 * ((sh(a19) - sum(sh(r19[t]) for t in REFS) / 4) - (sh(a25) - sum(sh(r25[t]) for t in REFS) / 4))


def parse_rate(rs):
    return 100 * sum(r["g"] is not None and r["t"] is not None for run in rs for r in run.values()) / sum(len(run) for run in rs)


def shuffled_hits(rs):
    """Each run's per-match hit minus its own shuffled hit rate (1,000 within-season shuffles, seed 42): copied from
    analysis/rv42b1_read.py (rv42's design M3 read, itself a copy of rv42a_s.py's A4 method)."""
    import numpy as np_
    res = []
    for run in rs:
        kk = sorted(run)
        code, G, Tt = {}, [], []
        for k in kk:
            g, gt = run[k]["g"], run[k]["gt"]
            Tt.append(code.setdefault(tuple(gt), len(code)))
            G.append(code.setdefault(tuple(g), len(code)) if g is not None else -1)
        G, Tt = np_.array(G), np_.array(Tt)
        rng = np_.random.default_rng(42)
        perms = np_.array([rng.permutation(len(kk)) for _ in range(1000)])
        shm = (G[perms] == Tt[None, :]).mean(0)
        h = (G == Tt).astype(float)
        res.append({k: float(h[i] - shm[i]) for i, k in enumerate(kk)})
    return res


def club_shuffle(E, t):
    """The shuffle-adjusted contrast with rv12_s.club_v's club-robust interval (rv42's design M3 read)."""
    import rv12_s
    y = rv12_s.club_v([(c, lab, tt, shuffled_hits(rs)) for c, lab, tt, rs in t])
    y = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in y.items()}
    y["upper95_one_sided"] = y["ci90"][1]
    return y


def combine_l(counted, shuffled, reading):
    """Review M2: held needs both bounds below +5; if the two fall on different sides, inconclusive (score mix)."""
    if reading == "not tested":
        return reading
    if (counted["ci90"][1] < MARGIN) != (shuffled["ci90"][1] < MARGIN):
        return "inconclusive (score mix)"
    return reading


def final_l(counted, shuffled, reading, remedy_evidence):
    """P-L's registered reading: the score-mix rule (M2), then "held, nothing shown to remove" without the named inflation (M1a)."""
    r = combine_l(counted, shuffled, reading)
    return "held, nothing shown to remove" if r.startswith("held") and not remedy_evidence else r


def shares(rs):
    rows = [r for run in rs for r in run.values()]
    n = len(rows)
    return {"n": n, "draw_by_score": sum(r["g"] is not None and r["g"][0] == r["g"][1] for r in rows) / n,
            "home_by_score": sum(r["g"] is not None and r["g"][0] > r["g"][1] for r in rows) / n,
            "one_one": sum(r["g"] == (1, 1) for r in rows) / n}


def truth_shares(run):
    rows = list(run.values())
    n = len(rows)
    return {"n": n, "draw": sum(r["y"] == "draw" for r in rows) / n, "home": sum(r["y"] == "home_win" for r in rows) / n,
            "one_one": sum(r["gt"] == (1, 1) for r in rows) / n}


def raw_rows(E, path):
    """The raw answers of this round's own files (for the club-name count), md5-checked as the loader checks them."""
    p = Path(path).resolve()
    ok = (E.standin_dir and Path(E.standin_dir).resolve() in p.parents) or (RES in p.parents and str(p.relative_to(RES)).startswith("rv43_b/"))
    need(ok, f"{p}: not this round's output")
    need(own_md5(p) == md5(p), f"{p}: md5 differs from its folder's MD5SUMS_rv43")
    return json.loads(p.read_text())


def true_pair_named(E, d, tag, test, seeds):
    """Answers (names hidden) whose text names both true clubs of the match (the names in the names-shown twin's metadata; review m13)."""
    named = {json.loads(x)["metadata"]["fixture_id"]: json.loads(x)["metadata"] for x in open(P43 / f"{test.replace('_mask', '')}.jsonl")}
    n = hits = 0
    for s in seeds:
        for r in raw_rows(E, Path(d) / f"{tag}__known_real_s{s}__{test}.json"):
            m = named[r["fixture_id"]]
            n += 1
            hits += m["home_team"] in r["raw_output"] and m["away_team"] in r["raw_output"]
    return {"both_true_clubs": hits, "n": n}


def make_gates(anchor_log, b_dir):
    """Review m6: the gates file from pilot_compare_rv43.py's printed lines (OK / FAIL per anchor; a retry's line replaces the first)
    and the counted files present in the copied batch folder, each listed in its MD5SUMS_rv43 with its md5."""
    ok = {}
    for line in open(anchor_log):
        x = line.split()
        if len(x) > 1 and x[0] in ("OK", "FAIL") and "known_real_s" in x[1]:
            tag = x[1].split("/")[1]
            seed = int(x[1].split("known_real_s")[1].split("__")[0])
            ok[(tag, seed)] = x[0] == "OK"
    d = Path(b_dir)

    def complete(tag, s, tests):
        for t in tests:
            f = d / f"{tag}__known_real_s{s}__{t}.json"
            if not f.exists() or own_md5(f) != md5(f):
                return False
        return True

    l_ok = [s for s in L_SEEDS if ok.get(("l3i", s)) and complete("l3i", s, ("test_known20_mask", "test_known23_mask"))]
    r_ok = {t: [s for s in REF_SEEDS if ok.get((t, s)) and complete(t, s, ("test_known20_mask", "test_known23_mask"))] for t in REFS}
    n_ok = [s for s in N_SEEDS if ok.get(("mn", s)) and complete("mn", s, ("test_rest19", "test_rest25"))]
    return {"l_seeds_ok": l_ok, "ref_seeds_ok": r_ok, "n_seeds_ok": n_ok, "anchor_log": str(anchor_log), "anchor_log_md5": md5(anchor_log),
            "anchors_seen": len(ok)}


def registered(E, gates, b_dir):
    """gates: {"l_seeds_ok": [...], "ref_seeds_ok": {tag: [...]}, "n_seeds_ok": [...]} written by the coordinator from the job logs (the
    seeds whose adapter passed its anchor and whose counted files are complete); everything else is computed here."""
    out = {"status": "registered (notes/predictions_rv43_names_hidden_repeat.md)", "l": {}, "n": {}, "tests": {}}
    bd = Path(b_dir or RES / "rv43_b" / "batch")
    ls = tuple(sorted(int(s) for s in gates["l_seeds_ok"]))
    rs = {t: tuple(sorted(int(s) for s in gates["ref_seeds_ok"].get(t, []))) for t in REFS}
    ns = tuple(sorted(int(s) for s in gates["n_seeds_ok"]))
    n_ref_min = min(len(v) for v in rs.values())
    # ---------------- Part 1 ----------------
    L = out["l"]
    if len(ls) >= 2 and n_ref_min >= 2:
        a19, a25 = runs(E, bd, "l3i", "test_known20_mask", ls), runs(E, bd, "l3i", "test_known23_mask", ls)
        r19 = {t: runs(E, bd, t, "test_known20_mask", rs[t]) for t in REFS}
        r25 = {t: runs(E, bd, t, "test_known23_mask", rs[t]) for t in REFS}
        x = summary(E, terms("l3i", a19, a25, r19, r25, "test_known20_mask", "test_known23_mask"))
        x["per_seed"] = {s: E.club(terms("l3i", [a19[i]], [a25[i]], r19, r25, "test_known20_mask", "test_known23_mask"))["point"] for i, s in enumerate(ls)}
        x["above_shuffle_point"] = above_shuffle(x, a19, a25, r19, r25)
        x["seeds"], x["ref_seeds"], x["label"] = list(ls), {t: list(v) for t, v in rs.items()}, "counted"
        L["l_200"] = x
        L["l_200_shuffle"] = club_shuffle(E, terms("l3i", a19, a25, r19, r25, "test_known20_mask", "test_known23_mask"))
        L["l_200_shuffle"]["label"] = "registered rule (review M2): hits above each run's own shuffled answers"
        L["answer_shares"] = {"l3i": {"test_known20_mask": shares(a19), "test_known23_mask": shares(a25)},
                              **{t: {"test_known20_mask": shares(r19[t]), "test_known23_mask": shares(r25[t])} for t in REFS},
                              "truth": {"test_known20": truth_shares(a19[0]), "test_known23": truth_shares(a25[0])}}
        L["floor_always_1_1"] = {"test_known20": 100 * truth_shares(a19[0])["one_one"], "test_known23": 100 * truth_shares(a25[0])["one_one"],
                                 "label": "exact-score accuracy of always writing 1-1 (review m9)"}
        L["true_pair_named"] = {t: {tt: true_pair_named(E, bd, t, tt, ls if t == "l3i" else rs[t]) for tt in ("test_known20_mask", "test_known23_mask")}
                                for t in ("l3i",) + REFS}
        L["parse"] = {"test_known20_mask": parse_rate(a19), "test_known23_mask": parse_rate(a25)}
        L["ref_parse"] = {t: {"test_known20_mask": parse_rate(r19[t]), "test_known23_mask": parse_rate(r25[t])} for t in REFS}
        # names shown (seeds 42-44; reported): the named change minus the reference's NAMES-HIDDEN change (no named reference answers)
        sn = tuple(s for s in (42, 43, 44) if s in ls)
        if len(sn) >= 2:
            n19, n25 = runs(E, bd, "l3i", "test_known20", sn), runs(E, bd, "l3i", "test_known23", sn)
            y = summary(E, terms("l3i", n19, n25, r19, r25, "test_known20", "test_known23"))
            y["label"] = "reported: Llama-3-8B named, minus the memory-free forecasters' names-hidden change (no named reference answers)"
            y["seeds"] = list(sn)
            L["named_minus_ref_hidden"] = y
            h19, h25 = runs(E, bd, "l3i", "test_known20_mask", sn), runs(E, bd, "l3i", "test_known23_mask", sn)
            L["names_gain"] = E.club([(1, "l3i", "test_known20", n19), (-1, "l3i", "test_known20_mask", h19),
                                      (-1, "l3i", "test_known23", n25), (1, "l3i", "test_known23_mask", h25)])
            L["names_gain"]["label"] = "reported: the paper's Eq. 1 on the new seasons, seeds 42-44"
            L["named_parse"] = {"test_known20": parse_rate(n19), "test_known23": parse_rate(n25)}
            ac = summary(E, [(1, "l3i", "test_known23", n25), (-1, "l3i", "test_known23_mask", h25)])
            ac["ok"] = ac["ci90"][1] < MARGIN
            ac["label"] = "review M1b: Llama-3-8B named minus hidden on 2023-24 alone (seeds 42-44); ok if the one-sided 95% bound is below +5"
            L["after_cutoff_check"] = ac
            L["remedy_evidence"] = y["ci95"][0] > MARGIN
        L["part_a_200_cited"] = {k: json.load(open(HERE / "rv42a_s.json"))["a1"]["l3i"]["v1_200"][k] for k in ("point", "ci95", "upper95_one_sided")}
    if "l_200" in L:
        L["reading_counted"] = reading_l(L["l_200"], len(ls), n_ref_min)
        L["l_200_shuffle"]["reading"] = reading_l(L["l_200_shuffle"], len(ls), n_ref_min)
        L["reading"] = final_l(L["l_200"], L["l_200_shuffle"], L["reading_counted"], L.get("remedy_evidence", False))
    else:
        L["reading"] = "not tested"
    # ---------------- Part 2 ----------------
    N = out["n"]
    if len(ns) >= 2:
        m19, m25 = runs(E, bd, "mn", "test_rest19", ns), runs(E, bd, "mn", "test_rest25", ns)
        q19 = {t: E.rest(t, "known_real", "test_rest19", REF_SEEDS) for t in REFS}
        q25 = {t: E.rest(t, "known_real", "test_rest25", REF_SEEDS) for t in REFS}
        x = summary(E, terms("mn", m19, m25, q19, q25, "test_rest19", "test_rest25"))
        x["per_seed"] = {s: E.club(terms("mn", [m19[i]], [m25[i]], q19, q25, "test_rest19", "test_rest25"))["point"] for i, s in enumerate(ns)}
        x["above_shuffle_point"] = above_shuffle(x, m19, m25, q19, q25)
        x["seeds"], x["label"] = list(ns), "counted"
        N["n_180"] = x
        N["parse"] = {"test_rest19": parse_rate(m19), "test_rest25": parse_rate(m25)}
        # what hiding the names removed on the same matches (reported): L_N minus rv42's L_B, every term in one interval
        h19 = R42.mn_runs(E, "test_rest19_mask", ns, RES / "rv42_b" / "batch")
        h25 = R42.mn_runs(E, "test_rest25_mask", ns, RES / "rv42_b" / "batch")
        qh19 = {t: E.rest(t, "known_real", "test_rest19_mask", REF_SEEDS) for t in REFS}
        qh25 = {t: E.rest(t, "known_real", "test_rest25_mask", REF_SEEDS) for t in REFS}
        rem = terms("mn", m19, m25, q19, q25, "test_rest19", "test_rest25") + [(-c, lab, t, r) for c, lab, t, r in
                                                                               terms("mn", h19, h25, qh19, qh25, "test_rest19_mask", "test_rest25_mask")]
        N["removed"] = summary(E, rem)
        N["removed"]["label"] = "reported: L_N minus rv42's L_B on the same 180 + 180 (rv42's names-hidden answers, same adapters)"
        lb = json.load(open(HERE / "rv42_s.json"))["b"]["v1_180"]
        N["rv42_lb_cited"] = {k: lb[k] for k in ("point", "ci95", "upper95_one_sided")}
        N["share_left_upper"] = {"value": 100 * lb["upper95_one_sided"] / x["point"] if x["point"] > 0 else None,
                                 "label": "rv42's one-sided bound over L_N's point, x 100; a ratio of a bound and a point, no interval (review m10)"}
        N["names_gain_eq1"] = E.club([(1, "mn", "test_rest19", m19), (-1, "mn", "test_rest19_mask", h19),
                                      (-1, "mn", "test_rest25", m25), (1, "mn", "test_rest25_mask", h25)])
        N["names_gain_eq1"]["label"] = "reported: the paper's Eq. 1 on the 180 + 180 (no reference)"
    N["reading"] = reading_n(N["n_180"], len(ns)) if "n_180" in N else "not tested"
    out["tests"] = {"L": {"verdict": L["reading"], "seeds": list(ls), "kind": "remedy test"},
                    "N": {"verdict": N["reading"], "seeds": list(ns), "kind": "registered check that rv42's test had inflation to remove (not a remedy test)"}}
    return out


# ------------------------------------------------------------------------------------------------------------------- self-test
def k1(E):
    """rv42's published P-B (analysis/rv42_s.json b.v1_180) from rv42's restored files through this file's terms()."""
    a19 = R42.mn_runs(E, "test_rest19_mask", (42, 43, 44), RES / "rv42_b" / "batch")
    a25 = R42.mn_runs(E, "test_rest25_mask", (42, 43, 44), RES / "rv42_b" / "batch")
    r19 = {t: E.rest(t, "known_real", "test_rest19_mask", REF_SEEDS) for t in REFS}
    r25 = {t: E.rest(t, "known_real", "test_rest25_mask", REF_SEEDS) for t in REFS}
    x = E.club(terms("mn", a19, a25, r19, r25, "test_rest19_mask", "test_rest25_mask"))
    ref = json.load(open(HERE / "rv42_s.json"))["b"]["v1_180"]
    ok = abs(x["point"] - ref["point"]) < 1e-9 and all(abs(a - b) < 1e-9 for a, b in zip(x["ci95"], ref["ci95"]))
    return ok, f"K1 rv42's P-B through terms(): {x['point']:.4f} {x['ci95']} vs {ref['point']:.4f} {ref['ci95']}"


def k2(E):
    """Part A's Llama-3-8B value on 200 + 200 names hidden (rv42a_s.json a1.l3i.v1_200, point and interval) through terms() with Part 1's seeds."""
    a19, a25 = E.known("l3i", "known_real", "test_known19_mask", L_SEEDS), E.known("l3i", "known_real", "test_known25_mask", L_SEEDS)
    r19 = {t: E.known(t, "known_real", "test_known19_mask", REF_SEEDS) for t in REFS}
    r25 = {t: E.known(t, "known_real", "test_known25_mask", REF_SEEDS) for t in REFS}
    x = E.club(terms("l3i", a19, a25, r19, r25, "test_known19_mask", "test_known25_mask"))
    ref = json.load(open(HERE / "rv42a_s.json"))["a1"]["l3i"]["v1_200"]
    ok = abs(x["point"] - ref["point"]) < 1e-9 and all(abs(u - v) < 1e-9 for u, v in zip(x["ci95"], ref["ci95"]))
    return ok, (f"K2 Part A's Llama-3-8B 200 + 200 through terms(): point {x['point']:.4f} vs {ref['point']:.4f}; interval {x['ci95']} "
                f"(Part A's {ref['ci95']}); one-sided bound {x['ci90'][1]:.2f} ({x['ci90'][1] - x['point']:.2f} above the point)")


def k3(E):
    """L_N's terms on the 200 + 200 names shown (rv22's Mistral-Nemo answers, the reference's paper files) against the published cells:
    Mistral-Nemo 43.3 -> 11.7 (rv22.mn), the reference 7.7 -> 12.0, 8.5 -> 11.5, 9.0 -> 7.5, 8.7 -> 7.7 (rv42's table): +32.80 +- 0.15."""
    a19, a25 = R42.mn_runs(E, "test_known19"), R42.mn_runs(E, "test_known25")
    r19 = {t: E.known(t, "known_real", "test_known19", REF_SEEDS) for t in REFS}
    r25 = {t: E.known(t, "known_real", "test_known25", REF_SEEDS) for t in REFS}
    x = E.club(terms("mn", a19, a25, r19, r25, "test_known19", "test_known25"))
    want = (43.3 - 11.7) - ((7.7 - 12.0) + (8.5 - 11.5) + (9.0 - 7.5) + (8.7 - 7.7)) / 4
    ok = abs(x["point"] - want) < 0.15 and reading_n(x, 3) == "held"
    return ok, f"K3 L_N's terms on the 200 + 200: {x['point']:.2f} {x['ci95']} vs {want:.2f} from the published cells; reading {reading_n(x, 3)}"


def k4(E):
    """The shuffle-adjusted contrast: rv42's design-M3 value (analysis/rv42b1_read.json, L_B_shuffle_adjusted) from rv42's files, to 1e-9."""
    a19 = R42.mn_runs(E, "test_rest19_mask", (42, 43, 44), RES / "rv42_b" / "batch")
    a25 = R42.mn_runs(E, "test_rest25_mask", (42, 43, 44), RES / "rv42_b" / "batch")
    r19 = {t: E.rest(t, "known_real", "test_rest19_mask", REF_SEEDS) for t in REFS}
    r25 = {t: E.rest(t, "known_real", "test_rest25_mask", REF_SEEDS) for t in REFS}
    y = club_shuffle(E, terms("mn", a19, a25, r19, r25, "test_rest19_mask", "test_rest25_mask"))
    ref = json.load(open(HERE / "rv42b1_read.json"))["L_B_shuffle_adjusted"]
    ok = abs(y["point"] - ref["point"]) < 1e-9 and all(abs(u - v) < 1e-9 for u, v in zip(y["ci95"], ref["ci95"]))
    ok &= combine_l({"ci90": [0, 4.0]}, {"ci90": [0, 5.5]}, "held") == "inconclusive (score mix)"
    ok &= combine_l({"ci90": [0, 6.0]}, {"ci90": [0, 4.5]}, "inconclusive") == "inconclusive (score mix)"
    ok &= combine_l({"ci90": [0, 4.0]}, {"ci90": [0, 4.5]}, "held") == "held" and combine_l({"ci90": [0, 4.0]}, {"ci90": [0, 9]}, "not tested") == "not tested"
    ok &= final_l({"ci90": [0, 4.0]}, {"ci90": [0, 4.5]}, "held", False) == "held, nothing shown to remove"
    ok &= final_l({"ci90": [0, 4.0]}, {"ci90": [0, 4.5]}, "held, some left", True) == "held, some left"
    ok &= final_l({"ci90": [0, 9.0]}, {"ci90": [0, 8.5]}, "failed", False) == "failed"
    return ok, f"K4 rv42's shuffle-adjusted L_B through club_shuffle(): {y['point']:.4f} {y['ci95']} vs {ref['point']:.4f} {ref['ci95']}; combine rule cases"


def standin_file(d, tag, seed, test, rate, rng, fixed):
    """A stand-in answer file on the real matches of a test file (exact hit with probability rate; per-match fixed part + seed noise),
    written as raw answers that the paper's parser reads, listed in d/MD5SUMS_rv43."""
    pf = P43 / f"{test}.jsonl" if "known2" in test else P30 / f"{test}.jsonl"
    meta = [json.loads(x)["metadata"] for x in open(pf)]
    rows = []
    for i, m in enumerate(meta):
        gh, ga = (int(v) for v in m["score"].split("-"))
        hit = fixed.setdefault((test, m["fixture_id"]), rng.random() < rate) if rng.random() < 0.8 else rng.random() < rate
        h, a = (gh, ga) if hit else (gh + 5, ga)
        res = "home_win" if h > a else "away_win" if a > h else "draw"
        rows.append({"sample_idx": i, "is_anon": m["anonymized"], "fixture_id": m["fixture_id"], "raw_output": f"Prediction: {res}\nScore: {h}-{a}\nReasoning: stand-in."})
    f = Path(d) / f"{tag}__known_real_s{seed}__{test}.json"
    f.write_text(json.dumps(rows))
    with open(Path(d) / "MD5SUMS_rv43", "a") as g:
        g.write(f"{md5(f)}  {f.name}\n")


def scenarios(E):
    """Stand-in outputs for every counted file in a temporary folder outside the repository, the registered analysis end to end on
    them, and the readings on planted values: P-L no leak -> held or inconclusive (or held, some left); a 10-point leak -> failed; P-N a
    30-point named inflation -> held; none -> failed or inconclusive; and the "not tested" paths."""
    msgs, ok = [], True
    want_l = {"none": ("held", "inconclusive", "held, some left"), "leak10": ("failed",)}
    want_n = {"none": ("failed", "inconclusive"), "named30": ("held",)}
    for (ln, (l20, l23)), (nn, (n19, n25)) in zip((("none", (0.09, 0.09)), ("leak10", (0.19, 0.09))), (("none", (0.10, 0.10)), ("named30", (0.42, 0.12)))):
        tmp = Path(tempfile.mkdtemp(prefix="rv43_standin_"))
        rng, fixed = random.Random(42), {}
        for s in L_SEEDS:
            standin_file(tmp, "l3i", s, "test_known20_mask", l20, rng, fixed)
            standin_file(tmp, "l3i", s, "test_known23_mask", l23, rng, fixed)
        for s in (42, 43, 44):
            for t, r in (("test_known20", 0.30), ("test_known23", 0.09)):
                standin_file(tmp, "l3i", s, t, r, rng, fixed)
        for t in REFS:
            for s in REF_SEEDS:
                standin_file(tmp, t, s, "test_known20_mask", 0.09, rng, {})
                standin_file(tmp, t, s, "test_known23_mask", 0.09, rng, {})
        for s in N_SEEDS:
            standin_file(tmp, "mn", s, "test_rest19", n19, rng, fixed)
            standin_file(tmp, "mn", s, "test_rest25", n25, rng, fixed)
        E.standin_dir = tmp
        gates = {"l_seeds_ok": list(L_SEEDS), "ref_seeds_ok": {t: list(REF_SEEDS) for t in REFS}, "n_seeds_ok": list(N_SEEDS)}
        out = registered(E, gates, tmp)
        keys_ok = all(k in out["l"] for k in ("l_200", "l_200_shuffle", "answer_shares", "floor_always_1_1", "true_pair_named", "after_cutoff_check",
                                              "remedy_evidence", "reading_counted", "parse", "named_minus_ref_hidden", "names_gain", "part_a_200_cited", "reading")) and \
            all(k in out["n"] for k in ("n_180", "parse", "removed", "rv42_lb_cited", "names_gain_eq1", "reading")) and \
            out["l"]["l_200"]["n"] == {"test_known20": 200, "test_known23": 200} and out["n"]["n_180"]["n"] == {"test_rest19": 180, "test_rest25": 180}
        good = keys_ok and out["tests"]["L"]["verdict"] in want_l[ln] and out["tests"]["N"]["verdict"] in want_n[nn]
        # the "not tested" paths
        g1 = {**gates, "l_seeds_ok": [42]}
        g2 = {**gates, "ref_seeds_ok": {**gates["ref_seeds_ok"], "q14i": [42]}}
        g3 = {**gates, "n_seeds_ok": [43]}
        nt = registered(E, g1, tmp)["tests"]["L"]["verdict"] == "not tested" and registered(E, g2, tmp)["tests"]["L"]["verdict"] == "not tested" \
            and registered(E, g3, tmp)["tests"]["N"]["verdict"] == "not tested"
        # the gates file from a stand-in anchor log: one failed Llama anchor and one failed reference anchor drop exactly those seeds
        log = tmp / "anchors.txt"
        lines = [f"OK   results_rv43_pilot/l3i/known_real_s{s}__test_known19_mask.json: 16/16" for s in L_SEEDS if s != 45]
        lines += ["FAIL results_rv43_pilot/l3i/known_real_s45__test_known19_mask.json: 3/16"]
        lines += [f"OK   results_rv43_pilot/{t}/known_real_s{s}__test_known19_mask.json: 8/8" for t in REFS for s in REF_SEEDS if (t, s) != ("q3", 44)]
        lines += ["FAIL results_rv43_pilot/q3/known_real_s44__test_known19_mask.json: 0/8"]
        lines += [f"OK   results_rv43_pilot/mn/known_real_s{s}__test_known19.json: 16/16" for s in N_SEEDS]
        log.write_text("\n".join(lines) + "\n")
        gt = make_gates(log, tmp)
        nt &= gt["l_seeds_ok"] == [42, 43, 44, 46] and gt["ref_seeds_ok"]["q3"] == [42, 43] and gt["ref_seeds_ok"]["q7i"] == [42, 43, 44] \
            and gt["n_seeds_ok"] == [42, 43, 44]
        ok &= good and nt
        x, y = out["l"]["l_200"], out["n"]["n_180"]
        msgs.append(f"stand-ins L {ln} / N {nn}: L_L {x['point']:.2f} [{x['ci95'][0]:.2f}, {x['ci95'][1]:.2f}] upper {x['upper95_one_sided']:.2f} -> "
                    f"{out['tests']['L']['verdict']} (wanted {' or '.join(want_l[ln])}); L_N {y['point']:.2f} [{y['ci95'][0]:.2f}, {y['ci95'][1]:.2f}] -> "
                    f"{out['tests']['N']['verdict']} (wanted {' or '.join(want_n[nn])}); keys {keys_ok}; not-tested paths {nt}")
        E.standin_dir = None
        shutil.rmtree(tmp)
    # each reading on another scenario's values
    ok &= reading_n({"ci90": [10, 30.0], "ci95": [8, 32.0]}, 3) == "held" and reading_n({"ci90": [-2, 3.0], "ci95": [-3, 4.0]}, 3) == "failed"
    ok &= reading_n({"ci90": [-1, 7.0], "ci95": [-2, 8.0]}, 3) == "inconclusive" and reading_n({"ci90": [10, 30.0], "ci95": [8, 32.0]}, 1) == "not tested"
    ok &= reading_l({"ci90": [0, 3.0], "ci95": [-1, 4.0]}, 5, 1) == "not tested" and reading_l({"ci90": [2, 9.0], "ci95": [1, 10.0]}, 5, 3) == "failed"
    return ok, msgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--b-dir", default=None)
    ap.add_argument("--gates", default=None)
    ap.add_argument("--make-gates", nargs=2, metavar=("ANCHOR_LOG", "OUT_JSON"), default=None)
    a = ap.parse_args()
    E = setup(a.repo)
    if a.self_test:
        results = []
        for f in (k1, k2, k3, k4):
            ok, msg = f(E)
            results.append(ok)
            print(("PASS " if ok else "FAIL ") + msg)
        ok, msgs = scenarios(E)
        results.append(ok)
        print("\n".join(msgs))
        print(f"files read: {len(E.read)}, each checked against a restore manifest or its MD5SUMS")
        print("RV43 ANALYSIS SELF-TEST " + ("PASSES" if all(results) else "FAILS"))
        sys.exit(0 if all(results) else 1)
    if a.make_gates:
        g = make_gates(a.make_gates[0], a.b_dir or RES / "rv43_b" / "batch")
        Path(a.make_gates[1]).write_text(json.dumps(g, indent=1))
        print(f"wrote {a.make_gates[1]}: {g}")
        return
    need(a.json is not None and a.gates, "the registered analysis needs --json and --gates")
    out = registered(E, json.load(open(a.gates)), a.b_dir)
    tmp = str(a.json) + ".part"
    with open(tmp, "w") as f:
        json.dump(out, f, indent=1, default=float)
    Path(tmp).replace(a.json)
    print(f"wrote {a.json}: P-L {out['tests']['L']}, P-N {out['tests']['N']}")


if __name__ == "__main__":
    main()
