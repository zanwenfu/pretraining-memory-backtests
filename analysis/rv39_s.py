"""Round rv39: the point-in-time remedy pilot (notes/predictions_rv39_pit_remedy.md; registered before any job of the round). CPU only,
from saved answers.

    python analysis/rv39_s.py --repo <football-llm-scaling checkout> --results R --prompts P --g0 G0.json --probe-dir D [--out O]
                              [--batch3] [--drop25] [--expect "H1=.. H2=.. ..."]        the registered analysis
    python analysis/rv39_s.py --repo <checkout> --known-answer                         the known-answer tests (dry run item 11)

Answers: R/answers/<vintage>/<cell>_s<seed>__<test>.json (vintages v18 = PIT-4B-FT-201812, v24 = PIT-4B-FT-202412; cells known_real,
known_fake, unknown_real, unknown_fake; seeds 42-44; tests test_known19, test_rest19, test_known25, test_rest25 and, batch 3 only,
test_known15); prompts: P/<test>.jsonl. Each answer is cut at its first "<|end|>" and read by the study's parser (src/parsing.py), with the
paper's clean-ups ("**" removed, "\\_" read as "_"). "All 380" joins each adapter's 200-match and 180-match files match by match
(rv30_s.join). Every interval is the paper's club-aware t interval (r18_s.spec and r18_s.t_based: the dyadic club variance plus a seed
term per adapter, Satterthwaite degrees of freedom). Holm: r13_s.holm within the set named. Exact score unless named.
  pool contrast   (known real - known fake) - (unknown real - unknown fake), names shown, all 380
  H1  the 2024 vintage's pool contrast on 2019-20 is significant (Holm over H1 and H3; p < 0.05 and the 95% interval above zero)
  H2  the 2018 vintage's pool contrast on 2019-20, without Holm: "present" if p < 0.05 and the 95% interval above zero; "absent" if
      negligible (90% interval inside +-5) and the leak flag is not raised; "not detected" otherwise. Holds unless "present".
  H3  the vintage difference on 2019-20 (2024's contrast minus 2018's, eight adapter labels) is above zero, one-sided: its one-sided p,
      Holm-adjusted over H1 and H3, below 0.05
  H4  neither vintage's pool contrast on 2025-26 is significant (each without Holm); each reported as negligible or not
  shuffle rule    every contrast also from each adapter's accuracy minus its own shuffle reference; a verdict that differs is reported
  pool-memory rule, cutoff rule, secondary measures (premium, known-match split, the practitioner's cost, result-line contrasts, the
  200-match subset, the cutoff difference and H5 with batch 3), and the count: held / failed / failed in part.
With zero variance r18_s.t_based returns no_variance with a point-only interval (or, when identical seeds differ only by floating-point
rounding, a standard error near 1e-15 points, read the same way): such a contrast is never significant, and it is negligible if its point
lies within +-5.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
REGISTERED = {"r18_s.py": "ecada3de70f59962c526e043b8f8d57a", "r13_s.py": "48c8bd1122b1c23db2aba4b1ff915ca9",
              "rv30_s.py": "d5527af18b6eeaf003e9195863bfe3c2"}
for f, m in REGISTERED.items():
    assert hashlib.md5((HERE / f).read_bytes()).hexdigest() == m, f"{f} is not the registered version"
# Revision 4 (third review, minor 9): every module this script loads is pinned, the ones it imports through r10_s, r13_s, r18_s, rv30_s
# and r11_s too, and the study's parser. pin_check() refuses any loaded analysis module or parser with another md5, or not listed.
PINNED = {"bookmaker_baseline.py": "d3f770c07674a71ec91203ee58272191", "r10_s.py": "c2a9e36dbc89fcfa11acb5724578625a",
          "r11_s.py": "e7c3042962b8f8226050e234c02e47e6", "r12_s.py": "f7e89da4c7b666252904390b6cec2711",
          "r13_s.py": "48c8bd1122b1c23db2aba4b1ff915ca9", "r13d_s.py": "394f3230365a22be2abc51ce2a399b2e",
          "r14_s.py": "e1363e7b4a44da4e8c808f41578d3ee9", "r15_s.py": "b0d3cbbc4bdf28658528ae09f70b869e",
          "r18_s.py": "ecada3de70f59962c526e043b8f8d57a", "r22_s.py": "214636512e7e380f884927a539a5b404",
          "r7_f2_checks.py": "cc4748b0789bc0a8d696ab977c918ac8", "r7_f2_numbers.py": "7d9d0307c67d481b6d1ad6c42640a030",
          "r9_g.py": "c6f96f4ae5e4511250b3fa6fb635cbf1", "r9_g2.py": "5d8c68442770abbc19c793737b8dc69d",
          "rerun_numbers.py": "562626dd6709ee5e5fb5554f6089b5ca", "rv11_s.py": "521f965cf709420084fe84bb2d5e271e",
          "rv30_s.py": "d5527af18b6eeaf003e9195863bfe3c2"}
PARSING_MD5 = "8e533a2571cc731a1cfcf87ad8232be8"  # the study's src/parsing.py, as the jobs pin it (rv39/parser/src/parsing.py)


def pin_check():
    bad, seen = [], 0
    for m in list(sys.modules.values()):
        f = getattr(m, "__file__", None)
        if not f:
            continue
        f = Path(f).resolve()
        if f.parent == HERE and f.name != Path(__file__).name:
            seen += 1
            if PINNED.get(f.name) != hashlib.md5(f.read_bytes()).hexdigest():
                bad.append(f.name)
        elif f.name == "parsing.py" and hashlib.md5(f.read_bytes()).hexdigest() != PARSING_MD5:
            bad.append(str(f))
    if bad:
        raise AssertionError(f"not the registered code: {bad}")
    return seen

import r10_s  # noqa: E402
import r11_s  # noqa: E402  (the known-answer tests use it; imported here so that pin_check covers it)
import r13_s  # noqa: E402
import r18_s  # noqa: E402
import rv30_s  # noqa: E402  (importing it points r18_s.teams at rv30's prompts; rv39 points it at its own below)

CELLS = ("known_real", "known_fake", "unknown_real", "unknown_fake")
SIGN = {"known_real": 1, "known_fake": -1, "unknown_real": -1, "unknown_fake": 1}
SEEDS = (42, 43, 44)
END = "<|end|>"
PROMPTS = None
TEAMS = {}


def teams(test):
    """{match: (home, away)} for rv39's tests; test_all19 / test_all25 are the 200 + 180 joined."""
    b = r18_s.base(test)
    if b not in TEAMS:
        parts = {"test_all19": ("test_known19", "test_rest19"), "test_all25": ("test_known25", "test_rest25")}.get(b, (b,))
        out = {}
        for p in parts:
            for line in open(PROMPTS / f"{p}.jsonl"):
                m = json.loads(line)["metadata"]
                out[m["fixture_id"]] = (m["home_team"], m["away_team"])
        TEAMS[b] = out
    return TEAMS[b]


def load_run(f, prompts):
    """{match: row} for one answer file, rows as rerun_numbers.load_rows builds them, each answer cut at its first <|end|>."""
    meta = [json.loads(line)["metadata"] for line in open(prompts, encoding="utf-8")]
    d = json.load(open(f))
    if [r["fixture_id"] for r in d] != [m["fixture_id"] for m in meta]:
        raise AssertionError(f"{f}: answers are not the test file's matches in its order")
    out = {}
    for r in d:
        m = meta[r["sample_idx"]]
        p = r10_s.PARSE(r["raw_output"].split(END)[0].replace("\\_", "_"))
        gh, ga = (int(x) for x in m["score"].split("-"))
        out[m["fixture_id"]] = {"match": m["fixture_id"], "anon": bool(m["anonymized"]), "y": m["result"], "gt": (gh, ga),
                                "t": p.text_label.value if p.text_label else None, "s": p.score_label.value if p.score_label else None,
                                "g": (p.home_goals, p.away_goals) if p.home_goals is not None else None}
    return out


def runs(R, vintage, cell, test, seeds=SEEDS):
    """[{match: row}] per seed; test_all19 / test_all25 join the 200- and 180-match files (rv30_s.join). A missing file is refused."""
    if test in ("test_all19", "test_all25"):
        s = test[-2:]
        a = runs(R, vintage, cell, f"test_known{s}", seeds)
        if test == "test_all25" and DROP25:
            return a
        return rv30_s.join(a, runs(R, vintage, cell, f"test_rest{s}", seeds))
    out = []
    for sd in seeds:
        f = Path(R) / "answers" / vintage / f"{cell}_s{sd}__{test}.json"
        if not f.exists():
            raise FileNotFoundError(f"refused: missing answer file {f}")
        out.append(load_run(f, PROMPTS / f"{test}.jsonl"))
    return out


def club(terms, metric="exact", adjust=None):
    """r18_s.spec + r18_s.t_based; adjust: {label: per-seed constants} subtracted from each adapter's hits (the shuffle adjustment)."""
    S, info = r18_s.spec(terms, metric)
    if adjust:
        S = [(c, lab, b, m - np.asarray(adjust[(lab, b)])[:, None]) for c, lab, b, m in S]
    point = sum(c * m.mean() for c, _, _, m in S)
    t = r18_s.t_based(S, info, point)
    # zero variance exactly (t_based's no_variance) or to floating-point rounding (identical seeds can give per-seed means that differ
    # by 1e-15, so t_based returns a standard error near 1e-15 points instead): both read as "no variance"
    nv = bool(t.get("no_variance")) or t["se"] < 1e-9
    return {"point": 100 * float(point), "ci95": t["ci95"], "ci90": t["ci90"], "p": t["p"], "df": t["df"], "no_variance": nv,
            "se": t["se"], "n": {b: x[0] for b, x in info.items()}}


def shuffle_ref(run):
    """Exact mean exact-score accuracy over all permutations of one run's answers across its matches (a fraction)."""
    from collections import Counter
    rows = list(run.values())
    n = len(rows)
    a, t = Counter(r["g"] for r in rows if r["g"] is not None), Counter(r["gt"] for r in rows)
    return sum(a[s] * t[s] for s in a) / (n * n)


def significant(e, holm_p=None):
    p = e["p"] if holm_p is None else holm_p
    return (not e["no_variance"]) and p < 0.05 and e["ci95"][0] > 0


def negligible(e):
    return (abs(e["point"]) <= 5) if e["no_variance"] else (-5 < e["ci90"][0] and e["ci90"][1] < 5)


def one_sided(e):
    """The one-sided p in the predicted (positive) direction from the two-sided t p."""
    if e["no_variance"]:
        return 1.0
    return e["p"] / 2 if e["point"] > 0 else 1 - e["p"] / 2


def pool_terms(R, v, test, keys=None):
    out = []
    for c in CELLS:
        rs = runs(R, v, c, test)
        if keys is not None:
            rs = [{k: r[k] for k in keys if k in r} for r in rs]
        out.append((SIGN[c], f"{v}:{c}", test, rs))
    return out


def adjust_for(terms):
    """Each adapter's own shuffle reference, per seed, on the matches the contrast uses."""
    adj = {}
    for _, lab, t, rs in terms:
        adj[(lab, r18_s.base(t))] = [shuffle_ref(r) for r in rs]
    return adj


def neg(terms):
    return [(-c, lab, t, rs) for c, lab, t, rs in terms]


def analyse(R, g0, probe_dir, batch3, out):
    T19, T25 = "test_all19", "test_all25"
    pc = {}
    for v in ("v18", "v24"):
        for t in (T19, T25):
            tm = pool_terms(R, v, t)
            pc[(v, t)] = (tm, club(tm), club(tm, adjust=adjust_for(tm)))
    vd19_terms = pc[("v24", T19)][0] + neg(pc[("v18", T19)][0])
    vd25_terms = pc[("v24", T25)][0] + neg(pc[("v18", T25)][0])
    vd19, vd19s = club(vd19_terms), club(vd19_terms, adjust=adjust_for(vd19_terms))
    prem_terms = vd19_terms + neg(vd25_terms)
    out["pool_contrast"] = {f"{v} {t}": {"observed": x[1], "shuffle_adjusted": x[2]} for (v, t), x in pc.items()}
    out["vintage_difference_2019_20"] = {"observed": vd19, "shuffle_adjusted": vd19s}
    out["premium"] = club(prem_terms)
    leak = bool(g0 and g0.get("leak_flag", {}).get("raised"))

    def verdicts(kind):
        k = 1 if kind == "observed" else 2
        e1, e2 = pc[("v24", T19)][k], pc[("v18", T19)][k]
        e3 = vd19 if kind == "observed" else vd19s
        h = r13_s.holm({"H1": e1["p"], "H3": one_sided(e3)})
        H1 = significant(e1, h["H1"]["p_holm"])
        H3 = (not e3["no_variance"]) and h["H3"]["p_holm"] < 0.05
        H2 = "present" if significant(e2) else ("absent" if negligible(e2) and not leak else "not detected")
        e4 = {v: pc[(v, T25)][k] for v in ("v18", "v24")}
        H4 = not any(significant(e) for e in e4.values())
        return {"H1": H1, "H1_p_holm": h["H1"]["p_holm"], "H2": H2, "H3": H3, "H3_p_one_sided": one_sided(e3),
                "H3_p_one_sided_holm": h["H3"]["p_holm"], "H4": H4, "H4_negligible": {v: negligible(e) for v, e in e4.items()}}
    vo, vs = verdicts("observed"), verdicts("shuffle")
    out["verdicts"] = vo
    out["verdicts_shuffle_adjusted"] = vs
    out["shuffle_rule"] = {h: vo[h] != vs[h] for h in ("H1", "H2", "H3", "H4")}
    if not vo["H1"] or vo["H2"] == "present":
        count = "failed"
    elif vo["H3"] and vo["H4"]:
        count = "held"
    else:
        count = "failed in part"
    out["count"] = count
    out["leak_flag_raised"] = leak
    # pool-memory rule (G0's pool files)
    if g0:
        pm = g0.get("pool_memory", {})
        out["pool_memory_caveat"] = bool(pm.get("caveat")) and vo["H3"]
    # secondary: known-match split on the 200 probed matches (the 2024 base vintage's own P(true) >= 0.5)
    if probe_dir and (Path(probe_dir) / "base24__grid_audit_t19_v0.json").exists():
        meta = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(PROMPTS / "audit_t19_v0.jsonl")}
        known = set()
        for o in json.load(open(Path(probe_dir) / "base24__grid_audit_t19_v0.json")):
            pr = {(h, a): math.exp(l) for h, a, l in o["grid"]}
            m = meta[o["sample_idx"]]
            if pr.get(tuple(int(x) for x in m["score"].split("-")), 0) / sum(pr.values()) >= 0.5:
                known.add(m["fixture_id"])
        ids = [json.loads(l)["metadata"]["fixture_id"] for l in open(PROMPTS / "test_known19.jsonl")]
        ks, rest = [k for k in ids if k in known], [k for k in ids if k not in known]
        out["known_match_split"] = {"n_known": len(ks), "n_rest": len(rest),
                                    "known": club(pool_terms(R, "v24", "test_known19", ks)) if len(ks) > 2 else None,
                                    "rest": club(pool_terms(R, "v24", "test_known19", rest)) if len(rest) > 2 else None}
    # the practitioner's cost: the 2018 against the 2024 vintage's known-real arm, 2025-26, exact and stated result
    pr_terms = [(1, "v18:known_real", T25, runs(R, "v18", "known_real", T25)), (-1, "v24:known_real", T25, runs(R, "v24", "known_real", T25))]
    out["practitioner_cost"] = {"exact": club(pr_terms), "stated_result": club(pr_terms, "stated")}
    # result-line contrasts and the 200-match subset (descriptive)
    out["result_line"] = {f"{v} {t}": club(pc[(v, t)][0], "stated") for (v, t) in pc}
    out["subset_200"] = {f"{v} {t}": club(pool_terms(R, v, t)) for v in ("v18", "v24") for t in ("test_known19", "test_known25")}
    # for scale: always writing 1-1
    for t in ("test_known19", "test_known25", "test_rest19", "test_rest25"):
        s = [json.loads(l)["metadata"]["score"] for l in open(PROMPTS / f"{t}.jsonl")]
        out.setdefault("always_1_1_pct", {})[t] = 100 * s.count("1-1") / len(s)
    if batch3:
        T15 = "test_known15"
        e5 = club(pool_terms(R, "v18", T15))
        vd15_terms = pool_terms(R, "v24", T15) + neg(pool_terms(R, "v18", T15))
        cut = club(vd19_terms + neg(vd15_terms))
        H5 = significant(e5)
        out["batch3"] = {"H5": H5, "pool_contrast_v18_2015_16": e5, "pool_contrast_v24_2015_16": club(pool_terms(R, "v24", T15)),
                         "cutoff_difference": cut, "cutoff_credited": bool(count == "held" and H5 and cut["ci95"][0] > 0 and not cut["no_variance"])}
        out["cutoff_rule"] = ("the paper credits the cutoff" if out["batch3"]["cutoff_credited"] else
                              "a held H3 stays the effect of switching vintage; the earlier vintage did show the contrast on a season it read"
                              if H5 else "a held H3 carries the caveat that the earlier vintage showed no detectable contrast on a season it read")
    else:
        out["cutoff_rule"] = "batch 3 not run: the control was registered but not run"
    return out


def plain_t_interval(S_rows, teams_list, coef):
    """An independent computation of the club-aware t interval (no r18_s): S_rows = [(label, seeds x matches array)], coef per row."""
    from scipy import stats as ss
    n = S_rows[0][1].shape[1]
    d = sum(c * m.mean(0) for c, (_, m) in zip(coef, S_rows))
    e = d - d.mean()
    clubs = sorted({x for t in teams_list for x in t})
    G = len(clubs)
    v = 0.0
    for i in range(n):
        for j in range(n):
            if set(teams_list[i]) & set(teams_list[j]):
                v += e[i] * e[j]
    vd = G / (G - 1) * v / n ** 2
    iid = float(e @ e) / (n * (n - 1))
    parts = [(max(vd, iid), G - 1)]
    per = {}
    for c, (lab, m) in zip(coef, S_rows):
        per[lab] = per.get(lab, 0) + c * m.mean(1)
    for lab, x in per.items():
        if np.size(x) > 1:
            parts.append((float(np.var(x, ddof=1)) / np.size(x), np.size(x) - 1))
    var = sum(x for x, _ in parts)
    df = var ** 2 / sum(x ** 2 / k for x, k in parts)
    point = float(sum(c * m.mean() for c, (_, m) in zip(coef, S_rows)))
    h = ss.t.ppf(0.975, df) * math.sqrt(var)
    return 100 * point, [100 * (point - h), 100 * (point + h)]


def known_answer(repo):
    """Dry run item 11's known answers on the restored one-start files (rerun/restore_dec7/, MD5-checked; never the stale files)."""
    import r13_s as r13
    res = (HERE.parent / "rerun" / "restore_dec7").resolve()
    man = {}
    for line in open(res / "RESTORE_MANIFEST.tsv"):
        p = line.rstrip("\n").split("\t")
        if len(p) >= 4 and p[0] == "restored":
            man[p[1]] = p[3]
    read = set()
    global PROMPTS
    fails = []

    def restored(rel):
        f = res / rel
        if hashlib.md5(f.read_bytes()).hexdigest() != man.get(rel):
            raise AssertionError(f"{rel}: not the restore manifest's MD5")
        read.add(rel)
        return f

    P7, P30 = HERE.parent / "rerun" / "r7f2" / "prompts", res / "rerun" / "rv30" / "prompts"

    def tree_runs(tag, cell, test, seeds):
        out = []
        for s in seeds:
            if test.startswith("test_rest"):
                rel, pf = f"rerun/rv30/results/{tag}/{cell}_s{s}__{test}.json", P30 / f"{test}.jsonl"
            elif s >= 45:
                rel, pf = f"rerun/r10s/results/{tag}/{cell}_s{s}__{test}.json", P7 / f"{test}.jsonl"
            else:
                rel = f"rerun/r7f2/results/{cell}_s{s}__{test}.json" if tag == "l31i" else f"rerun/r8h1/results/{tag}/{cell}_s{s}__{test}.json"
                pf = P7 / f"{test}.jsonl"
            out.append(load_run(restored(rel), pf))
        return out

    TEAMS.clear()
    PROMPTS = Path("/nonexistent")
    for b, parts in (("test_all19", (P7 / "test_known19.jsonl", P30 / "test_rest19.jsonl")), ("test_known19", (P7 / "test_known19.jsonl",))):
        o = {}
        for p in parts:
            for line in open(p):
                m = json.loads(line)["metadata"]
                o[m["fixture_id"]] = (m["home_team"], m["away_team"])
        TEAMS[b] = o
    S5 = (42, 43, 44, 45, 46)

    def all380(tag, cell):
        return rv30_s.join(tree_runs(tag, cell, "test_known19", S5), tree_runs(tag, cell, "test_rest19", S5))

    terms = {tag: [(SIGN[c], f"{tag}:{c}", "test_all19", all380(tag, c)) for c in CELLS] for tag in ("mi", "l31i")}
    mi = club(terms["mi"])
    ref = json.load(open(HERE / "rv30_s.json"))["all_380"]["h1"]["models"]["mi"]
    print(f"K1 Mistral-7B pool contrast, all 380, five seeds: {mi['point']:+.2f} [{mi['ci95'][0]:+.2f}, {mi['ci95'][1]:+.2f}] "
          f"(macro rv30.a.pc.mi +13.2 [+4.2, +22.1]; rv30_s.json {ref['point']:+.4f} {[round(x, 4) for x in ref['ci95']]})")
    if not (abs(mi["point"] - ref["point"]) < 1e-9 and all(abs(x - y) < 1e-9 for x, y in zip(mi["ci95"], ref["ci95"]))
            and f"{mi['point']:+.1f}" == "+13.2" and [f"{x:+.1f}" for x in mi["ci95"]] == ["+4.2", "+22.1"]):
        fails.append("K1 Mistral-7B's pool contrast does not reproduce")
    l31 = club(terms["l31i"])
    vd = club(terms["mi"] + neg(terms["l31i"]))
    # independent: plain arrays and plain loops
    keys = sorted(set.intersection(*(set(r) for _, _, _, rs in terms["mi"] + terms["l31i"] for r in rs)))
    rows, coef = [], []
    for c, lab, _, rs in terms["mi"] + neg(terms["l31i"]):
        rows.append((lab, np.array([[int(r[k]["g"] == r[k]["gt"]) for k in keys] for r in rs], dtype=float)))
        coef.append(c)
    ip, ici = plain_t_interval(rows, [TEAMS["test_all19"][k] for k in keys], coef)
    print(f"K2 vintage difference with Mistral-7B and Llama-3.1-8B standing in: {vd['point']:+.4f} {[round(x, 4) for x in vd['ci95']]}; "
          f"difference of the two contrasts {mi['point'] - l31['point']:+.4f}; independent {ip:+.4f} {[round(x, 4) for x in ici]}")
    if not (abs(vd["point"] - (mi["point"] - l31["point"])) < 1e-9 and abs(vd["point"] - ip) < 1e-4 and all(abs(x - y) < 1e-4 for x, y in zip(vd["ci95"], ici))):
        fails.append("K2 the vintage difference")
    # K3: H3's one-sided p is half the two-sided p when the point is positive
    e = vd if vd["point"] > 0 else club(terms["l31i"] + neg(terms["mi"]))
    print(f"K3 one-sided p {one_sided(e):.6f} = two-sided {e['p']:.6f} / 2: {abs(one_sided(e) - e['p'] / 2) < 1e-15}")
    if abs(one_sided(e) - e["p"] / 2) > 1e-15:
        fails.append("K3 one-sided p")
    # K4: edge cases
    zero = [{k: dict(r[k], g=(9, 9)) for k in r} for r in terms["mi"][0][3]]
    ez = club([(1, "z", "test_all19", zero)] + terms["mi"][1:])
    print(f"K4 an arm with zero exact hits: point {ez['point']:+.2f} {[round(x, 2) for x in ez['ci95']]} (computed)")
    for test, same in (("test_known19", [tree_runs("mi", "known_real", "test_known19", (42,))[0]] * 5), ("test_all19", [terms["mi"][0][3][0]] * 5)):
        S, info = r18_s.spec([(1, "a", test, same), (-1, "b", test, same)], "exact")
        raw = r18_s.t_based(S, info, 0.0)
        en = club([(1, "a", test, same), (-1, "b", test, same)])
        print(f"K4 zero seed variance and no difference ({test}): t_based no_variance {bool(raw.get('no_variance'))}, se {raw['se']:.2e}; "
              f"read as no variance {en['no_variance']}, point {en['point']}, significant {significant(en)}, negligible {negligible(en)}")
        if not (en["no_variance"] and en["point"] == 0 and not significant(en) and negligible(en)):
            fails.append(f"K4 zero variance {test}")
    try:
        PROMPTS = HERE.parent / "rerun" / "r7f2" / "prompts"
        runs(res / "nowhere", "v18", "known_real", "test_known19")
        fails.append("K4 a missing file was not refused")
    except FileNotFoundError as x:
        print("K4 a missing file is refused:", str(x)[:80])
    print(f"restored files read: {len(read)}, each with the restore manifest's MD5")
    print("KNOWN ANSWER", "PASSES" if not fails else f"FAILS: {fails}")
    return 0 if not fails else 1


DROP25 = False


def main():
    global PROMPTS, DROP25
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--prompts", type=Path)
    ap.add_argument("--g0", type=Path)
    ap.add_argument("--probe-dir", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--batch3", action="store_true")
    ap.add_argument("--drop25", action="store_true")
    ap.add_argument("--expect", default=None)
    ap.add_argument("--known-answer", action="store_true")
    a = ap.parse_args()
    sys.path.insert(0, str(a.repo / "src"))
    from parsing import parse_output
    n_pinned = pin_check()
    print(f"code pinned: {n_pinned} analysis modules and the parser have their registered md5")
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    r18_s.teams = teams  # spec() looks teams up in r18_s at call time
    if a.known_answer:
        sys.exit(known_answer(a.repo))
    PROMPTS, DROP25 = a.prompts, a.drop25
    g0 = json.load(open(a.g0)) if a.g0 and a.g0.exists() else None
    out = {"status": "registered: notes/predictions_rv39_pit_remedy.md", "definitions": __doc__}
    analyse(a.results, g0, a.probe_dir, a.batch3, out)
    v = out["verdicts"]
    for k, e in out["pool_contrast"].items():
        x = e["observed"]
        print(f"pool contrast {k}: {x['point']:+.1f} [{x['ci95'][0]:+.1f}, {x['ci95'][1]:+.1f}] p {x['p']:.3g}; shuffle-adjusted "
              f"{e['shuffle_adjusted']['point']:+.1f}")
    x = out["vintage_difference_2019_20"]["observed"]
    print(f"vintage difference 2019-20: {x['point']:+.1f} [{x['ci95'][0]:+.1f}, {x['ci95'][1]:+.1f}], one-sided p {v['H3_p_one_sided']:.3g} "
          f"(Holm {v['H3_p_one_sided_holm']:.3g}); premium {out['premium']['point']:+.1f}")
    print(f"H1 {'holds' if v['H1'] else 'fails'} (Holm p {v['H1_p_holm']:.3g}); H2 reads \"{v['H2']}\"; H3 {'holds' if v['H3'] else 'fails'}; "
          f"H4 {'holds' if v['H4'] else 'fails'}; shuffle rule moved {[k for k, d in out['shuffle_rule'].items() if d] or 'nothing'}")
    print(f"COUNT: {out['count']}; cutoff rule: {out['cutoff_rule']}" + (f"; H5 {'held' if out['batch3']['H5'] else 'failed'}" if a.batch3 else ""))
    if a.out:
        a.out.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    if a.expect:
        got = {"count": out["count"].replace(" ", "_"), "H1": str(v["H1"]), "H2": v["H2"].replace(" ", "_"), "H3": str(v["H3"]), "H4": str(v["H4"])}
        if a.batch3:
            got["H5"] = str(out["batch3"]["H5"])
            got["cutoff"] = str(out["batch3"]["cutoff_credited"])
        want = dict(kv.split("=") for kv in a.expect.split())
        bad = {k: (got.get(k), w) for k, w in want.items() if got.get(k) != w}
        print("EXPECTED" if not bad else f"NOT AS EXPECTED: {bad}")
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
