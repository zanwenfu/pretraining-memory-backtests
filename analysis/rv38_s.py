"""Round rv38, the answer-form test (Option C): the registered analysis (notes/predictions_rv38_answerform.md, Measures, Hypotheses and
reading rules, How the paper counts). CPU only, from saved outputs; run on the laptop with nice -n 10.

    python analysis/rv38_s.py --results R --rv32 R32 --prompts P --runs RUNS --drops DROPS --manifest M --out analysis/rv38_s.json
                                                          the registered run (R: results_rv38; R32: rv32's results tree, for the reused
                                                          label runs of l3i and q7i; P: data/prompts_rv32; RUNS: the run log's list of
                                                          runs present, "tag form seed" per line, plus "contingency l3i q7i" if rv32's
                                                          label runs were rerun; DROPS: forms that cannot be read, "tag form shown|hidden";
                                                          M: rerun/restore_dec7/RESTORE_MANIFEST_rv38.tsv, against which every reused rv32
                                                          file read is md5-checked). Form SR's candidate mass is the 108 rows' total and
                                                          the result lines' mass after a score (both >= 0.5, or the drop list names it).
    python analysis/rv38_s.py ... --out F --expect '{"t1": "held", ...}'     stand-in scenarios: exit 1 unless the readings equal these
    python analysis/rv38_s.py --known-answer --rv32 R32 --prompts P [--rv17 G --main-l3i DIR --main-l3i-10s DIR] [--widths-out F]
                                                          the known answers, then the widths (dry run step 6; widths and chances only)
Measures (every RPS x 100; shares of full recall as fractions):
  per match and run: L, W -> the 3 candidates' normalised probabilities; SR -> Q (the written result line after each score line,
  weighted by the score line: rv38_forms.sr_dists) and G (the result summed from the 36 score lines, reported as SRg); T -> the 11
  totals; ST -> the totals summed from SR's grid. RPS: rv38_forms.rps_result (= r9_g2.rps3, checked) and rps_total.
  D(f - g) = [RPS(g,19) - RPS(f,19)] - [RPS(g,25) - RPS(f,25)], names shown; F = RPS(g,19) - [RPS(g,25) - RPS(f,25)]; D_n = D / F with
  the delta-method interval through (d_i - D_n f_i) / F (and the version with F fixed). Pooled: the two knowing models, weights 1/2.
  NG(f) = [RPS(f,19,h) - RPS(f,19,s)] - [RPS(f,25,h) - RPS(f,25,s)], scale RPS(f,19,h) - [RPS(f,25,h) - RPS(f,25,s)]. E3 = NG(f) - NG(g).
  SM: the names gain on P(true score) in SR's grid, scale [1 - P(19,h)] - [P(25,s) - P(25,h)].
  Intervals: rv12_s.club_v (the paper's club-aware t interval, Satterthwaite, seeds pooled; teams of the 380-match files read from P).
  A difference whose every term is identical gives a zero-width interval; values below 1e-9 (x 100) are read as exactly zero.
Every guard raises explicitly (never assert).
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "rerun" / "rv38"))
import r18_s  # noqa: E402
import rv12_s  # noqa: E402
from r13_s import holm  # noqa: E402
from r9_g2 import rps3  # noqa: E402
import rv38_forms as F  # noqa: E402

TESTS = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")
T19, M19, T25, M25 = TESTS
KNOWING, CONTROLS = ("l3i", "mn"), ("q7i", "o7i")
TAGS = KNOWING + CONTROLS
SEEDS = (42, 43, 44)
NEW_FORMS = {"l3i": ("W", "T", "SR"), "q7i": ("W", "T", "SR"), "mn": ("L", "W", "T", "SR"), "o7i": ("L", "W", "T", "SR")}
SOURCE = {"L": "L", "W": "W", "T": "T", "SR": "SR", "SRg": "SR", "ST": "SR"}  # each measure's run form
TYPES = {"SR-L": ("SR", "L"), "ST-T": ("ST", "T"), "W-L": ("W", "L")}
REPORTED_TYPES = {"SRg-L": ("SRg", "L")}
NG_FORMS = ("L", "W", "SR", "SRg", "T", "ST")
MARGIN_D, MARGIN_NG, BAR = 0.15, 0.10, 0.05
EPS = 1e-9


class Refuse(Exception):
    pass


def need(c, m):
    if not c:
        raise Refuse(m)


# ---- teams of the 380-match tests (for the club-aware interval) ---------------------------------------------------------------
PROMPTS = {"dir": None}


@functools.lru_cache(maxsize=None)
def teams_380(b):
    out = {}
    for line in open(Path(PROMPTS["dir"]) / f"{b}.jsonl", encoding="utf-8"):
        m = json.loads(line)["metadata"]
        out[m["fixture_id"]] = (m["home_team"], m["away_team"])
    return out


_teams0 = r18_s.teams


def teams(test):
    b = r18_s.base(test)
    if b in ("test_all19", "test_all25") and PROMPTS["dir"]:
        return teams_380(b)
    if b.startswith("test_fake"):
        return FAKE_TEAMS[b]
    return _teams0(test)


FAKE_TEAMS = {}
r18_s.teams = teams


def rows_of(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


# ---- intervals ---------------------------------------------------------------------------------------------------------------------
def civ(terms):
    """rv12_s.club_v with a guard for exactly-zero differences (every term identical)."""
    e = rv12_s.club_v(terms)
    if abs(e.get("se") or 0.0) < EPS:
        p = 0.0 if abs(e["point"]) < EPS else e["point"]
        e.update({"point": p, "ci95": [p, p], "ci90": [p, p], "p": 1.0 if p == 0.0 else 0.0, "se": 0.0, "df": None, "no_variance": True})
    elif abs(e["point"]) < EPS:
        e["point"] = 0.0
    return e


def tq(df, q):
    return stats.t.ppf(q, df) if df else 0.0


def scaled(terms_d, terms_f):
    """D, F, D_n and its intervals (delta method; and with F fixed)."""
    d = civ(terms_d)
    f_point = 100 * float(sum(c * np.mean([np.mean(list(r.values())) for r in rs]) for c, _, _, rs in terms_f))
    need(abs(f_point) > EPS, "full-recall scale is zero")
    dn = d["point"] / f_point
    delta = [(c / (f_point / 100), lab, t, rs) for c, lab, t, rs in terms_d] + \
            [(-dn * c / (f_point / 100), lab, t, rs) for c, lab, t, rs in terms_f]
    e = civ(delta)
    se_n = (e.get("se") or 0.0) / 100
    df = e.get("df")
    out = {k: d[k] for k in ("point", "ci95", "ci90", "p", "df", "se", "se_club", "se_seed") if k in d}
    out.update({"full_recall": f_point, "point_n": dn,
                "ci95_n": [dn - tq(df, 0.975) * se_n, dn + tq(df, 0.975) * se_n],
                "ci90_n": [dn - tq(df, 0.95) * se_n, dn + tq(df, 0.95) * se_n], "df_n": df,
                "ci90_n_f_fixed": [d["ci90"][0] / f_point, d["ci90"][1] / f_point]})
    return out


def reading(e, margin, p_holm):
    if p_holm is not None and p_holm < 0.05 and e["ci95"][0] > 0:
        return "reaches" if e["point_n"] >= BAR else "detected, below the bar"
    if p_holm is not None and p_holm < 0.05 and e["ci95"][1] < 0:
        return "negative"
    if e["ci95"][0] <= 0 <= e["ci95"][1] and e["ci90_n"][1] < margin:
        return "bounded"
    return "inconclusive"


def holm_read(cells, margin):
    """cells: {name: e or None}; Holm over the readable ones, then the reading."""
    ps = {k: e["p"] for k, e in cells.items() if e is not None}
    h = holm(ps) if ps else {}
    for k, e in cells.items():
        if e is not None:
            e["p_holm"] = h[k]["p_holm"]
            e["reading"] = reading(e, margin, e["p_holm"])
    return cells


# ---- loading -------------------------------------------------------------------------------------------------------------------
def load_json(p):
    try:
        return json.load(open(p))
    except FileNotFoundError:
        raise Refuse(f"missing {p}")


class Data:
    """Per (tag, measure, test): list over seeds of {match: value}; plus accuracies, P(true score), consistency."""

    def __init__(self, results, rv32, prompts, runs_file, drops_file, manifest=None):
        self.P = Path(prompts)
        PROMPTS["dir"] = str(self.P)
        teams_380.cache_clear()
        self.truth = {t: {r["metadata"]["fixture_id"]: r for r in rows_of(self.P / f"{t}.jsonl")} for t in TESTS}
        self.order = {t: list(self.truth[t]) for t in TESTS}
        listed, contingency = set(), set()
        for line in open(runs_file):
            p = line.split()
            if not p:
                continue
            if p[0] == "contingency":
                contingency |= set(p[1:])
            else:
                need(len(p) == 3, f"run list line {line!r}")
                listed.add((p[0], p[1], int(p[2])))
        self.drops = set()
        if drops_file and Path(drops_file).exists():
            for line in open(drops_file):
                p = line.split()
                if p:
                    need(len(p) == 3 and p[2] in ("shown", "hidden"), f"drop line {line!r}")
                    self.drops.add((p[0], p[1], p[2]))
        R = Path(results)
        present = set()
        for tag in TAGS:
            for form in ("L", "W", "T", "SR"):
                for s in SEEDS:
                    have = [(R / tag / "probs" / f"{form}_s{s}__{t}.json").exists() for t in TESTS]
                    need(all(have) or not any(have), f"{tag} {form} s{s}: probability files for some tests only")
                    if all(have):
                        present.add((tag, form, s))
        need(present == listed, f"the files present differ from the run list: present only {sorted(present - listed)[:6]}, "
                                f"listed only {sorted(listed - present)[:6]}")
        self.src = {}
        for tag in TAGS:
            for form in ("L", "W", "T", "SR"):
                seeds = [s for s in SEEDS if (tag, form, s) in present]
                if tag in ("l3i", "q7i") and form == "L":
                    r32 = Path(rv32) if rv32 else None
                    have32 = [s for s in SEEDS if r32 and all((r32 / tag / "probs" / f"known_real_s{s}__{t}.json").exists() for t in TESTS)]
                    if tag in contingency:
                        need(seeds and not have32, f"{tag} L: the contingency needs the reruns and not rv32's files (both or neither present)")
                        self.src[tag, form] = [(R / tag, f"L_s{s}", s) for s in seeds]
                    else:
                        need(have32 and not seeds, f"{tag} L: rv32's reused runs must be present and no rerun (both or neither present)")
                        self.src[tag, form] = [(r32 / tag, f"known_real_s{s}", s) for s in have32]
                else:
                    need(not (tag in ("l3i", "q7i") and form == "L" and seeds), "unexpected")
                    self.src[tag, form] = [(R / tag, f"{form}_s{s}", s) for s in seeds]
        # rv32's reused label files: their md5 against the restore manifest (registration, "Every new output file records")
        self.rv32_md5_checked = None
        if manifest:
            man = {}
            for line in open(manifest, encoding="utf-8"):
                p = line.rstrip("\n").split("\t")
                if len(p) >= 4 and p[1].startswith("results_rv32/"):
                    man[p[1][len("results_rv32/"):]] = p[3]
            n = 0
            for tag in ("l3i", "q7i"):
                for d, name, s in (self.src[tag, "L"] if tag not in contingency else []):
                    for t in TESTS:
                        for rel in [f"{tag}/probs/{name}__{t}.json"] + ([f"{tag}/{name}__{t}.json"] if t in (T19, T25) else []):
                            f = Path(rv32) / rel
                            need(rel in man, f"rv32 file {rel} is not in the restore manifest {manifest}")
                            need(hashlib.md5(f.read_bytes()).hexdigest() == man[rel], f"rv32 file {rel}: md5 differs from the restore manifest")
                            n += 1
            self.rv32_md5_checked = n
        self.V, self.acc, self.pts, self.cons, self.mass = {}, {}, {}, {}, {}
        self.mass_parts, self.sharp, self.top, self.acc_tot, self.acc_score, self.agree_sr, self.mix = {}, {}, {}, {}, {}, {}, {}
        for (tag, form), runs in self.src.items():
            for d, name, s in runs:
                for t in TESTS:
                    rows = load_json(d / "probs" / f"{name}__{t}.json")
                    need([x["fixture_id"] for x in rows] == self.order[t], f"{d}/{name}__{t}: rows are not the prompt file's matches in order")
                    vals = defaultdict(dict)
                    masses, parts = [], defaultdict(list)
                    for x in rows:
                        fid, md = x["fixture_id"], self.truth[t][x["fixture_id"]]["metadata"]
                        h, a = (int(v) for v in md["score"].split("-"))
                        if form in ("L", "W"):
                            p, m = F.dist_result(x["lp"])
                            vals["res"][fid] = F.rps_result(p, md["result"])
                            vals["sharp_res"][fid] = max(p)
                        elif form == "T":
                            p, m = F.dist_total(x["lp"])
                            vals["tot"][fid] = F.rps_total(p, h + a)
                            vals["sharp_tot"][fid] = max(p)
                            vals["top"][fid] = F.TOTALS[max(range(len(p)), key=lambda i: p[i])]
                        else:
                            dd = F.sr_dists(x["lp"], md)
                            # the registered candidate mass of form SR: the 108 rows' total (= the 36 score lines' total x the result
                            # lines' grid-weighted mass after a score), and the result lines' mass after a score; both must be >= 0.5
                            m108 = dd["mass36"] * dd["result_mass"]
                            m = min(m108, dd["result_mass"])
                            parts["rows108"].append(m108)
                            parts["result_lines"].append(dd["result_mass"])
                            parts["score_lines36"].append(dd["mass36"])
                            vals["Q"][fid] = F.rps_result(dd["Q"], md["result"])
                            vals["G"][fid] = F.rps_result(dd["G"], md["result"])
                            vals["ST"][fid] = F.rps_total(dd["ST"], h + a)
                            vals["pts"][fid] = dd["p_true_score"]
                            vals["c"][fid] = dd["c"]
                            vals["rmass"][fid] = dd["result_mass"]
                            vals["sharp_Q"][fid], vals["sharp_G"][fid], vals["sharp_ST"][fid] = max(dd["Q"]), max(dd["G"]), max(dd["ST"])
                        masses.append(m)
                    if form == "SR":
                        mp = {k: float(np.mean(v)) for k, v in parts.items()}
                        self.mass_parts.setdefault((tag, form, t), []).append(mp)
                        self.mass.setdefault((tag, form, t), []).append(min(mp["rows108"], mp["result_lines"]))
                    else:
                        self.mass.setdefault((tag, form, t), []).append(float(np.mean(masses)))
                    if form in ("L", "W"):
                        self.V.setdefault((tag, form, t), []).append(vals["res"])
                        self.sharp.setdefault((tag, form, t), []).append(vals["sharp_res"])
                    elif form == "T":
                        self.V.setdefault((tag, "T", t), []).append(vals["tot"])
                        self.sharp.setdefault((tag, "T", t), []).append(vals["sharp_tot"])
                        self.top.setdefault((tag, t), []).append(vals["top"])
                    else:
                        self.V.setdefault((tag, "SR", t), []).append(vals["Q"])
                        self.V.setdefault((tag, "SRg", t), []).append(vals["G"])
                        self.V.setdefault((tag, "ST", t), []).append(vals["ST"])
                        self.pts.setdefault((tag, t), []).append(vals["pts"])
                        self.cons.setdefault((tag, t), []).append(vals["c"])
                        self.mass_parts.setdefault((tag, "SR_rmass", t), []).append(vals["rmass"])
                        for meas, k in (("SR", "sharp_Q"), ("SRg", "sharp_G"), ("ST", "sharp_ST")):
                            self.sharp.setdefault((tag, meas, t), []).append(vals[k])
                    if t in (T19, T25):  # the sampled lines (names shown): accuracy, written mix, SR's agreement with its own score
                        ans = load_json(d / f"{name}__{t}.json")
                        need([x["fixture_id"] for x in ans] == self.order[t], f"{d}/{name}__{t}: answers out of order")
                        acc, acc_t, acc_s, agr, mix = {}, {}, {}, {}, defaultdict(int)
                        for x in ans:
                            r = self.truth[t][x["fixture_id"]]
                            md = r["metadata"]
                            v = F.parse(form, x["raw_output"], r)
                            h, a = (int(z) for z in md["score"].split("-"))
                            if form == "T":
                                acc_t[x["fixture_id"]] = 1.0 if v == h + a else 0.0
                                mix[str(v)] += 1
                                continue
                            got = v if form in ("L", "W") else (v[2] if v else None)
                            acc[x["fixture_id"]] = 1.0 if got == md["result"] else 0.0
                            mix[str(got)] += 1
                            if form == "SR":
                                acc_s[x["fixture_id"]] = 1.0 if v and (v[0], v[1]) == (h, a) else 0.0
                                if v:
                                    agr[x["fixture_id"]] = 1.0 if F.res_of(v[0], v[1]) == v[2] else 0.0
                        if form == "T":
                            self.acc_tot.setdefault((tag, t), []).append(acc_t)
                        else:
                            self.acc.setdefault((tag, form, t), []).append(acc)
                        if form == "SR":
                            self.acc_score.setdefault((tag, t), []).append(acc_s)
                            self.agree_sr.setdefault((tag, t), []).append(agr)
                        self.mix.setdefault((tag, form, t), []).append(dict(mix))
        # a run whose candidate mass is under 0.5 must be in the drop list (the reader's gate and this file agree; for form SR the
        # registered mass is the 108 rows' total and the result lines' mass after a score, the smaller of the two)
        for (tag, form, t), ms in self.mass.items():
            ver = "hidden" if t.endswith("_mask") else "shown"
            if min(ms) < 0.5:
                need((tag, form, ver) in self.drops, f"{tag} {form} {t}: candidate mass {min(ms):.3f} < 0.5 but not in the drop list")

    def readable(self, tag, measure, version="shown"):
        form = SOURCE[measure]
        if len(self.src.get((tag, form), [])) < 2:
            return False
        if (tag, form, "shown") in self.drops:
            return False
        if version == "hidden" and (tag, form, "hidden") in self.drops:
            return False
        return True

    def runs(self, tag, measure, t):
        return self.V[(tag, measure, t)]


# ---- cells ---------------------------------------------------------------------------------------------------------------------
def d_terms(D, tag, f, g, w=1.0):
    lf, lg = f"{tag}:{SOURCE[f]}", f"{tag}:{SOURCE[g]}"
    td = [(w, lg, T19, D.runs(tag, g, T19)), (-w, lf, T19, D.runs(tag, f, T19)), (-w, lg, T25, D.runs(tag, g, T25)),
          (w, lf, T25, D.runs(tag, f, T25))]
    tf = [(w, lg, T19, D.runs(tag, g, T19)), (-w, lg, T25, D.runs(tag, g, T25)), (w, lf, T25, D.runs(tag, f, T25))]
    return td, tf


def ng_terms(D, tag, f, w=1.0):
    lab = f"{tag}:{SOURCE[f]}"
    td = [(w, lab, M19, D.runs(tag, f, M19)), (-w, lab, T19, D.runs(tag, f, T19)), (-w, lab, M25, D.runs(tag, f, M25)),
          (w, lab, T25, D.runs(tag, f, T25))]
    tf = [(w, lab, M19, D.runs(tag, f, M19)), (-w, lab, M25, D.runs(tag, f, M25)), (w, lab, T25, D.runs(tag, f, T25))]
    return td, tf


def neg(terms):
    return [(-c, lab, t, rs) for c, lab, t, rs in terms]


def comparison(D, tag, f, g):
    if not (D.readable(tag, f) and D.readable(tag, g)):
        return None
    return scaled(*d_terms(D, tag, f, g))


def pooled(D, f, g):
    if not all(D.readable(k, f) and D.readable(k, g) for k in KNOWING):
        return None
    td, tf = [], []
    for k in KNOWING:
        a, b = d_terms(D, k, f, g, 0.5)
        td += a
        tf += b
    return scaled(td, tf)


def names_gain(D, tag, f):
    if not D.readable(tag, f, "hidden"):
        return None
    return scaled(*ng_terms(D, tag, f))


def e3(D, tag, f, g, w=1.0):
    """E3 = NG(f) - NG(g) (x 100), or None if either names-hidden version cannot be read."""
    if not (D.readable(tag, f, "hidden") and D.readable(tag, g, "hidden")):
        return None
    a, _ = ng_terms(D, tag, f, w)
    b, _ = ng_terms(D, tag, g, w)
    return civ(a + neg(b))


def minus(D, tags_w_k, tag_c, f, g, kind="D"):
    """knowing value (one model or the pooled pair, weights given) minus a control's, same matches, one club-aware interval."""
    td = []
    for k, w in tags_w_k:
        td += (d_terms(D, k, f, g, w)[0] if kind == "D" else ng_terms(D, k, f, w)[0])
    td += neg(d_terms(D, tag_c, f, g)[0] if kind == "D" else ng_terms(D, tag_c, f)[0])
    return civ(td)


def sm_cell(D, tag):
    if not D.readable(tag, "SR", "hidden"):
        return None
    lab = f"{tag}:SR"
    P = {t: D.pts[(tag, t)] for t in TESTS}
    td = [(1, lab, T19, P[T19]), (-1, lab, M19, P[M19]), (-1, lab, T25, P[T25]), (1, lab, M25, P[M25])]
    mean = lambda t: float(np.mean([np.mean(list(r.values())) for r in P[t]]))
    f_point = 100 * (1 - mean(M19) - (mean(T25) - mean(M25)))
    d = civ(td)
    dn = d["point"] / f_point
    tf = [(-1, lab, M19, P[M19]), (-1, lab, T25, P[T25]), (1, lab, M25, P[M25])]
    e = civ([(c / (f_point / 100), l, t, r) for c, l, t, r in td] + [(-dn * c / (f_point / 100), l, t, r) for c, l, t, r in tf])
    se_n, df = (e.get("se") or 0.0) / 100, e.get("df")
    out = {k: d[k] for k in ("point", "ci95", "ci90", "p", "df") if k in d}
    out.update({"full_recall": f_point, "point_n": dn, "ci95_n": [dn - tq(df, 0.975) * se_n, dn + tq(df, 0.975) * se_n],
                "ci90_n": [dn - tq(df, 0.95) * se_n, dn + tq(df, 0.95) * se_n]})
    return out


def written_line(D, tag_ws):
    """The written-line version of Test 1 on accuracy (100 for a perfect forecast): (SR - L), higher is better."""
    for tag, _ in tag_ws:
        if not all((tag, f, t) in D.acc for f in ("L", "SR") for t in (T19, T25)):
            return None
    td, tf = [], []
    for tag, w in tag_ws:
        A = lambda f, t: D.acc[(tag, f, t)]
        lf, lg = f"{tag}:SR", f"{tag}:L"
        td += [(w, lf, T19, A("SR", T19)), (-w, lg, T19, A("L", T19)), (-w, lf, T25, A("SR", T25)), (w, lg, T25, A("L", T25))]
        tf += [(-w, lg, T19, A("L", T19)), (-w, lf, T25, A("SR", T25)), (w, lg, T25, A("L", T25))]
    d = civ(td)
    mean = lambda rs: float(np.mean([np.mean(list(r.values())) for r in rs]))
    f_point = 100 * sum(w * (1 - mean(D.acc[(tag, "L", T19)]) - (mean(D.acc[(tag, "SR", T25)]) - mean(D.acc[(tag, "L", T25)])))
                        for tag, w in tag_ws)
    dn = d["point"] / f_point if abs(f_point) > EPS else float("nan")
    e = civ([(c / (f_point / 100), l, t, r) for c, l, t, r in td] + [(-dn * c / (f_point / 100), l, t, r) for c, l, t, r in tf])
    se_n, df = (e.get("se") or 0.0) / 100, e.get("df")
    out = {k: d[k] for k in ("point", "ci95", "ci90", "p", "df") if k in d}
    out.update({"full_recall": f_point, "point_n": dn, "ci95_n": [dn - tq(df, 0.975) * se_n, dn + tq(df, 0.975) * se_n],
                "ci90_n": [dn - tq(df, 0.95) * se_n, dn + tq(df, 0.95) * se_n]})
    return out


# ---- the registered analysis ---------------------------------------------------------------------------------------------------
def analyse(D) -> dict:
    out = {"status": "registered: notes/predictions_rv38_answerform.md (Option C), before any GPU job", "cells": {}, "placebo": {},
           "e3": {}, "sm": {}, "consistency": {}, "reported": {}, "descriptive": {}, "drops": sorted(" ".join(x) for x in D.drops)}
    C = out["cells"]
    # per-model comparisons (knowing: Holm over six; controls: read as the placebo, no Holm)
    per_model = {}
    for tag in TAGS:
        for ty, (f, g) in {**TYPES, **REPORTED_TYPES}.items():
            per_model[(tag, ty)] = comparison(D, tag, f, g)
    holm_read({f"{k}.{ty}": per_model[(k, ty)] for k in KNOWING for ty in TYPES}, MARGIN_D)
    holm_read({f"{k}.SRg-L": per_model[(k, "SRg-L")] for k in KNOWING}, MARGIN_D)
    for c in CONTROLS:  # the controls' own comparisons are the placebo; their readings (Holm over their four) are reported only
        holm_read({ty: per_model[(c, ty)] for ty in list(TYPES) + list(REPORTED_TYPES)}, MARGIN_D)
    for tag in TAGS:
        for ty in list(TYPES) + list(REPORTED_TYPES):
            C.setdefault(tag, {})[ty] = per_model[(tag, ty)]
    # pooled cells: Holm family C
    pool = {ty: pooled(D, f, g) for ty, (f, g) in TYPES.items()}
    holm_read(pool, MARGIN_D)
    pool_g = pooled(D, "SRg", "L")
    holm_read({"SRg-L": pool_g}, MARGIN_D)
    C["pooled"] = dict(pool, **{"SRg-L": pool_g})
    # names gains: family N (NG(T) in the two knowing models); reported per model over six forms
    ng = {(tag, f): names_gain(D, tag, f) for tag in TAGS for f in NG_FORMS}
    famN = holm_read({k: (None if ng[(k, "T")] is None else dict(ng[(k, "T")])) for k in KNOWING}, MARGIN_NG)
    for tag in TAGS:
        holm_read({f: ng[(tag, f)] for f in NG_FORMS}, MARGIN_NG)
        C[tag]["NG"] = {f: (ng[(tag, f)] if ng[(tag, f)] is not None else "cannot be read") for f in NG_FORMS}
    for k in KNOWING:
        C[k]["NG_T_family_N"] = famN[k] if famN[k] is not None else "cannot be read"
    # E3 for every comparison type, per model and pooled
    E3 = {}
    for ty, (f, g) in {**TYPES, **REPORTED_TYPES}.items():
        for tag in TAGS:
            E3[(tag, ty)] = e3(D, tag, f, g)
        if all(E3[(k, ty)] is not None for k in KNOWING):
            a = []
            for k in KNOWING:
                a += ng_terms(D, k, f, 0.5)[0] + neg(ng_terms(D, k, g, 0.5)[0])
            E3[("pooled", ty)] = civ(a)
        else:
            E3[("pooled", ty)] = None
    out["e3"] = {f"{k}.{ty}": (v if v is not None else "cannot be read") for (k, ty), v in E3.items()}
    # adjustment 1: the placebo, per type and for NG(T)
    for ty in list(TYPES) + ["NG.T"]:
        ctl = {}
        for c in CONTROLS:
            e = (per_model[(c, ty)] if ty != "NG.T" else ng[(c, "T")])
            if e is None:
                continue
            fires = abs(e["point_n"]) >= 0.10 or e["ci95"][0] > 0 or e["ci95"][1] < 0
            ctl[c] = {"point_n": e["point_n"], "ci95": e["ci95"], "fires": bool(fires)}
        out["placebo"][ty] = {"controls_read": sorted(ctl), "per_control": ctl, "fires": any(v["fires"] for v in ctl.values()),
                              "not_completed": not ctl}
    cells_by_type = {ty: [("pooled", C["pooled"][ty])] + [(k, C[k][ty]) for k in KNOWING] for ty in TYPES}
    cells_by_type["NG.T"] = [(k, C[k]["NG_T_family_N"]) for k in KNOWING]
    for ty, cells in cells_by_type.items():
        pl = out["placebo"][ty]
        for who, e in cells:
            if not isinstance(e, dict):
                continue
            e["adjusted_reading"] = e["reading"]
            if pl["not_completed"]:
                e["adjusted_reading"] = "not completed"
                continue
            if pl["fires"]:
                if e["reading"] == "bounded":
                    e["adjusted_reading"] = "inconclusive"
                elif e["reading"] == "reaches":
                    tags_w = [(k, 0.5) for k in KNOWING] if who == "pooled" else [(who, 1.0)]
                    keep, diffs = True, {}
                    for c, v in pl["per_control"].items():
                        if not v["fires"]:
                            continue
                        if ty == "NG.T":
                            dd = minus(D, tags_w, c, "T", None, kind="NG")
                        else:
                            f, g = TYPES[ty]
                            dd = minus(D, tags_w, c, f, g)
                        diffs[c] = {"point": dd["point"], "ci95": dd["ci95"]}
                        keep = keep and dd["ci95"][0] > 0
                    e["placebo_minus_control"] = diffs
                    if not keep:
                        e["adjusted_reading"] = "inconclusive"
    # adjustment 2: names hidden, relative to the controls whose comparison and E3 can both be read (one control alone if only one
    # can); the check cannot be made only if the knowing E3 cannot be read or no control's can (registration, Adjustments, item 2)
    for ty in TYPES:
        ctl = [c for c in out["placebo"][ty]["controls_read"] if E3[(c, ty)] is not None]
        for who, e in cells_by_type[ty]:
            if not isinstance(e, dict) or e.get("adjusted_reading") != "reaches":
                continue
            ek = E3[(who, ty)]
            if ek is None or not ctl:
                e["adjusted_reading"] = "reaches, not confirmed by names hidden"
                e["names_hidden_check"] = "cannot be read"
                continue
            ec = [E3[(c, ty)] for c in ctl]
            dc = [per_model[(c, ty)]["point"] for c in ctl]
            dk_rel = e["point"] - float(np.mean(dc))
            e3_rel = ek["point"] - float(np.mean([x["point"] for x in ec]))
            ok = dk_rel > 0 and e3_rel >= 0.5 * dk_rel
            e["names_hidden_check"] = {"D_k_minus_D_c": dk_rel, "E3_k_minus_E3_c": e3_rel, "confirmed": bool(ok), "controls_used": ctl}
            if not ok:
                e["adjusted_reading"] = "reaches, not confirmed by names hidden"
    # E3 beside every counted "bounded"
    for ty in TYPES:
        for who, e in cells_by_type[ty]:
            if isinstance(e, dict) and e.get("reading") == "bounded":
                ek = E3[(who, ty)]
                e["e3_beside_bounded"] = None if ek is None else {"point": ek["point"], "ci95": ek["ci95"]}
    # SM, the manipulation check
    sm = holm_read({k: sm_cell(D, k) for k in KNOWING}, MARGIN_NG)
    for c in CONTROLS:
        sm[c] = sm_cell(D, c)
        if sm[c] is not None:
            sm[c]["reading"] = reading(sm[c], MARGIN_NG, sm[c]["p"])
    out["sm"] = {k: (v if v is not None else "cannot be read") for k, v in sm.items()}
    rk = [sm[k]["reading"] if sm[k] else None for k in KNOWING]
    sm_case = "reaches" if all(r == "reaches" for r in rk) else "bounded" if all(r == "bounded" for r in rk) else "other"
    # the tests
    adj = lambda e: e.get("adjusted_reading", e.get("reading")) if isinstance(e, dict) else "not completed"
    p1, m1 = C["pooled"]["SR-L"], [C[k]["SR-L"] for k in KNOWING]
    if not isinstance(p1, dict) or adj(p1) == "not completed":
        t1 = "not completed"
    elif adj(p1) == "reaches" and not any(adj(e) in ("bounded", "negative") for e in m1):
        t1 = "held"
    elif adj(p1) == "bounded":
        t1 = "failed"
    else:
        t1 = "failed in part"
    p2, m2 = C["pooled"]["ST-T"], [C[k]["ST-T"] for k in KNOWING]
    ngT = [C[k]["NG_T_family_N"] for k in KNOWING]
    if any(isinstance(e, dict) and adj(e) == "reaches" for e in ngT) or (isinstance(p2, dict) and adj(p2) == "bounded"):
        t2 = "failed"
    elif not isinstance(p2, dict) or adj(p2) == "not completed" or any(not isinstance(e, dict) or adj(e) == "not completed" for e in ngT + m2):
        t2 = "not completed"
    elif adj(p2) == "reaches" and not any(adj(e) in ("bounded", "negative") for e in m2) and all(adj(e) == "bounded" for e in ngT):
        t2 = "held"
    else:
        t2 = "failed in part"
    pw, mw = C["pooled"]["W-L"], [C[k]["W-L"] for k in KNOWING]
    if not isinstance(pw, dict) or adj(pw) == "not completed":
        words = "not completed"
    elif adj(pw) == "reaches" and not any(adj(e) in ("bounded", "negative") for e in mw):
        words = "yes"
    elif adj(pw) == "bounded":
        words = "no"
    else:
        words = "mixed"
    out["tests"] = {"t1": {"status": t1, "pooled": adj(p1), "per_model": {k: adj(e) for k, e in zip(KNOWING, m1)}, "sm_case": sm_case},
                    "t2": {"status": t2, "pooled": adj(p2), "per_model": {k: adj(e) for k, e in zip(KNOWING, m2)},
                           "ng_t": {k: adj(e) for k, e in zip(KNOWING, ngT)}}}
    out["words"] = {"answer": words, "pooled": adj(pw), "per_model": {k: adj(e) for k, e in zip(KNOWING, mw)}}
    # reported: written-line version, consistency, per-form E(m, f) against each control and the placebo P(f), T's informativeness
    wl = {k: written_line(D, [(k, 1.0)]) for k in KNOWING}
    holm_read(wl, MARGIN_D)
    wp = written_line(D, [(k, 0.5) for k in KNOWING])
    if wp is not None:
        wp["reading"] = reading(wp, MARGIN_D, wp["p"])
    out["reported"]["written_line"] = {**{k: v for k, v in wl.items()}, "pooled": wp}
    for tag in TAGS:
        if (tag, T19) in D.cons:
            out["consistency"][tag] = {t: float(np.mean([np.mean(list(r.values())) for r in D.cons[(tag, t)]])) for t in (T19, T25)}
    per_form = {}
    for k in KNOWING:
        fam = {}
        for c in CONTROLS:
            for f in ("L", "W", "SR", "T", "ST"):
                if D.readable(k, f) and D.readable(c, f):
                    td = [(1, f"{c}:{SOURCE[f]}", T19, D.runs(c, f, T19)), (-1, f"{k}:{SOURCE[f]}", T19, D.runs(k, f, T19)),
                          (-1, f"{c}:{SOURCE[f]}", T25, D.runs(c, f, T25)), (1, f"{k}:{SOURCE[f]}", T25, D.runs(k, f, T25))]
                    tf = [(1, f"{c}:{SOURCE[f]}", T19, D.runs(c, f, T19)), (-1, f"{c}:{SOURCE[f]}", T25, D.runs(c, f, T25)),
                          (1, f"{k}:{SOURCE[f]}", T25, D.runs(k, f, T25))]
                    fam[f"{k}-{c}.{f}"] = scaled(td, tf)
        holm_read(fam, MARGIN_D)
        per_form.update(fam)
    out["reported"]["per_form_vs_controls"] = per_form
    # the placebo P(f): E with OLMo-2-7B in the knowing model's place and Qwen2.5-7B as the control, every form (Holm over the five)
    pf = {}
    for f in ("L", "W", "SR", "T", "ST"):
        pf[f] = per_form_cell(D, "o7i", "q7i", f)
    holm_read(pf, MARGIN_D)
    out["reported"]["placebo_per_form"] = {f: (v if v is not None else "cannot be read") for f, v in pf.items()}
    out["reported"]["t_informative"] = t_informative(D)
    out["descriptive"] = descriptive(D)
    out["rv32_md5_checked"] = D.rv32_md5_checked
    return out


def per_form_cell(D, k, c, f):
    """E(k, f) against control c in form f (names shown), with its full-recall scale; None if either cannot be read."""
    if not (D.readable(k, f) and D.readable(c, f)):
        return None
    td = [(1, f"{c}:{SOURCE[f]}", T19, D.runs(c, f, T19)), (-1, f"{k}:{SOURCE[f]}", T19, D.runs(k, f, T19)),
          (-1, f"{c}:{SOURCE[f]}", T25, D.runs(c, f, T25)), (1, f"{k}:{SOURCE[f]}", T25, D.runs(k, f, T25))]
    tf = [(1, f"{c}:{SOURCE[f]}", T19, D.runs(c, f, T19)), (-1, f"{c}:{SOURCE[f]}", T25, D.runs(c, f, T25)),
          (1, f"{k}:{SOURCE[f]}", T25, D.runs(k, f, T25))]
    return scaled(td, tf)


def t_informative(D):
    """Form T's RPS against a constant forecast with the pooled mix of totals on 2025-26, and the share of matches with the same
    likeliest total (names shown)."""
    out = {}
    tv = {fid: sum(int(x) for x in r["metadata"]["score"].split("-")) for fid, r in D.truth[T25].items()}
    mix = [sum(1 for v in tv.values() if min(v, 10) == k) / len(tv) for k in F.TOTALS]
    const = float(np.mean([F.rps_total(mix, v) for v in tv.values()])) * 100
    for tag in TAGS:
        if not D.readable(tag, "T"):
            continue
        rps = float(np.mean([np.mean(list(r.values())) for r in D.runs(tag, "T", T25)])) * 100
        # the share of matches whose likeliest total is the run's commonest likeliest total (1.0: the line ignores the match)
        same = []
        for r in D.top[(tag, T25)]:
            vals = list(r.values())
            same.append(max(vals.count(v) for v in set(vals)) / len(vals))
        out[tag] = {"rps_T_2025": rps, "rps_constant_mix_2025": const, "within_1_point": abs(rps - const) < 1.0,
                    "share_same_likeliest_total_2025": float(np.mean(same))}
    return out


def sub_runs(runs, keys):
    return [{k: v for k, v in r.items() if k in keys} for r in runs]


def split_cell(D, tags_w, f, g, keys19, keys25):
    td = []
    for tag, w in tags_w:
        lf, lg = f"{tag}:{SOURCE[f]}", f"{tag}:{SOURCE[g]}"
        td += [(w, lg, T19, sub_runs(D.runs(tag, g, T19), keys19)), (-w, lf, T19, sub_runs(D.runs(tag, f, T19), keys19)),
               (-w, lg, T25, sub_runs(D.runs(tag, g, T25), keys25)), (w, lf, T25, sub_runs(D.runs(tag, f, T25), keys25))]
    e = civ(td)
    return {k: e[k] for k in ("point", "ci95", "ci90", "p") if k in e}


def split_ng(D, tag, f, keys):
    """A names gain on a subset of matches (keys per test; the names-hidden file lists the same matches)."""
    lab = f"{tag}:{SOURCE[f]}"
    td = [(1, lab, M19, sub_runs(D.runs(tag, f, M19), keys[T19])), (-1, lab, T19, sub_runs(D.runs(tag, f, T19), keys[T19])),
          (-1, lab, M25, sub_runs(D.runs(tag, f, M25), keys[T25])), (1, lab, T25, sub_runs(D.runs(tag, f, T25), keys[T25]))]
    e = civ(td)
    return {k: e[k] for k in ("point", "ci95", "ci90", "p") if k in e}


def splits(D, rv37_json=HERE / "rv37_s.json"):
    """Descriptive: every form comparison and every names gain on the first 200 and the other 180 (the season mix differs there),
    and D(SR - L) and D(ST - T) with the 2019-20 term split by whether rv37's base model knows the match by score (2025-26 on all
    380)."""
    out = {}
    o19, o25 = D.order[T19], D.order[T25]
    kb = {}
    if Path(rv37_json).exists():
        pm = json.load(open(rv37_json)).get("per_match", {})
        for tag, b in (("l3i", "l3b"), ("mn", "mn"), ("q7i", "q7b"), ("o7i", "o7b")):
            kb[tag] = {int(k): bool(v.get("known_by_score")) for k, v in pm.get(b, {}).items() if isinstance(v, dict)}
    for tag in TAGS:
        for f in NG_FORMS:
            if not D.readable(tag, f, "hidden"):
                continue
            e = out.setdefault(f"{tag}.NG.{f}", {})
            e["first_200"] = split_ng(D, tag, f, {T19: set(o19[:200]), T25: set(o25[:200])})
            e["other_180"] = split_ng(D, tag, f, {T19: set(o19[200:]), T25: set(o25[200:])})
    for ty in list(TYPES) + list(REPORTED_TYPES):
        f, g = {**TYPES, **REPORTED_TYPES}[ty]
        for tag in TAGS:
            if not (D.readable(tag, f) and D.readable(tag, g)):
                continue
            e = out.setdefault(f"{tag}.{ty}", {})
            e["first_200"] = split_cell(D, [(tag, 1.0)], f, g, set(o19[:200]), set(o25[:200]))
            e["other_180"] = split_cell(D, [(tag, 1.0)], f, g, set(o19[200:]), set(o25[200:]))
            if ty in ("SR-L", "ST-T") and kb.get(tag):
                yes = {k for k in o19 if kb[tag].get(k)}
                no = {k for k in o19 if k in kb[tag] and not kb[tag][k]}
                if yes and no:
                    e["2019_known_by_score"] = split_cell(D, [(tag, 1.0)], f, g, yes, set(o25))
                    e["2019_not_known_by_score"] = split_cell(D, [(tag, 1.0)], f, g, no, set(o25))
                    e["n_known_by_score"] = len(yes)
    return out


def level(lab, t, runs):
    """A level (x 100) with the club-aware 95% interval; seeds pooled."""
    if len(runs) < 2:
        return {"point": 100 * float(np.mean([np.mean(list(r.values())) for r in runs])), "ci95": None, "seeds": len(runs)}
    e = civ([(1, lab, t, runs)])
    return {"point": e["point"], "ci95": e["ci95"], "seeds": len(runs)}


def descriptive(D):
    """Reported with intervals, no readings (registration, Measures, "Descriptive")."""
    out = {"levels": {}, "mass": {}, "mass_parts_SR": {}, "result_lines_mass_SR": {}, "sharpness": {}, "accuracy": {},
           "p_true_score_SR": {}, "sr_written_result_follows_written_score": {}, "written_mix": {}, "truth_mix": {},
           "splits": splits(D)}
    for (tag, meas, t), runs in D.V.items():  # RPS levels
        out["levels"][f"{tag}.{meas}.{t}"] = level(f"{tag}:{SOURCE[meas]}", t, runs)
    for (tag, form, t), ms in D.mass.items():
        out["mass"][f"{tag}.{form}.{t}"] = ms
    for (tag, form, t), mp in D.mass_parts.items():
        if form == "SR":
            out["mass_parts_SR"][f"{tag}.{t}"] = mp
        else:  # per match, the result lines' mass after a score: its level per season and version
            out["result_lines_mass_SR"][f"{tag}.{t}"] = level(f"{tag}:SR", t, mp)
    for (tag, meas, t), runs in D.sharp.items():  # the mean largest probability
        out["sharpness"][f"{tag}.{meas}.{t}"] = level(f"{tag}:{SOURCE[meas]}", t, runs)
    for (tag, form, t), runs in D.acc.items():  # stated-result accuracy of the sampled lines (L, W, SR's result line)
        out["accuracy"][f"{tag}.{form}.result.{t}"] = level(f"{tag}:{form}", t, runs)
    for (tag, t), runs in D.acc_tot.items():  # form T's written total
        out["accuracy"][f"{tag}.T.total.{t}"] = level(f"{tag}:T", t, runs)
    for (tag, t), runs in D.acc_score.items():  # form SR's written score, exact
        out["accuracy"][f"{tag}.SR.exact_score.{t}"] = level(f"{tag}:SR", t, runs)
    for (tag, t), runs in D.pts.items():
        out["p_true_score_SR"][f"{tag}.{t}"] = level(f"{tag}:SR", t, runs)
    for (tag, t), runs in D.agree_sr.items():  # well-formed SR answers whose written result is the result of the written score
        out["sr_written_result_follows_written_score"][f"{tag}.{t}"] = 100 * float(np.mean([np.mean(list(r.values())) if r else float("nan") for r in runs]))
    for (tag, form, t), mixes in D.mix.items():  # each form's written mix (shares over the seeds present)
        tot = sum(sum(m.values()) for m in mixes)
        keys = sorted({k for m in mixes for k in m})
        out["written_mix"][f"{tag}.{form}.{t}"] = {k: sum(m.get(k, 0) for m in mixes) / tot for k in keys}
    for t in (T19, T25):
        rs = [r["metadata"] for r in D.truth[t].values()]
        res = defaultdict(int)
        tots = defaultdict(int)
        for md in rs:
            res[md["result"]] += 1
            tots[str(sum(int(x) for x in md["score"].split("-")))] += 1
        out["truth_mix"][t] = {"result": {k: v / len(rs) for k, v in sorted(res.items())},
                               "total": {k: v / len(rs) for k, v in sorted(tots.items(), key=lambda x: int(x[0]))}}
    return out


# ---- expectations (stand-in scenarios) ------------------------------------------------------------------------------------------
def summary(out):
    s = {"t1": out["tests"]["t1"]["status"], "t2": out["tests"]["t2"]["status"], "words": out["words"]["answer"],
         "sm_case": out["tests"]["t1"]["sm_case"]}
    adj = lambda e: e.get("adjusted_reading", e.get("reading")) if isinstance(e, dict) else e
    counted = [out["cells"]["pooled"]["SR-L"], out["cells"]["pooled"]["ST-T"]] + [out["cells"][k]["NG_T_family_N"] for k in KNOWING]
    s["no_counted_reaches"] = not any(adj(e) == "reaches" for e in counted)
    comp = [out["cells"]["pooled"][ty] for ty in TYPES] + [out["cells"][k][ty] for k in KNOWING for ty in TYPES]
    s["mostly_inconclusive"] = sum(adj(e) in ("inconclusive", "reaches, not confirmed by names hidden") for e in comp) * 2 >= len(comp)
    for ty in list(TYPES) + ["SRg-L"]:
        s[f"pooled.{ty}"] = adj(out["cells"]["pooled"][ty])
        for k in TAGS:
            s[f"{k}.{ty}"] = adj(out["cells"][k][ty])
    for k in TAGS:
        for f, e in out["cells"][k]["NG"].items():
            s[f"{k}.NG.{f}"] = e if isinstance(e, str) else e.get("reading")
    for k in KNOWING:
        s[f"{k}.NG.T"] = adj(out["cells"][k]["NG_T_family_N"])
    for key, v in out["e3"].items():
        s[f"{key.split('.')[0]}.E3.{key.split('.', 1)[1]}"] = v if isinstance(v, str) else "read"
    for ty, p in out["placebo"].items():
        s[f"placebo.{ty}"] = p["fires"]
        s[f"placebo_controls.{ty}"] = p["controls_read"]
    for ty in TYPES:  # adjustment 2: which controls it used (a list), or "cannot be read"
        for who in ("pooled",) + KNOWING:
            e = out["cells"][who][ty]
            if isinstance(e, dict) and "names_hidden_check" in e:
                nh = e["names_hidden_check"]
                s[f"{who}.nh_controls.{ty}"] = nh if isinstance(nh, str) else nh["controls_used"]
    return s


# ---- known answers and widths ---------------------------------------------------------------------------------------------------
def known_answer(a) -> int:
    bad = []
    close = lambda x, y, tol=1e-9: abs(x - y) <= tol
    PROMPTS["dir"] = str(a.prompts)
    teams_380.cache_clear()
    # 1. form L on rv32's restored outputs reproduces rv32_s.json's cell RPS and names gains
    ref = json.load(open(HERE / "rv32_s.json"))
    R32 = Path(a.rv32)
    truth = {t: {r["metadata"]["fixture_id"]: r["metadata"]["result"] for r in rows_of(a.prompts / f"{t}.jsonl")} for t in TESTS}
    for tag, hk in (("l3i", "h2"), ("q7i", "h3")):
        G = {}
        for t in TESTS:
            runs = []
            for s in SEEDS:
                rows = json.load(open(R32 / tag / "probs" / f"known_real_s{s}__{t}.json"))
                runs.append({x["fixture_id"]: F.rps_result(F.dist_result(x["lp"])[0], truth[t][x["fixture_id"]]) for x in rows})
            G[t] = runs
            mine = 100 * float(np.mean([np.mean(list(r.values())) for r in runs]))
            theirs = ref["models"][tag]["known_real"]["rps"][t]
            if not close(mine, theirs):
                bad.append(f"{tag} RPS {t}: {mine} vs rv32_s.json {theirs}")
        lab = f"{tag}:L"
        e = civ([(1, lab, M19, G[M19]), (-1, lab, T19, G[T19]), (-1, lab, M25, G[M25]), (1, lab, T25, G[T25])])
        r = ref[hk]["rps"]
        ok = close(e["point"], r["point"]) and all(close(x, y) for x, y in zip(e["ci95"], r["ci95"])) and all(close(x, y) for x, y in zip(e["ci90"], r["ci90"]))
        print(f"names gain {tag}: {e['point']:+.6f} {[round(x, 6) for x in e['ci95']]} against rv32_s.json {r['point']:+.6f}: {'equal' if ok else 'DIFFERENT'}")
        if not ok:
            bad.append(f"{tag} names gain")
        # rv38_forms.rps_result equals r9_g2.rps3 on every row
        for t in TESTS:
            rows = json.load(open(R32 / tag / "probs" / f"known_real_s42__{t}.json"))
            for x in rows:
                p = F.dist_result(x["lp"])[0]
                if not close(F.rps_result(p, truth[t][x["fixture_id"]]), rps3(p, truth[t][x["fixture_id"]]), 1e-15):
                    bad.append("rps_result != rps3")
                    break
    # 2. perfect and uniform forecasts
    if not (close(F.rps_result((1, 0, 0), "home_win"), 0) and close(F.rps_result((0, 0, 1), "away_win"), 0)):
        bad.append("perfect result RPS")
    if not close(F.rps_result((1 / 3,) * 3, "draw"), ((1 / 3) ** 2 + (1 / 3) ** 2) / 2, 1e-15):
        bad.append("uniform result RPS")
    for k in range(11):
        if not close(F.rps_total([1.0 if j == k else 0.0 for j in range(11)], k), 0):
            bad.append(f"perfect total RPS {k}")
        u = F.rps_total([1 / 11] * 11, k)
        want = sum(((j + 1) / 11 - (1.0 if j >= k else 0.0)) ** 2 for j in range(10)) / 10
        if not close(u, want, 1e-15):
            bad.append(f"uniform total RPS {k}")
    # 3. groups with no spread give a zero-width interval; 4. no shared club: dyadic equals Welch within 5%
    ids = list(truth[T19])[:60]
    flat = [{i: 0.2 for i in ids} for _ in SEEDS]
    e = civ([(1, "a", T19, flat), (-1, "b", T19, flat)])
    if not (e["ci95"][0] == e["ci95"][1] == 0.0):
        bad.append(f"zero spread: {e['ci95']}")
    FAKE_TEAMS["test_fake"] = {i: (f"H{i}", f"A{i}") for i in ids}
    g = np.random.default_rng(0)
    vals = {i: float(g.normal()) for i in ids}
    S = [(1, "a", "test_fake", np.array([[vals[i] for i in ids]]))]
    info = {"test_fake": (len(ids), np.arange(len(ids)), np.arange(len(ids), 2 * len(ids)), 2 * len(ids))}
    vd, iid = r18_s.dyadic(S, info)
    if not abs(vd / iid - 1) < 0.05:
        bad.append(f"dyadic {vd} vs Welch {iid}")
    print(f"no shared club: dyadic / independent variance {vd / iid:.4f}")
    # 5. a form against an exact copy of itself: 0 with a zero-width interval
    runs = [{k: float(g.random()) for k in truth[T19]} for _ in SEEDS]
    runs25 = [{k: float(g.random()) for k in truth[T25]} for _ in SEEDS]
    e = civ([(1, "x:L", T19, runs), (-1, "x:L", T19, runs), (-1, "x:L", T25, runs25), (1, "x:L", T25, runs25)])
    if not (e["point"] == 0.0 and e["ci95"] == [0.0, 0.0]):
        bad.append(f"self comparison {e['point']} {e['ci95']}")
    # 6. Q equals G when every result line follows its score
    lp = [[h, a2, r, -1.0 - 0.1 * (h + a2), (0.0 if r == F.res_of(h, a2) else -800.0)] for r in F.RESULTS for h, a2 in F.GRID]
    dd = F.sr_dists(lp, {"score": "1-0"})
    if not all(abs(x - y) < 1e-12 for x, y in zip(dd["Q"], dd["G"])):  # equal up to float summation order
        bad.append("Q != G when consistent")
    # broken on purpose: one rv32 row's log-probability moved by 1e-3 must change the cell RPS beyond the 1e-9 tolerance
    rows = json.load(open(R32 / "l3i" / "probs" / "known_real_s42__test_all19.json"))
    rows[0]["lp"][0][1] += 1e-3
    runs = [{x["fixture_id"]: F.rps_result(F.dist_result(x["lp"])[0], truth[T19][x["fixture_id"]]) for x in rows}]
    for s2 in (43, 44):
        runs.append({x["fixture_id"]: F.rps_result(F.dist_result(x["lp"])[0], truth[T19][x["fixture_id"]])
                     for x in json.load(open(R32 / "l3i" / "probs" / f"known_real_s{s2}__test_all19.json"))})
    if close(100 * float(np.mean([np.mean(list(r.values())) for r in runs])), ref["models"]["l3i"]["known_real"]["rps"][T19]):
        bad.append("a planted 1e-3 change in one log-probability was not seen")
    try:
        F.dist_result([["draw", -1.0], ["home_win", -1.0], ["away_win", -1.0]])
        bad.append("a reordered row was not refused")
    except F.FormError:
        pass
    print("KNOWN ANSWER", "PASSES" if not bad else f"FAILS: {bad}")
    if a.widths_out:
        widths(a, truth)
    return 0 if not bad else 1


def p_reach(eff, se, m, df):
    tc = stats.t.ppf(1 - 0.05 / (2 * m), df)
    return 1 - stats.norm.cdf((max(tc * se, BAR) - eff) / se)


def p_bounded(eff, se, margin, df):
    """P("bounded"): the 95% interval includes 0 (both of its ends: -t95 se <= point <= t95 se) and the 90% upper end < margin."""
    t95 = stats.t.ppf(0.975, df)
    hi, lo = min(margin - stats.t.ppf(0.95, df) * se, t95 * se), -t95 * se
    return max(0.0, stats.norm.cdf((hi - eff) / se) - stats.norm.cdf((lo - eff) / se))


def chances(se_n, df, rho=0.3):
    sp = se_n * math.sqrt((1 + rho) / 2)
    notb = lambda eff: 1 - p_bounded(eff, se_n, MARGIN_D, df) - stats.norm.cdf((-stats.t.ppf(0.975, df) * se_n - eff) / se_n)
    return {"df": df, "se_n": se_n, "half90_n": stats.t.ppf(0.95, df) * se_n, "half95_n": stats.t.ppf(0.975, df) * se_n,
            "per_model": {"reaches_0.15_first_of_six": p_reach(0.15, se_n, 6, df), "reaches_0.20_first_of_six": p_reach(0.20, se_n, 6, df),
                          "bounded_at_0": p_bounded(0.0, se_n, MARGIN_D, df)},
            "pooled_rho_0.3": {"reaches_0.15_first_of_three": p_reach(0.15, sp, 3, df), "reaches_0.20_first_of_three": p_reach(0.20, sp, 3, df),
                               "bounded_at_0": p_bounded(0.0, sp, MARGIN_D, df),
                               "held_0.15": p_reach(0.15, sp, 3, df) * notb(0.15) ** 2, "held_0.20": p_reach(0.20, sp, 3, df) * notb(0.20) ** 2}}


def p_fires(eff, se, df):
    """P(a control's placebo fires): |point| >= 0.10 of its full recall, or its 95% interval excludes 0."""
    c = min(0.10, stats.t.ppf(0.975, df) * se)
    return 1 - (stats.norm.cdf((c - eff) / se) - stats.norm.cdf((-c - eff) / se))


def rule_chances(se_n, df, rho=0.3):
    """The reading rules at a measured width (third read, M2): "bounded" needs the 95% interval to include 0, so at narrow widths
    that part, not the margin, decides it. With no memory and a form effect eff of SR over L in all four models (names shown and
    hidden alike): P(bounded) per model and pooled, P(placebo fires) per control and for either, and P(Test 1 "failed") =
    P(pooled bounded) x P(no placebo fires) (independence assumed; rough)."""
    sp = se_n * math.sqrt((1 + rho) / 2)
    out = {"se_n": se_n, "se_pooled": sp, "df": df,
           "bounded_needs_point_below": {"per_model": min(MARGIN_D - stats.t.ppf(0.95, df) * se_n, stats.t.ppf(0.975, df) * se_n),
                                         "pooled": min(MARGIN_D - stats.t.ppf(0.95, df) * sp, stats.t.ppf(0.975, df) * sp),
                                         "margin_alone_per_model": MARGIN_D - stats.t.ppf(0.95, df) * se_n,
                                         "margin_alone_pooled": MARGIN_D - stats.t.ppf(0.95, df) * sp}}
    for eff in (0.0, 0.03, 0.05):
        pb, pm = p_bounded(eff, sp, MARGIN_D, df), p_bounded(eff, se_n, MARGIN_D, df)
        pf = p_fires(eff, se_n, df)
        either = 1 - (1 - pf) ** 2
        out[f"form_effect_{eff:.2f}"] = {"bounded_pooled": pb, "bounded_per_model": pm, "placebo_fires_one_control": pf,
                                         "placebo_fires_either": either, "test1_failed": pb * (1 - either)}
    return out


def grid_runs(gdir, tag, test, seeds, truth_rows):
    """rv17's stored score grids -> per seed {match: (pH, pD, pA)} and {match: totals}."""
    res, tot = [], []
    for s in seeds:
        rr, tt = {}, {}
        for o in json.load(open(Path(gdir) / f"grid_known_real_s{s}__{test}.json")):
            mx = max(x[3] for x in o["lp"])
            w = [(int(h), int(a2), math.exp(l - mx)) for _, h, a2, l in o["lp"]]
            z = sum(x[2] for x in w)
            rr[o["fixture_id"]] = tuple(sum(x[2] for x in w if F.res_of(x[0], x[1]) == k) / z for k in F.RESULTS)
            tt[o["fixture_id"]] = [sum(x[2] for x in w if x[0] + x[1] == k) / z for k in F.TOTALS]
        res.append(rr)
        tot.append(tt)
    return res, tot


def widths(a, truth):
    """Dry run, widths only (never a point value of a new comparison): (1)-(5) of the registration, with implied chances."""
    out, R32 = {}, Path(a.rv32)
    def rps_l(tag, cell, t):
        return [{x["fixture_id"]: F.rps_result(F.dist_result(x["lp"])[0], truth[t][x["fixture_id"]])
                 for x in json.load(open(R32 / tag / "probs" / f"{cell}_s{s}__{t}.json"))} for s in SEEDS]
    # (1) two sets inside one model: rv32's Llama-3-8B known real (f) against League Two real (g), names shown, 380 per season
    f19, f25, g19, g25 = rps_l("l3i", "known_real", T19), rps_l("l3i", "known_real", T25), rps_l("l3i", "unknown_real", T19), rps_l("l3i", "unknown_real", T25)
    td = [(1, "g", T19, g19), (-1, "f", T19, f19), (-1, "g", T25, g25), (1, "f", T25, f25)]
    tf = [(1, "g", T19, g19), (-1, "g", T25, g25), (1, "f", T25, f25)]
    w1 = scaled(td, tf)
    se1 = (w1["ci95_n"][1] - w1["ci95_n"][0]) / 2 / stats.t.ppf(0.975, w1["df_n"])
    out["w1_two_sets_l3i"] = chances(se1, w1["df_n"])
    out["w1_rule_chances"] = rule_chances(se1, w1["df_n"])
    # (3) names gains from rv32's runs
    for tag in ("l3i", "q7i"):
        G = {t: rps_l(tag, "known_real", t) for t in TESTS}
        e = scaled([(1, "a", M19, G[M19]), (-1, "a", T19, G[T19]), (-1, "a", M25, G[M25]), (1, "a", T25, G[T25])],
                   [(1, "a", M19, G[M19]), (-1, "a", M25, G[M25]), (1, "a", T25, G[T25])])
        sen = (e["ci95_n"][1] - e["ci95_n"][0]) / 2 / stats.t.ppf(0.975, e["df_n"])
        out[f"w3_names_gain_{tag}"] = {"se_n": sen, "df": e["df_n"], "bounded_at_0_margin_0.10": p_bounded(0.0, sen, MARGIN_NG, e["df_n"])}
    if a.rv17:
        # (2) the grid-summed result against the label inside Qwen2.5-7B, the 200 main matches, scaled to 380
        k200 = {T19: "test_known19", T25: "test_known25", M19: "test_known19_mask", M25: "test_known25_mask"}
        first = {t: list(truth[t])[:200] for t in TESTS}
        tr200 = {t: {k: truth[t][k] for k in first[t]} for t in TESTS}
        Gq, Tq = {}, {}
        for t in TESTS:
            rr, tt = grid_runs(a.rv17, "q7i", k200[t], SEEDS, None)
            Gq[t] = [{k: F.rps_result(r[k], tr200[t][k]) for k in first[t]} for r in rr]
            sc = {k: sum(int(v) for v in rows_meta(a.prompts, t)[k]["score"].split("-")) for k in first[t]}
            Tq[t] = [{k: F.rps_total(r[k], sc[k]) for k in first[t]} for r in tt]
        Lq = {t: [{k: r[k] for k in first[t]} for r in rps_l("q7i", "known_real", t)] for t in TESTS}
        td = [(1, "g", T19, Lq[T19]), (-1, "f", T19, Gq[T19]), (-1, "g", T25, Lq[T25]), (1, "f", T25, Gq[T25])]
        tf = [(1, "g", T19, Lq[T19]), (-1, "g", T25, Lq[T25]), (1, "f", T25, Gq[T25])]
        w2 = scaled(td, tf)
        se2 = (w2["ci95_n"][1] - w2["ci95_n"][0]) / 2 / stats.t.ppf(0.975, w2["df_n"]) * math.sqrt(200 / 380)
        out["w2_grid_vs_label_q7i_scaled_380"] = chances(se2, w2["df_n"])
        out["w2_caveats"] = "rv17's grids on RTX Pro 6000 cards, rv32's labels on A5000s (errs wide); sqrt scaling understates a club-dominated error"
        # (4) totals: the names-gain width of the grid's totals; and a comparison width for D(ST - T), taken as width (2) times the
        # ratio of the grid totals' names-gain width to the grid results' names-gain width (the same stored grids, paired within
        # runs). No stored run writes a total first, so form T is assumed as noisy as the grid's totals: a rough step.
        e = scaled([(1, "a", M19, Tq[M19]), (-1, "a", T19, Tq[T19]), (-1, "a", M25, Tq[M25]), (1, "a", T25, Tq[T25])],
                   [(1, "a", M19, Tq[M19]), (-1, "a", M25, Tq[M25]), (1, "a", T25, Tq[T25])])
        sen = (e["ci95_n"][1] - e["ci95_n"][0]) / 2 / stats.t.ppf(0.975, e["df_n"]) * math.sqrt(200 / 380)
        out["w4_totals_names_gain_q7i"] = {"se_n": sen, "df": e["df_n"], "bounded_at_0_margin_0.10": p_bounded(0.0, sen, MARGIN_NG, e["df_n"])}
        # NG(T) under the rules at its measured width (and at rv32's wider Qwen names-gain width): a names-hidden artifact of +0.02
        # of full recall (a third of rv17's +0.065 in grids) with no memory
        out["w4_ng_t_rule_chances"] = {
            f"se_{s:.3f}": {f"artifact_{eff:.2f}": {"bounded": p_bounded(eff, s, MARGIN_NG, e["df_n"]), "placebo_fires_one_control": p_fires(eff, s, e["df_n"])}
                            for eff in (0.0, 0.02, 0.065)} for s in (sen, out["w3_names_gain_q7i"]["se_n"])}
        er = scaled([(1, "a", M19, Gq[M19]), (-1, "a", T19, Gq[T19]), (-1, "a", M25, Gq[M25]), (1, "a", T25, Gq[T25])],
                    [(1, "a", M19, Gq[M19]), (-1, "a", M25, Gq[M25]), (1, "a", T25, Gq[T25])])
        sen_r = (er["ci95_n"][1] - er["ci95_n"][0]) / 2 / stats.t.ppf(0.975, er["df_n"]) * math.sqrt(200 / 380)
        out["w4_grid_results_names_gain_q7i"] = {"se_n": sen_r, "df": er["df_n"]}
        se4 = se2 * sen / sen_r
        e = {"df": min(w2["df_n"], e["df_n"])}
        out["w4_totals_comparison_rough"] = chances(se4, e["df"])
    if a.main_l3i:
        # (5) a width with memory: gains planted on width (1)'s per-match terms, on the 2019-20 matches where the main design's
        # Llama-3-8B known-real score line was exactly right (most of its five seeds; the first 200 matches only), scaled to D_n
        import re
        md19 = rows_meta(a.prompts, T19)
        hits = defaultdict(list)
        for d, seeds in ((Path(a.main_l3i), (42, 43, 44)), (Path(a.main_l3i_10s), (45, 46))):
            for s in seeds:
                for x in json.load(open(d / f"known_real_s{s}__test_known19.json")):
                    m = re.search(r"Score:\s*\**\s*(\d+)\s*-\s*(\d+)", x["raw_output"].replace("**", ""))
                    hits[x["fixture_id"]].append(bool(m) and f"{m.group(1)}-{m.group(2)}" == md19[x["fixture_id"]]["score"])
        K = {k for k, v in hits.items() if sum(v) / len(v) >= 0.5}
        out["w5_known_matches"] = {"n": len(K), "of": len(hits)}
        for target in (0.15, 0.20):
            # D rises by lam x mean over the 380 of f's RPS on K; solve for lam with F as in width (1)
            base_d = w1["point"] / 100
            Fv = w1["full_recall"] / 100
            mk = float(np.mean([np.mean([r[k] if k in K else 0.0 for k in r]) for r in f19]))
            lam = min(1.0, max(0.0, (target * Fv - base_d) / mk)) if mk > 0 else 0.0
            f19p = [{k: (v * (1 - lam) if k in K else v) for k, v in r.items()} for r in f19]
            td = [(1, "g", T19, g19), (-1, "f", T19, f19p), (-1, "g", T25, g25), (1, "f", T25, f25)]
            e = scaled(td, tf)
            sen = (e["ci95_n"][1] - e["ci95_n"][0]) / 2 / stats.t.ppf(0.975, e["df_n"])
            c = chances(sen, e["df_n"])
            out[f"w5_with_memory_{target}"] = {"se_n": sen, "df": e["df_n"], "half95_n": c["half95_n"],
                                               "p_reach_per_model_first_of_six": p_reach(target, sen, 6, e["df_n"]),
                                               "p_held_pooled_rho_0.3": c["pooled_rho_0.3"][f"held_{target:.2f}"]}
    # the precision rule (registration): bounded at no effect or reaches at 0.20 under 0.6 for a counted cell -> tell the owner
    flags = []
    for k, v in out.items():
        if isinstance(v, dict) and "pooled_rho_0.3" in v:
            pr = v["pooled_rho_0.3"]
            if pr["bounded_at_0"] < 0.6 or pr["reaches_0.20_first_of_three"] < 0.6:
                flags.append(f"{k}: pooled bounded {pr['bounded_at_0']:.2f}, reaches at 0.20 {pr['reaches_0.20_first_of_three']:.2f}")
    out["precision_rule"] = {"tell_owner": bool(flags), "why": flags}
    Path(a.widths_out).write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"WIDTH {k}: {json.dumps(v, default=lambda x: round(x, 4) if isinstance(x, float) else x)[:600]}")


@functools.lru_cache(maxsize=None)
def _meta(prompts, t):
    return {json.loads(l)["metadata"]["fixture_id"]: json.loads(l)["metadata"] for l in open(Path(prompts) / f"{t}.jsonl", encoding="utf-8")}


def rows_meta(prompts, t):
    return _meta(str(prompts), t)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path)
    ap.add_argument("--rv32", type=Path)
    ap.add_argument("--prompts", type=Path, required=True)
    ap.add_argument("--runs", type=Path)
    ap.add_argument("--drops", type=Path)
    ap.add_argument("--manifest", type=Path, default=None,
                    help="the registered run: rerun/restore_dec7/RESTORE_MANIFEST_rv38.tsv (rv32's reused files' md5 checked)")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--expect", default="")
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--rv17", type=Path)
    ap.add_argument("--main-l3i", type=Path)
    ap.add_argument("--main-l3i-10s", type=Path)
    ap.add_argument("--widths-out", type=Path)
    a = ap.parse_args()
    if a.known_answer:
        return known_answer(a)
    try:
        D = Data(a.results, a.rv32, a.prompts, a.runs, a.drops, a.manifest)
        out = analyse(D)
    except Refuse as e:
        print(f"REFUSED: {e}")
        return 3
    s = summary(out)
    out["summary"] = s
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    keys = ("t1", "t2", "words", "sm_case", "no_counted_reaches", "pooled.SR-L", "pooled.ST-T", "pooled.W-L", "l3i.SR-L", "mn.SR-L",
            "l3i.NG.T", "mn.NG.T", "placebo.SR-L", "placebo.ST-T", "placebo.W-L", "placebo.NG.T")
    print("READINGS", json.dumps({k: s.get(k) for k in keys}))
    for k in ("SR-L", "ST-T", "W-L"):
        e = out["cells"]["pooled"][k]
        if isinstance(e, dict):
            print(f"  pooled {k}: D_n {e['point_n']:+.3f} 90% [{e['ci90_n'][0]:+.3f}, {e['ci90_n'][1]:+.3f}] -> {e.get('adjusted_reading')}")
    if a.expect:
        want = json.loads(a.expect)
        miss = {k: (v, s.get(k)) for k, v in want.items() if s.get(k) != v}
        print("EXPECTED READINGS", "MATCH" if not miss else f"DIFFER: {miss}")
        return 1 if miss else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
