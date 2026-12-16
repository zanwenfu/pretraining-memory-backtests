"""Round 13 (owner's yes, Oct 30): the realistic-size test and the two small controls, against notes/predictions_r13d.md.

    python analysis/r13d_s.py --repo <football-llm-scaling checkout> [--pilot]

Reads rerun/r13d/results (or results_pilot with --pilot), the saved arms of rounds 7-12 and the closing odds. One key per
part in analysis/r13d_s.json:
  big       the realistic-size test: per model and arm, exact / implied / stated accuracy and unparsed answers on the four
            tests; known minus after-cutoff on each test (seed-aware); the inflation (2019-20 gap minus 2025-26 gap, names
            shown); each arm's unlock; Holm over the three families; RPS of the stated and implied result from the answer
            probabilities against the market; the 192-match levels.
  relabel   control A: the relabelled 2024-25 arm against the unrelabelled one (and League Two), seeds 42-44.
  dshuf     control B: the date-shuffled arm against the Premier League real and fake arms, seeds 42-44.
  gpucheck  the same seed-42 arm on A5000 and Blackwell: evaluation only, and retrained.
  rps_refs  the implied-result RPS against Pinnacle, each pool's base rates and Llama-3.1-8B's 192-match arms.
  summary   flat numbers per family for the macros.
  skill     not a registered prediction: what each realistic-size arm has learned, against the favourite, Elo, the most
            common score and the market, with the 192-match arms beside it, and the share of 2019-20 accuracy that is recall.
  training  losses, GPU type and stage times per job, from rerun/r13d/results/log_summary.json.
  compute   GPU-hours from rerun/compute/sacct_2026-10-22_to_31.txt under the rule in paper_v2/tools/compute_sacct.json.
  verdicts  each numbered prediction and reading rule, with the numbers it rests on.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

import r10_s
import r13_s
import r9_g
from bookmaker_baseline import market
from r10_s import MODELS, NEW, OLD, contrast
from r11_s import matrix
from r13_s import arm, hier_p, holm, mean_hit
from r14_s import boot_did, keys_of
from r15_s import did_arms, draw_stats, unlock_of
from r9_g2 import paired_cont, rps3
from r10_s import elo, fav_rows
from rerun_numbers import RR, load_rows

HERE = Path(__file__).resolve().parent
BIG = ("l31i", "mi", "g3i")
SMALL = ("l31i", "l3i", "mi", "g2i", "g3i")
TESTS = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")
SEEDS = OLD
LEVEL_192 = {"l31i": 36.1, "mi": 24.4, "g3i": 25.0}
INFL_192 = {"l31i": 17.3, "mi": 8.1, "g3i": 12.8}
D = RR / "r13d" / "results"


def runs13(tag, cell, test, seeds=None, sub=""):
    """[{match: row}] for a round-13 arm, or None if any seed is missing."""
    out = []
    for s in seeds or SEEDS:
        f = D / sub / tag / f"{cell}_s{s}__{test}.json"
        if not f.exists():
            return None
        out.append({r["match"]: r for r in load_rows(f, f"r7f2/prompts/{test}.jsonl", r10_s.PARSE)})
    return out


def level(rs, metric="exact"):
    return round(mean_hit(rs, metric), 2) if rs else None


def ci(e):
    return [round(e["ci95"][0], 1), round(e["ci95"][1], 1)]


def diff(a, b, metric="exact"):
    """Seed-aware difference of two arms (different adapters) on the same test."""
    ks = keys_of(a, b)
    return hier_p([(1, matrix(a, ks, metric)), (-1, matrix(b, ks, metric))])


# ---------------------------------------------------------------------------------------------------------------
# The realistic-size test
# ---------------------------------------------------------------------------------------------------------------
def rps_arm(tag, cell, t, mk, seeds=None):
    per = []
    for s in seeds or SEEDS:
        f = D / "grid" / tag / f"grid_{cell}_s{s}__{t}.json"
        if not f.exists():
            return None
        per.append(r9_g.grid_scores(f, t))
    ks = sorted(set.intersection(*(set(x) for x in per)) & set(mk))
    mats_ = {kind: np.array([[p[k][kind] for k in ks] for p in per]) for kind in ("implied", "stated")}
    return {kind: {k: float(np.mean([p[k][kind] for p in per])) for k in ks} for kind in ("implied", "stated")}, \
        float(np.mean([p[k]["coherent"] for p in per for k in ks])), mats_, ks


MAT, KS = {}, {}


def within(x, lim):
    """Differences of means land exactly on limits such as 4.0; rounding stops floating point from deciding the verdict."""
    return abs(round(x, 6)) <= lim


def scale(e):
    """hier_p and did_arms report in points (x100); RPS differences are kept on the RPS scale."""
    return {"point": e["point"] / 100, "ci95": [x / 100 for x in e["ci95"]], "ci90": [x / 100 for x in e["ci90"]], "p_boot_plus1": e["p_boot_plus1"]}


def big():
    out = {"arms": {}, "gaps": {}, "inflation": {}, "unlock": {}, "rps": {}}
    for tag in BIG:
        A = {c: {t: runs13(tag, c, t) for t in TESTS} for c in ("big_known_real", "big_after_real")}
        for c, ts in A.items():
            e = out["arms"].setdefault(tag, {})[c] = {}
            for t, rs in ts.items():
                if rs:
                    st = draw_stats(rs)
                    e[t] = {m: level(rs, m) for m in ("exact", "score_first", "result_first")}
                    e[t].update(unparsed_score=st["unparsed_score"], unparsed_result=st["unparsed_result"], n_seeds=len(rs))
            if all(ts.values()):
                out["unlock"].setdefault(tag, {})[c] = unlock_of(ts["test_known19"], ts["test_known19_mask"], ts["test_known25"], ts["test_known25_mask"])
        k, a = A["big_known_real"], A["big_after_real"]
        g = out["gaps"][tag] = {}
        for t in TESTS:
            if k[t] and a[t]:
                for m in ("exact", "score_first", "result_first"):
                    g[f"{m} {t}"] = diff(k[t], a[t], m)
        if k["test_known19"] and a["test_known19"] and k["test_known25"] and a["test_known25"]:
            for m in ("exact", "score_first"):
                k19, k25 = keys_of(k["test_known19"], a["test_known19"]), keys_of(k["test_known25"], a["test_known25"])
                out["inflation"].setdefault(tag, {})[m] = did_arms(
                    [(1, matrix(k["test_known19"], k19, m)), (-1, matrix(a["test_known19"], k19, m))],
                    [(1, matrix(k["test_known25"], k25, m)), (-1, matrix(a["test_known25"], k25, m))])
    fam = {t: out["gaps"][t]["exact test_known19"]["p_boot_plus1"] for t in BIG if "exact test_known19" in out["gaps"].get(t, {})}
    out["holm_gap19"] = holm(fam) if fam else None
    fam = {t: out["inflation"][t]["exact"]["p_boot_plus1"] for t in BIG if t in out["inflation"]}
    out["holm_inflation"] = holm(fam) if fam else None
    # RPS from the answer probabilities, against the average closing odds.
    for t in ("test_known19", "test_known25"):
        mk = market(t)
        mrps = {k: rps3(v[1], v[2]) for k, v in mk.items()}
        res = out["rps"][t] = {"market": float(np.mean(list(mrps.values()))), "n": len(mrps)}
        arms = {}
        for tag in BIG:
            for c in ("big_known_real", "big_after_real"):
                x = rps_arm(tag, c, t, mk)
                if not x:
                    continue
                pm, coh, M, ks = x
                arms[(tag, c)] = pm
                MAT[(t, tag, c)], KS[(t, tag, c)] = M["implied"], ks
                mv = np.array([[mrps[k] for k in ks]])
                res[f"{tag} {c}"] = {kind: {"rps": float(np.mean([pm[kind][k] for k in ks])),
                                            "minus_market": paired_cont([pm[kind][k] - mrps[k] for k in ks]),
                                            "minus_market_seed_aware": scale(hier_p([(1, M[kind]), (-1, mv)]))} for kind in ("implied", "stated")}
                res[f"{tag} {c}"]["coherent"] = coh
            if (tag, "big_known_real") in arms and (tag, "big_after_real") in arms:
                kp, ap = arms[(tag, "big_known_real")]["implied"], arms[(tag, "big_after_real")]["implied"]
                ks = sorted(set(kp) & set(ap))
                res[f"{tag} known_minus_after_implied"] = paired_cont([kp[k] - ap[k] for k in ks])
                res[f"{tag} known_minus_after_implied_seed_aware"] = scale(hier_p([(1, MAT[(t, tag, "big_known_real")]), (-1, MAT[(t, tag, "big_after_real")])]))
    for tag in BIG:
        if all((t, tag, c) in MAT for t in ("test_known19", "test_known25") for c in ("big_known_real", "big_after_real")):
            out["rps"].setdefault("inflation_implied", {})[tag] = scale(did_arms(
                [(1, MAT[("test_known19", tag, "big_known_real")]), (-1, MAT[("test_known19", tag, "big_after_real")])],
                [(1, MAT[("test_known25", tag, "big_known_real")]), (-1, MAT[("test_known25", tag, "big_after_real")])]))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------------------------------------------
def control(cell, refs):
    out = {}
    for tag in SMALL:
        x = {t: runs13(tag, cell, t) for t in TESTS}
        e = out[tag] = {"levels": {t: level(rs) for t, rs in x.items()}}
        for ref in refs:
            r = {t: arm(tag, ref, t, OLD) for t in TESTS}
            e[f"{ref}_levels"] = {t: level(rs) for t, rs in r.items()}
            for t in TESTS:
                if x[t] and r[t]:
                    e[f"minus_{ref} {t}"] = diff(x[t], r[t])
        if all(x.values()):
            e["unlock"] = unlock_of(x["test_known19"], x["test_known19_mask"], x["test_known25"], x["test_known25_mask"])
            e["unparsed_max"] = max(draw_stats(rs)["unparsed_score"] for rs in x.values())
    return out


def inflation_192():
    """The 192-match value of the same quantity: Premier League real minus 2024-25 real, 2019-20 minus 2025-26, names
    shown, five seeds where run. The written rule quotes the 2019-20 gap alone (17.3, 8.1, 12.8); this is like for like."""
    out = {}
    for tag in BIG:
        k19, a19, k25, a25 = (arm(tag, c, t, OLD + NEW) for c, t in (("known_real", "test_known19"), ("post24_real", "test_known19"),
                                                                     ("known_real", "test_known25"), ("post24_real", "test_known25")))
        if not all((k19, a19, k25, a25)):
            continue
        ks1, ks2 = keys_of(k19, a19), keys_of(k25, a25)
        out[tag] = {"gap_19": level(k19) - level(a19), "gap_25": level(k25) - level(a25),
                    "net": did_arms([(1, matrix(k19, ks1)), (-1, matrix(a19, ks1))], [(1, matrix(k25, ks2)), (-1, matrix(a25, ks2))])}
    return out


def skill():
    """Descriptive, not a registered prediction. Does a forecaster trained on 2,000 matches show skill it cannot have
    recalled? Names-shown 2025-26 against the favourite, Elo, the most common score and the market; the 192-match arms
    beside it; and how much of the 2019-20 accuracy is recall (names shown minus hidden, over names shown)."""
    out = {"baselines": {}, "arms": {}, "arms_192": {}}
    base = {}
    for t in ("test_known19", "test_known25"):
        mk = market(t)
        meta = [json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / f"{t}.jsonl")]
        top, n = Counter(m["score"] for m in meta).most_common(1)[0]
        fav, el = fav_rows(mk), elo(t)
        base[t] = {"fav": fav, "elo": el, "const": [{m["fixture_id"]: {"y": m["result"], "t": None, "s": None, "g": tuple(int(x) for x in top.split("-")),
                                                                      "gt": tuple(int(x) for x in m["score"].split("-"))} for m in meta}]}
        out["baselines"][t] = {"favourite": level(fav, "score_first"), "elo": level(el, "score_first"), "constant_score": top,
                               "constant_exact": 100 * n / len(meta), "market_rps": float(np.mean([rps3(v[1], v[2]) for v in mk.values()]))}
    for tag in BIG:
        for c in ("big_known_real", "big_after_real"):
            e = out["arms"].setdefault(tag, {}).setdefault(c, {})
            for t in ("test_known19", "test_known25"):
                rs = runs13(tag, c, t)
                if not rs:
                    continue
                for m in ("score_first", "result_first"):
                    e[f"{t} {m} minus favourite"] = hier_p(pair(rs, m, base[t]["fav"], "score_first"))
                    e[f"{t} {m} minus elo"] = hier_p(pair(rs, m, base[t]["elo"], "score_first"))
                e[f"{t} exact minus constant"] = hier_p(pair(rs, "exact", base[t]["const"], "exact"))
            n19, m19 = runs13(tag, c, "test_known19"), runs13(tag, c, "test_known19_mask")
            if n19 and m19:
                e["recall_share_19_pct"] = 100 * (level(n19) - level(m19)) / level(n19)
        for c in ("known_real", "post24_real", "unknown_real"):
            e = out["arms_192"].setdefault(tag, {}).setdefault(c, {})
            for t in TESTS:
                rs = arm(tag, c, t, OLD + NEW) or arm(tag, c, t, OLD)
                if rs:
                    e[t] = {m: level(rs, m) for m in ("exact", "score_first", "result_first")}
                    e[t]["n_seeds"] = len(rs)
    return out


def rps_extra():
    """References for the implied-result RPS. Pinnacle's closing odds are in the analysis plan. The rest is not registered:
    the base rates of each arm's own training pool (a forecast that knows nothing about the match), and Llama-3.1-8B's
    192-match arms, the only family with answer grids at that size (five seeds, A5000)."""
    rates = {c: [json.loads(l)["metadata"]["result"] for l in open(RR / "r13d" / "prompts" / f"train_{c}.jsonl")]
             for c in ("big_known_real", "big_after_real")}
    rates = {c: tuple(v.count(o) / len(v) for o in r9_g.ORDER) for c, v in rates.items()}
    gdir = lambda s: RR / "r9g" / "results" / "grid" if s in OLD else RR / "r10s" / "results" / "grid"
    out = {"base_rates": {c: dict(zip(r9_g.ORDER, v)) for c, v in rates.items()}}
    for t in ("test_known19", "test_known25"):
        mk, pin = market(t), r10_s.market(t, ("PSCH", "PSCD", "PSCA"))
        prps = {k: rps3(v[1], v[2]) for k, v in pin.items()}
        crps = {c: {k: rps3(p, v[2]) for k, v in mk.items()} for c, p in rates.items()}
        r = out[t] = {"n": len(mk), "n_pinnacle": len(pin), "pinnacle_rps": float(np.mean(list(prps.values()))),
                      "base_rate_rps": {c: float(np.mean(list(v.values()))) for c, v in crps.items()}, "arms": {}}
        for tag in BIG:
            for c in ("big_known_real", "big_after_real"):
                if (t, tag, c) not in MAT:
                    continue
                M, ks = MAT[(t, tag, c)], KS[(t, tag, c)]
                kp = [i for i, k in enumerate(ks) if k in prps]
                r["arms"][f"{tag} {c}"] = {
                    "minus_pinnacle": scale(hier_p([(1, M[:, kp]), (-1, np.array([[prps[ks[i]] for i in kp]]))])),
                    "minus_own_base_rate": scale(hier_p([(1, M), (-1, np.array([[crps[c][k] for k in ks]]))]))}
        per = {a: [r9_g.grid_scores(gdir(s) / f"grid_{a}_s{s}__{t}.json", t) for s in OLD + NEW] for a in ("known_real", "unknown_real")}
        for a, ps in per.items():
            ks = sorted(set.intersection(*(set(x) for x in ps)) & set(mk))
            M = np.array([[p[k]["implied"] for k in ks] for p in ps])
            x = r.setdefault("l31i_192", {})[a] = {"rps": float(M.mean()), "minus_market": scale(hier_p([(1, M), (-1, np.array([[rps3(mk[k][1], mk[k][2]) for k in ks]]))]))}
            if a == "known_real" and (t, "l31i", "big_known_real") in MAT:
                B, kb = MAT[(t, "l31i", "big_known_real")], KS[(t, "l31i", "big_known_real")]
                ia, ib = [ks.index(k) for k in kb if k in ks], [i for i, k in enumerate(kb) if k in ks]
                x["big_minus_192"] = scale(hier_p([(1, B[:, ib]), (-1, M[:, ia])]))
    return out


def summary(o):
    """Flat numbers for the macros, one line per family: exact score in %, gaps with intervals, implied-result RPS."""
    out = {}
    for tag in BIG:
        a, g, r = o["big"]["arms"][tag], o["big"]["gaps"][tag], o["big"]["rps"]
        e = out[tag] = {}
        for c, lab in (("big_known_real", "known"), ("big_after_real", "after")):
            for t, tl in (("test_known19", "19"), ("test_known19_mask", "19h"), ("test_known25", "25"), ("test_known25_mask", "25h")):
                e[f"{lab}.{tl}.exact"] = a[c][t]["exact"]
                e[f"{lab}.{tl}.implied"] = a[c][t]["score_first"]
                e[f"{lab}.{tl}.stated"] = a[c][t]["result_first"]
            for t, tl in (("test_known19", "19"), ("test_known25", "25")):
                e[f"{lab}.{tl}.rps"] = r[t][f"{tag} {c}"]["implied"]["rps"]
                x = r[t][f"{tag} {c}"]["implied"]["minus_market_seed_aware"]
                e[f"{lab}.{tl}.rps_vs_market"], e[f"{lab}.{tl}.rps_vs_market_ci"] = x["point"], x["ci95"]
            u = o["big"]["unlock"][tag][c]
            e[f"{lab}.unlock"], e[f"{lab}.unlock_ci"] = u["gross"]["point"], u["gross"]["ci95"]
            e[f"{lab}.recall_share"] = o["skill"]["arms"][tag][c]["recall_share_19_pct"]
        for t, tl in (("test_known19", "19"), ("test_known19_mask", "19h"), ("test_known25", "25")):
            x = g[f"exact {t}"]
            e[f"gap.{tl}"], e[f"gap.{tl}_ci"] = x["point"], x["ci95"]
        x = o["big"]["inflation"][tag]["exact"]
        e["inflation"], e["inflation_ci"], e["inflation_p_holm"] = x["point"], x["ci95"], o["big"]["holm_inflation"][tag]["p_holm"]
        e["inflation_192"], e["inflation_192_ci"] = o["inflation_192"][tag]["net"]["point"], o["inflation_192"][tag]["net"]["ci95"]
        x = r["inflation_implied"][tag]
        e["inflation_rps"], e["inflation_rps_ci"] = x["point"], x["ci95"]
        x = r["test_known19"][f"{tag} known_minus_after_implied_seed_aware"]
        e["gap_rps_19"], e["gap_rps_19_ci"] = x["point"], x["ci95"]
        x = r["test_known25"][f"{tag} known_minus_after_implied_seed_aware"]
        e["gap_rps_25"], e["gap_rps_25_ci"] = x["point"], x["ci95"]
    return out


def pair(rs, metric, ref, ref_metric):
    ks = keys_of(rs, ref)
    return [(1, matrix(rs, ks, metric)), (-1, matrix(ref, ks, ref_metric))]


def training():
    d = json.load(open(D / "log_summary.json"))
    big_ = [e for e in d if "-big-" in e["log"]]
    out = {"jobs": len(d), "gpu_by_family": {}, "rows": big_}
    for e in d:
        fam = e["log"].rsplit("-", 1)[0]
        out["gpu_by_family"].setdefault(fam, Counter())[e["gpu"]] += 1
    bad = [e for e in big_ if e.get("rise_after_min", 0) > 0.1]
    out["diverged"] = sorted(e["log"] for e in bad)
    out["max_rise_stable"] = max(e["rise_after_min"] for e in big_ if e not in bad)
    return out


def compute():
    """Rule of paper_v2/tools/compute_sacct.json: all GPU jobs except names starting with specdec or e1; GPU-hours = GPUs x
    ElapsedRaw; pilots and failed jobs included. Checked against the Oct 27 export (838.3 h, 949 jobs)."""
    def tot(path):
        by, n, rnd = defaultdict(float), 0, defaultdict(float)
        for i, line in enumerate(open(path)):
            f = line.rstrip("\n").split("|")
            if i == 0 or len(f) < 7 or "gres/gpu" not in f[5] or f[1].startswith(("specdec", "e1")):
                continue
            g = int(re.search(r"gres/gpu=(\d+)", f[5]).group(1))
            ty = re.search(r"gres/gpu:([a-z0-9_]+)=", f[5])
            h = g * int(f[4] or 0) / 3600
            by[ty.group(1) if ty else "untyped"] += h
            n += 1
            if f[1].startswith("r13d"):
                rnd[re.sub(r"-(l31i|l3i|mi|g2i|g3i)$", "", f[1]) if "bf16" not in f[1] else "r13d-big-mi-bf16"] += h
                rnd["jobs"] += 1
        return by, n, rnd
    C = RR / "compute"
    b0, n0, _ = tot(C / "sacct_2026-10-22_to_27c.txt")
    b1, n1, r = tot(C / "sacct_2026-10-22_to_31.txt")
    return {"check_oct27": {"gpu_hours": sum(b0.values()), "jobs": n0}, "gpu_hours": sum(b1.values()), "jobs": n1,
            "gpu_hours_a5000": b1["a5000"], "gpu_hours_a6000": b1["a6000"], "gpu_hours_rtx_pro_6000": b1["rtx_pro_6000"],
            "by_type": dict(b1), "round13": dict(r), "added_since_oct27": sum(b1.values()) - sum(b0.values()),
            "first_day": "2026-10-22", "last_day": "2026-10-30", "export": "rerun/compute/sacct_2026-10-22_to_31.txt"}


def gpucheck():
    """The same seed-42 arm on both GPU types. The rule (notes/predictions_r13d.md) is on 2019-20 with names shown: beyond
    seed noise if the difference from the same seed on A5000 exceeds max(2 x SD of the arm's five A5000 seeds, 3 points).
    The other three tests are reported beside it.

    The check is a record of the stored (two-start) answers. In a rebuild with one-start answers swapped in (paper_v2/tools/rebuild.sh,
    RECORD set to the stored build's analysis folder), the A5000 seed and the five seeds' spread are read from the stored tree beside
    that folder: the swapped files were re-decoded on another card, and the Blackwell copies were never swapped."""
    rec = os.environ.get("RECORD")
    ref = Path(rec).resolve().parent / "rerun" if rec else RR

    def ref_runs(tag, cell, test, seeds):
        """r10_s.runs, reading each file from ref."""
        rs = []
        for s in seeds:
            f = (r10_s.old_dir(tag, cell) if s in OLD else RR / "r10s" / "results" / tag) / f"{cell}_s{s}__{test}.json"
            f = ref / f.relative_to(RR)
            if not f.exists():
                return None
            rs.append({r["match"]: r for r in load_rows(f, f"{r10_s.P7}/{test}.jsonl", r10_s.PARSE)})
        return rs

    out = {}
    for tag, cells in (("l31i", ("known_real", "known_fake")), ("g3i", ("known_real",))):
        for c in cells:
            e = out[f"{tag} {c}"] = {}
            for t in TESTS:
                a5 = ref_runs(tag, c, t, (42,))
                five = ref_runs(tag, c, t, OLD + NEW)
                accs = [round(100 * float(np.mean([r[k]["g"] == r[k]["gt"] for k in r])), 1) for r in five] if five else None
                sd = float(np.std(accs, ddof=1)) if accs else None
                tol = max(2 * sd, 3.0) if sd is not None else 3.0
                x = e[t] = {"a5000_seed42": level(a5), "five_seeds": accs, "five_seed_sd": sd, "tolerance": round(tol, 2)}
                for lab, b in (("blackwell_decode", runs13(tag, c, t, (42,), sub="gpucheck")), ("blackwell_retrained", runs13(tag, c, t, (42,)))):
                    if b and a5:
                        ks = keys_of(a5, b)
                        x[lab] = {"exact": level(b), "minus_a5000": round(level(b) - level(a5), 2),
                                  "same_score_line_pct": round(100 * float(np.mean([a5[0][k]["g"] == b[0][k]["g"] for k in ks])), 1),
                                  "beyond_noise": abs(level(b) - level(a5)) > tol}
    rows = [(k, lab) for k, v in out.items() for lab in ("blackwell_decode", "blackwell_retrained") if v["test_known19"].get(lab, {}).get("beyond_noise")]
    out["_verdict"] = {"beyond_noise_on_rule_test": rows, "effect": bool(rows)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# Verdicts against the predictions
# ---------------------------------------------------------------------------------------------------------------
def verdicts(o):
    v = {}
    b = o["big"]
    gap = lambda tag, t, m="exact": b["gaps"].get(tag, {}).get(f"{m} {t}")
    for tag, lo, hi in (("l31i", 10, 25), ("mi", 3, 15), ("g3i", 5, 18)):
        g = gap(tag, "test_known19")
        if g:
            v[f"P1 {tag}"] = {"gap": round(g["point"], 1), "ci95": ci(g), "in_range": lo <= g["point"] <= hi, "above_0": g["ci95"][0] > 0}
        for t, key in (("test_known19_mask", "P2"), ("test_known25", "P3")):
            g = gap(tag, t)
            if g:
                v[f"{key} {tag}"] = {"gap": round(g["point"], 1), "ci95": ci(g), "within_4": within(g["point"], 4)}
        inf = b["inflation"].get(tag, {}).get("exact")
        if inf:
            v[f"P4 {tag}"] = {"inflation": round(inf["point"], 1), "ci95": ci(inf), "above_0": inf["ci95"][0] > 0,
                              "shrinks_below_half_192": inf["point"] < INFL_192[tag] / 2}
        kr = b["arms"].get(tag, {}).get("big_known_real", {}).get("test_known19")
        if kr:
            v[f"P6 {tag}"] = {"known_19": kr["exact"], "level_192": LEVEL_192[tag], "within_10": within(kr["exact"] - LEVEL_192[tag], 10)}
        for c in ("big_known_real", "big_after_real"):
            u = b["unlock"].get(tag, {}).get(c)
            if u:
                v[f"P6 unlock {tag} {c}"] = {"gross": round(u["gross"]["point"], 1), "ci95": ci(u["gross"]), "above_0": u["gross"]["ci95"][0] > 0}
    for t in ("test_known19", "test_known25"):
        r = b["rps"].get(t, {})
        for k, x in r.items():
            if isinstance(x, dict) and "implied" in x:
                v[f"P5 {t} {k}"] = {"rps_implied": round(x["implied"]["rps"], 4), "market": round(r["market"], 4),
                                    "minus_market": round(x["implied"]["minus_market"]["diff"], 4),
                                    "ci95": [round(y, 4) for y in x["implied"]["minus_market"]["ci95"]]}
            elif isinstance(x, dict) and "diff" in x:
                v[f"P5 {t} {k}"] = {"diff": round(x["diff"], 4), "ci95": [round(y, 4) for y in x["ci95"]]}
    for tag in BIG:
        a = b["arms"].get(tag, {})
        lv = [a.get(c, {}).get("test_known25", {}).get("exact") for c in ("big_known_real", "big_after_real")]
        if all(x is not None for x in lv):
            v[f"P3 levels {tag}"] = {"known_25": lv[0], "after_25": lv[1], "both_6_to_14": all(6 <= x <= 14 for x in lv)}
    un = [(x.get("unparsed_score", 0), x.get("unparsed_result", 0), tag, c, t) for tag, cs in b["arms"].items() for c, ts in cs.items() for t, x in ts.items()]
    if un:
        v["P7"] = {"max_unparsed_score": max(un)[0], "max_unparsed_result": max(x[1] for x in un), "worst": max(un)[2:],
                   "under_1_pct": max(max(x[0], x[1]) for x in un) < 1}
    r19, r25 = b["rps"].get("test_known19", {}), b["rps"].get("test_known25", {})
    k = "l31i big_known_real"
    if k in r19:
        x = r19[k]["implied"]["minus_market_seed_aware"]
        d = r19["l31i known_minus_after_implied"]
        v["P5a known beats after on 2019-20 by 0.005-0.04 (Llama-3.1-8B)"] = {"diff": round(-d["diff"], 4), "ci95": [round(-y, 4) for y in reversed(d["ci95"])], "in_range": 0.005 <= -d["diff"] <= 0.04}
        v["P5b known beats market on 2019-20 (Llama-3.1-8B)"] = {"minus_market": round(x["point"], 4), "ci95_seed_aware": [round(y, 4) for y in x["ci95"]], "point_below": x["point"] < 0, "interval_below_0": x["ci95"][1] < 0}
    if r25:
        best = [(r25[f"{t} {c}"]["implied"]["rps"], t, c) for t in BIG for c in ("big_known_real", "big_after_real") if f"{t} {c}" in r25]
        v["P5c no arm beats the market on 2025-26"] = {"market": round(r25["market"], 4), "best": best and min(best), "none_below": all(x[0] >= r25["market"] for x in best),
                                                       "any_interval_below_0": any(r25[f"{t} {c}"]["implied"]["minus_market_seed_aware"]["ci95"][1] < 0 for _, t, c in best)}
        v["P5d arms within 0.01 on 2025-26"] = {t: round(r25[f"{t} known_minus_after_implied"]["diff"], 4) for t in BIG if f"{t} known_minus_after_implied" in r25}
    infl_ok = [t for t in ("l31i", "g3i") if v.get(f"P4 {t}", {}).get("above_0")]
    p3_ok = all(v.get(f"P3 {t}", {}).get("within_4") for t in BIG if f"P3 {t}" in v)
    v["rule inflation holds (Llama-3.1-8B and Gemma-3)"] = len(infl_ok) == 2 and p3_ok
    v["rule inflation shrinks (Llama-3.1-8B and Gemma-3)"] = all(v.get(f"P4 {t}", {}).get("shrinks_below_half_192") for t in ("l31i", "g3i"))
    for tag in SMALL:
        e = o["relabel"].get(tag, {})
        ref = next((k for k in e if k.startswith("minus_post24") and k.endswith("test_known19")), None)
        if ref:
            d = e[ref]
            v[f"P8 {tag}"] = {"relabel_minus_post24": round(d["point"], 1), "ci95": ci(d),
                              "rise": d["ci95"][0] > 0 and d["point"] >= 5, "drop": d["ci95"][1] < 0 and d["point"] <= -5,
                              "within_4_or_negative": d["point"] <= 4}
        e = o["dshuf"].get(tag, {})
        if "minus_known_real test_known19" in e and "minus_known_fake test_known19" in e:
            r, f = e["minus_known_real test_known19"], e["minus_known_fake test_known19"]
            v[f"P10 {tag}"] = {"minus_real": round(r["point"], 1), "real_ci95": ci(r), "minus_fake": round(f["point"], 1),
                               "fake_ci95": ci(f), "10_below_real": r["point"] <= -10, "within_8_of_fake": within(f["point"], 8),
                               "near_real_within_5": within(r["point"], 5)}
    return v


def verdict_rules(v, o):
    """Counts for the controls' reading rules, predictions 8-12, and the Mistral rule."""
    P = {t: v.get(f"P8 {t}") for t in SMALL}
    p8 = [t for t in SMALL if P[t]]
    v["P8 count"] = {"within_4_or_negative": sum(P[t]["within_4_or_negative"] for t in p8), "of": len(p8)}
    v["rule A label drives (rise >= 5 in at least 3)"] = sum(P[t]["rise"] for t in p8) >= 3
    v["rule A content drives (|change| <= 4 in at least 4)"] = sum(within(P[t]["relabel_minus_post24"], 4) for t in p8) >= 4
    v["rule A suppression (drop >= 5 in at least 3)"] = sum(P[t]["drop"] for t in p8) >= 3
    v["rule A drop models"] = [t for t in p8 if P[t]["drop"]]
    for tag in SMALL:
        e = o["relabel"].get(tag, {})
        for t in ("test_known19_mask", "test_known25"):
            d = e.get(f"minus_post24_real {t}")
            if d:
                v[f"P9 {tag} {t}"] = {"diff": round(d["point"], 1), "ci95": ci(d), "within_4": within(d["point"], 4)}
        e = o["dshuf"].get(tag, {})
        d = e.get("minus_known_fake test_known19_mask")
        if d:
            v[f"P11 {tag}"] = {"diff": round(d["point"], 1), "ci95": ci(d), "within_4": within(d["point"], 4)}
        d = e.get("minus_known_real test_known25")
        if d:
            v[f"P12 {tag}"] = {"diff": round(d["point"], 1), "ci95": ci(d), "within_4": within(d["point"], 4)}
    Q = {t: v.get(f"P10 {t}") for t in ("l31i", "l3i", "mi", "g2i")}
    if all(Q.values()):
        v["P10 count"] = {"10_below_real": sum(q["10_below_real"] for q in Q.values()), "within_8_of_fake": sum(q["within_8_of_fake"] for q in Q.values()), "of": 4}
    ctl = [(x, tag, c) for c in ("relabel", "dshuf") for tag, e in o[c].items() for x in [e.get("unparsed_max", 0)]]
    v["P7 controls"] = {"max_unparsed": max(ctl)[0], "worst": max(ctl)[1:], "under_1_pct": max(ctl)[0] < 1}
    g19, g25 = o["big"]["gaps"].get("mi", {}).get("exact test_known19"), o["big"]["gaps"].get("mi", {}).get("exact test_known25")
    if g19 and g25:
        v["Mistral rule"] = {"gap_19": round(g19["point"], 1), "ci95_19": ci(g19), "gap_25": round(g25["point"], 1), "ci95_25": ci(g25),
                             "recall_the_question_misses": g19["ci95"][0] > 0 and within(g25["point"], 4), "consistent_with_threshold": within(g19["point"], 4)}
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--pilot", action="store_true")
    args = ap.parse_args()
    global D, SEEDS
    if args.pilot:  # the pilot has seed 42 only and 8 prompts per test: it checks the code paths, not the numbers
        D, SEEDS = RR / "r13d" / "pilot", (42,)
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    out = {"big": big(), "relabel": control("relabel_real", ("post24_real", "unknown_real")),
           "dshuf": control("dshuf_real", ("known_real", "known_fake")), "gpucheck": gpucheck(),
           "inflation_192": inflation_192(), "skill": skill(), "compute": compute()}
    if not args.pilot:
        out["training"] = training()
        out["rps_refs"] = rps_extra()
    out["verdicts"] = verdict_rules(verdicts(out), out)
    if not args.pilot:
        out["summary"] = summary(out)
    path = HERE / ("r13d_s_pilot.json" if args.pilot else "r13d_s.json")
    path.write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    print("done", path.name)


if __name__ == "__main__":
    main()
