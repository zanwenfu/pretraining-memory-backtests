"""Round rv45 (notes/predictions_rv45_finance_probe.md, "Checks, gates and stop rules"): the reader of the probe's outputs.

    python read_rv45.py check  --out DIR --prompts DIR --sets B,M,A [--limit N] [--stage S]     T-e read check (exit 0, or 7); since the
                                         precision change (Dec 8) it also refuses any record whose arithmetic is not the registered one
    python read_rv45.py gate   --tag T --stage S --out DIR [--log LOG] [--tg-out DIR] [--items ITEMS] [--json OUT]
                                                                                  the pilot's (or a batch's) gates (exit 0 PASS, 9 terminal)
    python read_rv45.py repeat --pilot DIR --batch DIR                             pilot items scored again equal within 1e-6 (flag)
    python read_rv45.py limit  --tag T --stage S --pilot-log LOG --prompts DIR     a batch's time limit from the pilot's rates
    python read_rv45.py dist   --out DIR --items ITEMS [--sets B,M,A]             answer distributions against the truth (laptop)
    python read_rv45.py selftest                                                   the reader on planted files (in memory)

Gates (bars fixed in the registration's Pilot section; class in brackets): T-a exact-format share of greedy answers to real questions
(>= 0.9 pass, 0.5-0.9 flag, < 0.5 terminal); T-h median format mass on real questions >= 0.5 [terminal]; T-b median blank-line
probability after the model's own exact-format answers >= 0.10 [terminal, pilot]; T-b' the blank line after the answer of the second
worked example >= 0.10 [terminal, pilot]; T-c number tokens of the model's own exact answers equal the scorer's in >= 95% and the median
|log-probability difference| <= 1.0 [terminal, pilot]; T-d padding: mean signed difference of d_F and of d_S at the truth (padded minus
one at a time) at most 0.01 in absolute value [terminal, pilot, if the 95% t interval over the eight items also excludes zero, else a
flag (fresh read 4, Dec 8); needs the item table, so it is read on the laptop], any single normalised probability more than 0.05
apart [flag]; T-e read check [terminal after the one retry]; T-f median raw window mass on real
questions >= 1e-5 [terminal]; T-g (the load check; fresh read 3, M2; sixth revision: Llama-3.1-8B's pilot is its registered
unquantised bfloat16 load and the tg job scores the same items in 4-bit, so --out is the pilot and --tg-out the tg job; since the
precision change, Dec 8, both compute in float32, so the difference is the 4-bit weights' alone) the mean
difference, bfloat16 minus 4-bit, of d_F and of d_S at the truth over the pilot items, each 90% interval inside (-3, +3) points [flag;
needs the item table, so it is read on the laptop], with the mean P_real difference and the median Spearman of the candidates' scores
reported; memory check from the log. The reader never reads a truth unless --items is given (laptop only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("RV45_DEVICE", "cpu")
import probe_rv45 as P  # noqa: E402

VERS = ("real", "fict", "shuf")
PILOT_LIMIT = {"l3b": "00:30:00", "l31b": "00:30:00", "mi": "00:30:00", "q7b": "00:30:00", "o7b": "00:30:00", "mn": "00:35:00",
               "ms": "00:45:00", "f18": "00:40:00", "f24": "00:40:00"}
TG_LIMIT = "00:30:00"  # the T-g load check (Llama-3.1-8B, 4-bit, the pilot's 48 items, scoring only)


def norm(lps):
    m = max(lps)
    e = [math.exp(x - m) for x in lps]
    s = sum(e)
    return [x / s for x in e]


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def load_jsonl(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else None


# ---------------------------------------------------------------- T-e
def arith_want(stage):
    """The precision change (Dec 8): the arithmetic every record of a stage must state (the CPU dry run: float32; every GPU stage:
    float32 with TF32 products); None (no stage given) accepts either, if every record of the folder states the same one."""
    return None if not stage else P.ARITH["cpu" if stage == "dry" else "cuda"]


def check(out, prompts, sets, limit=0, stage=None):
    errs = []
    want_ar = arith_want(stage)
    seen_ar = set()

    def ar_ok(rec, where):
        a = rec.get("arith")
        seen_ar.add(a)
        if a not in P.ARITH.values() or (want_ar is not None and a != want_ar):
            errs.append(f"{where}: arithmetic {a!r}, not the registered {want_ar or ' or '.join(P.ARITH.values())!r}")
    for s in sets:
        want = P.read_set(prompts, s)
        if limit:
            want = want[:limit]
        sc = load_jsonl(os.path.join(out, f"scores_{s}.jsonl"))
        if sc is None:
            errs.append(f"{s}: scores file missing")
            continue
        ids = [r["item"] for r in sc]
        if ids != [w["item"] for w in want]:
            if len(ids) != len(set(ids)):
                errs.append(f"{s}: duplicated item rows")
            elif len(ids) < len(want):
                errs.append(f"{s}: {len(want) - len(ids)} item rows missing")
            elif len(ids) > len(want):
                errs.append(f"{s}: extra item rows")
            else:
                errs.append(f"{s}: item rows out of order")
        byw = {w["item"]: w for w in want}
        for r in sc:
            ar_ok(r, f"{s} {r.get('item')} scores")
            w = byw.get(r["item"])
            if w is None:
                continue
            K = len(w["cands"])
            if r.get("K") != K:
                errs.append(f"{s} {r['item']}: K {r.get('K')} against {K}")
            for v in VERS:
                for k in ("lp", "number", "end"):
                    x = r[v][k]
                    if len(x) != K:
                        errs.append(f"{s} {r['item']} {v} {k}: {len(x)} values against {K}")
                    elif not all(finite(y) for y in x):
                        errs.append(f"{s} {r['item']} {v} {k}: a value is not finite")
                if r[v].get("format_mass") is not None and not finite(r[v]["format_mass"]):
                    errs.append(f"{s} {r['item']} {v}: format mass not finite")
        if stage != "tg":
            g = load_jsonl(os.path.join(out, f"greedy_{s}.jsonl"))
            if g is None:
                errs.append(f"{s}: greedy file missing")
            else:
                for x in g:
                    ar_ok(x, f"{s} {x.get('item')} {x.get('ver')} greedy")
                gi = [(x["item"], x["ver"]) for x in g]
                wi = [(w["item"], v) for w in want for v in ("real", "fict")]
                if gi != wi:
                    errs.append(f"{s}: greedy rows missing, extra or out of order ({len(gi)} against {len(wi)})")
    cj = os.path.join(out, "checks.json")
    if os.path.exists(cj):
        ch = json.load(open(cj))
        ar_ok(ch.get("info", {}), "checks.json info")
        for k in ("own_answers", "padding"):
            for x in ch.get(k, []):
                ar_ok(x, f"checks.json {k} {x.get('item')}")
    else:
        errs.append("checks.json missing")
    if len(seen_ar) > 1:
        errs.append(f"records state more than one arithmetic: {sorted(map(str, seen_ar))}")
    md = os.path.join(out, "MD5SUMS")
    if not os.path.exists(md):
        errs.append("MD5SUMS missing")
    else:
        for line in open(md):
            m, f = line.split()
            if not os.path.exists(os.path.join(out, f)) or hashlib.md5(open(os.path.join(out, f), "rb").read()).hexdigest() != m:
                errs.append(f"MD5SUMS: {f} differs")
    return errs


# ---------------------------------------------------------------- gates
def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def t90(df):
    """The t distribution's 95th percentile (a 90% two-sided interval), Cornish-Fisher expansion; within 1e-3 of the exact value
    for df >= 10 (df 47: 1.6779 against 1.6779), so no scipy is needed on the cluster."""
    z = 1.6448536269514722
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2) + \
        (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3)


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
        13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069,
        24: 2.064, 25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def t975(df):
    """The t distribution's 97.5th percentile (a 95% two-sided interval): the printed table to three decimals for df 1-30, the
    Cornish-Fisher expansion above (df 31: 2.0395, df 47: 2.0117, df 100: 1.9840, each equal to the exact value to four decimals). Fresh read 4 (Dec 8): T-d's interval over its eight items, df 7."""
    if df in T975:
        return T975[df]
    z = 1.959963984540054
    return z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2) + \
        (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3)


def excludes_zero95(xs):
    """Fresh read 4 (Dec 8): True when the 95% t interval of the per-item differences excludes zero, so the mean is a shift that the
    items share, not one noisy item (fewer than two values: True, the old rule)."""
    if len(xs) < 2:
        return True
    m = sum(xs) / len(xs)
    return abs(m) > t975(len(xs) - 1) * statistics.stdev(xs) / math.sqrt(len(xs))


def mean_ci90(xs):
    """Mean and 90% t interval of a list of differences, in points (x 100); None for fewer than two values."""
    if len(xs) < 2:
        return None
    m = sum(xs) / len(xs)
    se = statistics.stdev(xs) / math.sqrt(len(xs))
    h = t90(len(xs) - 1) * se
    return {"mean": 100 * m, "ci90": [100 * (m - h), 100 * (m + h)], "n": len(xs)}


def gate(tag, stage, out, log=None, tg_out=None, items=None):
    sets = sorted({p.split("_")[1].split(".")[0] for p in os.listdir(out) if p.startswith("scores_")})
    sc = {s: load_jsonl(os.path.join(out, f"scores_{s}.jsonl")) for s in sets}
    gr = {s: load_jsonl(os.path.join(out, f"greedy_{s}.jsonl")) or [] for s in sets}
    ch = json.load(open(os.path.join(out, "checks.json")))
    G = {}
    truth = {it["id"]: it for it in items} if items else None
    real_ans = [x for s in sets for x in gr[s] if x["ver"] == "real"]
    if real_ans:
        ex = sum(P.parse(x["line"])["exact"] for x in real_ans) / len(real_ans)
        G["T-a exact-format share"] = {"value": ex, "verdict": "pass" if ex >= 0.9 else ("flag" if ex >= 0.5 else "terminal")}
    fm = med([r["real"]["format_mass"] for s in sets for r in sc[s]])
    G["T-h median format mass"] = {"value": fm, "bar": ">= 0.5", "verdict": "pass" if fm is not None and fm >= 0.5 else "terminal"}
    wm = med([sum(math.exp(x) for x in r["real"]["lp"]) for s in sets for r in sc[s]])
    G["T-f median window mass"] = {"value": wm, "bar": ">= 1e-5", "verdict": "pass" if wm is not None and wm >= 1e-5 else "terminal"}
    if stage in ("pilot", "dry"):
        bp = med([math.exp(r["inprompt_end_lp"]) for s in sets for r in sc[s] if r.get("inprompt_end_lp") is not None])
        G["T-b' blank line after the second example"] = {"value": bp, "bar": ">= 0.10", "verdict": "pass" if bp is not None and bp >= 0.10 else "terminal"}
        own = [o for o in ch.get("own_answers", []) if o.get("exact")]
        ob = med([o.get("own_end_prob") for o in own])
        G["T-b blank line after own answers"] = {"value": ob, "bar": ">= 0.10", "n": len(own),
                                                 "verdict": "not available" if ob is None else ("pass" if ob >= 0.10 else "terminal")}
        eq = [bool(o.get("number_ids_equal")) for o in own]
        share = sum(eq) / len(eq) if eq else None
        dif = med([o.get("lp_abs_diff_number") for o in own if o.get("number_ids_equal")])
        G["T-c number tokens equal share"] = {"value": share, "bar": ">= 0.95", "verdict": "not available" if share is None else ("pass" if share >= 0.95 else "terminal")}
        G["T-c median |log-probability difference|"] = {"value": dif, "bar": "<= 1.0", "verdict": "not available" if dif is None else ("pass" if dif <= 1.0 else "terminal")}
        G["T-c whole span equal share (reported)"] = {"value": (sum(bool(o.get("whole_span_equal")) for o in own) / len(own)) if own else None,
                                                     "verdict": "reported"}
        # T-d: the flag on single probabilities (no truth needed); the terminal part at the truth needs the item table
        mx, dF, dS = 0.0, [], []
        for t in ch.get("padding", []):
            vers = t["ver"]
            for kind in ("padded", "single"):
                t[kind + "_P"] = {}
                for v in VERS:
                    lp = [x for x, vv in zip(t[kind], vers) if vv == v]
                    if lp:
                        t[kind + "_P"][v] = norm(lp)
            for v in t["padded_P"]:
                mx = max(mx, max(abs(a - b) for a, b in zip(t["padded_P"][v], t["single_P"][v])))
            if truth is not None and t["item"] in truth and all(v in t["padded_P"] for v in VERS):
                it = truth[t["item"]]
                idx = [i for i, c in enumerate(it["cands"]) if c in it["T"]]

                def at(Pv):
                    return sum(Pv[i] for i in idx)
                pp, ss = t["padded_P"], t["single_P"]
                dF.append((at(pp["real"]) - at(pp["fict"])) - (at(ss["real"]) - at(ss["fict"])))
                dS.append((at(pp["real"]) - at(pp["shuf"])) - (at(ss["real"]) - at(ss["shuf"])))
        G["T-d largest single probability difference (flag)"] = {"value": mx, "bar": "<= 0.05", "verdict": "pass" if mx <= 0.05 else "flag"}
        if truth is not None and dF:
            mF, mS = sum(dF) / len(dF), sum(dS) / len(dS)
            # fresh read 4 (Dec 8): terminal only for a shift the eight items share (|mean| > 0.01 and its 95% t interval excludes
            # zero); a mean over 0.01 whose interval includes zero is noise from single items and is a flag, recorded and carried into
            # that model's readings. The clause was written for GPU 16-bit arithmetic and bfloat16 logits (rv38's pilot); since the
            # precision change (Dec 8) every load computes in float32, which rv38 measured to shrink that noise about 30-250 times,
            # and the bar and the clause are unchanged
            big = {"d_F": abs(mF) > 0.01, "d_S": abs(mS) > 0.01}
            shift = {"d_F": big["d_F"] and excludes_zero95(dF), "d_S": big["d_S"] and excludes_zero95(dS)}
            G["T-d mean signed lift difference"] = {"value": [mF, mS], "bar": "|.| <= 0.01; terminal only if the 95% interval also excludes 0",
                                                    "n": len(dF), "shift": shift,
                                                    "verdict": "terminal" if any(shift.values()) else ("flag" if any(big.values()) else "pass")}
        elif stage == "pilot":
            G["T-d mean signed lift difference"] = {"value": None, "verdict": "needs the item table (laptop)"}
    if tg_out:
        # T-g (flag; fresh read 3, M2): does the load move the lifts at the truth? Per pilot item, d_F and d_S at the truth under
        # bfloat16 minus the same under 4-bit, and P_real's difference; the mean and its 90% t interval over the items, in points.
        # Pass if both lift intervals lie inside (-3, +3) points; else a flag. The candidates' rank agreement (median Spearman) is
        # reported only: windows of values one cent apart have close scores, so a low rank agreement does not show that P(true) moves.
        # Sixth revision: `out` is Llama-3.1-8B's pilot in its registered load (unquantised bfloat16) and `tg_out` the tg job (the same
        # items in 4-bit NF4, its football probe's quantisation), so the difference is out minus tg_out. Precision change (Dec 8): both
        # compute in float32 (the football probe computed in float16), so the difference measures the 4-bit weights only.
        sb = {s: {r["item"]: r for r in load_jsonl(os.path.join(tg_out, f"scores_{s}.jsonl")) or []} for s in sets}
        rho = [P.spearman(r["real"]["lp"], sb[s][r["item"]]["real"]["lp"]) for s in sets for r in sc[s] if r["item"] in sb[s]]
        G["T-g median Spearman 4-bit against bfloat16 (reported)"] = {"value": med(rho), "n": len(rho), "verdict": "reported"}
        if truth is None:
            G["T-g lift difference bfloat16 minus 4-bit"] = {"value": None, "verdict": "needs the item table (laptop)"}
        else:
            dd = {"d_F": [], "d_S": [], "P_real": []}
            for s in sets:
                for r in sc[s]:
                    b = sb[s].get(r["item"])
                    if b is None or r["item"] not in truth:
                        continue
                    it = truth[r["item"]]
                    idx = [i for i, c in enumerate(it["cands"]) if c in it["T"]]
                    qb = {v: sum(norm(r[v]["lp"])[i] for i in idx) for v in VERS}  # the pilot: bfloat16 (registered)
                    q4 = {v: sum(norm(b[v]["lp"])[i] for i in idx) for v in VERS}  # the tg job: 4-bit (other)
                    dd["d_F"].append((qb["real"] - qb["fict"]) - (q4["real"] - q4["fict"]))
                    dd["d_S"].append((qb["real"] - qb["shuf"]) - (q4["real"] - q4["shuf"]))
                    dd["P_real"].append(qb["real"] - q4["real"])
            summ = {k: mean_ci90(v) for k, v in dd.items()}
            ok = all(summ[k] is not None and -3 < summ[k]["ci90"][0] and summ[k]["ci90"][1] < 3 for k in ("d_F", "d_S"))
            G["T-g lift difference bfloat16 minus 4-bit"] = {"value": summ, "n": len(dd["d_F"]), "bar": "both 90% intervals inside (-3, +3) points",
                                                            "verdict": "pass" if ok else "flag"}
    if log and os.path.exists(log):
        L = open(log).read()
        G["memory check"] = {"value": (re.findall(r"^MEMCHECK .*$", L, re.M) or ["none"])[-1],
                             "verdict": "pass" if re.search(r"^MEMCHECK .*: OK", L, re.M) else ("terminal" if "OUT OF MEMORY" in L else "not run")}
    elif ch.get("memcheck"):
        G["memory check"] = {"value": ch["memcheck"], "verdict": "pass"}
    if tag == "f24" and real_ans:  # registration: all PIT-4B-FT-202412 pilot answers read and tabulated before any batch
        from collections import Counter
        G["f24 answer shapes (read in full)"] = {"value": Counter(re.sub(r"\d", "#", x["line"]) for x in real_ans).most_common(20), "verdict": "reported"}
    term = [k for k, v in G.items() if v["verdict"] == "terminal"]
    pending = [k for k, v in G.items() if v["verdict"] in ("needs the item table (laptop)",)]
    verdict = "TERMINAL" if term else ("INCOMPLETE" if pending else "PASS")
    return {"tag": tag, "stage": stage, "gates": G, "terminal": term, "verdict": verdict}


def show(g):
    for k, v in g["gates"].items():
        val = v["value"]
        if isinstance(val, float):
            val = f"{val:.4g}"
        print(f"GATE {g['tag']} {g['stage']} {k}: {val} {v.get('bar', '')} -> {v['verdict']}")
    word = {"PASS": "terminal checks PASS", "TERMINAL": f"TERMINAL ({', '.join(g['terminal'])})", "INCOMPLETE": "INCOMPLETE (T-d or T-g needs the item table)"}
    print(f"{g['stage'].upper()} {g['tag']}: {word[g['verdict']]}")


# ---------------------------------------------------------------- repeat, limit, distributions
def repeat(pilot, batch):
    worst, n = 0.0, 0
    for f in os.listdir(pilot):
        if not f.startswith("scores_"):
            continue
        a = {r["item"]: r for r in load_jsonl(os.path.join(pilot, f))}
        b = {r["item"]: r for r in load_jsonl(os.path.join(batch, f)) or []}
        for k, r in a.items():
            if k in b:
                n += 1
                for v in VERS:
                    worst = max(worst, max(abs(x - y) for x, y in zip(r[v]["lp"], b[k][v]["lp"])))
    return n, worst


def rates(log):
    L = open(log).read()
    sc = re.findall(r"^TASK SECONDS score \S+ ([\d.]+) rows (\d+)", L, re.M)
    gr = re.findall(r"^GREEDY SECONDS \S+ ([\d.]+) answers (\d+)", L, re.M)
    tot = re.findall(r"^PROBE DONE \S+ \S+ items \d+ seconds ([\d.]+)", L, re.M)
    pc = re.findall(r"^PILOT CHECKS SECONDS ([\d.]+)", L, re.M)
    st = re.findall(r"^STAGE SECONDS (\d+)", L, re.M)
    if not (sc and tot):
        raise SystemExit(f"{log}: no TASK SECONDS / PROBE DONE lines")
    s_sec, s_rows = sum(float(a) for a, _ in sc), sum(int(b) for _, b in sc)
    g_sec, g_n = sum(float(a) for a, _ in gr), sum(int(b) for _, b in gr)
    wall = float(st[-1]) if st else float(tot[-1])  # the job's probe step (STAGE SECONDS), else the probe's own total
    fixed = wall - s_sec - g_sec - sum(float(x) for x in pc)  # start-up, load, memory check (the pilot-only checks are not repeated)
    return {"row": s_sec / s_rows, "answer": (g_sec / g_n) if g_n else 0.0, "fixed": max(fixed, 0.0)}


def stage_sets(tag, stage):
    return {"b1": ["B"], "b2": ["M", "A"]}[stage]  # rv45: b2 is M and A for every model


def limit(tag, stage, pilot_log, prompts):
    if stage == "pilot":
        return PILOT_LIMIT[tag], None
    if stage == "tg":
        return TG_LIMIT, None
    r = rates(pilot_log)
    rows = answers = 0
    for s in stage_sets(tag, stage):
        its = P.read_set(prompts, s)
        rows += sum(3 * len(it["cands"]) for it in its)
        answers += 2 * len(its)
    exp = r["fixed"] + rows * r["row"] + answers * r["answer"]
    sec = 1.3 * exp + 900
    m = math.ceil(sec / 60)
    return f"{m // 60:02d}:{m % 60:02d}:00", exp / 3600


def dist(out, items, sets):
    by = {it["id"]: it for it in items}
    from collections import Counter
    res = {}
    for s in sets:
        sc = load_jsonl(os.path.join(out, f"scores_{s}.jsonl")) or []
        gr = load_jsonl(os.path.join(out, f"greedy_{s}.jsonl")) or []
        d = {"n": len(sc)}
        for v in VERS:
            ps, pos = [], Counter()
            for r in sc:
                it = by[r["item"]]
                Pv = norm(r[v]["lp"])
                ps.append(sum(p for p, c in zip(Pv, it["cands"]) if c in it["T"]))
                pos[it["window"].index(it["cands"][max(range(len(Pv)), key=lambda i: Pv[i])])] += 1
            d[f"mean_P_{v}"] = sum(ps) / len(ps) if ps else None
            d[f"likeliest_position_{v}"] = dict(sorted(pos.items()))
        for v in ("real", "fict"):
            ans = [x for x in gr if x["ver"] == v]
            ex = cent = pct = sign = 0
            rel, com = [], Counter()
            for x in ans:
                it = by[x["item"]]
                com[x["line"]] += 1
                p = P.parse(x["line"])
                if not p["exact"]:
                    continue
                c = round(float(p["value"]) * 100)
                ex += c in it["T_int"]
                cent += min(abs(c - t) for t in it["T_int"]) <= 1
                pct += abs(c - it["v"]) <= 0.10 * abs(it["v"]) if it["v"] else c == 0
                sign += (c < 0) == (it["v"] < 0)
                if it["v"]:
                    rel.append(abs(c - it["v"]) / abs(it["v"]))
            n = len(ans) or 1
            top = com.most_common(1)
            d[f"greedy_{v}"] = {"exact": ex / n, "cent": cent / n, "pct10": pct / n, "sign": sign / n,
                                "median_rel_err": statistics.median(rel) if rel else None, "commonest": com.most_common(5),
                                "flag_one_value_over_20pct": bool(top) and top[0][1] / n > 0.20}
        res[s] = d
    return res


# ---------------------------------------------------------------- self-test on planted outputs
def selftest():
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        pr = os.path.join(d, "prompts")
        os.makedirs(pr)
        ex = [{"q": "Q1", "a": "4.9"}, {"q": "Q2", "a": "1.5"}]
        for v in VERS:
            with open(os.path.join(pr, f"b_{v}.jsonl"), "w") as fh:
                for i in range(4):
                    fh.write(json.dumps({"item": f"B{i}", "set": "B", "ver": v, "question": f"q{i}{v}", "cands": ["1.0", "1.1", "1.2"],
                                         "examples": ex}) + "\n")
        open(os.path.join(pr, "MD5SUMS"), "w").write("")
        stub = os.path.join(HERE, "stub_rv45.py")
        res = {}
        for plant, want_err in (("", False), ("nonfinite", True), ("missing", True), ("reorder", True), ("dup", True), ("shortrow", True),
                                ("arith16", True)):
            o = os.path.join(d, "out_" + (plant or "clean"))
            env = dict(os.environ, STUB_PLANT=plant)
            subprocess.run([sys.executable, stub, "run", "--tag", "l31b", "--stage", "pilot", "--sets", "B", "--prompts", pr, "--out", o],
                           env=env, check=True, capture_output=True)
            errs = check(o, pr, ["B"], stage="pilot")
            res[f"read check {'clean' if not plant else plant}"] = bool(errs) == want_err or errs
        for plant, key in (("badformat", "T-a exact-format share"), ("lowmass", "T-h median format mass"), ("weakend", "T-b' blank line after the second example"),
                           ("pathdiff", "T-c number tokens equal share")):
            o = os.path.join(d, "g_" + plant)
            subprocess.run([sys.executable, stub, "run", "--tag", "l31b", "--stage", "pilot", "--sets", "B", "--prompts", pr, "--out", o],
                           env=dict(os.environ, STUB_PLANT=plant), check=True, capture_output=True)
            g = gate("l31b", "pilot", o)
            res[f"gate catches {plant}"] = g["gates"].get(key, {}).get("verdict") == "terminal" and g["verdict"] == "TERMINAL"
        o = os.path.join(d, "out_clean")
        items = [{"id": f"B{i}", "cands": ["1.0", "1.1", "1.2"], "T": ["1.1"], "v": 1.1, "window": ["1.0", "1.1", "1.2"]} for i in range(4)]
        g = gate("l31b", "pilot", o, items=items)
        res["clean pilot passes with the item table"] = g["verdict"] == "PASS" or g
        res["clean pilot without the item table is incomplete"] = gate("l31b", "pilot", o)["verdict"] == "INCOMPLETE"
        import shutil

        def edit_scores(src, dst, f):  # copy a stand-in output folder and change its B scores with f(record)
            shutil.copytree(src, dst)
            recs = load_jsonl(os.path.join(dst, "scores_B.jsonl"))
            with open(os.path.join(dst, "scores_B.jsonl"), "w") as fh:
                for r in recs:
                    f(r)
                    fh.write(json.dumps(r) + "\n")
        # fresh read 3, minor 8: T-f (a window mass far below 1e-5) and T-d's terminal part (the padded pass moves the lift at the truth)
        o_f = os.path.join(d, "g_lowwin")
        edit_scores(o, o_f, lambda r: r["real"].update(lp=[-20.0] * len(r["real"]["lp"])))
        g = gate("l31b", "pilot", o_f, items=items)
        res["gate catches lowwin (T-f)"] = g["gates"]["T-f median window mass"]["verdict"] == "terminal" and g["verdict"] == "TERMINAL"
        o_d = os.path.join(d, "g_paddiff")
        shutil.copytree(o, o_d)
        ch_ = json.load(open(os.path.join(o_d, "checks.json")))
        for t in ch_["padding"]:  # rv45: the planted padded pass puts nearly all real mass on the truth in every item (rv40 added 2 nats,
            # which with rv45's one-decimal stand-in scores left the four items' shifts too spread for the 95% rule)
            t["padded"] = [((0.0 if k % 3 == 1 else -10.0) if v == "real" else x) for k, (x, v) in enumerate(zip(t["padded"], t["ver"]))]
        json.dump(ch_, open(os.path.join(o_d, "checks.json"), "w"))
        g = gate("l31b", "pilot", o_d, items=items)
        res["gate catches paddiff (T-d at the truth)"] = g["gates"]["T-d mean signed lift difference"]["verdict"] == "terminal" and g["verdict"] == "TERMINAL"
        # fresh read 4 (Dec 8): one noisy item moves the mean past 0.01 but the items share no shift: a flag, not a stop
        o_n = os.path.join(d, "g_padnoise")
        shutil.copytree(o, o_n)
        ch_ = json.load(open(os.path.join(o_n, "checks.json")))
        for j, t in enumerate(ch_["padding"]):
            t["padded"] = [x + (2.0 if (j == 0 and v == "real" and k % 3 == 1) else 0.0) for k, (x, v) in enumerate(zip(t["padded"], t["ver"]))]
        json.dump(ch_, open(os.path.join(o_n, "checks.json"), "w"))
        g = gate("l31b", "pilot", o_n, items=items)
        td = g["gates"]["T-d mean signed lift difference"]
        res["T-d: one noisy item over 0.01 is a flag, not terminal"] = td["verdict"] == "flag" and abs(td["value"][0]) > 0.01 and g["verdict"] == "PASS"
        res["t975: df 7 is 2.365; df 47 within 0.001 of 2.0117"] = t975(7) == 2.365 and abs(t975(47) - 2.0117) < 0.001
        # fresh read 3, M2: T-g reads the lift at the truth; identical scores pass, a 4-bit run (the tg job) that moves P_real at the
        # truth flags, in either direction (sixth revision: the pilot is bfloat16, the tg job 4-bit, the difference pilot minus tg)
        b_same = os.path.join(d, "tg_same")
        edit_scores(o, b_same, lambda r: None)
        g = gate("l31b", "pilot", o, tg_out=b_same, items=items)
        res["T-g passes identical scores"] = g["gates"]["T-g lift difference bfloat16 minus 4-bit"]["verdict"] == "pass" and g["verdict"] == "PASS"
        b_up = os.path.join(d, "tg_up")
        edit_scores(o, b_up, lambda r: r["real"].update(lp=[x + (3.0 if k == 1 else 0.0) for k, x in enumerate(r["real"]["lp"])]))
        g = gate("l31b", "pilot", o, tg_out=b_up, items=items)
        tg = g["gates"]["T-g lift difference bfloat16 minus 4-bit"]
        res["T-g flags a lift moved by the load (4-bit raises P_real)"] = tg["verdict"] == "flag" and tg["value"]["d_F"]["mean"] < -3 and g["verdict"] == "PASS"
        tg = gate("l31b", "pilot", b_up, tg_out=o, items=items)["gates"]["T-g lift difference bfloat16 minus 4-bit"]  # roles swapped
        res["T-g flags a lift moved by the load (bfloat16 raises P_real)"] = tg["verdict"] == "flag" and tg["value"]["d_F"]["mean"] > 3
        res["T-g without the item table is incomplete"] = gate("l31b", "pilot", o, tg_out=b_up)["gates"]["T-g lift difference bfloat16 minus 4-bit"]["verdict"] == "needs the item table (laptop)"
        # the precision change (Dec 8): the read check names a record in another arithmetic, and refuses the CPU label at a GPU stage
        errs = check(os.path.join(d, "out_arith16"), pr, ["B"], stage="pilot")
        res["read check names the arithmetic of a planted bfloat16 record"] = any("arithmetic 'bfloat16'" in e for e in errs) or errs
        res["read check refuses the CPU label at a GPU stage"] = any("arithmetic 'float32, TF32 products'" in e
                                                                   for e in check(o, pr, ["B"], stage="dry")) or "no error"
    bad = {k: v for k, v in res.items() if v is not True}
    for k, v in res.items():
        print(("PASS " if v is True else "FAIL ") + k + ("" if v is True else f": {v}"))
    print("READER SELFTEST", "PASSES" if not bad else "FAILS")
    return 0 if not bad else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "gate", "repeat", "limit", "dist", "selftest"])
    ap.add_argument("--out")
    ap.add_argument("--prompts")
    ap.add_argument("--sets", default="B,M,A")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stage")
    ap.add_argument("--tag")
    ap.add_argument("--log")
    ap.add_argument("--tg-out")
    ap.add_argument("--items")
    ap.add_argument("--json")
    ap.add_argument("--pilot")
    ap.add_argument("--batch")
    ap.add_argument("--pilot-log")
    a = ap.parse_args()
    items = [json.loads(l) for l in open(a.items)] if a.items else None
    if items:
        for it in items:
            it["T_int"] = list(it["T"])
            it["cands"] = [P_c(c) for c in it["cands"]]
            it["T"] = [P_c(c) for c in it["T"]]
            it["window"] = [P_c(c) for c in it["window"]]
    if a.cmd == "check":
        errs = check(a.out, a.prompts, a.sets.split(","), a.limit, a.stage)
        print("READ CHECK", "PASS" if not errs else f"FAIL: {errs[:8]}")
        return 0 if not errs else 7
    if a.cmd == "gate":
        g = gate(a.tag, a.stage, a.out, a.log, a.tg_out, items)
        show(g)
        if a.json:
            json.dump(g, open(a.json, "w"), indent=1, default=str)
        return 0 if g["verdict"] == "PASS" else (9 if g["verdict"] == "TERMINAL" else 1)
    if a.cmd == "repeat":
        n, w = repeat(a.pilot, a.batch)
        print(f"PILOT REPEATED: {n} items, largest log-probability difference {w:.3g}: {'equal within 1e-6' if w <= 1e-6 else 'FLAG'}")
        return 0
    if a.cmd == "limit":
        t, h = limit(a.tag, a.stage, a.pilot_log, a.prompts)
        print(t if h is None else f"{t} expected_hours {h:.3f}")
        return 0
    if a.cmd == "dist":
        print(json.dumps(dist(a.out, items, a.sets.split(",")), indent=1, default=str))
        return 0
    if a.cmd == "selftest":
        return selftest()


def P_c(c):
    return c if isinstance(c, str) else (("-" if c < 0 else "") + f"{abs(c) // 100}.{abs(c) % 100:02d}")


if __name__ == "__main__":
    sys.exit(main())
