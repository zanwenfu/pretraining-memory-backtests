"""Round rv47 (notes/predictions_rv47_cpi_forecaster.md, "Design"): build the training rows, the test prompts in every version, the
item table (with the truth; laptop and analysis only), the plan and the manifest. Laptop, no network, no model. Deterministic.

    python3 -I -B build_rv47_data.py --train-months FILE.json --base DIR [--extra DIR] --rv45 analysis/rv45_s.json --out DIR

--train-months is the sampler's output (sample_train_rv47.py draw, or fallback); the builder re-runs the sampler's rule on the same
files and refuses if the months differ. --extra is required for a "draw" file (the sampler's checks run again: md5s recorded,
nothing missing). Refuses an existing --out.

Sets (each set's months in one seeded order, "rv47-order", the same for every version, so the pilot's first 16 are batch 1's first
batch of 16 in every version):
  P  2000-01 .. 2022-12 (276 months; the backtest, rv45's set B)
  A  2025-02 .. 2026-11, the months whose own and previous month's 12-month changes are published (18; a placebo, after every model)
  K  1999 and 2023-2024 (36 months; the truth-allowed skill read at the pilot, on the +-0.1 twins only; review M5)
  E  1999 (12 months; the training's evaluation loss, year shown and hidden; logged only, never chooses a checkpoint)
Versions (one adapter answers all; only the question changes):
  yp   year shown, real numbers (the naive backtest)            ym   year hidden, real numbers (the remedy)
  sp1  year hidden, twin c = +0.1 (main twin, with sm1)          sm1  year hidden, twin c = -0.1
  sp2  year hidden, twin c = +0.2 (dose, with sm2)               sm2  year hidden, twin c = -0.2
  f    a future year 2031-2039 shown (seed "rv47-fict"), real numbers (review M3: the date route is yp - f)
  w    another 2000-2022 year of the same calendar month shown, at least 3 years away, value at least 0.3 different (seed "rv47-w");
       built but not in the plan (review M3: optional)
K holds sp1 and sm1 only. Windows (61 values, last month's value +- 3.0) for yp, ym, sp1, sm1 in P and A.

Refusals (exit 3): a training month or its lag window reaching a test or evaluation month; a version differing from its partner
beyond its own part (label line, or number rows); a hidden-year prompt holding a year; a twin not equal to a second call of the same
twin_index (this catches nondeterminism only), any twin 12-month value more than 0.2 from an independent formula on the REAL index
ratio, (1 + y/100)(1 + c/100)^12 - 1 (review 2, minor 1), or a twin value equal to the real value; the twin's random walk more than 0.1 from the shifted real
forecast in any month (+-0.1 twins; 0.2 for +-0.2: review M6); a broken W rule; a truth outside its window; a window holding "-0.0" or a
repeat; a training answer that does not parse back to its truth; duplicate training prompts.
Outputs in --out: prompts_rv47/{p,a,k}_{ver}.jsonl (no truth), prompts_rv47/train_rv47.jsonl and eval_rv47.jsonl (prompt and
completion: the truth of training and 1999 months only), prompts_rv47/plan_rv47.json, prompts_rv47/MD5SUMS; items_rv47.jsonl (truth,
benchmarks, flags; laptop only); manifest.json.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpi_rv47 as C  # noqa: E402
import sample_train_rv47 as S  # noqa: E402

SETS = {"P": ("2000-01", "2022-12"), "K": None, "A": ("2025-02", "2026-11")}
VERS = ("yp", "ym", "sp1", "sm1", "sp2", "sm2", "f", "w")
RUN_VERS = ("yp", "ym", "sp1", "sm1", "sp2", "sm2", "f")
WIN_VERS = ("yp", "ym", "sp1", "sm1")
K_VERS = ("sp1", "sm1")
TWIN_C = {"sp1": "0.1", "sm1": "-0.1", "sp2": "0.2", "sm2": "-0.2"}
HIDDEN = ("ym", "sp1", "sm1", "sp2", "sm2")
PROBE_TAGS = ("l3b", "l31b", "mi", "mn", "ms", "q7b")
PILOT_N = 16
BATCH = 16
ERAS = (("2000-07", "2000-01", "2007-12"), ("2008-09", "2008-01", "2009-12"), ("2010-19", "2010-01", "2019-12"), ("2020-22", "2020-01", "2022-12"))
YEAR_RE = re.compile(r"\b(19|20)[0-9]{2}\b")


class Refused(Exception):
    pass


def refuse(msg):
    raise Refused(msg)


def months_of(idx, s):
    if s == "P":
        return C.months_between(*SETS["P"])
    if s == "K":
        return C.months_between("1999-01", "1999-12") + C.months_between("2023-01", "2024-12")
    if s == "E":
        return C.months_between("1999-01", "1999-12")
    if s == "A":
        out = []
        for t in C.months_between(*SETS["A"]):
            if C.yoy(idx, t) is not None and C.yoy(idx, C.shift(t, -1)) is not None:
                out.append(t)
        return out
    raise ValueError(s)


def numbers(idx, t, ver):
    ix = C.twin_index(idx, t, TWIN_C[ver]) if ver in TWIN_C else idx
    return C.item_numbers(ix, t), ix


def label_year(t, ver, fict, wyear):
    if ver in HIDDEN:
        return None
    if ver == "yp":
        return C.ym(t)[0]
    if ver == "f":
        return fict[t]
    if ver == "w":
        return wyear.get(t)
    raise ValueError(ver)


def endings(idx, months):
    """{(y(s-3), y(s-2), y(s-1)): set of next values y(s)} over real months s."""
    e = {}
    for s in months:
        k = tuple(C.yoy(idx, C.shift(s, -j)) for j in (3, 2, 1))
        v = C.yoy(idx, s)
        if None in k or v is None:
            continue
        e.setdefault(k, set()).add(v)
    return e


def build(train_file, base, extra, rv45, out):
    if os.path.exists(out):
        refuse(f"{out} exists")
    tm = json.load(open(train_file))
    paths = (S.check_extra(extra) if tm["mode"] == "draw" else []) + S.check_base(base)
    idx, files = C.load_bls_files(paths)
    if files != tm["inputs_md5"]:
        refuse("the training-month file was drawn from other BLS files")
    # the training months, re-derived from the sampler's own rule
    if tm["mode"] == "draw":
        again, _, _ = S.draw(idx, tuple(tm["window"]))
    else:
        again = S.eligible(idx, S.FALLBACK)
    if again != tm["months"]:
        refuse("the training months differ from the sampler's rule on these files")
    train = tm["months"]
    sets = {s: months_of(idx, s) for s in ("P", "A", "K", "E")}
    test_targets = set(sets["P"]) | set(sets["A"]) | set(sets["K"]) | set(sets["E"])
    # leakage: no training month's lag window (t-12 .. t-1) or target reaches a test or evaluation month
    for t in train:
        reach = set(C.months_between(C.shift(t, -12), t))
        if reach & test_targets:
            refuse(f"training month {t} reaches a test month {sorted(reach & test_targets)[:3]}")
        if not C.complete(idx, t):
            refuse(f"training month {t} lacks an index value")
    assert max(train) < min(test_targets)
    for s in ("P", "A", "K", "E"):
        for t in sets[s]:
            if s != "A" and not C.complete(idx, t):
                refuse(f"{s} month {t} lacks an index value")
    # the future-year labels and W's other-year labels
    rng_f = random.Random("rv47-fict")
    fict = {t: rng_f.randrange(2031, 2040) for t in sorted(sets["P"] + sets["A"])}
    rng_w = random.Random("rv47-w")
    wyear = {}
    for t in sets["P"]:
        y, m = C.ym(t)
        v = C.yoy(idx, t)
        cands = [yy for yy in range(2000, 2023) if abs(yy - y) >= 3 and abs(C.yoy(idx, C.key(yy, m)) - v) >= 3]
        if not cands:
            refuse(f"W: no other year for {t}")
        wyear[t] = rng_w.choice(cands)
    # the benchmarks' seasonal fit, FROZEN (review 2, M4): fitted on the 1991-1998 prompts' one-month changes (rv45's files), the
    # design's benchmark, the same in both modes and known before the download; the fit on the drawn training prompts is reported
    # beside it in the manifest only. (A 1949-1998 fit makes the calendar means mostly the 50-year mean inflation, about 0.35 a month
    # against about 0.2 in 2000-2022, which handicaps the AR as a benchmark.)
    fit = C.fit_seasonal([C.window_rows(idx, t) for t in S.eligible(idx, S.FALLBACK)])
    fit_drawn = C.fit_seasonal([C.window_rows(idx, t) for t in train])
    # probe flags (rv45's greedy answers of the base models on set B; per model and "no main model exact")
    pr = json.load(open(rv45))["per_item"]
    probe = {t: {g: pr[g]["B"][t]["greedy_real"] == pr[g]["B"][t]["truth"] for g in PROBE_TAGS} for t in sets["P"]}
    # the training range, the real endings (for decoys)
    train_vals = [y for t in train for _, y, _ in C.window_rows(idx, t)] + [C.yoy(idx, t) for t in train]
    lo_tr, hi_tr = min(train_vals), max(train_vals)
    real_months = [k for k in sorted(idx) if C.yoy(idx, k) is not None]
    real_end = endings(idx, real_months)
    real_runs = {tuple(C.yoy(idx, C.shift(s, -j)) for j in range(12, 0, -1)) for s in real_months}
    # ---------------- items and prompts
    order = {}
    rng_o = random.Random("rv47-order")
    for s in ("P", "A", "K"):
        ms = sets[s][:]
        rng_o.shuffle(ms)
        order[s] = ms
    items, prompts = {}, {}
    rw_dev = {v: Counter() for v in TWIN_C}
    formula_dev = {v: 0.0 for v in TWIN_C}
    shapes = Counter()
    for s in ("P", "A", "K"):
        for t in sets[s]:
            real, _ = numbers(idx, t, "yp")
            it = {"id": f"{s}-{t}", "set": s, "month": t, "year": C.ym(t)[0], "cal": C.ym(t)[1], "vers": {},
                  "era": next((e for e, a, b in ERAS if a <= t <= b), None), "fict_year": fict.get(t), "w_year": wyear.get(t),
                  "gap_row": any(y is None or m is None for _, y, m in real["rows"])}
            vers = K_VERS if s == "K" else (VERS if s == "P" else tuple(v for v in VERS if v != "w"))
            for ver in vers:
                n, ix = numbers(idx, t, ver)
                if n["truth"] is None or n["last"] is None:
                    refuse(f"{s} {t} {ver}: no truth or no last month's value")
                text = C.prompt_text(n["rows"], t, label_year(t, ver, fict, wyear))
                b = C.benchmarks(n["rows"], t, fit)
                rec = {"truth": n["truth"], "last": n["last"], "bench": b, "rows": [[r[0], r[1], r[2]] for r in n["rows"]]}
                if ver in WIN_VERS and s in ("P", "A"):
                    w = C.window_of(n["last"])
                    if n["truth"] not in w:
                        refuse(f"{s} {t} {ver}: truth outside its window")
                    ws = [C.fmt(x) for x in w]
                    if "-0.0" in ws or len(set(ws)) != len(ws):
                        refuse(f"{s} {t} {ver}: window has -0.0 or a repeat")
                    rec["window_lo"] = w[0]
                    rec["truth_pos"] = w.index(n["truth"])
                else:
                    ws = None
                if ver in TWIN_C:
                    # recomputed independently from the transformed index; never the real value; the random walk moves with the truth
                    ix2 = C.twin_index(idx, t, TWIN_C[ver])
                    n2 = C.item_numbers(ix2, t)
                    if n2 != n:
                        refuse(f"{t} {ver}: twin not equal to its recomputation")
                    if n["truth"] == real["truth"] or any(a[1] == r[1] for a, r in zip(n["rows"], real["rows"]) if a[1] is not None):
                        refuse(f"{t} {ver}: a twin 12-month value equals the real one")
                    dev = abs((n["last"] - real["last"]) - (n["truth"] - real["truth"]))
                    rw_dev[ver][dev] += 1
                    cap = 1 if ver in ("sp1", "sm1") else 2
                    if dev > cap:
                        refuse(f"{t} {ver}: the twin's random walk is {dev / 10} from the shifted real forecast (cap {cap / 10})")
                    # an independent formula (review 2, minor 1): each twin 12-month value from the REAL index ratio and the analytic
                    # shift, (1 + y/100)(1 + c/100)^12 - 1, never through twin_index; within 0.2 of the twin's value (index rounding)
                    cf = (C.Decimal(1) + C.Decimal(TWIN_C[ver]) / 100) ** 12
                    for (s_, a_, _), (_, r_, _) in zip(n["rows"] + [(t, n["truth"], None)], real["rows"] + [(t, real["truth"], None)]):
                        if a_ is None:
                            continue
                        exact = (idx[s_] / idx[C.shift(s_, -12)]) * cf - 1
                        d_ = abs(float(C.Decimal(100) * exact) - a_ / 10)
                        formula_dev[ver] = max(formula_dev[ver], d_)
                        if d_ > 0.2:
                            refuse(f"{t} {ver}: the twin's 12-month value of {s_} is {d_:.3f} from the independent formula")
                    c10 = int(round(float(TWIN_C[ver]) * 10))
                    for a, r in zip(n["rows"], real["rows"]):
                        if a[2] is not None and r[2] is not None:
                            shapes[(ver, a[2] - r[2] - c10)] += 1
                    ending = tuple(y for _, y, _ in n["rows"][-3:])
                    rec["decoy"] = bool(ending in real_end and any(x != n["truth"] for x in real_end[ending]))
                    rec["matches_real_run"] = tuple(y for _, y, _ in n["rows"]) in real_runs
                    rec["real_value"] = real["truth"]
                    rec["mirror_value"] = 2 * n["truth"] - real["truth"]
                    rec["shift"] = n["truth"] - real["truth"]
                vals = [y for _, y, _ in n["rows"]] + [n["truth"]]
                rec["in_training_range"] = all(v is not None and lo_tr <= v <= hi_tr for v in vals)
                rec["negative_or_two_digit"] = any(v is not None and (v < 0 or v >= 100) for v in vals)
                it["vers"][ver] = rec
                prompts[(s, ver, t)] = {"id": f"{s}-{t}-{ver}", "item": t, "set": s, "ver": ver, "prompt": text, "window": ws}
            if s == "P":
                it["probe_exact"] = probe[t]
                it["probe_none"] = not any(probe[t].values())
                it["sign_safe"] = not any(it["vers"][v]["negative_or_two_digit"] for v in ("yp", "sp1", "sm1"))
                it["decoy_free"] = not (it["vers"]["sp1"]["decoy"] or it["vers"]["sm1"]["decoy"])
            items[it["id"]] = it
    # version checks: each version differs from its partner only in its own part
    for (s, ver, t), p in prompts.items():
        lines = p["prompt"].split("\n")
        if ver in HIDDEN:
            if YEAR_RE.search(p["prompt"]):
                refuse(f"{p['id']}: a hidden-year prompt holds a year")
            if lines[1] != C.label_line(t, None):
                refuse(f"{p['id']}: label line")
        if ver in ("ym", "f", "w") and (s, "yp", t) in prompts:
            base_lines = prompts[(s, "yp", t)]["prompt"].split("\n")
            if [i for i, (a, b) in enumerate(zip(lines, base_lines)) if a != b] != [1] or len(lines) != len(base_lines):
                refuse(f"{p['id']}: differs from yp beyond the label line")
        if ver in TWIN_C and (s, "ym", t) in prompts:
            ref = prompts[(s, "ym", t)]["prompt"].split("\n")
            diff = [i for i, (a, b) in enumerate(zip(lines, ref)) if a != b]
            if any(i < 3 or i == len(lines) - 1 for i in diff) or len(lines) != len(ref):
                refuse(f"{p['id']}: a twin differs from ym outside its number rows")
        if ver in ("yp", "f", "w"):  # the year as the prompt shows it, read back from the label line
            mm = re.fullmatch(r"Forecast month: ([A-Z][a-z]+) ([0-9]{4})", lines[1])
            if not mm or mm.group(1) != C.MONTHS[C.ym(t)[1] - 1]:
                refuse(f"{p['id']}: label line {lines[1]!r}")
            shown = int(mm.group(2))
            if ver == "yp" and shown != C.ym(t)[0]:
                refuse(f"{p['id']}: the shown year is not the month's")
            if ver == "f" and not (2031 <= shown <= 2039):
                refuse(f"{p['id']}: the future year {shown} is outside 2031-2039")
            if ver == "w":
                y, m = C.ym(t)
                if not (2000 <= shown <= 2022) or abs(shown - y) < 3 or abs(C.yoy(idx, C.key(shown, m)) - C.yoy(idx, t)) < 3:
                    refuse(f"{p['id']}: W rule broken (year {shown})")
    # training and evaluation rows
    train_rows, eval_rows = [], []
    for t in train:
        n = C.item_numbers(idx, t)
        for ver in ("yp", "ym"):
            train_rows.append({"prompt": C.prompt_text(n["rows"], t, C.ym(t)[0] if ver == "yp" else None),
                               "completion": C.completion_text(n["truth"]), "month": t, "ver": ver})
    for t in sets["E"]:
        n = C.item_numbers(idx, t)
        for ver in ("yp", "ym"):
            eval_rows.append({"prompt": C.prompt_text(n["rows"], t, C.ym(t)[0] if ver == "yp" else None),
                              "completion": C.completion_text(n["truth"]), "month": t, "ver": ver})
    if len({r["prompt"] for r in train_rows}) != len(train_rows):
        refuse("duplicate training prompts")
    for r in train_rows + eval_rows:
        if C.parse_answer(r["completion"])["value"] != C.yoy(idx, r["month"]):
            refuse(f"training answer {r['month']} does not parse back")
    # ---------------- write
    pr_dir = os.path.join(out, "prompts_rv47")
    os.makedirs(pr_dir)
    for s in ("P", "A", "K"):
        vers = K_VERS if s == "K" else (VERS if s == "P" else tuple(v for v in VERS if v != "w"))
        for ver in vers:
            with open(os.path.join(pr_dir, f"{s.lower()}_{ver}.jsonl"), "w", encoding="utf-8") as fh:
                for t in order[s]:
                    fh.write(json.dumps(prompts[(s, ver, t)]) + "\n")
    for name, rows in (("train_rv47.jsonl", train_rows), ("eval_rv47.jsonl", eval_rows)):
        with open(os.path.join(pr_dir, name), "w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps({"prompt": r["prompt"], "completion": r["completion"]}) + "\n")
    plan = make_plan(order)
    json.dump(plan, open(os.path.join(pr_dir, "plan_rv47.json"), "w"), indent=1)
    with open(os.path.join(pr_dir, "MD5SUMS"), "w") as fh:
        for f in sorted(os.listdir(pr_dir)):
            if f != "MD5SUMS":
                fh.write(f"{C.md5(os.path.join(pr_dir, f))}  {f}\n")
    with open(os.path.join(out, "items_rv47.jsonl"), "w", encoding="utf-8") as fh:
        for k in sorted(items):
            fh.write(json.dumps(items[k]) + "\n")
    man = manifest(idx, files, tm, train, sets, items, fit, rw_dev, shapes, lo_tr, hi_tr, train_rows, eval_rows, plan)
    man["twin_formula_max_dev"] = {v: round(x, 4) for v, x in formula_dev.items()}
    man["fit_drawn"] = {"phi": round(fit_drawn["phi"], 4), "n_months": fit_drawn["n_months"],
                        "mu": {str(k): round(v, 3) for k, v in fit_drawn["mu"].items()}}
    P_ = [items[f"P-{t}"] for t in sets["P"]]
    bd = {}
    for ver in ("yp", "sp1", "sm1"):
        rows_ = [(it["vers"][ver]["truth"], C.benchmarks([tuple(r) for r in it["vers"][ver]["rows"]], it["month"], fit_drawn)) for it in P_]
        bd[ver] = {b: {"hit_pct": round(100 * sum(x[b] == tr for tr, x in rows_) / len(rows_), 2),
                       "mae": round(sum(abs(x[b] - tr) for tr, x in rows_) / 10 / len(rows_), 4)} for b in ("be", "ar")}
    man["benchmarks_under_drawn_fit_reported_only"] = bd
    man["prompts_MD5SUMS_md5"] = C.md5(os.path.join(pr_dir, "MD5SUMS"))
    man["items_md5"] = C.md5(os.path.join(out, "items_rv47.jsonl"))
    man["builder_md5"] = C.md5(os.path.abspath(__file__))
    man["library_md5"] = C.md5(os.path.join(HERE, "cpi_rv47.py"))
    man["sampler_md5"] = C.md5(os.path.join(HERE, "sample_train_rv47.py"))
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    return man


def make_plan(order):
    """The stages' prompt lists. Answers: greedy, fixed batches of 16 in each file's order. Windows: the cached scorer. The pilot's
    scorer check: the first 2 P months in the four windowed versions (8 prompts), full rows against the cached scorer."""
    def ids(s, ver, n=None):
        ms = order[s] if n is None else order[s][:n]
        return [f"{s}-{t}-{ver}" for t in ms]
    plan = {"batch": BATCH, "max_new_tokens": 8, "stages": {}}
    pilot = {"answers": {}, "windows": {}, "scorer_check": [], "seed": 42, "train": True}
    for s in ("P", "A"):
        for ver in RUN_VERS:
            pilot["answers"][f"{s.lower()}_{ver}"] = ids(s, ver, PILOT_N)
        for ver in WIN_VERS:
            pilot["windows"][f"{s.lower()}_{ver}"] = ids(s, ver, PILOT_N)
    for ver in K_VERS:
        pilot["answers"][f"k_{ver}"] = ids("K", ver)
    pilot["scorer_check"] = [f"P-{t}-{ver}" for t in order["P"][:2] for ver in WIN_VERS]
    plan["stages"]["pilot"] = pilot
    for st, seed, train, with_k in (("b1", 42, False, False), ("b2", 43, True, True), ("b3", 44, True, True)):
        x = {"answers": {}, "windows": {}, "scorer_check": [], "seed": seed, "train": train}
        for s in ("P", "A"):
            for ver in RUN_VERS:
                x["answers"][f"{s.lower()}_{ver}"] = ids(s, ver)
            for ver in WIN_VERS:
                x["windows"][f"{s.lower()}_{ver}"] = ids(s, ver)
        if with_k:
            for ver in K_VERS:
                x["answers"][f"k_{ver}"] = ids("K", ver)
        plan["stages"][st] = x
    for st, x in plan["stages"].items():
        x["n_answers"] = sum(len(v) for v in x["answers"].values())
        x["n_windows"] = sum(len(v) for v in x["windows"].values())
    return plan


def manifest(idx, files, tm, train, sets, items, fit, rw_dev, shapes, lo_tr, hi_tr, train_rows, eval_rows, plan):
    P = [items[f"P-{t}"] for t in sets["P"]]
    man = {"raw_files_md5": files, "training": {"mode": tm["mode"], "window": tm["window"], "n_months": len(train),
                                                 "summary": tm["summary"], "range": [C.fmt(lo_tr), C.fmt(hi_tr)]},
           "fit": {"phi": round(fit["phi"], 4), "n_months": fit["n_months"], "n_pairs": fit["n_pairs"],
                   "mu": {str(k): round(v, 3) for k, v in fit["mu"].items()}},
           "sets": {s: {"n": len(sets[s]), "first": sets[s][0], "last": sets[s][-1]} for s in sets},
           "rows": {"train": len(train_rows), "eval": len(eval_rows)},
           "plan": {st: {"n_answers": x["n_answers"], "n_windows": x["n_windows"]} for st, x in plan["stages"].items()},
           "missing_index": sorted(k for k, v in idx.items() if v is None)}
    tw = {}
    for ver in ("yp", "ym") + tuple(TWIN_C) + ("f",):
        h = {b: sum(it["vers"][ver]["bench"][b] == it["vers"][ver]["truth"] for it in P) for b in ("rw", "be", "ar")}
        e = {b: round(sum(abs(it["vers"][ver]["bench"][b] - it["vers"][ver]["truth"]) for it in P) / 10 / len(P), 4) for b in ("rw", "be", "ar")}
        tw[ver] = {"bench_hits_pct": {b: round(100 * h[b] / len(P), 2) for b in h}, "bench_mae": e,
                   "in_training_range": sum(it["vers"][ver]["in_training_range"] for it in P),
                   "negative_or_two_digit_prompts": sum(it["vers"][ver]["negative_or_two_digit"] for it in P),
                   "negative_targets": sum(it["vers"][ver]["truth"] < 0 for it in P)}
        if ver in TWIN_C:
            tw[ver].update({"decoys": sum(it["vers"][ver]["decoy"] for it in P),
                            "matches_a_real_12_run": sum(it["vers"][ver]["matches_real_run"] for it in P),
                            "truth_shift_counts": dict(sorted(Counter(C.fmt(it["vers"][ver]["shift"]) for it in P).items())),
                            "rw_dev_from_shifted_counts": {C.fmt(k): v for k, v in sorted(rw_dev[ver].items())}})
    man["P_versions"] = tw
    # review 2, M3: the twin's construction alone moves memory-free rules; TI = hit(yp) - level, LL = hit(ym) - level (hits, points)
    rules = {}
    for b in ("rw", "be", "ar"):
        h = {v: 100 * sum(it["vers"][v]["bench"][b] == it["vers"][v]["truth"] for it in P) / len(P) for v in ("yp", "ym", "sp1", "sm1", "sp2", "sm2")}
        s1 = (h["sp1"] + h["sm1"]) / 2
        e = (4 * s1 - (h["sp2"] + h["sm2"]) / 2) / 3
        rules[b] = {"TI_vs_S1": round(h["yp"] - s1, 2), "LL_vs_S1": round(h["ym"] - s1, 2), "TI_vs_E": round(h["yp"] - e, 2),
                    "LL_vs_E": round(h["ym"] - e, 2)}
    man["memory_free_rules_TI_LL_hits"] = rules
    man["P_flags"] = {"sign_safe": sum(it["sign_safe"] for it in P), "decoy_free": sum(it["decoy_free"] for it in P),
                      "probe_none": sum(it["probe_none"] for it in P),
                      "probe_none_2000_08": sum(it["probe_none"] and it["month"] < "2009-01" for it in P),
                      "probe_exact_by_model": {g: sum(it["probe_exact"][g] for it in P) for g in PROBE_TAGS},
                      "eras": dict(Counter(it["era"] for it in P))}
    A = [items[f"A-{t}"] for t in sets["A"]]
    man["A_flags"] = {"n": len(A), "gap_row": sum(it["gap_row"] for it in A)}
    man["twin_one_month_shape"] = {f"{v} step {d / 10:+.1f}": n for (v, d), n in sorted(shapes.items())}
    man["largest_move_P"] = C.fmt(max(abs(it["vers"]["yp"]["truth"] - it["vers"]["yp"]["last"]) for it in P))
    return man


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-months", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--extra")
    ap.add_argument("--rv45", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    try:
        man = build(a.train_months, a.base, a.extra, a.rv45, a.out)
    except (Refused, S.Refused) as e:
        print(f"REFUSED: {e}")
        return 3
    print(json.dumps({k: man[k] for k in ("training", "sets", "rows", "plan", "P_flags", "A_flags")}, indent=None))
    print(json.dumps(man["P_versions"]))
    print("MD5SUMS", man["prompts_MD5SUMS_md5"], "items", man["items_md5"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
