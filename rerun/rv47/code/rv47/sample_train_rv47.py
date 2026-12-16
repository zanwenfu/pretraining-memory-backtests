"""Round rv47 (notes/predictions_rv47_cpi_forecaster.md, "Training months"): draw the 96 training months. Laptop, no network, no model.
Deterministic: every draw comes from a named seed. Review blocking 1 (notes/review_design_cpi_dec13.md, B1).

    python3 -I -B sample_train_rv47.py draw --extra DIR --base DIR --out FILE.json
        the registered window, January 1949 to December 1998, from the extra BLS files (DIR, 1947-1988, placed by the coordinator after
        the owner's OK) and rv45's BLS files (--base, rerun/rv45/data/bls_raw)
    python3 -I -B sample_train_rv47.py fallback --base DIR --out FILE.json
        the fallback if the owner declines the download: every month of January 1991 to December 1998 (96 months; the design's
        original window), from rv45's files only
    python3 -I -B sample_train_rv47.py self-test --base DIR --scratch DIR
        the rules on rv45's real 1989-1998 file (as an "extra" folder for a 1991-1998 window) and on a synthetic stand-in of 1947-1988
        written into --scratch, with every refusal broken on purpose

What a training month needs: the prompt shows months t-12 .. t-1, each with its 12-month change (index t-24 .. t-1) and one-month
change, and the answer is month t's 12-month change, so month t needs every published index value from t-24 to t. January 1949 thus
needs January 1947. The sampler refuses (exit 3) unless every index value from (window start - 24 months) to the window's end is
published.

Refusals (exit 3, nothing written):
  - the extra folder is missing, holds no cpi_*.json, or has no README.txt;
  - a cpi_*.json whose md5 is not recorded in README.txt as a line "<md5>  <file name>", or is recorded with another md5; a recorded
    file that is missing;
  - rv45's base files differ from the md5s recorded in rerun/rv45/data/bls_raw/README.txt;
  - two files that disagree on a month (load_bls_files), a failed request or another series;
  - a month the window needs that is missing or not published.

The draw (registered; review B1: "stratified by decade and level band"):
  - five decades of 120 months: 1949-1958, 1959-1968, 1969-1978, 1979-1988, 1989-1998; quotas 20, 19, 19, 19, 19 (96; the extra month
    goes to the first decade, which holds the deflation of 1949 and 1955);
  - five level bands of the month's own 12-month change: below 1.0 (deflation included), 1.0-2.9, 3.0-5.9, 6.0-9.9, 10.0 and above;
  - inside a decade the quota is shared as equally as possible over the bands that hold any month: one month at a time to each band
    with months left, in band order, until the quota is used (so a rare band gets its full share before a common one gets more);
  - inside a (decade, band) cell the months are drawn without replacement by random.Random("rv47-train-<decade>-<band>").sample over
    the cell's months in calendar order.
Output: the 96 months in calendar order, the cell table, the population table, the inputs' md5s, this file's md5.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from decimal import Decimal

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpi_rv47 as C  # noqa: E402

WINDOW = ("1949-01", "1998-12")
FALLBACK = ("1991-01", "1998-12")
DECADES = [("1949-01", "1958-12"), ("1959-01", "1968-12"), ("1969-01", "1978-12"), ("1979-01", "1988-12"), ("1989-01", "1998-12")]
QUOTAS = [20, 19, 19, 19, 19]
BANDS = [(-10 ** 6, 9, "below 1.0"), (10, 29, "1.0-2.9"), (30, 59, "3.0-5.9"), (60, 99, "6.0-9.9"), (100, 10 ** 6, "10.0 and above")]
N_TRAIN = 96
BASE_MD5 = {"cpi_1989_1998.json": "95c91507100e2a8b4321ad7387e7ac2e", "cpi_1999_2008.json": "21370535f468b71b981db7dda25e94e3",
            "cpi_2009_2018.json": "e132ab8fafae3c0b3a477db9215244eb", "cpi_2019_2026.json": "145d2c2a2bad9acf752b966ddd1dbdaf"}


class Refused(Exception):
    pass


def refuse(msg):
    raise Refused(msg)


def recorded_md5(folder):
    """README.txt lines '<32 hex>  <file name>' -> {name: md5}."""
    p = os.path.join(folder, "README.txt")
    if not os.path.exists(p):
        refuse(f"no README.txt with the recorded md5s in {folder}")
    rec = {}
    for line in open(p, encoding="utf-8"):
        w = line.split()
        if len(w) == 2 and len(w[0]) == 32 and all(ch in "0123456789abcdef" for ch in w[0]) and w[1].endswith(".json"):
            rec[w[1]] = w[0]
    return rec


def check_extra(folder):
    if not os.path.isdir(folder):
        refuse(f"the extra BLS folder {folder} is missing (the download waits on the owner's OK)")
    files = sorted(f for f in os.listdir(folder) if f.startswith("cpi_") and f.endswith(".json"))
    if not files:
        refuse(f"no cpi_*.json in {folder} (the download waits on the owner's OK)")
    rec = recorded_md5(folder)
    for f in files:
        if f not in rec:
            refuse(f"{f}: its md5 is not recorded in {folder}/README.txt")
        got = C.md5(os.path.join(folder, f))
        if got != rec[f]:
            refuse(f"{f}: md5 {got}, recorded {rec[f]}")
    for f in rec:
        if f not in files:
            refuse(f"{f} is recorded in README.txt but missing")
    return [os.path.join(folder, f) for f in files]


def check_base(folder, want=BASE_MD5):
    paths = []
    for f, m in sorted(want.items()):
        p = os.path.join(folder, f)
        if not os.path.exists(p):
            refuse(f"rv45's file {p} is missing")
        if C.md5(p) != m:
            refuse(f"rv45's file {f}: md5 {C.md5(p)}, recorded {m}")
        paths.append(p)
    return paths


def band_of(v):
    for lo, hi, name in BANDS:
        if lo <= v <= hi:
            return name
    raise ValueError(v)


def eligible(idx, window):
    a, b = window
    need = C.months_between(C.shift(a, -24), b)
    missing = [k for k in need if idx.get(k) is None]
    if missing:
        refuse(f"{len(missing)} index values the window {a}..{b} needs are missing or not published (first {missing[:3]}, last "
               f"{missing[-3:]}); a window from {a} needs index values from {C.shift(a, -24)}")
    return C.months_between(a, b)


def allocate(quota, sizes):
    """Equal shares, capped at each band's size, one at a time in band order."""
    got = [0] * len(sizes)
    left = quota
    while left > 0:
        moved = False
        for i, n in enumerate(sizes):
            if left > 0 and got[i] < n:
                got[i] += 1
                left -= 1
                moved = True
        if not moved:
            refuse(f"the decade holds fewer than {quota} months")
    return got


def draw(idx, window=WINDOW, decades=DECADES, quotas=QUOTAS):
    months = eligible(idx, window)
    v = {t: C.yoy(idx, t) for t in months}
    chosen, cells, pop = [], [], []
    for (a, b), q in zip(decades, quotas):
        dm = [t for t in months if a <= t <= b]
        by = {name: [t for t in dm if band_of(v[t]) == name] for _, _, name in BANDS}
        sizes = [len(by[name]) for _, _, name in BANDS]
        got = allocate(q, sizes)
        for (_, _, name), k in zip(BANDS, got):
            pick = sorted(random.Random(f"rv47-train-{a[:4]}-{name}").sample(by[name], k)) if k else []
            chosen += pick
            cells.append({"decade": f"{a[:4]}-{b[:4]}", "band": name, "population": len(by[name]), "drawn": k, "months": pick})
        pop.append({"decade": f"{a[:4]}-{b[:4]}", "bands": dict(zip([n for _, _, n in BANDS], sizes))})
    chosen = sorted(chosen)
    if len(chosen) != sum(quotas) or len(set(chosen)) != len(chosen):
        refuse("the draw did not give distinct months of the full quota")
    return chosen, cells, pop


def summary(idx, months):
    v = [C.yoy(idx, t) for t in months]
    rows = [C.window_rows(idx, t) for t in months]
    allv = [y for r in rows for _, y, _ in r] + v
    moves = [abs(C.yoy(idx, t) - C.yoy(idx, C.shift(t, -1))) for t in months]
    return {"n": len(months), "first": months[0], "last": months[-1], "target_min": C.fmt(min(v)), "target_max": C.fmt(max(v)),
            "all_values_min": C.fmt(min(allv)), "all_values_max": C.fmt(max(allv)),
            "negative_targets": sum(x < 0 for x in v), "two_digit_targets": sum(x >= 100 for x in v),
            "repeat_last_month": sum(m == 0 for m in moves), "move_ge_0.5": sum(m >= 5 for m in moves), "largest_move": C.fmt(max(moves)),
            "bands": {name: sum(band_of(x) == name for x in v) for _, _, name in BANDS}}


def write(out, payload):
    if os.path.exists(out):
        refuse(f"{out} exists")
    with open(out, "w") as fh:
        json.dump(payload, fh, indent=1)


def run_draw(extra, base, out, window=WINDOW):
    paths = check_extra(extra) + check_base(base)
    idx, files = C.load_bls_files(paths)
    chosen, cells, pop = draw(idx, window)
    payload = {"mode": "draw", "window": list(window), "months": chosen, "cells": cells, "population": pop,
               "summary": summary(idx, chosen), "inputs_md5": files, "sampler_md5": C.md5(os.path.abspath(__file__)),
               "library_md5": C.md5(os.path.join(HERE, "cpi_rv47.py"))}
    write(out, payload)
    return payload


def run_fallback(base, out):
    idx, files = C.load_bls_files(check_base(base))
    months = eligible(idx, FALLBACK)
    payload = {"mode": "fallback", "window": list(FALLBACK), "months": months, "cells": None, "population": None,
               "summary": summary(idx, months), "inputs_md5": files, "sampler_md5": C.md5(os.path.abspath(__file__)),
               "library_md5": C.md5(os.path.join(HERE, "cpi_rv47.py"))}
    write(out, payload)
    return payload


# ---------------------------------------------------------------- the synthetic stand-in (tests only; never used for the round)
def standin_files(folder, start="1947-01", end="1988-12", seed="rv47-standin", per_file=10, last_index="120.5"):
    """BLS-format files of a made-up index path that ends at last_index in end's month (rv45's December 1988 neighbour), with
    deflation (1949, 1955) and double-digit stretches (1974-75, 1979-81) like the real record, and a README.txt with md5 lines."""
    os.makedirs(folder, exist_ok=True)
    rng = random.Random(seed)
    ks = C.months_between(start, end)

    def target(k):  # a rough annual inflation path (percent)
        y = C.ym(k)[0] + (C.ym(k)[1] - 1) / 12
        if y < 1948.5:
            return 8.0
        if y < 1950.3:
            return -2.0
        if 1954.5 < y < 1955.6:
            return -0.5
        if 1973.8 < y < 1975.5:
            return 11.0
        if 1979.0 < y < 1981.6:
            return 12.5
        if 1966 < y < 1982:
            return 6.0
        return 2.2
    m = [(target(k) / 12 + rng.gauss(0, 0.25)) for k in ks]
    vals, x = [], Decimal(last_index)
    for mm in reversed(m):  # backwards from the last month
        vals.append(x)
        x = x / (Decimal(1) + Decimal(repr(mm)) / 100)
    vals = list(reversed(vals))
    data = {k: C.round_index(v, k) for k, v in zip(ks, vals)}
    years = sorted({C.ym(k)[0] for k in ks})
    names = []
    for i in range(0, len(years), per_file):
        ys = years[i:i + per_file]
        rows = [{"year": str(C.ym(k)[0]), "period": f"M{C.ym(k)[1]:02d}", "periodName": C.MONTHS[C.ym(k)[1] - 1], "value": str(data[k]),
                 "footnotes": [{}]} for k in reversed(ks) if ys[0] <= C.ym(k)[0] <= ys[-1]]
        name = f"cpi_{ys[0]}_{ys[-1]}.json"
        json.dump({"status": "REQUEST_SUCCEEDED", "responseTime": 1, "message": [],
                   "Results": {"series": [{"seriesID": C.SERIES, "data": rows}]}}, open(os.path.join(folder, name), "w"))
        names.append(name)
    with open(os.path.join(folder, "README.txt"), "w") as fh:
        fh.write("SYNTHETIC STAND-IN for the sampler's self-test; never used for the round.\nmd5:\n")
        for n in names:
            fh.write(f"  {C.md5(os.path.join(folder, n))}  {n}\n")
    return names


def self_test(base, scratch):
    if os.path.exists(scratch):
        shutil.rmtree(scratch)
    os.makedirs(scratch)
    results = []

    def expect_refusal(name, fn, needle):
        try:
            fn()
        except Refused as e:
            assert needle in str(e), (name, str(e))
            results.append(f"PASS refused: {name} ({str(e)[:90]})")
            return
        raise AssertionError(f"not refused: {name}")
    # 1. rv45's real 1989-1998 file as the "extra" folder, a 1991-1998 window: every month eligible, the full draw rule on it
    real_extra = os.path.join(scratch, "real_1989_1998")
    os.makedirs(real_extra)
    shutil.copy(os.path.join(base, "cpi_1989_1998.json"), real_extra)
    with open(os.path.join(real_extra, "README.txt"), "w") as fh:
        fh.write(f"  {BASE_MD5['cpi_1989_1998.json']}  cpi_1989_1998.json\n")
    paths = check_extra(real_extra)
    idx, _ = C.load_bls_files(paths)
    ok = eligible(idx, ("1991-01", "1998-12"))
    assert len(ok) == 96, len(ok)
    expect_refusal("a 1990 month needs 1988 (not in the 1989-1998 file)", lambda: eligible(idx, ("1990-12", "1998-12")), "1988-12")
    two = [("1991-01", "1994-12"), ("1995-01", "1998-12")]
    ch, cells, _ = draw(idx, ("1991-01", "1998-12"), two, [12, 12])
    ch2, _, _ = draw(idx, ("1991-01", "1998-12"), two, [12, 12])
    assert ch == ch2 and len(ch) == 24 and len(set(ch)) == 24 and all("1991-01" <= t <= "1998-12" for t in ch)
    for c in cells:  # equal shares capped at band size
        assert c["drawn"] <= c["population"]
    results.append(f"PASS real 1989-1998 file: 96 eligible months of 1991-1998; a two-block draw of 24 is deterministic; cells "
                   f"{[(c['decade'], c['band'], c['population'], c['drawn']) for c in cells if c['population']]}")
    # the fallback on the real files
    fb = run_fallback(base, os.path.join(scratch, "fallback.json"))
    assert fb["months"][0] == "1991-01" and fb["months"][-1] == "1998-12" and len(fb["months"]) == 96
    results.append(f"PASS fallback: 96 months 1991-01..1998-12; summary {fb['summary']}")
    # 2. the synthetic stand-in of 1947-1988
    syn = os.path.join(scratch, "synthetic")
    standin_files(syn)
    p = run_draw(syn, base, os.path.join(scratch, "draw_synthetic.json"))
    assert len(p["months"]) == N_TRAIN and len(set(p["months"])) == N_TRAIN
    assert p["months"][0] >= "1949-01" and p["months"][-1] <= "1998-12"
    per_dec = [sum(c["drawn"] for c in p["cells"] if c["decade"] == f"{a[:4]}-{b[:4]}") for a, b in DECADES]
    assert per_dec == QUOTAS, per_dec
    s = p["summary"]
    assert s["negative_targets"] > 0 and s["two_digit_targets"] > 0, s
    again = run_draw(syn, base, os.path.join(scratch, "draw_synthetic_again.json"))
    assert again["months"] == p["months"]
    results.append(f"PASS synthetic 1947-1988 stand-in: 96 distinct months, decade quotas {per_dec}, repeatable; negative targets "
                   f"{s['negative_targets']}, two-digit {s['two_digit_targets']}, bands {s['bands']}")
    # every month's needs (index t-24 .. t) are present, so no training month reaches past December 1998 (its lag window ends at t-1)
    assert all(C.complete(C.load_bls_files(check_extra(syn) + check_base(base))[0], t) for t in p["months"])
    # 3. refusals, each broken on purpose (copies; the stand-in itself is never changed)
    def broken(name, mutate):
        d = os.path.join(scratch, "broken_" + name)
        shutil.copytree(syn, d)
        mutate(d)
        return d
    expect_refusal("missing folder", lambda: run_draw(os.path.join(scratch, "nope"), base, os.path.join(scratch, "x1.json")), "missing")
    empty = os.path.join(scratch, "empty")
    os.makedirs(empty)
    expect_refusal("no files", lambda: run_draw(empty, base, os.path.join(scratch, "x2.json")), "no cpi_")
    d = broken("noreadme", lambda d: os.remove(os.path.join(d, "README.txt")))
    expect_refusal("no README.txt", lambda: run_draw(d, base, os.path.join(scratch, "x3.json")), "README")

    def unrecord(d):
        lines = open(os.path.join(d, "README.txt")).read().splitlines()
        open(os.path.join(d, "README.txt"), "w").write("\n".join(x for x in lines if "cpi_1967_1976" not in x) + "\n")
    d = broken("unrecorded", unrecord)
    expect_refusal("an md5 not recorded", lambda: run_draw(d, base, os.path.join(scratch, "x4.json")), "not recorded")

    def tamper(d):
        f = os.path.join(d, "cpi_1957_1966.json")
        j = json.load(open(f))
        j["Results"]["series"][0]["data"][5]["value"] = "29.9"
        json.dump(j, open(f, "w"))
    d = broken("tampered", tamper)
    expect_refusal("a file changed after its md5 was recorded", lambda: run_draw(d, base, os.path.join(scratch, "x5.json")), "recorded")

    def drop_file(d):
        os.remove(os.path.join(d, "cpi_1947_1956.json"))
    d = broken("recorded_missing", drop_file)
    expect_refusal("a recorded file missing", lambda: run_draw(d, base, os.path.join(scratch, "x6.json")), "missing")

    def gap(d):  # a month published as "-" (as October 2025), md5 re-recorded: the window needs it
        f = os.path.join(d, "cpi_1977_1986.json")
        j = json.load(open(f))
        j["Results"]["series"][0]["data"][40]["value"] = "-"
        json.dump(j, open(f, "w"))
        lines = [x for x in open(os.path.join(d, "README.txt")).read().splitlines() if "cpi_1977_1986" not in x]
        lines.append(f"  {C.md5(f)}  cpi_1977_1986.json")
        open(os.path.join(d, "README.txt"), "w").write("\n".join(lines) + "\n")
    d = broken("gap", gap)
    expect_refusal("a month not published inside the window", lambda: run_draw(d, base, os.path.join(scratch, "x7.json")), "not published")

    def late_start(d):  # a download that starts in 1948: January 1949 needs January 1947
        f = os.path.join(d, "cpi_1947_1956.json")
        j = json.load(open(f))
        j["Results"]["series"][0]["data"] = [r for r in j["Results"]["series"][0]["data"] if r["year"] != "1947"]
        json.dump(j, open(f, "w"))
        lines = [x for x in open(os.path.join(d, "README.txt")).read().splitlines() if "cpi_1947_1956" not in x]
        lines.append(f"  {C.md5(f)}  cpi_1947_1956.json")
        open(os.path.join(d, "README.txt"), "w").write("\n".join(lines) + "\n")
    d = broken("start1948", late_start)
    expect_refusal("a download from 1948 (January 1949 needs January 1947)", lambda: run_draw(d, base, os.path.join(scratch, "x8.json")), "1947-01")

    def disagree(d):  # an extra file overlapping rv45's 1989 values with another value
        f = os.path.join(d, "cpi_1987_1988.json")
        j = json.load(open(f))
        j["Results"]["series"][0]["data"].insert(0, {"year": "1989", "period": "M01", "periodName": "January", "value": "121.2", "footnotes": [{}]})
        json.dump(j, open(f, "w"))
        lines = [x for x in open(os.path.join(d, "README.txt")).read().splitlines() if "cpi_1987_1988" not in x]
        lines.append(f"  {C.md5(f)}  cpi_1987_1988.json")
        open(os.path.join(d, "README.txt"), "w").write("\n".join(lines) + "\n")
    d = broken("disagree", disagree)
    try:
        run_draw(d, base, os.path.join(scratch, "x9.json"))
        raise AssertionError("not refused: an overlap that disagrees with rv45's file")
    except SystemExit as e:
        assert "disagree" in str(e)
        results.append(f"PASS refused: an overlap that disagrees with rv45's 1989 value ({str(e)[:80]})")
    bad_base = os.path.join(scratch, "bad_base")
    shutil.copytree(base, bad_base)
    with open(os.path.join(bad_base, "cpi_2019_2026.json"), "a") as fh:
        fh.write(" ")
    expect_refusal("rv45's base file changed", lambda: run_draw(syn, bad_base, os.path.join(scratch, "x10.json")), "rv45's file")
    expect_refusal("an existing output", lambda: run_draw(syn, base, os.path.join(scratch, "draw_synthetic.json")), "exists")
    for r in results:
        print(r)
    print(f"SAMPLER SELF-TEST PASSES ({len(results)} checks)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["draw", "fallback", "self-test"])
    ap.add_argument("--extra")
    ap.add_argument("--base", required=True)
    ap.add_argument("--out")
    ap.add_argument("--scratch")
    a = ap.parse_args()
    try:
        if a.cmd == "draw":
            p = run_draw(a.extra, a.base, a.out)
        elif a.cmd == "fallback":
            p = run_fallback(a.base, a.out)
        else:
            self_test(a.base, a.scratch)
            return 0
    except Refused as e:
        print(f"REFUSED: {e}")
        return 3
    print(json.dumps({k: p[k] for k in ("mode", "window", "summary")}))
    print(f"wrote {a.out}: {len(p['months'])} months")
    return 0


if __name__ == "__main__":
    sys.exit(main())
