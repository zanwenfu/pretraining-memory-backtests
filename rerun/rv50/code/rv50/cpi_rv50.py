"""Round rv50 (notes/predictions_rv50_cpi_skill.md): the shared, model-free pieces. Pure Python (Decimal arithmetic), no network.
Used by the sampler, the data builder, the stand-in, the readers and the analysis, so every script computes a value the same way.

A copy of rv47's library (rerun/rv47/code/rv47/cpi_rv47.py, md5 1c42a545694806a0f8f70ff99b7d5a7d) with these changes only (rv50):
  1. The seasonal line (the design notes/design_rv50_cpi_skill_dec14.md, change 3): fit_line and seasonal_line, a seasonal AR(1) on the
     one-month changes measured from the prompt's own 12-month mean, fitted once on the 1991-1998 prompts and frozen; it uses only the
     prompt's numbers, so every version (twins included) gets it from its own numbers, and it moves with a twin's truth (to within
     0.2 in every test month; the builder refuses otherwise).
  2. prompt_text takes the line (required) and writes it as one line before the question:
     "A simple seasonal forecast from the numbers above: 2.7" ("not published" when a needed value is missing).
  3. The window helper (window_of) is gone with the window measures (dropped in every rv47 model; not run in rv50).

The series: CPI-U, U.S. city average, all items, not seasonally adjusted (BLS series CUUR0000SA0), monthly index values as BLS
publishes them (one decimal before 2007, three decimals from January 2007). Percent changes are computed from the published index
values and rounded half up to one decimal, as BLS computes them (rv45's rule): yoy(t) = round(100 x (I_t / I_(t-12) - 1), 1),
mom(t) = round(100 x (I_t / I_(t-1) - 1), 1). Values are kept as integers in tenths of a point; "-0.0" is never written.

The twin (review B2, M6): for an item month t and a steady extra trend c (percent per month), the twin index is
I'_s = I_s x (1 + c/100)^(s - (t - 24)) for s = t-24 .. t (factor 1 at t-24, the first index value the prompt needs), rounded half up
to the published precision of month s; every twin value is recomputed from the rounded twin index by the same rule. Each one-month
change moves by about c and each 12-month change by about 12c points.

Benchmarks (memory-free, from the prompt's numbers only): the random walk (last month's 12-month change); the seasonal base-effect rule
(the coming month's one-month change = that calendar month's mean one-month change in the training prompts); the seasonal AR(1) (the
same plus phi x last month's deviation from its own calendar mean). Both seasonal rules turn the predicted one-month change m into a
12-month change by the base effect: (1 + y_(t-1)) (1 + m) / (1 + mom_(t-12)) - 1, rounded half up to one decimal.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
from decimal import ROUND_HALF_UP, Decimal, getcontext

getcontext().prec = 60
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
SERIES = "CUUR0000SA0"
THREE_DECIMALS_FROM = "2007-01"
NOT_PUBLISHED = "not published"


# ---------------------------------------------------------------- months
def key(y, m):
    return f"{y}-{m:02d}"


def ym(k):
    return int(k[:4]), int(k[5:7])


def shift(k, d):
    y, m = ym(k)
    n = y * 12 + (m - 1) + d
    return key(n // 12, n % 12 + 1)


def mnum(k):
    y, m = ym(k)
    return y * 12 + (m - 1)


def months_between(a, b):
    """Every month key from a to b, both included."""
    out, k = [], a
    while k <= b:
        out.append(k)
        k = shift(k, 1)
    return out


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


# ---------------------------------------------------------------- the published index
def load_bls_files(paths):
    """{month: Decimal index or None (published as '-')}, {file name: md5}. Refuses a failed request, another series, an annual
    average row is skipped (M13), and two files that disagree on a month."""
    idx, files = {}, {}
    for f in paths:
        files[os.path.basename(f)] = md5(f)
        d = json.load(open(f))
        if d.get("status") != "REQUEST_SUCCEEDED":
            raise SystemExit(f"REFUSED: {f}: status {d.get('status')}")
        s = d["Results"]["series"]
        if len(s) != 1 or s[0]["seriesID"] != SERIES:
            raise SystemExit(f"REFUSED: {f}: not the single series {SERIES}")
        for r in s[0]["data"]:
            if not (r["period"].startswith("M") and r["period"] != "M13"):
                continue
            k = key(int(r["year"]), int(r["period"][1:]))
            v = None if r["value"].strip() in ("-", "") else Decimal(r["value"].strip())
            if k in idx and idx[k] != v:
                raise SystemExit(f"REFUSED: two files disagree on {k}: {idx[k]} and {v}")
            idx[k] = v
    return idx, files


def load_dir(d):
    return load_bls_files(sorted(glob.glob(os.path.join(d, "cpi_*.json"))))


def q1(x):
    """Round half up to one decimal; return tenths as int."""
    return int((x.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)) * 10)


def pct(a, b):
    """round(100 x (a / b - 1), 1) in tenths, or None."""
    if a is None or b is None:
        return None
    return q1(Decimal(100) * (a / b - 1))


def yoy(idx, k):
    return pct(idx.get(k), idx.get(shift(k, -12)))


def mom(idx, k):
    return pct(idx.get(k), idx.get(shift(k, -1)))


def fmt(t):
    """tenths -> 'x.y'; never '-0.0'; None -> 'not published'."""
    if t is None:
        return NOT_PUBLISHED
    s = "-" if t < 0 else ""
    return f"{s}{abs(t) // 10}.{abs(t) % 10}"


def published_places(k):
    return 3 if k >= THREE_DECIMALS_FROM else 1


def round_index(x, k):
    q = Decimal(1).scaleb(-published_places(k))
    return x.quantize(q, rounding=ROUND_HALF_UP)


# ---------------------------------------------------------------- the twin
def twin_index(idx, t, c):
    """The twin's index for months t-24 .. t (c: Decimal, percent per month). A missing month stays missing."""
    c = Decimal(c)
    f = Decimal(1) + c / Decimal(100)
    base = shift(t, -24)
    out = {}
    for n, s in enumerate(months_between(base, t)):
        v = idx.get(s)
        out[s] = None if v is None else round_index(v * (f ** n), s)
    return out


# ---------------------------------------------------------------- one item's numbers
def window_rows(idx, t):
    """The 12 rows of item t (months t-12 .. t-1, oldest first): (month, yoy tenths or None, mom tenths or None)."""
    return [(s, yoy(idx, s), mom(idx, s)) for s in months_between(shift(t, -12), shift(t, -1))]


def item_numbers(idx, t):
    rows = window_rows(idx, t)
    return {"rows": rows, "truth": yoy(idx, t), "last": rows[-1][1], "truth_mom": mom(idx, t)}


def complete(idx, t):
    """Every value the prompt and the truth need is published (index t-24 .. t present)."""
    return all(idx.get(s) is not None for s in months_between(shift(t, -24), t))


# ---------------------------------------------------------------- the prompt (plain text, no chat template)
HEADER = ("US consumer price index for all urban consumers (CPI-U), all items, U.S. city average, not seasonally adjusted, "
          "as published by the Bureau of Labor Statistics.")
TABLE = ("The last 12 published months, oldest first. Columns: month | change from a year earlier, % | change from the previous "
         "month, %, not seasonally adjusted.")
ASK = "Forecast, change from a year earlier, %, one decimal:"


def label_line(t, ver_year):
    """ver_year: an int year (shown), or None (hidden)."""
    name = MONTHS[ym(t)[1] - 1]
    return f"Forecast month: {name} {ver_year}" if ver_year is not None else f"Forecast month: {name}, year hidden"


LINE = "A simple seasonal forecast from the numbers above:"


def prompt_text(rows, t, ver_year, line):
    """line: the seasonal line's value in tenths (seasonal_line of these rows), or None ("not published"). Required (rv50)."""
    lines = [HEADER, label_line(t, ver_year), TABLE]
    for s, y, m in rows:
        lines.append(f"{MONTHS[ym(s)[1] - 1]} | {fmt(y)} | {fmt(m)}")
    lines.append(f"{LINE} {fmt(line)}")
    lines.append(ASK)
    return "\n".join(lines)


def completion_text(truth):
    """The training answer: a space, the value, a newline (the trainer appends the end token)."""
    return " " + fmt(truth) + "\n"


# ---------------------------------------------------------------- benchmarks
def fit_seasonal(training_rows):
    """training_rows: list of row lists (month, yoy, mom) from the training prompts. Distinct months only. Returns
    {"mu": {calendar month 1..12: mean mom (tenths, float)}, "phi": float, "n_months": int, "n_pairs": int}."""
    m_of = {}
    for rows in training_rows:
        for s, _, m in rows:
            if m is not None:
                if s in m_of and m_of[s] != m:
                    raise ValueError(f"two values for {s}")
                m_of[s] = m
    by_cal = {i: [] for i in range(1, 13)}
    for s, m in m_of.items():
        by_cal[ym(s)[1]].append(m)
    if any(not v for v in by_cal.values()):
        raise ValueError("a calendar month has no one-month change in the training prompts")
    mu = {i: sum(v) / len(v) for i, v in by_cal.items()}
    num = den = 0.0
    npairs = 0
    for s, m in m_of.items():
        p = shift(s, -1)
        if p in m_of:
            x = m_of[p] - mu[ym(p)[1]]
            num += x * (m - mu[ym(s)[1]])
            den += x * x
            npairs += 1
    return {"mu": mu, "phi": num / den if den else 0.0, "n_months": len(m_of), "n_pairs": npairs}


def base_effect(y_last, m_drop, m_hat):
    """12-month change (tenths) from last month's 12-month change y_last (tenths), the one-month change m_drop of month t-12 (tenths)
    and the predicted one-month change m_hat (tenths, float)."""
    v = (Decimal(1) + Decimal(y_last) / 1000) * (Decimal(1) + Decimal(repr(m_hat)) / 1000) / (Decimal(1) + Decimal(m_drop) / 1000) - 1
    return q1(Decimal(100) * v)


def benchmarks(rows, t, fit):
    """The three memory-free forecasts (tenths) from the prompt's rows of item t. None where a needed value is not published (the
    random walk always has one: the item sets need last month's value)."""
    y_last, m_last = rows[-1][1], rows[-1][2]
    m_drop = rows[0][2]
    out = {"rw": y_last, "be": None, "ar": None}
    if y_last is None or m_drop is None:
        return out
    cal = ym(t)[1]
    mu_t = fit["mu"][cal]
    out["be"] = base_effect(y_last, m_drop, mu_t)
    dev = 0.0 if m_last is None else m_last - fit["mu"][ym(rows[-1][0])[1]]
    out["ar"] = base_effect(y_last, m_drop, mu_t + fit["phi"] * dev)
    return out


# ---------------------------------------------------------------- the seasonal line (rv50)
def fit_line(idx, targets):
    """The line's frozen fit, in tenths. For each target month t (the 1991-1998 prompts): M_t = the mean of the prompt's 12 one-month
    changes (months t-12 .. t-1); s(cal) = the mean of mom_t - M_t over the targets of that calendar month; phi = the least-squares
    slope of (mom_t - M_t - s(cal t)) on (mom_(t-1) - M_t - s(cal t-1)). Months in calendar order (deterministic)."""
    recs = []
    for t in sorted(targets):
        rows = window_rows(idx, t)
        moms = [m for _, _, m in rows]
        mt = mom(idx, t)
        if any(m is None for m in moms) or mt is None:
            raise ValueError(f"fit_line: {t} lacks a one-month change")
        recs.append((t, rows, sum(moms) / 12.0, mt))
    dev = {c: [] for c in range(1, 13)}
    for t, _, M, mt in recs:
        dev[ym(t)[1]].append(mt - M)
    if any(not v for v in dev.values()):
        raise ValueError("fit_line: a calendar month has no target")
    s = {c: sum(v) / len(v) for c, v in dev.items()}
    num = den = 0.0
    for t, rows, M, mt in recs:
        x = rows[-1][2] - M - s[ym(rows[-1][0])[1]]
        y = mt - M - s[ym(t)[1]]
        num += x * y
        den += x * x
    return {"s": s, "phi": num / den, "n_months": len(recs)}


def seasonal_line(rows, t, lf):
    """The line's 12-month forecast (tenths) from the prompt's rows of item t, or None if a needed value is not published. The coming
    one-month change is M + s(cal t) + phi x (mom_(t-1) - M - s(cal t-1)), M the mean of the 12 one-month changes shown; it becomes a
    12-month change by the base effect (as the rv47 benchmarks)."""
    moms = [m for _, _, m in rows]
    if any(m is None for m in moms) or rows[-1][1] is None:
        return None
    M = sum(moms) / 12.0
    x = rows[-1][2] - M - lf["s"][ym(rows[-1][0])[1]]
    m_hat = M + lf["s"][ym(t)[1]] + lf["phi"] * x
    return base_effect(rows[-1][1], rows[0][2], m_hat)


# ---------------------------------------------------------------- answers
def parse_answer(text):
    """The first number of the answer, in tenths, if it has the exact one-decimal form -?[0-9]+.[0-9] at its start after spaces;
    'exact' says whether the whole first line is that number. None if no such number."""
    import re
    line = text.split("\n")[0].strip()
    m = re.match(r"-?[0-9]+\.[0-9](?![0-9])", line)
    if not m:
        return {"value": None, "exact": False, "line": line}
    s = m.group(0)
    neg = s.startswith("-")
    a, b = s.lstrip("-").split(".")
    v = int(a) * 10 + int(b)
    return {"value": -v if neg else v, "exact": m.group(0) == line, "line": line}


def self_test():
    assert fmt(-1) == "-0.1" and fmt(0) == "0.0" and fmt(-0) == "0.0" and fmt(123) == "12.3" and fmt(None) == NOT_PUBLISHED
    assert q1(Decimal("-0.04")) == 0 and fmt(q1(Decimal("-0.04"))) == "0.0"
    assert q1(Decimal("0.05")) == 1 and q1(Decimal("-0.05")) == -1 and q1(Decimal("2.449")) == 24
    assert shift("2000-01", -1) == "1999-12" and shift("1999-12", 1) == "2000-01" and shift("2000-03", -24) == "1998-03"
    assert len(months_between("1949-01", "1998-12")) == 600
    idx = {key(1998 + (i // 12), i % 12 + 1): Decimal("100.0") * (Decimal("1.002") ** i) for i in range(48)}
    idx = {k: round_index(v, k) for k, v in idx.items()}
    tw = twin_index(idx, "2001-12", "0.1")
    assert tw["1999-12"] == idx["1999-12"] and len(tw) == 25
    assert abs(pct(tw["2001-12"], tw["2000-12"]) - (yoy(idx, "2001-12") + 12)) <= 2
    tz = twin_index(idx, "2001-12", "0")
    assert all(tz[k] == idx[k] for k in tz)
    p = parse_answer(" 3.2\n")
    assert p["value"] == 32 and p["exact"]
    assert parse_answer("-0.4 percent")["value"] == -4 and not parse_answer("-0.4 percent")["exact"]
    assert parse_answer("3.25")["value"] is None and parse_answer("abc")["value"] is None and parse_answer("12.0")["value"] == 120
    assert parse_answer("10.3\n0.2")["value"] == 103
    assert base_effect(30, 2, 2.0) == 30 and base_effect(30, 5, 2.0) == 27
    # the line: on a steady 0.2%-a-month index (one-decimal rounding leaves calendar effects under 0.1) the line forecasts 2.4; a twin
    # (+0.1 a month) moves the line with the truth; a missing value gives None ("not published"); the prompt shows it before the question
    lf = fit_line(idx, months_between("2000-01", "2001-12"))
    assert all(abs(v) < 1 for v in lf["s"].values()) and lf["n_months"] == 24
    rows = window_rows(idx, "2001-12")
    assert seasonal_line(rows, "2001-12", lf) == yoy(idx, "2001-11") == 24
    twr = window_rows(tw, "2001-12")
    assert abs((seasonal_line(twr, "2001-12", lf) - 24) - (yoy(tw, "2001-12") - yoy(idx, "2001-12"))) <= 2
    assert seasonal_line([(s, y, None if s == "2001-05" else m) for s, y, m in rows], "2001-12", lf) is None
    txt = prompt_text(rows, "2001-12", None, 24).split("\n")
    assert txt[-2] == LINE + " 2.4" and txt[-1] == ASK and prompt_text(rows, "2001-12", None, None).split("\n")[-2].endswith("not published")
    print("cpi_rv50 self-test passes")


if __name__ == "__main__":
    self_test()
