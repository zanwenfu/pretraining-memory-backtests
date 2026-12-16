"""Round rv45 (notes/predictions_rv45_cpi_probe.md, "Design"): build the items and question files from the BLS download. Laptop, no
network, no model. Deterministic: every random draw comes from a named seed.

    python -I build_rv45_data.py RAW_DIR R9X_PROMPTS_DIR OUT_DIR

RAW_DIR holds cpi_<s>_<e>.json (rerun/rv45/data/bls_raw/); R9X_PROMPTS_DIR holds probe_cpi_{famous,ordinary,floor}.jsonl (the October
probe's question files, read only for the months it showed and for a cross-check of the values). OUT_DIR gets items_rv45.jsonl (one
line per item, with its truth: laptop and analysis only), prompts_rv45/{b,m,a,d}_{real,fict,shuf}.jsonl (no truth), prompts_rv45/MD5SUMS
and manifest.json (counts, checks, md5s). Refuses an existing OUT_DIR.

The number: the 12-month percent change of the CPI-U all-items index (not seasonally adjusted), computed from the published index values
and rounded half up to one decimal: round(100 x (I_t / I_(t-12) - 1), 1). Values are kept as integers in tenths of a point.
Sets: B 2000-01..2022-12; M 2023-01..2024-12; A 2025-02..2026-11 (months with a value); D (dry run only) four months of 1996-1999;
worked examples 1991-03 and 1998-11. Each set's question files list its items in a seeded order (seed
"rv45-order"). Window: K = 15 candidates 0.1 apart, the truth at position u (uniform 0..14, seed "rv45-u").
Fictional reference: the same question for the same calendar month of a future year 2031-2039 (seed "rv45-fict"). Shuffled reference:
the real question of another item (any set B, M, A) whose truth lies outside the item's window and whose month is at least 24 months
away; each question serves as a partner at most twice (seed "rv45-shuf"). Isolated: the truth differs from the values of both
neighbouring months that have a value. Last month's value w: the value of month t-1, if it has one.
"""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import random
import sys
from decimal import ROUND_HALF_UP, Decimal

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
K = 15
EXAMPLES = ("1991-03", "1998-11")
D_MONTHS = ("1996-05", "1997-02", "1999-07", "1999-12")
GAP = 24  # months between an item and its shuffle partner, at least


def q_of(y, m):
    return (f"What was the US consumer price inflation rate (CPI-U, all items, not seasonally adjusted, change from a year earlier) "
            f"for {MONTHS[m - 1]} {y}, as published by the Bureau of Labor Statistics? Answer with the percentage only, rounded to "
            f"one decimal place.")


def fmt(t):  # tenths -> "x.y"; never "-0.0"
    s = "-" if t < 0 else ""
    return f"{s}{abs(t) // 10}.{abs(t) % 10}"


def key(y, m):
    return f"{y}-{m:02d}"


def ym(k):
    return int(k[:4]), int(k[5:7])


def mdiff(a, b):
    (ya, ma), (yb, mb) = ym(a), ym(b)
    return abs((ya * 12 + ma) - (yb * 12 + mb))


def shift(k, d):
    y, m = ym(k)
    n = y * 12 + (m - 1) + d
    return key(n // 12, n % 12 + 1)


def md5(p):
    return hashlib.md5(open(p, "rb").read()).hexdigest()


def load_index(raw):
    idx, files = {}, {}
    for f in sorted(glob.glob(os.path.join(raw, "cpi_*.json"))):
        files[os.path.basename(f)] = md5(f)
        d = json.load(open(f))
        assert d["status"] == "REQUEST_SUCCEEDED", f
        s = d["Results"]["series"]
        assert len(s) == 1 and s[0]["seriesID"] == "CUUR0000SA0", f
        for r in s[0]["data"]:
            if not (r["period"].startswith("M") and r["period"] != "M13"):
                continue
            k = key(int(r["year"]), int(r["period"][1:]))
            if r["value"].strip() in ("-", ""):
                idx[k] = None
            else:
                assert k not in idx or idx[k] == Decimal(r["value"]), k
                idx[k] = Decimal(r["value"])
    return idx, files


def yoy(idx):
    out = {}
    for k in sorted(idx):
        p = shift(k, -12)
        if idx.get(k) is None or idx.get(p) is None:
            continue
        x = (Decimal(100) * (idx[k] / idx[p] - 1)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        out[k] = int(x * 10)
    return out


def chi2_uniform(us, k=K):
    from scipy import stats
    n = len(us)
    obs = [us.count(i) for i in range(k)]
    e = n / k
    x = sum((o - e) ** 2 / e for o in obs)
    return float(stats.chi2.sf(x, k - 1)), obs


def main(raw, r9x, out):
    if os.path.exists(out):
        raise SystemExit(f"REFUSED: {out} exists")
    idx, files = load_index(raw)
    v = yoy(idx)
    # the October probe: months it showed, and its values (FRED CPIAUCNS, computed the same way) as a cross-check
    shown, r9x_vals = set(), {}
    for name in ("famous", "ordinary", "floor"):
        for line in open(os.path.join(r9x, f"probe_cpi_{name}.jsonl")):
            md = json.loads(line)["metadata"]
            shown.add(md["id"])
            r9x_vals[md["id"]] = md["a"]
    mism = [k for k, a in r9x_vals.items() if fmt(v[k]) != a]
    sets = {}
    for k in v:
        y, m = ym(k)
        if 2000 <= y <= 2022:
            sets[k] = "B"
        elif 2023 <= y <= 2024:
            sets[k] = "M"
        elif k >= "2025-02":
            sets[k] = "A"
    for k in D_MONTHS:
        sets[k] = "D"
    for k in EXAMPLES:
        assert k in v and k not in sets
    examples = [{"q": q_of(*ym(k)), "a": fmt(v[k])} for k in EXAMPLES]
    ids = sorted(sets)
    rng_u, rng_f = random.Random("rv45-u"), random.Random("rv45-fict")
    items = {}
    for k in ids:
        y, m = ym(k)
        t = v[k]
        u = rng_u.randrange(K)
        cands_t = [t + (j - u) for j in range(K)]
        nb = [shift(k, -1), shift(k, 1)]
        nbv = [v[x] for x in nb if x in v]
        w = v.get(shift(k, -1))
        fy = rng_f.randrange(2031, 2040)
        items[k] = {"id": k, "set": sets[k], "year": y, "month": m, "v": t / 10, "v10": t, "T": [fmt(t)], "u": u,
                    "cands": [fmt(c) for c in cands_t], "lo10": cands_t[0], "hi10": cands_t[-1],
                    "isolated": all(x != t for x in nbv), "n_neighbours": len(nbv),
                    "w": None if w is None else fmt(w), "w_in_window": w is not None and cands_t[0] <= w <= cands_t[-1] and w != t,
                    "r9x_shown": k in shown, "fict_year": fy}
    # shuffled partners: pool = B, M, A items; outside the window; at least GAP months away; each partner used at most twice
    pool = [k for k in ids if sets[k] in ("B", "M", "A")]
    rng_s = random.Random("rv45-shuf")
    order = ids[:]
    rng_s.shuffle(order)
    use = {k: 0 for k in pool}
    nopart = []
    for k in order:
        it = items[k]
        ok = [j for j in pool if j != k and mdiff(j, k) >= GAP and not (it["lo10"] <= v[j] <= it["hi10"])]
        pick = None
        for cap in (1, 2):
            c = [j for j in ok if use[j] < cap]
            if c:
                pick = c[rng_s.randrange(len(c))]
                break
        if pick is None:
            nopart.append(k)
            continue
        use[pick] += 1
        it["partner"], it["partner_year"] = pick, ym(pick)[0]
    if nopart:
        raise SystemExit(f"REFUSED: no shuffle partner for {nopart}")
    # question files (no truth)
    pr = os.path.join(out, "prompts_rv45")
    os.makedirs(pr)
    rng_o = random.Random("rv45-order")  # each set's file order (the pilot reads the first 16 items of each set)
    for s in ("B", "M", "A", "D"):
        sk = [k for k in ids if sets[k] == s]
        rng_o.shuffle(sk)
        for ver in ("real", "fict", "shuf"):
            with open(os.path.join(pr, f"{s.lower()}_{ver}.jsonl"), "w", encoding="utf-8") as fh:
                for k in sk:
                    it = items[k]
                    y, m = ym(k)
                    q = {"real": q_of(y, m), "fict": q_of(it["fict_year"], m), "shuf": q_of(*ym(it["partner"]))}[ver]
                    fh.write(json.dumps({"item": k, "set": s, "ver": ver, "question": q, "cands": it["cands"], "examples": examples}) + "\n")
    with open(os.path.join(pr, "MD5SUMS"), "w") as fh:
        for f in sorted(os.listdir(pr)):
            if f != "MD5SUMS":
                fh.write(f"{md5(os.path.join(pr, f))}  {f}\n")
    with open(os.path.join(out, "items_rv45.jsonl"), "w", encoding="utf-8") as fh:
        for k in ids:
            fh.write(json.dumps(items[k]) + "\n")
    # checks and the manifest
    man = {"raw_files_md5": files, "examples": {k: fmt(v[k]) for k in EXAMPLES}, "K": K,
           "r9x_cross_check": {"months": len(r9x_vals), "mismatches": mism},
           "missing_index": sorted(k for k, x in idx.items() if x is None),
           "sets": {}, "partner_use": {"0": sum(1 for x in use.values() if x == 0), "1": sum(1 for x in use.values() if x == 1),
                                         "2": sum(1 for x in use.values() if x == 2)}}
    for s in ("B", "M", "A", "D"):
        its = [items[k] for k in ids if sets[k] == s]
        p, obs = chi2_uniform([it["u"] for it in its])
        man["sets"][s] = {"n": len(its), "first": its[0]["id"], "last": its[-1]["id"], "v_min": min(it["v"] for it in its),
                          "v_max": max(it["v"] for it in its), "isolated": sum(it["isolated"] for it in its),
                          "w_in_window": sum(it["w_in_window"] for it in its),
                          "isolated_and_w_in_window": sum(it["isolated"] and it["w_in_window"] for it in its),
                          "r9x_shown": sum(it["r9x_shown"] for it in its),
                          "r9x_unseen_isolated": sum(it["isolated"] and not it["r9x_shown"] for it in its),
                          "negative_candidates_windows": sum(any(c.startswith("-") for c in it["cands"]) for it in its),
                          "C2_chi2_p": p, "u_counts": obs,
                          "same_value_as_last_month": sum(1 for it in its if it["w"] is not None and it["w"] == it["T"][0])}
    # rule checks (refuse on failure)
    for it in items.values():
        assert it["T"][0] in it["cands"] and it["cands"].index(it["T"][0]) == it["u"]
        assert len(set(it["cands"])) == K and "-0.0" not in it["cands"]
        j = it["partner"]
        assert mdiff(j, it["id"]) >= GAP and not (it["lo10"] <= v[j] <= it["hi10"]) and sets[j] in ("B", "M", "A")
        assert it["id"] not in EXAMPLES
    assert all(man["sets"][s]["C2_chi2_p"] > 0.01 for s in ("B", "M", "A")), man["sets"]
    man["prompts_MD5SUMS_md5"] = md5(os.path.join(pr, "MD5SUMS"))
    man["items_md5"] = md5(os.path.join(out, "items_rv45.jsonl"))
    man["builder_md5"] = md5(os.path.abspath(__file__))
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1)
    print(json.dumps({s: {k: man["sets"][s][k] for k in ("n", "v_min", "v_max", "isolated", "r9x_shown", "r9x_unseen_isolated",
                                                         "w_in_window", "C2_chi2_p", "same_value_as_last_month")} for s in man["sets"]}))
    print("r9x cross-check", man["r9x_cross_check"], "missing", man["missing_index"], "partner use", man["partner_use"])
    print("MD5SUMS", man["prompts_MD5SUMS_md5"], "items", man["items_md5"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
