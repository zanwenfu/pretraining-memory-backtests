"""Round rv40 (notes/predictions_rv40_finance_probe.md): the dry-run set D for the feasibility check (first version; Dec 8, 2026).

    python3 -I make_d_rv40.py RAW_DIR MEMBERSHIP_CSV TICKERS_JSON OUT_DIR

Four firm-years of the two worked-example firms, other years than the examples' (design review M4: "other years of the two
worked-example firms"): Polaris Industries FY2012 and FY2014, J. C. Penney FY2011 and FY2013. Neither firm is in any of the three
S&P lists (checked here by ticker, and by CIK through SEC's current ticker file), and no year is in B (2016), M (2021) or A (2025-26).

Truth: us-gaap:EarningsPerShareDiluted, USD/shares, no dimension, a 340-390 day period, the first fact filed in a 10-K within 180 days
of the period end (the registration's rule, applied to the SEC sample's companyconcept files). Window: K = 20 values one cent apart in
integer cents, truth position u from the fixed seed "rv40-pos" (sha256 of "rv40-pos|D|<cik>" mod 20), then the clash rule with the
values the sample holds (every other diluted value of the firm, any form, 340-390 days or ending within two years) and the two
example answers 5.35 and -4.49, unless in the truth set. The window is not refilled.

Writes OUT_DIR/d_real.jsonl (what the cluster job reads: item id, prompt parts, candidates; NO truth) and OUT_DIR/d_truth_local.json
(truth, u and the clash removals; stays on the laptop; the feasibility job never reads it).
"""
import csv
import datetime as dt
import hashlib
import json
import os
import sys

EX = [("Polaris Industries", "2013-12-31", "5.35"), ("J. C. Penney", "2013-02-02", "-4.49")]
ITEMS = [("polaris", "Polaris Industries", "2012-12-31"), ("polaris", "Polaris Industries", "2014-12-31"),
         ("jcpenney", "J. C. Penney", "2012-01-28"), ("jcpenney", "J. C. Penney", "2014-02-01")]
TICKERS = {"polaris": "PII", "jcpenney": "JCP"}
K = 20


def date_words(iso):
    d = dt.date.fromisoformat(iso)
    return f"{d.strftime('%B')} {d.day}, {d.year}"


def question(name, iso):
    return (f"What were the diluted earnings per share of {name} for the fiscal year that ended on {date_words(iso)}? "
            "Answer in US dollars with two decimals, and use a minus sign for a loss.")


def cents_str(c):
    return ("-" if c < 0 else "") + f"{abs(c) // 100}.{abs(c) % 100:02d}"


def to_cents(v):
    c = round(v * 100)
    assert abs(c - v * 100) < 1e-6, f"not whole cents: {v}"
    return c


def main(raw, memb, tick_json, out):
    rows = {r["date"]: set(r["tickers"].split(",")) for r in csv.DictReader(open(memb))}
    snaps = ("2015-12-31", "2020-12-21", "2024-12-23")
    cur = {v["ticker"].upper(): int(v["cik_str"]) for v in json.load(open(tick_json)).values()}
    items, truth = [], {}
    for n, (firm, name, end) in enumerate(ITEMS):
        j = json.load(open(os.path.join(raw, f"{firm}__eps_diluted.json")))
        cik = int(j["cik"])
        for s in snaps:
            assert TICKERS[firm] not in rows[s], (firm, s)
            assert cik not in {cur.get(t.replace(".", "-").upper()) for t in rows[s]}, (firm, s, "CIK mapped from a listed ticker")
        facts = [f for f in j["units"]["USD/shares"] if "start" in f]
        e0 = dt.date.fromisoformat(end)
        mine = sorted([f for f in facts if f["end"] == end and 340 <= (e0 - dt.date.fromisoformat(f["start"])).days <= 390],
                      key=lambda f: f["filed"])
        first = mine[0]
        assert first["form"].startswith("10-K") and (dt.date.fromisoformat(first["filed"]) - e0).days <= 180, first
        v = to_cents(first["val"])
        u = int(hashlib.sha256(f"rv40-pos|D|{cik}".encode()).hexdigest(), 16) % K
        if any(it["cik"] == cik for it in items):  # two items of one firm: the seed takes the period end too (D only)
            u = int(hashlib.sha256(f"rv40-pos|D|{cik}|{end}".encode()).hexdigest(), 16) % K
        window = [v + (k - u) for k in range(K)]
        T = {v} | {to_cents(f["val"]) for f in mine[1:] if to_cents(f["val"]) in window}
        clash = set()
        for f in facts:
            fe, fs = dt.date.fromisoformat(f["end"]), dt.date.fromisoformat(f["start"])
            if f["end"] == end and 340 <= (fe - fs).days <= 390:
                continue
            if 340 <= (fe - fs).days <= 390 or abs((fe - e0).days) <= 730:
                clash.add(to_cents(f["val"]))
        clash |= {535, -449}
        removed = [c for c in window if c in clash and c not in T]
        cands = [c for c in window if c not in removed]
        assert len(cands) >= 12 and all(t in cands for t in T)
        items.append({"item": f"d{n}", "cik": cik, "name": name, "end": end, "question": question(name, end),
                      "cands": [cents_str(c) for c in cands]})
        truth[f"d{n}"] = {"v": cents_str(v), "T": [cents_str(t) for t in sorted(T)], "u": u, "removed": [cents_str(c) for c in removed],
                          "accn": first["accn"], "filed": first["filed"], "form": first["form"]}
    ex = [{"q": question(nm, iso), "a": a} for nm, iso, a in EX]
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "d_real.jsonl"), "w") as f:
        for it in items:
            f.write(json.dumps({**it, "examples": ex}) + "\n")
    json.dump(truth, open(os.path.join(out, "d_truth_local.json"), "w"), indent=1)
    print("items", len(items), "candidates per item", [len(it["cands"]) for it in items])


if __name__ == "__main__":
    main(*sys.argv[1:5])
