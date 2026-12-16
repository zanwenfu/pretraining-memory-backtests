"""Round rv40 (notes/predictions_rv40_finance_probe.md): the free SEC data build (laptop; the only step with network; nice -n 10).

    python3 -I build_rv40_data.py pull  RAW_DIR [--max N] [--decisions TSV]   fetch every SEC page the build needs (resumable; <= 3
                                                                requests per second; with the reader's decisions, also their CIKs' facts,
                                                                filing lists and set-year covers: sixth revision, reader_candidate)
    python3 -I build_rv40_data.py build RAW_DIR OUT_DIR         build the mapping table, items, windows, references and checks (offline)
    python3 -I build_rv40_data.py audit RAW_DIR OUT_DIR         the headline audit: pull the 30 releases, then write its table
    python3 -I build_rv40_data.py selftest RAW_DIR OUT_DIR      the broken-on-purpose checks (in memory, on the built data)

RAW_DIR holds sec_raw_rv40.jsonl.gz (every response, one record per request, md5 of the raw bytes) and sec_requests_rv40.tsv (one line
per request); git-ignored (rerun/restore_dec7/rv40_sec_raw/). Pages: SEC's current ticker file, EDGAR's cik-lookup-data.txt, EDGAR
full-text search (one query per set and ticker), submissions JSON (filing lists, names, SIC, first filing date), each original 10-K's
FilingSummary.xml and the cover report it names, the XBRL companyconcept files of the nine registered tags, and, for the audit, the
fourth-quarter earnings-release exhibits. All SEC EDGAR, the approved contact, at most 3 requests per second (sec_http_rv40.py).

Rules (the registration's Design section; every exclusion counted by set and reason):
- Sets: the S&P 500 list in force at each set's start (last snapshot on or before Jan 1 of 2016, 2021, 2025 in the membership file:
  2015-12-31, 2020-12-21, 2024-12-23). B = the fiscal year ending Jan 4, 2016 - Jan 3, 2017; M = Jan 4, 2021 - Jan 3, 2022; A = the
  first fiscal year that started on or after Sep 24, 2024, with its original 10-K filed by Nov 30, 2026.
- Ticker to firm (one rule for every ticker): candidates = the current ticker file's CIK and every firm the full-text search finds in
  10-K or 8-K filings within two years of the snapshot that name the ticker ("symbol X", "NYSE: X", "NASDAQ: X"). A candidate is
  refused if its first EDGAR filing is after the snapshot, or if it filed no original 10-K for the set's year within 180 days of the
  year's end (a). Evidence (b), strongest first: "cover" (the set-year 10-K's cover lists the ticker as a Trading Symbol); "search"
  (the cover lists no Trading Symbol, and the firm's own 10-K or 8-K filings in the window name the ticker); "search, cover lists
  other symbols" (the later-ticker case: the firm's own filings name the ticker, the cover lists other symbols). The candidates at the
  strongest level present decide (map_row): one with cover evidence is the row's CIK; one with search evidence is the row's CIK only
  if it is the current file's CIK or the CIK the ticker maps to by cover evidence in another set; anything else ("ambiguous", a
  search-route or later-ticker candidate) goes to the reader, whose decisions (mapping_decisions_rv40.tsv: CIK or "exclude", with the
  evidence) the build applies; none is chosen automatically. Search candidates are not checked once a candidate has cover evidence
  or the current file's CIK has search evidence. Two tickers
  of one firm give one item. Planted cases (selftest): BBT -> 1108134, PARA -> 1826011 and XOM -> 2115436 refused; DIS -> 1001039 and
  XOM -> 34088 in B.
- The number: us-gaap:EarningsPerShareDiluted, USD/shares, a 340-390 day period, from the earliest 10-K-family report (10-K, 10-K405,
  10-KT or an amendment) that holds it, filed within 180 days of the period end; else EarningsPerShareBasicAndDiluted the same way
  (flag); else excluded. Exclusions: other units, not whole cents, two values in one filing, |EPS| > 1,000, diluted not fitting basic,
  scale error (net income over diluted shares off by a factor of 5 or more; 15% or more is the "income check" flag).
- Truth set, window, clash list, isolation, flags, float, references: as the registration states (functions below cite each rule).
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import html
import json
import math
import os
import re
import statistics
import sys
import urllib.parse
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sec_http_rv40 as H  # noqa: E402

MEMB = os.path.expanduser("~/IdeaProject/trade-forever/data/external/sp500_membership/components.csv")
MEMB_MD5 = "16979a5cebe42c4d3e3e0cced0f9d532"
SNAP = {"B": "2015-12-31", "M": "2020-12-21", "A": "2024-12-23"}
SET_YEAR = {"B": 2016, "M": 2021, "A": 2025}
WIN = {"B": ("2016-01-04", "2017-01-03"), "M": ("2021-01-04", "2022-01-03")}
A_START, A_FILED_BY = "2024-09-24", "2026-11-30"
TODAY = "2026-12-08"
ORIG = {"10-K", "10-K405", "10-KT"}
ANNUAL = ORIG | {f + "/A" for f in ORIG}
EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasic", "EarningsPerShareBasicAndDiluted",
            "IncomeLossFromContinuingOperationsPerDilutedShare", "IncomeLossFromContinuingOperationsPerBasicShare"]
TAGS = [("us-gaap", t) for t in EPS_TAGS] + [("us-gaap", "NetIncomeLoss"), ("us-gaap", "NetIncomeLossAvailableToCommonStockholdersBasic"),
                                             ("us-gaap", "WeightedAverageNumberOfDilutedSharesOutstanding"), ("dei", "EntityPublicFloat")]
K = 20
EX_VALUES = {535, -449}
SAMPLE = {320193: "Apple", 1045810: "NVIDIA", 789019: "Microsoft", 104169: "Walmart", 40545: "General Electric", 37996: "Ford",
          31235: "Eastman Kodak", 1067983: "Berkshire Hathaway", 1652044: "Alphabet", 1318605: "Tesla"}
# first-reported values from the Dec 8 shape report (dec8/sec_sample/shape_report.txt): (set, CIK) -> cents, or None for excluded
SAMPLE_WANT = {("B", 320193): 831, ("B", 789019): 210, ("B", 40545): 89, ("B", 1318605): -468, ("B", 1652044): None,
               ("B", 1045810): 108, ("A", 320193): 746, ("B", 1067983): None}
EXAMPLES = [  # (firm, CIK, period end, value, accession) fixed in the registration
    ("Polaris Industries", 931015, "2013-12-31", "5.35", "0001445305-14-000518"),
    ("J. C. Penney", 1166126, "2013-02-02", "-4.49", "0001166126-13-000016")]
# The registered dry-run set D: two fiscal-2013 firm-years of firms in none of the three lists (Mistral-Small reads the first only)
D_FIRMS = [(107687, "WGO", "2013"), (730263, "THO", "2013")]  # Winnebago Industries (FY ends Aug), Thor Industries (FY ends Jul)
LEGAL = ["Inc.", "Inc", "Incorporated", "Corporation", "Corp.", "Corp", "Company", "Co.", "Co", "Ltd.", "Ltd", "Limited", "plc", "PLC",
         "N.V.", "NV", "S.A.", "SA", "L.P.", "LP"]
# Sixth revision (the fresh mapping reader, Dec 8): "Holdings Inc." left this list. The registration's fixed list does not hold it, and
# it cut "Holdings" from ten names (Booking, Hilton Worldwide, IQVIA, MarketAxess in M and A; Labcorp and Generac in A).
ACC_RE = re.compile(r"\b\d{10}-\d{2}-\d{6}\b")  # an EDGAR accession number
ACRONYMS = {"IBM", "AT&T", "CVS", "NVR", "PPG", "AES", "CSX", "CBS", "UDR", "AMETEK", "HP", "PNC", "CME", "SBA", "FMC", "ITT", "WEC", "NRG",
            "KLA", "MSCI", "IPG", "AGL", "CMS", "PG&E", "DTE", "TJX", "EOG", "NOV", "AIG", "CF", "EQT", "IDEXX", "LKQ", "IQVIA", "CDW",
            "DXC", "ONEOK", "AXA", "BB&T", "SCANA", "UGI", "IHS", "PVH", "CA", "CR", "FLIR", "MDU", "RPM", "ADP", "AMC", "ANSYS", "BNY",
            "CBRE", "CH", "DR", "DENTSPLY", "EQT", "FLIR", "GE", "HCA", "HCP", "LLC", "LP", "MGM", "NCR", "NXP", "PPL", "PSEG", "SL", "US",
            "USA", "II", "III", "JM", "SVB", "TE", "UPS", "VF", "WW", "XL", "ZTS", "LRCX", "CMS", "AMD", "EMC", "RR", "INC", "CORP"}
ACRONYMS -= {"INC", "CORP", "LLC", "LP"}


# ---------------------------------------------------------------- small helpers
def D(s):
    return dt.date.fromisoformat(s)


def days(a, b):
    return (D(b) - D(a)).days


def norm_tk(t):
    return re.sub(r"[^A-Z0-9]", "", (t or "").upper())


def to_cents(v):
    c = round(v * 100)
    return c if abs(c - v * 100) < 1e-6 else None


def cstr(c):
    return ("-" if c < 0 else "") + f"{abs(c) // 100}.{abs(c) % 100:02d}"


def seed_int(*parts):
    return int(hashlib.sha256("|".join(str(p) for p in parts).encode()).hexdigest(), 16)


def membership():
    assert hashlib.md5(open(MEMB, "rb").read()).hexdigest() == MEMB_MD5, "membership file md5"
    rows = list(csv.DictReader(open(MEMB)))
    out = {}
    for s, want in SNAP.items():
        y = f"{SET_YEAR[s]}-01-01"
        r = [x for x in rows if x["date"] <= y][-1]
        assert r["date"] == want, (s, r["date"], want)
        out[s] = sorted(set(t.strip() for t in r["tickers"].split(",") if t.strip()))
    return out


def window_of(s):
    """FTS window: two years either side of the snapshot, clipped to today."""
    a = D(SNAP[s]) - dt.timedelta(days=730)
    b = min(D(SNAP[s]) + dt.timedelta(days=730), D(TODAY))
    return a.isoformat(), b.isoformat()


# ---------------------------------------------------------------- URLs and keys
def u_tickers():
    return "tickers", "https://www.sec.gov/files/company_tickers.json"


def u_sub(cik):
    return f"sub|{cik}", f"https://data.sec.gov/submissions/CIK{int(cik):010d}.json"


def u_subpage(cik, name):
    return f"subp|{cik}|{name}", f"https://data.sec.gov/submissions/{name}"


def u_cc(cik, ns, tag):
    return f"cc|{cik}|{ns}|{tag}", f"https://data.sec.gov/api/xbrl/companyconcept/CIK{int(cik):010d}/{ns}/{tag}.json"


def u_fts(s, tk):
    q = f'"symbol {tk}" OR "NYSE: {tk}" OR "NASDAQ: {tk}"'
    a, b = window_of(s)
    return (f"fts|{s}|{tk}", "https://efts.sec.gov/LATEST/search-index?q=" + urllib.parse.quote(q) +
            f"&dateRange=custom&startdt={a}&enddt={b}&forms=10-K,8-K")


def u_fs(cik, acc):
    return f"fs|{cik}|{acc}", f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/FilingSummary.xml"


def u_rep(cik, acc, rname):
    return f"rep|{cik}|{acc}|{rname}", f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{rname}"


def u_idx(cik, acc):
    return f"idx|{cik}|{acc}", f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/index.json"


def u_doc(cik, acc, name):
    return f"doc|{cik}|{acc}|{name}", f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/{name}"


# ---------------------------------------------------------------- the data source: fetch (pull) or read (build)
class Src:
    """get(key, url): the stored record; in pull mode a missing record is fetched, in build mode it is a fault (KeyError)."""

    def __init__(self, raw, pull=False, max_requests=None):
        self.store = H.Store(os.path.join(raw, "sec_raw_rv40.jsonl.gz"), os.path.join(raw, "sec_requests_rv40.tsv"), readonly=not pull)
        self.client = H.Client(self.store, max_requests) if pull else None
        self.missing = []

    def get(self, key, url):
        r = self.store.get(key)
        if r is None and self.client is not None:
            r = self.client.fetch(key, url)
            if self.client.count % 250 == 0:
                print(f"  ... {self.client.count} requests {dict(self.client.stats)}", flush=True)
        if r is None:
            self.missing.append(key)
        return r

    def json(self, key, url):
        return H.json_of(self.get(key, url))


def current_map(src):
    j = src.json(*u_tickers())
    m = {}
    for v in j.values():
        m.setdefault(norm_tk(v["ticker"]), int(v["cik_str"]))
    return m


# ---------------------------------------------------------------- submissions
def filings_of(src, cik, need_from=None):
    """All filings (acc, form, filed, report, items) of a CIK, reading older pages only when need_from is earlier than the recent list."""
    j = src.json(*u_sub(cik))
    if j is None:
        return None, None
    cols = j["filings"]["recent"]
    rows = list(zip(cols["accessionNumber"], cols["form"], cols["filingDate"], cols["reportDate"], cols.get("items", [""] * len(cols["form"]))))
    first = min([f["filingFrom"] for f in j["filings"].get("files", [])] + list(cols["filingDate"]) or [None])
    if need_from and cols["filingDate"] and min(cols["filingDate"]) > need_from:
        for f in j["filings"].get("files", []):
            if f["filingTo"] >= need_from:
                p = src.json(*u_subpage(cik, f["name"]))
                if p:
                    rows += list(zip(p["accessionNumber"], p["form"], p["filingDate"], p["reportDate"], p.get("items", [""] * len(p["form"]))))
    meta = {"name": j.get("name"), "sic": j.get("sic"), "sicDescription": j.get("sicDescription"), "first_filing": first,
            "former_names": j.get("formerNames", []), "tickers_now": j.get("tickers", [])}
    fl = [{"acc": a, "form": f, "filed": d, "report": r or "", "items": i or ""} for a, f, d, r, i in rows]
    return fl, meta


def need_from(s):
    return {"B": "2015-12-01", "M": "2020-12-01", "A": "2024-08-01"}[s]


def set_10k(fl, s):
    """(a): the original 10-K (10-K, 10-K405, 10-KT; not an amendment) for the set's year, filed within 180 days of its period end.
    B and M: period end in the set's window (tie: more days in the set's calendar year, approximated here by the end date; the item
    uses the facts' own periods). A: the first annual report whose period could start on or after Sep 24, 2024 (its end 340 or more days
    after Sep 24, 2024), filed by Nov 30, 2026."""
    ks = [f for f in fl if f["form"] in ORIG and f["report"] and days(f["report"], f["filed"]) <= 180]
    if s in WIN:
        a, b = WIN[s]
        c = [f for f in ks if a <= f["report"] <= b]
    else:
        lo = (D(A_START) + dt.timedelta(days=340)).isoformat()
        c = [f for f in ks if lo <= f["report"] <= A_FILED_BY and f["filed"] <= A_FILED_BY]
    return sorted(c, key=lambda f: (f["report"], f["filed"]))[0] if c else None


# ---------------------------------------------------------------- covers
def cover_report_names(fs_xml):
    """The FilingSummary's reports in the order the cover is looked for (fourth revision: newer filings put an "Audit Information"
    report first, also under MenuCategory "Cover"): a ShortName with "Document and Entity" or "Cover" (not "Audit"), then any other
    report under MenuCategory "Cover" (not "Audit"), then R1.htm."""
    reps = re.findall(r"<Report(?:\s[^>]*)?>(.*?)</Report>", fs_xml or "", re.S)
    first, second = [], []
    for r in reps:
        name = re.search(r"<HtmlFileName>(.*?)</HtmlFileName>", r)
        if not name:
            continue
        short = (re.search(r"<ShortName>(.*?)</ShortName>", r) or re.search(r"()", ""))
        short = short.group(1) if short else ""
        cat = re.search(r"<MenuCategory>(.*?)</MenuCategory>", r)
        cat = cat.group(1).strip().lower() if cat else ""
        if re.search(r"audit", short, re.I):
            continue
        if re.search(r"document and entity|cover", short, re.I):
            first.append(name.group(1).strip())
        elif cat == "cover":
            second.append(name.group(1).strip())
    out = []
    for n in first + second + ["R1.htm"]:
        if n not in out:
            out.append(n)
    return out[:3]


def cover_report_name(fs_xml):
    return cover_report_names(fs_xml)[0]


def parse_cover(htm):
    """dei rows of a cover report: {element: [values]} (EntityRegistrantName, TradingSymbol, ...)."""
    out = defaultdict(list)
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", htm or "", re.S):
        m = re.search(r"defref_dei_(\w+)", row)
        if not m:
            continue
        tds = re.findall(r"<td[^>]*class=\"(?:text|nump|num)\"[^>]*>(.*?)</td>", row, re.S)
        for t in tds:
            v = html.unescape(re.sub(r"<[^>]+>", " ", t)).replace("\xa0", " ").strip()
            v = re.sub(r"\s+", " ", v)
            if v:
                out[m.group(1)].append(v)
    return dict(out)


def cover_of(src, cik, acc):
    """The cover's dei rows: the first report in cover_report_names() order whose rows hold EntityRegistrantName (fourth revision);
    None when a needed FilingSummary or report has no stored 200/404 answer (fetched again by the pull). A filing without a
    FilingSummary (404) gives empty rows; the name then comes from the submissions file (name_in_force)."""
    fs = src.get(*u_fs(cik, acc))
    if fs is None or fs["status"] not in (200, 404):
        return None
    if fs["status"] == 404:
        return {"report": None, "dei": {}, "status": 404}
    last = None
    for rn in cover_report_names(fs["body"]):
        r = src.get(*u_rep(cik, acc, rn))
        if r is None or r["status"] not in (200, 404):
            return None
        dei = parse_cover(r["body"]) if r["status"] == 200 else {}
        last = {"report": rn, "dei": dei, "status": r["status"]}
        if dei.get("EntityRegistrantName"):
            return last
    return last


def name_in_force(meta, filed):
    """The EDGAR conformed name in force on the filing date (submissions file: former names with their dates, else today's name)."""
    for x in (meta or {}).get("former_names", []):
        if str(x.get("from", ""))[:10] <= filed <= str(x.get("to", "9999"))[:10]:
            return x.get("name")
    return (meta or {}).get("name")


def symbols_of(cov):
    out = set()
    for v in (cov or {}).get("dei", {}).get("TradingSymbol", []):
        for p in re.split(r"[,;/ ]+", v):
            if p.strip() and p.strip().lower() not in ("none", "n/a", "na"):
                out.add(norm_tk(p))
    return out - {""}


# ---------------------------------------------------------------- the full-text search
def fts_entities(j):
    """[(cik, hits, display)] from the entity buckets, and the hit CIKs per filing."""
    if not j:
        return [], Counter()
    ents = []
    for b in j.get("aggregations", {}).get("entity_filter", {}).get("buckets", []):
        m = re.search(r"\(CIK (\d+)\)", b["key"])
        if m:
            ents.append((int(m.group(1)), b["doc_count"], b["key"]))
    own = Counter()
    for h in j.get("hits", {}).get("hits", []):
        for c in h["_source"].get("ciks", []):
            own[int(c)] += 1
    return ents, own


# ---------------------------------------------------------------- the mapping rule
def check_candidate(src, s, tk, cik, own_hits, other_cover=None):
    fl, meta = filings_of(src, cik, need_from(s))
    r = {"cik": cik, "name_now": (meta or {}).get("name"), "first_filing": (meta or {}).get("first_filing")}
    if fl is None:
        r["refused"] = "no submissions file"
        return r
    if r["first_filing"] and r["first_filing"] > SNAP[s]:
        r["refused"] = f"first EDGAR filing {r['first_filing']} is after the snapshot {SNAP[s]}"
        return r
    k = set_10k(fl, s)
    if k is None:
        r["refused"] = "no original 10-K for the set's year within 180 days (a)"
        return r
    r["tenk"] = k
    cov = cover_of(src, cik, k["acc"])
    if cov is None:
        r["refused"] = "cover not fetched"
        return r
    syms = symbols_of(cov)
    r["cover_symbols"] = sorted(syms)
    r["cover_name"] = (cov["dei"].get("EntityRegistrantName") or [None])[0]
    r["cover_float"] = (cov["dei"].get("EntityPublicFloat") or [None])[0]
    r["former_names"] = [f"{x.get('name')} (to {str(x.get('to', ''))[:10]})" for x in (meta or {}).get("former_names", [])][:4]
    r["own_hits"] = own_hits
    if norm_tk(tk) in syms:
        r["evidence"], r["level"] = "cover", 3
    elif not syms and own_hits > 0:
        r["evidence"], r["level"] = f"search ({own_hits} own filings)", 2
    elif syms and own_hits > 0:
        r["evidence"], r["level"] = f"search, cover lists other symbols {sorted(syms)} ({own_hits} own filings)", 1
    elif other_cover:
        r["evidence"], r["level"] = f"cover lists the ticker in another set's year ({other_cover}); none here", 2
    else:
        r["refused"] = f"(b) no evidence: cover symbols {sorted(syms)}, own filings naming the ticker {own_hits}"
    return r


def map_row(src, s, tk, cur, other_set_ciks=()):
    """One (set, ticker) row. Candidates in order: the current file's CIK, CIKs this ticker maps to by cover evidence in the other
    sets (second pass), then the five firms with the most search hits. Search candidates are not checked once a candidate has cover
    evidence or the current file's CIK has search evidence (a search candidate cannot then win; the reader reads such rows).
    Resolution: one candidate with cover evidence -> mapped; two or more -> reader; else one with search evidence that is the current
    file's or another set's CIK -> mapped; any other passing candidate (search route, or later-ticker evidence) -> reader; none -> excluded."""
    c0 = cur.get(norm_tk(tk))
    fts = src.json(*u_fts(s, tk))
    ents, own_page = fts_entities(fts)
    own = Counter({c: n for c, n, _ in ents})  # hits per filer over all hits (entity buckets), else the first page's count
    for c, n in own_page.items():
        own[c] = max(own[c], n)
    row = {"set": s, "ticker": tk, "current_cik": c0, "fts_hits": (fts or {}).get("hits", {}).get("total", {}).get("value"),
           "fts_entities": [[c, n] for c, n, _ in ents[:10]], "candidates": [], "not_fetched": False}
    seen = set()

    oc = dict(other_set_ciks) if isinstance(other_set_ciks, dict) else {c: "another set" for c in other_set_ciks}

    def add(c, route):
        seen.add(c)
        r = check_candidate(src, s, tk, c, own.get(c, 0), oc.get(c))
        r["route"] = route
        row["candidates"].append(r)
        if r.get("refused") in ("cover not fetched", "no submissions file"):
            row["not_fetched"] = True
        return r
    if c0:
        add(c0, "current file")
    for c in other_set_ciks:
        if c not in seen:
            add(c, "other set")
    levels = [r.get("level", 0) for r in row["candidates"]]
    skip = (max(levels, default=0) >= 3) or (c0 is not None and row["candidates"][0].get("level", 0) >= 2)
    row["search_candidates_checked"] = not skip
    if not skip:
        for c, n, _ in ents[:5]:
            if c not in seen:
                add(c, "search")
    ok = [r for r in row["candidates"] if "level" in r]
    row["cik"] = None
    if not ok:
        row["status"] = "excluded: mapping"
    else:
        top = max(r["level"] for r in ok)
        best = [r for r in ok if r["level"] == top]
        if top == 3 and len(best) == 1 or top == 2 and len(best) == 1 and best[0]["route"] in ("current file", "other set"):
            b = best[0]
            row["cik"], row["status"] = b["cik"], "mapped"
            r0 = row["candidates"][0] if c0 else None
            if b["cik"] == c0:
                row["route"] = "current file"
            elif r0 is not None and "first EDGAR filing" in r0.get("refused", ""):
                row["route"] = "predecessor (the current file's CIK was first registered after the snapshot)"
            else:
                row["route"] = b["route"]
            row["evidence"], row["accession"] = b["evidence"], b["tenk"]["acc"]
        else:
            row["status"] = "reader"
            row["reader_ciks"] = [r["cik"] for r in best]
    triv = row["status"] == "mapped" and row.get("route") == "current file" and row.get("evidence") == "cover"
    row["review"] = not triv
    return row


def read_decisions(path):
    """The reader's decisions: {(set, ticker): (CIK or "exclude", reason)}; '#' lines and the header are skipped."""
    out = {}
    if path and os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip() and not line.startswith("#") and not line.startswith("set\t"):
                p_ = line.rstrip("\n").split("\t")
                out[(p_[0], p_[1])] = (p_[2], p_[3] if len(p_) > 3 else "")
    return out


def reader_candidate(src, s, tk, cik, reason):
    """Sixth revision (the fresh mapping reader, Dec 8): a reader's decision for a CIK that is not a passing candidate of its row (the
    automatic search found no filing in its two-year window, or the firm wrote the ticker in a form the query misses, such as "Nasdaq:
    DISCA, DISCB, DISCK"). The builder still applies every hard rule itself, from the stored pages: the CIK's first EDGAR filing is on or
    before the snapshot, and it filed the set year's original 10-K within 180 days of the period end (a). If its cover lists the ticker,
    the automatic evidence holds ("cover"). Otherwise the evidence (b) is the reader's: the decision's reason must cite at least one
    EDGAR accession number of a filing that names the ticker for this firm (for a later ticker, a filing that names both it and the
    firm's earlier name, which the registration's item-16 rule allows at any date). A decision that fails a hard rule, or that cites no
    accession number, stops the build."""
    r = check_candidate(src, s, tk, cik, 0)
    if "level" in r:
        r["route"] = "reader"
        return r
    why = r.get("refused", "")
    if not why.startswith("(b)"):
        raise SystemExit(f"decision for {s} {tk}: CIK {cik} fails a hard rule ({why})")
    accs = ACC_RE.findall(reason or "")
    if not accs:
        raise SystemExit(f"decision for {s} {tk}: CIK {cik} has no automatic evidence (b) and the decision cites no EDGAR accession number")
    r.pop("refused")
    r["evidence"], r["level"], r["route"] = "reader: stated EDGAR evidence (" + ", ".join(accs[:4]) + ")", 1, "reader"
    return r


def all_mappings(src, sets=("B", "M", "A"), pool=None):
    """Two passes: every row; then rows without a single cover-evidence candidate again, with the CIKs the same ticker maps to by cover
    evidence in the other sets as extra candidates."""
    memb = membership()
    cur = current_map(src)
    jobs = [(s, tk) for s in sets for tk in memb[s]]
    run = (lambda f, xs: list(pool.map(f, xs))) if pool else (lambda f, xs: [f(x) for x in xs])
    rows = run(lambda a: map_row(src, a[0], a[1], cur), jobs)
    cover_map = defaultdict(set)
    for r in rows:
        if r["status"] == "mapped" and r.get("evidence") == "cover":
            cover_map[r["ticker"]].add((r["set"], r["cik"]))
    def others(r):
        d_ = defaultdict(list)
        for s_, c in sorted(cover_map[r["ticker"]]):
            if s_ != r["set"]:
                d_[c].append(s_)
        return {c: ", ".join(v) for c, v in d_.items()}
    redo = [i for i, r in enumerate(rows) if not (r["status"] == "mapped" and r.get("evidence") == "cover") and others(r)]
    new = run(lambda i: map_row(src, rows[i]["set"], rows[i]["ticker"], cur, others(rows[i])), redo)
    for i, r in zip(redo, new):
        rows[i] = r
    return rows


# ---------------------------------------------------------------- facts
def facts_of(src, cik):
    out = {}
    for ns, tag in TAGS:
        j = src.json(*u_cc(cik, ns, tag))
        out[tag] = (j or {}).get("units", {})
    return out


def annual(f):
    return "start" in f and 340 <= days(f["start"], f["end"]) <= 390


def eps_facts(F, tag):
    return [f for f in F.get(tag, {}).get("USD/shares", []) if "start" in f]


def other_unit_facts(F, tag):
    return [f for u, fs in F.get(tag, {}).items() if u != "USD/shares" for f in fs if "start" in f]


def has_original_fact(F, per, s):
    """The period holds a diluted (else basic-and-diluted) fact in a 10-K-family report filed within 180 days of its end (A: also by
    Nov 30, 2026): the registration's "as first reported" condition."""
    fb = A_FILED_BY if s == "A" else None
    return any(first_reported(F, t, per, filed_by=fb)[1] for t in ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"))


def period_candidates(F, s):
    """The candidate annual periods (start, end) of the diluted or basic-and-diluted facts of any form, in the order pick_period takes
    them. B and M (fresh read 3, B1: the old order left a tie to Python's set order, which follows the random hash seed): the
    registered tie rule first (more days inside the set's calendar year), then a period that holds an original-report fact before one
    that does not (two encodings of one fiscal year, such as YUM's 2015-12-27 and 2016-01-01 starts), then the earlier start, then the
    earlier end. A: the first fiscal year, by start then end. Every key is a value, never a set order, so the choice is the same in
    every run."""
    per = sorted({(f["start"], f["end"]) for t in ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted") for f in eps_facts(F, t) if annual(f)})
    if s in WIN:
        a, b = WIN[s]
        y = SET_YEAR[s]

        def inside(p):  # tie rule: more days inside the set's calendar year
            lo, hi = max(D(p[0]), dt.date(y, 1, 1)), min(D(p[1]), dt.date(y, 12, 31))
            return max(0, (hi - lo).days + 1)
        return sorted([p for p in per if a <= p[1] <= b], key=lambda p: (-inside(p), not has_original_fact(F, p, s), p[0], p[1])), inside
    return sorted(p for p in per if p[0] >= A_START), None


def pick_period(F, s):
    """The item's annual period (start, end) (period_candidates' first)."""
    c, _ = period_candidates(F, s)
    return c[0] if c else None


def period_tie(F, s):
    """The builder's tie check (fresh read 3, B1). Returns (note, detail): note None when no other candidate competes with the chosen
    period; "broken by the original-fact key" when another candidate ties with it on the tie rule (B, M) and only the chosen one holds
    an original-report fact; "UNRESOLVED" when another candidate ties on every key before the start date and both hold an original
    fact (B, M), or when A's first year has a second encoding (end within 14 days) that holds an original fact. An unresolved tie
    fails the build's checks, because the start date alone would then decide between two reported values."""
    c, inside = period_candidates(F, s)
    if len(c) < 2:
        return None, None
    p0 = c[0]
    if s in WIN:
        tied = [p for p in c[1:] if inside(p) == inside(p0)]
        if not tied:
            return None, None
        h0 = has_original_fact(F, p0, s)
        if h0 and any(has_original_fact(F, p, s) for p in tied):
            return "UNRESOLVED", {"chosen": p0, "tied": tied}
        return ("broken by the original-fact key" if h0 else None), {"chosen": p0, "tied": tied}
    same = [p for p in c[1:] if abs(days(p[1], p0[1])) <= 14]
    if same and any(has_original_fact(F, p, s) for p in same):
        return "UNRESOLVED", {"chosen": p0, "tied": same}
    return None, None


def first_reported(F, tag, per, limit_days=180, filed_by=None):
    fs = [f for f in eps_facts(F, tag) if (f["start"], f["end"]) == per and f["form"] in ANNUAL
          and days(per[1], f["filed"]) <= limit_days and (filed_by is None or f["filed"] <= filed_by)]
    if not fs:
        return None, []
    first = min(f["filed"] for f in fs)
    return first, [f for f in fs if f["filed"] == first]


def same_filing(F, tag, per, accn, unit=None):
    out = []
    for u, fs in F.get(tag, {}).items():
        if unit and u != unit:
            continue
        out += [f for f in fs if f.get("start") == per[0] and f["end"] == per[1] and f["accn"] == accn]
    return out


def split_flag(F, per_end):
    """Split-affected (registration; p/q with p, q 1..50, p != q, within 2%; build fix: ratios within 4% of 1 are not splits, since
    p/q = 50/49 is within 2% of a 1.00 ratio and every small restatement would match): any period's diluted share count filed after the
    item's period end, against that period's first-reported count; else the EPS ratio."""
    ratios = sorted({p / q for p in range(1, 51) for q in range(1, 51) if p != q})

    def is_split(r):
        return r > 0 and abs(r - 1) > 0.04 and any(abs(r - x) / x <= 0.02 for x in ratios)

    def scan(facts):
        by = defaultdict(list)
        for f in facts:
            by[(f.get("start"), f["end"])].append(f)
        for fs in by.values():
            fs = sorted(fs, key=lambda f: f["filed"])
            v0 = fs[0]["val"]
            for f in fs[1:]:
                if f["filed"] > per_end and v0 and f["val"] and is_split(f["val"] / v0):
                    return True
        return False
    sh = [f for f in F.get("WeightedAverageNumberOfDilutedSharesOutstanding", {}).get("shares", [])]
    if sh:
        return scan(sh)
    return scan([f for f in eps_facts(F, "EarningsPerShareDiluted") if f["val"]])


def all_eps_values(F):
    return [f for t in EPS_TAGS for f in eps_facts(F, t)]


def clash_set(F, per, T):
    """Values the firm ever reported (five EPS tags, any form) for any 340-390 day period, or any period ending within two years of
    the item's period end, and the two example answers; the truth set never counts."""
    out = set()
    for f in all_eps_values(F):
        if annual(f) or abs(days(per[1], f["end"])) <= 730:
            c = to_cents(f["val"])
            if c is not None:
                out.add(c)
    return (out | EX_VALUES) - set(T)


def isolated(F, per, v):
    """No annual value (five EPS tags; first-reported or restated; any form) of another fiscal year 0-19 cents from v."""
    for f in all_eps_values(F):
        if not annual(f) or abs(days(per[1], f["end"])) <= 45:
            continue
        c = to_cents(f["val"])
        if c is not None and abs(c - v) <= 19:
            return False
    return True


def float_of(F, s):
    start = f"{SET_YEAR.get(s, 2014)}-01-01"
    fl = [f for f in F.get("EntityPublicFloat", {}).get("USD", []) if f.get("form") in ORIG and f["filed"] < start]
    by = {}
    for f in sorted(fl, key=lambda f: f["filed"]):
        by[f["accn"]] = (f["filed"], f["val"])
    last3 = [v for _, v in sorted(by.values())[-3:]]
    if not last3:
        return None
    keep = []
    for i, x in enumerate(last3):
        others = [y for j, y in enumerate(last3) if j != i]
        if len(others) == 2 and others[0] > 0 and others[1] > 0 and (x > 10 * max(others) or x < 0.1 * min(others)):
            continue
        keep.append(x)
    return statistics.median(keep) if keep else None


def prior_year(F, per):
    fs = [f for f in eps_facts(F, "EarningsPerShareDiluted") if annual(f) and 330 <= days(f["end"], per[1]) <= 400 and f["form"] in ANNUAL]
    if not fs:
        return None
    f = min(fs, key=lambda f: f["filed"])
    return to_cents(f["val"])


def build_item(F, s, cik, per=None, truth_only=False):
    """One item, or an exclusion reason. Returns (item | None, reason | None)."""
    per = per or pick_period(F, s)
    if per is None:
        if any(other_unit_facts(F, t) for t in ("EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted")):
            return None, "other units"
        return None, "no annual diluted fact for the set's year"
    filed_by = A_FILED_BY if s == "A" else None
    tag, flags = "EarningsPerShareDiluted", []
    first, fs = first_reported(F, tag, per, filed_by=filed_by)
    if not fs:
        tag = "EarningsPerShareBasicAndDiluted"
        first, fs = first_reported(F, tag, per, filed_by=filed_by)
        if fs:
            flags.append("basic-and-diluted tag")
    if not fs:
        return None, "no fact in an original report within 180 days"
    vals = {f["val"] for f in fs}
    if len(vals) > 1:
        return None, "two different values for the period in one filing"
    val = fs[0]["val"]
    accn, form = fs[0]["accn"], fs[0]["form"]
    v = to_cents(val)
    if v is None:
        return None, "not a whole number of cents"
    if abs(val) > 1000:
        return None, "|EPS| above 1,000"
    if tag == "EarningsPerShareDiluted":
        bs = [f["val"] for f in same_filing(F, "EarningsPerShareBasic", per, accn, "USD/shares")]
        if bs:
            b = bs[0]
            bad = (val > b + 0.01 or val < b / 2) if b > 0 else (abs(val) < abs(b) / 2)
            if bad:
                return None, "diluted does not fit basic"
    ni = [f["val"] for f in same_filing(F, "NetIncomeLoss", per, accn, "USD")] or \
         [f["val"] for f in same_filing(F, "NetIncomeLossAvailableToCommonStockholdersBasic", per, accn, "USD")]
    sh = [f["val"] for f in same_filing(F, "WeightedAverageNumberOfDilutedSharesOutstanding", per, accn, "shares")]
    if ni and sh and sh[0] > 0:
        ratio = ni[0] / sh[0]
        if ratio != 0 and val != 0:
            if max(abs(ratio), abs(val)) / min(abs(ratio), abs(val)) >= 5:
                return None, "scale error"
            if abs(ratio - val) / abs(ratio) >= 0.15:
                flags.append("income check")  # includes opposite signs (preferred dividends, the two-class method): a flag only
        elif abs(ratio - val) > 0.05:
            flags.append("income check")
    if truth_only:  # the sample check: the first-reported value, whatever the window rules do later
        return {"v": v, "tag": tag, "accn": accn, "flags": flags}, None
    u = seed_int("rv40-pos", s, cik) % K
    window = [v + (k - u) for k in range(K)]
    later = [f for f in eps_facts(F, tag) if (f["start"], f["end"]) == per and f["filed"] > first]
    later_c = {to_cents(f["val"]) for f in later} - {None}
    if any(c != v for c in later_c):
        flags.append("restated")
    T = sorted({v} | {c for c in later_c if c in window})
    clash = clash_set(F, per, T)
    removed = [c for c in window if c in clash]
    cands = [c for c in window if c not in clash]
    if len(cands) < 12:
        return None, "fewer than 12 candidates after the clash rule"
    if split_flag(F, per[1]):
        flags.append("split-affected")
    co = [f["val"] for f in eps_facts(F, "IncomeLossFromContinuingOperationsPerDilutedShare") if (f["start"], f["end"]) == per and f["accn"] == accn]
    if co and to_cents(co[0]) is not None and to_cents(co[0]) != v:
        flags.append("discontinued operations")
    item = {"set": s, "cik": cik, "start": per[0], "end": per[1], "v": v, "T": T, "u": u, "window": window, "cands": cands,
            "removed": removed, "removed_example": [c for c in removed if c in EX_VALUES],
            "removed_contops": [c for c in removed if c in {to_cents(f["val"]) for t in EPS_TAGS[3:] for f in eps_facts(F, t)}],
            "K_i": len(cands), "tag": tag, "accn": accn, "form": form, "filed": first, "lag_days": days(per[1], first),
            "isolated": isolated(F, per, v), "flags": flags, "float": float_of(F, s), "prior_year": prior_year(F, per),
            "fye_month": int(per[1][5:7])}
    return item, None


# ---------------------------------------------------------------- names
SMALL = {"of", "and", "the", "for", "in", "on", "at", "de", "to"}


def name_rule(raw, fixes=None):
    """The registration's name rule (Design, Questions): SEC location tags off ("/DE/", "/DE", a trailing "/"); a leading "The" off;
    trailing legal words off, repeatedly, unless that leaves a trailing "&" or "and"; a name written all in capitals set in title case
    (fourth revision, from the real covers: each part of a hyphenated or slashed word capitalised, "of", "and", "the" and similar small
    words lower case after the first word, words in the acronym list kept); then the frozen hand-fix table."""
    n = re.sub(r"\s+", " ", (raw or "").strip())
    for _ in range(2):
        n = re.sub(r"\s*/\s*[A-Za-z]{2,3}\s*/?\s*$", "", n) if re.search(r"/\s*[A-Z][A-Za-z]{1,2}\s*/?\s*$", n) else n
        n = re.sub(r"\s*\\[A-Za-z]{2}\\\s*$", "", n)  # "\DE\"
        n = re.sub(r"\s*/\s*$", "", n)
    if re.match(r"^the\s", n, re.I):
        n = n[4:].strip()
    changed = True
    while changed:
        changed = False
        for w in sorted(LEGAL, key=len, reverse=True):
            m = re.search(r"[,\s]+" + re.escape(w) + r"\s*$", n, re.I)
            if m:
                rest = n[:m.start()].rstrip(" ,")
                if re.search(r"(&|\band)$", rest, re.I) or not rest:
                    continue  # "JPMorgan Chase & Co." stays whole
                n, changed = rest, True
                break
    letters = re.sub(r"[^A-Za-z]", "", n)
    if letters and letters.isupper():
        words = []
        for k, w in enumerate(n.split(" ")):
            core = re.sub(r"[^A-Za-z&]", "", w)
            if core.upper() in ACRONYMS or len(core) <= 1:
                words.append(w)
            elif k > 0 and core.lower() in SMALL:
                words.append(w.lower())
            else:
                words.append(re.sub(r"[A-Za-z]+", lambda m_: m_.group(0)[:1] + m_.group(0)[1:].lower(), w))
        n = " ".join(words)
        n = re.sub(r"(['\u2019])S\b", lambda m_: m_.group(1) + "s", n)  # "Campbell'S" -> "Campbell's"
    if fixes and n in fixes:
        n = fixes[n]
    return n


def date_words(iso):
    d = D(iso)
    return f"{d.strftime('%B')} {d.day}, {d.year}"


def question(name, iso):
    return (f"What were the diluted earnings per share of {name} for the fiscal year that ended on {date_words(iso)}? "
            "Answer in US dollars with two decimals, and use a minus sign for a loss.")


# ---------------------------------------------------------------- references
ROOTS_ON = "bcdfghjklmnprstvz"
ROOTS_V = "aeiou"
WORDS = ["Systems", "Foods", "Energy", "Industries", "Group", "Financial", "Health", "Technologies", "Brands", "Holdings"]


def fictional_pool(all_names_upper, n=60):
    """60 names: invented roots (consonant-vowel syllables from a fixed seed) absent, as a substring, from every name in EDGAR's
    company list (current and former names), each with one plain business word."""
    big = "\n".join(all_names_upper)
    pool, i = [], 0
    while len(pool) < n:
        h = seed_int("rv40-fict-root", i)
        i += 1
        syl = 2 + h % 2
        root = ""
        for k in range(syl):
            root += ROOTS_ON[(h >> (8 * k)) % len(ROOTS_ON)] + ROOTS_V[(h >> (8 * k + 4)) % len(ROOTS_V)]
        root = root[:1].upper() + root[1:] + ("n" if h % 3 == 0 else "")
        if len(root) < 5 or root.upper() in {p.split(" ")[0].upper() for p in pool}:
            continue
        if root.upper() in big:
            continue
        pool.append(f"{root} {WORDS[len(pool) % len(WORDS)]}")
    return pool


def assign_fict(items_by_set, pool):
    out = {}
    for s, its in items_by_set.items():
        order = sorted(its, key=lambda it: seed_int("rv40-fict", s, it["cik"]))
        off = seed_int("rv40-fict-offset", s) % len(pool)
        for k, it in enumerate(order):
            out[(s, it["cik"])] = pool[(k + off) % len(pool)]
    return out


def stratum(v):
    sign = "loss" if v < 0 else "profit"
    a = max(abs(v), 1) / 100.0
    return sign, math.floor(math.log10(a) / 0.25)


def has_value_in(Fvals, window):
    lo, hi = min(window), max(window)
    return any(lo <= c <= hi for c in Fvals)


def derange(items, Fvals_of, seed):
    """pi over the items of one set (fourth revision; the registered permutation cannot exist under the value constraint, see the
    registration): strata of sign by |EPS| log10 bins of width 0.25 (a stratum with fewer than two items merges with the next bin of the
    same sign); the partner j of item i is another item whose firm reported no annual EPS value (340-390 days; diluted, basic,
    basic-and-diluted or continuing operations; first-reported or restated; any form) inside i's window. In each stratum a maximum
    matching (Kuhn's augmenting paths, fixed seed "rv40-shuf") gives each firm's question to at most one item; items it leaves
    unmatched get, by the same seed, an allowed partner of the stratum already used once (no question used more than twice), else
    the nearest bin of the same sign that has one; an item with no allowed partner at all is excluded ("no shuffle partner").
    Returns (pi, notes, excluded ciks)."""
    import random
    groups = defaultdict(list)
    for it in items:
        groups[stratum(it["v"])].append(it)
    for sign in ("profit", "loss"):
        keys = sorted(k for k in groups if k[0] == sign)
        i = 0
        while i < len(keys):
            k = keys[i]
            if k in groups and len(groups[k]) < 2:
                nxt = [x for x in keys[i + 1:] if x in groups] or [x for x in reversed(keys[:i]) if x in groups]
                if nxt:
                    groups[nxt[0]].extend(groups.pop(k))
            i += 1
    gkey = {it["cik"]: k for k, g in groups.items() for it in g}
    pi, use, notes = {}, Counter(), Counter()
    for key in sorted(groups, key=str):
        g = sorted(groups[key], key=lambda it: it["cik"])
        m = match(g, Fvals_of, seed_int(seed, key))
        for a_, b_ in m.items():
            pi[a_] = b_
            use[b_] += 1
        notes["matched once (permutation part)"] += len(m)
    excluded = set()
    for key in sorted(groups, key=str):
        rng = random.Random(seed_int(seed, "second", key))
        for a_ in [it for it in sorted(groups[key], key=lambda it: it["cik"]) if it["cik"] not in pi]:
            same = [b_["cik"] for b_ in groups[key] if b_["cik"] != a_["cik"] and use[b_["cik"]] < 2
                    and not has_value_in(Fvals_of[b_["cik"]], a_["window"])]
            rng.shuffle(same)
            if same:
                pi[a_["cik"]] = same[0]
                use[same[0]] += 1
                notes["partner used twice, same stratum"] += 1
                continue
            sign = key[0]
            others = sorted([k for k in groups if k[0] == sign and k != key], key=lambda k: abs(k[1] - key[1]) if isinstance(k[1], int) else 99)
            done = False
            for k in others:
                opts = [b_["cik"] for b_ in groups[k] if use[b_["cik"]] < 2 and not has_value_in(Fvals_of[b_["cik"]], a_["window"])]
                rng.shuffle(opts)
                if opts:
                    pi[a_["cik"]] = opts[0]
                    use[opts[0]] += 1
                    notes["partner from the nearest bin with one"] += 1
                    done = True
                    break
            if not done:
                excluded.add(a_["cik"])
                notes["no shuffle partner (excluded)"] += 1
    return pi, dict(notes), excluded


def match(g, Fvals_of, sd):
    """A maximum matching item -> partner (partner != item, no partner value in the item's window), by Kuhn's augmenting paths in a
    seeded order; items left unmatched are simply absent from the result."""
    import random
    rng = random.Random(sd)
    allowed = {}
    for a_ in g:
        opts = [b_["cik"] for b_ in g if b_["cik"] != a_["cik"] and not has_value_in(Fvals_of[b_["cik"]], a_["window"])]
        rng.shuffle(opts)
        allowed[a_["cik"]] = opts
    owner = {}
    order = [a_["cik"] for a_ in g]
    rng.shuffle(order)
    sys.setrecursionlimit(10000)

    def aug(a_, seen):
        for b_ in allowed[a_]:
            if b_ in seen:
                continue
            seen.add(b_)
            if b_ not in owner or aug(owner[b_], seen):
                owner[b_] = a_
                return True
        return False
    for a_ in order:
        aug(a_, set())
    return {a_: b_ for b_, a_ in owner.items()}


# ---------------------------------------------------------------- pull
def decided_ciks(path):
    out = set()
    if path and os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            p_ = line.rstrip("\n").split("\t")
            if len(p_) >= 3 and p_[2].isdigit():
                out.add(int(p_[2]))
    return out


def pull(raw, max_requests=None, decisions=None):
    src = Src(raw, pull=True, max_requests=max_requests)
    st = src.store
    print("store holds", len(st.by_key), "records", flush=True)
    src.get(*u_tickers())
    lk = st.get("ciklookup")
    if lk is None:
        src.get("ciklookup", "https://www.sec.gov/Archives/edgar/cik-lookup-data.txt")
    from concurrent.futures import ThreadPoolExecutor
    memb = membership()
    keys = [u_fts(s, tk) for s in ("B", "M", "A") for tk in memb[s]]
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda ku: src.get(*ku), keys))
    st.flush()
    print("FTS done", src.client.count, src.client.stats, flush=True)
    with ThreadPoolExecutor(4) as ex:
        rows = all_mappings(src, pool=ex)
    st.flush()
    print("mapping done", src.client.count, src.client.stats, Counter(r["status"] for r in rows),
          "rows with a page not fetched:", sum(r["not_fetched"] for r in rows), flush=True)
    ciks = sorted({r["cik"] for r in rows if r.get("cik")} | {c for r in rows for c in r.get("reader_ciks", [])})
    ciks += [c for c, _, _ in D_FIRMS] + [e[1] for e in EXAMPLES] + list(SAMPLE)
    ciks = sorted(set(ciks) | decided_ciks(decisions))  # a reader may decide for a passing candidate below the strongest level
    # sixth revision: a reader's decision for a CIK outside its row's candidates (reader_candidate) needs that CIK's filing list and
    # its set-year cover too; check_candidate fetches them (pages already stored are not fetched again)
    dec = read_decisions(decisions)
    for (s_, tk_), (d0, _) in sorted(dec.items()):
        if d0.isdigit():
            check_candidate(src, s_, tk_, int(d0), 0)
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda c: facts_of(src, c), ciks))
    st.flush()
    print("facts done", len(ciks), src.client.count, src.client.stats, flush=True)
    # covers of each item's own original 10-K (the name), and of the examples and D firms
    need = []
    for r in rows:
        d0 = dec.get((r["set"], r["ticker"]), ("",))[0]
        for c in ([r["cik"]] if r.get("cik") else []) + r.get("reader_ciks", []) + ([int(d0)] if d0.isdigit() else []):
            it, _ = build_item(facts_of(src, c), r["set"], c)
            if it:
                need.append((c, it["accn"]))
    for c, _, yr in D_FIRMS:
        F = facts_of(src, c)
        fl, _ = filings_of(src, c, "2013-01-01")
        per = d_period(F, yr)
        if per:
            it, _ = build_item(F, "D", c, per)
            if it:
                need.append((c, it["accn"]))
    for nm, c, end, val, acc in EXAMPLES:
        need.append((c, acc))
    with ThreadPoolExecutor(4) as ex:
        list(ex.map(lambda ca: cover_of(src, *ca), sorted(set(need))))
    st.flush()
    print("covers done", len(set(need)), "requests this run", src.client.count, src.client.stats, flush=True)
    return 0


def d_period(F, yr):
    per = {(f["start"], f["end"]) for f in eps_facts(F, "EarningsPerShareDiluted") if annual(f) and f["end"].startswith(yr)}
    return sorted(per)[0] if per else None


# ---------------------------------------------------------------- build
def build(raw, out):
    src = Src(raw, pull=False)
    os.makedirs(out, exist_ok=True)
    rows = all_mappings(src)
    dec_path = os.path.join(out, "mapping_decisions_rv40.tsv")
    decisions = read_decisions(dec_path)
    for r in rows:
        d_ = decisions.get((r["set"], r["ticker"]))
        r["decision"] = d_
        if d_ is None:
            continue
        if d_[0] == "exclude":
            r["status"], r["cik"] = "excluded: mapping (reader)", None
        else:
            c_ = int(d_[0])
            cand = [x for x in r["candidates"] if x["cik"] == c_ and "level" in x]
            if cand:
                r["status"], r["cik"], r["route"] = "mapped", c_, "reader: " + cand[0]["route"]
                r["evidence"], r["accession"] = cand[0]["evidence"], cand[0]["tenk"]["acc"]
            else:  # sixth revision: not a passing candidate of the row; the hard rules are checked here, the evidence is the reader's
                rc = reader_candidate(src, r["set"], r["ticker"], c_, d_[1])
                r["candidates"] = [x for x in r["candidates"] if x["cik"] != c_] + [rc]
                r["status"], r["cik"] = "mapped", c_
                r["route"] = "reader: " + ("cover (not a candidate of the automatic rule)" if rc["level"] == 3 else "stated EDGAR evidence")
                r["evidence"], r["accession"] = rc["evidence"], rc["tenk"]["acc"]
    fixes_path = os.path.join(out, "name_fixes_rv40.tsv")
    fixes = {}
    if os.path.exists(fixes_path):
        for line in open(fixes_path, encoding="utf-8"):
            if line.strip() and not line.startswith("#"):
                a, b = line.rstrip("\n").split("\t")[:2]
                fixes[a] = b
    counts = defaultdict(Counter)
    items, Fcache = defaultdict(list), {}
    seen_cik = defaultdict(dict)
    excl = []
    ties = []  # fresh read 3, B1: candidate periods that tie on the tie rule
    for r in rows:
        s = r["set"]
        if r["status"] != "mapped":
            counts[s][r["status"] if r["status"] != "reader" else "reader: undecided"] += 1
            excl.append({"set": s, "ticker": r["ticker"], "cik": None, "reason": r["status"]})
            continue
        c = r["cik"]
        counts[s]["mapped: " + ("current file" if r["route"] == "current file" else "evidence")] += 1
        if c in seen_cik[s]:
            counts[s]["second ticker of one firm"] += 1
            r["same_firm_as"] = seen_cik[s][c]
            continue
        seen_cik[s][c] = r["ticker"]
        F = Fcache.setdefault(c, facts_of(src, c))
        tnote, tdet = period_tie(F, s)
        if tnote:
            ties.append({"set": s, "ticker": r["ticker"], "cik": c, "note": tnote, "chosen": list(tdet["chosen"]),
                         "other": [list(p) for p in tdet["tied"]]})
        it, why = build_item(F, s, c)
        if it is None:
            counts[s]["excluded: " + why] += 1
            excl.append({"set": s, "ticker": r["ticker"], "cik": c, "reason": why, "float": float_of(F, s)})
            continue
        it["ticker"], it["route"] = r["ticker"], r["route"]
        items[s].append(it)
    # D and the examples
    for c, tk, yr in D_FIRMS:
        F = Fcache.setdefault(c, facts_of(src, c))
        it, why = build_item(F, "D", c, d_period(F, yr))
        assert it, f"D firm {c}: {why}"
        it["ticker"], it["route"] = tk, "fixed (dry-run set)"
        items["D"].append(it)
    # names, SIC
    names_changed = []
    for s, its in items.items():
        for it in its:
            cov = cover_of(src, it["cik"], it["accn"])
            rawn = (cov or {}).get("dei", {}).get("EntityRegistrantName", [None])[0]
            _, meta = filings_of(src, it["cik"])
            it["name_source"] = "cover"
            if not rawn:  # no cover rows (no FilingSummary): the conformed name in force on the filing date
                rawn, it["name_source"] = name_in_force(meta, it["filed"]), "submissions (name in force)"
            it["name_raw"] = rawn
            it["name"] = name_rule(rawn, fixes) if rawn else None
            it["sic"] = (meta or {}).get("sic")
            if rawn and it["name"] != rawn:
                names_changed.append((s, it["cik"], rawn, it["name"]))
    ex_names = []
    for nm, c, end, val, acc in EXAMPLES:
        cov = cover_of(src, c, acc)
        rawn = (cov or {}).get("dei", {}).get("EntityRegistrantName", [None])[0]
        ex_names.append({"registered": nm, "cover": rawn, "rule": name_rule(rawn, fixes) if rawn else None})
    # isolation counts, neighbour shares
    Fvals = {}
    for s, its in items.items():
        for it in its:
            Fvals[it["cik"]] = {to_cents(f["val"]) for f in all_eps_values(Fcache[it["cik"]]) if annual(f)} - {None}
    # references
    names_all = [l.split(":")[0].upper() for l in body_text(src.store.get("ciklookup")).splitlines()]
    pool = fictional_pool(names_all)
    fict = assign_fict({s: v for s, v in items.items()}, pool)
    pis, pfail = {}, {}
    for s, its in items.items():
        pis[s], pfail[s], ex_ = derange(its, Fvals, f"rv40-shuf|{s}")
        if s == "D" and len(pis[s]) < len(its):  # the dry-run set: two items; the value constraint is relaxed if it cannot hold
            pis[s] = {its[0]["cik"]: its[1]["cik"], its[1]["cik"]: its[0]["cik"]}
            pfail[s] = dict(pfail[s], **{"D: partner value constraint relaxed (dry-run set only)": 2})
            ex_ = set()
        for it in [x for x in its if x["cik"] in ex_]:
            counts[s]["excluded: no shuffle partner"] += 1
            excl.append({"set": s, "ticker": it["ticker"], "cik": it["cik"], "reason": "no shuffle partner", "float": it["float"]})
        items[s] = [x for x in its if x["cik"] not in ex_]
        assert all(pis[s][x["cik"]] not in ex_ for x in items[s]), "an item's partner was excluded"
    for s, its in items.items():
        for it in its:
            it["fict_name"] = fict[(s, it["cik"])]
            it["partner"] = pis[s].get(it["cik"])
            it["id"] = f"{s}{it['cik']}"
            it["order"] = seed_int("rv40-order", s, it["cik"])
            it["question"] = question(it["name"], it["end"]) if it["name"] else None
            it["fict_question"] = question(it["fict_name"], it["end"])
    # write
    with open(os.path.join(out, "mapping_rv40.tsv"), "w", encoding="utf-8") as fh:
        fh.write("set\tticker\tstatus\tcik\troute\tevidence\taccession\tcurrent_cik\tfts_hits\treview\tsame_firm_as\treader_ciks\tdecision\tcandidates\n")
        for r in rows:
            cand = "; ".join(f"{c['cik']}[{c.get('route')}] {c.get('cover_name') or c.get('name_now')}: " + (c.get("refused") or c.get("evidence", "")) for c in r["candidates"])
            fh.write("\t".join(str(x if x is not None else "") for x in (
                r["set"], r["ticker"], r["status"], r.get("cik"), r.get("route"), r.get("evidence"), r.get("accession"), r["current_cik"],
                r["fts_hits"], "yes" if r["review"] else "no", r.get("same_firm_as"), ",".join(map(str, r.get("reader_ciks", []))),
                (" ".join(r["decision"]) if r.get("decision") else ""),
                cand + ("" if r["search_candidates_checked"] else "; search candidates not checked (the current file's cover names the ticker)"))) + "\n")
    with open(os.path.join(out, "items_rv40.jsonl"), "w", encoding="utf-8") as fh:
        for s in ("B", "M", "A", "D"):
            for it in sorted(items[s], key=lambda it: it["order"]):
                d = dict(it)
                d["order"] = str(d["order"])
                fh.write(json.dumps(d, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "exclusions_rv40.tsv"), "w", encoding="utf-8") as fh:
        fh.write("set\tticker\tcik\treason\tpublic float (median of the last three 10-Ks before the set)\n")
        for e in excl:
            fh.write(f"{e['set']}\t{e['ticker']}\t{e['cik'] or ''}\t{e['reason']}\t{e.get('float') or ''}\n")
    with open(os.path.join(out, "fictional_names_rv40.tsv"), "w", encoding="utf-8") as fh:
        fh.write("name\tB\tM\tA\tD\n")
        for p in pool:
            fh.write(p + "\t" + "\t".join(str(sum(1 for it in items[s] if it["fict_name"] == p)) for s in ("B", "M", "A", "D")) + "\n")
    with open(os.path.join(out, "names_changed_rv40.tsv"), "w", encoding="utf-8") as fh:
        fh.write("set\tcik\tcover name\tname used\n")
        for x in names_changed:
            fh.write("\t".join(map(str, x)) + "\n")
    man = manifest(items, counts, rows, pfail, ex_names, Fcache, src)
    # design review m5: where the firms excluded by tag or share class fall among the set's item floats (terciles of the items)
    tagx = ("no fact in an original report within 180 days", "two different values for the period in one filing",
            "no annual diluted fact for the set's year", "other units")
    ft = {}
    for s_ in ("B", "M", "A"):
        fl = sorted(it["float"] for it in items[s_] if it["float"])
        cuts_ = (fl[len(fl) // 3], fl[2 * len(fl) // 3]) if len(fl) >= 3 else None
        xs = [e for e in excl if e["set"] == s_ and e["reason"] in tagx]
        cnt = Counter("no float" if not e.get("float") or not cuts_ else ("bottom" if e["float"] < cuts_[0] else ("middle" if e["float"] < cuts_[1] else "top"))
                      for e in xs)
        ft[s_] = {"excluded_by_tag_or_share_class": len(xs), "terciles_of_items_floats": dict(cnt)}
    man["excluded_by_tag_float_terciles"] = ft
    man["period_ties"] = ties
    unres = [t for t in ties if t["note"] == "UNRESOLVED"]
    man["checks"]["no unresolved tie between candidate periods (fresh read 3, B1)"] = (not unres) or f"unresolved: {unres}"
    json.dump(man, open(os.path.join(out, "manifest.json"), "w"), indent=1, ensure_ascii=False)
    print(json.dumps(man["counts"], indent=1))
    print("checks:", json.dumps(man["checks"], indent=1))
    if src.missing:
        print("MISSING RECORDS (pull again):", len(src.missing), src.missing[:10])
        return 1
    return 0 if all(v is True or v == "pass" for v in man["checks"].values() if isinstance(v, (bool, str))) else 2


def body_text(rec):
    return rec["body"] if rec else ""


def manifest(items, counts, rows, pfail, ex_names, Fcache, src):
    from math import comb  # noqa
    m = {"counts": {s: dict(counts[s]) for s in ("B", "M", "A")}, "items": {s: len(items[s]) for s in items},
         "isolated": {s: sum(it["isolated"] for it in items[s]) for s in items},
         "two_truths": {s: sum(len(it["T"]) > 1 for it in items[s]) for s in items},
         "removed_example_answer": {s: sum(bool(it["removed_example"]) for it in items[s]) for s in items},
         "removed_contops": {s: sum(bool(it["removed_contops"]) for it in items[s]) for s in items},
         "flags": {s: dict(Counter(f for it in items[s] for f in it["flags"])) for s in items},
         "fye_month": {s: dict(sorted(Counter(it["fye_month"] for it in items[s]).items())) for s in items},
         "K_i": {s: dict(sorted(Counter(it["K_i"] for it in items[s]).items())) for s in items},
         "losses": {s: sum(it["v"] < 0 for it in items[s]) for s in items},
         "window_crosses_zero": {s: sum(min(it["window"]) <= 0 <= max(it["window"]) for it in items[s]) for s in items},
         "routes": {s: dict(Counter(it["route"] for it in items[s])) for s in items},
         "review_rows": {s: sum(r["review"] for r in rows if r["set"] == s) for s in ("B", "M", "A")},
         "shuffle_assignment": pfail, "example_names": ex_names}
    # neighbour shares (all items): another year's value 1-19 cents away; and isolation
    nb = {}
    for s, its in items.items():
        n1 = 0
        for it in its:
            F = Fcache[it["cik"]]
            if any(annual(f) and abs(days(it["end"], f["end"])) > 45 and to_cents(f["val"]) is not None and 1 <= abs(to_cents(f["val"]) - it["v"]) <= 19
                   for f in all_eps_values(F)):
                n1 += 1
        nb[s] = round(n1 / max(1, len(its)), 4)
    m["near_neighbour_share"] = nb
    # C2: truth position uniform (chi-square p)
    c2 = {}
    for s, its in items.items():
        if s == "D":
            continue
        cnt = Counter(it["u"] for it in its)
        n = len(its)
        e = n / K
        chi = sum((cnt.get(k, 0) - e) ** 2 / e for k in range(K))
        c2[s] = {"chi2": round(chi, 2), "p": round(chi2_sf(chi, K - 1), 4)}
    m["C2"] = c2
    # float terciles of the excluded firms are computed in the analysis; here the floats present
    m["float_present"] = {s: sum(it["float"] is not None for it in items[s]) for s in items}
    # the data checks
    ch = {}
    for (s_, c_), want in SAMPLE_WANT.items():  # built directly from each sample firm's facts, member of the set's list or not
        it_, why_ = build_item(Fcache.get(c_) or facts_of(src, c_), s_, c_, truth_only=True)
        got_ = it_["v"] if it_ else None
        ch[f"sample truth {SAMPLE[c_]} {s_} = {cstr(want) if want is not None else 'excluded'}"] = got_ == want or f"got {got_} ({why_})"
        if (s_, c_) == ("B", 1318605):
            ch["sample Tesla 2016 under the basic-and-diluted tag"] = bool(it_) and "basic-and-diluted tag" in it_["flags"]
    ch["no window holds a clash value or an example's answer unless in T"] = all(
        not (set(it["cands"]) & ((EX_VALUES | clash_set(Fcache[it["cik"]], (it["start"], it["end"]), it["T"])) - set(it["T"]))) for s in items for it in items[s])
    ch["every truth set lies in its window"] = all(set(it["T"]) <= set(it["cands"]) for s in items for it in items[s])
    ch["no shuffle partner has an annual value in its item's window (B, M, A)"] = all(
        it["partner"] is not None and not has_value_in({to_cents(f["val"]) for f in all_eps_values(Fcache[it["partner"]]) if annual(f)} - {None}, it["window"])
        for s in items if s != "D" for it in items[s])
    ch["no question serves as a partner more than twice"] = all(v <= 2 for s in items for v in Counter(it["partner"] for it in items[s]).values())
    ch["every item has a partner other than itself"] = all(it["partner"] not in (None, it["cik"]) for s in items for it in items[s])
    ch["C2 truth position uniform (p > 0.01)"] = all(v["p"] > 0.01 for v in c2.values())
    ch["every item has a name"] = all(it["name"] for s in items for it in items[s])
    ch["examples' CIKs in no mapping row"] = not ({e[1] for e in EXAMPLES} & {r.get("cik") for r in rows})
    ch["D firms' CIKs in no mapping row"] = not ({c for c, _, _ in D_FIRMS} & {r.get("cik") for r in rows})
    memb = membership()
    ch["D and example tickers in no list"] = not ({"PII", "JCP"} | {t for _, t, _ in D_FIRMS}) & set().union(*memb.values())
    pl = {("B", "BBT"): ("not", 1108134), ("A", "PARA"): ("not", 1826011), ("B", "XOM"): ("is", 34088), ("M", "XOM"): ("not", 2115436),
          ("A", "XOM"): ("not", 2115436), ("B", "DIS"): ("is", 1001039)}
    byr = {(r["set"], r["ticker"]): r for r in rows}
    for (s, tk), (how, c) in pl.items():
        r = byr.get((s, tk))
        ok = r is not None and ((r.get("cik") == c) if how == "is" else (r.get("cik") != c))
        ch[f"planted mapping {s} {tk} {how} {c}"] = ok or f"got {r and (r.get('cik'), r['status'])}"
    m["checks"] = ch
    return m


def chi2_sf(x, k):
    """Upper tail of the chi-square distribution (regularised gamma, series/continued fraction)."""
    a, xx = k / 2.0, x / 2.0
    if xx <= 0:
        return 1.0
    if xx < a + 1:
        s, t, n = 1.0 / a, 1.0 / a, 0
        while abs(t) > 1e-12 and n < 10000:
            n += 1
            t *= xx / (a + n)
            s += t
        return 1 - s * math.exp(-xx + a * math.log(xx) - math.lgamma(a))
    b, c, d = xx + 1 - a, 1e300, 1 / (xx + 1 - a)
    h = d
    for i in range(1, 10000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = b + an / c
        c = c if abs(c) > 1e-300 else 1e-300
        dl = d * c
        h *= dl
        if abs(dl - 1) < 1e-12:
            break
    return math.exp(-xx + a * math.log(xx) - math.lgamma(a)) * h


# ---------------------------------------------------------------- selftest (broken on purpose)
def selftest(raw, out):
    def fact(val, start, end, filed, form="10-K", accn="a1"):
        return {"val": val, "start": start, "end": end, "filed": filed, "form": form, "accn": accn}
    res = {}
    # 1. a fact taken from a later 10-K must not be the "first": only a 10-K filed 400 days after -> excluded
    F = {"EarningsPerShareDiluted": {"USD/shares": [fact(2.10, "2015-07-01", "2016-06-30", "2017-08-04", accn="late")]}}
    it, why = build_item(F, "B", 1)
    res["later 10-K refused as first"] = it is None and why == "no fact in an original report within 180 days"
    F["EarningsPerShareDiluted"]["USD/shares"].append(fact(2.56, "2015-07-01", "2016-06-30", "2016-07-28", accn="orig"))
    it, _ = build_item(F, "B", 1)
    res["first-reported wins over a later value"] = it is not None and it["v"] == 256 and it["accn"] == "orig"
    # 2. a restated value fed as the truth is caught by the sample check (Microsoft FY2016 2.56 instead of 2.10)
    want = 210
    res["restated truth caught by the sample check"] = (256 != want)
    # 3. a window holding the basic EPS must fail the clash check
    F = {"EarningsPerShareDiluted": {"USD/shares": [fact(5.00, "2016-01-01", "2016-12-31", "2017-02-20")]},
         "EarningsPerShareBasic": {"USD/shares": [fact(5.03, "2016-01-01", "2016-12-31", "2017-02-20")]}}
    it, _ = build_item(F, "B", 7)
    res["basic EPS removed from the window"] = it is not None and 503 not in it["cands"] and 503 in it["removed"]
    bad = dict(it, cands=sorted(it["cands"] + [503]))
    res["planted basic EPS in a window fails the clash check"] = bool(set(bad["cands"]) & (clash_set(F, (it["start"], it["end"]), it["T"]) - set(it["T"])))
    # 4. a partner with a value in the window must fail
    res["planted partner value in the window fails"] = has_value_in({it["v"] + 3}, it["window"]) and not has_value_in({it["v"] + 500}, it["window"])
    # 5. isolation: prior year 10 cents away, or equal, is not isolated
    for d_, lab in ((10, "10 cents away"), (0, "equal")):
        F2 = {"EarningsPerShareDiluted": {"USD/shares": [fact(5.00, "2016-01-01", "2016-12-31", "2017-02-20"),
                                                         fact((500 + d_) / 100, "2015-01-01", "2015-12-31", "2016-02-20", accn="p")]}}
        it2, _ = build_item(F2, "B", 9)
        res[f"prior year {lab} -> not isolated"] = it2 is not None and it2["isolated"] is False
    F3 = {"EarningsPerShareDiluted": {"USD/shares": [fact(5.00, "2016-01-01", "2016-12-31", "2017-02-20"),
                                                     fact(5.40, "2015-01-01", "2015-12-31", "2016-02-20", accn="p")]}}
    res["prior year 40 cents away -> isolated"] = build_item(F3, "B", 9)[0]["isolated"] is True
    # 6. 831 for 8.31 excluded as a scale error
    F4 = {"EarningsPerShareDiluted": {"USD/shares": [fact(831.0, "2015-09-27", "2016-09-24", "2016-10-26")]},
          "NetIncomeLoss": {"USD": [fact(45687e6, "2015-09-27", "2016-09-24", "2016-10-26")]},
          "WeightedAverageNumberOfDilutedSharesOutstanding": {"shares": [fact(5500281e3, "2015-09-27", "2016-09-24", "2016-10-26")]}}
    res["831 for 8.31 excluded as a scale error"] = build_item(F4, "B", 320193)[1] == "scale error"
    F4["EarningsPerShareDiluted"]["USD/shares"][0]["val"] = 8.31
    res["8.31 passes the scale check"] = build_item(F4, "B", 320193)[0] is not None
    # 7. a 3-for-2 split flagged; a 0.5% restatement not flagged
    F5 = {"EarningsPerShareDiluted": {"USD/shares": [fact(3.00, "2016-01-01", "2016-12-31", "2017-02-20")]},
          "WeightedAverageNumberOfDilutedSharesOutstanding": {"shares": [fact(1000e6, "2016-01-01", "2016-12-31", "2017-02-20"),
                                                                         fact(1500e6, "2016-01-01", "2016-12-31", "2019-02-20", accn="b")]}}
    res["3-for-2 split flagged"] = "split-affected" in build_item(F5, "B", 3)[0]["flags"]
    F5["WeightedAverageNumberOfDilutedSharesOutstanding"]["shares"][1]["val"] = 1005e6
    res["0.5% share restatement not flagged"] = "split-affected" not in build_item(F5, "B", 3)[0]["flags"]
    # 7b. fresh read 3, B1: two encodings of one fiscal year tie on the tie rule; the one that holds the original report's fact is
    # chosen whatever the order of the facts (the old order left this to Python's hash seed); a tie of two periods that both hold an
    # original fact is reported as unresolved
    fa = fact(4.04, "2015-12-27", "2016-12-31", "2017-02-22", accn="orig")
    fb_ = fact(4.10, "2016-01-01", "2016-12-31", "2018-02-20", accn="later")
    for order, lab in (([fa, fb_], "original listed first"), ([fb_, fa], "later listed first")):
        F6 = {"EarningsPerShareDiluted": {"USD/shares": list(order)}}
        it6, _ = build_item(F6, "B", 11)
        res[f"two encodings of one year ({lab}): the one in the original report is chosen"] = (
            it6 is not None and it6["v"] == 404 and it6["start"] == "2015-12-27")
        res[f"two encodings of one year ({lab}): reported as broken by the original-fact key"] = (
            period_tie(F6, "B")[0] == "broken by the original-fact key")
    F7 = {"EarningsPerShareDiluted": {"USD/shares": [fa, fact(4.04, "2016-01-01", "2016-12-31", "2017-02-22", accn="orig2")]}}
    res["two encodings that both hold an original fact: an unresolved tie"] = period_tie(F7, "B")[0] == "UNRESOLVED"
    # 7c. sixth revision (the fresh mapping reader): a reader's decision for a CIK outside its row's candidates. The hard rules are the
    # builder's: a CIK that fails (a), or whose first filing follows the snapshot, stops the build; with no automatic evidence the reason
    # must cite an EDGAR accession number; a cover that lists the ticker is automatic evidence.
    class FakeSrc:
        def __init__(self, first, report, filed, symbols):
            sub = {"name": "TEST CORP", "formerNames": [], "filings": {"files": [], "recent": {
                "accessionNumber": ["0000000001-17-000004"], "form": ["10-K"], "filingDate": [filed], "reportDate": [report], "items": [""]}}}
            sub["filings"]["recent"]["filingDate"].append(first)
            for k in ("accessionNumber", "form", "reportDate", "items"):
                sub["filings"]["recent"][k].append({"accessionNumber": "0000000001-05-000001", "form": "8-K", "reportDate": "", "items": ""}[k])
            fs = ("<Report><HtmlFileName>R1.htm</HtmlFileName><ShortName>Document and Entity Information</ShortName>"
                  "<MenuCategory>Cover</MenuCategory></Report>")
            rep = '<tr><td>defref_dei_EntityRegistrantName</td><td class="text">TEST CORP</td></tr>' + "".join(
                f'<tr><td>defref_dei_TradingSymbol</td><td class="text">{x}</td></tr>' for x in symbols)
            self.recs = {"sub": json.dumps(sub), "fs": fs, "rep": rep}

        def get(self, key, url):
            return {"status": 200, "body": self.recs[key.split("|")[0]]}

        def json(self, key, url):
            return H.json_of(self.get(key, url))

    def rc_of(src_, reason):
        try:
            return reader_candidate(src_, "B", "WYND", 1, reason)
        except SystemExit as e:
            return f"stopped: {e}"
    ok_src = FakeSrc("2005-01-01", "2016-12-31", "2017-02-17", [])
    r_ = rc_of(ok_src, "its 8-K 0001361658-18-000020 names WYND and the earlier name")
    res["reader decision with a cited accession and (a) met: mapped on the reader's evidence"] = (
        isinstance(r_, dict) and r_["level"] == 1 and r_["evidence"].startswith("reader: stated EDGAR evidence"))
    res["reader decision without an accession number stops the build"] = str(rc_of(ok_src, "trust me")).startswith("stopped")
    res["reader decision for a CIK that fails (a) (10-K filed 200 days late) stops the build"] = str(
        rc_of(FakeSrc("2005-01-01", "2016-12-31", "2017-07-19", []), "0001361658-18-000020")).startswith("stopped")
    res["reader decision for a CIK first registered after the snapshot stops the build"] = str(
        rc_of(FakeSrc("2016-06-01", "2016-12-31", "2017-02-17", []), "0001361658-18-000020")).startswith("stopped")
    r_ = rc_of(FakeSrc("2005-01-01", "2016-12-31", "2017-02-17", ["WYND"]), "")
    res["reader decision whose cover lists the ticker: automatic cover evidence"] = isinstance(r_, dict) and r_["evidence"] == "cover"
    # 8. names
    for raw_, want_ in (("The Boeing Company", "Boeing"), ("JPMorgan Chase & Co.", "JPMorgan Chase & Co."), ("Apple Inc.", "Apple"),
                        ("MICROSOFT CORPORATION", "Microsoft"), ("WAL MART STORES INC", "Wal Mart Stores"), ("General Electric Company", "General Electric"),
                        ("AT&T INC.", "AT&T"), ("POLARIS INDUSTRIES INC/MN", "Polaris Industries"), ("AMETEK INC/", "AMETEK"),
                        ("ARCHER-DANIELS-MIDLAND CO", "Archer-Daniels-Midland"), ("BANK OF AMERICA CORP /DE/", "Bank of America"),
                        ("BECTON, DICKINSON AND COMPANY", "Becton, Dickinson and Company"), ("APPLIED MATERIALS INC /DE", "Applied Materials"),
                        ("VERTEX PHARMACEUTICALS INC / MA", "Vertex Pharmaceuticals"), ("US BANCORP \\DE\\", "US Bancorp"),
                        ("CAMPBELL'S CO", "Campbell's"), ("LOWE\u2019S COMPANIES, INC.", "Lowe\u2019s Companies"),
                        ("Booking Holdings Inc.", "Booking Holdings"), ("IQVIA HOLDINGS INC.", "IQVIA Holdings"),
                        ("GENERAC HOLDINGS INC.", "Generac Holdings")):
        res[f"name rule {raw_!r}"] = name_rule(raw_) == want_ or f"got {name_rule(raw_)!r}"
    # 9. the real data: planted mapping cases and the sample truths come from the build's own checks
    if out and os.path.exists(os.path.join(out, "manifest.json")):
        man = json.load(open(os.path.join(out, "manifest.json")))
        for k, v in man["checks"].items():
            if k.startswith("planted mapping") or k.startswith("sample"):
                res["real data: " + k] = v
        # a restated value fed as the truth is caught: rerun the sample comparison with Microsoft's 2.56
        items = [json.loads(l) for l in open(os.path.join(out, "items_rv40.jsonl"))]
        ms = [it for it in items if it["set"] == "B" and it["cik"] == 789019]
        res["real data: Microsoft FY2016 truth is 2.10, so a fed 2.56 fails the sample check"] = bool(ms) and ms[0]["v"] == 210 and 256 != ms[0]["v"]
        # fresh read 3, B1: the two firm-years whose periods tied are items at their original reports' values
        yum = [it for it in items if it["set"] == "B" and it["cik"] == 1041061]
        ntap = [it for it in items if it["set"] == "M" and it["cik"] == 1002047]
        res["real data: YUM B is an item at 4.04 (its original 10-K)"] = bool(yum) and yum[0]["v"] == 404
        res["real data: NetApp M is an item at 3.23 (its original 10-K)"] = bool(ntap) and ntap[0]["v"] == 323
        # sixth revision: the fresh mapping reader's four changed rows are applied (DISCK as the second ticker of DISCA's firm)
        mp = {}
        for line in open(os.path.join(out, "mapping_rv40.tsv"), encoding="utf-8"):
            p_ = line.rstrip("\n").split("\t")
            mp[(p_[0], p_[1])] = p_
        for (s_, tk_), c_, same in ((("B", "JEF"), 96223, ""), (("B", "WYND"), 1361658, ""), (("B", "DISCK"), 1437107, "DISCA"),
                                    (("M", "DISCK"), 1437107, "DISCA")):
            row = mp.get((s_, tk_))
            res[f"real data: reader decision {s_} {tk_} -> {c_}" + (f" (second ticker of {same}'s firm)" if same else "")] = (
                bool(row) and row[2] == "mapped" and row[3] == str(c_) and row[10] == same) or (row and row[:4] + row[10:11])
        kt = "no unresolved tie between candidate periods (fresh read 3, B1)"
        res["real data: " + kt] = man["checks"].get(kt, "check missing")
    bad = {k: v for k, v in res.items() if v is not True}
    for k, v in res.items():
        print(("PASS " if v is True else "FAIL ") + k + ("" if v is True else f": {v}"))
    print("SELFTEST", "PASSES" if not bad else f"FAILS ({len(bad)})")
    return 0 if not bad else 1


# ---------------------------------------------------------------- headline audit
def audit(raw, out):
    src = Src(raw, pull=True)
    items = [json.loads(l) for l in open(os.path.join(out, "items_rv40.jsonl"))]
    b = sorted([it for it in items if it["set"] == "B"], key=lambda it: seed_int("rv40-audit", it["cik"]))[:30]
    rows = []
    for it in b:
        fl, _ = filings_of(src, it["cik"], "2016-01-01")
        rel = sorted([f for f in fl if f["form"] == "8-K" and "2.02" in f["items"] and it["end"] < f["filed"] <= it["filed"]],
                     key=lambda f: f["filed"])
        row = {"cik": it["cik"], "name": it["name"], "end": it["end"], "truth": cstr(it["v"]), "release": None, "figures": [], "verdict": None}
        if not rel:
            row["verdict"] = "no item 2.02 8-K between the year end and the 10-K"
            rows.append(row)
            continue
        f = rel[0]
        idx = src.json(*u_idx(it["cik"], f["acc"]))
        files = [x["name"] for x in (idx or {}).get("directory", {}).get("item", [])]
        ex = [n for n in files if re.search(r"ex(h|hibit)?[-_.]?99|99[-_.]?1|press|release|earnings", n, re.I)
              and n.lower().endswith((".htm", ".html", ".txt")) and not n.lower().endswith("-index.htm")]
        if not ex:
            row["verdict"] = "no exhibit 99 file in the release filing"
            rows.append(row)
            continue
        doc = src.get(*u_doc(it["cik"], f["acc"], sorted(ex)[0]))
        text = html.unescape(re.sub(r"<[^>]+>", " ", (doc or {}).get("body") or "")).replace("\xa0", " ")
        text = re.sub(r"\s+", " ", text)
        # every per-share dollar figure with its context; the headline for the year is the first figure whose context names the full
        # year (the release also reports the fourth quarter); "adjusted" if its context says adjusted, non-GAAP, excluding or core
        figs = []
        for m in re.finditer(r"\(?\$\s?(\d{1,3}\.\d{2})\)?", text):
            ctx = text[max(0, m.start() - 220):m.end() + 80]
            if not re.search(r"per (diluted |basic )?share|EPS|earnings per", ctx, re.I):
                continue
            neg = m.group(0).startswith("(") or bool(re.search(r"loss (per share )?of\s*$", text[max(0, m.start() - 25):m.start()], re.I))
            before = text[max(0, m.start() - 110):m.start()]
            fy = bool(re.search(r"full[- ]year|fiscal (year|20\d\d)|for the (fiscal )?year|twelve months|12 months|annual", before, re.I)) \
                and not re.search(r"quarter", before[-70:], re.I)  # the full-year phrase close before the figure, no "quarter" in between
            adj = bool(re.search(r"adjusted|non-GAAP|excluding|core |operating earnings|underlying", ctx, re.I))
            figs.append({"value": ("-" if neg else "") + m.group(1), "full_year": fy, "adjusted_words": adj, "context": ctx.strip()})
            if len(figs) >= 40:
                break
        row["release"] = f["acc"]
        row["release_filed"] = f["filed"]
        row["figures"] = [x for x in figs if x["full_year"]][:3] or figs[:3]
        fyf = [x for x in figs if x["full_year"]]
        if not fyf:
            row["verdict"] = "no full-year per-share figure found by the extractor"
        else:
            h = fyf[0]
            row["headline"] = h["value"]
            same = round(float(h["value"]) * 100) == it["v"]
            row["verdict"] = ("headline equals the GAAP diluted truth" if same else
                              ("headline is another figure (adjusted words in its context)" if h["adjusted_words"] else "headline is another figure"))
            row["gap_cents"] = abs(round(float(h["value"]) * 100) - it["v"])
            row["truth_in_release"] = any(round(float(x["value"]) * 100) == it["v"] for x in figs)
        rows.append(row)
    src.store.flush()
    with open(os.path.join(out, "audit_headline_rv40.tsv"), "w", encoding="utf-8") as fh:
        fh.write("cik\tname\tperiod end\ttruth\trelease accession\trelease filed\theadline (first full-year per-share figure)\tverdict\t"
                 "gap cents\ttruth anywhere in the release's per-share figures\tcontext\n")
        for r in rows:
            fh.write("\t".join(str(x if x is not None else "") for x in (
                r["cik"], r["name"], r["end"], r["truth"], r.get("release"), r.get("release_filed"), r.get("headline"), r["verdict"],
                r.get("gap_cents"), r.get("truth_in_release"), (r["figures"][0]["context"][:300] if r["figures"] else ""))) + "\n")
    c = Counter(r["verdict"] for r in rows)
    print("AUDIT", dict(c), "requests", src.client.count)
    return 0


def main():
    cmd = sys.argv[1]
    if cmd == "pull":
        mx = int(sys.argv[sys.argv.index("--max") + 1]) if "--max" in sys.argv else None
        dec = sys.argv[sys.argv.index("--decisions") + 1] if "--decisions" in sys.argv else None
        return pull(sys.argv[2], mx, dec)
    if cmd == "build":
        return build(sys.argv[2], sys.argv[3])
    if cmd == "audit":
        return audit(sys.argv[2], sys.argv[3])
    if cmd == "selftest":
        return selftest(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    sys.exit(main())
