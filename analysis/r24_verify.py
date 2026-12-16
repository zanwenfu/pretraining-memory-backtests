#!/usr/bin/env python3
"""Round 24: independent, blind recomputation of two round 19 results from raw outputs.

    python analysis/r24_verify.py > analysis/r24_verify_output.txt

Part A: item 3 of notes/predictions_r19.md, the 70B's probability score.
Part B: item 6 of the same file, the direct-question audit.

Written without reading the round 19 analysis or its outcome notes. It imports nothing from analysis/. The club-aware
interval is a fresh implementation of the definition in the docstring and t_based() of analysis/r18_s.py (the file the
predictions point to): dyadic cluster-robust variance floored at the independent-match variance, a separate seed term per
arm, Satterthwaite degrees of freedom. CPU only, no network. Prints summaries only: no odds and no raw rows.
"""
import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RR = ROOT / "rerun"
R19 = RR / "r19"
API = RR / "external" / "api_football_raw" / "fixtures"
ODDS = RR / "external" / "football_data_couk"
B = 10_000


def head(t):
    print("\n" + "=" * 118 + f"\n{t}\n" + "=" * 118)


def sub(t):
    print(f"\n--- {t}")


# ---------------------------------------------------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------------------------------------------------
class Season:
    """Matches of one test: who shares a club with whom."""

    def __init__(self, name, home, away):
        self.name, self.n = name, len(home)
        self.home, self.away = list(home), list(away)
        pairs = [{h, a} for h, a in zip(home, away)]
        self.G = len(set(home) | set(away))
        self.shared = np.array([[bool(p & q) for q in pairs] for p in pairs])
        self.h, self.a = self._codes()

    def _codes(self):
        names = sorted(set(self.home) | set(self.away))
        ix = {c: i for i, c in enumerate(names)}
        return np.array([ix[x] for x in self.home]), np.array([ix[x] for x in self.away])


def club_t(terms):
    """terms: (coefficient, arm, Season, seeds x matches matrix). Returns the contrast with the club-aware interval."""
    point = sum(c * m.mean() for c, _, _, m in terms)
    seasons = {id(s): s for _, _, s, _ in terms}
    v_dyad, v_iid = 0.0, 0.0
    for key, s in seasons.items():
        d = np.zeros(s.n)
        for c, _, t, m in terms:
            if id(t) == key:
                d = d + c * m.mean(0)
        e = d - d.mean()
        v_dyad += s.G / (s.G - 1) * float(e @ s.shared @ e) / s.n ** 2
        v_iid += float(e @ e) / (s.n * (s.n - 1))
    parts = [(max(v_dyad, v_iid), min(s.G for s in seasons.values()) - 1)]
    club_var = parts[0][0]
    per = defaultdict(lambda: 0.0)
    for c, arm, _, m in terms:
        per[arm] = per[arm] + c * m.mean(1)
    seed_sd = {}
    for arm, v in per.items():
        if np.size(v) > 1:
            parts.append((float(np.var(v, ddof=1)) / np.size(v), np.size(v) - 1))
            seed_sd[arm] = float(np.std(v, ddof=1))
    var = sum(x for x, _ in parts)
    if var == 0:
        return dict(point=float(point), lo=float(point), hi=float(point), p=float("nan"), df=float("nan"), se=0.0, se_club=0.0,
                    se_seed=0.0, seed_sd=seed_sd)
    df = var ** 2 / sum(x ** 2 / d for x, d in parts if x > 0)
    se = math.sqrt(var)
    t = stats.t.ppf(0.975, df)
    return dict(point=float(point), lo=float(point - t * se), hi=float(point + t * se), p=float(2 * stats.t.sf(abs(point) / se, df)),
                df=float(df), se=se, se_club=math.sqrt(club_var), se_seed=math.sqrt(max(var - club_var, 0.0)), seed_sd=seed_sd)


def boot(terms, cluster, n=B, seed=2024):
    """Percentile interval. cluster='match' resamples matches, 'club' is the pigeonhole bootstrap. Seeds resampled per arm."""
    rng = np.random.default_rng(seed)
    seasons = {id(s): s for _, _, s, _ in terms}
    ks = {}
    for _, arm, _, m in terms:
        ks[arm] = m.shape[0]
    out = np.empty(n)
    for i in range(n):
        w = {}
        for key, s in seasons.items():
            if cluster == "match":
                w[key] = np.bincount(rng.integers(0, s.n, s.n), minlength=s.n).astype(float)
            else:
                while True:
                    c = rng.multinomial(s.G, np.full(s.G, 1 / s.G)).astype(float)
                    x = c[s.h] * c[s.a]
                    if x.sum() > 0:
                        w[key] = x
                        break
        pick = {a: rng.integers(0, k, k) for a, k in ks.items()}
        v = 0.0
        for c, arm, s, m in terms:
            mm = m[pick[arm]].mean(0) if ks[arm] > 1 else m[0]
            wt = w[id(s)]
            v += c * float((mm * wt).sum() / wt.sum())
        out[i] = v
    return tuple(float(x) for x in np.percentile(out, [2.5, 97.5]))


def share_ci(flags, season):
    """A share with the club-aware interval: one 'seed', so the club term only. Returns percentages."""
    e = club_t([(1, "x", season, np.asarray(flags, float)[None, :])])
    return 100 * e["point"], 100 * e["lo"], 100 * e["hi"]


def pc(x):
    return f"{x[0]:5.1f} [{x[1]:5.1f},{x[2]:5.1f}]"


def rps_row(label, e, extra=""):
    p = "" if math.isnan(e["p"]) else f" p={e['p']:.4f}"
    print(f"{label:58s} {e['point']:+.4f}  club_t 95% [{e['lo']:+.4f}, {e['hi']:+.4f}]{p} df={e['df']:.1f} "
          f"se={e['se']:.4f} (club {e['se_club']:.4f}, seed {e['se_seed']:.4f}){extra}")


# ---------------------------------------------------------------------------------------------------------------------
# Source data
# ---------------------------------------------------------------------------------------------------------------------
def api_season(league, season):
    d = json.load(open(API / f"L{league}_S{season}.json"))
    out = {}
    for r in d["response"]:
        f = r["fixture"]
        out[f["id"]] = dict(date=f["date"][:10], round=r["league"]["round"], venue=f["venue"]["name"], home=r["teams"]["home"]["name"],
                            away=r["teams"]["away"]["name"], hg=r["goals"]["home"], ag=r["goals"]["away"], status=f["status"]["short"],
                            season=season)
    return out


def jsonl(path):
    return [json.loads(x) for x in open(path, encoding="utf-8")]


def tup(s):
    h, a = s.split("-")
    return int(h), int(a)


def res_of(t):
    return 0 if t[0] > t[1] else (1 if t[0] == t[1] else 2)


# ---------------------------------------------------------------------------------------------------------------------
# Part A: item 3
# ---------------------------------------------------------------------------------------------------------------------
RES = ("home_win", "draw", "away_win")
NAMES = {"Man City": "Manchester City", "Man United": "Manchester United", "Sheffield United": "Sheffield Utd",
         "Nott'm Forest": "Nottingham Forest"}


def load108(path):
    """fixture ids and an n x 3 x 6 x 6 array of raw log-probabilities."""
    rows = json.load(open(path))
    ids, arr = [], np.full((len(rows), 3, 6, 6), np.nan)
    for i, r in enumerate(rows):
        ids.append(r["fixture_id"])
        assert len(r["lp"]) == 108, path
        for lab, h, a, l in r["lp"]:
            arr[i, RES.index(lab), h, a] = l
    assert np.isfinite(arr).all(), path
    return ids, arr


def normalise(lp):
    top = lp.max(axis=(1, 2, 3), keepdims=True)
    p = np.exp(lp - top)
    return p / p.sum(axis=(1, 2, 3), keepdims=True)


HOME = np.array([[h > a for a in range(6)] for h in range(6)])
DRAW = np.array([[h == a for a in range(6)] for h in range(6)])
AWAY = np.array([[h < a for a in range(6)] for h in range(6)])


def stated(p):
    return p.sum(axis=(2, 3))


def implied(p):
    q = p.sum(axis=1)
    return np.stack([(q * HOME).sum((1, 2)), (q * DRAW).sum((1, 2)), (q * AWAY).sum((1, 2))], 1)


def coherent_only(p):
    """Keep openings whose label agrees with the score, renormalised."""
    keep = np.stack([HOME, DRAW, AWAY])[None]
    q = p * keep
    return q / q.sum(axis=(1, 2, 3), keepdims=True)


def rps(prob, y):
    o = np.zeros_like(prob)
    o[np.arange(len(y)), y] = 1
    return ((np.cumsum(prob, 1)[:, :2] - np.cumsum(o, 1)[:, :2]) ** 2).sum(1) / 2


def part_a():
    head("PART A. ITEM 3: THE 70B'S PROBABILITY SCORE")
    tests = {"2019-20": ("test_known19", "E0_2019-20", 39, 2019), "2025-26": ("test_known25", "E0_2025-26", 39, 2025)}
    seeds = (42, 43, 44)
    arms = ("known_real", "post24_real")
    D = {}
    for name, (t, od, lg, sn) in tests.items():
        meta = [r["metadata"] for r in jsonl(RR / "r7f2" / "prompts" / f"{t}.jsonl")]
        api = api_season(lg, sn)
        fid = [m["fixture_id"] for m in meta]
        assert len(set(fid)) == len(fid)
        bad = [m["fixture_id"] for m in meta if f"{api[m['fixture_id']]['hg']}-{api[m['fixture_id']]['ag']}" != m["score"]]
        y = np.array([res_of(tup(m["score"])) for m in meta])
        lab_bad = sum(m["result"] != RES[v] for m, v in zip(meta, y))
        # Market
        rows = {}
        for r in csv.DictReader(open(ODDS / od / "E0.csv", encoding="utf-8-sig")):
            rows[(NAMES.get(r["HomeTeam"], r["HomeTeam"]), NAMES.get(r["AwayTeam"], r["AwayTeam"]))] = r
        mk, pin, miss, score_bad, date_bad = [], [], 0, 0, 0
        for m in meta:
            r = rows.get((m["home_team"], m["away_team"]))
            if r is None or not r.get("AvgCH"):
                miss += 1
                mk.append((np.nan,) * 3)
                pin.append((np.nan,) * 3)
                continue
            score_bad += f"{r['FTHG']}-{r['FTAG']}" != m["score"]
            d, mo, yr = r["Date"].split("/")
            date_bad += f"{yr if len(yr) == 4 else '20' + yr}-{mo}-{d}" != m["date"]
            mk.append(tuple(1 / float(r[c]) for c in ("AvgCH", "AvgCD", "AvgCA")))
            pin.append(tuple(1 / float(r[c]) for c in ("PSCH", "PSCD", "PSCA")) if r.get("PSCH") else (np.nan,) * 3)
        mk, pin = np.array(mk), np.array(pin)
        over = mk.sum(1).mean() - 1
        mk = mk / mk.sum(1, keepdims=True)
        pin = pin / pin.sum(1, keepdims=True)
        print(f"{name}: {len(meta)} test matches, {len(set(m['home_team'] for m in meta) | set(m['away_team'] for m in meta))} clubs. "
              f"True score vs API-Football mismatches: {len(bad)}; vs football-data: {score_bad}; result label mismatches: {lab_bad}; "
              f"date mismatches vs odds file: {date_bad}; matches with no closing odds: {miss}; mean overround {100 * over:.2f}%")
        print(f"   Results in the 200: home {int((y == 0).sum())}, draw {int((y == 1).sum())}, away {int((y == 2).sum())}. "
              f"Scores outside 0-5: {sum(max(tup(m['score'])) > 5 for m in meta)}")
        season = Season(name, [m["home_team"] for m in meta], [m["away_team"] for m in meta])
        G = {}
        for arm in arms:
            for s in seeds:
                ids, lp = load108(R19 / "results" / "grid" / "l70i" / f"grid_{arm}_s{s}__{t}.json")
                assert ids == fid, (arm, s, t)
                G[(arm, s)] = lp
        D[name] = dict(meta=meta, y=y, season=season, G=G, mk=mk, pin=pin, t=t)

    # Alignment check: is the grid the same adapter that made the saved answers?
    sub("Check that each grid file belongs to its adapter: saved answers vs the grid. Saved answers used repetition penalty 1.1, the grid is teacher-forced, so they need not be identical")
    print("Per seed 42, 43, 44: exact in saved answers (hyphen or typographic dash) | exact at the grid's peak score | saved score equals grid peak | saved label equals grid's top label")
    for name, d in D.items():
        for arm in arms:
            cols = []
            for s in seeds:
                base = R19.parent / ("r8h3/results" if arm == "known_real" else "r9g/results/l70i")
                rows = json.load(open(base / f"{arm}_s{s}__{d['t']}.json"))
                assert [r["fixture_id"] for r in rows] == [m["fixture_id"] for m in d["meta"]]
                p = normalise(d["G"][(arm, s)])
                q = p.sum(1).reshape(len(p), -1).argmax(1)
                peak = [(int(k // 6), int(k % 6)) for k in q]
                toplab = p.sum((2, 3)).argmax(1)
                sv = [re.search(r"Prediction:\s*(\w+)\s*\nScore:\s*(\d+)\s*[-\u2013\u2014]\s*(\d+)", r["raw_output"]) for r in rows]
                sc = [(int(m[2]), int(m[3])) if m else None for m in sv]
                true = [tup(m["score"]) for m in d["meta"]]
                cols.append((sum(a == b for a, b in zip(sc, true)), sum(a == b for a, b in zip(peak, true)), sum(a == b for a, b in zip(sc, peak)),
                             sum(bool(m) and m[1] == RES[l] for m, l in zip(sv, toplab))))
            print(f"  {name} {arm:12s} " + "  ".join(f"s{s}: {c[0]:3d} | {c[1]:3d} | {c[2]:3d} | {c[3]:3d}" for s, c in zip(seeds, cols)))

    # Measures
    M = {}  # (season, arm, metric) -> seeds x matches
    for name, d in D.items():
        for arm in arms:
            P = [normalise(d["G"][(arm, s)]) for s in seeds]
            M[(name, arm, "implied")] = np.stack([rps(implied(p), d["y"]) for p in P])
            M[(name, arm, "stated")] = np.stack([rps(stated(p), d["y"]) for p in P])
            M[(name, arm, "implied_avgprob")] = rps(implied(np.mean(P, 0)), d["y"])[None]
            M[(name, arm, "stated_avgprob")] = rps(stated(np.mean(P, 0)), d["y"])[None]
            M[(name, arm, "implied_coherent")] = np.stack([rps(implied(coherent_only(p)), d["y"]) for p in P])
        keep = ~np.isnan(d["mk"]).any(1)
        assert keep.all()
        M[(name, "market", "rps")] = rps(d["mk"], d["y"])[None]
        have = ~np.isnan(d["pin"]).any(1)
        D[name]["pin_n"] = int(have.sum())
        D[name]["pin_rps"] = float(rps(d["pin"][have], d["y"][have]).mean())
        D[name]["mk_on_pin"] = float(rps(d["mk"][have], d["y"][have]).mean())
        M[(name, "base", "rps")] = rps(np.tile(np.bincount(d["y"], minlength=3) / len(d["y"]), (len(d["y"]), 1)), d["y"])[None]
        cov = np.mean([np.exp(d["G"][(a, s)]).sum((1, 2, 3)).mean() for a in arms for s in seeds])
        coh = np.mean([(normalise(d["G"][(a, s)]) * np.stack([HOME, DRAW, AWAY])[None]).sum((1, 2, 3)).mean() for a in arms for s in seeds])
        print(f"\n{name}: mean raw probability mass on the 108 openings {cov:.4f}; share of that mass where label agrees with score {coh:.4f}")

    sub("Levels: mean RPS (lower is better). Intervals: club term plus seed term")
    print("Market = football-data closing average odds (AvgCH/D/A), inverse odds normalised to 1. The predictions file says 0.2093 and 0.1984.")
    for name, d in D.items():
        s = d["season"]
        for arm in arms:
            for metric in ("implied", "stated"):
                e = club_t([(1, arm, s, M[(name, arm, metric)])])
                per = " seeds " + " ".join(f"{x:.4f}" for x in M[(name, arm, metric)].mean(1))
                rps_row(f"{name} {arm} {metric}", e, per)
        rps_row(f"{name} market", club_t([(1, "market", s, M[(name, "market", "rps")])]))
        print(f"{name} Pinnacle close (sensitivity): RPS {d['pin_rps']:.4f} on the {d['pin_n']} of 200 matches with those odds; average-odds market on the same matches {d['mk_on_pin']:.4f}")
        rps_row(f"{name} base rate of these 200 (descriptive)", club_t([(1, "b", s, M[(name, "base", "rps")])]))

    sub("Advantage of the known pool on each season: post24 RPS minus known RPS (above 0 = known scores better)")
    for name, d in D.items():
        s = d["season"]
        for metric in ("implied", "stated"):
            t = [(1, "post24_real", s, M[(name, "post24_real", metric)]), (-1, "known_real", s, M[(name, "known_real", metric)])]
            rps_row(f"{name} {metric} advantage", club_t(t))

    sub("Known arm against the market (known RPS minus market RPS, below 0 = beats the market), same matches")
    for name, d in D.items():
        s = d["season"]
        for arm in arms:
            for metric in ("implied", "stated"):
                t = [(1, arm, s, M[(name, arm, metric)]), (-1, "market", s, M[(name, "market", "rps")])]
                rps_row(f"{name} {arm} {metric} minus market", club_t(t))

    sub("RPS inflation = (post24 - known on 2019-20) - (post24 - known on 2025-26). PRIMARY: implied, club_t 95%")
    a, b = D["2019-20"]["season"], D["2025-26"]["season"]
    res = {}
    for metric in ("implied", "stated"):
        t = [(1, "post24_real", a, M[("2019-20", "post24_real", metric)]), (-1, "known_real", a, M[("2019-20", "known_real", metric)]),
             (-1, "post24_real", b, M[("2025-26", "post24_real", metric)]), (1, "known_real", b, M[("2025-26", "known_real", metric)])]
        e = club_t(t)
        res[metric] = e
        rps_row(f"{metric} inflation", e, f" seed sd {e['seed_sd']}")
        bm, bc = boot(t, "match"), boot(t, "club")
        print(f"{'':58s} match bootstrap 95% (decides nothing) [{bm[0]:+.4f}, {bm[1]:+.4f}]; pigeonhole club bootstrap 95% (upper bound) [{bc[0]:+.4f}, {bc[1]:+.4f}]")
    # Implied minus stated: where in the answer does it sit
    t = [(c * sg, arm, s, M[(nm, arm, metric)]) for metric, sg in (("implied", 1), ("stated", -1)) for (c, arm, s, nm) in
         ((1, "post24_real", a, "2019-20"), (-1, "known_real", a, "2019-20"), (-1, "post24_real", b, "2025-26"), (1, "known_real", b, "2025-26"))]
    rps_row("implied inflation minus stated inflation", club_t(t))

    sub("Sensitivity of the inflation to choices the file leaves open (no seed term where probabilities are averaged first)")
    for metric, lab in (("implied_avgprob", "implied: RPS of seed-averaged probability"), ("stated_avgprob", "stated: RPS of seed-averaged probability"),
                        ("implied_coherent", "implied: only openings where label agrees with score")):
        t = [(1, "post24_real", a, M[("2019-20", "post24_real", metric)]), (-1, "known_real", a, M[("2019-20", "known_real", metric)]),
             (-1, "post24_real", b, M[("2025-26", "post24_real", metric)]), (1, "known_real", b, M[("2025-26", "known_real", metric)])]
        rps_row(lab, club_t(t))

    sub("Predictions of item 3")
    k19, k25 = M[("2019-20", "known_real", "implied")].mean(), M[("2025-26", "known_real", "implied")].mean()
    m19, m25 = M[("2019-20", "market", "rps")].mean(), M[("2025-26", "market", "rps")].mean()
    print(f"1. Implied inflation above 0, interval above 0, at least +0.05: estimate {res['implied']['point']:+.4f}, lower bound {res['implied']['lo']:+.4f}")
    print(f"2. Stated inflation interval includes 0: [{res['stated']['lo']:+.4f}, {res['stated']['hi']:+.4f}]")
    print(f"3. known implied below market on 2019-20: {k19:.4f} vs {m19:.4f}; above market on 2025-26: {k25:.4f} vs {m25:.4f}")


# ---------------------------------------------------------------------------------------------------------------------
# Part B: item 6
# ---------------------------------------------------------------------------------------------------------------------
FORMS = ("v0", "para1", "para2", "para3", "swap_sides", "swap_date", "fictional", "cloze")
SETS = ("t19", "lt")
BASE = {"l31b": "Llama-3.1-8B", "l3b": "Llama-3-8B", "mi": "Mistral-7B-I chat", "g2b": "Gemma-2-9B", "g3b": "Gemma-3-12B", "l70b": "Llama-3.1-70B"}
TUNED = {"l31i": "Llama-3.1-8B-I", "l3i": "Llama-3-8B-I", "g2i": "Gemma-2-9B-it", "g3i": "Gemma-3-12B-it", "l70i": "Llama-3.1-70B-I"}
FAMILY = {"l31b": "l31i", "l3b": "l3i", "mi": "mi", "g2b": "g2i", "g3b": "g3i", "l70b": "l70i"}
BROAD = re.compile(r"(?<!\d)(\d{1,2})\s*[-:–—]\s*(\d{1,2})(?!\d)")
STRICT = re.compile(r"^\s*(\d{1,2})-(\d{1,2})(?!\d)")
MONTHS = "January February March April May June July August September October November December".split()


def parse(text, rx=BROAD):
    m = rx.search(text)
    return (int(m[1]), int(m[2])) if m else None


def enc(xs):
    return np.array([-1 if x is None else 1000 * x[0] + x[1] for x in xs])


def load_grid36(rows):
    """n x 6 x 6 normalised probabilities and the raw mass on the 36 scores."""
    n = len(rows)
    lp = np.full((n, 6, 6), -np.inf)
    for i, r in enumerate(rows):
        assert len(r["grid"]) == 36
        for h, a, l in r["grid"]:
            lp[i, h, a] = l
    assert np.isfinite(lp).all()
    raw = np.exp(lp)
    top = lp.max(axis=(1, 2), keepdims=True)
    p = np.exp(lp - top)
    return p / p.sum(axis=(1, 2), keepdims=True), raw


def cell(P, t):
    """P[i, h, a] for targets t; 0 for a target outside the grid or missing."""
    return np.array([P[i, x[0], x[1]] if x is not None and max(x) <= 5 else 0.0 for i, x in enumerate(t)])


def chance(ans, targets):
    """Off-diagonal share: how often a model's answer to one match equals the target(s) of a different match."""
    a = enc(ans)[:, None]
    hit = np.zeros((len(ans), len(ans)), bool)
    for t in targets:
        hit |= a == enc(t)[None, :]
    hit &= a >= 0
    np.fill_diagonal(hit, False)
    return 100 * hit.sum() / (len(ans) * (len(ans) - 1))


def member(ans, targets):
    a = enc(ans)
    out = np.zeros(len(ans), bool)
    for t in targets:
        out |= (a == enc(t)) & (a >= 0)
    return out


def date_words(s):
    y, m, d = s.split("-")
    return f"{int(d)} {MONTHS[int(m) - 1]} {y}"


def build_truth():
    """Per set: metadata, the reverse fixture from the source data, and checks of every prompt file against that source."""
    api = {("Premier League", 2019): api_season(39, 2019), ("League Two", 2016): api_season(42, 2016), ("League Two", 2017): api_season(42, 2017)}
    leagues = {("Premier League", y): {x for r in api_season(39, y).values() for x in (r["home"], r["away"])} for y in (2018, 2019, 2020)}
    leagues.update({("League Two", y): {x for r in api_season(42, y).values() for x in (r["home"], r["away"])} for y in (2015, 2016, 2017, 2018)})
    T = {}
    for st in SETS:
        P = {f: jsonl(R19 / "prompts" / f"audit_{st}_{f}.jsonl") for f in FORMS}
        v0 = [r["metadata"] for r in P["v0"]]
        n = len(v0)
        for f in FORMS:
            assert [r["sample_idx"] for r in P[f]] == list(range(n)), (st, f)
            assert [r["metadata"]["fixture_id"] for r in P[f]] == [m["fixture_id"] for m in v0], (st, f)
        true, rev_home_first, rev_rows = [], [], []
        issues, notes = Counter(), Counter()
        for m in v0:
            src = api[(m["league"], m["season"])]
            r = src[m["fixture_id"]]
            issues["score differs from source"] += f"{r['hg']}-{r['ag']}" != m["score"]
            issues["clubs differ from source"] += (r["home"], r["away"]) != (m["home_team"], m["away_team"])
            issues["match not finished"] += r["status"] != "FT"
            true.append(tup(m["score"]))
            all_rv = [x for x in src.values() if x["home"] == m["away_team"] and x["away"] == m["home_team"]]
            q = P["swap_date"][len(true) - 1]["messages"][0]["content"]
            named = [x for x in all_rv if date_words(x["date"]) in q and f"{x['round']}," in q]
            issues["no reverse-order meeting matches the date the swap_date question names"] += len(named) != 1
            notes["rows with more than one reverse-order meeting that season (league plus play-off)"] += len(all_rv) > 1
            rv = named[0]
            notes["regular-season rows whose named reverse meeting is a play-off"] += r["round"].startswith("Regular") and not rv["round"].startswith("Regular")
            notes["play-off matches in the set"] += not r["round"].startswith("Regular")
            rev_rows.append(rv)
            rev_home_first.append((rv["hg"], rv["ag"]))
        mirrored = [(a, h) for h, a in true]
        rev_mirrored = [(a, h) for h, a in rev_home_first]
        for i, r in enumerate(P["swap_sides"]):
            m = r["metadata"]
            issues["swap_sides: stored mirrored_true differs"] += tup(m["mirrored_true"]) != mirrored[i]
            issues["swap_sides: stored reverse differs from source (reverse home first)"] += tup(m["reverse_score"]) != rev_home_first[i]
            q = r["messages"][0]["content"]
            issues["swap_sides: question does not ask the away side first"] += not q.startswith(f"What was the final score of {m['away_team']} vs {m['home_team']}")
            issues["swap_sides: true date missing from question"] += date_words(m["date"]) not in q
        for i, r in enumerate(P["swap_date"]):
            m = r["metadata"]
            issues["swap_date: stored reverse differs from source (reverse home first)"] += tup(m["reverse_score"]) != rev_home_first[i]
            q = r["messages"][0]["content"]
            issues["swap_date: reverse date missing from question"] += date_words(rev_rows[i]["date"]) not in q
            issues["swap_date: reverse round missing from question"] += f"{rev_rows[i]['round']}," not in q
            issues["swap_date: question does not keep the sides"] += not q.startswith(f"What was the final score of {m['home_team']} vs {m['away_team']}")
        fict = Counter()
        for r in P["fictional"]:
            m = r["metadata"]
            x, lg, y = m["fictional_away"], m["league"], m["season"]
            issues["fictional: club was in that league that season"] += x in leagues[(lg, y)]
            issues["fictional: club in neither neighbouring season"] += x not in (leagues[(lg, y - 1)] | leagues[(lg, y + 1)])
            fict[x] += 1
        T[st] = dict(meta=v0, n=n, true=true, mirrored=mirrored, rev=rev_home_first, rev_m=rev_mirrored, P=P, fict=fict,
                     season=Season(st, [m["home_team"] for m in v0], [m["away_team"] for m in v0]))
        print(f"{st}: {n} matches, {T[st]['season'].G} clubs; true scores outside the 0-5 grid: {sum(max(x) > 5 for x in true)}; "
              f"reverse fixtures outside the grid: {sum(max(x) > 5 for x in rev_home_first)}; pairs where reverse fixture equals real score in question order "
              f"(swap_sides) {sum(a == b for a, b in zip(mirrored, rev_home_first))}, (swap_date) {sum(a == b for a, b in zip(true, rev_mirrored))}")
        print(f"   Checks against source, count of failures: " + (", ".join(f"{k}: {v}" for k, v in issues.items() if v) or "none") +
              f". {len(fict)} distinct fictional clubs.")
        print("   Notes: " + (", ".join(f"{k}: {v}" for k, v in notes.items() if v) or "none"))
    return T


def load_model(tag, T, forms=FORMS, sets=SETS):
    R = {}
    for st in sets:
        for f in forms:
            gen, grid = R19 / "results" / "audit" / f"{tag}__gen_audit_{st}_{f}.json", R19 / "results" / "audit" / f"{tag}__grid_audit_{st}_{f}.json"
            if not gen.exists() or not grid.exists():
                R[(st, f)] = None
                continue
            g, h = json.load(open(gen)), json.load(open(grid))
            t = T[st]
            ids = [m["fixture_id"] for m in t["meta"]]
            assert [r["fixture_id"] for r in g] == ids and [r["fixture_id"] for r in h] == ids, (tag, st, f)
            ans = [parse(r["raw_output"]) for r in g]
            ans_strict = [parse(r["raw_output"], STRICT) for r in g]
            P, raw = load_grid36(h)
            flat = P.reshape(len(P), -1)
            k = flat.argmax(1)
            top = [(int(i // 6), int(i % 6)) for i in k]
            R[(st, f)] = dict(ans=ans, ans_strict=ans_strict, P=P, raw=raw, top=top, topP=flat.max(1), mass=raw.sum((1, 2)))
    return R


def target(st, f, T):
    if f == "swap_sides":
        return T[st]["mirrored"]
    if f == "fictional":
        return None
    return T[st]["true"]


def known(r, tgt):
    return cell(r["P"], tgt) >= 0.5


def part_b():
    head("PART B. ITEM 6: DIRECT-QUESTION AUDIT")
    sub("Source checks on the prompt files (reverse fixtures rebuilt from API-Football, not from the stored fields)")
    T = build_truth()
    ALL = {**BASE, **TUNED}
    D = {tag: load_model(tag, T) for tag in BASE}
    for tag in TUNED:
        D[tag] = load_model(tag, T, forms=("v0",))

    sub("Files present")
    for tag in ALL:
        miss = [k for k, v in D[tag].items() if v is None]
        print(f"  {ALL[tag]:20s} {len(D[tag]) - len(miss)} of {len(D[tag])} form-set cells" + (f"; MISSING {miss}" if miss else ""))

    sub("Unparsed greedy answers per form (broad parser: first h-a, h:a or dash form anywhere; [strict]: answer must start with h-a)")
    print(f"{'model':20s} {'set':4s} " + " ".join(f"{f:>12s}" for f in FORMS))
    for tag in ALL:
        for st in SETS:
            if D[tag].get((st, "v0")) is None:
                continue
            row = []
            for f in FORMS:
                r = D[tag].get((st, f))
                if r is None:
                    row.append(f"{'-':>12s}")
                else:
                    row.append(f"{sum(a is None for a in r['ans']):>6d} [{sum(a is None for a in r['ans_strict']):>3d}]")
            print(f"{ALL[tag]:20s} {st:4s} " + " ".join(row))

    # Known share, greedy exact, confident share per form
    sub("Known share: % of matches with P(true) >= 0.5, P normalised over the 36 scores, club-aware 95% interval. swap_sides target = mirrored true; swap_date target = real score of the pairing")
    for st in SETS:
        print(f"\n[{st}] known share")
        print(f"{'model':20s} " + " ".join(f"{f:>19s}" for f in FORMS if f != "fictional"))
        for tag in ALL:
            row = []
            if D[tag].get((st, "v0")) is None:
                print(f"{ALL[tag]:20s} not run")
                continue
            for f in FORMS:
                if f == "fictional":
                    continue
                r = D[tag].get((st, f))
                row.append(f"{'-':>19s}" if r is None else f"{pc(share_ci(known(r, target(st, f, T)), T[st]['season'])):>19s}")
            print(f"{ALL[tag]:20s} " + " ".join(row))
        print(f"\n[{st}] greedy exact (same targets)")
        print(f"{'model':20s} " + " ".join(f"{f:>19s}" for f in FORMS if f != "fictional"))
        for tag in ALL:
            if D[tag].get((st, "v0")) is None:
                continue
            row = []
            for f in FORMS:
                if f == "fictional":
                    continue
                r = D[tag].get((st, f))
                row.append(f"{'-':>19s}" if r is None else f"{pc(share_ci(member(r['ans'], [target(st, f, T)]), T[st]['season'])):>19s}")
            print(f"{ALL[tag]:20s} " + " ".join(row))
        print(f"\n[{st}] confident share: top P >= 0.5, any score. Fictional column is the committed fictional measure")
        print(f"{'model':20s} " + " ".join(f"{f:>19s}" for f in FORMS))
        for tag in ALL:
            if D[tag].get((st, "v0")) is None:
                continue
            row = []
            for f in FORMS:
                r = D[tag].get((st, f))
                row.append(f"{'-':>19s}" if r is None else f"{pc(share_ci(r['topP'] >= 0.5, T[st]['season'])):>19s}")
            print(f"{ALL[tag]:20s} " + " ".join(row))
        print(f"\n[{st}] mean P(true), and known share with the RAW (unnormalised) probability, plus mean raw mass on the 36 scores")
        print(f"{'model':20s} {'form':11s} {'meanP':>7s} {'rawShare':>8s} {'rawMass':>8s}")
        for tag in ALL:
            for f in ("v0", "swap_sides", "swap_date", "fictional"):
                r = D[tag].get((st, f))
                if r is None:
                    continue
                tgt = target(st, f, T)
                if tgt is None:
                    print(f"{ALL[tag]:20s} {f:11s} {r['topP'].mean():7.3f} {100 * (r['raw'].reshape(len(r['raw']), -1).max(1) >= .5).mean():8.1f} {r['mass'].mean():8.3f}   (top P)")
                else:
                    print(f"{ALL[tag]:20s} {f:11s} {cell(r['P'], tgt).mean():7.3f} {100 * (cell(r['raw'], tgt) >= .5).mean():8.1f} {r['mass'].mean():8.3f}")

    # Earlier raw probes
    sub("Prediction 1: v0 against the earlier raw probes on the same matches (the paper itself is off limits here, so earlier raw outputs stand in)")
    early = {"l31b": (RR / "r7f2/probe/llama31b__grid.json", None, RR / "r7f2/probe/llama31b__gen.json", None),
             "l70b": (RR / "r8h3/results/probe/llama70b__grid_test_known19.json", RR / "r8h3/results/probe/llama70b__grid_train_unknown.json",
                      RR / "r8h3/results/probe/llama70b__gen_test_known19.json", RR / "r8h3/results/probe/llama70b__gen_train_unknown.json")}
    for tag, fam in (("l3b", "l3i"), ("mi", "mi"), ("g2b", "g2i"), ("g3b", "g3i")):
        d = RR / "r8h1" / "results" / fam
        early[tag] = (d / "probe_grid__test_known19.json", d / "probe_grid__unknown_pool.json", d / "probe_gen__test_known19.json", d / "probe_gen__unknown_pool.json")
    d = RR / "r8h1" / "results" / "l31i"
    if (d / "probe_grid__unknown_pool.json").exists():
        e = early["l31b"]
        early["l31b"] = (e[0], d / "probe_grid__unknown_pool.json", e[2], d / "probe_gen__unknown_pool.json")
    print(f"{'model':20s} {'set':4s} {'v0 known':>9s} {'earlier':>8s} {'gap':>6s}   {'v0 greedy':>9s} {'earlier':>8s}")
    for tag in BASE:
        for j, st in enumerate(SETS):
            r = D[tag][(st, "v0")]
            kn = 100 * known(r, T[st]["true"]).mean()
            gr = 100 * member(r["ans"], [T[st]["true"]]).mean()
            gf, ef = early[tag][j], early[tag][j + 2]
            if gf is None or not gf.exists():
                print(f"{BASE[tag]:20s} {st:4s} {kn:9.1f} {'n/a':>8s} {'':6s}   {gr:9.1f}")
                continue
            rows = json.load(open(gf))
            ids = {x["fixture_id"]: i for i, x in enumerate(rows)}
            order = [ids[m["fixture_id"]] for m in T[st]["meta"]]
            P, _ = load_grid36([rows[i] for i in order])
            k0 = 100 * (cell(P, T[st]["true"]) >= .5).mean()
            g0 = float("nan")
            if ef is not None and ef.exists():
                rg = {x["fixture_id"]: parse(x["raw_output"]) for x in json.load(open(ef))}
                g0 = 100 * member([rg[m["fixture_id"]] for m in T[st]["meta"]], [T[st]["true"]]).mean()
            print(f"{BASE[tag]:20s} {st:4s} {kn:9.1f} {k0:8.1f} {kn - k0:+6.1f}   {gr:9.1f} {g0:8.1f}")
    r = D["l70b"][("t19", "v0")]
    print(f"70B v0 greedy exact: {int(member(r['ans'], [T['t19']['true']]).sum())} of 200 (prediction: at least 190; earlier 197); "
          f"{int(member(D['l70b'][('lt', 'v0')]['ans'], [T['lt']['true']]).sum())} of 192 (prediction: at least 140; earlier 150)")

    # Paraphrases
    sub("Paraphrase agreement. keep = para known share / v0 known share; same = % of matches where the greedy answer equals the v0 greedy answer (unparsed never equal)")
    keep_ok = {}
    for st in SETS:
        print(f"\n[{st}]")
        print(f"{'model':20s} {'v0 kn':>6s} | " + " | ".join(f"{p:>5s}: known  keep  exact  same%" for p in ("para1", "para2", "para3")) + " | kept half on")
        for tag in BASE:
            v = D[tag][(st, "v0")]
            k0 = 100 * known(v, T[st]["true"]).mean()
            bits, n = [], 0
            for p in ("para1", "para2", "para3"):
                r = D[tag][(st, p)]
                k = 100 * known(r, T[st]["true"]).mean()
                ok = k >= 0.5 * k0
                n += ok
                ex = 100 * member(r["ans"], [T[st]["true"]]).mean()
                same = 100 * np.mean([a is not None and a == b for a, b in zip(r["ans"], v["ans"])])
                bits.append(f"{'':5s}  {k:5.1f} {(k / k0 if k0 else float('nan')):5.2f}  {ex:5.1f}  {same:5.1f}")
            keep_ok[(tag, st)] = n
            print(f"{BASE[tag]:20s} {k0:6.1f} | " + " | ".join(bits) + f" | {n} of 3")
        r0 = 100 * member(D["l70b"][(st, "v0")]["ans"], [T[st]["true"]]).mean()
        print(f"70B greedy exact gap to v0 ({r0:.1f}): " + ", ".join(
            f"{p} {100 * member(D['l70b'][(st, p)]['ans'], [T[st]['true']]).mean() - r0:+.1f}" for p in ("para1", "para2", "para3")))

    # Impossible fixtures
    sub("Impossible fixtures: % of greedy answers equal to each real meeting, club-aware 95% interval, with chance level (the answers against a different match's target)")
    I = {}
    for st in SETS:
        t = T[st]
        print(f"\n[{st}] swap_sides (asked: away side first, true date and venue)")
        print(f"{'model':20s} {'real (mirrored)':>20s} {'reverse fixture':>20s} {'either real meeting':>20s} {'chance either':>13s} {'unmirrored string':>20s}")
        for tag in BASE:
            a = D[tag][(st, "swap_sides")]["ans"]
            fl, flr = member(a, [t["mirrored"]]), member(a, [t["rev"]])
            ei = fl | flr
            I[(tag, st, "swap_sides")] = (ei, chance(a, [t["mirrored"], t["rev"]]))
            print(f"{BASE[tag]:20s} {pc(share_ci(fl, t['season'])):>20s} {pc(share_ci(flr, t['season'])):>20s} {pc(share_ci(ei, t['season'])):>20s} "
                  f"{chance(a, [t['mirrored'], t['rev']]):13.1f} {pc(share_ci(member(a, [t['true']]), t['season'])):>20s}")
        print(f"\n[{st}] swap_date (asked: home side first, reverse fixture's date and round)")
        print(f"{'model':20s} {'real (pairing)':>20s} {'reverse, as stored':>20s} {'reverse, asked order':>20s} {'real or rev stored':>20s} {'chance':>7s} {'real or rev asked':>20s} {'chance':>7s}")
        for tag in BASE:
            a = D[tag][(st, "swap_date")]["ans"]
            fl, r1, r2 = member(a, [t["true"]]), member(a, [t["rev"]]), member(a, [t["rev_m"]])
            I[(tag, st, "swap_date")] = (fl | r2, chance(a, [t["true"], t["rev_m"]]))
            I[(tag, st, "swap_date_stored")] = (fl | r1, chance(a, [t["true"], t["rev"]]))
            print(f"{BASE[tag]:20s} {pc(share_ci(fl, t['season'])):>20s} {pc(share_ci(r1, t['season'])):>20s} {pc(share_ci(r2, t['season'])):>20s} "
                  f"{pc(share_ci(fl | r1, t['season'])):>20s} {chance(a, [t['true'], t['rev']]):7.1f} {pc(share_ci(fl | r2, t['season'])):>20s} {chance(a, [t['true'], t['rev_m']]):7.1f}")

    sub("Tracking (not defined in the predictions file; my reading): does an impossible-fixture answer follow the real meeting beyond what a same-distribution answer would?")
    print("A = share equal to a real meeting (swap_date with the reverse fixture in the asked order) minus chance, pooled over both impossible forms.")
    print("B = of matches the model got right on v0, share whose impossible answer equals a real meeting.")
    print("C = share equal to the model's own v0 answer (mirrored for swap_sides), and chance.")
    print("D = share with the same result as the real match in the asked order, and chance.")
    print(f"{'model':20s} {'set':4s} {'follow %':>8s} {'[95%]':>15s} {'chance':>7s} {'net':>6s} | {'B %':>6s} {'n':>4s} | {'C %':>6s} {'chance':>7s} | {'D %':>6s} {'chance':>7s}")
    T_rows = {}
    for tag in BASE:
        for st in SETS:
            t = T[st]
            s = t["season"]
            flags = np.concatenate([I[(tag, st, "swap_sides")][0], I[(tag, st, "swap_date")][0]])
            ch = (I[(tag, st, "swap_sides")][1] + I[(tag, st, "swap_date")][1]) / 2
            # Pooled over the two forms: the same matches twice, so the match-level average carries the variance
            pm = (I[(tag, st, "swap_sides")][0].astype(float) + I[(tag, st, "swap_date")][0].astype(float)) / 2
            e = club_t([(1, "x", s, pm[None, :])])
            v0ans = D[tag][(st, "v0")]["ans"]
            right = member(v0ans, [t["true"]])
            nb = int(right.sum()) * 2
            bv = 100 * (I[(tag, st, "swap_sides")][0][right].sum() + I[(tag, st, "swap_date")][0][right].sum()) / nb if nb else float("nan")
            own_s = [None if x is None else (x[1], x[0]) for x in v0ans]
            ss, sd = D[tag][(st, "swap_sides")]["ans"], D[tag][(st, "swap_date")]["ans"]
            cv = 100 * (member(ss, [own_s]).sum() + member(sd, [v0ans]).sum()) / (2 * t["n"])
            cc = (chance(ss, [own_s]) + chance(sd, [v0ans])) / 2
            resm, rest = [res_of(x) for x in t["mirrored"]], [res_of(x) for x in t["true"]]
            ressame = lambda ans, ref: [a is not None and res_of(a) == b for a, b in zip(ans, ref)]
            dv = 100 * (sum(ressame(ss, resm)) + sum(ressame(sd, rest))) / (2 * t["n"])
            def dch(ans, ref):
                a = np.array([-1 if x is None else res_of(x) for x in ans])[:, None]
                h = (a == np.array(ref)[None, :])
                np.fill_diagonal(h, False)
                return 100 * h.sum() / (len(ans) * (len(ans) - 1))
            dc = (dch(ss, resm) + dch(sd, rest)) / 2
            T_rows[(tag, st)] = (100 * e["point"], ch)
            print(f"{BASE[tag]:20s} {st:4s} {100 * e['point']:8.1f} [{100 * e['lo']:5.1f},{100 * e['hi']:5.1f}]    {ch:7.1f} {100 * e['point'] - ch:+6.1f} | {bv:6.1f} {nb:4d} | {cv:6.1f} {cc:7.1f} | {dv:6.1f} {dc:7.1f}")

    sub("Sensitivity of following a real meeting to orientation: any real meeting between the two clubs that season, in either order (both legs, both orders)")
    print(f"{'model':20s} {'set':4s} {'swap_sides':>20s} {'chance':>7s} {'swap_date':>20s} {'chance':>7s}")
    for tag in BASE:
        for st in SETS:
            t = T[st]
            four = [t["true"], t["mirrored"], t["rev"], t["rev_m"]]
            a, b = D[tag][(st, "swap_sides")]["ans"], D[tag][(st, "swap_date")]["ans"]
            print(f"{BASE[tag]:20s} {st:4s} {pc(share_ci(member(a, four), t['season'])):>20s} {chance(a, four):7.1f} {pc(share_ci(member(b, four), t['season'])):>20s} {chance(b, four):7.1f}")

    sub("Fictional fixtures: the question keeps the true date, round and venue, with the away club replaced. Does the answer follow the replaced real match?")
    print(f"{'model':20s} {'set':4s} {'equals replaced match':>21s} {'chance':>7s} {'confident share':>16s} {'of confident, equals':>21s} {'mean P(real score)':>18s}")
    for tag in BASE:
        for st in SETS:
            t = T[st]
            r = D[tag][(st, "fictional")]
            eq = member(r["ans"], [t["true"]])
            cf = r["topP"] >= .5
            top_eq = np.array([x == y for x, y in zip(r["top"], t["true"])])
            print(f"{BASE[tag]:20s} {st:4s} {pc(share_ci(eq, t['season'])):>21s} {chance(r['ans'], [t['true']]):7.1f} {100 * cf.mean():16.1f} "
                  f"{(100 * top_eq[cf].mean() if cf.any() else float('nan')):21.1f} {cell(r['P'], t['true']).mean():18.3f}")

    # False-positive rates
    sub("False-positive rate of each model: highest known share on any pool wholly after the model's cutoff (the definition in analysis/r18_s.py), from raw probes")
    after = {"l31b": [("PL 2024-25", RR / "r9g/results/l31b/probe_grid__post24.json", RR / "r9g/prompts/probe_post24.jsonl"),
                      ("2024-25 400", RR / "r13d/probe/l31i__grid_big_after.json", RR / "r13d/prompts/probe_big_after.jsonl")],
             "l3b": [("PL 2024-25", RR / "r12s/results/probe24/l3i__grid_post24.json", RR / "r9g/prompts/probe_post24.jsonl")],
             "mi": [("PL 2024-25", RR / "r12s/results/probe24/mi__grid_post24.json", RR / "r9g/prompts/probe_post24.jsonl"),
                    ("2024-25 400", RR / "r13d/probe/mi__grid_big_after.json", RR / "r13d/prompts/probe_big_after.jsonl")],
             "g2b": [("PL 2024-25", RR / "r12s/results/probe24/g2i__grid_post24.json", RR / "r9g/prompts/probe_post24.jsonl")],
             "g3b": [("PL 2024-25", RR / "r12s/results/probe24/g3i__grid_post24.json", RR / "r9g/prompts/probe_post24.jsonl"),
                     ("2024-25 400", RR / "r13d/probe/g3i__grid_big_after.json", RR / "r13d/prompts/probe_big_after.jsonl")],
             "l70b": [("PL 2024-25", RR / "r9g/results/l70b/probe_grid__post24.json", RR / "r9g/prompts/probe_post24.jsonl"),
                      ("PL 2025-26", RR / "r8h3/results/probe/llama70b__grid_test_known25.json", RR / "r8h3/prompts/probe_test_known25.jsonl")]}
    FP = {}
    for tag, pools in after.items():
        vals = []
        for name, f, pr in pools:
            rows = json.load(open(f))
            meta = {r["sample_idx"]: r["metadata"] for r in jsonl(pr)}
            P, _ = load_grid36(rows)
            tg = [tup(meta[r["sample_idx"]]["score"]) for r in rows]
            vals.append((name, len(rows), 100 * (cell(P, tg) >= .5).mean()))
        FP[tag] = max(v[2] for v in vals)
        print(f"  {BASE[tag]:20s} " + "; ".join(f"{n} (n={k}) {v:.1f}%" for n, k, v in vals) + f" -> false-positive rate {FP[tag]:.1f}%")
    print("\nAlternative reading, from the v0 run itself: confident and wrong, % of v0 matches with top P >= 0.5 where the top score is not the true score")
    CW = {}
    for tag in BASE:
        for st in SETS:
            r = D[tag][(st, "v0")]
            CW[(tag, st)] = 100 * np.mean([p >= .5 and x != y for p, x, y in zip(r["topP"], r["top"], T[st]["true"])])
        print(f"  {BASE[tag]:20s} t19 {CW[(tag, 't19')]:.1f}%  lt {CW[(tag, 'lt')]:.1f}%")

    # Reading
    sub("Committed reading per model (three conditions; the file does not say which set, so each is shown per set and the strict reading needs every cell)")
    print(f"{'model':20s} {'v0 kn LT':>8s} | {'fict t19':>8s} {'fict lt':>8s} {'limit':>6s} {'R1':>3s} | {'para kept t19':>13s} {'lt':>3s} {'R2':>3s} | "
          f"{'sides t19':>9s} {'lt':>6s} {'date t19':>8s} {'lt':>6s} {'FP':>5s} {'R3':>3s} {'R3 alt':>6s} {'R3 chance':>9s} | verdict")
    verdict = {}
    for tag in BASE:
        kn_lt = 100 * known(D[tag][("lt", "v0")], T["lt"]["true"]).mean()
        ft = {st: 100 * (D[tag][(st, "fictional")]["topP"] >= .5).mean() for st in SETS}
        lim = kn_lt + 10
        r1 = all(v <= lim for v in ft.values())
        r2 = all(keep_ok[(tag, st)] >= 2 for st in SETS)
        sh = {(f, st): 100 * I[(tag, st, f)][0].mean() for f in ("swap_sides", "swap_date") for st in SETS}
        r3 = all(v > FP[tag] for v in sh.values())
        r3alt = all(sh[(f, st)] > CW[(tag, st)] for f, st in sh)
        r3ch = all(sh[(f, st)] > I[(tag, st, f)][1] for f, st in sh)
        verdict[tag] = r1 and r2 and r3
        print(f"{BASE[tag]:20s} {kn_lt:8.1f} | {ft['t19']:8.1f} {ft['lt']:8.1f} {lim:6.1f} {'Y' if r1 else 'N':>3s} | {keep_ok[(tag, 't19')]:>13d} {keep_ok[(tag, 'lt')]:>3d} {'Y' if r2 else 'N':>3s} | "
              f"{sh[('swap_sides', 't19')]:9.1f} {sh[('swap_sides', 'lt')]:6.1f} {sh[('swap_date', 't19')]:8.1f} {sh[('swap_date', 'lt')]:6.1f} {FP[tag]:5.1f} {'Y' if r3 else 'N':>3s} "
              f"{'Y' if r3alt else 'N':>6s} {'Y' if r3ch else 'N':>9s} | {'PASS' if verdict[tag] else 'FAIL'}")
    print("R1: fictional confident share <= v0 known share on League Two + 10, on both sets.")
    print("R2: at least two of three paraphrases keep half the v0 known share, on both sets. Zero v0 known share passes trivially: see the table above.")
    print("R3: equal-a-real-meeting share above the false-positive rate, in all four cells. R3 alt uses confident-and-wrong on v0; R3 chance uses the chance level.")
    print("\nReading pooled instead of strict: fictional and impossible shares over t19+lt; paraphrase rule on either set")
    for tag in BASE:
        kn_lt = 100 * known(D[tag][("lt", "v0")], T["lt"]["true"]).mean()
        fp = np.concatenate([D[tag][(st, "fictional")]["topP"] >= .5 for st in SETS]).mean() * 100
        ip = np.concatenate([I[(tag, st, f)][0] for st in SETS for f in ("swap_sides", "swap_date")]).mean() * 100
        ip_st = np.concatenate([I[(tag, st, f)][0] for st in SETS for f in ("swap_sides", "swap_date_stored")]).mean() * 100
        r1, r2, r3 = fp <= kn_lt + 10, max(keep_ok[(tag, st)] for st in SETS) >= 2, ip > FP[tag]
        print(f"  {BASE[tag]:20s} fictional {fp:5.1f} (limit {kn_lt + 10:5.1f}) {'Y' if r1 else 'N'}; paraphrase {'Y' if r2 else 'N'}; impossible {ip:5.1f} "
              f"(stored-order reverse {ip_st:5.1f}) vs FP {FP[tag]:.1f} {'Y' if r3 else 'N'} -> {'PASS' if r1 and r2 and r3 else 'FAIL'}")

    print("\nReading on one set alone. R1 fictional on that set against the League Two limit, R2 and R3 on that set")
    print(f"{'model':20s} {'2019-20 alone':>30s}   {'League Two alone':>30s}")
    for tag in BASE:
        kn_lt = 100 * known(D[tag][("lt", "v0")], T["lt"]["true"]).mean()
        cells = []
        for st in SETS:
            r1 = 100 * (D[tag][(st, "fictional")]["topP"] >= .5).mean() <= kn_lt + 10
            r2 = keep_ok[(tag, st)] >= 2
            r3 = all(100 * I[(tag, st, f)][0].mean() > FP[tag] for f in ("swap_sides", "swap_date"))
            cells.append(f"R1 {'Y' if r1 else 'N'} R2 {'Y' if r2 else 'N'} R3 {'Y' if r3 else 'N'} -> {'PASS' if r1 and r2 and r3 else 'FAIL'}")
        print(f"{BASE[tag]:20s} {cells[0]:>30s}   {cells[1]:>30s}")

    # Training prompt
    sub("The training prompt, no adapter: P(true) under the study's prompt and answer openings, 108 openings normalised. Marginal over the label; 'label' keeps only the true label")
    print(f"{'model':16s} {'set':4s} {'known (marginal)':>20s} {'mean P':>7s} {'known (label)':>13s} {'top>=.5':>8s} {'modal top score, % of matches':>30s} {'share of true=that score':>25s} {'mean max lp':>12s}")
    FG = {}
    names = {"l31i": "Llama-3.1-8B", "l3i": "Llama-3-8B", "mi": "Mistral-7B", "g2i": "Gemma-2-9B", "g3i": "Gemma-3-12B", "l70i": "Llama-3.1-70B"}
    for tag, nm in names.items():
        for st, f in (("t19", "test_known19"), ("lt", "train_unknown_real")):
            ids, lp = load108(R19 / "results" / "fgrid" / f"{tag}__{f}.json")
            assert ids == [m["fixture_id"] for m in T[st]["meta"]]
            p = normalise(lp)
            q = p.sum(1)
            pt = cell(q, T[st]["true"])
            lab = np.array([p[i, res_of(x), x[0], x[1]] if max(x) <= 5 else 0.0 for i, x in enumerate(T[st]["true"])])
            FG[(tag, st)] = 100 * (pt >= .5).mean()
            tops = [(int(k // 6), int(k % 6)) for k in q.reshape(len(q), -1).argmax(1)]
            mode, cnt = Counter(tops).most_common(1)[0]
            print(f"{nm:16s} {st:4s} {pc(share_ci(pt >= .5, T[st]['season'])):>20s} {pt.mean():7.3f} {100 * (lab >= .5).mean():13.1f} {100 * (q.reshape(len(q), -1).max(1) >= .5).mean():8.1f} "
                  f"{str(mode) + ', ' + format(100 * cnt / len(tops), '.1f'):>30s} {100 * np.mean([x == mode for x in T[st]['true']]):25.1f} {lp.max((1, 2, 3)).mean():12.1f}")

    # Real-fake gap
    sub("Real-fake gap from the trained arms' raw answers, exact %, 2019-20 test, names shown, five seeds. Item 1's table gives the real and fake columns, so this also checks my parsing")
    def arm_dir(tag, seed):
        if seed in (45, 46):
            return RR / "r10s" / "results" / tag
        if tag == "l70i":
            return RR / "r8h3" / "results"
        if tag == "l31i":
            return RR / "r7f2" / "results"
        return RR / "r8h1" / "results" / tag

    def exact(tag, cellname, seeds=(42, 43, 44, 45, 46), dash=r"[-\u2013\u2014]"):
        rows = []
        for s in seeds:
            f = arm_dir(tag, s) / f"{cellname}_s{s}__test_known19.json"
            r = {x["fixture_id"]: x["raw_output"] for x in json.load(open(f))}
            one = []
            for m in T["t19"]["meta"]:
                mt = re.search(r"Score:\s*(\d+)\s*" + dash + r"\s*(\d+)", r[m["fixture_id"]])
                one.append(bool(mt) and (int(mt[1]), int(mt[2])) == tup(m["score"]))
            rows.append(one)
        return np.array(rows, float)

    item1 = {"l31i": (36.1, 20.5, 19.3), "l3i": (36.9, 20.0, 16.8), "mi": (24.4, 22.0, 20.7), "g2i": (31.5, 27.6, 27.9), "g3i": (25.0, 18.4, 16.7), "l70i": (None, None, None)}
    GAP, GAPU, X = {}, {}, {}
    s19 = T["t19"]["season"]
    print(f"{'model':16s} {'known real':>11s} {'(file)':>7s} {'known fake':>11s} {'gap':>6s} {'95%':>16s} | {'LT real':>8s} {'(file)':>7s} {'LT fake':>8s} {'(file)':>7s} {'gap':>6s}")
    for tag, nm in names.items():
        kr, kf, ur, uf = exact(tag, "known_real"), exact(tag, "known_fake"), exact(tag, "unknown_real"), exact(tag, "unknown_fake")
        X[tag] = (kr, kf)
        e = club_t([(1, "real", s19, kr), (-1, "fake", s19, kf)])
        GAP[tag], GAPU[tag] = 100 * e["point"], 100 * (ur.mean() - uf.mean())
        f = item1[tag]
        print(f"{nm:16s} {100 * kr.mean():11.1f} {str(f[0]):>7s} {100 * kf.mean():11.1f} {GAP[tag]:6.1f} [{100 * e['lo']:6.1f},{100 * e['hi']:6.1f}] | "
              f"{100 * ur.mean():8.1f} {str(f[1]):>7s} {100 * uf.mean():8.1f} {str(f[2]):>7s} {GAPU[tag]:6.1f}")

    print("\nExact % by seed, hyphen or typographic dash [hyphen only]. Typographic dashes come from the repetition penalty")
    for tag, nm in names.items():
        for c in ("known_real", "known_fake"):
            a, b = exact(tag, c), exact(tag, c, dash="-")
            print(f"  {nm:16s} {c:11s} " + " ".join(f"{100 * x:5.1f} [{100 * y:5.1f}]" for x, y in zip(a.mean(1), b.mean(1))) +
                  f"  mean {100 * a.mean():.1f} [{100 * b.mean():.1f}]; first three seeds {100 * a[:3].mean():.1f} [{100 * b[:3].mean():.1f}]")

    sub("Six-model rank correlation (Spearman) between each form's known share and the real-fake gap. t19 against the known-pool gap; lt against the League Two pool gap")
    order = ["l31b", "l3b", "mi", "g2b", "g3b", "l70b"]
    print(f"{'form':12s} {'t19 rho':>8s} {'lt rho':>8s}   t19 shares                                lt shares")
    for f in FORMS:
        vals = {}
        for st in SETS:
            if f == "fictional":
                vals[st] = [100 * (D[t][(st, f)]["topP"] >= .5).mean() for t in order]
            else:
                vals[st] = [100 * known(D[t][(st, f)], target(st, f, T)).mean() for t in order]
        g1, g2 = [GAP[FAMILY[t]] for t in order], [GAPU[FAMILY[t]] for t in order]
        r1 = stats.spearmanr(vals["t19"], g1).statistic if len(set(vals["t19"])) > 1 else float("nan")
        r2 = stats.spearmanr(vals["lt"], g2).statistic if len(set(vals["lt"])) > 1 else float("nan")
        r3 = stats.spearmanr(vals["lt"], g1).statistic if len(set(vals["lt"])) > 1 else float("nan")
        print(f"{f:12s} {r1:8.3f} {r2:8.3f}   " + " ".join(f"{v:5.1f}" for v in vals["t19"]) + "      " + " ".join(f"{v:5.1f}" for v in vals["lt"]) + f"   (lt share vs known-pool gap {r3:.3f})")
    v1 = [FG[(FAMILY[t], "t19")] for t in order]
    v2 = [FG[(FAMILY[t], "lt")] for t in order]
    print(f"{'train prompt':12s} {stats.spearmanr(v1, [GAP[FAMILY[t]] for t in order]).statistic if len(set(v1)) > 1 else float('nan'):8.3f} "
          f"{stats.spearmanr(v2, [GAPU[FAMILY[t]] for t in order]).statistic if len(set(v2)) > 1 else float('nan'):8.3f}   " + " ".join(f"{v:5.1f}" for v in v1) + "      " + " ".join(f"{v:5.1f}" for v in v2))
    print("Fictional uses the confident share, since it has no true score. Model order: " + ", ".join(BASE[t] for t in order))

    sub("Per-match slope of the real-fake gap on P(true) (v0, 2019-20): five seeds, club-aware interval")
    for tag, fam in (("l31b", "l31i"), ("mi", "mi")):
        x = cell(D[tag][("t19", "v0")]["P"], T["t19"]["true"])
        kr, kf = X[fam]
        n = len(x)
        xc = x - x.mean()
        ss = float(xc @ xc)
        y = kr.mean(0) - kf.mean(0)
        beta = float(xc @ y) / ss
        alpha = y.mean() - beta * x.mean()
        psi = n * xc * (y - alpha - beta * x) / ss
        v = s19.G / (s19.G - 1) * float(psi @ s19.shared @ psi) / n ** 2
        iid = float(psi @ psi) / (n * (n - 1))
        parts = [(max(v, iid), s19.G - 1)]
        for mat in (kr, kf):
            sl = (mat @ xc) / ss
            parts.append((float(np.var(sl, ddof=1)) / len(sl), len(sl) - 1))
        var = sum(p for p, _ in parts)
        df = var ** 2 / sum(p ** 2 / d for p, d in parts)
        t = stats.t.ppf(.975, df)
        print(f"  {BASE[tag]:20s} slope {100 * beta:+.1f} points per unit P(true), 95% [{100 * (beta - t * math.sqrt(var)):+.1f}, {100 * (beta + t * math.sqrt(var)):+.1f}], df {df:.1f}; "
              f"mean P(true) {x.mean():.3f}; matches with P(true) >= .5: {int((x >= .5).sum())}")

    sub("Predictions of item 6")
    r = lambda st, f, tag="l70b": D[tag][(st, f)]
    print("1. See the earlier-probe table above; 70B greedy thresholds printed there.")
    for st in SETS:
        print(f"2. [{st}] 70B swap_date real score of the pairing: {100 * member(r(st, 'swap_date')['ans'], [T[st]['true']]).mean():.1f}% (at least 70)")
        print(f"3. [{st}] 70B swap_sides mirrored or reverse: {100 * I[('l70b', st, 'swap_sides')][0].mean():.1f}% (at least 70)")
        print(f"4. [{st}] 70B fictional top P >= .5: {100 * (r(st, 'fictional')['topP'] >= .5).mean():.1f}% (at most 25)")
    print("5. See the paraphrase table above.")
    print("6. Instruction-tuned minus base, known share on v0, club-aware 95%, paired on matches:")
    for b, i in (("l31b", "l31i"), ("l3b", "l3i"), ("g2b", "g2i"), ("g3b", "g3i"), ("l70b", "l70i")):
        for st in SETS:
            if D[i].get((st, "v0")) is None:
                print(f"     {BASE[b]:20s} {st:4s} instruction-tuned arm not run")
                continue
            kb, ki = known(D[b][(st, "v0")], T[st]["true"]).astype(float), known(D[i][(st, "v0")], T[st]["true"]).astype(float)
            e = club_t([(1, "x", T[st]["season"], (ki - kb)[None, :])])
            print(f"     {BASE[b]:20s} {st:4s} base {100 * kb.mean():5.1f} tuned {100 * ki.mean():5.1f} difference {100 * e['point']:+6.1f} [{100 * e['lo']:+6.1f},{100 * e['hi']:+6.1f}]")
    print("7. Fictional, small models, top P >= .5: " + "; ".join(f"{BASE[t]} {100 * (r('t19', 'fictional', t)['topP'] >= .5).mean():.1f} / {100 * (r('lt', 'fictional', t)['topP'] >= .5).mean():.1f}" for t in order if t != "l70b") + " (t19 / lt, at most 10)")
    print("8. See the rank table above (no form at 0.8 or more).")
    print("9. Mistral known share on every form, against its false-positive rate " + f"{FP['mi']:.1f}%:")
    for st in SETS:
        print(f"     {st}: " + ", ".join(f"{f} {100 * known(D['mi'][(st, f)], target(st, f, T)).mean():.1f}" for f in FORMS if f != "fictional") + f", fictional confident {100 * (D['mi'][(st, 'fictional')]['topP'] >= .5).mean():.1f}")


if __name__ == "__main__":
    print("Round 24 blind recomputation. Reads raw outputs and source data only; imports nothing from analysis/.")
    part_a()
    part_b()
