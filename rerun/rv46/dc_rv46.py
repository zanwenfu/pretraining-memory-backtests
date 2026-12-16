"""Round rv46's Dixon-Coles line (notes/predictions_rv46_skill_forecaster.md, "The skill signal"): walk-forward Dixon-Coles forecasts
of Premier League matches, refit every Monday 00:00 UTC on results before that moment only, fitted ONLY on API-Football records.

Copied code (football-market, read-only; nothing there is changed):
  - fm_models.py is football-market src/models.py byte for byte (md5 15659889c0cb06c37c37859f09eccec0): poisson_matrix, DixonColes, wdl.
  - forecast() and fit_at() below are src/dc_forecast.py's (md5 4b287f90f7842f2d517ad3a935a44544) with four changes, each marked
    "rv46 change": (1) the records come from API-Football fixture files (rerun/external/api_football_raw/fixtures/L39_S*.json, finished
    matches only) through load_records(), never from history.load() (football-data.co.uk files, which must not feed any prompt);
    (2) every fit records the fixture ids it was trained on; (3) each output row carries the fixture id, the training count and the
    latest training kickoff; (4) the promoted teams' prior fit is recorded too; (5) the relegated clubs' strengths are averaged in
    sorted order (football-market iterates a set, whose order changes between Python processes, so the prior moved in its last bits
    from one run to the next; found by the laptop rebuild test). The arithmetic is otherwise unchanged: self_test_fm() runs
    football-market's own forecast() on the same records and the rates must agree within 1e-12 (laptop only: football-market is not
    on the cluster).
Settings: the Dec 7 baseline's command (analysis/dc_baseline_dec7.py: `dc_forecast.py OUT 2019-08-01 2020-08-01 3 0.0019 goals`):
ridge 3, decay xi 0.0019 per day, goals, YEARS_BACK 4, one setting for every season (review M8).

The no-look-ahead check (verify_no_lookahead) is independent of the fitter: it reads every training fixture's kickoff from the raw
files again (not from the table the fitter used) and refuses a forecast unless every result it was fitted on kicked off at least
3 hours before the refit moment, the refit moment is at or before the match's kickoff, and every training date is strictly before
the match's date (the prior fit of promoted teams included). A planted leak (a later match moved into the window; a refit after the
kickoff) must be refused: self_test().

    python dc_rv46.py --self-test [--fixtures DIR] [--fm FM_ROOT]   synthetic leak checks; with --fixtures also real-data leak checks;
                                                                  with --fm the identity check against football-market's own code
Every check raises explicitly (never assert).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fm_models  # noqa: E402  (football-market src/models.py, byte for byte)
from fm_models import DixonColes  # noqa: E402

FM_MODELS_MD5 = "15659889c0cb06c37c37859f09eccec0"
FM_FORECAST_MD5 = "4b287f90f7842f2d517ad3a935a44544"
YEARS_BACK = 4
RIDGE, XI, TARGET = 3.0, 0.0019, "goals"
MARGIN_H = 3  # a result counts as known only 3 hours after its kickoff
COMP = "EPL"
LEAGUE = 39
BANNED = ("football_data", "football-data", "footballdata", "couk", "odds", "/raw/odds")


class Leak(ValueError):
    """A look-ahead or a forbidden input; never an assert."""


def need(c, m):
    if not c:
        raise Leak(m)


if hashlib.md5((HERE / "fm_models.py").read_bytes()).hexdigest() != FM_MODELS_MD5:
    raise SystemExit("fm_models.py is not football-market's src/models.py (md5 15659889...)")


# ---- the records (rv46 change 1) -----------------------------------------------------------------------------------------------
def guard_path(p: Path) -> None:
    s = str(Path(p).resolve()).lower()
    need(not any(b in s for b in BANNED), f"REFUSED: {p} looks like a football-data.co.uk or odds path; only API-Football records may feed the line")


def fixture_files(fixture_dir: Path, league: int = LEAGUE) -> list[Path]:
    guard_path(fixture_dir)
    fs = sorted(Path(fixture_dir).glob(f"L{league}_S*.json"))
    need(fs, f"no L{league}_S*.json in {fixture_dir}")
    return fs


def raw_fixtures(fixture_dir: Path, league: int = LEAGUE) -> list[dict]:
    """Every finished match of the league, read from API-Football's own response format."""
    out = []
    for p in fixture_files(fixture_dir, league):
        guard_path(p)
        d = json.loads(p.read_text())
        need(isinstance(d, dict) and d.get("get") == "fixtures" and isinstance(d.get("response"), list),
             f"{p} is not an API-Football fixtures response")
        for f in d["response"]:
            need(f["league"]["id"] == league, f"{p}: a fixture of league {f['league']['id']}")
            if f["fixture"]["status"]["short"] != "FT":
                continue
            out.append({"id": f["fixture"]["id"], "ts": int(f["fixture"]["timestamp"]), "date": f["fixture"]["date"][:10],
                        "season": int(f["league"]["season"]), "home": f["teams"]["home"]["name"], "away": f["teams"]["away"]["name"],
                        "gh": int(f["score"]["fulltime"]["home"]), "ga": int(f["score"]["fulltime"]["away"])})
    ids = [r["id"] for r in out]
    need(len(ids) == len(set(ids)), "a fixture id appears twice")
    out.sort(key=lambda r: (r["ts"], r["id"]))
    return out


def load_records(fixture_dir: Path, league: int = LEAGUE) -> pd.DataFrame:
    """football-market's table layout (season, comp, kickoff, home, away, FTHG, FTAG, HxG, AxG), from API-Football records only."""
    rows = raw_fixtures(fixture_dir, league)
    df = pd.DataFrame([{"season": r["season"], "comp": COMP, "kickoff": pd.Timestamp(r["ts"], unit="s", tz="UTC"),
                        "home": r["home"], "away": r["away"], "FTHG": float(r["gh"]), "FTAG": float(r["ga"]),
                        "HxG": np.nan, "AxG": np.nan, "fixture_id": r["id"]} for r in rows])
    return df.sort_values(["kickoff", "fixture_id"]).reset_index(drop=True)


# ---- football-market's forecast() and fit_at(), copied (changes marked) ---------------------------------------------------------
FITS: dict = {}  # rv46 change 2: (comp, when) -> the fixture ids each fit was trained on


def season_of(df, comp, when):
    s = df[(df.comp == comp) & (df.kickoff >= when - pd.Timedelta(days=200)) & (df.kickoff <= when + pd.Timedelta(days=200))]
    return s.season.mode().iat[0] if len(s) else None


def forecast(df, start, end, ridge=1.0, xi=0.0019, target="goals", week_shift_days=0):
    """week_shift_days: 0 always, except in the self-test's planted leak (a refit moved later), which must be refused."""
    out = []
    test = df[(df.kickoff >= start) & (df.kickoff < end)]
    seasons = sorted(df.season.unique())
    prior_cache = {}
    prior_fit = {}  # rv46 change 4
    for comp in sorted(test.comp.unique()):
        tc = test[test.comp == comp]
        weeks = sorted({(k - pd.Timedelta(days=k.weekday())).normalize() for k in tc.kickoff})
        for w in weeks:
            games = tc[(tc.kickoff >= w) & (tc.kickoff < w + pd.Timedelta(days=7))]
            for season in sorted(games.season.unique()):
                g = games[games.season == season]
                # prior for promoted teams
                key = (comp, season, ridge, xi, target)
                if key not in prior_cache:
                    i = seasons.index(season)
                    prior = {}
                    if i > 0:
                        prev = seasons[i - 1]
                        cur_t = set(df[(df.comp == comp) & (df.season == season)][["home", "away"]].values.ravel())
                        prev_df = df[(df.comp == comp) & (df.season == prev)]
                        prev_t = set(prev_df[["home", "away"]].values.ravel())
                        end_prev = prev_df.kickoff.max() + pd.Timedelta(hours=6)
                        dcp = fit_at(df, comp, end_prev, ridge, xi, target, {})
                        prior_fit[key] = end_prev  # rv46 change 4
                        rel = [dcp.strengths()[t] for t in sorted(prev_t - cur_t) if t in dcp.strengths()]  # rv46 change 5
                        if rel:
                            pa = float(np.mean([r[0] for r in rel])); pdf = float(np.mean([r[1] for r in rel]))
                            prior = {t: (pa, pdf) for t in cur_t - prev_t}
                    prior_cache[key] = prior
                when = w + pd.Timedelta(days=week_shift_days)
                dc = fit_at(df, comp, when, ridge, xi, target, prior_cache[key])
                for r in g.itertuples():
                    lam, mu = dc.rates(r.home, r.away)
                    out.append(dict(comp=comp, season=season, kickoff=r.kickoff, home=r.home, away=r.away, lam=lam, mu=mu, rho=dc.rho,
                                    fit_time=when, hg=r.FTHG, ag=r.FTAG, unseen_home=r.home not in dc.idx, unseen_away=r.away not in dc.idx,
                                    fixture_id=int(r.fixture_id), train_n=len(FITS[(comp, when)]),  # rv46 change 3
                                    prior_fit_time=prior_fit.get(key), promoted_prior=bool(prior_cache[key]) and (
                                        r.home in prior_cache[key] or r.away in prior_cache[key])))
    return pd.DataFrame(out)


def fit_at(df, comp, when, ridge, xi, target, prior):
    tr = df[(df.comp == comp) & (df.kickoff < when) & (df.kickoff > when - pd.Timedelta(days=365 * YEARS_BACK))]
    FITS[(comp, when)] = [int(x) for x in tr.fixture_id.values]  # rv46 change 2
    if target == "xg":
        tr = tr.dropna(subset=["HxG", "AxG"])
        x, y = tr.HxG.values, tr.AxG.values
    elif target == "mix":
        hx = np.where(np.isnan(tr.HxG.values), tr.FTHG.values, tr.HxG.values)
        ax = np.where(np.isnan(tr.AxG.values), tr.FTAG.values, tr.AxG.values)
        x, y = 0.5 * (tr.FTHG.values + hx), 0.5 * (tr.FTAG.values + ax)
    else:
        x, y = tr.FTHG.values, tr.FTAG.values
    age = (when - tr.kickoff).dt.total_seconds().values / 86400
    return DixonColes(xi=xi, ridge=ridge).fit(tr.home.tolist(), tr.away.tolist(), x, y, age, prior=prior)


# ---- the independent no-look-ahead check ---------------------------------------------------------------------------------------
def verify_no_lookahead(fc: pd.DataFrame, raw: list[dict], comp: str = COMP) -> dict:
    """raw: the fixtures read again from the files (raw_fixtures). Every forecast's training fixtures (FITS) and its prior fit are
    checked against the RAW kickoffs: each training result kicked off >= 3 h before the refit moment, the refit is at or before the
    match's raw kickoff, and every training date is strictly before the match's date."""
    ts = {r["id"]: r["ts"] for r in raw}
    date = {r["id"]: r["date"] for r in raw}
    n = 0
    worst_gap_h = None
    for r in fc.itertuples():
        fid = int(r.fixture_id)
        need(fid in ts, f"forecast of {fid}: not a raw API-Football fixture")
        when = int(pd.Timestamp(r.fit_time).timestamp())
        need(when <= ts[fid], f"LEAK: the refit for {fid} ({pd.Timestamp(r.fit_time)}) is after its kickoff")
        fits = [((comp, r.fit_time), when)]
        if r.prior_fit_time is not None and not pd.isna(r.prior_fit_time):
            fits.append(((comp, r.prior_fit_time), int(pd.Timestamp(r.prior_fit_time).timestamp())))
        for key, w in fits:
            need(key in FITS, f"no record of the fit {key}")
            ids = FITS[key]
            need(fid not in ids, f"LEAK: {fid} is in its own training set")
            if ids:
                last = max(ts[i] for i in ids)
                need(last + MARGIN_H * 3600 <= w, f"LEAK: a result used for {fid} kicked off less than {MARGIN_H} h before the refit")
                need(max(date[i] for i in ids) < date[fid], f"LEAK: a result used for {fid} is dated on or after {date[fid]}")
                gap = (ts[fid] - last) / 3600
                worst_gap_h = gap if worst_gap_h is None else min(worst_gap_h, gap)
        n += 1
    return {"forecasts_checked": n, "smallest_hours_from_last_training_kickoff_to_match": worst_gap_h}


# ---- outputs --------------------------------------------------------------------------------------------------------------------
def probs(lam, mu, rho):
    """(home, draw, away) from football-market's full 0..10 matrix, and the matrix."""
    m = fm_models.poisson_matrix(lam, mu, rho)
    p = fm_models.wdl(m)
    return p / p.sum(), m


def percents(p) -> list[int]:
    """Whole percents summing to 100 (largest remainder; ties to the earlier of home, draw, away)."""
    raw = [100.0 * x for x in p]
    base = [int(np.floor(x)) for x in raw]
    left = 100 - sum(base)
    order = sorted(range(3), key=lambda i: (-(raw[i] - base[i]), i))
    for i in order[:left]:
        base[i] += 1
    need(sum(base) == 100 and all(0 <= b <= 100 for b in base), f"percents {base}")
    return base


LINE_FMT = ("Statistical forecast (Dixon-Coles, earlier results only): home win {h}%, draw {d}%, away win {a}%; "
            "expected goals: home {lam:.2f}, away {mu:.2f}")


def line_of(lam, mu, rho) -> tuple[str, dict]:
    p, m = probs(lam, mu, rho)
    h, d, a = percents(p)
    s = LINE_FMT.format(h=h, d=d, a=a, lam=lam, mu=mu)
    grid = m[:6, :6]
    return s, {"p": [float(x) for x in p], "pct": [h, d, a], "lam": float(lam), "mu": float(mu), "rho": float(rho),
               "grid36": [float(grid[i, j]) for i in range(6) for j in range(6)], "off_grid_mass": float(1 - grid.sum()),
               "likeliest": [int(x) for x in np.unravel_index(np.argmax(m), m.shape)]}


def forecast_seasons(df: pd.DataFrame, seasons) -> pd.DataFrame:
    parts = []
    for s in seasons:
        k = df[df.season == s].kickoff
        need(len(k) > 0, f"no finished matches of season {s}")
        parts.append(forecast(df, k.min(), k.max() + pd.Timedelta(seconds=1), RIDGE, XI, TARGET))
    return pd.concat(parts, ignore_index=True)


# ---- self-tests -----------------------------------------------------------------------------------------------------------------
def _synthetic(n_seasons=5, seed=0):
    """A small made-up league: 6 clubs, double round robin, one round a week, one season a year."""
    rng = np.random.default_rng(seed)
    clubs = [f"C{i}" for i in range(6)]
    att = rng.normal(0, 0.3, 6)
    rows, fid = [], 1
    for s in range(n_seasons):
        day0 = pd.Timestamp(f"{2010 + s}-08-07 14:00", tz="UTC")  # a Saturday
        rnd = 0
        for leg in range(2):
            for i in range(6):
                for j in range(6):
                    if i == j or (leg == 0 and j < i) or (leg == 1 and j > i):
                        continue
                    ko = day0 + pd.Timedelta(days=7 * (rnd // 3)) + pd.Timedelta(hours=rnd % 3)
                    rnd += 1
                    lam, mu = np.exp(0.3 + att[i] - att[j]), np.exp(att[j] - att[i])
                    rows.append({"id": fid, "ts": int(ko.timestamp()), "date": str(ko.date()), "season": 2010 + s,
                                 "home": clubs[i], "away": clubs[j], "gh": int(rng.poisson(lam)), "ga": int(rng.poisson(mu))})
                    fid += 1
    df = pd.DataFrame([{"season": r["season"], "comp": COMP, "kickoff": pd.Timestamp(r["ts"], unit="s", tz="UTC"), "home": r["home"],
                        "away": r["away"], "FTHG": float(r["gh"]), "FTAG": float(r["ga"]), "HxG": np.nan, "AxG": np.nan,
                        "fixture_id": r["id"]} for r in rows]).sort_values(["kickoff", "fixture_id"]).reset_index(drop=True)
    return df, rows


def _refused(f, what, bad):
    try:
        f()
        bad.append(f"NOT REFUSED: {what}")
    except Leak as e:
        print(f"refused as it should: {what} ({str(e)[:110]})")


def self_test(fixture_dir: Path | None = None, fm_root: Path | None = None) -> None:
    bad = []
    # 1. the line: percents sum to 100, the format, the decimals
    for p in ([0.474, 0.268, 0.258], [1 / 3, 1 / 3, 1 / 3], [0.995, 0.004, 0.001], [0.125, 0.125, 0.75]):
        pc = percents(np.array(p))
        if sum(pc) != 100:
            bad.append(f"percents {p} -> {pc}")
    s, info = line_of(1.45, 1.10, -0.05)
    if not (s.startswith("Statistical forecast (Dixon-Coles, earlier results only): home win ") and s.endswith("expected goals: home 1.45, away 1.10")
            and sum(info["pct"]) == 100 and "-" not in s.split("expected goals")[1]):
        bad.append(f"line format: {s}")
    if abs(sum(info["p"]) - 1) > 1e-12 or len(info["grid36"]) != 36:
        bad.append("line info")
    # 2. synthetic league: clean forecasts pass; planted leaks are refused
    df, raw = _synthetic()
    k = df[df.season == 2013].kickoff
    FITS.clear()
    fc = forecast(df, k.min(), k.max() + pd.Timedelta(seconds=1), RIDGE, XI, TARGET)
    v = verify_no_lookahead(fc, raw)
    if v["forecasts_checked"] != len(fc) or len(fc) != 30:
        bad.append(f"synthetic clean forecasts: {v} {len(fc)}")
    # 2a. a refit one week later than registered (it would see the week's own results)
    FITS.clear()
    late = forecast(df, k.min(), k.max() + pd.Timedelta(seconds=1), RIDGE, XI, TARGET, week_shift_days=7)
    _refused(lambda: verify_no_lookahead(late, raw), "synthetic: a refit after the kickoff (one week late)", bad)
    # 2b. a later match moved into the window: the table says it kicked off a month earlier, the raw file says otherwise
    FITS.clear()
    df2 = df.copy()
    j = df2.index[(df2.season == 2013)][-1]  # the season's last match
    df2.loc[j, "kickoff"] = df2.loc[j, "kickoff"] - pd.Timedelta(days=200)
    df2 = df2.sort_values(["kickoff", "fixture_id"]).reset_index(drop=True)
    k2 = df[(df.season == 2013)].kickoff
    fc2 = forecast(df2, k2.min(), k2.min() + pd.Timedelta(days=60), RIDGE, XI, TARGET)
    _refused(lambda: verify_no_lookahead(fc2, raw), "synthetic: a later result planted in the training window", bad)
    # 2c. a refit moment set at the match's own kickoff + 1 h (a same-day fit)
    FITS.clear()
    fc3 = fc.copy()
    fc3.loc[0, "fit_time"] = fc3.loc[0, "kickoff"] + pd.Timedelta(hours=1)
    FITS[(COMP, fc3.loc[0, "fit_time"])] = []
    _refused(lambda: verify_no_lookahead(fc3.iloc[:1], raw), "synthetic: a refit after the kickoff (same day)", bad)
    # 3. forbidden inputs
    _refused(lambda: guard_path(Path("/x/rerun/external/football_data_couk/E0.csv")), "a football-data.co.uk path", bad)
    _refused(lambda: guard_path(Path("/x/football-market/data/raw/odds/2019-20")), "football-market's odds folder", bad)
    # 4. real data (optional): clean forecasts of the first 6 weeks of 2019-20 pass; the same planted leaks are refused
    if fixture_dir is not None:
        rdf = load_records(fixture_dir)
        rraw = raw_fixtures(fixture_dir)
        k = rdf[rdf.season == 2019].kickoff
        FITS.clear()
        rf = forecast(rdf, k.min(), k.min() + pd.Timedelta(days=42), RIDGE, XI, TARGET)
        rv = verify_no_lookahead(rf, rraw)
        print(f"real data, first six weeks of 2019-20: {rv}")
        if rv["forecasts_checked"] < 50:
            bad.append(f"real data: only {rv['forecasts_checked']} forecasts")
        FITS.clear()
        rl = forecast(rdf, k.min(), k.min() + pd.Timedelta(days=42), RIDGE, XI, TARGET, week_shift_days=7)
        _refused(lambda: verify_no_lookahead(rl, rraw), "real data: a refit one week late", bad)
        FITS.clear()
        r2 = rdf.copy()
        j = r2.index[(r2.season == 2019)][-1]
        r2.loc[j, "kickoff"] = k.min() - pd.Timedelta(days=3)  # 2019-20's last match moved before the season's first refit
        r2 = r2.sort_values(["kickoff", "fixture_id"]).reset_index(drop=True)
        rl2 = forecast(r2, k.min(), k.min() + pd.Timedelta(days=14), RIDGE, XI, TARGET)
        _refused(lambda: verify_no_lookahead(rl2, rraw), "real data: 2019-20's last result planted before the first refit", bad)
    # 5. identity with football-market's own code (laptop only)
    if fm_root is not None:
        bad += self_test_fm(fm_root, fixture_dir)
    if bad:
        raise SystemExit(f"dc_rv46 SELF-TEST FAILS: {bad}")
    print("dc_rv46 SELF-TEST PASSES")


def self_test_fm(fm_root: Path, fixture_dir: Path | None) -> list:
    """football-market's own dc_forecast.forecast() on the same API-Football table must give identical rates and rho."""
    src = Path(fm_root) / "src"
    if hashlib.md5((src / "dc_forecast.py").read_bytes()).hexdigest() != FM_FORECAST_MD5:
        return [f"football-market's dc_forecast.py is not md5 {FM_FORECAST_MD5}"]
    sys.path.insert(0, str(src))
    import dc_forecast as FMF  # imports history.py (defines load(); reads nothing at import) and models.py
    if hashlib.md5(Path(sys.modules["models"].__file__).read_bytes()).hexdigest() != FM_MODELS_MD5:
        return ["football-market's models.py changed"]
    out = []
    if fixture_dir is not None:
        df = load_records(fixture_dir)
        k = df[df.season == 2019].kickoff
        start, end = k.min(), k.min() + pd.Timedelta(days=35)
    else:
        df, _ = _synthetic()
        k = df[df.season == 2013].kickoff
        start, end = k.min(), k.max() + pd.Timedelta(seconds=1)
    FITS.clear()
    a = forecast(df, start, end, RIDGE, XI, TARGET)
    b = FMF.forecast(df, start, end, RIDGE, XI, TARGET)
    exact = ["season", "kickoff", "home", "away", "fit_time", "hg", "ag", "unseen_home", "unseen_away"]
    num = ["lam", "mu", "rho"]
    A_, B_ = a.reset_index(drop=True), b.reset_index(drop=True)
    if len(a) != len(b) or not A_[exact].equals(B_[exact]):
        out.append("forecast() differs from football-market's on the same records (matches, refit times or flags)")
    else:
        worst = float(max((A_[c] - B_[c]).abs().max() for c in num))
        if worst > 1e-12:
            out.append(f"forecast()'s rates differ from football-market's by {worst:.2e} (> 1e-12)")
        else:
            print(f"identical to football-market's dc_forecast.forecast() on {len(a)} forecasts (rates within {worst:.1e}) "
                  f"({'2019-20, first five weeks' if fixture_dir else 'the synthetic league'})")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--fixtures", type=Path)
    ap.add_argument("--fm", type=Path)
    a = ap.parse_args()
    if a.self_test:
        self_test(a.fixtures, a.fm)
        return 0
    ap.error("use --self-test (the builder make_rv46_data.py calls this module)")
    return 2


if __name__ == "__main__":
    sys.exit(main())
