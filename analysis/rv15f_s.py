"""Variant B of the draft skilled-forecaster arm (notes/predictions_rv15_odds.md, DRAFT, not approved): our own statistical
forecaster in place of the bookmakers' odds. CPU only; nothing is trained on a GPU. Post hoc (blind review 15).

    python analysis/rv15f_s.py

Forecaster: Dixon-Coles (1997). Home goals ~ Poisson(exp(mu_league + home + att_home - def_away)), away goals ~
Poisson(exp(mu_league + att_away - def_home)), with the low-score correction tau(rho). Fitted, for each match day of the
targets, on every finished Premier League (39) and Championship (40) match of API-Football's records (rerun/external/
api_football_raw, private, never committed) that ended on an earlier calendar day and within the previous 1,095 days, each
weighted exp(-XI * days before). One scale for both leagues: clubs that move between them link the two. A small ridge
(LAMBDA) keeps clubs with few matches near average. Matches decided after extra time are left out (one a season). The
result probabilities sum the score matrix 0-0 to 10-10.

Targets: the 192 Premier League 2016-18 pool matches (rerun/r7f2/prompts/train_known_real.jsonl), the 32 Premier League
2018-19 matches of the training runs' evaluation-loss file (eval_small.jsonl; added for rv15's prompts, Nov 4) and the
200 + 200 test matches of 2019-20 and 2025-26. Checks: coverage (every target gets probabilities from clubs with at least MIN_GAMES
weighted matches); the RPS on each test against the market's (closing average odds, analysis/bookmaker_baseline.py) and
against base rates (the share of home wins, draws and away wins in the previous three Premier League seasons), paired by
match with a bootstrap over matches (10,000 draws). Writes analysis/rv15f_s.json (summaries only) and the per-match
probabilities, for a later prompt build, beside the raw records (git-ignored).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import poisson

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rerun_numbers import RR  # noqa: E402
import bookmaker_baseline as bb  # noqa: E402

RAW = RR / "external" / "api_football_raw" / "fixtures"
XI, WINDOW, LAMBDA, MIN_GAMES, GMAX = 0.0019, 1095, 1.0, 20, 10
TARGETS = {"pool_2016_18": "train_known_real", "eval_2018_19": "eval_small", "test_2019_20": "test_known19",
           "test_2025_26": "test_known25"}


def history():
    rows = []
    for lg in (39, 40):
        for f in sorted(RAW.glob(f"L{lg}_S*.json")):
            for x in json.load(open(f))["response"]:
                if x["fixture"]["status"]["short"] != "FT" or x["goals"]["home"] is None:
                    continue
                rows.append((date.fromisoformat(x["fixture"]["date"][:10]), lg, x["teams"]["home"]["id"], x["teams"]["away"]["id"],
                             x["goals"]["home"], x["goals"]["away"], x["fixture"]["id"]))
    return sorted(rows)


def tau(x, y, lh, la, rho):
    t = np.ones_like(lh)
    t = np.where((x == 0) & (y == 0), 1 - lh * la * rho, t)
    t = np.where((x == 0) & (y == 1), 1 + lh * rho, t)
    t = np.where((x == 1) & (y == 0), 1 + la * rho, t)
    return np.where((x == 1) & (y == 1), 1 - rho, t)


def fit(H, day):
    """Dixon-Coles on the matches before `day`; returns a predictor and the clubs' weighted match counts."""
    sel = [r for r in H if r[0] < day and (day - r[0]).days <= WINDOW]
    teams = sorted({r[2] for r in sel} | {r[3] for r in sel})
    ix = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    hi = np.array([ix[r[2]] for r in sel]); ai = np.array([ix[r[3]] for r in sel])
    gh = np.array([r[4] for r in sel], float); ga = np.array([r[5] for r in sel], float)
    ch = np.array([r[1] == 40 for r in sel], float)
    w = np.exp(-XI * np.array([(day - r[0]).days for r in sel], float))
    games = defaultdict(float)
    for r, wi in zip(sel, w):
        games[r[2]] += wi
        games[r[3]] += wi

    def unpack(p):
        return p[0], p[1], p[2], p[3:3 + n], p[3 + n:3 + 2 * n]

    def nll(p):
        mu, muc, home, att, dfn = unpack(p)
        lh = mu + muc * ch + home + att[hi] - dfn[ai]
        la = mu + muc * ch + att[ai] - dfn[hi]
        eh, ea = np.exp(lh), np.exp(la)
        val = -np.sum(w * (gh * lh - eh + ga * la - ea)) + LAMBDA * (att @ att + dfn @ dfn)
        rh, ra = w * (gh - eh), w * (ga - ea)
        g = np.zeros_like(p)
        g[0] = -(rh.sum() + ra.sum()); g[1] = -((rh + ra) * ch).sum(); g[2] = -rh.sum()
        g[3:3 + n] = -(np.bincount(hi, rh, n) + np.bincount(ai, ra, n)) + 2 * LAMBDA * att
        g[3 + n:] = np.bincount(ai, rh, n) + np.bincount(hi, ra, n) + 2 * LAMBDA * dfn
        return val, g
    p = minimize(nll, np.zeros(3 + 2 * n), jac=True, method="L-BFGS-B").x
    mu, muc, home, att, dfn = unpack(p)
    lh = np.exp(mu + muc * ch + home + att[hi] - dfn[ai]); la = np.exp(mu + muc * ch + att[ai] - dfn[hi])
    rho = minimize_scalar(lambda r: -np.sum(w * np.log(np.clip(tau(gh, ga, lh, la, r), 1e-9, None))),
                          bounds=(-0.3, 0.3), method="bounded").x

    def predict(h, a):
        if h not in ix or a not in ix:
            return None
        l1 = float(np.exp(mu + home + att[ix[h]] - dfn[ix[a]])); l2 = float(np.exp(mu + att[ix[a]] - dfn[ix[h]]))
        g = np.arange(GMAX + 1)
        m = np.outer(poisson.pmf(g, l1), poisson.pmf(g, l2))
        m[0, 0] *= 1 - l1 * l2 * rho; m[0, 1] *= 1 + l1 * rho; m[1, 0] *= 1 + l2 * rho; m[1, 1] *= 1 - rho
        m /= m.sum()
        return (float(np.tril(m, -1).sum()), float(np.trace(m)), float(np.triu(m, 1).sum()))
    return predict, games, {"n_matches": len(sel), "rho": float(rho), "home": float(home)}


def base_rates(H, day):
    pl = [r for r in H if r[1] == 39 and r[0] < day and (day - r[0]).days <= WINDOW]
    k = np.array([(r[4] > r[5], r[4] == r[5], r[4] < r[5]) for r in pl], float)
    return tuple(k.mean(0))


def rps(p, y):
    return bb.rps(p, y)


def boot(d, n=10000, seed=0):
    d = np.asarray(d)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def main():
    H = history()
    by_id = {r[6]: r for r in H}
    out = {"status": "post hoc: blind review 15, variant B of the DRAFT odds arm, Nov 3, 2026", "definitions": __doc__,
           "settings": {"xi_per_day": XI, "window_days": WINDOW, "ridge": LAMBDA, "min_weighted_games": MIN_GAMES}, "sets": {}}
    private = {}
    for name, f in TARGETS.items():
        meta = [json.loads(l)["metadata"] for l in open(RR / "r7f2" / "prompts" / f"{f}.jsonl")]
        days = defaultdict(list)
        for m in meta:
            days[date.fromisoformat(m["date"])].append(m)
        probs, thin, missing, fits = {}, [], [], []
        for day in sorted(days):
            pred, games, info = fit(H, day)
            fits.append(info["n_matches"])
            for m in days[day]:
                r = by_id.get(m["fixture_id"])
                if r is None:
                    missing.append(m["fixture_id"])
                    continue
                assert f"{r[4]}-{r[5]}" == m["score"], m
                q = pred(r[2], r[3])
                if q is None:
                    missing.append(m["fixture_id"])
                    continue
                if min(games[r[2]], games[r[3]]) < MIN_GAMES:
                    thin.append(m["fixture_id"])
                probs[m["fixture_id"]] = q
        e = out["sets"][name] = {"n": len(meta), "with_probabilities": len(probs), "missing": missing, "thin_history": thin,
                                 "match_days": len(days), "fit_matches_min": min(fits), "fit_matches_max": max(fits)}
        private[name] = {str(k): v for k, v in probs.items()}
        if name.startswith("test"):
            mk = bb.market(f)
            ys = {m["fixture_id"]: m["result"] for m in meta}
            br = {m["fixture_id"]: base_rates(H, date.fromisoformat(m["date"])) for m in meta}
            ks = sorted(probs)
            dc = [rps(probs[k], ys[k]) for k in ks]
            mkt = [rps(mk[k][1], ys[k]) for k in ks]
            bas = [rps(br[k], ys[k]) for k in ks]
            e |= {"rps_forecaster": float(np.mean(dc)), "rps_market": float(np.mean(mkt)), "rps_base_rates": float(np.mean(bas)),
                  "forecaster_minus_market": float(np.mean(np.subtract(dc, mkt))), "ci95_minus_market": boot(np.subtract(dc, mkt)),
                  "forecaster_minus_base": float(np.mean(np.subtract(dc, bas))), "ci95_minus_base": boot(np.subtract(dc, bas)),
                  "skill_share_of_market": float((np.mean(bas) - np.mean(dc)) / (np.mean(bas) - np.mean(mkt))),
                  "favourite_agrees_with_market": float(np.mean([np.argmax(probs[k]) == bb.OUTCOMES.index(mk[k][0]) for k in ks]))}
        print(name, {k: (round(v, 4) if isinstance(v, float) else v if not isinstance(v, list) or len(v) < 5 else len(v))
                     for k, v in e.items()}, flush=True)
    (HERE / "rv15f_s.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    (RAW.parent / "derived_rv15f_dixon_coles.json").write_text(json.dumps(private))  # git-ignored with the raw records


if __name__ == "__main__":
    main()
