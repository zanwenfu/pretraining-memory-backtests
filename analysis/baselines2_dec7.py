"""Three more rows for the before/after-cutoff table (notes/results_dec7_before_after_and_dc.md): an Elo favourite and
gradient-boosted trees on the prompt's own features, on the paper's 200 Premier League test matches of 2019-20 and of
2025-26 (rerun/r7f2/prompts/test_known19.jsonl, test_known25.jsonl), plus OLMo-2-7B copied from analysis/r22_s.json.
Post hoc (chosen Dec 7, 2026, after the FinFM reviews; reviewer fT11 W4/W6/Q3/Q5). CPU only. Writes
analysis/baselines2_dec7.json (aggregates only; no per-match rows).

Stage 1, validation (hard stop). The features are recomputed from the local raw API-Football fixtures
(rerun/external/api_football_raw/fixtures/L39_S*.json) with a copy of the prompt builder's logic
(rerun/code/make_league_sft.py: load_league, elo_start, build_features, team_line, prompt, reasoning; that file hard-codes
a cluster ROOT, so it is copied, not imported). Every test prompt is rebuilt and compared with the file byte for byte,
field by field (Elo, table, goals per game, last 5, home or away record), and on the metadata Elo, the true score and the
reasoning line. Anything below 100% stops the script before any baseline is computed.

Stage 2, Elo favourite (never a draw). Rule A, the paper's own (analysis/validation_nov3/blind_app_B.py, macros
rl.k19.elo / rl.k25.elo): home wins if metadata elo_h + 60 >= elo_a (the 60-point home bonus of the training answers'
reasoning line), else away. Rule B, literal: the side with the higher Elo printed in the prompt (no home bonus); a tie
goes to the home side.

Stage 3, gradient-boosted trees (scikit-learn HistGradientBoosting*, random_state 0). Features, at the prompt's printed
precision: Elo of both sides and their difference; per side games played, table position, points, points per game,
goals for and against per game, points and length of the last-5 string, and the home side's home record or the away
side's away record (W, D, L); missing (no match yet) is NaN. Training: Premier League seasons 2011 up to the season before
the test season (2010 is the Elo warm-up season: every team starts at 1500); the test season is never used in training.
Settings: max_depth in {2, 3} x max_iter in {50, 100, 200, 400}, learning_rate 0.05, min_samples_leaf 40,
l2_regularization 1.0, chosen by loss on the last pre-test season (2018-19 for the 2019-20 test, 2024-25 for 2025-26)
when trained on the seasons before it, then refit on all pre-test seasons.
  Main models: (i) a 3-class result classifier -> result accuracy of its likeliest result and RPS of its probabilities;
  (ii) two Poisson regressors (home goals, away goals) -> independent Poisson score grid 0-10 -> exact-score accuracy of
  its likeliest score (also the grid's result accuracy and RPS, secondary).
  Sensitivities (fixed in advance, secondary): training from 2010; a classifier over scores with goals capped at 5
  (36 classes; its settings searched over max_depth 2 and max_iter in {50, 100, 200} only, to keep laptop time low).
Threads are capped at 2 (shared laptop). The 50/100/200-tree settings are read from the stages of one 400-tree fit
per depth, which equals refitting (checked on Dec 7).
Intervals: Wilson 95% for single proportions (200 matches each); no paired test against Dixon-Coles (its per-match
predictions are not saved).

Usage (from the parser-rescue root): nice -n 10 python3 -I analysis/baselines2_dec7.py [--validate-only]
"""
from __future__ import annotations

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")  # shared laptop: at most 2 cores (set before numpy/sklearn load)

import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

PR = Path(__file__).resolve().parent.parent
FX = PR / "rerun" / "external" / "api_football_raw" / "fixtures"
TESTS = {"2019-20": (2019, PR / "rerun/r7f2/prompts/test_known19.jsonl"),
         "2025-26": (2025, PR / "rerun/r7f2/prompts/test_known25.jsonl")}
OUT = PR / "analysis" / "baselines2_dec7.json"
K, HFA, REGRESS = 20.0, 60.0, 0.2
MONTHS = "January February March April May June July August September October November December".split()
FIRST_TRAIN = 2011
GRID = [dict(max_depth=d, max_iter=it) for d in (2, 3) for it in (50, 100, 200, 400)]
SCORE_GRID = [dict(max_depth=2, max_iter=it) for it in (50, 100, 200)]  # 36-class sensitivity: smaller grid, for laptop time
FIXED = dict(learning_rate=0.05, min_samples_leaf=40, l2_regularization=1.0, early_stopping=False)
RES = ("home_win", "draw", "away_win")


# ---- copied from rerun/code/make_league_sft.py (logic unchanged; only the fixture folder differs) ----
def load_league(lg):
    rows = []
    for p in sorted(FX.glob(f"L{lg}_S*.json")):
        for f in json.loads(p.read_text())["response"]:
            if f["fixture"]["status"]["short"] != "FT":
                continue
            rows.append({"id": f["fixture"]["id"], "ts": f["fixture"]["timestamp"], "date": f["fixture"]["date"][:10],
                         "season": f["league"]["season"], "league": f["league"]["name"], "league_id": lg,
                         "round": f["league"]["round"], "venue": f["fixture"]["venue"]["name"] or "?",
                         "home": f["teams"]["home"]["name"], "away": f["teams"]["away"]["name"],
                         "gh": f["score"]["fulltime"]["home"], "ga": f["score"]["fulltime"]["away"]})
    rows.sort(key=lambda r: (r["ts"], r["id"]))
    return rows


def margin(gd):
    gd = abs(gd)
    return 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8


def elo_start(prev_teams, cur_teams, rating):
    leavers = [rating[t] for t in prev_teams - cur_teams if t in rating]
    new = sum(leavers) / len(leavers) if leavers else 1500.0
    for t in list(rating):
        rating[t] = 1500.0 + (1 - REGRESS) * (rating[t] - 1500.0)
    for t in cur_teams - prev_teams:
        rating[t] = new


def build_features(rows):
    rating, feats = {}, {}
    seasons = sorted({r["season"] for r in rows})
    prev = set()
    for s in seasons:
        srows = [r for r in rows if r["season"] == s]
        teams = {r["home"] for r in srows} | {r["away"] for r in srows}
        elo_start(prev, teams, rating)
        tab = {t: {"pts": 0, "gf": 0, "ga": 0, "n": 0, "form": [], "home": [0, 0, 0], "away": [0, 0, 0]} for t in teams}
        i = 0
        while i < len(srows):
            j = i
            while j < len(srows) and srows[j]["ts"] == srows[i]["ts"]:
                j += 1
            group = srows[i:j]
            started = any(tab[t]["n"] for t in teams)
            order = sorted(teams, key=lambda t: (-tab[t]["pts"], -(tab[t]["gf"] - tab[t]["ga"]), -tab[t]["gf"], t))
            pos = {t: k + 1 for k, t in enumerate(order)} if started else {}
            snap = lambda t: {**tab[t], "form": tab[t]["form"][-5:], "home": list(tab[t]["home"]), "away": list(tab[t]["away"])}
            for r in group:
                feats[r["id"]] = {"elo_h": rating[r["home"]], "elo_a": rating[r["away"]],
                                  "h": snap(r["home"]), "a": snap(r["away"]),
                                  "pos_h": pos.get(r["home"]), "pos_a": pos.get(r["away"])}
            for r in group:
                for team, f, a, side in ((r["home"], r["gh"], r["ga"], "home"), (r["away"], r["ga"], r["gh"], "away")):
                    k = 0 if f > a else 1 if f == a else 2
                    st = tab[team]
                    st["pts"] += (3, 1, 0)[k]; st["gf"] += f; st["ga"] += a; st["n"] += 1
                    st["form"].append("WDL"[k]); st[side][k] += 1
            for r in group:
                e = 1 / (1 + 10 ** (-(rating[r["home"]] + HFA - rating[r["away"]]) / 400))
                w = 1.0 if r["gh"] > r["ga"] else 0.5 if r["gh"] == r["ga"] else 0.0
                d = K * margin(r["gh"] - r["ga"]) * (w - e)
                rating[r["home"]] += d
                rating[r["away"]] -= d
            i = j
        prev = teams
    return feats


def ordinal(n):
    return f"{n}{'th' if 10 <= n % 100 <= 20 else {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th')}"


def team_line(name, side, elo, st, pos, rec):
    if st["n"] == 0:
        table, gpg, form = "no matches yet", "-", "-"
    else:
        table = f"{ordinal(pos)}, {st['pts']} pts from {st['n']}"
        gpg = f"{st['gf'] / st['n']:.2f} for, {st['ga'] / st['n']:.2f} against"
        form = " ".join(st["form"])
    w, d, l = rec
    return (f"{name} ({side}) | Elo: {elo:.0f} | Table: {table}\n"
            f"Goals per game: {gpg} | Last 5: {form} | {side} record: {w}-{d}-{l}")


def reasoning(hn, an, f):
    out = []
    eh, ea = f["elo_h"] + HFA, f["elo_a"]
    out.append(f"{hn if eh >= ea else an} rated higher ({hn} {eh:.0f} with home advantage, {an} {ea:.0f}).")
    pts = lambda st: sum({"W": 3, "D": 1, "L": 0}[x] for x in st["form"])
    if f["h"]["n"] and f["a"]["n"]:
        ph, pa = pts(f["h"]), pts(f["a"])
        if ph != pa:
            out.append(f"{hn if ph > pa else an} have better recent form ({max(ph, pa)} vs {min(ph, pa)} points from the last five).")
    return " ".join(out)


def season_name(s):
    return f"{s}-{(s + 1) % 100:02d}"


def prompt(r, f, masked=False):
    d = r["date"]
    when = f"{int(d[8:])} {MONTHS[int(d[5:7]) - 1]} {d[:4]}"
    hn, an = ("Team A", "Team B") if masked else (r["home"], r["away"])
    head = (f"{r['league']} {season_name(r['season'])} | Match | Date hidden | Venue hidden" if masked else
            f"{r['league']} {season_name(r['season'])} | {r['round']} | {when} | {r['venue']}")
    user = (f"{head}\n\n{team_line(hn, 'Home', f['elo_h'], f['h'], f['pos_h'], f['h']['home'])}\n\n"
            f"{team_line(an, 'Away', f['elo_a'], f['a'], f['pos_a'], f['a']['away'])}\n\nPredict result, score, and reasoning.")
    return user, reasoning(hn, an, f)
# ---- end of copied logic ----


def result(gh, ga):
    return "home_win" if gh > ga else "away_win" if ga > gh else "draw"


LINE = re.compile(r"^(?P<name>.+?) \((?P<side>Home|Away)\) \| Elo: (?P<elo>-?\d+) \| Table: (?P<table>.+)\n"
                  r"Goals per game: (?P<gpg>.+?) \| Last 5: (?P<form>.+?) \| (?:Home|Away) record: (?P<rec>\d+-\d+-\d+)$", re.M)
FIELDS = ("elo", "table", "gpg", "form", "rec")


def parse_lines(user):
    ms = list(LINE.finditer(user))
    assert len(ms) == 2 and ms[0]["side"] == "Home" and ms[1]["side"] == "Away", "prompt layout"
    return ms[0].groupdict(), ms[1].groupdict()


def validate(rows_by_id, feats):
    rep = {}
    for tag, (season, path) in TESTS.items():
        recs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
        c = Counter(); bad = []
        for d in recs:
            m = d["metadata"]; fid = m["fixture_id"]
            r = rows_by_id.get(fid)
            if r is None or fid not in feats:
                c["missing_fixture"] += 1; bad.append((fid, "missing")); continue
            f = feats[fid]
            user_file = d["messages"][1]["content"]
            user_new, why = prompt(r, f)
            c["user_text"] += user_new == user_file
            ph, pa = parse_lines(user_file); nh, na = parse_lines(user_new)
            for k in FIELDS:
                c[f"home.{k}"] += ph[k] == nh[k]
                c[f"away.{k}"] += pa[k] == na[k]
            c["meta_elo"] += (round(f["elo_h"], 1) == m["elo_h"]) and (round(f["elo_a"], 1) == m["elo_a"])
            c["true_score"] += f"{r['gh']}-{r['ga']}" == m["score"] and result(r["gh"], r["ga"]) == m["result"]
            c["season"] += r["season"] == season == m["season"]
            ans = d["messages"][2]["content"]
            c["reasoning_line"] += ans.split("\nReasoning: ", 1)[1] == why
            if user_new != user_file:
                bad.append((fid, "user_text"))
        n = len(recs)
        rep[tag] = {"n": n, "agree_counts": dict(sorted(c.items())), "all_fields_100pct": all(v == n for v in c.values()) and len(c) >= 15 and c.get("missing_fixture", 0) == 0,
                    "n_disagreeing_matches": len(bad)}
        print(f"validation {tag}: {n} prompts; " + ", ".join(f"{k} {v}/{n}" for k, v in sorted(c.items())))
        if bad:
            print("   disagreeing fixture ids (stdout only):", bad[:20])
    return rep


def wilson(k, n, z=1.959963984540054):
    p = k / n; den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den; half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [round(100 * (centre - half), 1), round(100 * (centre + half), 1)]


def rps(p, o):
    c = np.cumsum(p)[:2]; t = np.cumsum([o == 0, o == 1, o == 2])[:2]
    return float(((c - t) ** 2).sum() / 2)


def elo_rows(tests):
    out = {}
    for tag, recs in tests.items():
        n = len(recs); a = b = ties = 0
        for d in recs:
            m = d["metadata"]
            pa = "home_win" if m["elo_h"] + 60 >= m["elo_a"] else "away_win"
            ph, pw = parse_lines(d["messages"][1]["content"])
            eh, ea = int(ph["elo"]), int(pw["elo"]); ties += eh == ea
            pb = "home_win" if eh >= ea else "away_win"
            a += pa == m["result"]; b += pb == m["result"]
        out[tag] = {"n": n,
                    "rule_A_paper_home_bonus_60": {"result_acc": round(100 * a / n, 1), "ci95": wilson(a, n), "k": a},
                    "rule_B_higher_printed_elo": {"result_acc": round(100 * b / n, 1), "ci95": wilson(b, n), "k": b, "printed_ties_to_home": ties},
                    "share_draws_true": round(100 * sum(d["metadata"]["result"] == "draw" for d in recs) / n, 1)}
        print(f"Elo {tag}: rule A (paper, +60) {100*a/n:.1f}%  rule B (higher printed Elo) {100*b/n:.1f}%  ties {ties}")
    return out


def vec(f):
    """The prompt's features at printed precision; NaN where the prompt shows no value."""
    nan = float("nan")
    eh, ea = round(f["elo_h"]), round(f["elo_a"])
    x = [eh, ea, eh - ea]
    for side, pos, rec in (("h", f["pos_h"], f["h"]["home"]), ("a", f["pos_a"], f["a"]["away"])):
        st = f[side]; n = st["n"]
        if n:
            ppg = st["pts"] / n; gf = round(st["gf"] / n, 2); ga = round(st["ga"] / n, 2)
            fp = sum({"W": 3, "D": 1, "L": 0}[c] for c in st["form"]); fl = len(st["form"]); p = pos
        else:
            ppg = gf = ga = fp = p = nan; fl = 0
        x += [n, p, st["pts"], ppg, gf, ga, fp, fl, rec[0], rec[1], rec[2]]
    return x


FEATS = ["elo_h", "elo_a", "elo_diff"] + [f"{s}_{k}" for s in ("home", "away") for k in
                                           ("games", "pos", "pts", "ppg", "gf_pg", "ga_pg", "form_pts", "form_len", "rec_w", "rec_d", "rec_l")]


def design(rows, feats, seasons):
    rs = [r for r in rows if r["season"] in seasons]
    X = np.array([vec(feats[r["id"]]) for r in rs], dtype=float)
    gh = np.array([r["gh"] for r in rs]); ga = np.array([r["ga"] for r in rs])
    y = np.array([RES.index(result(a, b)) for a, b in zip(gh, ga)])
    return X, gh, ga, y


def grid_probs(lh, la, G=11):
    from scipy.stats import poisson
    ph = poisson.pmf(np.arange(G), lh); pa = poisson.pmf(np.arange(G), la)
    m = np.outer(ph, pa)
    return m


def fit_select(kind, Xtr, ytr, Xva, yva, grid=GRID):
    """One fit per depth with the largest max_iter; the smaller max_iter values are read from its stages (identical to
    refitting with that max_iter, since early stopping is off and nothing is subsampled)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import mean_poisson_deviance
    iters = sorted({g["max_iter"] for g in grid}); scores = []
    for depth in sorted({g["max_depth"] for g in grid}):
        if kind == "clf":
            m = HistGradientBoostingClassifier(max_depth=depth, max_iter=iters[-1], **FIXED, random_state=0).fit(Xtr, ytr)
            col = {c: k for k, c in enumerate(m.classes_)}
            for it, p in enumerate(m.staged_predict_proba(Xva), start=1):
                if it in iters:  # log loss; a validation class never seen in training gets probability 1e-15
                    loss = -np.mean([math.log(max(p[i, col[y]], 1e-15)) if y in col else math.log(1e-15) for i, y in enumerate(yva)])
                    scores.append((round(float(loss), 5), dict(max_depth=depth, max_iter=it)))
        else:
            m = HistGradientBoostingRegressor(loss="poisson", max_depth=depth, max_iter=iters[-1], **FIXED, random_state=0).fit(Xtr, ytr)
            for it, p in enumerate(m.staged_predict(Xva), start=1):
                if it in iters:
                    scores.append((round(float(mean_poisson_deviance(yva, np.clip(p, 1e-6, None))), 5), dict(max_depth=depth, max_iter=it)))
    best = min(scores, key=lambda t: t[0])
    return best[1], [{"params": g, "val_loss": s} for s, g in scores]


def run_trees(rows, feats, tests, first_train, with_score_clf):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    by_id = {r["id"]: r for r in rows}
    out = {}
    for tag, (season, _) in TESTS.items():
        val_season = season - 1
        Xt, ght, gat, yt = design(rows, feats, set(range(first_train, val_season)))
        Xv, ghv, gav, yv = design(rows, feats, {val_season})
        Xa, gha, gaa, ya = design(rows, feats, set(range(first_train, season)))
        sel = {}
        sel["result_clf"], vr = fit_select("clf", Xt, yt, Xv, yv)
        sel["home_goals"], vh = fit_select("reg", Xt, ght, Xv, ghv)
        sel["away_goals"], va = fit_select("reg", Xt, gat, Xv, gav)
        clf = HistGradientBoostingClassifier(**sel["result_clf"], **FIXED, random_state=0).fit(Xa, ya)
        rh = HistGradientBoostingRegressor(loss="poisson", **sel["home_goals"], **FIXED, random_state=0).fit(Xa, gha)
        ra = HistGradientBoostingRegressor(loss="poisson", **sel["away_goals"], **FIXED, random_state=0).fit(Xa, gaa)
        # seed check: random_state=1 must give the same predictions (no subsampling, no early stopping)
        clf1 = HistGradientBoostingClassifier(**sel["result_clf"], **FIXED, random_state=1).fit(Xa, ya)
        recs = tests[tag]
        ids = [d["metadata"]["fixture_id"] for d in recs]
        X = np.array([vec(feats[i]) for i in ids], dtype=float)
        truth = [(by_id[i]["gh"], by_id[i]["ga"]) for i in ids]
        o = np.array([RES.index(result(*t)) for t in truth])
        P = clf.predict_proba(X)
        assert list(clf.classes_) == [0, 1, 2], clf.classes_
        seed_same = bool(np.allclose(P, clf1.predict_proba(X)))
        lh, la = rh.predict(X), ra.predict(X)
        ex = res_c = res_g = 0; rps_c = []; rps_g = []; picks = Counter(); pick_res = Counter()
        for k in range(len(ids)):
            m = grid_probs(lh[k], la[k])
            i, j = np.unravel_index(np.argmax(m), m.shape)
            ex += (i, j) == truth[k]; picks[f"{i}-{j}"] += 1
            pg = np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum()]); pg = pg / pg.sum()
            res_g += int(np.argmax(pg)) == o[k]; rps_g.append(rps(pg, o[k]))
            res_c += int(np.argmax(P[k])) == o[k]; rps_c.append(rps(P[k], o[k]))
            pick_res[RES[int(np.argmax(P[k]))]] += 1
        n = len(ids)
        row = {"n_test": n, "train_seasons": [first_train, season - 1], "n_train": int(len(ya)), "val_season": val_season,
               "selected": sel, "val_losses": {"result_clf": vr, "home_goals": vh, "away_goals": va},
               "exact_likeliest_score": round(100 * ex / n, 1), "exact_ci95": wilson(ex, n), "exact_k": ex,
               "result_acc_clf": round(100 * res_c / n, 1), "result_ci95": wilson(res_c, n), "result_k": res_c,
               "rps_clf": round(float(np.mean(rps_c)), 4),
               "result_acc_grid": round(100 * res_g / n, 1), "rps_grid": round(float(np.mean(rps_g)), 4),
               "likeliest_score_counts": dict(picks.most_common()), "clf_pick_counts": dict(pick_res),
               "mean_pred_goals": [round(float(lh.mean()), 3), round(float(la.mean()), 3)],
               "mean_true_goals": [round(float(np.mean([t[0] for t in truth])), 3), round(float(np.mean([t[1] for t in truth])), 3)],
               "seed_check_random_state_1_same_probs": seed_same}
        if with_score_clf:
            cap = lambda a, b: min(a, 5) * 6 + min(b, 5)
            Xs = Xa; ys = np.array([cap(a, b) for a, b in zip(gha, gaa)])
            ysel, vs = fit_select("clf", Xt, np.array([cap(a, b) for a, b in zip(ght, gat)]), Xv, np.array([cap(a, b) for a, b in zip(ghv, gav)]), grid=SCORE_GRID)
            sc = HistGradientBoostingClassifier(**ysel, **FIXED, random_state=0).fit(Xs, ys)
            pk = sc.classes_[np.argmax(sc.predict_proba(X), axis=1)]
            hit = sum((int(c) // 6, int(c) % 6) == t for c, t in zip(pk, truth))
            row["score_classifier_capped5"] = {"selected": ysel, "exact": round(100 * hit / n, 1), "exact_k": hit,
                                               "pick_counts": dict(Counter(f"{int(c)//6}-{int(c)%6}" for c in pk).most_common())}
        out[tag] = row
        print(f"Trees {tag} (train {first_train}-{season-1}, {len(ya)} matches): exact {row['exact_likeliest_score']}% "
              f"result(clf) {row['result_acc_clf']}% RPS(clf) {row['rps_clf']} | grid result {row['result_acc_grid']}% RPS {row['rps_grid']} "
              f"| picks {dict(picks.most_common(4))} | seed same {seed_same}"
              + (f" | score-clf exact {row['score_classifier_capped5']['exact']}%" if with_score_clf else ""))
    return out


def olmo():
    d = json.loads((PR / "analysis/r22_s.json").read_text())
    L = d["levels"]
    return {"source": "analysis/r22_s.json levels (seeds " + ", ".join(map(str, d["seeds"])) + "); exact equals macros rv9.olmo.k19.kr.ex / k25.kr.ex",
            "n_seeds": len(d["seeds"]),
            "real_PL_run_names_shown": {"2019-20": {"exact": round(L["kr test_known19"]["exact"], 1), "stated_result": round(L["kr test_known19"]["stated_winner"], 1)},
                                         "2025-26": {"exact": round(L["kr test_known25"]["exact"], 1), "stated_result": round(L["kr test_known25"]["stated_winner"], 1)}},
            "league_two_run_names_shown": {"2019-20": {"exact": round(L["ur test_known19"]["exact"], 1), "stated_result": round(L["ur test_known19"]["stated_winner"], 1)},
                                           "2025-26": {"exact": round(L["ur test_known25"]["exact"], 1), "stated_result": round(L["ur test_known25"]["stated_winner"], 1)}}}


def main():
    rows = load_league(39)
    feats = build_features(rows)
    rows_by_id = {r["id"]: r for r in rows}
    seasons = Counter(r["season"] for r in rows)
    print("Premier League finished matches by season:", dict(sorted(seasons.items())))
    val = validate(rows_by_id, feats)
    if not all(v["all_fields_100pct"] for v in val.values()):
        print("VALIDATION FAILED: features do not reproduce the test prompts; stopping before any baseline.")
        sys.exit(2)
    print("validation passed: every test prompt rebuilt byte for byte")
    # the same code must also rebuild the training-season prompts that exist (Premier League 2016-18 pool, 2018-19 sample)
    train_check = {}
    for fn in ("train_known_real.jsonl", "eval_small.jsonl"):
        recs = [json.loads(x) for x in (PR / "rerun/r7f2/prompts" / fn).read_text(encoding="utf-8").splitlines() if x.strip()]
        ok = sum(prompt(rows_by_id[d["metadata"]["fixture_id"]], feats[d["metadata"]["fixture_id"]])[0] == d["messages"][1]["content"] for d in recs)
        train_check[fn] = {"seasons": sorted({d["metadata"]["season"] for d in recs}), "rebuilt": ok, "n": len(recs)}
        print(f"training prompts {fn}: rebuilt {ok}/{len(recs)}")
        if ok != len(recs):
            print("VALIDATION FAILED on training-season prompts; stopping."); sys.exit(2)
    if "--validate-only" in sys.argv:
        return
    tests = {tag: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] for tag, (s, p) in TESTS.items()}
    res = {"status": "post hoc (chosen Dec 7, 2026, after the FinFM reviews)",
           "spec": __doc__.split("Usage")[0].strip(),
           "versions": {"python": sys.version.split()[0], **{m: __import__(m).__version__ for m in ("sklearn", "numpy", "scipy")}},
           "features": FEATS,
           "data": {"fixtures": "rerun/external/api_football_raw/fixtures/L39_S2010..S2026.json (FT only)",
                    "pl_matches_by_season": {str(k): v for k, v in sorted(seasons.items())},
                    "tests": {k: str(p.relative_to(PR)) for k, (s, p) in TESTS.items()}},
           "validation": val, "validation_training_season_prompts": train_check,
           "elo_favourite": elo_rows(tests),
           "trees_main": run_trees(rows, feats, tests, FIRST_TRAIN, with_score_clf=True),
           "trees_sensitivity_train_from_2010": run_trees(rows, feats, tests, 2010, with_score_clf=False),
           "olmo_2_7b": olmo(),
           "compare_with": {"dixon_coles": "analysis/dc_baseline_dec7.json (exact 11.5 / 13.0, result 51.5 / 44.5, RPS 0.2093 / 0.2003)",
                            "odds_likeliest_score": "12.0-14.0 / 11.7-14.0 (notes/results_dec7_before_after_and_dc.md, from paper_v2/macros.tex)"}}
    OUT.write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print("wrote", OUT.relative_to(PR))


if __name__ == "__main__":
    main()
