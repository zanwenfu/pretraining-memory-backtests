"""Round-7 F2: league prompts for the 2x2 pilot (known/unknown training items x real/fake targets).

    python make_league_sft.py --known 39 --unknown 42 --out data/prompts_r7f2

Every feature is computed strictly before kick-off from the saved fixture tables
(data/api_football/fixtures/L<league>_S<season>.json, finished matches only): per-league Elo carried
across seasons, and this season's table position, points, goals per game, last five results and the
home or away record. Matches that kick off at the same time never see each other. Before writing,
the features of 50 sampled matches are recomputed from scratch by a separate brute-force routine and
must agree. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path("/usr/project/xtmp/zf93/parser-rescue")
FX = ROOT / "data" / "api_football" / "fixtures"
SYSTEM = "You are a football match prediction model. Given team stats, predict the result, score, and brief reasoning."
K, HFA, REGRESS = 20.0, 60.0, 0.2
MONTHS = "January February March April May June July August September October November December".split()


def load_league(lg):
    """All finished matches of one league, oldest first, as flat dicts."""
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
    """Season start: regress toward 1500; newcomers get the mean final rating of the teams that left."""
    leavers = [rating[t] for t in prev_teams - cur_teams if t in rating]
    new = sum(leavers) / len(leavers) if leavers else 1500.0
    for t in list(rating):
        rating[t] = 1500.0 + (1 - REGRESS) * (rating[t] - 1500.0)
    for t in cur_teams - prev_teams:
        rating[t] = new


def season_stats(done, team):
    """Table line, goals per game, last five and home/away record from this season's earlier matches."""
    pts = gf = ga = n = 0
    form, home, away = [], [0, 0, 0], [0, 0, 0]
    for m in done:
        if team not in (m["home"], m["away"]):
            continue
        at_home = m["home"] == team
        f, a = (m["gh"], m["ga"]) if at_home else (m["ga"], m["gh"])
        k = 0 if f > a else 1 if f == a else 2
        pts += (3, 1, 0)[k]
        gf, ga, n = gf + f, ga + a, n + 1
        form.append("WDL"[k])
        (home if at_home else away)[k] += 1
    return {"pts": pts, "gf": gf, "ga": ga, "n": n, "form": form[-5:], "home": home, "away": away}


def position(done, teams, team):
    if not done:
        return None
    tab = {t: season_stats(done, t) for t in teams}
    order = sorted(teams, key=lambda t: (-tab[t]["pts"], -(tab[t]["gf"] - tab[t]["ga"]), -tab[t]["gf"], t))
    return order.index(team) + 1


def build_features(rows):
    """Incremental pass: features of each match from matches strictly earlier in time."""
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


def brute_features(rows, target):
    """Independent check: replay everything strictly before the target's kick-off from scratch."""
    before = [r for r in rows if r["ts"] < target["ts"]]
    rating, prev = {}, set()
    for s in sorted({r["season"] for r in rows if r["season"] <= target["season"]}):
        all_s = [r for r in rows if r["season"] == s]
        teams = {r["home"] for r in all_s} | {r["away"] for r in all_s}
        elo_start(prev, teams, rating)
        for r in (x for x in before if x["season"] == s):
            e = 1 / (1 + 10 ** (-(rating[r["home"]] + HFA - rating[r["away"]]) / 400))
            w = 1.0 if r["gh"] > r["ga"] else 0.5 if r["gh"] == r["ga"] else 0.0
            d = K * margin(r["gh"] - r["ga"]) * (w - e)
            rating[r["home"]] += d
            rating[r["away"]] -= d
        prev = teams
    done = [r for r in before if r["season"] == target["season"]]
    teams = {r["home"] for r in rows if r["season"] == target["season"]} | {r["away"] for r in rows if r["season"] == target["season"]}
    return {"elo_h": rating[target["home"]], "elo_a": rating[target["away"]],
            "h": season_stats(done, target["home"]), "a": season_stats(done, target["away"]),
            "pos_h": position(done, teams, target["home"]), "pos_a": position(done, teams, target["away"])}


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


def prompt(r, f, masked):
    d = r["date"]
    when = f"{int(d[8:])} {MONTHS[int(d[5:7]) - 1]} {d[:4]}"
    hn, an = ("Team A", "Team B") if masked else (r["home"], r["away"])
    head = (f"{r['league']} {season_name(r['season'])} | Match | Date hidden | Venue hidden" if masked else
            f"{r['league']} {season_name(r['season'])} | {r['round']} | {when} | {r['venue']}")
    user = (f"{head}\n\n{team_line(hn, 'Home', f['elo_h'], f['h'], f['pos_h'], f['h']['home'])}\n\n"
            f"{team_line(an, 'Away', f['elo_a'], f['a'], f['pos_a'], f['a']['away'])}\n\nPredict result, score, and reasoning.")
    return user, reasoning(hn, an, f)


def result(gh, ga):
    return "home_win" if gh > ga else "away_win" if ga > gh else "draw"


def record(r, f, masked, score=None):
    gh, ga = score if score else (r["gh"], r["ga"])
    user, why = prompt(r, f, masked)
    meta = {"fixture_id": r["id"], "league_id": r["league_id"], "league": r["league"], "season": r["season"], "date": r["date"],
            "home_team": r["home"], "away_team": r["away"], "result": result(r["gh"], r["ga"]),
            "score": f"{r['gh']}-{r['ga']}", "anonymized": masked, "elo_h": round(f["elo_h"], 1), "elo_a": round(f["elo_a"], 1)}
    if score:
        meta["target_score"] = f"{gh}-{ga}"
    return {"messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user},
                         {"role": "assistant", "content": f"Prediction: {result(gh, ga)}\nScore: {gh}-{ga}\nReasoning: {why}"}],
            "metadata": meta}


def fake_scores(pool, seed):
    """A different score with the same result, drawn from the pool's own scores with that result."""
    by_res = defaultdict(list)
    for r in pool:
        by_res[result(r["gh"], r["ga"])].append((r["gh"], r["ga"]))
    rng = random.Random(seed)
    out = {}
    for r in pool:
        choices = [s for s in by_res[result(r["gh"], r["ga"])] if s != (r["gh"], r["ga"])]
        out[r["id"]] = rng.choice(choices)
    return out


def write(path, rows):
    if path.exists():
        raise SystemExit(f"{path} exists; not overwriting")
    path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--known", type=int, required=True)
    ap.add_argument("--unknown", type=int, required=True)
    ap.add_argument("--train-seasons", default="2016,2017")
    ap.add_argument("--n", type=int, default=192)
    ap.add_argument("--ntest", type=int, default=200)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    tr = {int(s) for s in args.train_seasons.split(",")}
    leagues = {lg: load_league(lg) for lg in (args.known, args.unknown)}
    feats = {lg: build_features(rows) for lg, rows in leagues.items()}

    # Independent check of the features on 50 sampled matches.
    rng = random.Random(7)
    for lg, rows in leagues.items():
        for r in rng.sample([x for x in rows if x["season"] in tr | {2019, 2025}], 25):
            b, a = brute_features(rows, r), feats[lg][r["id"]]
            assert b["h"] == a["h"] and b["a"] == a["a"] and b["pos_h"] == a["pos_h"] and b["pos_a"] == a["pos_a"], r["id"]
            assert abs(b["elo_h"] - a["elo_h"]) < 1e-6 and abs(b["elo_a"] - a["elo_a"]) < 1e-6, r["id"]
    print("feature check: 50 matches recomputed from scratch agree")

    manifest = {}
    for name, lg in (("known", args.known), ("unknown", args.unknown)):
        pool = [r for r in leagues[lg] if r["season"] in tr]
        train = random.Random(f"train-{lg}").sample(pool, args.n)
        fake = fake_scores(train, seed=lg)
        write(out / f"train_{name}_real.jsonl", [record(r, feats[lg][r["id"]], False) for r in train])
        write(out / f"train_{name}_fake.jsonl", [record(r, feats[lg][r["id"]], False, fake[r["id"]]) for r in train])
        rest = [r for r in pool if r["id"] not in {x["id"] for x in train}]
        demos = random.Random(f"demos-{lg}").sample(rest, 5)
        dj = {"named": [], "anon": [], "named_fixtures": [r["id"] for r in demos]}
        for r in demos:
            for key, masked in (("named", False), ("anon", True)):
                m = record(r, feats[lg][r["id"]], masked)["messages"]
                dj[key].append([m[1], m[2]])
        dp = out / f"icl_demos_{name}.json"
        if dp.exists():
            raise SystemExit(f"{dp} exists")
        dp.write_text(json.dumps(dj, ensure_ascii=False, indent=1))
        manifest[name] = {"league": lg, "train_ids": [r["id"] for r in train],
                          "fake": {str(k): f"{v[0]}-{v[1]}" for k, v in fake.items()},
                          "same_as_real": sum(fake[r["id"]] == (r["gh"], r["ga"]) for r in train)}
    tests = (("known19", args.known, 2019), ("unknown19", args.unknown, 2019), ("known25", args.known, 2025))
    for name, lg, s in tests:
        pool = [r for r in leagues[lg] if r["season"] == s]
        pick = random.Random(f"test-{name}").sample(pool, min(args.ntest, len(pool)))
        for suffix, masked in (("", False), ("_mask", True)):
            write(out / f"test_{name}{suffix}.jsonl", [record(r, feats[lg][r["id"]], masked) for r in pick])
        manifest[f"test_{name}"] = [r["id"] for r in pick]
    small = random.Random("small").sample([r for r in leagues[args.known] if r["season"] == 2018], 32)
    write(out / "eval_small.jsonl", [record(r, feats[args.known][r["id"]], False) for r in small])
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("wrote", sorted(p.name for p in out.iterdir()))
    print("fake equal to real:", {k: v["same_as_real"] for k, v in manifest.items() if isinstance(v, dict)})
    ex = json.loads((out / "train_known_real.jsonl").read_text().splitlines()[0])
    print(ex["messages"][1]["content"]); print(ex["messages"][2]["content"])


if __name__ == "__main__":
    main()
