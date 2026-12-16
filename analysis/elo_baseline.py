"""An Elo baseline for the 2022 and 2026 test matches, from a public-domain results file.

    python analysis/elo_baseline.py --results PATH/results.csv [--commit SHA]

Data: martj42/international_results (CC0 1.0), every men's full international since 1872. Ratings follow the
World Football Elo method: start at 1500; K = 60 for World Cup finals, 50 for continental finals, 40 for
qualifiers and the Nations League, 30 for other tournaments, 20 for friendlies; K is multiplied by 1.5 for a
two-goal margin and by (11 + margin) / 8 for three or more; the home side gets +100 only when the match is not
on neutral ground (at a World Cup, only a host plays at home). A shoot-out counts as a draw, as in our labels.

Each test match is predicted from the two teams' ratings before it. Two rules: the higher-rated side wins (never
a draw), and the same with a draw band |E - 0.5| < tau, tau fitted on the 2010, 2014 and 2018 World Cups (the
training years). "Home" is the first-listed team of our test prompts. Writes analysis/elo_baseline.json.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RR = HERE.parent / "rerun"
ALIAS = {"USA": "United States", "Türkiye": "Turkey", "Czechia": "Czech Republic", "Congo DR": "DR Congo",
         "Bosnia & Herzegovina": "Bosnia and Herzegovina", "Cape Verde Islands": "Cape Verde"}
CONTINENTAL = {"UEFA Euro", "Copa América", "African Cup of Nations", "AFC Asian Cup", "Gold Cup",
               "CONCACAF Championship", "Oceania Nations Cup", "Confederations Cup"}


def k_factor(t: str) -> int:
    if t == "FIFA World Cup":
        return 60
    if t in CONTINENTAL:
        return 50
    if "qualification" in t or "Nations League" in t:
        return 40
    if t == "Friendly":
        return 20
    return 30


def result(h: int, a: int) -> str:
    return "home_win" if h > a else "away_win" if a > h else "draw"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    ap.add_argument("--commit", default="")
    args = ap.parse_args()

    rating: dict[str, float] = {}
    wc = []  # World Cup matches with pre-match expectations, in date order
    for r in csv.DictReader(open(args.results, encoding="utf-8")):
        if r["home_score"] in ("", "NA") or r["away_score"] in ("", "NA"):
            continue
        h, a = r["home_team"], r["away_team"]
        hs, as_ = int(r["home_score"]), int(r["away_score"])
        rh, ra = rating.get(h, 1500.0), rating.get(a, 1500.0)
        adv = 0 if r["neutral"] == "TRUE" else 100
        e = 1 / (10 ** (-(rh + adv - ra) / 400) + 1)
        if r["tournament"] == "FIFA World Cup":
            wc.append({"date": r["date"], "home": h, "away": a, "score": (hs, as_), "e_home": e, "neutral": r["neutral"] == "TRUE"})
        margin = abs(hs - as_)
        k = k_factor(r["tournament"]) * (1 if margin <= 1 else 1.5 if margin == 2 else (11 + margin) / 8)
        w = 1.0 if hs > as_ else 0.0 if hs < as_ else 0.5
        rating[h], rating[a] = rh + k * (w - e), ra - k * (w - e)

    def pred(e, tau):
        return "draw" if abs(e - 0.5) < tau else "home_win" if e > 0.5 else "away_win"

    # Draw band from the training years.
    fit = [m for m in wc if m["date"][:4] in ("2010", "2014", "2018")]
    taus = [i / 200 for i in range(0, 61)]
    acc = {t: sum(pred(m["e_home"], t) == result(*m["score"]) for m in fit) / len(fit) for t in taus}
    tau = max(taus, key=lambda t: (acc[t], -t))

    out = {"source": "martj42/international_results (CC0 1.0)", "commit": args.commit, "tau": tau,
           "fit_matches": len(fit), "fit_accuracy": {"no_draw": acc[0.0], "band": acc[tau]}}
    for year, prompts in (("2022", "prompts/eval.jsonl"), ("2026", "prompts2026/eval.jsonl")):
        pool = [m for m in wc if m["date"][:4] == year]
        used, rows = set(), []
        for line in open(RR / prompts, encoding="utf-8"):
            md = json.loads(line)["metadata"]
            if md["anonymized"]:
                continue
            h, a = ALIAS.get(md["home_team"], md["home_team"]), ALIAS.get(md["away_team"], md["away_team"])
            gh, ga = (int(x) for x in md["score"].split("-"))
            cand = [i for i, m in enumerate(pool) if i not in used and {m["home"], m["away"]} == {h, a}]
            hit = None
            for i in cand:  # same pair twice in one tournament: take the earliest one with the same score
                m = pool[i]
                sc = m["score"] if m["home"] == h else m["score"][::-1]
                if sc == (gh, ga):
                    hit = i
                    break
            assert hit is not None, (year, md)
            used.add(hit)
            m = pool[hit]
            e = m["e_home"] if m["home"] == h else 1 - m["e_home"]
            rows.append({"fixture_id": md["fixture_id"], "y": md["result"], "e_home": e,
                         "no_draw": pred(e, 0.0), "band": pred(e, tau)})
        n = len(rows)
        fav_won = sum((r["e_home"] > 0.5 and r["y"] == "home_win") or (r["e_home"] < 0.5 and r["y"] == "away_win") for r in rows)
        decisive = sum(r["y"] != "draw" for r in rows)
        out[year] = {"n": n, "no_draw": sum(r["no_draw"] == r["y"] for r in rows) / n,
                     "band": sum(r["band"] == r["y"] for r in rows) / n,
                     "band_draws_predicted": sum(r["band"] == "draw" for r in rows),
                     "always_home": sum(r["y"] == "home_win" for r in rows) / n,
                     "favourite_won": fav_won / n, "favourite_won_of_decisive": fav_won / decisive,
                     "matches": rows}
        print(f"{year}: n={n}  Elo no-draw {out[year]['no_draw']:.1%}  Elo with draw band {out[year]['band']:.1%} "
              f"({out[year]['band_draws_predicted']} draws predicted)  always-home {out[year]['always_home']:.1%}  "
              f"favourite won {fav_won}/{n} ({fav_won / n:.1%}; {fav_won / decisive:.1%} of decisive)")
    print(f"draw band tau={tau} fitted on {len(fit)} matches of 2010-2018 (accuracy {acc[0.0]:.1%} -> {acc[tau]:.1%})")
    (HERE / "elo_baseline.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
