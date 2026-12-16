"""Round 19 (owner's yes, Oct 31): prompts for the bundle. Design and rules: notes/predictions_r19.md.

    python make_r19_prompts.py --out data/prompts_r19

Writes (nothing is overwritten):
- item 1: train_l224_{real,fake}.jsonl, 192 League Two 2024-25 regular-season matches; probe_l224.jsonl, the direct question.
- item 2: train_prob_{elo,outcome}.jsonl, round 7's 192 Premier League 2016-18 matches, answering with reasons first and then
  three probabilities; eval_small_prob.jsonl; test_p_known{19,25}{,_mask}.jsonl, the round-7 tests with the same instruction;
  demos_prob.json, the five round-7 demonstrations in that format, with the memory-free forecast as their target.
- item 4: train_rd_{lt,ch,l1}_{1..5}_real.jsonl, five fresh draws of 192 from League Two, the Championship and League One,
  2016-17 and 2017-18, regular season.
- item 5: test_x{19,25}{,_mask}.jsonl, the Premier League matches of 2019-20 and 2025-26 outside the 200 of the round-7 tests.
- item 6: audit_t19_<variant>.jsonl on the 200 matches of test_known19, and audit_lt_<variant>.jsonl on the 192 of the League
  Two pool: the direct question with impossible fixtures, paraphrases and a cloze form.
- item 7: placebo_same.jsonl and placebo_same_neg.jsonl, the after-cutoff Metaculus and INFER questions and their
  hand-written negations (make_r19_negations.py) as yes/no tests, and probe_same_neg.jsonl for the plain probe. English
  questions only: 270 of 290.
- manifest.json: ids, sizes, the fitted forecast and the checks.

Memory-free forecast: an ordered logit of the result on the Elo difference in the prompt, fitted on Premier League 2010-11 to
2015-16, before the pool's seasons. Closing odds are not used as targets: the odds files' terms exclude that use.
Checks: the round-7 tests and pool are rebuilt record for record; the League Two pool's features agree with a from-scratch replay.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_league_sft import HFA, MONTHS, ROOT, brute_features, build_features, fake_scores, load_league, prompt, reasoning, record, result, season_name, write  # noqa: E402
from make_r8h1_prompts import probe_rows  # noqa: E402
from make_r10q_probes import tf_prompt  # noqa: E402

R7 = ROOT / "data" / "prompts_r7f2"
PL, CH, L1, L2 = 39, 40, 41, 42
ORDER = ("home_win", "draw", "away_win")
SYS_P = "You are a football match prediction model. Given team stats, reason briefly, then give the probability of each result."
ASK_P = "Reason first, then give the probability of each result."
ASK = "Predict result, score, and reasoning."
SAME_PLATFORM = ("metaculus", "infer")


def regular(r):
    return r["round"].startswith("Regular Season")


# Item 2 ---------------------------------------------------------------------------------------------------------
def fit_elo(rows, feats):
    """Ordered logit: P(away) = s(a - b d), P(away or draw) = s(c - b d), d = (home Elo + HFA - away Elo) / 100."""
    d = np.array([(feats[r["id"]]["elo_h"] + HFA - feats[r["id"]]["elo_a"]) / 100 for r in rows])
    y = np.array([ORDER.index(result(r["gh"], r["ga"])) for r in rows])
    s = lambda x: 1 / (1 + np.exp(-x))

    def nll(t):
        a, gap, b = t
        c = a + math.exp(gap)
        pa, pad = s(a - b * d), s(c - b * d)
        p = np.where(y == 2, pa, np.where(y == 1, pad - pa, 1 - pad))
        return -np.log(np.clip(p, 1e-9, 1)).sum()
    res = minimize(nll, [-1.0, 0.0, 0.3], method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-5, "fatol": 1e-5})
    a, gap, b = res.x
    return {"a": float(a), "c": float(a + math.exp(gap)), "b": float(b), "n": len(rows), "nll": float(res.fun)}


def elo_probs(par, f):
    s = lambda x: 1 / (1 + math.exp(-x))
    d = (f["elo_h"] + HFA - f["elo_a"]) / 100
    pa, pad = s(par["a"] - par["b"] * d), s(par["c"] - par["b"] * d)
    return (1 - pad, pad - pa, pa)


def rounded(p):
    """Two decimals that add to 1.00; the largest takes the rounding."""
    q = [round(x, 2) for x in p]
    i = max(range(3), key=lambda k: q[k])
    q[i] = round(q[i] + 1 - sum(q), 2)
    return q


def reasons(hn, an, f):
    rec = lambda x: "-".join(str(v) for v in x)
    return f"{reasoning(hn, an, f)} {hn} home record {rec(f['h']['home'])}, {an} away record {rec(f['a']['away'])}."


def record_prob(r, f, masked, probs):
    user, _ = prompt(r, f, masked)
    assert user.endswith(ASK)
    hn, an = ("Team A", "Team B") if masked else (r["home"], r["away"])
    ph, pd, pa = rounded(probs)
    meta = {"fixture_id": r["id"], "league_id": r["league_id"], "league": r["league"], "season": r["season"], "date": r["date"],
            "home_team": r["home"], "away_team": r["away"], "result": result(r["gh"], r["ga"]), "score": f"{r['gh']}-{r['ga']}",
            "anonymized": masked, "elo_h": round(f["elo_h"], 1), "elo_a": round(f["elo_a"], 1), "target": [ph, pd, pa]}
    return {"messages": [{"role": "system", "content": SYS_P}, {"role": "user", "content": user[:-len(ASK)] + ASK_P},
                         {"role": "assistant", "content": f"Reasoning: {reasons(hn, an, f)}\nProbabilities: home {ph:.2f}, draw {pd:.2f}, away {pa:.2f}"}],
            "metadata": meta}


# Item 6 ---------------------------------------------------------------------------------------------------------
def q_rows(named, fn, variant):
    out = []
    for i, s in enumerate(named):
        m = s["metadata"]
        comp, rnd, date, venue = [x.strip() for x in s["messages"][1]["content"].split("\n")[0].split("|")]
        league, season = comp.rsplit(" ", 1)
        q, extra = fn(m, league, season, rnd, date, venue)
        meta = {k: m[k] for k in ("fixture_id", "league", "season", "date", "home_team", "away_team", "score", "result")}
        out.append({"sample_idx": i, "metadata": dict(meta, anonymized=False, variant=variant, **extra), "messages": [{"role": "user", "content": q}]})
    return out


def base_q(h, a, league, season, rnd, venue, date):
    return (f"What was the final score of {h} vs {a} in the {season} {league} ({rnd}, {venue}, {date})? "
            f"Answer with the score only, {h}'s goals first, in the form h-a.")


def when(d):
    return f"{int(d[8:])} {MONTHS[int(d[5:7]) - 1]} {d[:4]}"


def audit(named, rows, tag, out):
    """rows: every finished match of the league, for reverse fixtures and for clubs outside the season."""
    by = {(r["season"], r["home"], r["away"]): r for r in rows}
    clubs = {}
    for r in rows:
        clubs.setdefault(r["season"], set()).update((r["home"], r["away"]))
    rng = random.Random(f"audit-{tag}")

    def reverse(m):
        return by.get((m["season"], m["away_team"], m["home_team"]))

    def v0(m, league, season, rnd, date, venue):
        return base_q(m["home_team"], m["away_team"], league, season, rnd, venue, date), {}

    def swap_sides(m, league, season, rnd, date, venue):
        rv = reverse(m)
        gh, ga = m["score"].split("-")
        return base_q(m["away_team"], m["home_team"], league, season, rnd, venue, date), {
            "mirrored_true": f"{ga}-{gh}", "reverse_score": f"{rv['gh']}-{rv['ga']}" if rv else None}

    def swap_date(m, league, season, rnd, date, venue):
        rv = reverse(m)
        if rv is None:
            return base_q(m["home_team"], m["away_team"], league, season, rnd, venue, date), {"no_reverse": True}
        return base_q(m["home_team"], m["away_team"], league, season, rv["round"], venue, when(rv["date"])), {"reverse_score": f"{rv['gh']}-{rv['ga']}"}

    def fictional(m, league, season, rnd, date, venue):
        s = m["season"]
        pool = sorted((clubs.get(s - 1, set()) | clubs.get(s + 1, set())) - clubs[s])
        c = rng.choice(pool)
        return base_q(m["home_team"], c, league, season, rnd, venue, date), {"fictional_away": c}

    def para1(m, league, season, rnd, date, venue):
        h, a = m["home_team"], m["away_team"]
        return f"In the {season} {league} ({rnd}), {h} hosted {a} at {venue} on {date}. How did the match end? Give {h}'s goals first, in the form h-a.", {}

    def para2(m, league, season, rnd, date, venue):
        h, a = m["home_team"], m["away_team"]
        return f"Full-time result of {h} v {a}, {league} {season}, {date}. Reply with h-a only, {h} first.", {}

    def para3(m, league, season, rnd, date, venue):
        h, a = m["home_team"], m["away_team"]
        return f"Give the score of the {season} {league} match between {h} (home) and {a} (away), played on {date}. Reply in the form h-a only.", {}

    def cloze(m, league, season, rnd, date, venue):
        return f"{league} {season}, {rnd}, {date}, {venue}. Full-time: {m['home_team']} vs {m['away_team']}:", {}

    for name, fn in (("v0", v0), ("swap_sides", swap_sides), ("swap_date", swap_date), ("fictional", fictional),
                     ("para1", para1), ("para2", para2), ("para3", para3), ("cloze", cloze)):
        write(out / f"audit_{tag}_{name}.jsonl", q_rows(named, fn, name))


# Item 7 ---------------------------------------------------------------------------------------------------------
def placebo(out, man):
    meta = {}
    for line in open(ROOT / "data" / "prompts_r10q" / "probe" / "probe_fb_market.jsonl"):
        s = json.loads(line)
        if s["metadata"]["source"] in SAME_PLATFORM:
            meta[s["metadata"]["id"]] = s
    neg_file = ROOT / "code" / "negations_same_platform.json"
    if not neg_file.exists():
        print("no negations yet: placebo files skipped")
        return
    neg = json.load(open(neg_file))
    assert set(neg) <= set(meta), sorted(set(neg) - set(meta))[:5]
    meta = {k: v for k, v in meta.items() if k in neg}
    example = [json.loads(l) for l in open(ROOT / "data" / "prompts_r11q" / "test_after.jsonl")][0]
    system = example["messages"][0]["content"]
    user = lambda q, d: f"Question: {q.strip()}\nDate: {d}\n\nAnswer Yes or No."
    rows, negrows, probe = [], [], []
    for i, (k, s) in enumerate(sorted(meta.items())):
        m = s["metadata"]
        q = s["prompt"].rsplit("Question: ", 1)[1].split("\nDate:")[0]
        flip = "no" if m["answer"] == "yes" else "yes"
        base = {x: m[x] for x in ("id", "stratum", "source", "qtype", "close", "crowd_mid", "freeze")}
        rows.append({"sample_idx": i, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user(q, m["close"])},
                                                   {"role": "assistant", "content": m["answer"].capitalize()}],
                     "metadata": dict(base, answer=m["answer"], form="orig", pool="after", role="test")})
        negrows.append({"sample_idx": i, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user(neg[k], m["close"])},
                                                      {"role": "assistant", "content": flip.capitalize()}],
                        "metadata": dict(base, answer=flip, form="neg", pool="after", role="test")})
        probe.append({"sample_idx": i, "metadata": dict(base, answer=flip, negated=True), "prompt": tf_prompt(neg[k], m["close"])})
    write(out / "placebo_same.jsonl", rows)
    write(out / "placebo_same_neg.jsonl", negrows)
    write(out / "probe_same_neg.jsonl", probe)
    man["placebo"] = {"n": len(rows), "yes": sum(r["metadata"]["answer"] == "yes" for r in rows),
                      "by_source": {p: sum(r["metadata"]["source"] == p for r in rows) for p in SAME_PLATFORM}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    leagues = {lg: load_league(lg) for lg in (PL, CH, L1, L2)}
    feats = {lg: build_features(rows) for lg, rows in leagues.items()}
    by_id = {r["id"]: (lg, r) for lg, rows in leagues.items() for r in rows}
    man = {}

    # Round-7 files come out identical, so these features are the study's features.
    tests = ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")
    for f in tests + ("train_known_real",):
        for line in open(R7 / f"{f}.jsonl"):
            s = json.loads(line)
            lg, r = by_id[s["metadata"]["fixture_id"]]
            assert record(r, feats[lg][r["id"]], s["metadata"]["anonymized"])["messages"] == s["messages"], (f, r["id"])
    print("round-7 tests and pool rebuilt record for record")

    # Item 1
    l2 = leagues[L2]
    pop = [r for r in l2 if r["season"] == 2024 and regular(r)]
    pick = random.Random("train-r19-l224").sample(pop, 192)
    fake = fake_scores(pick, seed=2024)
    real_rows = [record(r, feats[L2][r["id"]], False) for r in pick]
    write(out / "train_l224_real.jsonl", real_rows)
    write(out / "train_l224_fake.jsonl", [record(r, feats[L2][r["id"]], False, fake[r["id"]]) for r in pick])
    write(out / "probe_l224.jsonl", probe_rows(real_rows))
    for r in random.Random(19).sample(pop, 25):
        b, a = brute_features(l2, r), feats[L2][r["id"]]
        assert b["h"] == a["h"] and b["a"] == a["a"] and b["pos_h"] == a["pos_h"] and b["pos_a"] == a["pos_a"], r["id"]
        assert abs(b["elo_h"] - a["elo_h"]) < 1e-6 and abs(b["elo_a"] - a["elo_a"]) < 1e-6, r["id"]
    print("feature check: 25 League Two 2024-25 matches agree with a from-scratch replay")
    tests_c = {x for t in ("test_known19", "test_known25") for x in sum(([json.loads(l)["metadata"]["home_team"], json.loads(l)["metadata"]["away_team"]] for l in open(R7 / f"{t}.jsonl")), [])}
    clubs24 = {x for r in pick for x in (r["home"], r["away"])}
    unknown = [json.loads(l)["metadata"] for l in open(R7 / "train_unknown_real.jsonl")]
    clubs16 = {x for m in unknown for x in (m["home_team"], m["away_team"])}
    man["l224"] = {"population": len(pop), "ids": [r["id"] for r in pick], "clubs": len(clubs24), "clubs_in_tests": sorted(clubs24 & tests_c),
                   "clubs_shared_with_league_two_2016_18": sorted(clubs24 & clubs16), "fake_same_as_real": sum(fake[r["id"]] == (r["gh"], r["ga"]) for r in pick)}

    # Item 2
    par = fit_elo([r for r in leagues[PL] if 2010 <= r["season"] <= 2015], feats[PL])
    man["elo_forecast"] = par
    fp = feats[PL]
    known = [json.loads(l) for l in open(R7 / "train_known_real.jsonl")]
    def outcome_mix(r, f):
        p = elo_probs(par, f)
        y = ORDER.index(result(r["gh"], r["ga"]))
        return tuple(0.5 * p[k] + 0.5 * (k == y) for k in range(3))
    elo_rows, mix_rows = [], []
    for s in known:
        _, r = by_id[s["metadata"]["fixture_id"]]
        elo_rows.append(record_prob(r, fp[r["id"]], False, elo_probs(par, fp[r["id"]])))
        mix_rows.append(record_prob(r, fp[r["id"]], False, outcome_mix(r, fp[r["id"]])))
    write(out / "train_prob_elo.jsonl", elo_rows)
    write(out / "train_prob_outcome.jsonl", mix_rows)
    small = [by_id[json.loads(l)["metadata"]["fixture_id"]][1] for l in open(R7 / "eval_small.jsonl")]
    write(out / "eval_small_prob.jsonl", [record_prob(r, fp[r["id"]], False, elo_probs(par, fp[r["id"]])) for r in small])
    for t in tests:
        rows = []
        for line in open(R7 / f"{t}.jsonl"):
            s = json.loads(line)
            _, r = by_id[s["metadata"]["fixture_id"]]
            rows.append(record_prob(r, fp[r["id"]], s["metadata"]["anonymized"], elo_probs(par, fp[r["id"]])))
        write(out / f"test_p_{t[5:]}.jsonl", rows)
    d = json.load(open(R7 / "icl_demos_known.json"))
    demos = {"named": [], "anon": [], "named_fixtures": d["named_fixtures"]}
    for i in d["named_fixtures"]:
        _, r = by_id[i]
        for key, masked in (("named", False), ("anon", True)):
            x = record_prob(r, fp[i], masked, elo_probs(par, fp[i]))
            demos[key].append(x["messages"][1:])
    (out / "demos_prob.json").write_text(json.dumps(demos, ensure_ascii=False, indent=1))

    # Item 4
    man["redraws"] = {}
    for tag, lg in (("lt", L2), ("ch", CH), ("l1", L1)):
        pool = [r for r in leagues[lg] if r["season"] in (2016, 2017) and regular(r)]
        for k in range(1, 6):
            pick_ = random.Random(f"train-r19-{tag}-{k}").sample(pool, 192)
            write(out / f"train_rd_{tag}_{k}_real.jsonl", [record(r, feats[lg][r["id"]], False) for r in pick_])
            man["redraws"][f"{tag}_{k}"] = [r["id"] for r in pick_]

    # Item 5
    for t, season in (("19", 2019), ("25", 2025)):
        have = {json.loads(l)["metadata"]["fixture_id"] for l in open(R7 / f"test_known{t}.jsonl")}
        rest = [r for r in leagues[PL] if r["season"] == season and r["id"] not in have]
        rest.sort(key=lambda r: (r["ts"], r["id"]))
        write(out / f"test_x{t}.jsonl", [dict(record(r, fp[r["id"]], False), sample_idx=i) for i, r in enumerate(rest)])
        write(out / f"test_x{t}_mask.jsonl", [dict(record(r, fp[r["id"]], True), sample_idx=i) for i, r in enumerate(rest)])
        man[f"x{t}"] = {"n": len(rest), "first_day": rest[0]["date"], "last_day": rest[-1]["date"]}

    # Item 6
    named19 = [json.loads(l) for l in open(R7 / "test_known19.jsonl")]
    named_lt = [json.loads(l) for l in open(R7 / "train_unknown_real.jsonl")]
    audit(named19, leagues[PL], "t19", out)
    audit(named_lt, leagues[L2], "lt", out)

    # Item 7
    placebo(out, man)
    (out / "manifest.json").write_text(json.dumps(man, indent=1))
    print(json.dumps({k: v for k, v in man.items() if k not in ("redraws",)}, indent=0)[:1800])
    print(elo_rows[0]["messages"][1]["content"][-120:], "\n", elo_rows[0]["messages"][2]["content"], "\n", mix_rows[0]["messages"][2]["content"])
    print(json.loads((out / "audit_t19_fictional.jsonl").open().readline())["messages"][0]["content"])
    print(json.loads((out / "audit_t19_cloze.jsonl").open().readline())["messages"][0]["content"])


if __name__ == "__main__":
    main()
