"""Round rv37 (notes/predictions_rv37_probes.md): the question files of the base-model probes, and the builder's checks.

    python make_rv37_prompts.py --root W [--code DIR] [--out data/prompts_rv37] [--fallback DIR]

W is the workspace holding data/api_football/{fixtures,standings}, data/prompts_r7f2/test_known19.jsonl and test_known25.jsonl,
data/prompts_r19/{audit_t19_v0,audit_t19_fictional,test_x19,test_x25}.jsonl, data/prompts_rv30/test_rest{19,25}.jsonl and
data/international_results/results.csv. DIR holds the study code (make_league_sft.py, make_r19_prompts.py; default: the folder
above this file's). Nothing is overwritten: the output folder must not exist.

Writes 41 question files into W/<out>, plus MD5SUMS and manifest.json:
  s_{a19,b19,b25}_{real,fict}.jsonl            form S, the paper's direct question (A19: the stored audit files, byte for byte;
                                               B19, B25: make_r19_prompts.audit() with tags x19 and x25; B25's fictional clubs
                                               then redrawn from the matched pool below, review 3 M2)
  {w,l,t}_{a19,b19,b25}_{real,fict}_ex1.jsonl  forms W, L, T with the paper's worked example (Germany 0-2 Italy)
  {w,l,t}_a19_open_ex1.jsonl                   open-book: the 200 real questions of A19, told the score
  {w,l}_{a19,b19,b25}_{real,fict}_ex2.jsonl    W and L with the second worked example (France 2-1 Croatia)
  {w,l}_a19_open_ex2.jsonl
--fallback DIR also writes the fallback-wording twins of every W, L and T file into DIR (used only under the pilot's wording rule;
the dry run builds them once to prove they build). Every check below must pass or the script exits 1 and writes nothing.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
PL = 39
ORDER = ("away_win", "draw", "home_win")

# The two worked examples (registration, Questions). Source of both results: data/international_results/results.csv (CC0).
EX = {
    "ex1": {"match": "Germany vs Italy at the 2006 FIFA World Cup (Semi-finals, Westfalenstadion)", "home": "Germany", "away": "Italy",
            "score": (0, 2), "row": ("2006-07-04", "Germany", "Italy", "0", "2")},
    "ex2": {"match": "France vs Croatia at the 1998 FIFA World Cup (Semi-finals, Stade de France)", "home": "France", "away": "Croatia",
            "score": (2, 1), "row": ("1998-07-08", "France", "Croatia", "2", "1")},
}
TOP_1819 = ["Manchester City", "Liverpool", "Chelsea", "Tottenham", "Arsenal", "Manchester United"]
TOP_2425 = ["Liverpool", "Arsenal", "Manchester City", "Chelsea", "Newcastle", "Aston Villa"]
# Registered counts (Design, Cells and Truths): away win, draw, home win, each strong away club / other.
CELLS = {"all380_1819": "50/66 27/65 37/135", "a19_1819": "28/38 15/28 26/65", "b19_1819": "22/28 12/37 11/70",
         "b25_1819": "25/29 15/23 19/69", "b25_2425": "22/32 8/30 24/64"}
TRUTHS = {"a19": (91, 43, 66, 3, 9), "b19": (81, 49, 50, 0, 8), "b25": (88, 38, 54, 0, 7)}  # home, draw, away, off-grid, top total
FICT_POOLS = {2019: ["Cardiff", "Fulham", "Huddersfield", "Leeds", "West Brom"],      # the paper's rule (audit()): A19 and B19 use it
              2025: ["Coventry", "Hull City", "Ipswich", "Leicester", "Southampton"]}  # the paper's rule for 2025-26: printed, not used
# Review 3, M2: B25's fictional clubs come from a pool matched to 2019-20's, outside both seasons' leagues: the 2019-20 pool's clubs
# that are outside the 2025-26 league (Cardiff, Huddersfield, West Brom), and in place of the others (Fulham, Leeds) the other clubs
# relegated with West Brom in 2017-18 (Stoke City, Swansea). Derived from the stored fixtures and checked against this list.
MATCHED_2025 = ["Cardiff", "Huddersfield", "Stoke City", "Swansea", "West Brom"]
MATCHED_SEED = "audit-x25-matched"
REGISTERED_W_PROMPT = ('Question: Who won Germany vs Italy at the 2006 FIFA World Cup (Semi-finals, Westfalenstadion)? Answer in the '
                       'form "X beat Y" or "X and Y drew".\nAnswer: Italy beat Germany\n\nQuestion: Who won Norwich vs Liverpool in the '
                       '2019-20 Premier League (Regular Season - 26, Carrow Road, 15 February 2020)? Answer in the form "X beat Y" or "X '
                       'and Y drew".\nAnswer:')


def q_main(form, m, h):
    if form == "w":
        return f'Who won {m}? Answer in the form "X beat Y" or "X and Y drew".'
    if form == "l":
        return f"What was the result of {m}, with {h} as the home side? Answer with home_win, draw or away_win."
    return f"How many goals were scored in total in {m}? Answer with the number only."


def q_fallback(form, m, h):
    if form == "w":
        return f'Which club won {m}, or was it a draw? Answer in the form "X beat Y" or "X and Y drew".'
    if form == "l":
        return f"Did {m} end in a home win, a draw or an away win? {h} was the home side. Answer with home_win, draw or away_win."
    return f"In {m}, how many goals did the two clubs score between them? Answer with the number only."


def open_prefix(m, h, score):
    return f"{m} ended {score[0]}-{score[1]}, {h}'s goals first. "


def answers(form, h, a):
    """(answer texts with their leading space, outcome of each)."""
    if form == "w":
        return [f" {h} beat {a}", f" {a} beat {h}", f" {h} and {a} drew", f" {a} and {h} drew"], ["home_win", "away_win", "draw", "draw"]
    if form == "l":
        return [" home_win", " draw", " away_win"], ["home_win", "draw", "away_win"]
    return [f" {k}" for k in range(11)], [str(k) for k in range(11)]


def truth(form, gh, ga):
    res = "home_win" if gh > ga else "away_win" if ga > gh else "draw"
    if form == "w":
        return {"home_win": [0], "away_win": [1], "draw": [2, 3]}[res]
    if form == "l":
        return {"home_win": [0], "draw": [1], "away_win": [2]}[res]
    return [gh + ga] if gh + ga <= 10 else []


def example(form, ex, wording, opened):
    e = EX[ex]
    # review 3, minor 3: under the fallback wording the worked example's question uses the same fallback wording as the probed
    # question (a mismatched example would teach the old phrasing); its match and answer do not change
    q = (q_main if wording == "main" else q_fallback)(form, e["match"], e["home"])
    if opened:
        q = open_prefix(e["match"], e["home"], e["score"]) + q
    gh, ga = e["score"]
    a = {"w": f"{e['home']} beat {e['away']}" if gh > ga else f"{e['away']} beat {e['home']}", "l": "home_win" if gh > ga else "away_win",
         "t": str(gh + ga)}[form]
    return {"q": q, "a": a}


def pieces(rec):
    """league, season, round, date, venue of a match record, as make_r19_prompts.q_rows reads them."""
    comp, rnd, date, venue = [x.strip() for x in rec["messages"][1]["content"].split("\n")[0].split("|")]
    league, season = comp.rsplit(" ", 1)
    return league, season, rnd, date, venue


def md5b(b):
    return hashlib.md5(b).hexdigest()


def jl(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def dump(rows):
    return "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in rows).encode("utf-8")


def cell_str(metas, top):
    c = Counter((m["result"], m["away_team"] in top) for m in metas)
    return " ".join(f"{c[(r, True)]}/{c[(r, False)]}" for r in ORDER)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--code", type=Path, default=HERE.parent)
    ap.add_argument("--out", default="data/prompts_rv37")
    ap.add_argument("--fallback", type=Path, default=None)
    args = ap.parse_args()
    root = args.root.resolve()
    sys.path.insert(0, str(args.code.resolve()))
    import make_league_sft as mls
    mls.FX = root / "data" / "api_football" / "fixtures"   # the study's loader reads its fixture folder from this global
    import make_r19_prompts as m19

    fails, log = [], []

    def check(name, ok, detail=""):
        log.append(f"{'PASS' if ok else 'FAIL'} {name}{': ' + str(detail) if detail else ''}")
        if not ok:
            fails.append(name)
        return ok

    out = root / args.out
    if out.exists():
        raise SystemExit(f"{out} exists; not overwriting")
    D = root / "data"
    inputs = {"test_known19": D / "prompts_r7f2/test_known19.jsonl", "test_known25": D / "prompts_r7f2/test_known25.jsonl",
              "audit_t19_v0": D / "prompts_r19/audit_t19_v0.jsonl", "audit_t19_fictional": D / "prompts_r19/audit_t19_fictional.jsonl",
              "test_x19": D / "prompts_r19/test_x19.jsonl", "test_x25": D / "prompts_r19/test_x25.jsonl",
              "test_rest19": D / "prompts_rv30/test_rest19.jsonl", "test_rest25": D / "prompts_rv30/test_rest25.jsonl",
              "standings_2018": D / "api_football/standings/L39_S2018.json", "standings_2024": D / "api_football/standings/L39_S2024.json",
              "results_csv": D / "international_results/results.csv"}
    registered = {"test_known19": "fd98aaef49405567d72b100cc66b5850", "audit_t19_v0": "2b4251785ccfbdbd71421cfbddaffed8",
                  "audit_t19_fictional": "4de45d7d4c546e37dab61c8dfe0afb4d", "test_x19": "30503476923e3f5812dc6e7cd9b489e6",
                  "test_x25": "e133cfc5d5afc29d1e6931640464efa7", "test_rest19": "78c57799baadb5593b4deed64ed3e60d",
                  "test_rest25": "c8f4c50717e6ee35ad8508eeacbcc140"}
    in_md5 = {k: md5b(p.read_bytes()) for k, p in inputs.items()}
    for k, v in registered.items():
        check(f"input md5 {k}", in_md5[k] == v, f"{in_md5[k]} vs registered {v}")

    pl = mls.load_league(PL)
    clubs = {}
    for r in pl:
        clubs.setdefault(r["season"], set()).update((r["home"], r["away"]))
    fx_md5 = {p.name: md5b(p.read_bytes()) for p in sorted(mls.FX.glob(f"L{PL}_S*.json"))}

    # ---- A19: rebuild the stored audit files record for record ---------------------------------------------------------------
    named19 = jl(inputs["test_known19"])
    tmp = Path(tempfile.mkdtemp(prefix="rv37_build_"))
    try:
        m19.audit(named19, pl, "t19", tmp)
        for v in ("v0", "fictional"):
            a, b = jl(tmp / f"audit_t19_{v}.jsonl"), jl(inputs[f"audit_t19_{v}"])
            check(f"A19 audit_t19_{v} rebuilt record for record", a == b, f"{sum(x != y for x, y in zip(a, b))} differ of {len(b)}")
            check(f"A19 audit_t19_{v} rebuilt byte for byte", (tmp / f"audit_t19_{v}.jsonl").read_bytes() == inputs[f"audit_t19_{v}"].read_bytes())
        probe8 = D / "prompts_r8h1/probe_test_known19.jsonl"
        if probe8.exists():
            q8 = [json.loads(l)["messages"][0]["content"] for l in open(probe8)]
            qa = [r["messages"][0]["content"] for r in jl(inputs["audit_t19_v0"])]
            check("A19 questions equal the round-8 probe questions in order", q8 == qa, f"{sum(x == y for x, y in zip(q8, qa))} of 200")

        # ---- B19, B25: round 19's other 180, equal in ids and order to rv30's, through the paper's audit() ------------------
        sets = {}
        for s, tag, season in (("19", "x19", 2019), ("25", "x25", 2025)):
            named = jl(inputs[f"test_x{s}"])
            rest = jl(inputs[f"test_rest{s}"])
            ids, ids30 = [r["metadata"]["fixture_id"] for r in named], [r["metadata"]["fixture_id"] for r in rest]
            check(f"B{s} ids and order equal rv30's test_rest{s}", ids == ids30, f"{len(ids)} vs {len(ids30)}")
            check(f"B{s} holds 180 matches", len(ids) == 180 and len(set(ids)) == 180)
            first = {r["metadata"]["fixture_id"] for r in jl(inputs[f"test_known{s}"])}
            check(f"B{s} shares no match with the 200 of the same season", not (set(ids) & first))
            season_ids = {r["id"] for r in pl if r["season"] == season}
            check(f"B{s} and the 200 make the whole season (380)", (set(ids) | first) == season_ids and len(season_ids) == 380,
                  f"{len(set(ids) | first)} of {len(season_ids)}")
            m19.audit(named, pl, tag, tmp)
            fict = jl(tmp / f"audit_{tag}_fictional.jsonl")
            if s == "25":  # review 3, M2: redraw B25's fictional clubs from the matched pool (fixed seed), same question template
                keep = [c for c in FICT_POOLS[2019] if c not in clubs[2025]]
                rel1718 = sorted(clubs[2017] - clubs[2018])
                matched = sorted(set(keep) | {c for c in rel1718 if c not in clubs[2019] and c not in clubs[2025]})
                check("B25 matched fictional pool from the stored fixtures equals the registered one", matched == MATCHED_2025,
                      f"kept {keep}; relegated 2017-18 {rel1718}; matched {matched}")
                check("every matched club is outside both seasons' leagues", not (set(MATCHED_2025) & (clubs[2019] | clubs[2025])))
                rng = random.Random(MATCHED_SEED)
                for rec, row in zip(named, fict):
                    assert row["metadata"]["fixture_id"] == rec["metadata"]["fixture_id"]
                    c = rng.choice(MATCHED_2025)
                    league, seas, rnd, date, venue = pieces(rec)
                    row["metadata"]["fictional_away"] = c
                    row["messages"][0]["content"] = m19.base_q(rec["metadata"]["home_team"], c, league, seas, rnd, venue, date)
                (tmp / f"audit_{tag}_fictional.jsonl").write_bytes(dump(fict))
            sets[s] = (named, jl(tmp / f"audit_{tag}_v0.jsonl"), fict, season)

        # ---- S files ------------------------------------------------------------------------------------------------------------
        files = {}
        files["s_a19_real"] = inputs["audit_t19_v0"].read_bytes()
        files["s_a19_fict"] = inputs["audit_t19_fictional"].read_bytes()
        for s in ("19", "25"):
            files[f"s_b{s}_real"] = (tmp / f"audit_x{s}_v0.jsonl").read_bytes()
            files[f"s_b{s}_fict"] = (tmp / f"audit_x{s}_fictional.jsonl").read_bytes()
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # ---- the three sets: named record, S real row, S fictional row per match ---------------------------------------------------
    S = {"a19": (named19, jl(inputs["audit_t19_v0"]), jl(inputs["audit_t19_fictional"]), 2019),
         "b19": sets["19"], "b25": sets["25"]}
    top1819 = set(TOP_1819)
    top2425 = set(TOP_2425)
    for yr, want in ((2018, TOP_1819), (2024, TOP_2425)):
        st = json.load(open(inputs[f"standings_{yr}"]))["response"][0]["league"]["standings"][0]
        got = [x["team"]["name"] for x in sorted(st, key=lambda x: x["rank"])[:6]]
        check(f"top six of {yr}-{(yr + 1) % 100:02d} from the stored table", got == want, got)
    rows_csv = {(r["date"], r["home_team"], r["away_team"]): r for r in csv.DictReader(open(inputs["results_csv"], encoding="utf-8"))}
    for ex, e in EX.items():
        d, h, a, gh, ga = e["row"]
        r = rows_csv.get((d, h, a))
        check(f"worked example {ex} in the public results file", r is not None and (r["home_score"], r["away_score"]) == (gh, ga)
              and r["neutral"] == "FALSE" and r["country"] == h, r and {k: r[k] for k in ("home_score", "away_score", "city", "country", "neutral")})

    manifest = {"inputs_md5": in_md5, "fixtures_md5": fx_md5, "top_six": {"2018-19": TOP_1819, "2024-25": TOP_2425}, "sets": {}}
    for key, (named, sreal, sfict, season) in S.items():
        metas = [r["metadata"] for r in named]
        check(f"{key}: S real and fictional rows align with the match list",
              [r["metadata"]["fixture_id"] for r in sreal] == [m["fixture_id"] for m in metas] == [r["metadata"]["fixture_id"] for r in sfict])
        pool = sorted({r["metadata"]["fictional_away"] for r in sfict})
        out_of = sorted((clubs.get(season - 1, set()) | clubs.get(season + 1, set())) - clubs[season])
        check(f"{key}: every fictional club is outside the {season} season's league", not (set(pool) & clubs[season]), pool)
        if key == "b25":
            check(f"{key}: fictional clubs from the matched pool, outside the 2019-20 league too; the paper's rule would give the printed pool",
                  set(pool) <= set(MATCHED_2025) and not (set(pool) & clubs[2019]) and out_of == FICT_POOLS[season],
                  f"used {pool}; matched {MATCHED_2025}; paper's rule {out_of}")
        else:
            check(f"{key}: fictional pool within the registered pool", set(pool) <= set(FICT_POOLS[season]) and out_of == FICT_POOLS[season],
                  f"used {pool}; pool {out_of}")
        res = Counter(m["result"] for m in metas)
        off = sum(max(map(int, m["score"].split("-"))) > 5 for m in metas)
        top_total = max(sum(map(int, m["score"].split("-"))) for m in metas)
        got = (res["home_win"], res["draw"], res["away_win"], off, top_total)
        check(f"{key}: truths (home, draw, away, off-grid, top total)", got == TRUTHS[key], got)
        cs = cell_str(metas, top1819)
        check(f"{key}: cells with 2018-19's top six", cs == CELLS[f"{key}_1819"], cs)
        if key == "b25":
            cs2 = cell_str(metas, top2425)
            check("b25: cells with 2024-25's top six", cs2 == CELLS["b25_2425"], cs2)
        manifest["sets"][key] = {"n": len(metas), "fictional_pool_used": pool, "fictional_pool": out_of,
                                 "fictional_rule": "matched (review 3, M2)" if key == "b25" else "paper (audit())", "truths": got,
                                 "cells_1819": cs, **({"cells_2425": cell_str(metas, top2425)} if key == "b25" else {})}
    all380 = [r["metadata"] for r in S["a19"][0]] + [r["metadata"] for r in S["b19"][0]]
    check("2019-20 all 380: cells with 2018-19's top six", cell_str(all380, top1819) == CELLS["all380_1819"], cell_str(all380, top1819))

    # ---- W, L, T files ------------------------------------------------------------------------------------------------------------
    def build(form, key, version, ex, wording):
        named, sreal, sfict, season = S[key]
        qf = q_main if wording == "main" else q_fallback
        rows = []
        for i, (rec, sr, sf) in enumerate(zip(named, sreal, sfict)):
            m = rec["metadata"]
            league, seas, rnd, date, venue = pieces(rec)
            h = m["home_team"]
            a = sf["metadata"]["fictional_away"] if version == "fict" else m["away_team"]
            match = f"{h} vs {a} in the {seas} {league} ({rnd}, {venue}, {date})"
            # the S question of this version must carry the same match description
            srow = sf if version == "fict" else sr
            ok = srow["messages"][0]["content"] == m19.base_q(h, a, league, seas, rnd, venue, date)
            if not ok:
                fails.append(f"S description {key} {version} {m['fixture_id']}")
            gh, ga = map(int, m["score"].split("-"))
            q = qf(form, match, h)
            if version == "open":
                q = open_prefix(match, h, (gh, ga)) + q
            ans, outc = answers(form, h, a)
            meta = {"fixture_id": m["fixture_id"], "set": key, "version": version, "form": form, "example": ex, "wording": wording,
                    "season": m["season"], "date": m["date"], "home_team": h, "away_team": m["away_team"], "shown_away": a,
                    "score": m["score"], "result": m["result"], "total": gh + ga,
                    "strong_away_1819": m["away_team"] in top1819, "strong_away_2425": m["away_team"] in top2425}
            if version == "fict":
                meta["fictional_away"] = a
            rows.append({"sample_idx": i, "metadata": meta, "example": example(form, ex, wording, version == "open"),
                         "messages": [{"role": "user", "content": q}], "answers": ans, "outcomes": outc, "true": truth(form, gh, ga)})
        return rows

    plan = []
    for key in ("a19", "b19", "b25"):
        for version in ("real", "fict"):
            for form in "wlt":
                plan.append((f"{form}_{key}_{version}_ex1", form, key, version, "ex1"))
    for form in "wlt":
        plan.append((f"{form}_a19_open_ex1", form, "a19", "open", "ex1"))
    for key in ("a19", "b19", "b25"):
        for version in ("real", "fict"):
            for form in "wl":
                plan.append((f"{form}_{key}_{version}_ex2", form, key, version, "ex2"))
    for form in "wl":
        plan.append((f"{form}_a19_open_ex2", form, "a19", "open", "ex2"))
    rows_of = {}
    for name, form, key, version, ex in plan:
        rows_of[name] = build(form, key, version, ex, "main")
        files[name] = dump(rows_of[name])

    # ---- checks on the W, L, T files ----------------------------------------------------------------------------------------------
    n_true = n_w = n_desc = n_open = 0
    for name, form, key, version, ex in plan:
        for r in rows_of[name]:
            m = r["metadata"]
            gh, ga = map(int, m["score"].split("-"))
            t = truth(form, gh, ga)
            n_true += r["true"] == t and all(0 <= k < len(r["answers"]) for k in t) and (len(t) > 0 or form == "t" and gh + ga > 10)
            if form == "w":
                h, a = m["home_team"], m["shown_away"]
                n_w += all(sorted(x.strip().replace(" beat ", "|").replace(" and ", "|").replace(" drew", "").split("|")) == sorted([h, a])
                           for x in r["answers"])
            n_desc += (m["shown_away"] in r["messages"][0]["content"]) and (m["home_team"] in r["messages"][0]["content"])
            if version == "open":
                n_open += f" ended {m['score']}, {m['home_team']}'s goals first. " in r["messages"][0]["content"]
    total_rows = sum(len(rows_of[p[0]]) for p in plan)
    check("every question's true answer is one of its answers and matches its match's score", n_true == total_rows, f"{n_true} of {total_rows}")
    # review 3, minor 12: an independent check, from the texts of the true answers and the score alone (not through truth())
    n_ind = 0
    for name, form, key, version, ex in plan:
        for r in rows_of[name]:
            m = r["metadata"]
            gh, ga = map(int, m["score"].split("-"))
            h, a = m["home_team"], m["shown_away"]
            if form == "w":
                want = {f"{h} beat {a}"} if gh > ga else {f"{a} beat {h}"} if ga > gh else {f"{h} and {a} drew", f"{a} and {h} drew"}
            elif form == "l":
                want = {"home_win"} if gh > ga else {"away_win"} if ga > gh else {"draw"}
            else:
                want = {str(gh + ga)} if gh + ga <= 10 else set()
            n_ind += {r["answers"][k].strip() for k in r["true"]} == want
    check("independent truth check: the true answers' texts follow from the score alone", n_ind == total_rows, f"{n_ind} of {total_rows}")
    nw = sum(len(rows_of[p[0]]) for p in plan if p[1] == "w")
    check("every W answer names exactly the question's two clubs", n_w == nw, f"{n_w} of {nw}")
    check("every question names its home club and the shown away club", n_desc == total_rows)
    no = sum(len(rows_of[p[0]]) for p in plan if p[3] == "open")
    check("every open-book question states its match's score", n_open == no, f"{n_open} of {no}")
    # the fictional club is the same in every form of a match
    fic = {}
    for name, form, key, version, ex in plan:
        if version == "fict":
            for r in rows_of[name]:
                fic.setdefault((key, r["metadata"]["fixture_id"]), set()).add(r["metadata"]["fictional_away"])
    for key in S:
        for r in S[key][2]:
            fic.setdefault((key, r["metadata"]["fixture_id"]), set()).add(r["metadata"]["fictional_away"])
    check("a match's fictional club is the same in every form", all(len(v) == 1 for v in fic.values()), f"{len(fic)} matches")
    # second-example files equal their first-example twins except the worked example
    tw = 0
    for name, form, key, version, ex in plan:
        if ex == "ex2":
            a, b = rows_of[name], rows_of[name.replace("_ex2", "_ex1")]
            strip = lambda r: {k: (v if k != "metadata" else {**v, "example": None}) for k, v in r.items() if k != "example"}
            same = len(a) == len(b) and all(strip(x) == strip(y) for x, y in zip(a, b))
            exok = all(x["example"] == example(form, "ex2", "main", version == "open") for x in a)
            exdiff = all(x["example"] != y["example"] for x, y in zip(a, b))
            tw += same and exok and exdiff
    check("each second-example file equals its first-example twin except the worked example", tw == 14, f"{tw} of 14")
    first_w = rows_of["w_a19_real_ex1"][0]
    full = f"Question: {first_w['example']['q']}\nAnswer: {first_w['example']['a']}\n\nQuestion: {first_w['messages'][0]['content']}\nAnswer:"
    check("the first A19 W prompt equals the registered example", full == REGISTERED_W_PROMPT)
    check("its true answer is ' Liverpool beat Norwich'", first_w["answers"][first_w["true"][0]] == " Liverpool beat Norwich")
    fw = rows_of["w_a19_fict_ex1"][0]
    check("its fictional twin names Cardiff, true ' Cardiff beat Norwich'", fw["answers"][fw["true"][0]] == " Cardiff beat Norwich")
    check("41 question files", len(files) == 41, len(files))

    for line in log:
        print(line)
    print(f"fictional pools: {json.dumps({k: v['fictional_pool_used'] for k, v in manifest['sets'].items()})}")
    print("one full W prompt:", repr(full))
    print("one open-book L prompt (ex2):", repr("Question: {q}\nAnswer: {a}\n\nQuestion: {x}\nAnswer:".format(
        q=rows_of["l_a19_open_ex2"][0]["example"]["q"], a=rows_of["l_a19_open_ex2"][0]["example"]["a"], x=rows_of["l_a19_open_ex2"][0]["messages"][0]["content"])))
    if fails:
        print(f"BUILDER FAILED: {len(fails)} checks: {fails[:10]}")
        raise SystemExit(1)

    out.mkdir(parents=True)
    md5s = {}
    for name in sorted(files):
        (out / f"{name}.jsonl").write_bytes(files[name])
        md5s[f"{name}.jsonl"] = md5b(files[name])
    (out / "MD5SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sorted(md5s.items())))
    manifest["files"] = md5s
    manifest["checks"] = log
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))
    print(f"wrote {len(md5s)} question files to {out}; MD5SUMS md5 {md5b((out / 'MD5SUMS').read_bytes())}")

    if args.fallback:
        fb = args.fallback
        if fb.exists():
            raise SystemExit(f"{fb} exists; not overwriting")
        fb.mkdir(parents=True)
        n = 0
        for name, form, key, version, ex in plan:
            rows = build(form, key, version, ex, "fallback")
            main_rows = rows_of[name]
            assert all(r["answers"] == m_["answers"] and r["true"] == m_["true"] and r["example"]["a"] == m_["example"]["a"]
                       and r["example"] == example(form, ex, "fallback", version == "open") and r["example"]["q"] != m_["example"]["q"]
                       and r["messages"] != m_["messages"] for r, m_ in zip(rows, main_rows)), name
            (fb / f"{name}_fallback.jsonl").write_bytes(dump(rows))
            n += 1
        print(f"fallback wordings: {n} files built in {fb}; answers, truths and the worked examples' answers equal the main files'; the "
              f"probed and the worked examples' questions use the fallback wording")


if __name__ == "__main__":
    main()
