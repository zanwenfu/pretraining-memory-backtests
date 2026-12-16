"""Hidden names: how often a names-hidden answer that writes a real club names one in the match, against a club-strength
guess; and how many fixtures of its season a names-hidden prompt's statistics fit. Saved outputs only, CPU; written for the
recount of Nov 3 without the validation audit's code (analysis/validation_nov3/integrity.py). Writes analysis/hidden_names.json.

    python analysis/hidden_names.py

Naming, Premier League 2019-20 (before every cutoff) and 2025-26 (after every cutoff):
  answers   every saved names-hidden answer on a Premier League test of the season (files *__test_known{19,25}_mask.json and
            *__test_x{19,25}_mask.json under rerun/, pilots left out, rv15, whose prompts carry a forecast line and whose
            naming analysis/rv15r_s.py reads, rv17, which holds only score grids, rv18 to rv20 and rv23 to rv24, the same adapters re-decoded, and rv22, models outside the main design), by model; the model is the last folder named after one,
            or the round's own model (r7f2: Llama-3.1-8B, r8h3: the 70B).
  clubs     the clubs of the season's 380 test prompts (r7f2 and r19 test files), as their prompts name them.
  naming    an answer names a club if any of those names appears in it as a whole word, case-sensitive; the club it names is
            the first one in the text. A hit: that club played in the match.
  guess     the club whose season-mean Elo (mean of the Elo the season's 380 prompts give it) is nearest the rating the prompt
            shows for one side; computed for each side, for every naming answer. A hit: that club played in the match.
  same arms the subset of arms with names-hidden files on both seasons (an arm is a results folder and the run name).
  per file  the same counts for each answer file; for the 70B, also the pool without its file with the most naming answers.
Identification: every league-season with a names-hidden prompt is rebuilt with the study's own feature code
(rerun/code/make_league_sft.py) from the raw fixtures; a prompt's statistics fit a fixture if both team lines (everything
the model sees but league and season) are equal; the Elo pair alone is the two shown ratings.
"""
from __future__ import annotations

import importlib.util
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RR = HERE.parent / "rerun"
TAGS = {"l31i", "l3i", "mi", "g2i", "g3i", "l70i", "q7i", "q14i", "q3", "o7i", "l31b", "l3b", "g2b", "g3b", "l70b"}
ROUND_MODEL = {"r7f2": "l31i", "r8h3": "l70i"}
SMALL = ("l31i", "l3i", "g2i", "q14i")
ELO = re.compile(r"Team ([AB]) \((Home|Away)\) \| Elo: (\d+)")
TEAM_LINE = re.compile(r"Team [AB] \((?:Home|Away)\) \| ([^\n]*)\n([^\n]*)")


def season_prompts(sy):
    return [json.loads(l) for f in (f"r7f2/prompts/test_known{sy}.jsonl", f"r19/prompts/test_x{sy}.jsonl") for l in open(RR / f)]


def model_of(path):
    parts = path.relative_to(RR).parts
    for p in reversed(parts[:-1]):
        if p in TAGS:
            return p
    return ROUND_MODEL.get(parts[0])


def answer_files(sy):
    pat = re.compile(rf"^(.+)__test_(known|x){sy}_mask\.json$")
    out = []
    for f in sorted(RR.rglob(f"*__test_*{sy}_mask.json")):
        rel = f.relative_to(RR)
        if "pilot" in str(rel) or "external" in rel.parts or rel.parts[0] in ("rv15", "rv17", "rv18", "rv19", "rv20", "rv22", "rv23", "rv24", "rv26", "rv27", "rv28", "rv29", "rv30", "rv31", "rv32", "rv33", "rv36", "rv38", "rv42", "rv43", "rv46", "rv48") or not pat.match(f.name):
            continue
        m = model_of(f)
        if m:
            out.append((m, f))
    return out


def naming(sy):
    rows = season_prompts(sy)
    clubs = sorted({r["metadata"][k] for r in rows for k in ("home_team", "away_team")})
    elo = defaultdict(list)
    for r in rows:
        m = r["metadata"]
        elo[m["home_team"]].append(m["elo_h"])
        elo[m["away_team"]].append(m["elo_a"])
    mean_elo = {c: sum(v) / len(v) for c, v in elo.items()}
    rx = re.compile(r"\b(" + "|".join(sorted(map(re.escape, clubs), key=len, reverse=True)) + r")\b")
    nearest = lambda x: min(clubs, key=lambda c: abs(mean_elo[c] - x))
    prompts = {}
    for t in ("known", "x"):
        f = RR / ("r7f2/prompts" if t == "known" else "r19/prompts") / f"test_{t}{sy}_mask.jsonl"
        prompts[t] = [json.loads(l) for l in open(f)]
    per = defaultdict(lambda: Counter())
    by_file = defaultdict(lambda: Counter())
    files = defaultdict(list)
    for model, f in answer_files(sy):
        t = "known" if f"__test_known{sy}_mask" in f.name else "x"
        meta = prompts[t]
        arm_key = (str(f.parent.relative_to(RR)), f.name.split("__")[0])
        files[model].append((str(f.relative_to(RR)), arm_key))
        for a in json.load(open(f)):
            p = meta[a["sample_idx"]]
            m = p["metadata"]
            if a.get("fixture_id") is not None:
                assert str(a["fixture_id"]) == str(m["fixture_id"]), f
            c = Counter(answers=1)
            hits = rx.findall(a["raw_output"])
            if hits:
                match = {m["home_team"], m["away_team"]}
                ratings = {side: int(r) for _, side, r in ELO.findall(p["messages"][1]["content"])}
                c["naming"] += 1
                c["hit"] += hits[0] in match
                c["any_hit"] += any(h in match for h in hits)
                c["guess_home"] += nearest(ratings["Home"]) in match
                c["guess_away"] += nearest(ratings["Away"]) in match
            per[(model, arm_key)].update(c)
            by_file[(model, str(f.relative_to(RR)))].update(c)
    return clubs, mean_elo, per, files, by_file


def pct(c):
    n = c["naming"]
    return {"answers": c["answers"], "naming": n, "naming_pct": 100 * n / c["answers"] if c["answers"] else None,
            "hit_pct": 100 * c["hit"] / n if n else None, "any_hit_pct": 100 * c["any_hit"] / n if n else None,
            "guess_home_pct": 100 * c["guess_home"] / n if n else None, "guess_away_pct": 100 * c["guess_away"] / n if n else None}


def summarise(per, keep=None):
    by = defaultdict(Counter)
    for (model, arm), c in per.items():
        if keep is None or arm in keep:
            by[model].update(c)
            by["all"].update(c)
    return {m: pct(c) for m, c in by.items()}


def identification():
    spec = importlib.util.spec_from_file_location("mls_hidden", RR / "code" / "make_league_sft.py")
    mls = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mls)
    mls.FX = RR / "external" / "api_football_raw" / "fixtures"
    # rv26 (the held-out 2018-19 test) and rv27 (the 2024-25 placebo) are left out: each has its own analysis (rv26h_s, rv27p_s), and
    # this scan's ranges stay as they were. So are rv28 (rv28u_s), rv29's planted control (rv29p_s), rv30's other 180 matches of each
    # test season (rv30_s), rv31's planted control (rv31_s) and the result-only forecasters of rv32 and rv36 (rv32_s, rv36_s). rv38 (the answer-form round, rv38_s) is left out too, and so is rv42 (the names-hidden remedy round, rv42_s; its files live under rerun/rv42/).
    masked = [f for f in sorted(RR.glob("*/prompts/**/*.jsonl")) if ("_mask" in f.name or "knownmask" in f.name) and "fullmask" not in f.name
              and f.relative_to(RR).parts[0] not in ("rv26", "rv27", "rv28", "rv29", "rv30", "rv31", "rv32", "rv33", "rv36", "rv38", "rv42", "rv43", "rv46", "rv48")]
    done = set()
    idx_all, idx_elo = defaultdict(list), defaultdict(list)
    out = {}
    for f in masked:
        rows = [json.loads(l) for l in open(f)]
        if not rows or "league_id" not in rows[0]["metadata"] or rows[0]["metadata"].get("league_id") == 1:
            continue
        c = Counter()
        for r in rows:
            m = r["metadata"]
            lg, s = m["league_id"], m["season"]
            if lg not in done:
                done.add(lg)
                fx = mls.load_league(lg)
                feats = mls.build_features(fx)
                for x in fx:
                    text = mls.record(x, feats[x["id"]], True)["messages"][1]["content"]
                    idx_all[(lg, x["season"], tuple(TEAM_LINE.findall(text)))].append(x["id"])
                    idx_elo[(lg, x["season"], tuple(e for _, _, e in ELO.findall(text)))].append(x["id"])
            text = r["messages"][1]["content"]
            cands_all = idx_all.get((lg, s, tuple(TEAM_LINE.findall(text))), [])
            cands_elo = idx_elo.get((lg, s, tuple(e for _, _, e in ELO.findall(text))), [])
            c["rows"] += 1
            c["unique_all"] += len(cands_all) == 1
            c["own_fixture_all"] += m["fixture_id"] in cands_all
            c["unique_elo"] += len(cands_elo) == 1
        out[str(f.relative_to(RR))] = dict(c)
    return out


def main():
    res = {"naming": {}, "files": {}, "definitions": __doc__}
    per = {}
    res["per_file"] = {}
    for sy in ("19", "25"):
        clubs, mean_elo, per[sy], files, by_file = naming(sy)
        res["files"][sy] = {m: [x[0] for x in v] for m, v in files.items()}
        res["naming"][sy] = {"clubs": len(clubs), "all_files": summarise(per[sy])}
        res["per_file"][sy] = {f: dict(pct(c), model=m) for (m, f), c in sorted(by_file.items())}
        # sensitivity: the 70B's files without the one file with the most naming answers
        f70 = {f: c for (m, f), c in by_file.items() if m == "l70i"}
        top = max(f70, key=lambda f: f70[f]["naming"])
        rest = sum((c for f, c in f70.items() if f != top), Counter())
        res["naming"][sy]["l70i_without_top_file"] = dict(pct(rest), left_out=top)
    arms = [{a for (_, a) in per[sy]} for sy in ("19", "25")]
    # an arm is the same across seasons if its folder and run name match
    both = arms[0] & arms[1]
    for sy in ("19", "25"):
        res["naming"][sy]["same_arms"] = summarise(per[sy], both)
    res["same_arms"] = sorted(f"{a[0]}/{a[1]}" for a in both)
    for k in ("all_files", "same_arms"):
        small = lambda f: [res["naming"]["19"][k][m][f] for m in SMALL if m in res["naming"]["19"][k]]
        res[f"small_19_{k}"] = {f: [min(small(f)), max(small(f))]
                                for f in ("hit_pct", "any_hit_pct", "guess_home_pct", "guess_away_pct", "naming_pct")}
    ident = identification()
    tot = Counter()
    for f, c in ident.items():
        tot.update(c)
    res["identification"] = {"files": ident, "rows": tot["rows"], "unique_all_pct": 100 * tot["unique_all"] / tot["rows"],
                             "own_fixture_all_pct": 100 * tot["own_fixture_all"] / tot["rows"],
                             "unique_elo_pct_by_file": {f: 100 * c["unique_elo"] / c["rows"] for f, c in ident.items() if c["rows"]}}
    v = list(res["identification"]["unique_elo_pct_by_file"].values())
    res["identification"]["unique_elo_pct_range"] = [min(v), max(v)]
    res["identification"]["unique_elo_pct_all"] = 100 * tot["unique_elo"] / tot["rows"]
    (HERE / "hidden_names.json").write_text(json.dumps(res, indent=1, sort_keys=True))
    for sy in ("19", "25"):
        for k in ("all_files", "same_arms"):
            print(sy, k, json.dumps({m: {a: (round(b, 1) if isinstance(b, float) else b) for a, b in x.items()} for m, x in res["naming"][sy][k].items()}))
    print(json.dumps({k: v for k, v in res["identification"].items() if k != "files" and k != "unique_elo_pct_by_file"}))


if __name__ == "__main__":
    main()
