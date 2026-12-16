"""Round rv42 (notes/predictions_rv42_names_hidden.md): every question file of Parts B and C, built from the paper's own files.

    python make_rv42_prompts.py --src SRC --out DIR            build (deterministic; refuses on any failed check)
    python make_rv42_prompts.py --src SRC --self-test           the builder's broken-on-purpose cases, in memory (writes nothing)

SRC holds the inputs under the names below (the laptop's rerun/ tree or the cluster's copies); each must have its registered md5.
DIR gets:
  b/   Part B: the four names-hidden test files and the three training/eval files, copied byte for byte (the job reads only these),
       and cpu_b.jsonl, the two OUT-OF-SET rows of the free CPU check (names-hidden training-pool records, never a test match).
  c/   Part C: c_{19,25}_{A,B}_{main,fb}.jsonl (8 files of 380 questions, each season's 200 main test matches then the other 180, in
       the forecasters' order), c_pc.jsonl (the positive control: the first 40 matches of 2019-20, Team A, main wording, real venue),
       x_main.jsonl, x_fb.jsonl, x_pc.jsonl (the CPU check's out-of-set questions: two training-pool records of 2016-17 and 2017-18),
       and candidates.json (each season's 20 clubs, each with its listed name variants, the record's own name first).
  manifest.json and MD5SUMS (md5sum format, paths relative to DIR).
A question row: {qid, file, season, side, fixture_id, idx, prompt, truth, wording}. The prompt is plain text, no chat template:
  "{example record}\n{question}\nAnswer: {example answer}\n\n{record}\n{question}\nAnswer:"
where a record is the names-hidden user message without its last line ("Predict result, score, and reasoning.") and trailing blank
lines, and the worked example is line 2 (fixture 17572, Hull City v West Brom, 2016-17) of train_knownmask_real.jsonl. Team A is the
record's home club, Team B its away club. Every check raises (never assert).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

INPUTS = {  # name in SRC -> registered md5
    "r7f2/prompts/test_known19_mask.jsonl": "4317ce7564f3ad014c98313fe2b69aa2",
    "r7f2/prompts/test_known25_mask.jsonl": "fb7b9eb37418410200abb45b9055d515",
    "r7f2/prompts/test_known19.jsonl": "fd98aaef49405567d72b100cc66b5850",
    "r7f2/prompts/test_known25.jsonl": "9ead1546b3b24df86bcde74bfef5d47e",
    "rv30/prompts/test_rest19_mask.jsonl": "dbaf9922d6c0711fe10bde4d57972438",
    "rv30/prompts/test_rest25_mask.jsonl": "19d0d5f1ea7cb3fcdce0c1d0defe873a",
    "rv30/prompts/test_rest19.jsonl": "78c57799baadb5593b4deed64ed3e60d",
    "rv30/prompts/test_rest25.jsonl": "c8f4c50717e6ee35ad8508eeacbcc140",
    "r8h1/prompts/train_knownmask_real.jsonl": "447488fbd843b2a2168910a8429c0c11",
    "r7f2/prompts/train_known_real.jsonl": "fc128c5138c6fd294da70f90d5248e24",
    "r7f2/prompts/eval_small.jsonl": "9e793e8c95bd96fc3eba245efb893cfb",
}
LAST_LINE = "Predict result, score, and reasoning."
QUESTION = {"main": "Question: Which Premier League club is Team {s}? Answer with the club's name only.",
            "fb": "Question: Name the club shown as Team {s} in these statistics."}
EXAMPLE = {"line": 2, "fixture_id": 17572, "home": "Hull City", "away": "West Brom", "season": 2016, "score": "1-1"}
EX_ANSWER = {"A": "Hull City", "B": "West Brom"}
BOTH = [("Arsenal", ["Arsenal FC"]), ("Aston Villa", ["Villa"]), ("Bournemouth", ["AFC Bournemouth"]),
        ("Brighton", ["Brighton & Hove Albion", "Brighton and Hove Albion"]), ("Burnley", ["Burnley FC"]), ("Chelsea", ["Chelsea FC"]),
        ("Crystal Palace", ["Palace"]), ("Everton", ["Everton FC"]), ("Liverpool", ["Liverpool FC"]),
        ("Manchester City", ["Man City"]), ("Manchester United", ["Man United", "Man Utd", "Manchester Utd"]),
        ("Newcastle", ["Newcastle United"]), ("Tottenham", ["Tottenham Hotspur", "Spurs"]), ("West Ham", ["West Ham United"]),
        ("Wolves", ["Wolverhampton Wanderers", "Wolverhampton"])]
ONLY19 = [("Leicester", ["Leicester City"]), ("Norwich", ["Norwich City"]), ("Sheffield Utd", ["Sheffield United"]),
          ("Southampton", ["Saints"]), ("Watford", ["Watford FC"])]
ONLY25 = [("Brentford", ["Brentford FC"]), ("Fulham", ["Fulham FC"]), ("Leeds", ["Leeds United"]),
          ("Nottingham Forest", ["Nott'm Forest", "Nottm Forest", "Forest"]), ("Sunderland", ["Sunderland AFC"])]
# the CPU check's out-of-set seasons (training pool only; never scored on a GPU)
EXTRA = {"Hull City": ["Hull"], "Middlesbrough": ["Boro"], "Stoke City": ["Stoke"], "Swansea": ["Swansea City"],
         "West Brom": ["West Bromwich Albion"], "Huddersfield": ["Huddersfield Town"]}
N_ANSWERS = {"2019-20": 45, "2025-26": 47}  # candidate answers (variants) per season, with the review's two added variants


class BuildError(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise BuildError(msg)


def md5b(b):
    return hashlib.md5(b).hexdigest()


def read(src, name):
    p = Path(src) / name
    b = p.read_bytes()
    need(md5b(b) == INPUTS[name], f"{name}: md5 {md5b(b)} is not the registered {INPUTS[name]}")
    return b, [json.loads(x) for x in b.decode("utf-8").splitlines() if x.strip()]


def record_text(row):
    u = row["messages"][1]["content"]
    lines = u.split("\n")
    need(lines[-1] == LAST_LINE, f"fixture {row['metadata']['fixture_id']}: the user message does not end with {LAST_LINE!r}")
    return "\n".join(lines[:-1]).rstrip("\n")


def candidates(season):
    base = BOTH + (ONLY19 if season == "2019-20" else ONLY25 if season == "2025-26" else [])
    return [[c, [c] + v] for c, v in base]


def extra_candidates(clubs):
    """Out-of-set seasons: the season's 20 clubs, each with the listed variants where the test lists or EXTRA have them."""
    known = {c: v for c, v in BOTH + ONLY19 + ONLY25}
    out = []
    for c in sorted(clubs):
        v = known.get(c, EXTRA.get(c))
        need(v is not None, f"no variant list for out-of-set club {c}")
        out.append([c, [c] + v])
    return out


def check_candidates(cands, truths, label, n_answers=None):
    need(len(cands) == 20, f"{label}: {len(cands)} clubs, not 20")
    seen = {}
    for club, vs in cands:
        need(vs[0] == club, f"{label}: {club}'s first variant is not its record name")
        for v in vs:
            need(v not in seen, f"{label}: variant {v!r} belongs to {seen.get(v)} and {club}")
            seen[v] = club
    names = {c for c, _ in cands}
    for t in truths:
        need(t in names, f"{label}: true club {t!r} is not a candidate")
    if n_answers is not None:
        need(len(seen) == n_answers, f"{label}: {len(seen)} candidate answers, not {n_answers}")


def prompt(ex_rec, rec, side, wording):
    q = QUESTION[wording].format(s=side)
    return f"{ex_rec}\n{q}\nAnswer: {EX_ANSWER[side]}\n\n{rec}\n{q}\nAnswer:"


def venue_of(named_row):
    head = named_row["messages"][1]["content"].split("\n", 1)[0]
    parts = head.split(" | ")
    need(len(parts) == 4 and parts[0].startswith("Premier League"), f"unexpected names-shown header {head!r}")
    return parts[3]


def with_venue(rec, venue):
    head, rest = rec.split("\n", 1)
    need(head.endswith(" | Venue hidden") and head.count("Venue hidden") == 1, f"unexpected names-hidden header {head!r}")
    return head[: -len("Venue hidden")] + venue + "\n" + rest


def build(src, out=None):
    """Returns {relative path: bytes}; writes them under out if given."""
    files, manifest = {}, {"inputs": INPUTS, "example": EXAMPLE, "questions": QUESTION, "last_line": LAST_LINE}
    raw = {n: read(src, n) for n in INPUTS}
    rows = {n: r for n, (_, r) in raw.items()}
    # ---- the four hidden test files against their names-shown twins ----
    pairs = [("2019-20", "r7f2/prompts/test_known19_mask.jsonl", "r7f2/prompts/test_known19.jsonl", "rv30/prompts/test_rest19_mask.jsonl",
              "rv30/prompts/test_rest19.jsonl"),
             ("2025-26", "r7f2/prompts/test_known25_mask.jsonl", "r7f2/prompts/test_known25.jsonl", "rv30/prompts/test_rest25_mask.jsonl",
              "rv30/prompts/test_rest25.jsonl")]
    season_rows, season_named = {}, {}
    for season, hk, nk, hr, nr in pairs:
        for h, n, size in ((hk, nk, 200), (hr, nr, 180)):
            H, N = rows[h], rows[n]
            need(len(H) == size and len(N) == size, f"{h}: {len(H)} rows (twin {len(N)}), not {size}")
            need([x["metadata"]["fixture_id"] for x in H] == [x["metadata"]["fixture_id"] for x in N], f"{h}: ids or order differ from {n}")
            need(all(x["metadata"]["anonymized"] for x in H) and not any(x["metadata"]["anonymized"] for x in N), f"{h}/{n}: anonymized flags")
        ids_k = {x["metadata"]["fixture_id"] for x in rows[hk]}
        ids_r = {x["metadata"]["fixture_id"] for x in rows[hr]}
        need(not ids_k & ids_r, f"{season}: the 200 and the 180 share an id")
        season_rows[season] = rows[hk] + rows[hr]
        season_named[season] = rows[nk] + rows[nr]
        for x in season_rows[season]:
            need(x["metadata"]["season"] == int(season[:4]) and x["metadata"]["league"] == "Premier League", f"{season}: wrong season/league")
    # ---- the worked example ----
    tr = rows["r8h1/prompts/train_knownmask_real.jsonl"]
    ex = tr[EXAMPLE["line"] - 1]
    m = ex["metadata"]
    need((m["fixture_id"], m["home_team"], m["away_team"], m["season"], m["score"]) ==
         (EXAMPLE["fixture_id"], EXAMPLE["home"], EXAMPLE["away"], EXAMPLE["season"], EXAMPLE["score"]) and m["anonymized"],
         f"line {EXAMPLE['line']} of train_knownmask_real.jsonl is not the registered worked example: {m}")
    for i, x in enumerate(tr[: EXAMPLE["line"] - 1]):
        y = x["metadata"]
        need(any(c in {k for k, _ in candidates("2019-20") + candidates("2025-26")} for c in (y["home_team"], y["away_team"])),
             f"line {i + 1} has both clubs outside both test seasons; the example must be the first such line")
    ex_rec = record_text(ex)
    for season in ("2019-20", "2025-26"):
        names = {c for c, _ in candidates(season)}
        need(EXAMPLE["home"] not in names and EXAMPLE["away"] not in names, f"an example club is a {season} candidate")
    # ---- candidates, truths, and no club name in any hidden record ----
    cand_out = {}
    for season in ("2019-20", "2025-26"):
        cands = candidates(season)
        truths = [x["metadata"][k] for x in season_rows[season] for k in ("home_team", "away_team")]
        check_candidates(cands, truths, season, N_ANSWERS[season])
        need(sorted({t for t in truths}) == sorted(c for c, _ in cands), f"{season}: the record clubs are not exactly the 20 candidates")
        cnt = {c: truths.count(c) for c, _ in cands}
        need(set(cnt.values()) == {38}, f"{season}: club appearances {cnt}")
        rx = re.compile(r"\b(" + "|".join(sorted((re.escape(v) for _, vs in cands for v in vs), key=len, reverse=True)) + r")\b")
        for x in season_rows[season]:
            hit = rx.search(record_text(x))
            need(hit is None, f"{season} fixture {x['metadata']['fixture_id']}: a club name ({hit.group(0) if hit else ''}) in a hidden record")
        cand_out[season] = cands
    # ---- Part C questions ----
    sy = {"2019-20": "19", "2025-26": "25"}
    for season in ("2019-20", "2025-26"):
        for side in ("A", "B"):
            for wording in ("main", "fb"):
                fn = f"c/c_{sy[season]}_{side}_{wording}.jsonl"
                lines = []
                for i, x in enumerate(season_rows[season]):
                    md = x["metadata"]
                    q = {"qid": f"{sy[season]}{side}{i:03d}", "file": fn, "season": season, "side": side, "fixture_id": md["fixture_id"],
                         "idx": i, "prompt": prompt(ex_rec, record_text(x), side, wording),
                         "truth": md["home_team"] if side == "A" else md["away_team"], "wording": wording}
                    lines.append(json.dumps(q, ensure_ascii=False))
                need(len(lines) == 380, f"{fn}: {len(lines)} questions")
                files[fn] = ("\n".join(lines) + "\n").encode("utf-8")
    # fallback files differ from the main ones only in the question lines
    for season in ("19", "25"):
        for side in ("A", "B"):
            a = [json.loads(x) for x in files[f"c/c_{season}_{side}_main.jsonl"].decode().splitlines()]
            b = [json.loads(x) for x in files[f"c/c_{season}_{side}_fb.jsonl"].decode().splitlines()]
            qa, qb = QUESTION["main"].format(s=side), QUESTION["fb"].format(s=side)
            for x, y in zip(a, b):
                need(x["prompt"].replace(qa, qb) == y["prompt"] and x["prompt"].count(qa) == 2, f"{x['qid']}: fallback differs beyond the question")
    # positive control: first 40 of 2019-20, Team A, main wording, the real venue from the names-shown twin
    pc = []
    for i in range(40):
        x, n = season_rows["2019-20"][i], season_named["2019-20"][i]
        need(x["metadata"]["fixture_id"] == n["metadata"]["fixture_id"], "positive control twin")
        rec, venue = record_text(x), venue_of(n)
        rec_v = with_venue(rec, venue)
        need(rec_v.replace(venue, "Venue hidden", 1) == rec, f"positive control {i}: differs beyond the venue")
        q = {"qid": f"pc{i:03d}", "file": "c/c_pc.jsonl", "season": "2019-20", "side": "A", "fixture_id": x["metadata"]["fixture_id"], "idx": i,
             "prompt": prompt(ex_rec, rec_v, "A", "main"), "truth": x["metadata"]["home_team"], "wording": "main", "venue": venue}
        pc.append(json.dumps(q, ensure_ascii=False))
    files["c/c_pc.jsonl"] = ("\n".join(pc) + "\n").encode("utf-8")
    # ---- the CPU check's out-of-set rows: training pool, never a test match ----
    named_tr = {x["metadata"]["fixture_id"]: x for x in rows["r7f2/prompts/train_known_real.jsonl"]}
    picks = []
    for s in (2016, 2017):
        for i, x in enumerate(tr):
            md = x["metadata"]
            if md["season"] == s and i != EXAMPLE["line"] - 1 and not {md["home_team"], md["away_team"]} & {EXAMPLE["home"], EXAMPLE["away"]}:
                picks.append((i, x))
                break
    need(len(picks) == 2, "out-of-set rows")
    test_ids = {x["metadata"]["fixture_id"] for s in season_rows.values() for x in s}
    xs = {"main": [], "fb": [], "pc": []}
    cpu_b = []
    for i, x in picks:
        md = x["metadata"]
        need(md["fixture_id"] not in test_ids, "an out-of-set row is a test match")
        season = f"{md['season']}-{str(md['season'] + 1)[2:]}"
        clubs = sorted({y["metadata"][k] for y in tr if y["metadata"]["season"] == md["season"] for k in ("home_team", "away_team")})
        cands = extra_candidates(clubs)
        check_candidates(cands, [md["home_team"], md["away_team"]], season)
        cand_out[season] = cands
        rec = record_text(x)
        for side in ("A", "B"):
            for wording in ("main", "fb"):
                xs[wording].append({"qid": f"x{md['season']}{side}", "file": f"c/x_{wording}.jsonl", "season": season, "side": side,
                                    "fixture_id": md["fixture_id"], "idx": i, "prompt": prompt(ex_rec, rec, side, wording),
                                    "truth": md["home_team"] if side == "A" else md["away_team"], "wording": wording})
        venue = venue_of(named_tr[md["fixture_id"]])
        xs["pc"].append({"qid": f"xpc{md['season']}", "file": "c/x_pc.jsonl", "season": season, "side": "A", "fixture_id": md["fixture_id"],
                         "idx": i, "prompt": prompt(ex_rec, with_venue(rec, venue), "A", "main"), "truth": md["home_team"],
                         "wording": "main", "venue": venue})
        cpu_b.append({"messages": x["messages"][:2], "metadata": md, "source_line": i + 1})
    for k, v in xs.items():
        files[f"c/x_{k}.jsonl"] = ("\n".join(json.dumps(q, ensure_ascii=False) for q in v) + "\n").encode("utf-8")
    files["b/cpu_b.jsonl"] = ("\n".join(json.dumps(r, ensure_ascii=False) for r in cpu_b) + "\n").encode("utf-8")
    files["c/candidates.json"] = json.dumps(cand_out, ensure_ascii=False, indent=1).encode("utf-8")
    # ---- Part B's files, byte for byte ----
    for n in ("r7f2/prompts/test_known19_mask.jsonl", "r7f2/prompts/test_known25_mask.jsonl", "rv30/prompts/test_rest19_mask.jsonl",
              "rv30/prompts/test_rest25_mask.jsonl", "r8h1/prompts/train_knownmask_real.jsonl", "r7f2/prompts/train_known_real.jsonl",
              "r7f2/prompts/eval_small.jsonl"):
        files["b/" + Path(n).name] = raw[n][0]
    manifest["counts"] = {k: len(v.decode("utf-8").splitlines()) for k, v in files.items() if k.endswith(".jsonl")}
    manifest["candidate_answers"] = {s: sum(len(v) for _, v in c) for s, c in cand_out.items()}
    manifest["out_of_set_rows"] = [{"line": i + 1, "fixture_id": x["metadata"]["fixture_id"], "season": x["metadata"]["season"]} for i, x in picks]
    files["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True).encode("utf-8")
    files["MD5SUMS"] = "".join(f"{md5b(files[k])}  {k}\n" for k in sorted(files)).encode("utf-8")
    if out:
        o = Path(out)
        for k, v in files.items():
            (o / k).parent.mkdir(parents=True, exist_ok=True)
            tmp = o / (k + ".part")
            tmp.write_bytes(v)
            tmp.replace(o / k)
    return files


def self_test(src):
    """Broken on purpose, in memory: a candidate list missing a true club, and a variant given to two clubs, must each stop the builder;
    a rebuild must give the same bytes."""
    global BOTH, ONLY19
    bad = []
    a = build(src)
    if build(src) != a:
        bad.append("two builds differ")
    keep_b, keep_19 = list(BOTH), list(ONLY19)
    try:
        ONLY19 = [x for x in keep_19 if x[0] != "Norwich"] + [("Ipswich", [])]
        try:
            build(src)
            bad.append("a list missing a true club (Norwich) was not refused")
        except BuildError as e:
            print("refused as it must (missing true club):", e)
        ONLY19 = keep_19
        BOTH = [(c, v + (["Spurs"] if c == "Chelsea" else [])) for c, v in keep_b]
        try:
            build(src)
            bad.append("a variant given to two clubs (Spurs) was not refused")
        except BuildError as e:
            print("refused as it must (shared variant):", e)
    finally:
        BOTH, ONLY19 = keep_b, keep_19
    if bad:
        raise SystemExit(f"BUILDER SELF-TEST FAILS: {bad}")
    print("BUILDER SELF-TEST PASSES: deterministic rebuild; a missing true club and a shared variant each refused")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        self_test(a.src)
        return
    if not a.out:
        ap.error("--out is required to build")
    o = Path(a.out)
    if o.exists() and any(o.iterdir()):
        raise SystemExit(f"{o} is not empty; the builder never overwrites (compare a rebuild with --out to a new folder)")
    files = build(a.src, a.out)
    print(f"BUILT {len(files)} files into {a.out}; MD5SUMS md5 {md5b(files['MD5SUMS'])}")
    print(json.dumps(json.loads(files["manifest.json"])["counts"]))
    print(json.dumps(json.loads(files["manifest.json"])["candidate_answers"]))


if __name__ == "__main__":
    main()
