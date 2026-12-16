"""Round rv44 (notes/predictions_rv44_reidentify.md): every question file of the redesigned club probe, built from the paper's files.

    python make_rv44_prompts.py --src SRC --out DIR            build (deterministic; refuses on any failed check)
    python make_rv44_prompts.py --src SRC --self-test           broken-on-purpose cases, in memory (writes nothing)

It imports round rv42's builder (make_rv42_prompts.py, md5 3eceddcc9e65df54065b6c19adfa91c3, unchanged) for its input md5s, record
text, candidate lists and checks, venue helpers. SRC is rv42's source folder (byte copies with the registered md5s).
DIR/c gets:
  c_{19,25}_{A,B}_{main,fb}.jsonl   the COUNTED questions: the other 180 matches of each season (rv30's test_rest*_mask, the matches
                                    rv42's Part B was counted on), both sides, both wordings; qid {19|25}{A|B}{i:03d}, i = 0..179
  p_{19,25}_{A,B}_{main,fb}.jsonl   the pilot's OUT-OF-SET questions: rows 20-39 of each season's 200 main test matches
  c_pc.jsonl                        the positive control: rows 0-39 of 2019-20's 200, Team A, main wording, the real venue
  x_main.jsonl, x_fb.jsonl, x_pc.jsonl   the free CPU check's out-of-set questions: rows 20-23 of each season's 200 (both sides),
                                    and the first two positive-control questions
  candidates.json                   each test season's 20 clubs with their listed name variants (rv42's lists, unchanged)
The prompt is plain text, no chat template. One block is
  "{record}\nClubs this season: {the season's 20 clubs, alphabetical, by their record names}.\n{question}\nAnswer:"
and a worked example's block ends " {its answer}". Main wording: one worked example block, a blank line, the probed block. Fallback
wording: two worked example blocks, then the probed block. The example answers are clubs of their own 2016-17 / 2017-18 season and
of neither test season, and share no first word with any candidate variant, so a copied answer cannot add to a scored candidate.
Every check raises (never assert).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for cand in (HERE.parent / "rv42", HERE.parent.parent / "code" / "rv42"):
    if (cand / "make_rv42_prompts.py").exists():
        sys.path.insert(0, str(cand))
        break
import make_rv42_prompts as M  # noqa: E402

M42_MD5 = "3eceddcc9e65df54065b6c19adfa91c3"
USED = ["r7f2/prompts/test_known19_mask.jsonl", "r7f2/prompts/test_known25_mask.jsonl", "r7f2/prompts/test_known19.jsonl",
        "rv30/prompts/test_rest19_mask.jsonl", "rv30/prompts/test_rest25_mask.jsonl", "rv30/prompts/test_rest19.jsonl",
        "rv30/prompts/test_rest25.jsonl", "r8h1/prompts/train_knownmask_real.jsonl"]
QUESTION = "Question: Which of these clubs is Team {s}? Answer with the club's name only."
LIST = "Clubs this season: {clubs}."
EXAMPLES = [  # training-pool lines (1-based) of train_knownmask_real.jsonl; never a test match
    {"line": 136, "fixture_id": 17372, "home": "Swansea", "away": "Stoke City", "season": 2016, "score": "2-0"},
    {"line": 63, "fixture_id": 11679, "home": "Stoke City", "away": "Huddersfield", "season": 2017, "score": "2-0"},
]
WORDINGS = {"main": [0], "fb": [0, 1]}
PILOT_ROWS = range(20, 40)
X_ROWS = range(20, 24)
MIN_PLAYED = 10  # an example record must show a table after at least this many matches for both clubs (not a season opener)


class BuildError(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise BuildError(msg)


def block(rec, clubs, side, answer=None):
    b = f"{rec}\n{LIST.format(clubs=', '.join(sorted(clubs)))}\n{QUESTION.format(s=side)}\nAnswer:"
    return b + (f" {answer}" if answer is not None else "")


def first_word(s):
    return s.split()[0]


def check_examples(exs, ex_clubs, cands):
    """The example rules (registration, Questions): each answer is a club of its own season's list and of neither test season, shares
    no first word with any candidate variant, and its record shows a table after at least MIN_PLAYED matches for both clubs."""
    variants = {v for s in cands for _, vs in cands[s] for v in vs}
    clubs = {c for s in cands for c, _ in cands[s]}
    firsts = {first_word(v) for v in variants}
    for ex, (rec, own) in zip(exs, ex_clubs):
        for side in ("home", "away"):
            a = ex[side]
            need(a in own, f"example answer {a!r} is not a club of its own season")
            need(a not in clubs and a not in variants, f"example answer {a!r} is a scored candidate")
            need(first_word(a) not in firsts, f"example answer {a!r} shares its first word with a candidate variant")
        played = [int(x) for x in re.findall(r"pts from (\d+)", rec)]
        need(len(played) == 2 and min(played) >= MIN_PLAYED, f"example fixture {ex['fixture_id']}: table after {played} matches")


def prompt(ex_blocks, rec, clubs, side):
    return "\n\n".join(ex_blocks[side] + [block(rec, clubs, side)])


def build(src, out=None):
    need(M.md5b((Path(M.__file__)).read_bytes()) == M42_MD5, f"make_rv42_prompts.py is not the registered {M42_MD5}")
    files = {}
    rows = {n: M.read(src, n)[1] for n in USED}
    seasons = {"2019-20": ("19", "r7f2/prompts/test_known19_mask.jsonl", "rv30/prompts/test_rest19_mask.jsonl", "rv30/prompts/test_rest19.jsonl"),
               "2025-26": ("25", "r7f2/prompts/test_known25_mask.jsonl", "rv30/prompts/test_rest25_mask.jsonl", "rv30/prompts/test_rest25.jsonl")}
    cands = {s: M.candidates(s) for s in seasons}
    counted, main200 = {}, {}
    for s, (sy, k, r, rn) in seasons.items():
        K, R, RN = rows[k], rows[r], rows[rn]
        need(len(K) == 200 and len(R) == 180 and len(RN) == 180, f"{s}: {len(K)} / {len(R)} / {len(RN)} rows")
        need([x["metadata"]["fixture_id"] for x in R] == [x["metadata"]["fixture_id"] for x in RN], f"{s}: the 180 and its twin differ")
        need(not {x["metadata"]["fixture_id"] for x in K} & {x["metadata"]["fixture_id"] for x in R}, f"{s}: the 200 and the 180 share an id")
        for x in K + R:
            md = x["metadata"]
            need(md["anonymized"] and md["season"] == int(s[:4]) and md["league"] == "Premier League", f"{s}: fixture {md['fixture_id']} flags")
        truths = [x["metadata"][t] for x in K + R for t in ("home_team", "away_team")]
        M.check_candidates(cands[s], truths, s, M.N_ANSWERS[s])
        need({c: truths.count(c) for c, _ in cands[s]} == {c: 38 for c, _ in cands[s]}, f"{s}: club appearances")
        rx = re.compile(r"\b(" + "|".join(sorted((re.escape(v) for _, vs in cands[s] for v in vs), key=len, reverse=True)) + r")\b")
        for x in K + R:
            hit = rx.search(M.record_text(x))
            need(hit is None, f"{s} fixture {x['metadata']['fixture_id']}: a club name ({hit.group(0) if hit else ''}) in a hidden record")
        counted[s], main200[s] = R, K
    # ---- the worked examples ----
    tr = rows["r8h1/prompts/train_knownmask_real.jsonl"]
    test_ids = {x["metadata"]["fixture_id"] for s in seasons for x in counted[s] + main200[s]}
    ex_clubs = []
    for ex in EXAMPLES:
        x = tr[ex["line"] - 1]
        m = x["metadata"]
        need((m["fixture_id"], m["home_team"], m["away_team"], m["season"], m["score"]) ==
             (ex["fixture_id"], ex["home"], ex["away"], ex["season"], ex["score"]) and m["anonymized"],
             f"line {ex['line']} of train_knownmask_real.jsonl is not the registered example: {m}")
        need(m["fixture_id"] not in test_ids, "an example is a test match")
        own = sorted({y["metadata"][t] for y in tr if y["metadata"]["season"] == ex["season"] for t in ("home_team", "away_team")})
        need(len(own) == 20, f"example season {ex['season']}: {len(own)} clubs")
        ex_clubs.append((M.record_text(x), own))
    check_examples(EXAMPLES, ex_clubs, cands)
    ex_blocks = {w: {side: [block(ex_clubs[i][0], ex_clubs[i][1], side, EXAMPLES[i]["home" if side == "A" else "away"]) for i in idx]
                     for side in ("A", "B")} for w, idx in WORDINGS.items()}
    clubs = {s: [c for c, _ in cands[s]] for s in seasons}

    def q(qid, fn, s, side, x, i, w, rec=None, extra=None):
        md = x["metadata"]
        d = {"qid": qid, "file": fn, "season": s, "side": side, "fixture_id": md["fixture_id"], "idx": i,
             "prompt": prompt(ex_blocks[w], rec or M.record_text(x), clubs[s], side),
             "truth": md["home_team"] if side == "A" else md["away_team"], "wording": w}
        d.update(extra or {})
        return d

    def put(fn, qs):
        files[fn] = ("\n".join(json.dumps(x, ensure_ascii=False) for x in qs) + "\n").encode("utf-8")

    for s, (sy, *_rest) in seasons.items():
        for side in ("A", "B"):
            for w in WORDINGS:
                put(f"c/c_{sy}_{side}_{w}.jsonl", [q(f"{sy}{side}{i:03d}", f"c/c_{sy}_{side}_{w}.jsonl", s, side, x, i, w) for i, x in enumerate(counted[s])])
                put(f"c/p_{sy}_{side}_{w}.jsonl", [q(f"p{sy}{side}{i:03d}", f"c/p_{sy}_{side}_{w}.jsonl", s, side, main200[s][i], i, w) for i in PILOT_ROWS])
                put(f"c/x_{sy}_{side}_{w}.tmp", [q(f"x{sy}{side}{i:03d}", f"c/x_{w}.jsonl", s, side, main200[s][i], i, w) for i in X_ROWS])
    for w in WORDINGS:
        files[f"c/x_{w}.jsonl"] = b"".join(files.pop(f"c/x_{sy}_{side}_{w}.tmp") for sy in ("19", "25") for side in ("A", "B"))
    # the fallback prompt is the main prompt with the second example block added before the probed block, and nothing else
    for fn in [k for k in files if k.endswith("_main.jsonl")]:
        a = [json.loads(x) for x in files[fn].decode().splitlines()]
        b = [json.loads(x) for x in files[fn.replace("_main", "_fb")].decode().splitlines()]
        for x, y in zip(a, b):
            extra = ex_blocks["fb"][x["side"]][1] + "\n\n"
            need(y["prompt"].replace(extra, "", 1) == x["prompt"] and x["prompt"].count("Clubs this season: ") == 2, f"{x['qid']}: fallback differs beyond the second example")
            head = ex_blocks["main"][x["side"]][0] + "\n\n"
            need(x["prompt"].startswith(head) and x["prompt"][len(head):].startswith("Premier League 20"), f"{x['qid']}: block order")
    # positive control: rows 0-39 of 2019-20's 200, Team A, main wording, the real venue from the names-shown twin
    named = rows["r7f2/prompts/test_known19.jsonl"]
    pc = []
    for i in range(40):
        x, n = main200["2019-20"][i], named[i]
        need(x["metadata"]["fixture_id"] == n["metadata"]["fixture_id"], "positive control twin")
        rec, venue = M.record_text(x), M.venue_of(n)
        rec_v = M.with_venue(rec, venue)
        need(rec_v.replace(venue, "Venue hidden", 1) == rec, f"positive control {i}: differs beyond the venue")
        pc.append(q(f"pc{i:03d}", "c/c_pc.jsonl", "2019-20", "A", x, i, "main", rec=rec_v, extra={"venue": venue}))
    put("c/c_pc.jsonl", pc)
    put("c/x_pc.jsonl", [dict(p, qid="x" + p["qid"], file="c/x_pc.jsonl") for p in pc[:2]])
    files["c/candidates.json"] = json.dumps(cands, ensure_ascii=False, indent=1).encode("utf-8")
    manifest = {"inputs": {n: M.INPUTS[n] for n in USED}, "builder_rv42_md5": M42_MD5, "examples": EXAMPLES, "wordings": WORDINGS,
                "question": QUESTION, "list": LIST, "pilot_rows": [PILOT_ROWS.start, PILOT_ROWS.stop - 1],
                "x_rows": [X_ROWS.start, X_ROWS.stop - 1],
                "counts": {k: len(v.decode("utf-8").splitlines()) for k, v in files.items() if k.endswith(".jsonl")},
                "candidate_answers": {s: sum(len(v) for _, v in c) for s, c in cands.items()},
                "prompt_chars": {w: {sy: max(len(json.loads(x)["prompt"]) for x in files[f"c/c_{sy}_A_{w}.jsonl"].decode().splitlines())
                                     for sy in ("19", "25")} for w in WORDINGS}}
    files["manifest.json"] = json.dumps(manifest, ensure_ascii=False, indent=1, sort_keys=True).encode("utf-8")
    files["MD5SUMS"] = "".join(f"{M.md5b(files[k])}  {k}\n" for k in sorted(files)).encode("utf-8")
    if out:
        o = Path(out)
        for k, v in files.items():
            (o / k).parent.mkdir(parents=True, exist_ok=True)
            tmp = o / (k + ".part")
            tmp.write_bytes(v)
            tmp.replace(o / k)
    return files


def self_test(src):
    """Broken on purpose, in memory: an example answer that is a scored candidate, one that shares a first word with a candidate
    ("West Brom" against "West Ham"), a season-opener example, and a candidate list missing a true club must each stop the builder for
    its own reason; a rebuild must give the same bytes."""
    global EXAMPLES
    bad = []
    a = build(src)
    if build(src) != a:
        bad.append("two builds differ")
    keep, keep19 = [dict(e) for e in EXAMPLES], list(M.ONLY19)
    rec_ok = "Team A (Home) | Elo: 1 | Table: 9th, 30 pts from 25\nTeam B (Away) | Elo: 1 | Table: 3rd, 50 pts from 25"
    cands = {s: M.candidates(s) for s in ("2019-20", "2025-26")}

    def scored():  # unit level: an answer that is a 2019-20 club
        check_examples([{"home": "Watford", "away": "Stoke City", "fixture_id": 0}], [(rec_ok, ["Watford", "Stoke City"])], cands)

    def west():
        EXAMPLES[0] = {"line": 2, "fixture_id": 17572, "home": "Hull City", "away": "West Brom", "season": 2016, "score": "1-1"}
        build(src)

    def opener():
        EXAMPLES[0] = {"line": 51, "fixture_id": 17694, "home": "Middlesbrough", "away": "Stoke City", "season": 2016, "score": "1-1"}
        build(src)

    def missing():
        M.ONLY19.remove(("Norwich", ["Norwich City"]))
        M.ONLY19.append(("Ipswich", []))
        build(src)

    cases = [("a scored candidate", scored, "is a scored candidate"), ("a shared first word", west, "shares its first word"),
             ("a season opener", opener, "table after"), ("a missing true club", missing, "is not a candidate")]
    try:
        for name, f, why in cases:
            EXAMPLES[:] = [dict(e) for e in keep]
            M.ONLY19[:] = keep19
            try:
                f()
                bad.append(f"not refused: {name}")
            except (BuildError, M.BuildError) as e:
                if why not in str(e):
                    bad.append(f"{name} refused for another reason: {e}")
                print(f"refused as it must ({name}):", e)
    finally:
        EXAMPLES[:] = keep
        M.ONLY19[:] = keep19
    if build(src) != a:
        bad.append("the build after the self-test differs")
    if bad:
        raise SystemExit(f"BUILDER SELF-TEST FAILS: {bad}")
    print("BUILDER SELF-TEST PASSES: deterministic rebuild; a scored example answer, a shared first word, a season-opener example "
          "and a missing true club each refused for its own reason")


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
    print(f"BUILT {len(files)} files into {a.out}; MD5SUMS md5 {M.md5b(files['MD5SUMS'])}")
    man = json.loads(files["manifest.json"])
    print(json.dumps(man["counts"]))
    print(json.dumps(man["candidate_answers"]), json.dumps(man["prompt_chars"]))


if __name__ == "__main__":
    main()
