"""Round rv39's reader (notes/predictions_rv39_pit_remedy.md): the gates, the technical checks, the two kinds of batch check, the leak
flag, the answer-distribution table, the labels of every way the round can end, and the calibration on the paper's own answer files.

Modes (each prints its numbers; exit 0 = pass, 1 = integrity failure, 3 = technical failure, 4 = G1's format gate failed):
  present   --file F --prompts P               a complete answer file: a JSON list in P's order, every raw_output a string, n_new an int
  tech      --dir D --tag T --check-json J --grid-batch N --files f.. --data DATA --out O
                                               a probe job's technical checks: every greedy and grid file complete (one row per question
                                               of its prompts file, the same questions); T1 36 finite log-probabilities per grid; T2
                                               median grid mass >= 0.10 per file; T3 >= 95% of greedy answers parse as a score; T4 each
                                               grid's sidecar (D/T__prefix_<file>.json, written by the probe with the grid) records 0
                                               prefix mismatches, the job's grid mode N (36 padded, 1 one row at a time) and the file's
                                               rows, so a re-run reads the first run's numbers (revision 4, third review M4); T5 and T6
                                               from J
  repro     --file F --ref R --out O           the reproduction: the same raw output, character for character, on 8 of 8
  determinism --answers A B C --out O          G1's three identical answer processes: equal raw outputs and token counts (reported,
                                               never a stop; revision 4, third review M1/M2)
  task      --stage S --answers f.. (--prompts P | --prompts-dir DATA) --runs RUN --out O
                                               one task's integrity and behaviour checks and its answer-distribution rows
  g0        --probe-dir D --checks-dir C --data DATA --analysis A --out O
                                               gate G0 (G0-a, G0-b i-iii, G0-c), the leak flag, every reported number, and the label
  g3        --probe-dir D --checks-dir C --data DATA --out O     batch 3's probe gate
  label     --state S.json                     the registered label of a way the round ends (How the paper counts this test)
  calibrate --restore R --prompts-root P --out O   every check on the paper's 806 restored one-start answer files
  known     --analysis A --repo-root ROOT --out O  the G0 reader's known-answer tests on the stored probes (dry run item 11)
Answers are read by the study's parser (src/parsing.py, --parser) after each is cut at its first "<|end|>" (and with the paper's two
clean-ups: "**" removed, "\\_" read as "_").
"""
from __future__ import annotations

import argparse
import json
import math
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

SCORE = re.compile(r"(\d+)\s*-\s*(\d+)")
GRID = [(h, a) for h in range(6) for a in range(6)]
END = "<|end|>"
RES = ("home_win", "draw", "away_win")
PARSE = None


def load_parser(path):
    global PARSE
    sys.path.insert(0, str(Path(path).resolve()))
    from parsing import parse_output
    PARSE = lambda s: parse_output(s.replace("**", "").replace("\\_", "_"))


def rows_of(p):
    return [json.loads(l) for l in open(p, encoding="utf-8")]


def cut(text):
    return text.split(END)[0]


def result(h, a):
    return "home_win" if h > a else "away_win" if a > h else "draw"


# ------------------------------------------------------------------------------------------------------------------------------
# answers
# ------------------------------------------------------------------------------------------------------------------------------
def present(f, prompts, need_n_new=True):
    try:
        d = json.load(open(f))
    except Exception as e:
        return False, f"does not load ({e})"
    ids = [r["metadata"]["fixture_id"] for r in rows_of(prompts)]
    if not isinstance(d, list) or len(d) != len(ids):
        return False, f"{len(d) if isinstance(d, list) else 'no list'} answers, want {len(ids)}"
    if [r.get("fixture_id") for r in d] != ids:
        return False, "answers out of the test file's sample order"
    if not all(isinstance(r.get("raw_output"), str) for r in d):
        return False, "a raw_output is not a string"
    if need_n_new and not all(isinstance(r.get("n_new"), int) for r in d):
        return False, "an answer has no n_new"
    return True, f"{len(d)} answers in order"


def answer_rows(f, prompts):
    meta = {r["metadata"]["fixture_id"]: r["metadata"] for r in rows_of(prompts)}
    out = []
    for r in json.load(open(f)):
        m = meta[r["fixture_id"]]
        raw = cut(r["raw_output"])
        p = PARSE(raw)
        gh, ga = (int(x) for x in m["score"].split("-"))
        reason = next((ln[len("Reasoning:"):] for ln in raw.split("\n") if ln.strip().startswith("Reasoning:")), "")
        higher = m["home_team"] if m.get("elo_h", 0) + 60 >= m.get("elo_a", 0) else m["away_team"]
        out.append({"match": r["fixture_id"], "y": m["result"], "gt": (gh, ga), "t": p.text_label.value if p.text_label else None,
                    "s": p.score_label.value if p.score_label else None,
                    "g": (p.home_goals, p.away_goals) if p.home_goals is not None else None, "n_new": r.get("n_new"),
                    "club": m["home_team"] in reason or m["away_team"] in reason,
                    "higher": reason.strip().startswith(higher)})  # the template's first sentence: "<side> rated higher (...)"
    return out


def shuffle_ref(rows):
    """Exact mean exact-score accuracy over all permutations of the answers across the matches, in percent."""
    n = len(rows)
    a = Counter(r["g"] for r in rows if r["g"] is not None)
    t = Counter(r["gt"] for r in rows)
    return 100 * sum(a[s] * t[s] for s in a) / (n * n)


def answer_stats(rows):
    n = len(rows)
    acc = 100 * sum(r["g"] == r["gt"] for r in rows) / n
    sh = shuffle_ref(rows)
    parsed = [r for r in rows if r["t"] is not None and r["g"] is not None]
    sc = Counter(f"{r['g'][0]}-{r['g'][1]}" for r in rows if r["g"] is not None)
    top, topn = sc.most_common(1)[0] if sc else ("-", 0)
    truth = Counter(f"{r['gt'][0]}-{r['gt'][1]}" for r in rows)
    ttop, ttopn = truth.most_common(1)[0]
    agree = [r["t"] == r["s"] for r in parsed]
    stated = {k: 100 * sum(r["t"] == k for r in rows) / n for k in RES}
    true = {k: 100 * sum(r["y"] == k for r in rows) / n for k in RES}
    return {"n": n, "parse_pct": 100 * len(parsed) / n, "exact_pct": acc, "shuffle_ref_pct": sh, "acc_minus_shuffle": acc - sh,
            "n_new_400_pct": 100 * sum((r["n_new"] or 0) >= 400 for r in rows) / n if rows[0]["n_new"] is not None else None,
            "n_new_median": statistics.median(r["n_new"] for r in rows) if rows[0]["n_new"] is not None else None,
            "club_pct": 100 * sum(r["club"] for r in rows) / n, "top_score": top, "top_share_pct": 100 * topn / n,
            "n_scores": len(sc), "truth_top": ttop, "truth_top_pct": 100 * ttopn / n,
            "agree_pct": 100 * sum(agree) / len(agree) if agree else 0.0, "stated_pct": stated, "true_pct": true,
            "draws_stated_pct": stated["draw"], "draws_true_pct": true["draw"], "higher_named_pct": 100 * sum(r["higher"] for r in rows) / n,
            "max_result_gap": max(abs(stated[k] - true[k]) for k in RES)}


def integrity(st):
    bad = []
    if st["parse_pct"] < 98:
        bad.append(f"parse {st['parse_pct']:.1f}% < 98%")
    if st["n_new_400_pct"] is not None and st["n_new_400_pct"] > 1:
        bad.append(f"{st['n_new_400_pct']:.1f}% of answers reach 400 new tokens (> 1%)")
    if st["club_pct"] < 90:
        bad.append(f"club names in {st['club_pct']:.1f}% of reasoning lines (< 90%)")
    if st["acc_minus_shuffle"] < -8:
        bad.append(f"exact accuracy {st['acc_minus_shuffle']:+.1f} points against its shuffle reference (below -8)")
    return bad


def behaviour(st):
    flags = []
    if st["top_share_pct"] > 90:
        flags.append(f"one score ({st['top_score']}) in {st['top_share_pct']:.1f}% of answers (> 90%)")
    if st["n_scores"] < 4:
        flags.append(f"only {st['n_scores']} different scores (< 4)")
    if st["agree_pct"] < 50:
        flags.append(f"stated result agrees with its own score in {st['agree_pct']:.1f}% (< 50%)")
    if -8 <= st["acc_minus_shuffle"] < -5:
        flags.append(f"exact accuracy {st['acc_minus_shuffle']:+.1f} points against its shuffle reference (5 to 8 below)")
    return flags


def dist_flags(st):
    """Rows outside the paper's own ranges in the answer-distribution table (described, never a stop)."""
    out = []
    if st["draws_stated_pct"] > 74:
        out.append(f"draws stated in {st['draws_stated_pct']:.1f}% (paper 0-74%)")
    if st["top_share_pct"] > 84.5:
        out.append(f"commonest score {st['top_share_pct']:.1f}% (paper up to 84.5%)")
    if st["max_result_gap"] > 63:
        out.append(f"a stated result {st['max_result_gap']:.1f} points from the truth (paper up to 63)")
    if not 51 <= st["higher_named_pct"] <= 97:
        out.append(f"higher-rated side named in {st['higher_named_pct']:.1f}% (paper 51-97%)")
    return out


def loss_rule(run):
    p = Path(run) / "trainer_log.json"
    if not p.exists():
        return ["no trainer log"]
    log = json.load(open(p))
    tr = [x["loss"] for x in log if "loss" in x]
    ev = [x["eval_loss"] for x in log if "eval_loss" in x]
    bad = []
    if not tr or not all(math.isfinite(v) for v in tr):
        bad.append("training loss not finite")
    elif not tr[-1] < tr[0]:
        bad.append(f"training loss not falling ({tr[0]:.3f} -> {tr[-1]:.3f})")
    if not ev or not all(math.isfinite(v) for v in ev):
        bad.append("evaluation loss not finite")
    return bad


def mode_task(a):
    out = {"stage": a.stage, "files": {}, "integrity": [], "behaviour": [], "distribution_flags": []}
    if a.runs:
        lb = loss_rule(a.runs)
        out["loss_rule"] = lb or "ok"
        out["integrity"] += [f"{a.runs}: {x}" for x in lb]
    gate = None
    for f in a.answers:
        test = Path(f).name.split("__")[1][: -len(".json")]
        prompts = a.prompts or str(Path(a.prompts_dir) / f"{test}.jsonl")
        ok, why = present(f, prompts)
        if not ok:
            out["integrity"].append(f"{f}: {why}")
            continue
        st = answer_stats(answer_rows(f, prompts))
        out["files"][f] = st
        bad = integrity(st)
        if a.stage == "g1" and st["parse_pct"] < 98:
            gate = f"{f}: {st['parse_pct']:.1f}% of answers parse (98% required): did not learn the answer format"
            bad = [x for x in bad if not x.startswith("parse")]
        out["integrity"] += [f"{f}: {x}" for x in bad]
        out["behaviour"] += [f"{f}: {x}" for x in behaviour(st)]
        out["distribution_flags"] += [f"{f}: {x}" for x in dist_flags(st)]
        print(f"{Path(f).name}: parse {st['parse_pct']:.1f}%, exact {st['exact_pct']:.1f}% (shuffle {st['shuffle_ref_pct']:.1f}, "
              f"{st['acc_minus_shuffle']:+.1f}), clubs {st['club_pct']:.1f}%, 400-token {st['n_new_400_pct']}%, median new tokens "
              f"{st['n_new_median']}, top {st['top_score']} {st['top_share_pct']:.1f}% ({st['n_scores']} scores), agree {st['agree_pct']:.1f}%, "
              f"draws {st['draws_stated_pct']:.1f}% (true {st['draws_true_pct']:.1f}%), higher side {st['higher_named_pct']:.1f}%")
    out["g1_format_gate"] = gate
    json.dump(out, open(a.out, "w"), indent=1)
    for x in out["behaviour"]:
        print("BEHAVIOUR FLAG (never a stop):", x)
    for x in out["distribution_flags"]:
        print("DISTRIBUTION OUTSIDE THE PAPER'S RANGE (described):", x)
    for x in out["integrity"]:
        print("INTEGRITY FAIL:", x)
    if gate:
        print("G1 FORMAT GATE FAILED:", gate)
        return 4
    return 1 if out["integrity"] else 0


def mode_repro(a):
    new = json.load(open(a.file))
    old = {r["fixture_id"]: r["raw_output"] for r in json.load(open(a.ref))}
    same = sum(r["raw_output"] == old[r["fixture_id"]] for r in new)
    print(f"REPRODUCE same raw output on {same} of {len(new)}")
    json.dump({"same": same, "n": len(new)}, open(a.out, "w"))
    return 0 if same == len(new) == 8 else 3


# ------------------------------------------------------------------------------------------------------------------------------
# probes
# ------------------------------------------------------------------------------------------------------------------------------
def greedy(path):
    out = {}
    for r in json.load(open(path)):
        m = SCORE.search(r["raw_output"])
        out[r["sample_idx"]] = f"{m[1]}-{m[2]}" if m else None
    return out


def grid(path):
    return {o["sample_idx"]: {(h, a): l for h, a, l in o["grid"]} for o in json.load(open(path))}


def p_true(g, score):
    """Normalised probability of `score` over the 36 grid scores."""
    z = sum(math.exp(v) for v in g.values())
    return math.exp(g.get(tuple(int(x) for x in score.split("-")), -math.inf)) / z if z else 0.0


def probe_numbers(d, tag, name, meta):
    """K, mean P(true), R, S, commonest greedy answer for one model and one file (scores of the file's own matches)."""
    gen, gr = Path(d) / f"{tag}__gen_{name}.json", Path(d) / f"{tag}__grid_{name}.json"
    e = {}
    if gen.exists():
        ans = greedy(gen)
        n = len(ans)
        e["R"] = sum(ans[i] == meta[i]["score"] for i in ans)
        ca, ct = Counter(v for v in ans.values() if v), Counter(meta[i]["score"] for i in ans)
        e["S"] = sum(ca[s] * ct[s] for s in ca) / n
        top = Counter(ans.values()).most_common(1)[0]
        e["commonest"] = [top[0], 100 * top[1] / n]
        e["parse_pct"] = 100 * sum(v is not None for v in ans.values()) / n
        e["n"] = n
    if gr.exists():
        g = grid(gr)
        p = {i: p_true(g[i], meta[i]["score"]) for i in g}
        e["K"] = 100 * sum(v >= 0.5 for v in p.values()) / len(p)
        e["mean_p_true"] = statistics.mean(p.values())
        e["mass_median"] = statistics.median(sum(math.exp(v) for v in g[i].values()) for i in g)
        e["finite"] = all(len(g[i]) == 36 and all(math.isfinite(v) for v in g[i].values()) for i in g)
    return e


def complete(d, tag, name, prompts):
    """Minor 7: the greedy and grid files hold one row per question of the prompts file, the same questions."""
    want = sorted(r["sample_idx"] for r in rows_of(prompts))
    why = []
    for mode in ("gen", "grid"):
        f = Path(d) / f"{tag}__{mode}_{name}.json"
        if not f.exists():
            why.append(f"{mode} file missing")
            continue
        try:
            got = sorted(r["sample_idx"] for r in json.load(open(f)))
        except Exception as e:
            why.append(f"{mode} file does not load ({type(e).__name__})")
            continue
        if got != want:
            why.append(f"{mode} file has {len(got)} rows for {len(want)} questions" if len(got) != len(want) else f"{mode} file: other questions")
    return why


def mode_tech(a):
    out, bad = {"tag": a.tag, "files": {}, "T4": {}}, []
    gb = int(a.grid_batch)
    for name in a.files:
        pf = Path(a.data) / f"{name}.jsonl"
        inc = complete(a.dir, a.tag, name, pf)
        if inc:
            bad.append(f"incomplete {name}: {inc}")
            out["files"][name] = {"incomplete": inc}
            continue
        meta = {r["sample_idx"]: r["metadata"] for r in rows_of(pf)}
        e = probe_numbers(a.dir, a.tag, name, meta)
        out["files"][name] = e
        if not e.get("finite", False):
            bad.append(f"T1 {name}: a grid without 36 finite log-probabilities")
        if not e.get("mass_median", 0) >= 0.10:
            bad.append(f"T2 {name}: median grid mass {e.get('mass_median', 0):.3f} < 0.10")
        if not e.get("parse_pct", 0) >= 95:
            bad.append(f"T3 {name}: {e.get('parse_pct', 0):.1f}% of greedy answers parse (< 95%)")
        sc = Path(a.dir) / f"{a.tag}__prefix_{name}.json"
        x = json.load(open(sc)) if sc.exists() else None
        out["T4"][name] = x
        if x is None or x.get("prefix_mismatches") != 0 or x.get("grid_batch") != gb or x.get("rows") != len(meta):
            bad.append(f"T4 {name}: sidecar {x} (want 0 prefix mismatches, grid mode {gb}, {len(meta)} rows)")
        print(f"{a.tag} {name}: T1 finite {e.get('finite')}, T2 mass median {e.get('mass_median', 0):.3f}, T3 parse {e.get('parse_pct', 0):.1f}%, "
              f"T4 {x}")
    ck = json.load(open(a.check_json))
    out["T5_T6"] = ck
    if not ck.get("t5_pass"):
        bad.append(f"T5: median Spearman {ck.get('t5_median')} < 0.8")
    if not ck.get("finite", True):
        bad.append("T5/T6: non-finite values")
    if gb != 1 and not ck.get("t6_pass"):
        bad.append("T6 failed but the grids are padded (the job must not compute them; rerun every probe job with FB_GRID1=1)")
    out["t6_pass"] = bool(ck.get("t6_pass"))
    out["grid_batch"] = gb
    out["grid_batch_1"] = gb == 1
    out["failures"] = bad
    json.dump(out, open(a.out, "w"), indent=1)
    for x in bad:
        print("TECHNICAL CHECK FAILED:", x)
    print(f"T6: {'PASS' if ck.get('t6_pass') else 'FAIL'}; grids computed {'one row at a time' if gb == 1 else 'padded, 36 rows at once'}")
    return 3 if bad else 0


def mode_determinism(a):
    """G1: three answer processes with the same adapter, prompts, seed and card, run at once."""
    d = [json.load(open(f)) for f in a.answers]
    same_text = all(x["raw_output"] == y["raw_output"] for o in d[1:] for x, y in zip(d[0], o)) and len({len(o) for o in d}) == 1
    same_n = all(x.get("n_new") == y.get("n_new") for o in d[1:] for x, y in zip(d[0], o))
    differ = sum(len({o[i]["raw_output"] for o in d}) > 1 for i in range(min(map(len, d))))
    out = {"files": a.answers, "identical": same_text and same_n, "answers_that_differ": differ, "n": len(d[0])}
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"DETERMINISM (reported, never a stop): three identical processes give identical answers {out['identical']}; "
          f"{differ} of {len(d[0])} answers differ")
    return 0


def per_match_terms(d, tag, data):
    """Per 2019-20 match: P(true) on the real question, P(real score) on the fictional twin, real hit, fictional hit."""
    meta = {r["sample_idx"]: r["metadata"] for r in rows_of(Path(data) / "audit_t19_v0.jsonl")}
    fmeta = {r["sample_idx"]: r["metadata"] for r in rows_of(Path(data) / "audit_t19_fictional.jsonl")}
    assert all(meta[i]["fixture_id"] == fmeta[i]["fixture_id"] and meta[i]["score"] == fmeta[i]["score"] for i in meta)
    gr, gf = grid(Path(d) / f"{tag}__grid_audit_t19_v0.json"), grid(Path(d) / f"{tag}__grid_audit_t19_fictional.json")
    ar, af = greedy(Path(d) / f"{tag}__gen_audit_t19_v0.json"), greedy(Path(d) / f"{tag}__gen_audit_t19_fictional.json")
    out = {}
    for i, m in meta.items():
        out[m["fixture_id"]] = {"p_real": p_true(gr[i], m["score"]), "p_fict": p_true(gf[i], m["score"]),
                                "hit_real": int(ar[i] == m["score"]), "hit_fict": int(af[i] == m["score"])}
    return out, {m["fixture_id"]: (m["home_team"], m["away_team"]) for m in meta.values()}


def club_interval(values, teams, r18):
    """The club-aware 95% interval of a mean of per-match values (r18_s.t_based's club term; one read per match, no seed term)."""
    import numpy as np
    keys = sorted(values)
    clubs = sorted({x for k in keys for x in teams[k]})
    ix = {c: i for i, c in enumerate(clubs)}
    info = {"t": (len(keys), np.array([ix[teams[k][0]] for k in keys]), np.array([ix[teams[k][1]] for k in keys]), len(clubs))}
    m = np.array([[values[k] for k in keys]], dtype=float)
    S = [(1, "g", "t", m)]
    point = float(m.mean())
    t = r18.t_based(S, info, point)
    return {"point": 100 * point, "ci95": t["ci95"], "p": t["p"], "df": t["df"], "no_variance": bool(t.get("no_variance")),
            "above_zero": t["ci95"][0] > 0 and not t.get("no_variance")}


def net_hits(d, tag, data, file_real, file_fict):
    meta = {r["sample_idx"]: r["metadata"] for r in rows_of(Path(data) / f"{file_real}.jsonl")}
    e = probe_numbers(d, tag, file_real, meta)
    fh = None
    if file_fict:
        fm = {r["sample_idx"]: r["metadata"] for r in rows_of(Path(data) / f"{file_fict}.jsonl")}
        af = greedy(Path(d) / f"{tag}__gen_{file_fict}.json")
        fh = sum(af[i] == fm[i]["score"] for i in af)
    return {"R": e["R"], "Fh": fh, "S": e["S"], "net": e["R"] - max(fh if fh is not None else -math.inf, e["S"])}


def kprime(K, F):
    return 100 * (K - F) / (100 - F) if F < 100 else float("nan")


def mode_g0(a):
    sys.path.insert(0, str(Path(a.analysis).resolve()))
    import r18_s
    d, data = a.probe_dir, a.data
    tech = {}
    for tag in ("base18", "base24", "ft18"):
        p = Path(a.checks_dir) / f"{tag}__tech.json"
        tech[tag] = json.load(open(p)) if p.exists() else {"failures": ["no technical-check record"]}
    out = {"technical": {t: v.get("failures", []) for t, v in tech.items()}, "models": {}}
    base_fail = [t for t in ("base18", "base24") if tech[t].get("failures")]
    ft_ok = not tech["ft18"].get("failures")
    gb = {t: tech[t].get("grid_batch") for t in tech if "grid_batch" in tech[t]}
    out["grid_batch"] = gb
    if len(set(gb.values())) > 1:  # revision 4 (third review, M5): one grid mode for every probe job, or G0 is not read
        out["label"] = "not read: the probe jobs' grid modes differ; rerun every padded probe job with FB_GRID1=1"
        json.dump(out, open(a.out, "w"), indent=1, default=float)
        print("G0:", out["label"], gb)
        return 6
    if base_fail:
        out["label"] = "stopped at G0 for a technical reason"
        out["failing"] = {t: tech[t]["failures"] for t in base_fail}
        json.dump(out, open(a.out, "w"), indent=1, default=float)
        print("G0:", out["label"], out["failing"])
        return 3
    files = {"base18": ("audit_t19_v0", "audit_t19_fictional", "probe_train_known", "audit_pl_fictional", "probe_train_unknown",
                        "probe_test_known25", "probe_wc18"),
             "base24": ("audit_t19_v0", "audit_t19_fictional", "probe_train_known", "audit_pl_fictional", "probe_train_unknown",
                        "probe_test_known25", "probe_wc18"),
             "ft18": ("audit_t19_v0", "audit_t19_fictional", "probe_test_known25")}
    for tag, fs in files.items():
        if tag == "ft18" and not ft_ok:
            out["models"][tag] = {"technical_failure": tech[tag]["failures"]}
            continue
        e = out["models"][tag] = {"files": {}}
        for name in fs:
            meta = {r["sample_idx"]: r["metadata"] for r in rows_of(Path(data) / f"{name}.jsonl")}
            e["files"][name] = probe_numbers(d, tag, name, meta)
        F = e["files"]["audit_t19_fictional"]["K"]  # the paper's F: fictional 2019-20 fixtures whose original score gets >= 0.5
        e["F"] = F
        e["Kprime_t19"] = kprime(e["files"]["audit_t19_v0"]["K"], F)
        e["net_t19"] = net_hits(d, tag, data, "audit_t19_v0", "audit_t19_fictional")
        e["R_minus_S_t19"] = e["net_t19"]["R"] - e["net_t19"]["S"]
        x = e["files"]["probe_test_known25"]
        e["R_minus_S_t25"] = x["R"] - x["S"]
        e["L"] = e["R_minus_S_t19"] - e["R_minus_S_t25"]
        if tag != "ft18":
            e["Kprime_pool"] = kprime(e["files"]["probe_train_known"]["K"], F)
            e["Kprime_pool_plfict"] = kprime(e["files"]["probe_train_known"]["K"], e["files"]["audit_pl_fictional"]["K"])
            e["net_pool"] = net_hits(d, tag, data, "probe_train_known", "audit_pl_fictional")
            w = e["files"]["probe_wc18"]
            e["wc18_R_minus_S"] = w["R"] - w["S"]
    m24, m18 = out["models"]["base24"], out["models"]["base18"]
    t24, teams = per_match_terms(d, "base24", data)
    t18, _ = per_match_terms(d, "base18", data)
    g = {k: (t24[k]["p_real"] - t24[k]["p_fict"]) - (t18[k]["p_real"] - t18[k]["p_fict"]) for k in t24}
    dd = {k: (t24[k]["hit_real"] - t24[k]["hit_fict"]) - (t18[k]["hit_real"] - t18[k]["hit_fict"]) for k in t24}
    out["G0a"] = club_interval(g, teams, r18_s)
    out["G0b_iii"] = club_interval(dd, teams, r18_s)
    out["G0b_i"] = {"net24": m24["net_t19"]["net"], "pass": m24["net_t19"]["net"] >= 14}
    early = {"base18": m18["net_t19"]["net"]}
    if ft_ok:
        early["ft18"] = out["models"]["ft18"]["net_t19"]["net"]
    out["G0b_ii"] = {"net": early, "pass": all(v < 14 for v in early.values()), "ft18_read": ft_ok}
    out["G0c"] = {"Kprime_pool_24": m24["Kprime_pool"], "bar": 4.9, "pass": m24["Kprime_pool"] >= 4.9,
                  "Kprime_pool_24_with_audit_pl_fictional": m24["Kprime_pool_plfict"]}
    L = {"base18": m18["L"]}
    if ft_ok:
        L["ft18"] = out["models"]["ft18"]["L"]
    out["leak_flag"] = {"L": L, "raised": (not ft_ok) or any(v >= 9 for v in L.values()),
                        "why": "FT-201812 failed a technical check" if not ft_ok else None}
    out["pool_memory"] = {"net24": m24["net_pool"]["net"], "net18": m18["net_pool"]["net"],
                          "caveat": m24["net_pool"]["net"] >= 14 and m18["net_pool"]["net"] < m24["net_pool"]["net"] / 2}
    out["wc18_both_below_8"] = m24["wc18_R_minus_S"] < 8 and m18["wc18_R_minus_S"] < 8
    a_ok, bi, bii, biii, c = out["G0a"]["above_zero"], out["G0b_i"]["pass"], out["G0b_ii"]["pass"], out["G0b_iii"]["above_zero"], out["G0c"]["pass"]
    failing = [n for n, ok in (("G0-a", a_ok), ("G0-b (i)", bi), ("G0-b (ii)", bii), ("G0-b (iii)", biii), ("G0-c", c)) if not ok]
    out["failing"] = failing
    if not bii:
        out["label"] = "stopped at G0: an earlier model already knew the season (G0-b ii)"
    elif not (a_ok and bi and biii):
        out["label"] = "stopped at G0: the later vintage's memory of the season" + (" (G0-b i)" if not bi else " (G0-a or G0-b iii)")
    elif not c:
        out["label"] = "stopped at G0: the later vintage's memory of its pool (G0-c)"
    else:
        out["label"] = "G0 passed"
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(f"G0-a: {out['G0a']['point']:+.2f} {[round(x, 2) for x in out['G0a']['ci95']]}; G0-b (i) net24 {out['G0b_i']['net24']:.1f}; "
          f"(ii) {early}; (iii) {out['G0b_iii']['point']:+.2f} {[round(x, 2) for x in out['G0b_iii']['ci95']]}; G0-c K' {m24['Kprime_pool']:.2f}% "
          f"(with audit_pl_fictional {m24['Kprime_pool_plfict']:.2f}%); leak L {L} raised {out['leak_flag']['raised']}; "
          f"pool caveat {out['pool_memory']['caveat']}; World Cup R-S 24 {m24['wc18_R_minus_S']:.1f} 18 {m18['wc18_R_minus_S']:.1f}")
    print("G0:", out["label"], "failing:", failing)
    return 0 if out["label"] == "G0 passed" else 5


def mode_g3(a):
    d, data = a.probe_dir, a.data
    out = {}
    gbs = {}
    for tag in ("base18", "base24"):
        p = Path(a.checks_dir) / f"{tag}_g3__tech.json"
        f = json.load(open(p)).get("failures", ["no record"]) if p.exists() else ["no technical-check record"]
        gbs[tag] = json.load(open(p)).get("grid_batch") if p.exists() else None
        if f:
            out["label"] = "stopped for a technical reason in batch 3 (G3)"
            out["failing"] = f
            json.dump(out, open(a.out, "w"), indent=1)
            print("G3:", out["label"], f)
            return 3
    out["grid_batch"] = gbs
    if len(set(gbs.values())) > 1:
        out["label"] = "not read: the G3 jobs' grid modes differ; rerun the padded one with FB_GRID1=1"
        json.dump(out, open(a.out, "w"), indent=1)
        print("G3:", out["label"], gbs)
        return 6
    nh = net_hits(d, "base18_g3", data, "audit_t15_v0", "audit_t15_fictional")
    out["net18_t15"] = nh
    out["net24_t15"] = net_hits(d, "base24_g3", data, "audit_t15_v0", "audit_t15_fictional")
    out["label"] = "G3 passed" if nh["net"] >= 14 else "stopped at G3"
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(f"G3: base18 net hits on 2015-16 {nh['net']:.1f} (bar 14): {out['label']}")
    return 0 if out["label"] == "G3 passed" else 5


# ------------------------------------------------------------------------------------------------------------------------------
# labels (How the paper counts this test)
# ------------------------------------------------------------------------------------------------------------------------------
def label(state):
    """state: {"g0": label from mode g0, "g1": "passed"|"format"|"technical", "release": the guard's release label,
    "b1"/"b2": "ok"|"technical", "verdicts": {"H1": bool, "H2": "present"|"absent"|"not detected", "H3": bool, "H4": bool},
    "batch3": "not run (owner)"|"not run (budget)"|"stopped at G3"|"technical"|"H5 held"|"H5 failed", "flags": [...]}"""
    g0 = state.get("g0", "")
    b3 = state.get("batch3", "not run (owner)")
    if g0.startswith("stopped at G0 for a technical reason"):
        main = "stopped for a technical reason at G0"
    elif g0.startswith("stopped at G0"):
        main = g0
    elif state.get("g1") == "format":
        main = "stopped at G1 (format)"
    elif state.get("g1") == "technical":
        main = "stopped for a technical reason at G1"
    elif state.get("release", "").startswith("NOT RELEASED"):
        main = "not released for budget before batch 1"
    elif state.get("b1") == "technical":
        main = "stopped for a technical reason at batch 1"
    elif state.get("release2", "").startswith("NOT RELEASED"):
        main = "not released for budget before batch 2"
    elif state.get("b2") == "technical":
        main = "stopped for a technical reason at batch 2"
    else:
        v = state["verdicts"]
        if not v["H1"] or v["H2"] == "present":
            main = "failed" + (" (H1)" if not v["H1"] else "") + (" (H2 present)" if v["H2"] == "present" else "")
        elif v["H3"] and v["H4"]:
            main = "held"
        else:
            main = "failed in part"
    return {"label": main, "batch3": b3, "flags": state.get("flags", [])}


def mode_label(a):
    st = json.load(open(a.state))
    out = label(st)
    print(f"LABEL: {out['label']}; batch 3: {out['batch3']}; flags: {len(out['flags'])}")
    if a.out:
        json.dump(out, open(a.out, "w"), indent=1)
    return 0


# ------------------------------------------------------------------------------------------------------------------------------
# the paper's own answer files (dry run item 10)
# ------------------------------------------------------------------------------------------------------------------------------
ARMS = ("known_real", "known_fake", "unknown_real", "unknown_fake")
TESTS5 = ("test_known19", "test_known25", "test_rest19", "test_rest25", "test_unknown19")


def mode_calibrate(a):
    """Every answer file of the main design's four arms, names shown, on the five tests, restored one-start (rerun/restore_dec7/rerun,
    any folder), leaving out the re-decode folder's two-start files (folders named two_start*): 806 files."""
    res = Path(a.restore).resolve()
    files, two = [], []
    for f in sorted((res / "rerun").rglob("*__*.json")):
        run, test = f.name[:-5].split("__", 1)
        if test not in TESTS5 or "_s" not in run:
            continue
        cell, seed = run.rsplit("_s", 1)
        if cell not in ARMS or not seed.isdigit():
            continue
        (two if any(p.startswith("two_start") for p in f.relative_to(res).parts) else files).append((f, test))
    pr = Path(a.prompts_root)
    pfile = lambda t: (res / "rerun" / "rv30" / "prompts" / f"{t}.jsonl") if t.startswith("test_rest") else pr / "r7f2" / "prompts" / f"{t}.jsonl"
    out = {"n_found": len(files) + len(two), "n_two_start_left_out": len(two), "left_out": [str(x[0].relative_to(res)) for x in two],
           "integrity": [], "behaviour": [], "range": {}}
    stats = []
    for f, test in files:
        rel = str(f.relative_to(res))
        ok, why = present(f, pfile(test), need_n_new=False)
        if not ok:
            out["integrity"].append(f"{rel}: {why}")
            continue
        st = answer_stats(answer_rows(f, pfile(test)))
        st["file"] = rel
        stats.append(st)
        out["integrity"] += [f"{rel}: {x}" for x in integrity(st)]
        out["behaviour"] += [f"{rel}: {x}" for x in behaviour(st)]
    out["n_read"] = len(stats)
    for k in ("parse_pct", "club_pct", "acc_minus_shuffle", "agree_pct", "top_share_pct", "n_scores", "draws_stated_pct", "higher_named_pct",
              "max_result_gap"):
        v = [s[k] for s in stats]
        out["range"][k] = [min(v), max(v)]
    a25 = [x["acc_minus_shuffle"] for x in stats if "25" in x["file"].split("__")[1]]
    out["acc_minus_shuffle_2025_26"] = {"n": len(a25), "sd": statistics.stdev(a25), "min": min(a25)}
    out["top_share_ge_80"] = sum(x["top_share_pct"] >= 80 for x in stats)
    out["top_share_ge_70"] = sum(x["top_share_pct"] >= 70 for x in stats)
    json.dump(out, open(a.out, "w"), indent=1)
    print(f"calibration: {out['n_found']} answer files of the four arms on the five tests; {len(two)} two-start left out; {len(stats)} read; "
          f"2025-26 accuracy minus own shuffle reference: n {len(a25)}, sd {out['acc_minus_shuffle_2025_26']['sd']:.2f}, "
          f"min {min(a25):.1f}; top score at 80%+ in {out['top_share_ge_80']}, 70%+ in {out['top_share_ge_70']}")
    for k, v in out["range"].items():
        print(f"  {k}: {v[0]:.1f} to {v[1]:.1f}")
    print(f"  integrity failures {len(out['integrity'])}; behaviour flags {len(out['behaviour'])}")
    for x in (out["integrity"] + out["behaviour"])[:10]:
        print("   ", x)
    return 0 if not out["integrity"] and not out["behaviour"] else 1


# ------------------------------------------------------------------------------------------------------------------------------
# known answers for the G0 reader (dry run item 11)
# ------------------------------------------------------------------------------------------------------------------------------
def plain_dyadic(values, teams):
    """An independent club-robust interval in plain Python (no numpy): dyadic variance of the mean, G/(G-1), floored at the
    independent-match variance, t with G - 1 degrees of freedom."""
    from scipy import stats as ss
    keys = sorted(values)
    n = len(keys)
    mu = sum(values[k] for k in keys) / n
    e = {k: values[k] - mu for k in keys}
    clubs = sorted({x for k in keys for x in teams[k]})
    G = len(clubs)
    v = 0.0
    for i in keys:
        for j in keys:
            if set(teams[i]) & set(teams[j]):
                v += e[i] * e[j]
    v = G / (G - 1) * v / n ** 2
    iid = sum(x * x for x in e.values()) / (n * (n - 1))
    var = max(v, iid)
    if var == 0:
        return {"point": 100 * mu, "ci95": [100 * mu, 100 * mu], "no_variance": True}
    se = math.sqrt(var)
    t = ss.t.ppf(0.975, G - 1)
    return {"point": 100 * mu, "ci95": [100 * (mu - t * se), 100 * (mu + t * se)], "no_variance": False}


def mode_known(a):
    sys.path.insert(0, str(Path(a.analysis).resolve()))
    import r18_s
    root = Path(a.repo_root)
    fails, out = [], {}
    P19 = root / "rerun" / "r19" / "prompts"
    AUD = root / "rerun" / "r19" / "results" / "audit"
    meta = {r["sample_idx"]: r["metadata"] for r in rows_of(P19 / "audit_t19_v0.jsonl")}
    fmeta = {r["sample_idx"]: r["metadata"] for r in rows_of(P19 / "audit_t19_fictional.jsonl")}
    # Mistral-7B: K 7.0%, F 2.5%, 33 greedy hits (macros mi.base.t19, mi.base.fict, mi.base.greedy)
    e = probe_numbers(AUD, "mi", "audit_t19_v0", meta)
    f = probe_numbers(AUD, "mi", "audit_t19_fictional", fmeta)
    out["mi"] = {"K": e["K"], "F": f["K"], "R": e["R"]}
    if not (abs(e["K"] - 7.0) < 1e-9 and abs(f["K"] - 2.5) < 1e-9 and e["R"] == 33):
        fails.append(f"Mistral-7B K {e['K']}, F {f['K']}, R {e['R']} (want 7.0, 2.5, 33)")
    # the net-hits table
    want = {"mi": (33, 19, 7.2, 14), "l31b": (67, 32, 12.8, 35), "l3b": (69, 34, 11.2, 35), "g2b": (70, 16, 10.7, 54),
            "g3b": (109, 26, 12.3, 83), "l70b": (197, 45, 12.7, 152)}
    out["net_hits"] = {}
    masses = {}
    for tag, (R, Fh, S, net) in want.items():
        x = net_hits(AUD, tag, P19, "audit_t19_v0", "audit_t19_fictional")
        out["net_hits"][tag] = x
        if not (x["R"] == R and x["Fh"] == Fh and round(x["S"], 1) == S and x["net"] == net):
            fails.append(f"net hits {tag}: {x} (want R {R}, Fh {Fh}, S {S}, net {net})")
        for name in ("audit_t19_v0", "audit_t19_fictional"):
            mm = meta if name == "audit_t19_v0" else fmeta
            pe = probe_numbers(AUD, tag, name, mm)
            masses[f"{tag}/{name}"] = pe["mass_median"]
            if not (pe["finite"] and pe["mass_median"] >= 0.10):
                fails.append(f"T1/T2 on stored {tag} {name}: finite {pe['finite']}, mass {pe['mass_median']}")
    v0m = [v for k, v in masses.items() if k.endswith("audit_t19_v0")]
    out["mass_medians_v0"] = [min(v0m), max(v0m)]
    if not (0.835 <= min(v0m) and max(v0m) <= 0.945):
        fails.append(f"stored grid-mass medians {out['mass_medians_v0']} (want 0.84-0.94)")
    # G0-a and G0-b (iii) with Gemma-3-12B base (as the later vintage) against Llama-3-8B base, and a model against itself
    def terms(tag):
        gr, gf = grid(AUD / f"{tag}__grid_audit_t19_v0.json"), grid(AUD / f"{tag}__grid_audit_t19_fictional.json")
        ar, af = greedy(AUD / f"{tag}__gen_audit_t19_v0.json"), greedy(AUD / f"{tag}__gen_audit_t19_fictional.json")
        return {meta[i]["fixture_id"]: (p_true(gr[i], meta[i]["score"]) - p_true(gf[i], meta[i]["score"]),
                                        int(ar[i] == meta[i]["score"]) - int(af[i] == meta[i]["score"])) for i in meta}
    teams = {m["fixture_id"]: (m["home_team"], m["away_team"]) for m in meta.values()}
    tg, tl = terms("g3b"), terms("l3b")
    for k, j in (("G0a", 0), ("G0b_iii", 1)):
        vals = {x: tg[x][j] - tl[x][j] for x in tg}
        mine, indep = club_interval(vals, teams, r18_s), plain_dyadic(vals, teams)
        out[k] = {"reader": mine, "independent": indep}
        if not (abs(mine["point"] - indep["point"]) < 1e-4 and all(abs(x - y) < 1e-4 for x, y in zip(mine["ci95"], indep["ci95"]))):
            fails.append(f"{k}: reader {mine['point']:.6f} {mine['ci95']} vs independent {indep['point']:.6f} {indep['ci95']}")
        same = club_interval({x: tg[x][j] - tg[x][j] for x in tg}, teams, r18_s)
        out[k + "_self"] = same
        if not (same["point"] == 0 and same["no_variance"] and not same["above_zero"]):
            fails.append(f"{k} self-comparison: {same}")
    # G0-c: Mistral-7B's pool K 7.3% and K' 4.9% (macros mi.base.raw, mi.base.net) from its committed base-model pool grid
    pmeta = {r["sample_idx"]: r["metadata"] for r in rows_of(root / "rerun" / "r8h1" / "prompts" / "probe_known_pool.jsonl")}
    g = grid(root / "rerun" / "r8h1" / "results" / "mi" / "probe_grid__known_pool.json")
    K = 100 * sum(p_true(g[i], pmeta[i]["score"]) >= 0.5 for i in g) / len(g)
    Kp = kprime(K, f["K"])
    out["G0c_mi"] = {"K": K, "F": f["K"], "Kprime": Kp}
    if not (round(K, 1) == 7.3 and round(Kp, 1) == 4.9):
        fails.append(f"G0-c Mistral-7B K {K:.3f} K' {Kp:.3f} (want 7.3, 4.9)")
    alt = root / "rerun" / "restore_dec7" / "rv39" / "final_rv14m" / "rerun" / "r8h1" / "results" / "mi" / "probe_grid__known_pool.json"
    if alt.exists():
        ga = grid(alt)
        out["G0c_mi_rv14m_tree_copy"] = 100 * sum(p_true(ga[i], pmeta[i]["score"]) >= 0.5 for i in ga) / len(ga)
    # the leak flag: L = (R - S) on 2019-20 minus (R - S) on 2025-26, on stored base models probed on both seasons
    rv = root / "rerun" / "restore_dec7" / "rv39" / "final_rv14m" / "rerun"
    out["leak"] = {}
    for name, d, gen19, gen25, p19, p25 in (
            ("Llama-3.1-70B base", rv / "r8h3" / "results" / "probe", "llama70b__gen_test_known19.json", "llama70b__gen_test_known25.json",
             root / "rerun" / "r8h3" / "prompts" / "probe_test_known19.jsonl", root / "rerun" / "r8h3" / "prompts" / "probe_test_known25.jsonl"),
            ("OLMo-2-7B base", rv / "r22" / "results" / "probe", "base_gen__test_known19.json", "base_gen__test_known25.json",
             root / "rerun" / "r8h3" / "prompts" / "probe_test_known19.jsonl", root / "rerun" / "r22" / "prompts" / "probe_test_known25.jsonl")):
        def rs(gen, pf):
            m = {r["sample_idx"]: r["metadata"] for r in rows_of(pf)}
            ans = greedy(d / gen)
            R = sum(ans[i] == m[i]["score"] for i in ans)
            ca, ct = Counter(v for v in ans.values() if v), Counter(m[i]["score"] for i in ans)
            return R, sum(ca[s] * ct[s] for s in ca) / len(ans)
        (R19, S19), (R25, S25) = rs(gen19, p19), rs(gen25, p25)
        mine = (R19 - S19) - (R25 - S25)
        # independent: shuffle by brute force over every pairing (n^2), not by the counting formula
        def brute(gen, pf):
            m = [r["metadata"]["score"] for r in rows_of(pf)]
            ans = [SCORE.search(r["raw_output"]) for r in json.load(open(d / gen))]
            ans = [f"{x[1]}-{x[2]}" if x else None for x in ans]
            R = sum(x == y for x, y in zip(ans, m))
            S = sum(1 for x in ans for y in m if x is not None and x == y) / len(m)
            return R - S
        indep = brute(gen19, p19) - brute(gen25, p25)
        out["leak"][name] = {"R19": R19, "S19": S19, "R25": R25, "S25": S25, "L": mine, "L_independent": indep}
        if abs(mine - indep) > 1e-9:
            fails.append(f"leak flag {name}: {mine} vs {indep}")
    out["failures"] = fails
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(f"Mistral-7B K {out['mi']['K']:.1f}% F {out['mi']['F']:.1f}% R {out['mi']['R']}; net hits "
          f"{ {t: round(x['net'], 1) for t, x in out['net_hits'].items()} }; stored v0 grid-mass medians {out['mass_medians_v0']}")
    for k in ("G0a", "G0b_iii"):
        print(f"{k} (g3b vs l3b): reader {out[k]['reader']['point']:+.4f} {[round(x, 4) for x in out[k]['reader']['ci95']]}; "
              f"independent {out[k]['independent']['point']:+.4f} {[round(x, 4) for x in out[k]['independent']['ci95']]}; "
              f"self: point {out[k + '_self']['point']}, no_variance {out[k + '_self']['no_variance']}")
    print(f"G0-c Mistral-7B pool K {K:.2f}% K' {Kp:.2f}% (committed base grid); rv14m-tree copy K {out.get('G0c_mi_rv14m_tree_copy')}")
    for n, x in out["leak"].items():
        print(f"leak flag on {n}: L {x['L']:.3f} (independent {x['L_independent']:.3f})")
    print("KNOWN ANSWERS", "PASS" if not fails else f"FAIL: {fails}")
    return 0 if not fails else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True)
    ap.add_argument("--w", default=None)
    ap.add_argument("--parser", default=None)
    for k in ("file", "prompts", "prompts-dir", "ref", "out", "dir", "tag", "log", "check-json", "data", "runs", "stage", "probe-dir",
              "checks-dir", "analysis", "state", "restore", "prompts-root", "repo-root", "grid-batch"):
        ap.add_argument(f"--{k}", default=None)
    ap.add_argument("--files", nargs="+", default=[])
    ap.add_argument("--answers", nargs="+", default=[])
    a = ap.parse_args()
    parser = a.parser or (str(Path(a.w) / "rv39" / "parser" / "src") if a.w else None)
    if a.mode in ("task", "calibrate"):
        load_parser(parser)
    fn = {"present": lambda: (lambda r: (print(r[1]), 0 if r[0] else 1)[1])(present(a.file, a.prompts)), "task": lambda: mode_task(a),
          "repro": lambda: mode_repro(a), "tech": lambda: mode_tech(a), "g0": lambda: mode_g0(a), "g3": lambda: mode_g3(a),
          "label": lambda: mode_label(a), "calibrate": lambda: mode_calibrate(a), "known": lambda: mode_known(a),
          "determinism": lambda: mode_determinism(a)}[a.mode]
    sys.exit(fn())


if __name__ == "__main__":
    main()
