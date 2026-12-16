"""Restore validation, Dec 7, 2026 (a post hoc check of the restore, not a registered analysis; CPU only, laptop).

The paper's one-start answer files exist only on Google Drive. On Dec 7 the files of the main design, the 70B rounds, the
other 180 matches (rv30) and the rv29/rv29b planting gates were restored into rerun/restore_dec7/ (git-ignored, private) at their
paths in the final cluster tree (validation_nov3/final_nov11), each checked by MD5 against the restore map
(rerun/restore_dec7/RESTORE_MANIFEST.tsv). This script proves they are the files the paper used: it recomputes the paper's
numbers from them with the paper's own loading, parsing and scoring code (analysis/rerun_numbers.py, r8_h1.py, r8_h3.py,
r10_s.py, r22_s.py's levels, rv30_s.py's point estimate, rerun/rv29/rv29b_gate.py; the parser is src/parsing.py of the
football-llm-scaling checkout) and requires exact equality with paper_v2/macros.tex and the analysis/*.json outputs.

    python3 -B analysis/restore_validate_dec7.py --repo ~/IdeaProject/clean-repos/football-llm-scaling [--json OUT.json]

Checks (each value must be equal; floats from the JSON outputs must be equal to the last bit):
  0  MD5 of every restored file and of every laptop input (prompts, analysis scripts and outputs, parser) against the manifest.
  A  The 384 macros h1.<model>.<k19|k25|k19m|k25m>.<kr|kf|ur|uf>.<ex|rf|sf> (eight models), in make_macros.py's order:
     h1() first prints r8_h1.py's three-seed cell means (seeds 42-44); then r10s() overwrites the cells of the five knowing
     7-12B models with five-seed rates (seeds 42-46, r10_s.runs, make_macros.run_rate, num()). So the Qwen models' printed cells
     are three-seed values and the others' five-seed values. Plus every other h1 cell and 5-shot macro.
  B  analysis/r8_h1.json at full precision: every cell's mean rates and per-seed exact counts, every 5-shot summary.
  C  The 70B: h3.<test>.<cell>.<metric> (five seeds after r10s(), three for the u19 tests), g1.l70i.<test>.<pr|pf>.<metric>
     (its 2024-25 pool, five seeds), h3.<test>.icl* macros, and analysis/r8_h3.json's 2x2 (seeds, cells, 5-shot).
  D  OLMo-2-7B: the 16 macros rv9.olmo.<test>.<cell>.ex and analysis/r22_s.json "levels".
  E  Five seeds: analysis/r10_s.json models.<tag>.<test>.{3,5}.cells (six models; the 70B with its 2024-25 pool).
  F  The other 180 matches: rv30_s.json new_180 point estimates, H1 (pool contrast, six models, five seeds) and H2 (names
     gain, real Premier League arm, ten models).
  G  The rv29b planting gate: counts recomputed with rv29b_gate.py from the restored greedy answers, against the restored
     gate records and the rv29.* macros.
  N  Negative controls: removing two exact hits from one restored answer file, in memory, must change the five-seed macro and
     the r10_s.json value; removing one must change the r8_h1.json value.
Writes nothing unless --json is given. Exit status 1 on any mismatch.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # never write __pycache__ into analysis/ or the parser's repository

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))

TS = {"test_known19": "k19", "test_known19_mask": "k19m", "test_known25": "k25", "test_known25_mask": "k25m",
      "test_unknown19": "u19", "test_unknown19_mask": "u19m"}
CS = {"known_real": "kr", "known_fake": "kf", "unknown_real": "ur", "unknown_fake": "uf", "knownmask_real": "kmr",
      "knownmask_fake": "kmf"}
MS = {"exact": "ex", "score_first": "sf", "result_first": "rf"}
CORE_T, CORE_C = ("k19", "k25", "k19m", "k25m"), ("kr", "kf", "ur", "uf")


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def pct(x, d=1):  # make_macros.py's pct
    return f"{100 * x:.{d}f}"


def read_macros(path):
    out = {}
    pat = re.compile(r"^\\expandafter\\def\\csname nv@(.+?)\\endcsname\{(.*)\}$")
    for line in open(path, encoding="utf-8"):
        m = pat.match(line.rstrip("\n"))
        if m:
            out[m.group(1)] = m.group(2)
    return out


class Book:
    """Comparison ledger: one row per compared value."""

    def __init__(self):
        self.rows = []

    def eq(self, check, key, got, want, model=""):
        self.rows.append({"check": check, "model": model, "key": key, "got": got, "want": want, "equal": got == want})

    def bad(self, check=None):
        return [r for r in self.rows if not r["equal"] and (check is None or r["check"] == check)]

    def count(self, check, model=None):
        rs = [r for r in self.rows if r["check"] == check and (model is None or r["model"] == model)]
        return len(rs), sum(r["equal"] for r in rs)


def check_md5(restore, repo):
    """Check 0. Returns (restored ok, restored total, inputs ok, inputs total, failures)."""
    rows = [l.rstrip("\n").split("\t") for l in open(restore / "RESTORE_MANIFEST.tsv") if not l.startswith("#")][1:]
    ok_r = tot_r = ok_i = tot_i = 0
    fails = []
    for kind, rel, _b, want, _cat, _src in rows:
        if kind.startswith("restored"):
            p = restore / rel
            tot_r += 1
        else:
            p = repo / rel[len("REPO:"):] if rel.startswith("REPO:") else ROOT / rel
            tot_i += 1
        good = p.exists() and md5(p) == want
        if kind.startswith("restored"):
            ok_r += good
        else:
            ok_i += good
        if not good:
            fails.append(rel)
    return ok_r, tot_r, ok_i, tot_i, fails


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--restore", type=Path, default=ROOT / "rerun" / "restore_dec7")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()
    restore, res = args.restore.resolve(), args.restore.resolve() / "rerun"
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output

    import numpy as np
    import r8_h1
    import r8_h3
    import r10_s
    import rerun_numbers as rn
    from r7_f2_numbers import CELLS as CELLS4, TESTS as TESTS6

    book = Book()
    summary = {}

    # 0. MD5 of the restored files and the laptop inputs.
    ok_r, tot_r, ok_i, tot_i, fails = check_md5(restore, args.repo)
    summary["md5"] = {"restored_ok": ok_r, "restored_total": tot_r, "inputs_ok": ok_i, "inputs_total": tot_i, "failures": fails}
    print(f"0  MD5: restored files {ok_r}/{tot_r} equal to the restore map; laptop inputs {ok_i}/{tot_i} equal to the final tree")
    if fails:
        print("   MD5 FAILURES:", fails[:20])
        sys.exit(1)

    M = read_macros(ROOT / "paper_v2" / "macros.tex")
    unbold = lambda s: parse_output(s.replace("**", ""))

    # Coverage: record every answer file the checks read (the modules imported load_rows by name, so wrap each reference).
    read_files = set()
    _load_rows = rn.load_rows

    def load_rows_logged(path, prompts, parse):
        read_files.add(Path(path).resolve())
        return _load_rows(path, prompts, parse)

    for mod in (rn, r8_h1, r8_h3, r10_s):
        mod.load_rows = load_rows_logged

    # make_macros.py's second pass, r10s(): r10_s.py's loader (its parser strips "**"), pointed at the restored tree; prompts
    # stay the laptop's, whose MD5 equals the final tree's. five_runs and run_rate are make_macros.py's own definitions.
    r10_s.RR = res
    r10_s.PARSE = unbold
    J10 = json.load(open(HERE / "r10_s.json"))["models"]
    _five = {}

    def five_runs(tag, cell, test):
        if (tag, cell, test) not in _five:
            _five[tag, cell, test] = (r10_s.runs(tag, cell, test, r10_s.OLD + r10_s.NEW)
                                      or r10_s.runs(tag, cell, test, r10_s.OLD))
        return _five[tag, cell, test]

    def run_rate(rs, metric):
        return 100 * sum(r10_s.hit(x, metric) for run in rs for x in run.values()) / sum(len(run) for run in rs)

    def five_cells(tag, test):
        """The cells r10s() rewrites for this model and test (those of r10_s.json's five-seed entry), else none."""
        v = J10.get(tag, {}).get(test, {}).get("5")
        return set(v["cells"]) if v else set()

    # A and B. r8_h1: the eight models' cells, with result_path pointed at the restored tree (prompts stay the laptop's,
    # whose MD5 equals the final tree's).
    def result_path(tag, run, test):
        if tag == "l31i" and not run.startswith("knownmask"):
            return res / "r7f2" / "results" / f"{run}__{test}.json"
        return res / "r8h1" / "results" / tag / f"{run}__{test}.json"

    r8_h1.result_path = result_path
    J1 = json.load(open(HERE / "r8_h1.json"))
    keep = {}  # rows kept for the negative control
    for tag in r8_h1.MODELS:
        for t in r8_h1.TESTS:
            runs = {}
            for c in r8_h1.CELLS:
                rs = [r8_h1.rows(tag, f"{c}_s{s}", t, parse_output) for s in r8_h1.SEEDS]
                if all(rs):
                    runs[c] = rs
            jt = J1[tag]["tests"][t]
            book.eq("B", f"{tag}.{t}.cells_present", sorted(runs), sorted(c for c in r8_h1.CELLS if c in jt), tag)
            icl = r8_h1.rows(tag, "icl", t, parse_output)
            book.eq("B", f"{tag}.{t}.icl_present", icl is not None, "icl" in jt, tag)
            if icl is not None and "icl" in jt:
                s = rn.summary(list(icl.values()))
                book.eq("B", f"{tag}.{t}.icl.summary", json.loads(json.dumps(s)), jt["icl"], tag)
                if t in TS:
                    for f_, suf in (("exact", ""), ("score_first", ".sf"), ("result_first", ".rf")):
                        key = f"h1.{tag}.{TS[t]}.icl{suf}"
                        book.eq("A+", key, pct(s[f_]["rate"]), M.get(key), tag)
            for c, rs in runs.items():
                sums = [rn.summary(list(r.values())) for r in rs]
                mean = {m: sum(s[m]["rate"] for s in sums) / len(sums) for m in rn.RULES + ("exact",)}
                for m in rn.RULES + ("exact",):
                    book.eq("B", f"{tag}.{t}.{c}.mean.{m}", mean[m], jt[c]["mean"][m], tag)
                book.eq("B", f"{tag}.{t}.{c}.per_seed_exact", [s["exact"]["k"] for s in sums], jt[c]["per_seed_exact"], tag)
                five = c in five_cells(tag, t)
                for m, ms in MS.items():
                    key = f"h1.{tag}.{TS[t]}.{CS[c]}.{ms}"
                    core = TS[t] in CORE_T and CS[c] in CORE_C
                    val = f"{run_rate(five_runs(tag, c, t), m):.1f}" if five else pct(mean[m])  # num() vs pct()
                    book.eq("A" if core else "A+", key, val, M.get(key), tag)
                    if core:
                        book.eq("A-seeds", key, len(five_runs(tag, c, t)) if five else len(rs), 5 if five else 3, tag)
                if tag == "l31i" and t == "test_known19" and c == "known_real":
                    keep["runs"], keep["mean_ex"] = rs, mean["exact"]

    # C. The 70B (r8_h3), with H pointed at the restored tree.
    r8_h3.H = res / "r8h3"
    J3 = json.load(open(HERE / "r8_h3.json"))["2x2"]
    for test in TESTS6:
        runs = {c: [r for r in (r8_h3.rows(f"{c}_s{s}", test, parse_output) for s in r8_h3.SEEDS) if r] for c in CELLS4}
        runs = {c: rs for c, rs in runs.items() if rs}
        jt = J3[test]
        book.eq("C", f"l70i.{test}.seeds", {c: len(rs) for c, rs in runs.items()}, jt["seeds"], "l70i")
        icl = r8_h3.rows("icl", test, parse_output)
        book.eq("C", f"l70i.{test}.icl_present", icl is not None, "icl" in jt, "l70i")
        if icl is not None and "icl" in jt:
            s = rn.summary(list(icl.values()))
            book.eq("C", f"l70i.{test}.icl.summary", json.loads(json.dumps(s)), jt["icl"], "l70i")
            for f_, suf in (("exact", ""), ("score_first", ".sf"), ("result_first", ".rf")):
                key = f"h3.{TS[test]}.icl{suf}"
                book.eq("C-macro+", key, pct(s[f_]["rate"]), M.get(key), "l70i")
        for c, rs in runs.items():
            sums = [rn.summary(list(r.values())) for r in rs]
            rate = {m: sum(s[m]["rate"] for s in sums) / len(sums) for m in rn.RULES + ("exact",)}
            for m in rn.RULES + ("exact",):
                book.eq("C", f"l70i.{test}.{c}.{m}", rate[m], jt[c][m], "l70i")
            five = c in five_cells("l70i", test)  # r10s() rewrites these with h = "h3"
            for m, ms in MS.items():
                key = f"h3.{TS[test]}.{CS[c]}.{ms}"
                core = TS[test] in CORE_T
                val = f"{run_rate(five_runs('l70i', c, test), m):.1f}" if five else pct(rate[m])
                book.eq("C-macro" if core else "C-macro+", key, val, M.get(key), "l70i")
                if core:
                    book.eq("C-seeds", key, len(five_runs("l70i", c, test)) if five else len(rs), 5 if five else 3, "l70i")
        for c in ("post24_real", "post24_fake"):  # the 70B's Premier League 2024-25 pool, written by r10s() as g1.l70i.*
            if c in five_cells("l70i", test):
                for m, ms in MS.items():
                    key = f"g1.l70i.{TS[test]}.{'pr' if c == 'post24_real' else 'pf'}.{ms}"
                    book.eq("C-macro", key, f"{run_rate(five_runs('l70i', c, test), m):.1f}", M.get(key), "l70i")

    # D. OLMo-2-7B (r22_s.levels, seeds 42-44; its files are identical on the laptop and were copied into the restore).
    J22 = json.load(open(HERE / "r22_s.json"))["levels"]
    hit = r10_s.hit
    cells22 = {"kr": "known_real", "kf": "known_fake", "ur": "unknown_real", "uf": "unknown_fake"}
    for lab, cell in cells22.items():
        for t in ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask"):
            rs = [{r["match"]: r for r in rn.load_rows(res / "r22" / "results" / "o7i" / f"{cell}_s{s}__{t}.json",
                                                       f"r7f2/prompts/{t}.jsonl", unbold)} for s in (42, 43, 44)]
            tops = [Counter(v["g"] for v in x.values()).most_common(1)[0][1] / len(x) for x in rs]
            lev = {"exact": 100 * float(np.mean([[hit(v, "exact") for v in x.values()] for x in rs])),
                   "stated_winner": 100 * float(np.mean([[v["t"] == v["y"] for v in x.values()] for x in rs])),
                   "unparsed": 100 * float(np.mean([[v["g"] is None for v in x.values()] for x in rs])),
                   "top_score_share": 100 * float(max(tops))}
            book.eq("D", f"o7i.{lab} {t}", lev, J22[f"{lab} {t}"], "o7i")
            key = f"rv9.olmo.{TS[t]}.{lab}.ex"
            book.eq("D-macro", key, f"{lev['exact']:.1f}", M.get(key), "o7i")

    # E. Five seeds (r10_s.headline's cells; r10_s is pointed at the restored tree above).
    for tag in r10_s.MODELS:
        for test in ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask"):
            for label, seeds in (("3", r10_s.OLD), ("5", r10_s.OLD + r10_s.NEW)):
                c = {cell: r10_s.runs(tag, cell, test, seeds) for cell in r10_s.MAIN + (("post24_real", "post24_fake") if tag == "l70i" else ())}
                if not all(c[x] for x in r10_s.MAIN):
                    book.eq("E", f"{tag}.{test}.{label}.present", False, label in J10[tag][test], tag)
                    continue
                cells = {cell: 100 * sum(hit(x, "exact") for run in rs for x in run.values()) / sum(len(run) for run in rs)
                         for cell, rs in c.items() if rs}
                book.eq("E", f"{tag}.{test}.{label}.cells", cells, J10[tag][test][label]["cells"], tag)

    # F. The other 180 matches: rv30_s.measures' H1 point on test_rest19 (r18_s.spec keys, r11_s.matrix, club()'s sum).
    J30 = json.load(open(HERE / "rv30_s.json"))["new_180"]["h1"]["models"]
    p30 = str(res / "rv30" / "prompts" / "test_rest19.jsonl")
    for tag in ("l31i", "l3i", "mi", "g2i", "g3i", "l70i"):
        u = ("post24_real", "post24_fake") if tag == "l70i" else ("unknown_real", "unknown_fake")
        load = lambda cell: [{r["match"]: r for r in rn.load_rows(res / "rv30" / "results" / tag / f"{cell}_s{s}__test_rest19.json", p30, unbold)}
                             for s in (42, 43, 44, 45, 46)]
        terms = [(1, load("known_real")), (-1, load("known_fake")), (-1, load(u[0])), (1, load(u[1]))]
        allruns = [r for _, rs in terms for r in rs]
        keys = sorted(set.intersection(*(set(r) for r in allruns)))
        S = [(cf, np.array([[hit(r[k], "exact") for k in keys] for r in rs], dtype=float)) for cf, rs in terms]
        point = 100 * float(sum(cf * m.mean() for cf, m in S))
        book.eq("F", f"{tag}.new_180.h1.point", point, J30[tag]["point"], tag)
        book.eq("F", f"{tag}.new_180.h1.n", len(keys), J30[tag]["n"]["test_rest19"], tag)
    # H2 on the other 180 (the names gain, real Premier League arm, ten models; seeds as recorded in rv30_s.json), with
    # r18_s.spec's keys: each season keeps the matches every term on it shares.
    J30b = json.load(open(HERE / "rv30_s.json"))["new_180"]["h2"]["models"]
    for tag, e in J30b.items():
        terms = []
        for cf, t in ((1, "test_rest19"), (-1, "test_rest19_mask"), (-1, "test_rest25"), (1, "test_rest25_mask")):
            terms.append((cf, t.replace("_mask", ""), [{r["match"]: r for r in rn.load_rows(
                res / "rv30" / "results" / tag / f"known_real_s{s}__{t}.json", str(res / "rv30" / "prompts" / f"{t}.jsonl"), unbold)}
                for s in e["seeds"]]))
        keys = {b: sorted(set.intersection(*(set(r) for _, bb, rs in terms if bb == b for r in rs))) for b in ("test_rest19", "test_rest25")}
        S = [(cf, np.array([[hit(r[k], "exact") for k in keys[b]] for r in rs], dtype=float)) for cf, b, rs in terms]
        point = 100 * float(sum(cf * m.mean() for cf, m in S))
        book.eq("F", f"{tag}.new_180.h2.point", point, e["point"], tag)
        book.eq("F", f"{tag}.new_180.h2.n", {b: len(k) for b, k in keys.items()}, e["n"], tag)

    # G. The rv29b gate (Qwen2.5-7B planted with 97 scores): counts recomputed by the gate script from the restored answers.
    spec = importlib.util.spec_from_file_location("rv29b_gate", ROOT / "rerun" / "rv29" / "rv29b_gate.py")
    gate_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gate_mod)
    q = res / "rv29" / "results" / "q7i"
    pr7 = ROOT / "rerun" / "r7f2" / "prompts"
    for form, rec in (("plain", "gate_d10.json"), ("chat", "gate_chat_d10.json")):
        a = argparse.Namespace(split=restore / "data" / "prompts_rv29" / "planted_split.json",
                               before19=q / "before" / f"before_{form}__gen_probe_test_known19.json",
                               before25=q / "before" / f"before_{form}__gen_probe_test_known25.json",
                               after19=q / "after_d10" / f"after_{form}__gen_probe_test_known19.json",
                               after25=q / "after_d10" / f"after_{form}__gen_probe_test_known25.json",
                               truth19=pr7 / "test_known19.jsonl", truth25=pr7 / "test_known25.jsonl")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            gate_mod.gate(a)
        got = json.loads(buf.getvalue().strip().splitlines()[-1])
        book.eq("G", f"q7i.{form}.gate_record", got, json.load(open(q / rec)), "q7i")
        read_files.update(Path(x).resolve() for x in (a.split, a.before19, a.before25, a.after19, a.after25, q / rec))
        if form == "plain":
            for key, v in (("rv29.g0", "before_2019_20"), ("rv29.g0.pl", "before_planted_half"), ("rv29.g0.un", "before_unplanted_half"),
                           ("rv29.pl.after", "after_planted_half"), ("rv29.un.before", "before_unplanted_half"),
                           ("rv29.un.after", "after_unplanted_half"), ("rv29.k25.before", "before_2025_26"), ("rv29.k25.after", "after_2025_26")):
                book.eq("G-macro", key, str(got[v]), M.get(key), "q7i")
        else:
            for k, x in (("pl", "planted_half"), ("un", "unplanted_half"), ("k25", "2025_26")):
                for when in ("before", "after"):
                    key = f"rv29.chat.{k}.{when}"
                    book.eq("G-macro", key, str(got[f"{when}_{x}"]), M.get(key), "q7i")

    # N. Negative controls, in memory only: Llama-3.1-8B, known real, seed 42, names shown, 2019-20.
    def drop_hits(runs, n):
        runs = copy.deepcopy(runs)
        for k in [k for k, r in runs[0].items() if r["g"] == r["gt"]][:n]:
            runs[0][k]["g"] = (runs[0][k]["gt"][0] + 1, runs[0][k]["gt"][1])
        return runs

    rs3 = drop_hits(keep["runs"], 1)  # three seeds: r8_h1.json's float
    sums = [rn.summary(list(r.values())) for r in rs3]
    changed3 = sum(s["exact"]["rate"] for s in sums) / len(sums)
    rs5 = drop_hits(five_runs("l31i", "known_real", "test_known19"), 2)  # five seeds: the printed macro and r10_s.json
    changed5 = run_rate(rs5, "exact")
    neg = {"r8_h1_json_float_changes": changed3 != J1["l31i"]["tests"]["test_known19"]["known_real"]["mean"]["exact"],
           "r10_s_json_float_changes": changed5 != J10["l31i"]["test_known19"]["5"]["cells"]["known_real"],
           "macro_changes": f"{changed5:.1f}" != M["h1.l31i.k19.kr.ex"],
           "original_macro": M["h1.l31i.k19.kr.ex"], "changed_macro": f"{changed5:.1f}"}
    summary["negative_control"] = neg

    # Coverage: how many restored files a value check read, by category of the manifest (the rest are checked by MD5 only).
    man = [l.rstrip("\n").split("\t") for l in open(restore / "RESTORE_MANIFEST.tsv") if not l.startswith("#")][1:]
    cov = {}
    for kind, rel, _b, _m, cat, _src in man:
        if kind.startswith("restored"):
            x = cov.setdefault(cat, [0, 0])
            x[0] += 1
            x[1] += (restore / rel).resolve() in read_files
    summary["coverage"] = {c: {"restored": a, "read_by_a_value_check": b} for c, (a, b) in sorted(cov.items())}

    # Report.
    names = {"l31i": "Llama-3.1-8B", "l3i": "Llama-3-8B", "mi": "Mistral-7B", "g2i": "Gemma-2-9B", "g3i": "Gemma-3-12B",
             "q7i": "Qwen2.5-7B", "q14i": "Qwen2.5-14B", "q3": "Qwen3-8B", "l70i": "Llama-3.1-70B", "o7i": "OLMo-2-7B"}
    print("A  core macros h1.<model>.<k19|k25|k19m|k25m>.<kr|kf|ur|uf>.<ex|rf|sf>, by model (compared, equal, seeds per cell):")
    per_model = {}
    for tag in r8_h1.MODELS:
        n, e = book.count("A", tag)
        seeds = sorted({r["got"] for r in book.rows if r["check"] == "A-seeds" and r["model"] == tag})
        per_model[tag] = {"model": names[tag], "compared": n, "equal": e, "seeds": seeds}
        print(f"   {names[tag]:13s} {n:4d} {e:4d}  seeds {seeds}")
    n, e = book.count("C-macro")
    seeds = sorted({r["got"] for r in book.rows if r["check"] == "C-seeds"})
    per_model["l70i"] = {"model": names["l70i"], "compared": n, "equal": e, "seeds": seeds}
    print(f"   {names['l70i']:13s} {n:4d} {e:4d}  seeds {seeds}  (h3.* and g1.l70i.* macros)")
    n, e = book.count("D-macro")
    per_model["o7i"] = {"model": names["o7i"], "compared": n, "equal": e, "seeds": [3]}
    print(f"   {names['o7i']:13s} {n:4d} {e:4d}  seeds [3]  (rv9.olmo.*.ex macros)")
    summary["per_model"] = per_model
    for chk, what in (("A", "core h1 macros (all eight models)"), ("A-seeds", "core h1 macros with the expected seed count"),
                      ("A+", "other h1 macros (u19/u19m tests, names-hidden training, 5-shot)"),
                      ("B", "analysis/r8_h1.json values at full precision"),
                      ("C-macro", "70B macros h3.<k19|k25|k19m|k25m>.<cell>.<metric> and g1.l70i.<test>.<pr|pf>.<metric>"),
                      ("C-seeds", "70B core macros with the expected seed count"),
                      ("C-macro+", "other 70B macros (u19/u19m tests, 5-shot)"), ("C", "analysis/r8_h3.json 2x2 at full precision"),
                      ("D-macro", "OLMo-2-7B macros rv9.olmo.*.ex"), ("D", "analysis/r22_s.json levels at full precision"),
                      ("E", "analysis/r10_s.json three- and five-seed cells"), ("F", "analysis/rv30_s.json new-180 H1 and H2 points"),
                      ("G", "rv29b gate records recomputed"), ("G-macro", "rv29.* macros")):
        n, e = book.count(chk)
        summary[chk] = {"compared": n, "equal": e}
        print(f"{chk:9s}{what}: {e} of {n} equal")
    print(f"N  negative control: two hits removed in memory -> h1.l31i.k19.kr.ex {neg['original_macro']} becomes "
          f"{neg['changed_macro']}; macro check catches it: {neg['macro_changes']}; r10_s.json float check: "
          f"{neg['r10_s_json_float_changes']}; one hit removed, r8_h1.json float check: {neg['r8_h1_json_float_changes']}")
    print("Coverage: restored files read by a value check, by category (the others are checked by MD5 only):")
    for c, (a, b) in sorted(cov.items()):
        print(f"   {c:28s} {b:5d} of {a:5d}")
    bad = book.bad()
    summary["mismatches"] = [{k: (str(v)[:200]) for k, v in r.items()} for r in bad]
    for r in bad[:40]:
        print("MISMATCH", r["check"], r["key"], "got", str(r["got"])[:120], "want", str(r["want"])[:120])
    ok = not bad and neg["macro_changes"] and neg["r10_s_json_float_changes"] and neg["r8_h1_json_float_changes"]
    summary["all_equal"] = ok
    print("RESULT:", "every recomputed value equals the paper's" if ok else "MISMATCH (see above)")
    if args.json:
        args.json.write_text(json.dumps(summary, indent=1, sort_keys=True, default=str))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
