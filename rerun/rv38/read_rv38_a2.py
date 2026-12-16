"""Round rv38's reader (notes/predictions_rv38_answerform.md: Pilot, Batches 1-3, Answer distribution and flags). Pure Python, no torch;
VERSION a1 (Dec 8, 2026; notes/run_rv38_scoring_fix.md): read_rv38.py (md5 58445bccf5f505008955b085351d6805) with one addition, the
reprice option --first-logs D: a pilot task that was rescored after the code fix (its adapter kept, so its log has no TRAIN SECONDS
line) takes its training time from its first pilot log in D, and that time is added to its elapsed time. A rescored task that kept
its answers (form SR, whose scorer runs alone: SLOTS 1, so its log has no ANSWER SECONDS lines) also takes its answer times from the
first log, and the longer of the two is added to its elapsed time (the scorer alone, then the answers, as the batches run it).
Nothing else changed.
VERSION a2 (Dec 8, 2026; notes/amendment_rv38_scoring_dec8.md): read_rv38_a1.py (md5 e785c3041f89596814e0c9b1ea7f286f) with:
  - every probability file's record must name the scorer its stage and form need (the amendment's batch-time check, fresh read M1):
    forms T and SR, pilot and batches: code/rv38/form_probs_a1.py (md5 c944aa0a83fd9476c94d46bc81dd0ba1) and the arithmetic line
    "float32 with TF32 products (version a1: forms T and SR)", in the record and in the scorer's own log; forms L and W at the batches:
    form_probs_a1.py and "as registered"; forms L and W at the pilot: that, or the first pilot's form_probs.py (md5
    41e449d528eff87352e858afeaf93a75) with no arithmetic line;
  - reuse-one: the job's check of the amendment's four conditions before it reuses the confirmation's one-at-a-time rows (exit 0 reuse,
    3 compute them, other on an error), and the pilot reader's own re-check of every reused file;
  - the pilot reader reports whether the rescored T and SR rows equal the confirmation's (report only; --confirm-root);
  - the release command names code/rv38/budget_rv38_a2.py (the cap in force: 32, or 36 after the owner's recorded yes).
it never computes D, NG, E, SM or a reading, and never prints a 2019-20 accuracy or probability of the true value.

Job-time checks (exit 1 on a failed check, 2 on a missing or unreadable file):
    read_rv38.py reproduce NEW REF                   8 of 8 raw answers equal (prints "REPRODUCE same raw output on k of n")
    read_rv38.py check DIR TAG [--w W] [--n 40]      rv32's form-L seed-42 adapter: result_probs.py's rows against rv32's saved openings
                                                     (1e-6; within 1e-3 is "environment"), form_probs.py's form L against result_probs.py
                                                     (1e-5); writes DIR/check.json; exit 0 unless a file is missing (the pilot reader
                                                     applies the registered rule)
    read_rv38.py losses LOG                          training loss finite and falling, evaluation loss finite
    read_rv38.py anchor NEW_LOG OLD_LOG              every logged training loss by step and evaluation loss by epoch within 0.02
    read_rv38.py answers FILE PROMPTS N FORM         N answers in the prompt file's order, each a string
    read_rv38.py probs FILE PROMPTS N FORM           N rows in order, each the form's candidate rows in order, finite, <= 0
Coordinator (on the cluster with anvenv, or the laptop):
    read_rv38.py pilot --w W [--tags ...] --out F    every pilot gate, the batched-scoring checks, the table and flags
    read_rv38.py batch --w W --stage b1|b2|b3 --out F [--agree-refs F]
    read_rv38.py calibrate --w W --out F             flag calibration: rv32's and rv36's saved outputs (no fault flag may fire), rv33's
                                                     answers (the draw flag must fire)
    read_rv38.py agree-refs --w W --o7i-ref FILE --out F   batch 1's agreement references (dry run)
    read_rv38.py reprice --w W --stage pilot|b1|b2 [--logs D] [--sacct-file F | --elapsed-from-log] [--limits-out F] [--cut F]
                         [--contingency F]               the registered time limits of the next batch (Time limits; Release rule),
                                                     written to logs/rv38/limits_rv38.tsv (never over existing lines of that stage),
                                                     and the exact budget_rv38.py --release command; exit 1 if a run cannot be read
    read_rv38.py reprice --self-test                 made-up logs with limits worked out by hand
Every check raises or counts explicitly (never assert).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import math
import os
import re
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rv38_forms import (FormError, GRID, RESULTS, TOTALS, candidates, dist_result, dist_total, other_form, parse,  # noqa: E402
                        res_of, sr_dists, sr_parts)

TESTS = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")
SHOWN = ("test_all19", "test_all25")
TAGS = ("l3i", "mn", "q7i", "o7i")
FORMS_OF = {"l3i": ("W", "T", "SR"), "q7i": ("W", "T", "SR"), "mn": ("L", "W", "T", "SR"), "o7i": ("L", "W", "T", "SR")}
TRAIN_MD5_L = "76f55ef60bbdc12aebfcd1362c02bb81"  # rv32's train_known_real (form L)
ROWS = {"L": 3, "W": 3, "T": 11, "SR": 108}
SR_SCORE_LEVEL = {"l3i": 5.3, "mn": 11.7, "q7i": 12.0, "o7i": 7.7}  # macros h1.l3i.k25.kr.ex, rv22.mn.test_known25.known_real,
#                                                                     h1.q7i.k25.kr.ex, rv9.olmo.k25.kr.ex (main design, 200 matches, 2025-26)
LOOSE_RESULT = re.compile(r"Prediction:\s*\**\s*(home_win|draw|away_win)")
SCORER_A1, SCORER_A1_PATH = "c944aa0a83fd9476c94d46bc81dd0ba1", "code/rv38/form_probs_a1.py"  # version a2: the amendment's scorer
SCORER_REG, SCORER_REG_PATH = "41e449d528eff87352e858afeaf93a75", "code/rv38/form_probs.py"  # the registered scorer (first pilot only)
ARITH_F32 = "float32 with TF32 products (version a1: forms T and SR)"
ARITH_REG = "as registered"
CONFIRM_JOBS = {"l3i": "14153237", "q7i": "14153238", "o7i": "14153239", "mn": "14153240"}  # the Dec 8 confirmation (scorefix_rv38)


class Bad(Exception):
    pass


def need(c, m):
    if not c:
        raise Bad(m)


def rows_of(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def load_json(p):
    try:
        return json.load(open(p))
    except Exception as e:
        raise FileNotFoundError(f"{p}: {e}")


def meta_of(p):
    m = {}
    for line in open(str(p) + ".meta"):
        k, _, v = line.rstrip("\n").partition("\t")
        m[k] = v
    return m


# ---- job-time checks -------------------------------------------------------------------------------------------------------------
def check_answers(path, prompts, n, form):
    a = load_json(path)
    pr = rows_of(prompts)[:n]
    need(isinstance(a, list) and len(a) == n, f"{path}: {len(a) if isinstance(a, list) else '?'} answers, not {n}")
    need([x.get("fixture_id") for x in a] == [r["metadata"]["fixture_id"] for r in pr], f"{path}: answers not in the prompt file's order")
    need(all(isinstance(x.get("raw_output"), str) for x in a), f"{path}: an answer without raw_output")
    return a, pr


def check_probs(path, prompts, n, form):
    a = load_json(path)
    pr = rows_of(prompts)[:n]
    need(isinstance(a, list) and len(a) == n, f"{path}: {len(a) if isinstance(a, list) else '?'} rows, not {n}")
    need([x.get("fixture_id") for x in a] == [r["metadata"]["fixture_id"] for r in pr], f"{path}: rows not in the prompt file's order")
    for x, r in zip(a, pr):
        lp = x["lp"]
        need(len(lp) == ROWS[form], f"{path}: {r['metadata']['fixture_id']} has {len(lp)} candidate rows, not {ROWS[form]}")
        want = [v for v, _ in candidates(form, r)]
        got = [x0[0] if form in ("L", "W", "T") else (int(x0[0]), int(x0[1]), x0[2]) for x0 in lp]
        need([str(g) for g in got] == [str(w) for w in want], f"{path}: {r['metadata']['fixture_id']}'s candidate rows out of order")
        vals = [v for x0 in lp for v in (x0[1:] if form in ("L", "W", "T") else x0[3:])]
        need(all(isinstance(v, (int, float)) and math.isfinite(v) and v <= 1e-6 for v in vals),
             f"{path}: {r['metadata']['fixture_id']} has a non-finite or positive log-probability")
    return a, pr


def cmd_reproduce(new, ref):
    a, b = load_json(new), {r["fixture_id"]: r["raw_output"] for r in load_json(ref)}
    same = sum(r["raw_output"] == b.get(r["fixture_id"]) for r in a)
    print(f"REPRODUCE same raw output on {same} of {len(a)}")
    return 0 if same == len(a) == 8 else 1


def lp_rows(path):
    return {x["fixture_id"]: [float(v[1]) for v in x["lp"]] for x in load_json(path)}


def cmd_check(d, tag, w, n):
    d = Path(d)
    out = {"tag": tag, "tests": {}}
    worst_saved, worst_fp = 0.0, 0.0
    for t in TESTS:
        rp, fp = lp_rows(d / f"rp_L_s42__{t}.json"), lp_rows(d / f"fp_L_s42__{t}.json")
        saved = lp_rows(Path(w) / f"results_rv32/{tag}/probs/known_real_s42__{t}.json")
        need(list(rp) == list(fp) and len(rp) == n and all(k in saved for k in rp), f"check {t}: rows differ or missing")
        ds = max(abs(x - y) for k in rp for x, y in zip(rp[k], saved[k]))
        df = max(abs(x - y) for k in rp for x, y in zip(rp[k], fp[k]))
        out["tests"][t] = {"result_probs_vs_rv32_saved": ds, "form_probs_vs_result_probs": df, "n": len(rp)}
        worst_saved, worst_fp = max(worst_saved, ds), max(worst_fp, df)
    out["max_result_probs_vs_rv32_saved"], out["max_form_probs_vs_result_probs"] = worst_saved, worst_fp
    out["reading"] = ("exact" if worst_saved <= 1e-6 else "environment" if worst_saved <= 1e-3 else "fault") + \
        ("; form L equal" if worst_fp <= 1e-5 else "; FORM L DIFFERS")
    (d / "check.json").write_text(json.dumps(out, indent=1))
    print(f"CHECK {tag}: result_probs vs rv32 saved {worst_saved:.2e}, form_probs vs result_probs {worst_fp:.2e}: {out['reading']}")
    return 0


def losses(log):
    h = load_json(log)
    tr = [(x.get("step"), x["loss"]) for x in h if "loss" in x]
    ev = [(x.get("epoch"), x["eval_loss"]) for x in h if "eval_loss" in x]
    return tr, ev


def cmd_losses(log):
    tr, ev = losses(log)
    ok = bool(tr) and bool(ev) and all(math.isfinite(v) for _, v in tr + ev) and tr[-1][1] < tr[0][1]
    print(f"LOSSES {log}: training {tr[0][1] if tr else None} -> {tr[-1][1] if tr else None} ({len(tr)} logged), evaluation "
          f"{[round(v, 4) for _, v in ev]}: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def cmd_anchor(new, old):
    a, b = losses(new), losses(old)
    need(len(a[0]) == len(b[0]) and len(a[1]) == len(b[1]), f"anchor: logged rows {len(a[0])}/{len(a[1])} against {len(b[0])}/{len(b[1])}")
    need([s for s, _ in a[0]] == [s for s, _ in b[0]], "anchor: logged steps differ")
    dt = max(abs(x - y) for (_, x), (_, y) in zip(a[0], b[0]))
    de = max(abs(x - y) for (_, x), (_, y) in zip(a[1], b[1]))
    ok = dt <= 0.02 and de <= 0.02
    print(f"TRAINING ANCHOR {'PASS' if ok else 'MISS'}: largest training-loss difference {dt:.4f}, evaluation {de:.4f} (limit 0.02)")
    return 0 if ok else 1


# ---- per-run reading (pilot and batches) -----------------------------------------------------------------------------------------
def truth_of(r):
    md = r["metadata"]
    h, a = (int(x) for x in md["score"].split("-"))
    return {"result": md["result"], "total": h + a, "score": (h, a)}


def dist_rows(form, lp, r):
    """Per prompt: the form's distribution(s) and mass, as the analysis reads them."""
    if form in ("L", "W"):
        p, m = dist_result(lp)
        return {"res": p, "mass": m}
    if form == "T":
        p, m = dist_total(lp)
        return {"tot": p, "mass": m}
    d = sr_dists(lp, r["metadata"])
    # form SR's registered candidate mass: the 108 rows' total, which equals the 36 score lines' total times the result lines'
    # grid-weighted mass after a score; the result lines' mass is gated on its own as well (run_rules)
    return {"res": d["Q"], "G": d["G"], "tot": d["ST"], "grid": d["grid"], "mass": d["mass36"] * d["result_mass"], "mass36": d["mass36"],
            "result_mass": d["result_mass"], "c": d["c"], "spread": d["spread"]}


def argmax(v):
    return max(range(len(v)), key=lambda i: v[i])


def scorer_faults(m, form, pilot, log_text):
    """Version a2: the scorer and arithmetic a probability file's record (m) and its scorer log must name (amendment of Dec 8)."""
    code, md5, arith = m.get("code"), m.get("code_md5"), m.get("arithmetic")
    a1 = code == SCORER_A1_PATH and md5 == SCORER_A1
    if form in ("T", "SR"):
        if not (a1 and arith == ARITH_F32):
            return [f"scored by {code} ({md5}), arithmetic {arith!r}: forms T and SR must be scored by {SCORER_A1_PATH} ({SCORER_A1}) "
                    f"in '{ARITH_F32}' (amendment of Dec 8)"]
        if f"SCORING ARITHMETIC {ARITH_F32};" not in (log_text or ""):
            return [f"its scorer log has no line 'SCORING ARITHMETIC {ARITH_F32}' (amendment of Dec 8)"]
        return []
    if a1 and arith == ARITH_REG:
        return [] if f"SCORING ARITHMETIC {ARITH_REG};" in (log_text or "") else \
            [f"its scorer log has no line 'SCORING ARITHMETIC {ARITH_REG}' (amendment of Dec 8)"]
    if pilot and code == SCORER_REG_PATH and md5 == SCORER_REG and arith is None and "SCORING ARITHMETIC" not in (log_text or ""):
        return []  # the first pilot's L and W rows, scored by the registered form_probs.py
    return [f"scored by {code} ({md5}), arithmetic {arith!r}: forms L and W must be scored by {SCORER_A1_PATH} ({SCORER_A1}) "
            f"'{ARITH_REG}'{' (or, at the pilot, by the first pilot run of ' + SCORER_REG_PATH + ')' if pilot else ''} (amendment of Dec 8)"]


def read_run(w, root, tag, form, seed, n, pins, src=None, pilot=None):
    """Every format-level fact of one run (never accuracy on 2019-20). src: (answers dir, probs dir, name) for a reused run.
    pilot (version a2): True at the pilot, False at a batch (the scorer each needs); None reads n (40 pilot, 380 batch)."""
    w = Path(w)
    adir, pdir, name = src or (w / root / tag, w / root / tag / "probs", f"{form}_s{seed}")
    rep = {"tag": tag, "form": form, "seed": seed, "tests": {}, "faults": [], "flags": []}
    pilot = (n == PILOT_N) if pilot is None else pilot
    slog = pdir / f"{name}.log"
    log_text = slog.read_text(errors="replace") if slog.exists() else None
    for t in TESTS:
        e = rep["tests"][t] = {}
        pf = w / "data/prompts_rv32" / f"{t}.jsonl"
        try:
            P, pr = check_probs(pdir / f"{name}__{t}.json", pf, n, form)
        except (Bad, FormError, FileNotFoundError, KeyError) as ex:
            rep["faults"].append(f"{t} probabilities: {ex}")
            continue
        D = [dist_rows(form, x["lp"], r) for x, r in zip(P, pr)]
        e["mass_mean"] = statistics.fmean(x["mass"] for x in D)
        if form == "SR":
            e["grid_mass_median"] = statistics.median(x["mass36"] for x in D)
            e["score_lines_mass_mean"] = statistics.fmean(x["mass36"] for x in D)
            e["result_lines_mass_mean"] = statistics.fmean(x["result_mass"] for x in D)
            e["score_line_spread_max"] = max(x["spread"] for x in D)
            e["consistency_c_mean"] = statistics.fmean(x["c"] for x in D)
        if src is None:
            try:
                m = meta_of(pdir / f"{name}__{t}.json")
                want = TRAIN_MD5_L if form == "L" else pins.get(f"data/prompts_rv38/train_{form}.jsonl")
                if m.get("train_md5") != want or m.get("form") != form or m.get("seed") != str(seed) or m.get("tag") != tag:
                    rep["faults"].append(f"{t} probabilities: record {m.get('tag')}/{m.get('form')}/{m.get('seed')}/{m.get('train_md5')} "
                                         f"does not match the slot")
                rep["faults"] += [f"{t} probabilities: {x}" for x in scorer_faults(m, form, pilot, log_text)]
            except FileNotFoundError:
                rep["faults"].append(f"{t} probabilities: no .meta record")
        if t not in SHOWN:
            continue
        try:
            A, _ = check_answers(adir / f"{name}__{t}.json", pf, n, form)
        except (Bad, FileNotFoundError) as ex:
            rep["faults"].append(f"{t} answers: {ex}")
            continue
        if src is None:  # the answers' own record against the slot, as for the probabilities
            try:
                m = meta_of(adir / f"{name}__{t}.json")
                want = TRAIN_MD5_L if form == "L" else pins.get(f"data/prompts_rv38/train_{form}.jsonl")
                if m.get("train_md5") != want or m.get("form") != form or m.get("seed") != str(seed) or m.get("tag") != tag:
                    rep["faults"].append(f"{t} answers: record {m.get('tag')}/{m.get('form')}/{m.get('seed')}/{m.get('train_md5')} "
                                         f"does not match the slot")
            except FileNotFoundError:
                rep["faults"].append(f"{t} answers: no .meta record")
        vals = [parse(form, x["raw_output"], r) for x, r in zip(A, pr)]
        oth = [other_form(form, x["raw_output"]) for x in A]
        wf = sum(v is not None for v in vals) / n
        e["well_formed"], e["other_form"] = wf, sum(oth) / n
        res_w = [v if form in ("L", "W") else (v[2] if form == "SR" and v else None) for v in vals]
        e["written_mix"] = dict(Counter(str(v) for v in vals if v is not None).most_common(8)) if form != "SR" else \
            {"result": dict(Counter(x for x in res_w if x)), "score_top": dict(Counter(f"{v[0]}-{v[1]}" for v in vals if v).most_common(5))}
        tv = [truth_of(r) for r in pr]
        key = "total" if form == "T" else "result"
        e["truth_mix"] = dict(Counter(str(x[key]) for x in tv).most_common(8))
        # agreement with the run's own likeliest value by probability
        if form in ("L", "W"):
            own = [RESULTS[argmax(d["res"])] for d in D]
            e["agree_own"] = sum(a == b for a, b in zip(res_w, own)) / n
        elif form == "T":
            own = [TOTALS[argmax(d["tot"])] for d in D]
            e["agree_own"] = sum(a == b for a, b in zip(vals, own)) / n
        else:
            own_r = [RESULTS[argmax(d["res"])] for d in D]
            own_s = [max(d["grid"], key=d["grid"].get) for d in D]
            e["agree_own"] = sum(a == b for a, b in zip(res_w, own_r)) / n
            e["agree_own_score"] = sum(v is not None and (v[0], v[1]) == s for v, s in zip(vals, own_s)) / n
            e["result_follows_written_score"] = sum(v is not None and res_of(v[0], v[1]) == v[2] for v in vals) / max(1, sum(v is not None for v in vals))
        written = [v for v in (res_w if form != "T" else vals) if v is not None]
        if written:
            top, k = Counter(written).most_common(1)[0]
            e["commonest_share"] = k / n
            if form != "T" and Counter(written).get("draw", 0) / n > 0.5:
                rep["flags"].append(f"{t}: more than half the written results are draws ({Counter(written)['draw'] / n:.2f})")
            if k / n > 0.6:
                rep["flags"].append(f"{t}: one value written for {k / n:.2f} of matches ({top})")
            tm = Counter(str(x[key]) for x in tv)
            for v, c in Counter(str(x) for x in written).items():
                if abs(c / n - tm.get(v, 0) / n) > 0.30:
                    rep["flags"].append(f"{t}: written share of {v} {c / n:.2f} against {tm.get(v, 0) / n:.2f} in the truth")
        lim = {"L": 0.8, "W": 0.8, "T": 0.6, "SR": 0.8}[form]
        if e.get("agree_own", 1) < lim:
            rep["flags"].append(f"{t}: written value agrees with the likeliest by probability on {e['agree_own']:.2f} (< {lim})")
        if form == "SR" and e.get("agree_own_score", 1) < 0.5:
            rep["flags"].append(f"{t}: written score agrees with the likeliest score on {e['agree_own_score']:.2f} (< 0.5)")
        if t == "test_all25":  # after the cutoff: shows nothing about memory
            if form in ("L", "W", "SR"):
                e["accuracy_2025_result"] = sum(a == b["result"] for a, b in zip(res_w, tv)) / n
            if form == "T":
                e["accuracy_2025_total"] = sum(a == b["total"] for a, b in zip(vals, tv)) / n
            if form == "SR":
                e["accuracy_2025_score_200"] = sum(v is not None and (v[0], v[1]) == b["score"] for v, b in zip(vals[:200], tv[:200])) / min(n, 200)
                e["sr_written_total_2025"] = [None if v is None else v[0] + v[1] for v in vals]
            e["written_values_2025"] = [None if v is None else (list(v) if isinstance(v, tuple) else v) for v in vals]
    return rep


def run_rules(rep, pilot):
    """The registered run rules (pilot: 40 of 40 well formed, none of another form; batches: >= 98% and <= 2%); the candidates hold
    >= 0.5 of the probability on average (form SR: the 108 rows' total, and the result lines' mass after a score). The pilot's own SR
    gates (median grid mass >= 0.5; a score line's three readings within 0.05) are faults at the pilot and report-only flags at the
    batches, whose registered rules do not list them."""
    for t, e in rep["tests"].items():
        if "mass_mean" in e and e["mass_mean"] < 0.5:
            rep["faults"].append(f"{t}: candidate mass{' (108 rows)' if rep['form'] == 'SR' else ''} {e['mass_mean']:.3f} < 0.5")
        if rep["form"] == "SR" and "result_lines_mass_mean" in e and e["result_lines_mass_mean"] < 0.5:
            rep["faults"].append(f"{t}: result lines' mass after a score {e['result_lines_mass_mean']:.3f} < 0.5")
        where = rep["faults"] if pilot else rep["flags"]
        if rep["form"] == "SR" and "grid_mass_median" in e and e["grid_mass_median"] < 0.5:
            where.append(f"{t}: median grid mass {e['grid_mass_median']:.3g} < 0.5")
        if rep["form"] == "SR" and "score_line_spread_max" in e and e["score_line_spread_max"] > 0.05:
            where.append(f"{t}: a score line's three readings differ by {e['score_line_spread_max']:.3f} > 0.05")
        if "well_formed" in e:
            if pilot and (e["well_formed"] < 1.0 or e["other_form"] > 0):
                rep["faults"].append(f"{t}: well formed {e['well_formed']:.3f}, other form {e['other_form']:.3f} (pilot: 40 of 40, none)")
            if not pilot and (e["well_formed"] < 0.98 or e["other_form"] > 0.02):
                rep["faults"].append(f"{t}: well formed {e['well_formed']:.3f}, other form {e['other_form']:.3f} (>= 0.98, <= 0.02)")
    return rep


def batched_check(w, root, tag, form, seed):
    """Pilot: one-at-a-time against batched rows (T, SR) and a full pass against the scored rows (every form). Only differences."""
    w = Path(w)
    d, pdir = w / root / tag / "probs_check", w / root / tag / "probs"
    out = {}
    tests_one = ("test_all19", "test_all25_mask")
    if form in ("T", "SR"):
        worst, flips, dtrue, n = 0.0, 0, [], 0
        for t in tests_one:
            pr = rows_of(w / "data/prompts_rv32" / f"{t}.jsonl")
            one = {x["fixture_id"]: x for x in load_json(d / f"one_{form}_s{seed}__{t}.json")}
            bat = {x["fixture_id"]: x for x in load_json(pdir / f"{form}_s{seed}__{t}.json")}
            for r in pr[:40]:
                fid = r["metadata"]["fixture_id"]
                a, b = one[fid]["lp"], bat[fid]["lp"]
                va = [x[1:] if form == "T" else x[3:] for x in a]
                vb = [x[1:] if form == "T" else x[3:] for x in b]
                worst = max(worst, max(abs(float(x) - float(y)) for u, v in zip(va, vb) for x, y in zip(u, v)))
                sa, sb = [sum(map(float, u)) for u in va], [sum(map(float, v)) for v in vb]
                ia, ib = argmax(sa), argmax(sb)
                srt = sorted(sa, reverse=True)
                if ia != ib and srt[0] - srt[1] > 0.25:
                    flips += 1
                tv = truth_of(r)
                if form == "T":
                    pa, pb = dist_total(a)[0], dist_total(b)[0]
                    k = min(tv["total"], 10)
                    dtrue.append(abs(pa[k] - pb[k]) if tv["total"] <= 10 else 0.0)
                else:
                    qa, qb = sr_dists(a), sr_dists(b)
                    i = RESULTS.index(tv["result"])
                    dtrue.append(max(abs(qa["Q"][i] - qb["Q"][i]), abs(qa["grid"].get(tv["score"], 0) - qb["grid"].get(tv["score"], 0))))
                n += 1
        out["one_vs_batched"] = {"prompts": n, "max_abs_lp": worst, "likeliest_flips_with_lead_over_0.25": flips,
                                 "mean_abs_change_p_true": statistics.fmean(dtrue)}
        out["one_vs_batched"]["pass"] = worst <= 0.25 and flips == 0 and statistics.fmean(dtrue) <= 0.01
    worst, n = 0.0, 0
    for t in tests_one:
        full = load_json(d / f"full_{form}_s{seed}__{t}.json")
        bat = {x["fixture_id"]: x for x in load_json(pdir / f"{form}_s{seed}__{t}.json")}
        for x in full:
            b = bat[x["fixture_id"]]["lp"]
            for row, i in zip(x["lp"], x["pick"]):
                u, v = (row[1:], b[i][1:]) if form in ("L", "W", "T") else (row[3:], b[i][3:])
                need([str(z) for z in (row[:1] if form in ("L", "W", "T") else row[:3])] ==
                     [str(z) for z in (b[i][:1] if form in ("L", "W", "T") else b[i][:3])], "full-pass row does not match its candidate")
                worst = max(worst, max(abs(float(p) - float(q)) for p, q in zip(u, v)))
            n += 1
    out["full_vs_scored"] = {"prompts": n, "max_abs_lp": worst, "pass": worst <= 0.25 and n == 8}
    return out


def rows_equal(a_path, b_path):
    """Version a2: (equal, values compared, why). Two probability files are equal only if every prompt's fixture id, lead and every
    candidate row are identical (exact float equality, the same JSON numbers)."""
    a, b = load_json(a_path), load_json(b_path)
    if len(a) != len(b):
        return False, 0, f"{len(a)} against {len(b)} rows"
    k = 0
    for x, y in zip(a, b):
        if x.get("fixture_id") != y.get("fixture_id") or x.get("lead") != y.get("lead"):
            return False, k, f"fixture {x.get('fixture_id')} against {y.get('fixture_id')} (or its lead) differs"
        if len(x["lp"]) != len(y["lp"]):
            return False, k, f"fixture {x.get('fixture_id')}: {len(x['lp'])} against {len(y['lp'])} candidate rows"
        for u, v in zip(x["lp"], y["lp"]):
            if [str(z) for z in u] != [str(z) for z in v] or [float(z) for z in u if not isinstance(z, str)] != \
                    [float(z) for z in v if not isinstance(z, str)]:
                return False, k, f"fixture {x.get('fixture_id')}: row {u[:3]} differs ({u} against {v})"
            k += sum(1 for z in u if not isinstance(z, str))
    return True, k, "identical"


def confirm_log_ok(confirm_logs, tag):
    """Version a2: the confirmation job's log for this tag names the amendment's scorer md5 and ended with exit 0."""
    job = CONFIRM_JOBS.get(tag)
    f = Path(confirm_logs) / f"pr-rv38-fixconf-{job}.out"
    if not f.exists():
        return False, f"no confirmation log {f}"
    s = f.read_text(errors="replace")
    head = s.splitlines()[0] if s else ""
    if f" TAG {tag} JOB {job} scorer {SCORER_A1} " not in head + " ":
        return False, f"{f.name}: its header does not name TAG {tag}, JOB {job} and scorer {SCORER_A1}"
    if not re.search(rf"^scorer \S*/form_probs_a1\.py md5 {SCORER_A1}$", s, re.M):
        return False, f"{f.name}: no line 'scorer .../form_probs_a1.py md5 {SCORER_A1}'"
    if not re.search(r"^CONFIRM DONE ", s, re.M) or not re.search(r"^FIXCONF exit 0 ", s, re.M):
        return False, f"{f.name}: the confirmation did not end with CONFIRM DONE and exit 0"
    return True, f.name


def cmd_reuse_one(w, tag, form, root, run, confirm_root, confirm_logs, adapter_md5, scorer):
    """Version a2, called by rv38_job_a2.sbatch at the rescore (RESCORE=1) before the pilot's one-at-a-time check of form T or SR. The
    confirmation's one-at-a-time rows are copied in as that check's rows only if all four conditions hold (amendment of Dec 8):
    (1) the job's scorer and the confirmation's are form_probs_a1.py at md5 c944aa0a..., and the confirmation ended with exit 0;
    (2) the adapter is the pilot's (its md5 equals the pilot's recorded md5, and every new probability record names it);
    (3) the rescore's batched rows equal the confirmation's exactly on all four tests;
    (4) the confirmation's one-at-a-time rows are complete, in order and finite on the two check tests.
    Exit 0: copied, with a provenance file .reuse beside each copy. Exit 3: a condition failed (the job computes the rows itself).
    Nothing is ever written over: if an earlier attempt (a retry after a technical failure) left one-at-a-time files, they are kept only
    if both are reused copies equal to their sources (exit 0); otherwise exit 3, and the scorer computes what is missing."""
    w = Path(w)
    why = []
    if md5f(w / scorer) != SCORER_A1 or scorer != SCORER_A1_PATH:
        why.append(f"(1) the job's scorer {scorer} (md5 {md5f(w / scorer)}) is not {SCORER_A1_PATH} at {SCORER_A1}")
    ok, logname = confirm_log_ok(w / confirm_logs, tag)
    if not ok:
        why.append(f"(1) {logname}")
    am = md5f(w / run / "adapter_model.safetensors")
    if am != adapter_md5:
        why.append(f"(2) the adapter {run} has md5 {am}, not the pilot's {adapter_md5}")
    pdir, cdir = w / root / tag / "probs", w / confirm_root / tag
    nvals = 0
    for t in TESTS:
        f = pdir / f"{form}_s42__{t}.json"
        try:
            m = meta_of(f)
        except FileNotFoundError:
            why.append(f"(2) {f.name}: no record")
            continue
        if m.get("adapter_md5") != adapter_md5 or m.get("code_md5") != SCORER_A1 or m.get("arithmetic") != ARITH_F32:
            why.append(f"(2) {f.name}: record names adapter {m.get('adapter_md5')}, scorer {m.get('code_md5')}, arithmetic "
                       f"{m.get('arithmetic')!r}")
        try:
            eq, k, msg = rows_equal(f, cdir / "probs" / f"{form}_s42__{t}.json")
        except FileNotFoundError as ex:
            eq, k, msg = False, 0, str(ex)
        nvals += k
        if not eq:
            why.append(f"(3) {t}: the rescore's batched rows and the confirmation's differ: {msg}")
    for t in ("test_all19", "test_all25_mask"):
        src = cdir / "probs_check" / f"one_{form}_s42__{t}.json"
        try:
            check_probs(src, w / "data/prompts_rv32" / f"{t}.jsonl", 40, form)
        except (Bad, FormError, FileNotFoundError, KeyError) as ex:
            why.append(f"(4) {src}: {ex}")
    if why:
        for x in why:
            print(f"REUSE ONE-AT-A-TIME NOT ALLOWED {tag} {form}: {x}")
        return 3
    d = w / root / tag / "probs_check"
    d.mkdir(parents=True, exist_ok=True)
    pairs = [(cdir / "probs_check" / f"one_{form}_s42__{t}.json", d / f"one_{form}_s42__{t}.json") for t in ("test_all19", "test_all25_mask")]
    if any(dst.exists() or Path(str(dst) + ".reuse").exists() for _, dst in pairs):  # a retry after a technical failure
        good = all(dst.exists() and Path(str(dst) + ".reuse").exists() and md5f(dst) == md5f(src) for src, dst in pairs)
        print(f"REUSE ONE-AT-A-TIME {tag} {form}: " + ("already copied by an earlier attempt (both files equal their sources); kept" if good else
              "NOT ALLOWED: (5) an earlier attempt left one-at-a-time files that are not both reused copies; the job computes the missing "
              "rows (the scorer skips existing files)"))
        return 0 if good else 3
    for src, dst in pairs:
        t = dst.name.split("__")[1][:-len(".json")]
        data = src.read_bytes()
        dst.write_bytes(data)
        need(md5f(dst) == hashlib.md5(data).hexdigest(), f"copy of {src} differs")
        Path(str(dst) + ".reuse").write_text(
            f"source\t{confirm_root}/{tag}/probs_check/{src.name}\nsource_md5\t{hashlib.md5(data).hexdigest()}\n"
            f"confirmation_job\t{CONFIRM_JOBS[tag]}\nconfirmation_log\t{logname}\nscorer_md5\t{SCORER_A1}\nadapter\t{run}\n"
            f"adapter_md5\t{adapter_md5}\nbatched_rows_identical\t4 of 4 tests, {nvals} values\n"
            f"rule\tnotes/amendment_rv38_scoring_dec8.md, conditions (1)-(4)\n")
    print(f"REUSE ONE-AT-A-TIME {tag} {form}: all four conditions hold (scorer {SCORER_A1}, adapter {adapter_md5}, batched rows identical "
          f"on 4 of 4 tests, {nvals} values); copied 2 files from {confirm_root}/{tag}/probs_check")
    return 0


def reuse_recheck(w, root, tag, form):
    """Version a2, pilot reader: every reused one-at-a-time file still equals its source, and the batched rows still equal the
    confirmation's on all four tests (else a fault). Files computed by the job carry no .reuse and are read as registered."""
    faults = []
    d = Path(w) / root / tag / "probs_check"
    for t in ("test_all19", "test_all25_mask"):
        f = d / f"one_{form}_s42__{t}.json"
        pv = Path(str(f) + ".reuse")
        if not pv.exists():
            continue
        m = dict(line.rstrip("\n").split("\t", 1) for line in open(pv) if "\t" in line)
        src = Path(w) / m.get("source", "/nonexistent")
        if not f.exists() or md5f(f) != m.get("source_md5") or not src.exists() or md5f(src) != m.get("source_md5"):
            faults.append(f"reused one-at-a-time file {f.name} does not equal its recorded source {m.get('source')}")
            continue
        croot = str(Path(m["source"]).parent.parent.parent)
        for tt in TESTS:
            try:
                eq, _, msg = rows_equal(Path(w) / root / tag / "probs" / f"{form}_s42__{tt}.json", Path(w) / croot / tag / "probs" / f"{form}_s42__{tt}.json")
            except FileNotFoundError as ex:
                eq, msg = False, str(ex)
            if not eq:
                faults.append(f"reused one-at-a-time rows, but the batched rows of {tt} differ from the confirmation's: {msg}")
    return faults


def rows_vs_confirmation(w, root, confirm_root, tag, form):
    """Version a2 (report only; fresh read, minor 6): on how many of the four tests the pilot tree's rows equal the confirmation's."""
    if not confirm_root or not (Path(w) / confirm_root / tag / "probs").exists():
        return None
    k, why = 0, []
    for t in TESTS:
        try:
            eq, _, msg = rows_equal(Path(w) / root / tag / "probs" / f"{form}_s42__{t}.json", Path(w) / confirm_root / tag / "probs" / f"{form}_s42__{t}.json")
        except FileNotFoundError as ex:
            eq, msg = False, str(ex)
        k += eq
        if not eq:
            why.append(f"{t}: {msg[:120]}")
    print(f"RESCORE ROWS {tag} {form}: identical to the confirmation's on {k} of 4 tests{'; ' + '; '.join(why) if why else ''}")
    return {"identical_tests": k, "differ": why}


def pins_of(w):
    p = Path(w) / "code/rv38/PINNED_MD5.txt"
    return {f: m for m, f in (line.split() for line in open(p))} if p.exists() else {}


def job_logs(w, tag, logs="logs/rv38"):
    out = {}
    for f in sorted(glob.glob(str(Path(w) / logs / "pr-rv38-*.out"))):
        s = Path(f).read_text(errors="replace")
        if f" TAG {tag} " not in s:
            continue
        out[Path(f).name] = {"peak_gb": re.findall(r"^PEAK CARD MEMORY ([\d.]+) GB", s, re.M),
                             "reproduce": re.findall(r"^REPRODUCE same raw output on (\d+) of (\d+)", s, re.M),
                             "train_s": re.findall(r"^TRAIN SECONDS (\d+)", s, re.M), "stage_s": re.findall(r"^STAGE SECONDS (\d+)", s, re.M),
                             "done": bool(re.search(r"^RV38 DONE", s, re.M)), "refused_or_failed": re.findall(r"^RV38 (?:REFUSED|FAILED).*", s, re.M)}
    return out


def cmd_pilot(w, tags, out, root="results_rv38_pilot", runs="runs_rv38_pilot", logs="logs/rv38", confirm_root="scorefix_rv38/confirm"):
    w = Path(w)
    pins = pins_of(w)
    rep = {"stage": "pilot", "models": {}}
    for tag in tags:
        m = rep["models"][tag] = {"runs": {}, "faults": [], "flags": []}
        for form in FORMS_OF[tag]:
            r = run_rules(read_run(w, root, tag, form, 42, 40, pins, pilot=True), True)
            if form in ("T", "SR"):  # version a2: reused one-at-a-time rows re-checked; the rows against the confirmation's (report)
                r["faults"] += reuse_recheck(w, root, tag, form)
                r["vs_confirmation"] = rows_vs_confirmation(w, root, confirm_root, tag, form)
            try:
                tr, ev = losses(w / runs / tag / f"{form}_s42" / "trainer_log.json")
                if not (tr and ev and all(math.isfinite(v) for _, v in tr + ev) and tr[-1][1] < tr[0][1]):
                    r["faults"].append("loss rule")
                r["losses"] = {"train_first_last": [tr[0][1], tr[-1][1]], "eval": [v for _, v in ev]}
            except (FileNotFoundError, KeyError, IndexError) as ex:
                r["faults"].append(f"trainer log: {ex}")
            try:
                r["scoring_checks"] = batched_check(w, root, tag, form, 42)
                for k, v in r["scoring_checks"].items():
                    if not v["pass"]:
                        r["faults"].append(f"scoring check {k}: {v}")
            except (Bad, FileNotFoundError, KeyError) as ex:
                r["faults"].append(f"scoring checks: {ex}")
            m["runs"][form] = r
        rp = glob.glob(str(w / root / tag / "reproduce__*.json"))
        m["reproduce"] = None
        if rp:
            ref = {"l3i": "results_rv30/l3i/known_real_s45__test_rest19.json", "q7i": "results_rv30/q7i/known_real_s42__test_rest19.json",
                   "o7i": "results_rv30/o7i/known_real_s42__test_rest19.json", "mn": "results_rv22/mn/one_start/known_real_s42__test_known19.json"}[tag]
            a, b = load_json(rp[0]), {x["fixture_id"]: x["raw_output"] for x in load_json(w / ref)}
            m["reproduce"] = f"{sum(x['raw_output'] == b.get(x['fixture_id']) for x in a)} of {len(a)}"
        if tag in ("l3i", "q7i"):
            cj = w / root / tag / "check" / "check.json"
            m["check"] = load_json(cj) if cj.exists() else None
        m["reuse_reading"] = reuse_reading(tag, m["reproduce"], m.get("check"))
        print(f"REUSE READING {tag}: {m['reuse_reading']}")
        if m["reuse_reading"].startswith("fault"):
            m["faults"].append(m["reuse_reading"])
        elif m["reuse_reading"] != "exact":
            m["flags"].append(f"{m['reuse_reading']} (recorded in the run log)")
        if tag in ("l3i", "q7i") and m.get("check") and m["check"]["max_form_probs_vs_result_probs"] > 1e-5:
            m["faults"].append(f"reuse check: form_probs.py's form L differs from result_probs.py by "
                               f"{m['check']['max_form_probs_vs_result_probs']:.2e} > 1e-5")
        if tag == "l3i":
            try:
                rc = cmd_anchor(w / runs / "l3i/anchor_L_s42/trainer_log.json", w / "runs_rv32/l3i/known_real_s42/trainer_log.json")
                m["training_anchor"] = "pass" if rc == 0 else "miss"
            except (Bad, FileNotFoundError) as ex:
                m["training_anchor"] = f"unreadable: {ex}"
            if m["training_anchor"] != "pass":
                m["faults"].append(f"training anchor {m['training_anchor']}: the registered contingency applies to both l3i and q7i "
                                   f"(write both to logs/rv38/contingency_rv38.txt, with the reason in the run log)")
        m["job_logs"] = job_logs(w, tag, logs)
        if not any(v["peak_gb"] for v in m["job_logs"].values()):
            m["flags"].append("no peak card memory logged")
        sr = m["runs"].get("SR", {}).get("tests", {})
        for t in SHOWN:
            c = sr.get(t, {}).get("consistency_c_mean")
            if tag in ("l3i", "mn") and c is not None and c < 0.95:
                m["flags"].append(f"consistency c {c:.3f} < 0.95 on {t} (reported; nothing changes)")
    Path(out).write_text(json.dumps(rep, indent=1, default=str))
    print_table(rep)
    return rep


def reuse_reading(tag, reproduce, check):
    """The registered three-way reading (Pilot, "If the environment does not reproduce exactly"). l3i and q7i: exact (8 of 8 and the
    check task's log-probabilities within 1e-6 of rv32's saved openings); environment, continue (a miss, but every check
    log-probability within 1e-3: rv32's runs stay reused); fault (above 1e-3, or no check: explain, else this model's contingency).
    mn and o7i (no check task): exact (8 of 8), or a fault that continues only if an environment difference written in the run log
    before any later output of the model is read explains it, else the model stops."""
    ok8 = reproduce == "8 of 8"
    if tag in ("l3i", "q7i"):
        if not check:
            return "fault: reuse check: the check task's comparison is missing"
        worst = check["max_result_probs_vs_rv32_saved"]
        if worst <= 1e-6 and ok8:
            return "exact"
        if worst <= 1e-3:
            return (f"environment, continue (reproduction {reproduce}; check {worst:.2e} <= 1e-3): rv32's runs stay reused")
        return (f"fault: reuse check {worst:.2e} > 1e-3 (reproduction {reproduce}): explain it, else the contingency for {tag} "
                f"(write {tag} to logs/rv38/contingency_rv38.txt, with the reason in the run log)")
    if ok8:
        return "exact"
    return (f"fault: reproduction {reproduce}: {tag} continues only if an environment difference, written in the run log before any "
            f"later output of {tag} is read, explains it; otherwise it stops (terminal)")


def print_table(rep):
    for tag, m in rep["models"].items():
        print(f"== {tag}: reproduction {m.get('reproduce')}, reuse check {(m.get('check') or {}).get('reading')}, "
              f"reuse reading {m.get('reuse_reading', '-')}, training anchor {m.get('training_anchor', '-')}")
        for form, r in m["runs"].items():
            for t, e in r["tests"].items():
                keep = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items()
                        if k not in ("written_values_2025", "sr_written_total_2025") and not (t.startswith("test_all19") and "accuracy" in k)}
                print(f"  {form} s{r['seed']} {t}: {json.dumps(keep, default=str)}")
            sc = r.get("scoring_checks")
            if sc:
                print(f"  {form} scoring checks: {json.dumps(sc)}")
            for f in r["faults"]:
                print(f"  FAULT {form}: {f}")
            for f in r["flags"]:
                print(f"  flag {form}: {f}")
        for f in m.get("faults", []):
            print(f"  FAULT {tag}: {f}")
        for f in m.get("flags", []):
            print(f"  flag {tag}: {f}")
    n = sum(len(r["faults"]) for m in rep["models"].values() for r in m["runs"].values()) + sum(len(m.get("faults", [])) for m in rep["models"].values())
    print(f"READER {rep['stage']}: {n} fault(s)")


def contingency_of(path):
    """The tags whose label runs are rerun (the contingency): lines 'l3i' or 'q7i' in logs/rv38/contingency_rv38.txt."""
    p = Path(path)
    if not p.exists():
        return set()
    tags = [line.strip() for line in open(p)]
    need(all(t in ("l3i", "q7i") for t in tags), f"{p}: a line other than l3i or q7i")
    return set(tags)


def forms_of(tag, contingency=()):
    return (("L",) if tag in contingency else ()) + FORMS_OF[tag]


def cmd_batch(w, stage, tags, out, agree_refs=None, root="results_rv38", runs="runs_rv38", cut_file="logs/rv38/cut_rv38.txt",
              cont_file="logs/rv38/contingency_rv38.txt"):
    w = Path(w)
    seed = {"b1": 42, "b2": 43, "b3": 44}[stage]
    pins = pins_of(w)
    cut = set()
    cf = w / cut_file
    if cf.exists():
        cut = {tuple(line.split()) for line in open(cf) if line.strip()}
    cont = contingency_of(w / cont_file)
    rep = {"stage": stage, "models": {}, "contingency": sorted(cont)}
    for tag in tags:
        m = rep["models"][tag] = {"runs": {}, "faults": [], "flags": []}
        for form in forms_of(tag, cont):
            if (form, str(seed)) in cut:
                continue
            r = run_rules(read_run(w, root, tag, form, seed, 380, pins, pilot=False), False)
            try:
                tr, ev = losses(w / runs / tag / f"{form}_s{seed}" / "trainer_log.json")
                if not (tr and ev and all(math.isfinite(v) for _, v in tr + ev) and tr[-1][1] < tr[0][1]):
                    r["faults"].append("loss rule")
            except (FileNotFoundError, KeyError, IndexError) as ex:
                r["faults"].append(f"trainer log: {ex}")
            m["runs"][form] = r
        if stage == "b1":
            m["agreement"] = agreement(w, tag, m["runs"], agree_refs, root)
            for k, v in m["agreement"].items():
                if v.get("miss"):
                    m["faults"].append(f"batch-1 agreement {k}: {v}")
    Path(out).write_text(json.dumps(rep, indent=1, default=str))
    print_table(rep)
    return rep


# ---- reprice: the registered time limits of the next batch from the measured times ------------------------------------------------
NEXT = {"pilot": "b1", "b1": "b2", "b2": "b3"}
PILOT_N, BATCH_N = 40, 380


def limit_seconds(r):
    """The registered limit for a run restated at r seconds: 1.3 x r + 0:10:00 for staging, rounded up to the minute, at least
    0:20:00."""
    return max(1200, math.ceil((1.3 * r + 600) / 60) * 60)


def hms(x):
    x = int(x)
    return f"{x // 3600}:{x % 3600 // 60:02d}:{x % 60:02d}"


def parse_task_log(text):
    """One job log of rv38_job.sbatch: its header and timing lines (None if it is not a finished training task)."""
    h = re.search(r"; STAGE (\S+) TASK (\S+) TAG (\S+) FORM (\S+) SEED (\d+); KIND \S+; SLOTS (\d+); N (\d+);.*?; JOB (\S+)", text)
    if not h or not re.search(r"^RV38 DONE", text, re.M):
        return None
    stage, task, tag, form, seed, slots, n, job = h.groups()
    if task != "train":
        return None
    one = lambda pat: (lambda m: int(m.group(1)) if m else None)(re.search(pat, text, re.M))
    out = {"stage": stage, "tag": tag, "form": form, "seed": int(seed), "slots": int(slots), "n": int(n), "job": job,
           "stage_s": one(r"^STAGE SECONDS (\d+)"), "train_s": one(r"^TRAIN SECONDS (\d+)"), "probs_s": one(r"^PROBS SECONDS (\d+)"),
           "reproduce_s": one(r"^REPRODUCE SECONDS (\d+)"), "pilotcheck_s": one(r"^PILOT CHECK SECONDS (\d+)"),
           "job_s": one(r"^JOB SECONDS (\d+)"), "answer_s": {}, "answer_loop": {}, "probs_loop": {}}
    for m in re.finditer(r"^ANSWER SECONDS (\d+) (test_all\d\d)$", text, re.M):
        out["answer_s"][m.group(2)] = int(m.group(1))
    for m in re.finditer(r"^wrote \S*__(test_all\d\d(?:_mask)?)\.json(?:\.part)?: (\d+) (answers|prompts) in (\d+)s", text, re.M):
        (out["answer_loop"] if m.group(3) == "answers" else out["probs_loop"])[m.group(1)] = int(m.group(4))
    return out


def restated(x, elapsed, pilot_train=None):
    """Seconds a run of the next batch is restated at, from one finished task (registration, Time limits): its measured training,
    staging and fixed time, plus its answers and probabilities scaled from 40 to 380 matches per test (pilot), or its own elapsed
    time (a batch, which already ran 380). Returns (with training, without training)."""
    if x["n"] == BATCH_N:
        tr = x["train_s"] if x["train_s"] is not None else pilot_train  # batch 1 did not train: add the pilot's training time
        need(tr is not None, f"{x['tag']} {x['form']}: no training time")
        with_t = elapsed + (0 if x["train_s"] is not None else tr)
        return with_t, with_t - tr
    need(x["n"] == PILOT_N, f"{x['tag']} {x['form']}: N {x['n']}")
    k = BATCH_N / PILOT_N
    need(set(x["answer_s"]) == {"test_all19", "test_all25"} and set(x["answer_loop"]) == {"test_all19", "test_all25"}, "answer times")
    need(set(x["probs_loop"]) == set(TESTS) and x["probs_s"] is not None and x["train_s"] is not None, "scorer or training times")
    pl = sum(x["probs_loop"].values())
    P, Ps = x["probs_s"], x["probs_s"] - pl + k * pl
    A = {t: x["answer_s"][t] for t in SHOWN}
    As = {t: x["answer_s"][t] - x["answer_loop"][t] + k * x["answer_loop"][t] for t in SHOWN}
    if x["slots"] == 1:  # the scorer alone, then the two answer processes at once
        sec, sec_s = P + max(A.values()), Ps + max(As.values())
    else:  # the scorer and the two answer processes at once
        sec, sec_s = max(P, *A.values()), max(Ps, *As.values())
    pilot_only = (x["reproduce_s"] or 0) + (x["pilotcheck_s"] or 0)
    need(x["pilotcheck_s"] is not None, "no PILOT CHECK SECONDS line")
    fixed = max(0.0, elapsed - pilot_only - sec)  # staging, training, model loads, checks
    with_t = fixed + sec_s
    return with_t, with_t - x["train_s"]


def sacct_elapsed(jobs, sacct_file=None):
    if sacct_file:
        lines = open(sacct_file).read().splitlines()
    else:
        import subprocess
        ids = sorted({j.split("_")[0] for j in jobs})
        lines = subprocess.run(["sacct", "-n", "-P", "-X", "-j", ",".join(ids), "-o", "JobID,ElapsedRaw,State"], capture_output=True,
                               text=True, check=True).stdout.splitlines()
    out = {}
    for line in lines:
        p = line.split("|")
        if len(p) >= 3 and p[2].startswith("COMPLETED"):
            out[p[0]] = int(p[1])
    return out


def cmd_reprice(w, stage, logs, limits_out, sacct_file=None, from_log=False, cut_file=None, cont_file=None, pilot_logs=None,
                first_logs=None):
    """The next batch's limits (written) and the release command (printed). From the pilot: B1 (no training), B2 = B3 (with
    training); from b1: B2 = B3; from b2: B3. A contingency rerun of form L in l3i or q7i is priced as the same model's form W
    run (W writes longer lines) until it has run itself. A run whose times cannot be read takes the slowest readable run of its
    model (stated in the output)."""
    w = Path(w)
    nxt = NEXT[stage]
    logs = Path(logs) if logs else w / "logs/rv38"
    cont = contingency_of(cont_file or (w / "logs/rv38/contingency_rv38.txt"))
    cut = set()
    cf = Path(cut_file) if cut_file else w / "logs/rv38/cut_rv38.txt"
    if cf.exists():
        cut = {tuple(line.split()) for line in open(cf) if line.strip()}
    tasks = {}
    for f in sorted(glob.glob(str(logs / f"pr-rv38-{stage}-*.out"))):
        x = parse_task_log(Path(f).read_text(errors="replace"))
        if x is None or x["stage"] != stage:
            continue
        key = (x["tag"], x["form"])
        need(key not in tasks, f"two finished logs for {key} in {stage}")
        x["file"] = Path(f).name
        tasks[key] = x
    need(tasks, f"no finished training task of {stage} in {logs}")
    el = {} if from_log else sacct_elapsed([x["job"] for x in tasks.values()], sacct_file)
    pilot_train = {}
    if stage != "pilot":  # batch 1 did not train: the pilot's training times
        for f in sorted(glob.glob(str(Path(pilot_logs or logs) / "pr-rv38-pilot-*.out"))):
            x = parse_task_log(Path(f).read_text(errors="replace"))
            if x and x["stage"] == "pilot" and x["train_s"] is not None:
                pilot_train[(x["tag"], x["form"])] = x["train_s"]
    first = {}  # version a1: the first pilot logs of rescored tasks (their training times)
    if stage == "pilot" and first_logs:
        for f in sorted(glob.glob(str(Path(first_logs) / "pr-rv38-pilot-*.out"))):
            y = parse_task_log(Path(f).read_text(errors="replace"))
            if y and y["stage"] == "pilot" and y["train_s"] is not None:
                need((y["tag"], y["form"]) not in first, f"two first logs for {(y['tag'], y['form'])} in {first_logs}")
                first[(y["tag"], y["form"])] = y
    R, notes = {}, []
    for key, x in tasks.items():
        e = x["job_s"] if from_log else el.get(x["job"])
        if stage == "pilot" and x["train_s"] is None and key in first:  # a rescored pilot task: its adapter was kept, not retrained
            x["train_s"] = first[key]["train_s"]
            e = None if e is None else e + x["train_s"]
            notes.append(f"{key[0]} {key[1]}: rescored pilot task {x['job']}; training time {x['train_s']} s from its first log "
                         f"{first[key]['job']}, added to its elapsed time")
            if not x["answer_s"] and not x["answer_loop"] and x["slots"] == 1:  # its answers were kept: their times from the first log
                y = first[key]
                need(set(y["answer_s"]) == set(SHOWN) and set(y["answer_loop"]) == set(SHOWN), f"{key}: no answer times in its first log")
                x["answer_s"], x["answer_loop"] = dict(y["answer_s"]), dict(y["answer_loop"])
                e = None if e is None else e + max(x["answer_s"].values())
                notes.append(f"{key[0]} {key[1]}: answers kept; answer times {x['answer_s']} s from its first log {y['job']}, the longer "
                             f"added to its elapsed time")
        try:
            need(e is not None, f"no elapsed time for job {x['job']}")
            R[key] = restated(x, e, pilot_train.get(key))
        except Bad as ex:
            notes.append(f"{key[0]} {key[1]}: times not readable ({ex}); restated at the slowest readable run of {key[0]}")
            R[key] = None
    for key in list(R):
        if R[key] is None:
            same = [v for k, v in R.items() if k[0] == key[0] and v is not None]
            need(same, f"no readable run of {key[0]}")
            R[key] = (max(v[0] for v in same), max(v[1] for v in same))
    # the next batch's runs: the registered ones, plus the contingency's form-L reruns
    runs = [(t, f) for t in TAGS for f in forms_of(t, cont)]
    for t in cont:
        if (t, "L") not in R:
            need((t, "W") in R, f"no form W run of {t} to price its contingency rerun")
            R[(t, "L")] = R[(t, "W")] if stage == "pilot" else (R[(t, "W")][0], R[(t, "W")][0])  # it trains in every batch
            notes.append(f"{t} L (contingency): priced as {t} W")
    need(all(k in R for k in runs), f"runs without a measured time: {[k for k in runs if k not in R]}")
    first = nxt == "b1"
    sec_of = lambda k: R[k][1] if (first and not (k[1] == "L" and k[0] in cont)) else R[k][0]  # batch 1: no training (pilot adapters)
    lim = {k: limit_seconds(sec_of(k)) for k in runs}
    lp = Path(limits_out) if limits_out else w / "logs/rv38/limits_rv38.tsv"
    if lp.exists():
        need(not any(line.split()[:1] == [nxt] for line in open(lp)), f"{lp} already holds lines for {nxt}; nothing written over them")
    with open(lp, "a") as fh:
        for (t, f) in runs:
            fh.write(f"{nxt} {t} {f} {hms(lim[(t, f)])}\n")
    # the release command: the batches left at their restated prices; the last (seed 44's) also at its restated limits
    later = [b for b in ("b1", "b2", "b3") if b >= nxt]
    price = lambda b, ks: sum((R[k][1] if (b == "b1" and not (k[1] == "L" and k[0] in cont)) else R[k][0]) for k in ks) / 3600
    keep44 = [k for k in runs if (k[1], "44") not in cut]
    left = [price(b, runs if b != "b3" else keep44) for b in later]
    w44 = [k for k in keep44 if k[1] == "W"]
    t44 = [k for k in keep44 if k[1] == "T"]
    held = lambda ks: sum(limit_seconds(R[k][0]) for k in ks) / 3600
    cmdline = (f"python code/rv38/budget_rv38_a2.py --release --left {','.join(f'{x:.3f}' for x in left)} --last-tasks {len(keep44)} "
               f"--w44 {price('b3', w44):.3f} --w44-tasks {len(w44)} --t44 {price('b3', t44):.3f} --t44-tasks {len(t44)} "
               f"--last-held {held(keep44):.3f} --w44-held {held(w44):.3f} --t44-held {held(t44):.3f}")
    rep = {"stage": stage, "next": nxt, "restated_s": {f"{k[0]} {k[1]}": v for k, v in R.items()},
           "limits": {f"{k[0]} {k[1]}": hms(v) for k, v in lim.items()}, "left": left, "notes": notes, "release_command": cmdline,
           "contingency": sorted(cont), "cut": sorted(" ".join(c) for c in cut)}
    for k in runs:
        print(f"REPRICE {nxt} {k[0]} {k[1]}: restated {sec_of(k):.0f} s -> limit {hms(lim[k])}")
    for n_ in notes:
        print(f"REPRICE NOTE {n_}")
    print(f"REPRICE wrote {len(runs)} lines for {nxt} to {lp}")
    print(f"RELEASE COMMAND {cmdline}")
    return rep


def reprice_self_test():
    """Made-up logs and elapsed times, with the limits worked out by hand (registration, Time limits)."""
    import tempfile
    bad = []
    d = Path(tempfile.mkdtemp())

    def log(tag, form, slots, job, lines):
        hdr = (f"node NVIDIA RTX A5000; STAGE pilot TASK train TAG {tag} FORM {form} SEED 42; KIND x; SLOTS {slots}; N 40; "
               f"limit 0:30:00 (max 0:30:00); R results_rv38_pilot; JOB {job}")
        (d / f"pr-rv38-pilot-{job}.out").write_text("\n".join([hdr] + lines + [f"RV38 DONE {tag} {form} s42"]) + "\n")

    common = lambda a19, a25, p: ["STAGE SECONDS 300", "TRAIN SECONDS 360", f"wrote x/{0}__test_all19.json.part: 40 answers in {a19}s",
                                  f"ANSWER SECONDS {a19 + 60} test_all19", f"wrote x/{0}__test_all25.json.part: 40 answers in {a25}s",
                                  f"ANSWER SECONDS {a25 + 60} test_all25"] + \
        [f"wrote x/probs/.part/F_s42__{t}.json: 40 prompts in {p}s" for t in TESTS] + [f"PROBS SECONDS {4 * p + 50} (4 tests)",
                                                                                         "PILOT CHECK SECONDS 100"]
    # task 1, SLOTS 3: answers 100 s and 120 s per 40, scorer 30 s per test; elapsed 1200 s with a reproduction of 90 s
    log("o7i", "L", 3, "9_0", ["REPRODUCE SECONDS 90"] + common(100, 120, 30))
    # task 2, SLOTS 1: the same times
    log("mn", "L", 1, "9_1", common(100, 120, 30))
    (d / "sacct.txt").write_text("9_0|1200|COMPLETED\n9_1|1300|COMPLETED\n")
    # by hand, task 1: section max(P 170, A19 160, A25 180) = 180; scaled max(50 + 1140 = 1190, 60 + 950 = 1010, 60 + 1140 = 1200)
    # = 1200; fixed 1200 - 190 - 180 = 830; with training 2030 s, batch 1 1670 s -> limits ceil((1.3 x 1670 + 600) / 60) = 47 min
    # (b1) and ceil((1.3 x 2030 + 600) / 60) = 54 min
    x1 = parse_task_log((d / "pr-rv38-pilot-9_0.out").read_text())
    r1 = restated(x1, 1200)
    if not (abs(r1[0] - 2030) < 1e-6 and abs(r1[1] - 1670) < 1e-6 and limit_seconds(r1[1]) == 47 * 60 and limit_seconds(r1[0]) == 54 * 60):
        bad.append(f"task 1: {r1}, limits {limit_seconds(r1[1])}, {limit_seconds(r1[0])}")
    # task 2: section P 170 + max(A) 180 = 350; scaled 1190 + 1200 = 2390; fixed 1300 - 100 - 350 = 850; with training 3240
    x2 = parse_task_log((d / "pr-rv38-pilot-9_1.out").read_text())
    r2 = restated(x2, 1300)
    if not (abs(r2[0] - 3240) < 1e-6 and abs(r2[1] - 2880) < 1e-6):
        bad.append(f"task 2: {r2}")
    # the floor: a 5-minute run gets 0:20:00
    if limit_seconds(300) != 1200 or limit_seconds(1000) != math.ceil((1300 + 600) / 60) * 60:
        bad.append("floor or rounding")
    # a batch run (380): batch 1 without training adds the pilot's training; batch 2 with its own
    xb = {"n": 380, "train_s": None, "tag": "o7i", "form": "L"}
    if restated(xb, 2000, 360) != (2360, 2000):
        bad.append(f"batch 1 restatement {restated(xb, 2000, 360)}")
    xb2 = {"n": 380, "train_s": 350, "tag": "o7i", "form": "L"}
    if restated(xb2, 2400) != (2400, 2050):
        bad.append(f"batch 2 restatement {restated(xb2, 2400)}")
    # broken on purpose: a log without its scorer times is not read
    try:
        restated(dict(x1, probs_loop={}), 1200)
        bad.append("a log without scorer times was read")
    except Bad:
        pass
    print("REPRICE SELF-TEST", "PASSES" if not bad else f"FAILS: {bad}")
    return 0 if not bad else 1


def loose_result(raw):
    m = LOOSE_RESULT.search(raw.replace("**", ""))
    return m.group(1) if m else None


def agreement(w, tag, runs, refs_file, root="results_rv38"):
    """Batch 1, names-shown 2025-26 (after the cutoff): agreement with the closest earlier runs; a miss is a fault flag."""
    out = {}
    refs = load_json(refs_file) if refs_file else {}
    pr = rows_of(Path(w) / "data/prompts_rv32/test_all25.jsonl")[:200]
    tv = [truth_of(r) for r in pr]

    def acc_L_of(path):
        a = load_json(path)[:200]
        return sum(loose_result(x["raw_output"]) == t["result"] for x, t in zip(a, tv)) / 200
    if tag in ("mn", "o7i") and "L" in runs:
        mine = acc_L_of(Path(w) / root / tag / "L_s42__test_all25.json")
        ref = refs.get(tag)
        out["L_vs_reference"] = {"mine": mine, "reference": ref, "miss": ref is None or abs(mine - ref) > 0.10}
    if "SR" in runs:
        e = runs["SR"]["tests"].get("test_all25", {})
        acc = e.get("accuracy_2025_score_200")
        lvl = SR_SCORE_LEVEL[tag] / 100
        out["SR_exact_vs_main_design"] = {"mine": acc, "main_design": lvl, "miss": acc is None or abs(acc - lvl) > 0.08}
    if "W" in runs:
        wa = runs["W"]["tests"].get("test_all25", {}).get("accuracy_2025_result")
        if tag in ("l3i", "q7i") and "L" in runs:  # the contingency's rerun of form L, same model and seed
            la = runs["L"]["tests"].get("test_all25", {}).get("accuracy_2025_result")
        elif tag in ("l3i", "q7i"):  # form L at seed 42 is rv32's reused run; both on all 380 matches of 2025-26
            pr380 = rows_of(Path(w) / "data/prompts_rv32/test_all25.jsonl")
            a32 = load_json(Path(w) / "results_rv32" / tag / "known_real_s42__test_all25.json")
            la = sum(parse("L", x["raw_output"], r) == truth_of(r)["result"] for x, r in zip(a32, pr380)) / len(pr380)
        else:
            la = runs.get("L", {}).get("tests", {}).get("test_all25", {}).get("accuracy_2025_result")
        out["W_vs_L"] = {"W": wa, "L": la, "miss": wa is None or la is None or abs(wa - la) > 0.10}
    if "T" in runs and "SR" in runs:
        ta = runs["T"]["tests"].get("test_all25", {}).get("accuracy_2025_total")
        st = runs["SR"]["tests"].get("test_all25", {}).get("sr_written_total_2025")
        pr380 = rows_of(Path(w) / "data/prompts_rv32/test_all25.jsonl")
        sa = None if st is None else sum(s is not None and s == truth_of(r)["total"] for s, r in zip(st, pr380)) / len(pr380)
        out["T_vs_SR_total"] = {"T": ta, "SR_written_total": sa, "miss": ta is None or sa is None or abs(ta - sa) > 0.10}
    return out


def cmd_agree_refs(w, o7i_ref, out):
    """The two batch-1 references, on the 200 main 2025-26 matches: rv22's Mistral-Nemo and the main design's OLMo-2-7B (seed 42,
    known real) stated-result accuracy, read with the same loose 'Prediction:' rule as batch 1's runs."""
    w = Path(w)
    pr = rows_of(w / "data/prompts_r7f2/test_known25.jsonl")
    tv = {r["metadata"]["fixture_id"]: r["metadata"]["result"] for r in pr}
    res = {}
    for tag, f in (("mn", w / "results_rv22/mn/one_start/known_real_s42__test_known25.json"), ("o7i", Path(o7i_ref))):
        a = load_json(f)
        need(len(a) == 200 and [x["fixture_id"] for x in a] == list(tv), f"{f}: not the 200 main matches in order")
        res[tag] = sum(loose_result(x["raw_output"]) == tv[x["fixture_id"]] for x in a) / 200
        res[f"{tag}_file_md5"] = md5f(f)
    Path(out).write_text(json.dumps(res, indent=1))
    print("AGREEMENT REFERENCES (2025-26, 200 main matches):", json.dumps(res))
    return 0


def cmd_calibrate(w, out):
    """Flag calibration: rv32's and rv36's saved form-L-like outputs must raise no fault flag; rv33's answers must raise the draw flag."""
    w = Path(w)
    rep = {"rv32": {}, "rv36": {}, "rv33": {}}
    bad = []
    for tag in ("l3i", "q7i"):
        for s in (42, 43, 44):
            r = run_rules(read_run(w, None, tag, "L", s, 380, {}, src=(w / "results_rv32" / tag, w / "results_rv32" / tag / "probs",
                                                                         f"known_real_s{s}")), False)
            rep["rv32"][f"{tag}_s{s}"] = {"faults": r["faults"], "flags": r["flags"]}
            if r["faults"]:
                bad.append(f"rv32 {tag} s{s}: {r['faults'][:2]}")
    for d in sorted(glob.glob(str(w / "results_rv36" / "*"))):
        tag = Path(d).name
        for f in sorted(glob.glob(f"{d}/probs/*__test_all19.json")):
            name = Path(f).name.split("__")[0]
            r = run_rules(read_run(w, None, tag, "L", 0, 380, {}, src=(Path(d), Path(d) / "probs", name)), False)
            rep["rv36"][f"{tag}_{name}"] = {"faults": r["faults"], "flags": r["flags"]}
            if r["faults"]:
                bad.append(f"rv36 {tag} {name}: {r['faults'][:2]}")
    draw_fired = 0
    for f in sorted(glob.glob(str(w / "results_rv33" / "*" / "*__test_*.json"))):
        a = load_json(f)
        if not isinstance(a, list) or not a or "raw_output" not in a[0]:
            continue
        ws = [loose_result(x["raw_output"]) for x in a]
        share = sum(v == "draw" for v in ws) / len(a)
        rep["rv33"][f"{Path(f).parent.name}/{Path(f).name}"] = {"draw_share": share, "draw_flag": share > 0.5}
        draw_fired += share > 0.5
    if not rep["rv32"] or not rep["rv36"]:
        bad.append("rv32 or rv36 outputs not found")
    if draw_fired == 0:
        bad.append("the draw flag did not fire on any rv33 answer file")
    rep["draw_flag_files"] = draw_fired
    rep["failures"] = bad
    Path(out).write_text(json.dumps(rep, indent=1))
    print(f"CALIBRATION: rv32 runs {len(rep['rv32'])}, rv36 runs {len(rep['rv36'])} with no fault flag expected; rv33 files with the draw "
          f"flag {draw_fired} of {len(rep['rv33'])}: {'PASS' if not bad else 'FAIL ' + str(bad[:4])}")
    return 0 if not bad else 1


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    cmd, rest = sys.argv[1], sys.argv[2:]
    try:
        if cmd == "reproduce":
            return cmd_reproduce(*rest[:2])
        if cmd == "check":
            ap = argparse.ArgumentParser()
            ap.add_argument("dir")
            ap.add_argument("tag")
            ap.add_argument("--w", default=os.getcwd())
            ap.add_argument("--n", type=int, default=40)
            a = ap.parse_args(rest)
            return cmd_check(a.dir, a.tag, a.w, a.n)
        if cmd == "losses":
            return cmd_losses(rest[0])
        if cmd == "reprice":
            ap = argparse.ArgumentParser()
            ap.add_argument("--self-test", action="store_true")
            ap.add_argument("--w", default=os.getcwd())
            ap.add_argument("--stage", choices=list(NEXT))
            ap.add_argument("--logs", default=None)
            ap.add_argument("--pilot-logs", default=None)
            ap.add_argument("--first-logs", default=None, help="version a1: first pilot logs of rescored tasks")
            ap.add_argument("--sacct-file", default=None)
            ap.add_argument("--elapsed-from-log", action="store_true", help="stand-in logs only: JOB SECONDS instead of sacct")
            ap.add_argument("--limits-out", default=None)
            ap.add_argument("--cut", default=None)
            ap.add_argument("--contingency", default=None)
            ap.add_argument("--out", default=None)
            a = ap.parse_args(rest)
            if a.self_test:
                return reprice_self_test()
            need(a.stage, "give --stage")
            r = cmd_reprice(a.w, a.stage, a.logs, a.limits_out, a.sacct_file, a.elapsed_from_log, a.cut, a.contingency, a.pilot_logs,
                            a.first_logs)
            if a.out:
                Path(a.out).write_text(json.dumps(r, indent=1))
            return 0
        if cmd == "anchor":
            return cmd_anchor(rest[0], rest[1])
        if cmd == "reuse-one":  # version a2
            ap = argparse.ArgumentParser()
            for k in ("--w", "--tag", "--form", "--root", "--run", "--confirm-root", "--confirm-logs", "--adapter-md5", "--scorer"):
                ap.add_argument(k, required=True)
            a = ap.parse_args(rest)
            need(a.tag in TAGS and a.form in ("T", "SR"), f"reuse-one: {a.tag} {a.form}")
            return cmd_reuse_one(a.w, a.tag, a.form, a.root, a.run, a.confirm_root, a.confirm_logs, a.adapter_md5, a.scorer)
        if cmd in ("answers", "probs"):
            f, p, n, form = rest[0], rest[1], int(rest[2]), rest[3]
            (check_answers if cmd == "answers" else check_probs)(f, p, n, form)
            print(f"{cmd} OK {f}")
            return 0
        ap = argparse.ArgumentParser()
        ap.add_argument("--w", default=os.getcwd())
        ap.add_argument("--tags", default=",".join(TAGS))
        ap.add_argument("--out", required=True)
        ap.add_argument("--stage", default="")
        ap.add_argument("--agree-refs", default=None)
        ap.add_argument("--o7i-ref", default=None)
        ap.add_argument("--root", default=None)
        ap.add_argument("--runs", default=None)
        ap.add_argument("--logs", default=None)
        ap.add_argument("--cut", default=None)
        ap.add_argument("--contingency", default=None)
        ap.add_argument("--confirm-root", default=None)
        a = ap.parse_args(rest)
        tags = [t for t in a.tags.split(",") if t]
        if cmd == "pilot":
            kw = {k: v for k, v in (("root", a.root), ("runs", a.runs), ("logs", a.logs), ("confirm_root", a.confirm_root)) if v}
            rep = cmd_pilot(a.w, tags, a.out, **kw)
            return 0 if not any(r["faults"] for m in rep["models"].values() for r in m["runs"].values()) and \
                not any(m["faults"] for m in rep["models"].values()) else 1
        if cmd == "batch":
            kw = {k: v for k, v in (("root", a.root), ("runs", a.runs), ("cut_file", a.cut), ("cont_file", a.contingency)) if v}
            rep = cmd_batch(a.w, a.stage, tags, a.out, a.agree_refs, **kw)
            return 0 if not any(r["faults"] for m in rep["models"].values() for r in m["runs"].values()) and \
                not any(m["faults"] for m in rep["models"].values()) else 1
        if cmd == "calibrate":
            return cmd_calibrate(a.w, a.out)
        if cmd == "agree-refs":
            return cmd_agree_refs(a.w, a.o7i_ref, a.out)
    except (Bad, FormError) as e:
        print(f"READ FAILED: {e}")
        return 1
    except FileNotFoundError as e:
        print(f"READ FAILED (missing): {e}")
        return 2
    print(f"unknown command {cmd}")
    return 2


if __name__ == "__main__":
    sys.exit(main())
