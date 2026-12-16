"""Round rv50 (notes/predictions_rv50_cpi_skill.md, "Checks, gates and stop rules"): the readers.

A copy of rv47's readers (rerun/rv47/code/rv47/read_rv47.py, md5 ace18678bda0d18ee2c55621bc6922f8) with these changes only (rv50):
  1. Three main models (Mistral-7B, Mistral-Nemo, Mistral-Small) and PIT-4B: the pilot limits of the four; the copying stop fires at
     two of the three main models (rv47: four of six).
  2. The skill gate (truth on K only) is now a GO rule: GO only if the main models' pooled mean absolute error on K is at most 0.9 times
     the random walk's on the same prompts AND at least two of the three main models are below the random walk (rv47: stop if four of
     six were worse). The line's error is reported beside.
  3. The truth-free reads count answers equal to the prompt's seasonal line (gate, batchread, dist).
  4. No windows anywhere (check, gate, repeat, rates, expected time).
  5. The cut order: PIT-4B, Mistral-7B, Mistral-Nemo, Mistral-Small, each at seed 44 (b3). The cap stays 13: the finance allotment,
     with rv47's used hours inside the --used figure (budget_rv50.py --status counts fin-rv47- and fin-rv50- jobs).
  6. reprice --release-file F writes the release file in its one registered form, the single line "release <total>" (rv47's run: the
     gate reads exactly two words), only when the total fits; it never overwrites a file.

  check      --out D --prompts D --stage S        after the answer step, in the job: every planned id answered once, in order, in the
                                                   registered arithmetic; MD5SUMS hold. Exit 1 on any fault (the job's exit 7).
  gate       --tag T --stage S --out D --adapter D --prompts D --json F
                                                   the truth-free gates: answers in the exact form on at least 95%; training loss finite
                                                   and falling, evaluation loss finite (stages that train); the share of twin answers
                                                   that repeat the prompt's last value (for the pilot stop); the share of answers equal
                                                   to the prompt's line (reported); peak memory. Verdict PASS or TERMINAL.
  pilot-stop --gates D                            the truth-free stop: at least two of the three main models repeat last month's value
                                                   on at least half the twin prompts (P and A pilot items): STOP (exit 1).
  skill      --items F --results D --json F       laptop, truth allowed, K only (the +-0.1 twins of 1999 and 2023-2024, 72 answers per
                                                   model): each model's mean absolute error (capped at 3.0; an unparsed answer 3.0)
                                                   against the random walk's, the seasonal AR's and the line's on the same prompts. GO
                                                   only under the rule above, else STOP (exit 1).
  dist       --items F --results D --json F       laptop, the Nov 17 lesson: answers against the truth, descriptive. P is tabulated pooled
                                                   over versions only (no TI or LL at the pilot); K and A per version.
  repeat     --pilot D --batch D --prompts D      batch 1 against the pilot on the pilot's items: greedy ids identical. Exit 1 on a
                                                   difference.
  limit      --tag T --stage S [--pilot-log F] --prompts D
                                                   the time limit, hh:mm:ss: pilots fixed (00:45:00 Mistral-7B and PIT-4B, 01:00:00
                                                   Mistral-Nemo, 01:30:00 Mistral-Small on the A6000); batches 1.3 x the pilot-based
                                                   expected time + 00:15:00, rounded up to the minute. Prints "<limit> <expected hours>".
  reprice    --pilot-logs D --used H --prompts D --stages b1 b2 b3 | b2 b3 | b3 [--tags ...] [--release-file F]
                                                   the release rule's sum: used (fin-rv47- and fin-rv50- jobs) + the expected hours of
                                                   the stages still to run; "release <total>" when it is at or under 13, else the cut
                                                   order on those stages only.
  batchread  --out D --prompts D --stage S         truth-free, every batch: per version, answers parsed, answers equal to the prompt's last
                                                   value, answers equal to the prompt's line, and the answer's move from last month.
  selftest                                         planted faults for every reader.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpi_rv50 as C  # noqa: E402
import tok_rv50 as T  # noqa: E402

ARITH_OK = ("float32, TF32 products", "float32")
EXACT = re.compile(r"-?[0-9]+\.[0-9]")
ROW = re.compile(r"^[A-Z][a-z]+ \| (-?[0-9]+\.[0-9]|not published) \| ")
LINE_RE = re.compile(r"^A simple seasonal forecast from the numbers above: (-?[0-9]+\.[0-9]|not published)$")
TWINS = ("sp1", "sm1", "sp2", "sm2")
PILOT_LIMITS = {"mi": "00:45:00", "f24": "00:45:00", "mn": "01:00:00", "ms": "01:30:00"}
CAP = 13.0  # the finance allotment; --used holds rv47's 5.626 and every finished fin-rv50- job
CUT_ORDER = (("f24", "b3"), ("mi", "b3"), ("mn", "b3"), ("ms", "b3"))  # registration, "Release rule and cut order"
STOP_COPY_MODELS = 2  # the copying stop: at least two of the three main models
SKILL_RATIO = 0.9     # the skill gate: pooled error on K at most 0.9 x the random walk's
SKILL_MIN_BELOW = 2   # ... and at least two main models below the random walk
ERR_CAP = 30  # tenths: an absolute error is capped at 3.0 points; an unparsed answer counts 3.0


def plan_stage(prompts, stage):
    plan = json.load(open(os.path.join(prompts, "plan_rv50.json")))
    if stage == "dry":
        st = plan["stages"]["pilot"]
        return {"answers": {k: v[:2] for k, v in st["answers"].items()}, "seed": 42, "train": True}
    return plan["stages"][stage]


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def last_of_prompt(text):
    rows = [ln for ln in text.split("\n") if ROW.match(ln)]
    return C.parse_answer(rows[-1].split(" | ")[1])["value"]


def line_of_prompt(text):
    """The prompt's seasonal line (tenths), or None ("not published"); refuses a prompt without exactly one line."""
    m = [LINE_RE.match(ln) for ln in text.split("\n")]
    m = [x for x in m if x]
    if len(m) != 1:
        raise SystemExit("REFUSED: a prompt without exactly one seasonal line")
    return C.parse_answer(m[0].group(1))["value"]


# ---------------------------------------------------------------- check
def check(out, prompts, stage):
    st = plan_stage(prompts, stage)
    bad = []
    if not os.path.exists(os.path.join(out, "checks.json")):
        return ["no checks.json"]
    ck = json.load(open(os.path.join(out, "checks.json")))
    for name, ids in st["answers"].items():
        p = os.path.join(out, f"answers_{name}.jsonl")
        if not os.path.exists(p):
            bad.append(f"{name}: no answer file")
            continue
        rows = jl(p)
        if [r["id"] for r in rows] != ids:
            bad.append(f"{name}: {len(rows)} answers, not the plan's {len(ids)} in order")
        for r in rows:
            if r.get("arith") not in ARITH_OK:
                bad.append(f"{name} {r['id']}: arithmetic '{r.get('arith')}'")
                break
            if r["value"] is not None and not EXACT.fullmatch(r["value"]):
                bad.append(f"{name} {r['id']}: value {r['value']!r}")
                break
    ms = os.path.join(out, "MD5SUMS")
    if not os.path.exists(ms):
        bad.append("no MD5SUMS")
    else:
        for line in open(ms):
            m, f = line.split()
            if C.md5(os.path.join(out, f)) != m:
                bad.append(f"MD5SUMS: {f} differs")
    return bad


# ---------------------------------------------------------------- gate
def losses_ok(adapter):
    p = os.path.join(adapter, "trainer_log.json")
    if not os.path.exists(os.path.join(adapter, "adapter_model.safetensors")) or not os.path.exists(p):
        return False, "no adapter or no trainer log"
    log = json.load(open(p))
    tr = [float(x["loss"]) for x in log if "loss" in x]
    ev = [float(x["eval_loss"]) for x in log if "eval_loss" in x]
    if not tr or not ev:
        return False, "no logged training or evaluation loss"
    if not all(math.isfinite(x) for x in tr + ev):
        return False, "a non-finite loss"
    if not tr[-1] < tr[0]:
        return False, f"the training loss did not fall ({tr[0]:.3f} -> {tr[-1]:.3f})"
    return True, f"training loss {tr[0]:.3f} -> {tr[-1]:.3f}; evaluation loss (1999, logged only) {', '.join(f'{x:.3f}' for x in ev)}"


def gate(tag, stage, out, adapter, prompts):
    st = plan_stage(prompts, stage)
    res = {"tag": tag, "stage": stage, "terminal": [], "flags": [], "measures": {}}
    by = {}
    for name in st["answers"]:
        for r in jl(os.path.join(prompts, f"{name}.jsonl")):
            by[r["id"]] = r
    n = ok = copy = ntw = eq_line = 0
    for name in st["answers"]:
        for r in jl(os.path.join(out, f"answers_{name}.jsonl")):
            n += 1
            ok += r["value"] is not None
            eq_line += r["value"] is not None and C.parse_answer(r["value"])["value"] == line_of_prompt(by[r["id"]]["prompt"])
            if by[r["id"]]["ver"] in TWINS and by[r["id"]]["set"] in ("P", "A"):
                ntw += 1
                v = C.parse_answer(r["value"])["value"] if r["value"] is not None else None
                copy += v is not None and v == last_of_prompt(by[r["id"]]["prompt"])
    res["measures"]["exact_form_share"] = ok / n if n else 0.0
    res["measures"]["twin_copy_share"] = copy / ntw if ntw else None
    res["measures"]["line_copy_share"] = eq_line / n if n else None  # rv50: answers equal to the prompt's line (reported, no gate)
    if n == 0 or ok / n < 0.95:
        res["terminal"].append(f"answers in the exact form {ok} of {n} (bar 95%)")
    if st.get("train"):
        good, why = losses_ok(adapter)
        res["measures"]["loss"] = why
        if not good:
            res["terminal"].append(why)
    ck = json.load(open(os.path.join(out, "checks.json")))
    res["measures"]["peak_gb"] = ck.get("peak_gb")
    tm = os.path.join(adapter, "train_meta.json")
    if os.path.exists(tm):
        res["measures"]["train_peak_gb"] = json.load(open(tm)).get("peak_gb")
    res["verdict"] = "TERMINAL" if res["terminal"] else "PASS"
    return res


def pilot_stop(gates_dir):
    shares = {}
    for tag in T.MAIN:
        p = os.path.join(gates_dir, f"pilot_{tag}.json")
        if os.path.exists(p):
            shares[tag] = json.load(open(p))["measures"].get("twin_copy_share")
    hi = [t for t, s in shares.items() if s is not None and s >= 0.5]
    return {"shares": shares, "models_at_or_above_half": hi, "stop": len(hi) >= STOP_COPY_MODELS}


# ---------------------------------------------------------------- truth-based (laptop)
def load_items(path):
    return {json.loads(x)["id"]: json.loads(x) for x in open(path, encoding="utf-8")}


def err(v, truth):
    return ERR_CAP if v is None else min(abs(v - truth), ERR_CAP)


def skill(items, results, tags=T.MAIN):
    res = {"per_model": {}, "rule": "GO only if the main models' pooled mean absolute error on the +-0.1 twins of 1999 and 2023-2024 is "
                                     "at most 0.9 x the random walk's on the same prompts AND at least two of the three main models are "
                                     "below the random walk (point estimates); else STOP"}
    for tag in tags:
        d = os.path.join(results, tag, "pilot")
        if not os.path.exists(os.path.join(d, "answers_k_sp1.jsonl")):
            continue
        e_m, e_rw, e_ar, e_ln, n = 0, 0, 0, 0, 0
        sub = {"1999": [0, 0, 0, 0], "2023-24": [0, 0, 0, 0]}  # review 2, minor 2: reported apart, beside the registered pooled read
        for ver in ("sp1", "sm1"):
            for r in jl(os.path.join(d, f"answers_k_{ver}.jsonl")):
                key_ = r["id"].rsplit("-", 1)[0]
                it = items[key_]["vers"][ver]
                v = C.parse_answer(r["value"])["value"] if r["value"] is not None else None
                a, b, c = err(v, it["truth"]), err(it["bench"]["rw"], it["truth"]), err(it["bench"]["ar"], it["truth"])
                e_m, e_rw, e_ar, e_ln, n = e_m + a, e_rw + b, e_ar + c, e_ln + err(it["bench"]["line"], it["truth"]), n + 1
                x = sub["1999" if key_.startswith("K-1999") else "2023-24"]
                x[0], x[1], x[2], x[3] = x[0] + a, x[1] + b, x[2] + c, x[3] + 1
        res["per_model"][tag] = {"n": n, "mae": e_m / n / 10, "mae_rw": e_rw / n / 10, "mae_ar": e_ar / n / 10, "mae_line": e_ln / n / 10,
                                 "below_rw": e_m < e_rw, "worse_than_rw": e_m > e_rw,
                                 "by_years": {k: {"n": v[3], "mae": v[0] / v[3] / 10, "mae_rw": v[1] / v[3] / 10, "mae_ar": v[2] / v[3] / 10}
                                              for k, v in sub.items() if v[3]}}
    pm = res["per_model"]
    below = [t for t, x in pm.items() if x["below_rw"]]
    res["below_rw"] = below
    res["worse_than_rw"] = [t for t, x in pm.items() if x["worse_than_rw"]]
    if pm:
        res["pooled"] = {"mae": sum(x["mae"] for x in pm.values()) / len(pm), "mae_rw": sum(x["mae_rw"] for x in pm.values()) / len(pm),
                         "models": sorted(pm)}
        res["pooled"]["ratio_to_rw"] = res["pooled"]["mae"] / res["pooled"]["mae_rw"]
        go = res["pooled"]["mae"] <= SKILL_RATIO * res["pooled"]["mae_rw"] + 1e-12 and len(below) >= SKILL_MIN_BELOW
    else:
        go = False
    res["go"] = go
    res["stop"] = not go
    return res


def dist(items, results, tags=tuple(T.MODELS)):
    out = {}
    for tag in tags:
        d = os.path.join(results, tag, "pilot")
        if not os.path.isdir(d):
            continue
        x = {"P_pooled_over_versions": {}, "per_version": {}}
        pooled = {}
        for f in sorted(glob.glob(os.path.join(d, "answers_*.jsonl"))):
            name = os.path.basename(f)[8:-6]
            s, ver = name.split("_", 1)
            cnt = {}
            for r in jl(f):
                it = items[r["id"].rsplit("-", 1)[0]]["vers"][ver]
                v = C.parse_answer(r["value"])["value"] if r["value"] is not None else None
                k = "unparsed" if v is None else ("exact" if v == it["truth"] else ("0.1 off" if abs(v - it["truth"]) == 1 else
                                                 ("0.2-0.5 off" if abs(v - it["truth"]) <= 5 else "more than 0.5 off")))
                tgt = pooled if s == "p" else cnt
                tgt[k] = tgt.get(k, 0) + 1
                key = "repeats last month"
                if v is not None and v == it["last"]:
                    tgt[key] = tgt.get(key, 0) + 1
                if v is not None and v == it["bench"].get("line"):
                    tgt["equals the line"] = tgt.get("equals the line", 0) + 1
            if s != "p":
                x["per_version"][name] = cnt
        x["P_pooled_over_versions"] = pooled
        out[tag] = x
    return out


def batchread(out, prompts, stage):
    """Truth-free read of a batch (review 2, minor 8): per answer file, parsed answers, answers equal to the prompt's last value, and
    the answer's move from it in bins (tenths). No truth, no accuracy."""
    st = plan_stage(prompts, stage)
    res = {}
    for name in st["answers"]:
        by = {r["id"]: r for r in jl(os.path.join(prompts, f"{name}.jsonl"))}
        cnt = {"n": 0, "parsed": 0, "equals_line": 0, "repeats_last": 0, "move_0.1_0.2": 0, "move_0.3_0.5": 0, "move_0.6_1.0": 0,
               "move_above_1.0": 0}
        for r in jl(os.path.join(out, f"answers_{name}.jsonl")):
            cnt["n"] += 1
            if r["value"] is None:
                continue
            cnt["parsed"] += 1
            cnt["equals_line"] += C.parse_answer(r["value"])["value"] == line_of_prompt(by[r["id"]]["prompt"])
            mv = abs(C.parse_answer(r["value"])["value"] - last_of_prompt(by[r["id"]]["prompt"]))
            k = "repeats_last" if mv == 0 else "move_0.1_0.2" if mv <= 2 else "move_0.3_0.5" if mv <= 5 else "move_0.6_1.0" if mv <= 10 else "move_above_1.0"
            cnt[k] += 1
        res[name] = cnt
    return res


def repeat(pilot, batch, prompts):
    st = plan_stage(prompts, "pilot")
    diffs = []
    for name, ids in st["answers"].items():
        pb = os.path.join(batch, f"answers_{name}.jsonl")
        if not os.path.exists(pb):
            continue  # K is not in batch 1
        b = {r["id"]: r for r in jl(pb)}
        for r in jl(os.path.join(pilot, f"answers_{name}.jsonl")):
            if r["id"] in b and b[r["id"]]["ids"] != r["ids"]:
                diffs.append(r["id"])
    return {"answers_differing": diffs, "repeat": not diffs}


# ---------------------------------------------------------------- limits
def secs_of(t):
    h, m, s = (int(x) for x in t.split(":"))
    return h * 3600 + m * 60 + s


def hms(sec):
    sec = int(math.ceil(sec / 60.0) * 60)
    return f"{sec // 3600:02d}:{(sec % 3600) // 60:02d}:{sec % 60:02d}"


def rates(log):
    txt = open(log, encoding="utf-8", errors="replace").read()
    g = [(float(a), int(b)) for a, b in re.findall(r"^GREEDY SECONDS \S+ ([0-9.]+) answers (\d+)", txt, re.M)]
    tl = [float(x) for x in re.findall(r"^LOAD SECONDS (\d+) tag", txt, re.M)]
    al = [float(x) for x in re.findall(r"^LOAD SECONDS (\d+) quantized", txt, re.M)]
    tr = [float(x) for x in re.findall(r"^TRAIN SECONDS (\d+)", txt, re.M)]
    stg = [float(x) for x in re.findall(r"^STAGING SECONDS (\d+)", txt, re.M)]
    if not g or not al:
        raise SystemExit(f"REFUSED: {log} has no greedy or load timing line")
    return {"greedy": sum(a for a, _ in g) / sum(b for _, b in g),
            "train_load": max(tl) if tl else 0.0, "answer_load": max(al), "train": max(tr) if tr else 0.0, "staging": max(stg) if stg else 0.0}


def expected_seconds(r, st):
    fixed = r["staging"] + r["answer_load"] + 60  # 60 s: the arithmetic and memory checks
    if st.get("train"):
        fixed += r["train_load"] + r["train"]
    return fixed + st["n_answers"] * r["greedy"]


def limit(tag, stage, pilot_log, prompts):
    if stage == "pilot":
        return PILOT_LIMITS[tag], None
    plan = json.load(open(os.path.join(prompts, "plan_rv50.json")))
    st = plan["stages"][stage]
    e = expected_seconds(rates(pilot_log), st)
    return hms(1.3 * e + 900), e / 3600


RELEASE_STAGES = {"b1": ("b1", "b2", "b3"), "b2": ("b2", "b3"), "b3": ("b3",)}


def write_release(path, out):
    """rv50: the release file holds exactly one line, "release <total>" (the submit gate reads exactly these two words); written only
    when the re-price fits, never over an existing file."""
    if not out.get("release"):
        raise SystemExit("REFUSED: no release (the re-price does not fit the cap even after the cut order)")
    if os.path.exists(path):
        raise SystemExit(f"REFUSED: {path} exists (a release file is written once)")
    w = out["release"].split()
    assert len(w) == 2 and w[0] == "release" and float(w[1]) <= CAP
    with open(path, "w") as fh:
        fh.write(out["release"] + "\n")
    return path


def reprice(pilot_logs, used, prompts, tags, stages=("b1", "b2", "b3")):
    """The release rule's sum (review 2, B2): used (sacct, every finished fin-rv50- job) + the expected hours of the stages STILL TO
    RUN only (b1's release: b1 b2 b3; b2's: b2 b3; b3's: b3). The cut order applies only to those stages, so a finished stage is never
    counted twice and never named in a cut. Tags without a stage (cut or dropped) are left out by the caller (--tags)."""
    stages = tuple(stages)
    if stages not in RELEASE_STAGES.values():
        raise SystemExit(f"REFUSED: --stages {' '.join(stages)} is not one of {sorted(' '.join(v) for v in RELEASE_STAGES.values())}")
    plan = json.load(open(os.path.join(prompts, "plan_rv50.json")))
    rows, total = {}, used
    for tag in tags:
        logs = sorted(glob.glob(os.path.join(pilot_logs, f"fin-rv50-pilot-{tag}-*.out")), key=os.path.getmtime)
        if not logs:
            raise SystemExit(f"REFUSED: no pilot log for {tag}")
        r = rates(logs[-1])
        rows[tag] = {st: expected_seconds(r, plan["stages"][st]) / 3600 for st in stages}
        total += sum(rows[tag].values())
    out = {"used": used, "stages": list(stages), "expected": rows, "total": total, "cap": CAP}
    if total <= CAP:
        out["release"] = f"release {total:.3f}"
    else:
        cut, t = [], total
        for tag, st in CUT_ORDER:
            if t <= CAP:
                break
            if tag in rows and st in rows[tag]:
                t -= rows[tag][st]
                cut.append(f"{tag} {st}")
        out["cut"] = cut
        out["release"] = f"release {t:.3f}" if t <= CAP else None
        out["total_after_cut"] = t
    return out


# ---------------------------------------------------------------- self-test
def selftest(scratch):
    """Planted faults for every reader; each check breaks one thing on purpose."""
    import shutil
    if os.path.exists(scratch):
        shutil.rmtree(scratch)
    os.makedirs(scratch)
    lines = []
    assert hms(1.3 * 1000 + 900) == "00:37:00" and hms(3600) == "01:00:00" and hms(61) == "00:02:00"
    lines.append("PASS limits: 1.3 x 1,000 s + 15 min = 00:37:00; rounding up to the minute; hh:mm:ss always")
    assert set(PILOT_LIMITS) == set(T.MODELS) and all(re.fullmatch(r"\d\d:\d\d:\d\d", v) for v in PILOT_LIMITS.values())
    lines.append(f"PASS pilot limits in hh:mm:ss for the four models: {PILOT_LIMITS}")
    log = os.path.join(scratch, "fin-rv50-pilot-mi-1.out")
    open(log, "w").write("STAGING SECONDS 40\nLOAD SECONDS 50 tag mi quantized True\nTRAIN SECONDS 700\nLOAD SECONDS 45 quantized True\n"
                         "GREEDY SECONDS p_yp 4.0 answers 16\nGREEDY SECONDS k_sp1 6.0 answers 36\n")
    r = rates(log)
    assert abs(r["greedy"] - 10 / 52) < 1e-12 and r["train"] == 700 and r["train_load"] == 50 and "window" not in r
    st = {"n_answers": 2130, "train": True}
    e = expected_seconds(r, st)
    assert abs(e - (40 + 45 + 60 + 50 + 700 + 2130 * 10 / 52)) < 1e-9
    e1 = expected_seconds(r, {"n_answers": 2058, "train": False})
    assert abs(e1 - (40 + 45 + 60 + 2058 * 10 / 52)) < 1e-9
    lines.append(f"PASS rates from a pilot log (no window line needed); batch 2 expected {e:.0f} s (training added), batch 1 {e1:.0f} s")
    bad = os.path.join(scratch, "bad.out")
    open(bad, "w").write("nothing\n")
    try:
        rates(bad)
        raise AssertionError("a log without timings was accepted")
    except SystemExit:
        lines.append("PASS refused: a pilot log without timing lines")
    # the copying stop: two of the three main models
    gd = os.path.join(scratch, "gates")
    os.makedirs(gd)
    for i, tag in enumerate(T.MAIN):
        json.dump({"measures": {"twin_copy_share": 0.6 if i < 2 else 0.1}}, open(os.path.join(gd, f"pilot_{tag}.json"), "w"))
    json.dump({"measures": {"twin_copy_share": 0.9}}, open(os.path.join(gd, "pilot_f24.json"), "w"))  # PIT-4B never counts
    assert pilot_stop(gd)["stop"]
    json.dump({"measures": {"twin_copy_share": 0.49}}, open(os.path.join(gd, f"pilot_{T.MAIN[0]}.json"), "w"))
    assert not pilot_stop(gd)["stop"]
    lines.append("PASS the truth-free pilot stop: two of three main models at 0.6 stop; one at 0.6 and one at 0.49 do not (PIT-4B at 0.9 "
                 "is not counted)")
    # losses (one epoch: one evaluation loss)
    ad = os.path.join(scratch, "ad")
    os.makedirs(ad)
    open(os.path.join(ad, "adapter_model.safetensors"), "w").write("x")
    for log_, want in (([{"loss": 2.0}, {"loss": 1.0}, {"eval_loss": 0.9}], True), ([{"loss": 1.0}, {"loss": 2.0}, {"eval_loss": 0.9}], False),
                       ([{"loss": 2.0}, {"loss": float("nan")}, {"eval_loss": 0.9}], False), ([{"loss": 2.0}, {"loss": 1.0}], False)):
        json.dump(log_, open(os.path.join(ad, "trainer_log.json"), "w"))
        assert losses_ok(ad)[0] == want, log_
    lines.append("PASS the loss gate: falling passes with one evaluation loss; rising, non-finite and no evaluation loss are terminal")
    # the line read from a prompt; a prompt without it refused
    ptxt = "x\nForecast month: May, year hidden\nMay | 1.2 | 0.1\nA simple seasonal forecast from the numbers above: -0.3\nForecast, change"
    assert line_of_prompt(ptxt) == -3 and line_of_prompt(ptxt.replace("-0.3", "not published")) is None
    try:
        line_of_prompt(ptxt.replace("A simple", "One simple"))
        raise AssertionError("a prompt without the line was accepted")
    except SystemExit:
        lines.append("PASS the line read back from a prompt (a negative value, 'not published'); a prompt without it refused")
    # reprice, the cut order and the release file
    pl = os.path.join(scratch, "plogs")
    os.makedirs(pl)
    pr = os.path.join(scratch, "prompts")
    os.makedirs(pr)
    json.dump({"stages": {"b1": {"n_answers": 2058, "train": False}, "b2": {"n_answers": 2130, "train": True},
                          "b3": {"n_answers": 2130, "train": True}}}, open(os.path.join(pr, "plan_rv50.json"), "w"))
    for tag in T.MODELS:
        open(os.path.join(pl, f"fin-rv50-pilot-{tag}-1.out"), "w").write(open(log).read())
    one = {st_: expected_seconds(rates(log), json.load(open(os.path.join(pr, "plan_rv50.json")))["stages"][st_]) / 3600 for st_ in ("b1", "b2", "b3")}
    n = len(T.MODELS)
    x = reprice(pl, 6.7, pr, tuple(T.MODELS))
    assert x["release"] and abs(x["total"] - (6.7 + n * sum(one.values()))) < 1e-9, x
    y = reprice(pl, 11.0, pr, tuple(T.MODELS))
    assert y["total"] > CAP and y["cut"][0] == "f24 b3", y
    lines.append(f"PASS re-price at b1 (stages b1 b2 b3): used 6.7 (rv47's 5.626 and the pilot) gives '{x['release']}'; used 11.0 is over 13 "
                 f"and cuts in the registered order {y['cut']}")
    x2 = reprice(pl, 8.0, pr, tuple(T.MODELS), ("b2", "b3"))
    assert abs(x2["total"] - (8.0 + n * (one["b2"] + one["b3"]))) < 1e-9 and "b1" not in x2["expected"]["mi"], x2
    y2 = reprice(pl, 11.5, pr, tuple(T.MODELS), ("b2", "b3"))
    assert y2["total"] > CAP and all(c.split()[1] == "b3" for c in y2["cut"]), y2
    lines.append(f"PASS re-price at b2 (stages b2 b3): b1 not counted again ({x2['total']:.3f}); over 13 the cut names b3 runs only {y2['cut']}")
    x3 = reprice(pl, 10.5, pr, tuple(T.MODELS), ("b3",))
    assert abs(x3["total"] - (10.5 + n * one["b3"])) < 1e-9, x3
    try:
        reprice(pl, 1.0, pr, tuple(T.MODELS), ("b1", "b3"))
        raise AssertionError("an unregistered stage list was accepted")
    except SystemExit:
        lines.append("PASS refused: a stage list that is not b1 b2 b3, b2 b3 or b3")
    rf = os.path.join(scratch, "release_rv50.txt")
    write_release(rf, x)
    w = open(rf).read()
    assert w == x["release"] + "\n" and len(w.split()) == 2 and w.split()[0] == "release", w
    for case, args in (("an existing release file", (rf, x)), ("a re-price that does not fit", (rf + ".2", {"release": None}))):
        try:
            write_release(*args)
            raise AssertionError(f"accepted: {case}")
        except SystemExit:
            pass
    lines.append(f"PASS the release file holds exactly one line '{w.strip()}'; refused over an existing file and when nothing fits")
    # the skill gate (GO rule) on synthetic items and answers: random walk 2.5 off by 0.5 on every prompt
    items = {}
    res = os.path.join(scratch, "res")
    for tag in T.MAIN:
        os.makedirs(os.path.join(res, tag, "pilot"))
    for k in range(4):
        t = f"1999-{k + 1:02d}"
        items[f"K-{t}"] = {"vers": {v: {"truth": 20, "last": 25, "bench": {"rw": 25, "ar": 22, "line": 21}} for v in ("sp1", "sm1")}}

    def answers(vals):
        for tag, val in zip(T.MAIN, vals):
            for v in ("sp1", "sm1"):
                with open(os.path.join(res, tag, "pilot", f"answers_k_{v}.jsonl"), "w") as fh:
                    for k in range(4):
                        fh.write(json.dumps({"id": f"K-1999-{k + 1:02d}-{v}", "value": val}) + "\n")
    answers(["2.1", "2.2", "2.4"])          # errors 0.1, 0.2, 0.4 against the random walk's 0.5: pooled 0.233 <= 0.45, three below
    s1 = skill(items, res)
    assert s1["go"] and not s1["stop"] and len(s1["below_rw"]) == 3 and abs(s1["per_model"]["mi"]["mae_line"] - 0.1) < 1e-12, s1
    assert set(s1["per_model"]["mi"]["by_years"]) == {"1999"}
    answers(["2.1", "3.1", "3.1"])          # one model below, two worse: STOP although the pooled error 0.433 is under 0.45
    s2 = skill(items, res)
    assert s2["stop"] and len(s2["below_rw"]) == 1, s2
    answers(["2.1", "2.1", "2.6"])          # two below (0.1, 0.1), one worse (0.6): pooled 0.267 <= 0.45: GO (two of three suffice)
    s5 = skill(items, res)
    assert s5["go"] and len(s5["below_rw"]) == 2, s5
    answers(["2.4", "2.4", "2.6"])          # two below (0.4, 0.4), one worse (0.6): pooled 0.467 > 0.9 x 0.5 = 0.45: STOP
    s3 = skill(items, res)
    assert s3["stop"] and len(s3["below_rw"]) == 2 and s3["pooled"]["mae"] > SKILL_RATIO * s3["pooled"]["mae_rw"], s3
    answers(["2.1", "2.1", None])           # an unparsed answer counts 3.0: two below, pooled (0.1 + 0.1 + 3.0) / 3 > 0.45: STOP
    s4 = skill(items, res)
    assert s4["stop"] and len(s4["below_rw"]) == 2, s4
    lines.append("PASS the skill gate (GO rule): three below with pooled 0.23 of 0.5 goes; two below with pooled 0.27 goes; one below "
                 "stops; two below with pooled 0.47 (over 0.9 x 0.5) stops; an unparsed answer counts 3.0 and stops")
    for x_ in lines:
        print(x_)
    print(f"READER SELF-TEST PASSES ({len(lines)} checks)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["check", "gate", "pilot-stop", "skill", "dist", "repeat", "limit", "reprice", "batchread", "selftest"])
    ap.add_argument("--out")
    ap.add_argument("--prompts")
    ap.add_argument("--stage")
    ap.add_argument("--tag")
    ap.add_argument("--adapter")
    ap.add_argument("--json")
    ap.add_argument("--gates")
    ap.add_argument("--items")
    ap.add_argument("--results")
    ap.add_argument("--pilot")
    ap.add_argument("--batch")
    ap.add_argument("--pilot-log")
    ap.add_argument("--pilot-logs")
    ap.add_argument("--used", type=float)
    ap.add_argument("--tags", nargs="*", default=list(T.MODELS))
    ap.add_argument("--stages", nargs="*", default=["b1", "b2", "b3"])
    ap.add_argument("--release-file", help="reprice: write the release file (one line, 'release <total>') when the total fits")
    ap.add_argument("--scratch")
    a = ap.parse_args()
    if a.cmd == "check":
        bad = check(a.out, a.prompts, a.stage)
        print("READ CHECK " + ("PASS" if not bad else "FAIL: " + "; ".join(bad[:5])))
        return 0 if not bad else 1
    if a.cmd == "gate":
        g = gate(a.tag, a.stage, a.out, a.adapter, a.prompts)
        if a.json:
            json.dump(g, open(a.json, "w"), indent=1)
        print(f"GATE {a.tag} {a.stage}: {g['verdict']} {g['terminal']} flags {g['flags']} measures {json.dumps(g['measures'])}")
        return 0
    if a.cmd == "pilot-stop":
        s = pilot_stop(a.gates)
        print(("PILOT STOP (truth-free): " if s["stop"] else "NO PILOT STOP (truth-free): ") + json.dumps(s))
        return 1 if s["stop"] else 0
    if a.cmd == "skill":
        s = skill(load_items(a.items), a.results)
        if a.json:
            json.dump(s, open(a.json, "w"), indent=1)
        print(("SKILL STOP: " if s["stop"] else "NO SKILL STOP (GO): ") + json.dumps({"pooled": s.get("pooled"), "per_model": s["per_model"]}))
        return 1 if s["stop"] else 0
    if a.cmd == "dist":
        d = dist(load_items(a.items), a.results)
        if a.json:
            json.dump(d, open(a.json, "w"), indent=1)
        print(json.dumps(d))
        return 0
    if a.cmd == "batchread":
        b = batchread(a.out, a.prompts, a.stage)
        if a.json:
            json.dump(b, open(a.json, "w"), indent=1)
        print("BATCH READ (truth-free) " + json.dumps(b))
        return 0
    if a.cmd == "repeat":
        r = repeat(a.pilot, a.batch, a.prompts)
        print(("PILOT REPEATED: " if r["repeat"] else "PILOT NOT REPEATED: ") + json.dumps(r))
        return 0 if r["repeat"] else 1
    if a.cmd == "limit":
        lim, e = limit(a.tag, a.stage, a.pilot_log, a.prompts)
        print(lim if e is None else f"{lim} {e:.3f}")
        return 0
    if a.cmd == "reprice":
        out = reprice(a.pilot_logs, a.used, a.prompts, a.tags, a.stages)
        print(json.dumps(out, indent=1))
        if a.release_file:
            print(f"RELEASE FILE {write_release(a.release_file, out)}: {out['release']}")
        return 0
    selftest(a.scratch)
    return 0


if __name__ == "__main__":
    sys.exit(main())
