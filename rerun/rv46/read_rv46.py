"""Round rv46's reader (notes/predictions_rv46_skill_forecaster.md: Pilot, Batches, Time limits). Form SR only. Built from
rerun/rv38/read_rv38_a2.py (md5 177eeb807e1e6751ebcf04417daca51d): its job-time checks (answers, rows, losses, reproduction, training
anchor) copied with the paths changed; its pilot and batch readers rewritten for one form, with rv46's new gates (the scorer anchors,
signal use, early skill, the card peak, batch 1's rows against the pilot's) and its re-price rewritten for one task per job.
Draft 2 (second review): every fault carries a class and the reader prints a verdict (M4, M5, M6): [STOP] a scoring-path fault (a
scorer-anchor fault, batch 1's 40 rows over 1e-3, a score line's three readings over 0.05, the full pass over 0.25, the wrong scorer or
arithmetic): the round stops; [NOT COUNTED] a knowing model failed signal use or early skill: it runs on, its cells are reported, not
counted (both knowing models: the round stops); [DROP shown|hidden] candidate or grid mass under 0.5: that model's version goes on the
drop list, the other runs continue; [MODEL] a loss or record fault: that model stops until explained (a control stopped twice is a
missing control); [MISSING RUN] a batch run whose loss rule failed; [RETRY] a technical failure (files missing or unreadable): the
retry rule; [ENV] a reproduction miss: the coordinator applies rv38's environment rule from the job log before batch 1. Answer-format
rules are flags (answers are never counted). --missing TAGS skips models registered missing (OLMo-2-7B after a second out-of-memory
failure). retry-limit --limit H:MM:SS prints a timed-out task's retry limit (1.3 x the limit it ran out at + 0:10:00, rounded up).
Blindness: nothing here prints or uses a 2019-20 accuracy, a probability of a true score, a names gain or any counted measure; the
answer table shows only written mixes and agreement with the run's own likeliest value. The only outcomes read are the pilot set's
(2026-27 and 2024-25, which no counted test uses), by the early-skill gate.

Job-time (called by rv46_job.sbatch; exit 0 pass, 1 fail, 2 unreadable):
    losses LOG | reproduce NEW REF | answers FILE PROMPTS | probs FILE PROMPTS | anchor NEW_LOG OLD_LOG
    scoreanchor --new DIR --old DIR --n 40 --out F       rv38's SR seed-42 adapter rescored: exact (<= 1e-6), environment (<= 1e-3), fault
Coordinator (CPU, after a stage; exit 0 when every gate passes, 1 otherwise):
    pilot --w W [--out F]          every pilot gate, per model, and the reading of each anchor
    batch --stage b1|b2|b3 --w W [--out F]
    reprice --stage pilot|b1|b2 --w W [--sacct F] --limits-out F --prices-out F
    --self-test                    stand-in trees with every gate broken on purpose once; raises on any failure
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rv38_forms import GRID, RESULTS, candidates, other_form, parse, rps_result, sr_dists  # noqa: E402

TAGS = ("l3i", "mn", "q7i", "o7i")
KNOWING = ("l3i", "mn")
TESTS = ("test_all19_dc", "test_all19_mask_dc", "test_all25_dc", "test_all25_mask_dc")
SHOWN = ("test_all19_dc", "test_all25_dc")
SCORER_MD5 = "c944aa0a83fd9476c94d46bc81dd0ba1"
WRAPPER = "code/rv46/fp_mem_rv46.py"
ARITH = "float32 with TF32 products (version a1: forms T and SR)"
OLMO_PEAK_MIB = 23500
SIGNAL_RATIO, EARLY_GAP = 2 / 3, 1.0
ANCHOR_EXACT, ANCHOR_ENV = 1e-6, 1e-3
PILOT_EQ_EXACT, PILOT_EQ_ENV = 1e-6, 1e-3
TRAIN_ANCHOR_TOL = 0.02
STAGING_S, FACTOR, FLOOR_S = 600, 1.3, 1200


class Bad(Exception):
    pass


def need(c, m):
    if not c:
        raise Bad(m)


def rows_of(p):
    return [json.loads(line) for line in open(p, encoding="utf-8") if line.strip()]


def load_json(p):
    try:
        return json.load(open(p))
    except Exception as e:
        raise Bad(f"{p}: {e}")


def md5f(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def meta_of(p):
    m = {}
    for line in open(str(p) + ".meta"):
        k, _, v = line.rstrip("\n").partition("\t")
        m[k] = v
    return m


# ---- job-time checks (rv38's, form SR) ------------------------------------------------------------------------------------------
def check_answers(path, prompts):
    a, pr = load_json(path), rows_of(prompts)
    need(isinstance(a, list) and len(a) == len(pr), f"{path}: {len(a) if isinstance(a, list) else '?'} answers, not {len(pr)}")
    need([x.get("fixture_id") for x in a] == [r["metadata"]["fixture_id"] for r in pr], f"{path}: answers not in the prompt file's order")
    need(all(isinstance(x.get("raw_output"), str) for x in a), f"{path}: an answer without raw_output")
    return a, pr


def check_probs(path, prompts):
    a, pr = load_json(path), rows_of(prompts)
    full = isinstance(a, list) and a and "pick" in a[0]
    if not full:
        need(isinstance(a, list) and len(a) == len(pr), f"{path}: {len(a) if isinstance(a, list) else '?'} rows, not {len(pr)}")
    pr = pr[: len(a)]
    need([x.get("fixture_id") for x in a] == [r["metadata"]["fixture_id"] for r in pr], f"{path}: rows not in the prompt file's order")
    for x, r in zip(a, pr):
        lp = x["lp"]
        want = [v for v, _ in candidates("SR", r)]
        if full:
            want = [want[i] for i in x["pick"]]
        need(len(lp) == len(want), f"{path}: {r['metadata']['fixture_id']} has {len(lp)} candidate rows, not {len(want)}")
        got = [(int(y[0]), int(y[1]), y[2]) for y in lp]
        need(got == [tuple(w) for w in want], f"{path}: {r['metadata']['fixture_id']}'s candidate rows out of order")
        vals = [v for y in lp for v in y[3:]]
        need(all(isinstance(v, (int, float)) and math.isfinite(v) and v <= 1e-6 for v in vals),
             f"{path}: {r['metadata']['fixture_id']} has a non-finite or positive log-probability")
    return a, pr


def cmd_reproduce(new, ref):
    a, b = load_json(new), {r["fixture_id"]: r["raw_output"] for r in load_json(ref)}
    same = sum(r["raw_output"] == b.get(r["fixture_id"]) for r in a)
    print(f"REPRODUCE same raw output on {same} of {len(a)}")
    return 0 if same == len(a) == 8 else 1


def losses(log):
    h = load_json(log)
    tr = [(x.get("step"), x["loss"]) for x in h if "loss" in x]
    ev = [(x.get("epoch"), x["eval_loss"]) for x in h if "eval_loss" in x]
    return tr, ev


def losses_ok(log):
    tr, ev = losses(log)
    return bool(tr) and bool(ev) and all(math.isfinite(v) for _, v in tr + ev) and tr[-1][1] < tr[0][1], tr, ev


def cmd_losses(log):
    ok, tr, ev = losses_ok(log)
    print(f"LOSSES {log}: training {tr[0][1] if tr else None} -> {tr[-1][1] if tr else None} ({len(tr)} logged), evaluation "
          f"{[round(v, 4) for _, v in ev]}: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def anchor_diff(new, old):
    a, b = losses(new), losses(old)
    need(len(a[0]) == len(b[0]) and len(a[1]) == len(b[1]), f"anchor: logged rows {len(a[0])}/{len(a[1])} against {len(b[0])}/{len(b[1])}")
    need([s for s, _ in a[0]] == [s for s, _ in b[0]], "anchor: logged steps differ")
    dt = max(abs(x - y) for (_, x), (_, y) in zip(a[0], b[0]))
    de = max(abs(x - y) for (_, x), (_, y) in zip(a[1], b[1]))
    return dt, de


def cmd_anchor(new, old):
    dt, de = anchor_diff(new, old)
    ok = dt <= TRAIN_ANCHOR_TOL and de <= TRAIN_ANCHOR_TOL
    print(f"TRAINING ANCHOR {'PASS' if ok else 'MISS'}: largest training-loss difference {dt:.4f}, evaluation {de:.4f} (limit 0.02)")
    return 0 if ok else 1


def lp_map(path, n=None):
    return {x["fixture_id"]: [v for y in x["lp"] for v in y[3:]] for x in load_json(path)[:n]}


def max_lp_diff(a_path, b_path, n=None):
    a, b = lp_map(a_path, n), lp_map(b_path, n)
    need(list(a) == list(b)[: len(a)] and len(a) == (n or len(a)), f"rows of {a_path} and {b_path} differ in matches or order")
    return max(abs(x - y) for k in a for x, y in zip(a[k], b[k]))


def anchor_reading(d):
    return "exact" if d <= ANCHOR_EXACT else "environment, continue" if d <= ANCHOR_ENV else "fault"


def cmd_scoreanchor(new, old, n, out):
    rep = {"tests": {}}
    worst = 0.0
    for t in ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask"):
        d = max_lp_diff(Path(new) / f"SR_s42__{t}.json", Path(old) / f"SR_s42__{t}.json", n)
        rep["tests"][t] = d
        worst = max(worst, d)
    rep["max_abs_diff"], rep["reading"] = worst, anchor_reading(worst)
    Path(out).write_text(json.dumps(rep, indent=1))
    print(f"SCORER ANCHOR {rep['reading']}: largest log-probability difference {worst:.2e} over 4 x {n} rows (rv38's stored rows)")
    return 0 if rep["reading"] != "fault" else 1


# ---- distributions -----------------------------------------------------------------------------------------------------------
def dists(path, prompts):
    """Per prompt: rv38_forms.sr_dists (G, Q, mass36, result_mass, c, spread, grid) keyed by fixture id, in file order."""
    a, pr = check_probs(path, prompts)
    return [(r["metadata"]["fixture_id"], sr_dists(x["lp"]), r) for x, r in zip(a, pr)]


def tv(p, q):
    return 0.5 * sum(abs(x - y) for x, y in zip(p, q))


def written(raw):
    v = parse("SR", raw, {"metadata": {}})
    return v  # (h, a, result) or None


def answer_table(ans_path, prompts, dl):
    """Written mixes and agreement with the run's own likeliest value (result line by Q; score line by the grid). No accuracy."""
    a, pr = check_answers(ans_path, prompts)
    lik = {fid: (RESULTS[max(range(3), key=lambda i: d["Q"][i])], max(d["grid"], key=d["grid"].get)) for fid, d, _ in dl}
    w = [(x["fixture_id"], written(x["raw_output"]), other_form("SR", x["raw_output"])) for x in a]
    ok = [v for _, v, _ in w if v is not None]
    res = Counter(v[2] for v in ok)
    sc = Counter(f"{v[0]}-{v[1]}" for v in ok)
    agree_r = sum(v is not None and v[2] == lik[f][0] for f, v, _ in w if f in lik)
    agree_s = sum(v is not None and (v[0], v[1]) == lik[f][1] for f, v, _ in w if f in lik)
    n = len(a)
    flags = []
    if n and res.get("draw", 0) > n / 2:
        flags.append("more than half the written results are draws")
    if ok and max(sc.values()) > 0.6 * n:
        flags.append("one score written for more than 60% of matches")
    if n and agree_r < 0.8 * n:
        flags.append("written result agrees with the likeliest on fewer than 80%")
    if n and agree_s < 0.5 * n:
        flags.append("written score agrees with the likeliest on fewer than 50%")
    follows = sum(v is not None and v[2] == ("home_win" if v[0] > v[1] else "away_win" if v[0] < v[1] else "draw") for _, v, _ in w)
    return {"n": n, "well_formed": len(ok) / n if n else 0.0, "other_form": sum(o for _, _, o in w) / n if n else 0.0,
            "results": dict(res), "top_scores": dict(sc.most_common(3)), "agree_result": agree_r / n if n else 0.0,
            "agree_score": agree_s / n if n else 0.0, "result_follows_score": follows, "report_only_flags": flags}


def mass_rules(dl, name, faults, flags):
    m108 = [d["mass36"] * d["result_mass"] for _, d, _ in dl]
    rm = [d["result_mass"] for _, d, _ in dl]
    out = {"mass108": statistics.mean(m108), "result_mass": statistics.mean(rm), "median_grid_mass": statistics.median(d["mass36"] for _, d, _ in dl),
           "spread_max": max(d["spread"] for _, d, _ in dl)}
    if out["mass108"] < 0.5 or out["result_mass"] < 0.5:
        faults.append(f"[DROP {'hidden' if '_mask' in name else 'shown'}] {name}: candidate mass {out['mass108']:.3f} (108 rows) / "
                      f"{out['result_mass']:.3f} (result lines after a score) under 0.5")
    elif out["mass108"] < 0.9:
        flags.append(f"{name}: candidate mass {out['mass108']:.3f} between 0.5 and 0.9 (reported, continues)")
    return out


# ---- the pilot ---------------------------------------------------------------------------------------------------------------
def job_logs(w, stage, logs="logs/rv46"):
    """{(tag, task): text} of the stage's job logs (pr-rv46-<stage>-<tag>[-<task>]-<job>.out). A retried task's logs (its first start
    and its retry) are joined in time order, so its lines from both starts are read together (draft 2, review 2 B2)."""
    out = {}
    for p in sorted(Path(w, logs).glob(f"pr-rv46-{stage}-*.out"), key=lambda p: (p.stat().st_mtime, p.name)):
        m = re.match(rf"pr-rv46-{stage}-(l3i|mn|q7i|o7i)(?:-(scoreanchor|trainanchor))?-\d+\.out$", p.name)
        if m:
            k = (m[1], m[2] or ("noline" if stage == "noline" else "train"))
            out[k] = out.get(k, "") + p.read_text(errors="replace")
    return out


def card_peak(text):
    m = re.findall(r"^CARD PEAK MiB (\d+)", text or "", re.M)
    return max(int(x) for x in m) if m else None


def check_meta(path, tag, seed, stage, w, faults, scorer_ok=(SCORER_MD5,)):
    try:
        m = meta_of(path)
    except FileNotFoundError:
        faults.append(f"[MODEL] {path}: no .meta record")
        return
    trf = "data/prompts_rv46/train_SR_dc.jsonl"
    want = {"tag": tag, "form": "SR", "seed": str(seed), "stage": stage, "train_file": trf}
    for k, v in want.items():
        if m.get(k) != v:
            faults.append(f"[MODEL] {path}: record {k} = {m.get(k)!r}, not {v!r}")
    if Path(w, trf).exists() and m.get("train_md5") != md5f(Path(w, trf)):
        faults.append(f"[MODEL] {path}: record train_md5 is not the training file's")
    if m.get("kind") == "probs":
        if m.get("code_md5") not in scorer_ok or m.get("arithmetic") != ARITH:
            faults.append(f"[STOP] {path}: scored by {m.get('code')} ({m.get('code_md5')}) in {m.get('arithmetic')!r}, not the registered scorer in '{ARITH}'")


def signal_use(w, root, tag, dc, rv38_root):
    """Mean total variation of the grid-summed result probabilities (G) from Dixon-Coles's, on the first 40 rows of 2025-26 names
    shown and hidden: this round's seed-42 adapter against rv38's no-signal seed-42 adapter (its stored rows). No outcome is read."""
    d46, d38 = [], []
    for t, t38 in (("head40_test_all25_dc", "test_all25"), ("head40_test_all25_mask_dc", "test_all25_mask")):
        dl = dists(Path(w, root, tag, "probs", f"SR_s42__{t}.json"), Path(w, "data/prompts_rv46", f"{t}.jsonl"))
        old = load_json(Path(w, rv38_root, tag, "probs", f"SR_s42__{t38}.json"))[:40]
        need([x["fixture_id"] for x in old] == [f for f, _, _ in dl], f"rv38's rows of {t38} are not the same 40 matches")
        for (f, d, _), x in zip(dl, old):
            p = dc[str(f)]["p"]
            d46.append(tv(d["G"], p))
            d38.append(tv(sr_dists(x["lp"])["G"], p))
    a, b = statistics.mean(d46), statistics.mean(d38)
    return {"tv_rv46": a, "tv_rv38_no_signal": b, "ratio": a / b if b > 0 else float("inf"), "n": len(d46),
            "passes": a <= SIGNAL_RATIO * b}


def early_skill(w, root, tag, dc):
    """RPS (x 100) of G on the pilot's 260 after-cutoff matches against Dixon-Coles's on the same matches."""
    dl = dists(Path(w, root, tag, "probs", "SR_s42__test_pilot_dc.json"), Path(w, "data/prompts_rv46/test_pilot_dc.jsonl"))
    f = 100 * statistics.mean(rps_result(d["G"], r["metadata"]["result"]) for _, d, r in dl)
    g = 100 * statistics.mean(rps_result(dc[str(fid)]["p"], r["metadata"]["result"]) for fid, _, r in dl)
    s26 = [(d, r, fid) for fid, d, r in dl if r["metadata"].get("season") == 2026]
    f26 = 100 * statistics.mean(rps_result(d["G"], r["metadata"]["result"]) for d, r, _ in s26) if s26 else None
    g26 = 100 * statistics.mean(rps_result(dc[str(fid)]["p"], r["metadata"]["result"]) for _, r, fid in s26) if s26 else None
    return {"rps_forecaster": f, "rps_dc": g, "gap": f - g, "n": len(dl), "passes": f - g <= EARLY_GAP,
            "reported_2026_27_only": {"n": len(s26), "gap": (f26 - g26) if s26 else None}}


def full_pass(w, root, tag):
    worst = 0.0
    for t in ("head40_test_all19_dc", "head40_test_all25_mask_dc"):
        full = load_json(Path(w, root, tag, "probs_check", f"full_SR_s42__{t}.json"))
        bat = load_json(Path(w, root, tag, "probs", f"SR_s42__{t}.json"))
        for x in full:
            b = next(y for y in bat if y["fixture_id"] == x["fixture_id"])
            for j, row in zip(x["pick"], x["lp"]):
                worst = max(worst, max(abs(u - v) for u, v in zip(row[3:], b["lp"][j][3:])))
    return worst


def verdict(rep, stage):
    """The registered consequence of every classified fault (review 2, M4-M6)."""
    v = {"stop": [], "not_counted": [], "drops": [], "missing_runs": [], "model_stopped": [], "retry": [], "env": []}
    for tag in TAGS:
        r = rep.get(tag, {})
        if r.get("missing_registered"):
            v["model_stopped"].append(tag)
            continue
        for f in r.get("faults", []):
            cls = f[1:f.index("]")] if f.startswith("[") else "MODEL"
            if cls == "STOP":
                v["stop"].append(f"{tag}: {f}")
            elif cls == "NOT COUNTED":
                v["not_counted"].append(tag)
            elif cls.startswith("DROP"):
                v["drops"].append(f"{tag} {cls.split()[1]}")
            elif cls == "MISSING RUN":
                v["missing_runs"].append(f"{tag} {stage}")
            elif cls == "RETRY":
                v["retry"].append(f"{tag}: {f}")
            elif cls == "ENV":
                v["env"].append(tag)
            else:
                v["model_stopped"].append(tag)
    for k in v:
        v[k] = sorted(set(v[k]))
    out_k = set(v["not_counted"]) | set(v["model_stopped"])
    if all(k in out_k for k in KNOWING):
        v["stop"].append("neither knowing model can be counted")
    if all(c in v["model_stopped"] for c in ("q7i", "o7i")):
        v["stop"].append("neither control can be read (H1-H3 not completed)")
    v["continue"] = not v["stop"]
    return v


def print_verdict(v, stage):
    print(f"VERDICT {stage}: {'CONTINUE' if v['continue'] else 'STOP'}"
          + "".join(f"; {k.replace('_', ' ')}: {', '.join(v[k])}" for k in ("not_counted", "drops", "missing_runs", "model_stopped", "env") if v[k])
          + (f"; retry first: {len(v['retry'])} item(s)" if v["retry"] else "") + (f"; stop: {v['stop']}" if v["stop"] else ""))


def cmd_pilot(w, out=None, root="results_rv46_pilot", runs="runs_rv46_pilot", logs="logs/rv46", rv38_root="results_rv38", missing=()):
    w = Path(w)
    dc = load_json(w / "data/prompts_rv46/dc_rv46.json")
    logs_by = job_logs(w, "pilot", logs)
    rep, all_faults = {}, []
    for tag in TAGS:
        faults, flags, r = [], [], {}
        if tag in missing:
            rep[tag] = {"missing_registered": True, "faults": [], "flags": []}
            print(f"PILOT {tag}: MISSING (registered: a second out-of-memory failure, or listed by the coordinator)")
            continue
        try:
            text = logs_by.get((tag, "train"), "")
            r["reproduce"] = "8 of 8" if "REPRODUCE same raw output on 8 of 8" in text else "MISS or absent"
            if r["reproduce"] != "8 of 8":
                faults.append("[ENV] the 8-answer reproduction did not give 8 of 8 (rv38's rule decides: environment or fault, from the job log)")
            ok, tr, ev = losses_ok(w / runs / tag / "SR_s42" / "trainer_log.json")
            r["losses"] = {"first": tr[0][1], "last": tr[-1][1], "eval": [v for _, v in ev], "pass": ok}
            if not ok:
                faults.append("[MODEL] the training loss rule failed")
            files = [f"head40_{t}" for t in TESTS] + [f"long_{t}" for t in TESTS] + (["test_pilot_dc"] if tag in KNOWING else [])
            r["files"] = {}
            for stem in files:
                p = w / root / tag / "probs" / f"SR_s42__{stem}.json"
                dl = dists(p, w / "data/prompts_rv46" / f"{stem}.jsonl")
                x = mass_rules(dl, f"{tag} {stem}", faults, flags)
                if x["median_grid_mass"] < 0.5:
                    faults.append(f"[DROP {'hidden' if '_mask' in stem else 'shown'}] {tag} {stem}: median grid mass {x['median_grid_mass']:.3f} under 0.5")
                if x["spread_max"] > 0.05:
                    faults.append(f"[STOP] {tag} {stem}: a score line's three readings differ by {x['spread_max']:.4f} > 0.05")
                if stem.startswith("head40_test_all"):
                    x["consistency_c"] = statistics.mean(d["c"] for _, d, _ in dl)
                    if x["consistency_c"] < 0.95 and tag in KNOWING:
                        flags.append(f"{tag} {stem}: consistency c {x['consistency_c']:.3f} under 0.95 (a flag; nothing changes)")
                check_meta(p, tag, 42, "pilot", w, faults, (SCORER_MD5, md5f(w / WRAPPER) if (w / WRAPPER).exists() else SCORER_MD5))
                r["files"][stem] = x
            r["full_pass_max_diff"] = full_pass(w, root, tag)
            if r["full_pass_max_diff"] > 0.25:
                faults.append(f"[STOP] full pass against batched {r['full_pass_max_diff']:.3f} > 0.25")
            r["answers"] = {}
            for t in SHOWN:
                stem = f"head40_{t}"
                p = w / root / tag / f"SR_s42__{stem}.json"
                dl = dists(w / root / tag / "probs" / f"SR_s42__{stem}.json", w / "data/prompts_rv46" / f"{stem}.jsonl")
                tab = answer_table(p, w / "data/prompts_rv46" / f"{stem}.jsonl", dl)
                check_meta(p, tag, 42, "pilot", w, faults)
                if tab["well_formed"] < 1.0 or tab["other_form"] > 0:  # a flag (review 2 M4): answers are never counted
                    flags.append(f"{tag} {stem}: {tab['well_formed']:.3f} well formed, {tab['other_form']:.3f} another form (40 of 40 expected)")
                flags += [f"{tag} {stem}: {x}" for x in tab["report_only_flags"]]
                r["answers"][stem] = tab
            r["card_peak_mib"] = card_peak(text)
            if r["card_peak_mib"] is None:
                faults.append("[RETRY] no CARD PEAK line in the job log")
            elif tag == "o7i" and r["card_peak_mib"] > OLMO_PEAK_MIB:
                flags.append(f"OLMo-2-7B's card peak {r['card_peak_mib']} MiB > {OLMO_PEAK_MIB}: write 'o7i' to logs/rv46/memfix_rv46.txt before batch 1 (the registered fallback)")
                r["memfix_needed"] = True
            if tag in KNOWING:
                r["signal_use"] = signal_use(w, root, tag, dc, rv38_root)
                if not r["signal_use"]["passes"]:
                    faults.append(f"[NOT COUNTED] SIGNAL USE: distance from Dixon-Coles {r['signal_use']['tv_rv46']:.4f} is more than two-thirds of the "
                                  f"no-signal twin's {r['signal_use']['tv_rv38_no_signal']:.4f} (its cells are reported, not counted)")
                r["early_skill"] = early_skill(w, root, tag, dc)
                if not r["early_skill"]["passes"]:
                    faults.append(f"[NOT COUNTED] EARLY SKILL: RPS {r['early_skill']['gap']:+.2f} points from Dixon-Coles on {r['early_skill']['n']} after-cutoff "
                                  f"matches, over +1.0 (its cells are reported, not counted)")
                a = w / root / tag / "anchor" / "anchor.json"
                r["scorer_anchor"] = load_json(a)["reading"] if a.exists() else "absent"
                if r["scorer_anchor"] == "fault":
                    faults.append("[STOP] the scorer anchor reads fault")
                elif r["scorer_anchor"] == "absent":
                    faults.append("[RETRY] the scorer anchor's result is absent")
            if tag == "l3i":
                ta = logs_by.get(("l3i", "trainanchor"), "")
                r["training_anchor"] = "PASS" if "TRAINING ANCHOR PASS" in ta else "MISS (Q5 reads 'not completed')" if "TRAINING ANCHOR MISS" in ta else "absent"
                if r["training_anchor"] == "absent":
                    faults.append("[RETRY] no training-anchor result")
        except (Bad, FileNotFoundError, KeyError, StopIteration, ValueError) as e:
            faults.append(f"[RETRY] unreadable: {type(e).__name__}: {e}")
        r["faults"], r["flags"] = faults, flags
        rep[tag] = r
        all_faults += [f"{tag}: {x}" for x in faults]
        print(f"PILOT {tag}: {'PASS' if not faults else 'FAULTS ' + str(len(faults))}"
              + (f"; signal use {r['signal_use']['ratio']:.3f} of the twin's distance; early skill {r['early_skill']['gap']:+.2f} RPS points"
                 if tag in KNOWING and "signal_use" in r and "early_skill" in r else "")
              + (f"; card peak {r.get('card_peak_mib')} MiB" if r.get("card_peak_mib") else ""))
        for x in faults:
            print(f"   FAULT {x}")
        for x in flags:
            print(f"   flag  {x}")
    rep["all_faults"] = all_faults
    rep["verdict"] = verdict(rep, "pilot")
    if out:
        Path(out).write_text(json.dumps(rep, indent=1, default=str))
    print(f"READER pilot: {len(all_faults)} fault(s)")
    print_verdict(rep["verdict"], "pilot")
    return 0 if not all_faults else 1


# ---- the batches -------------------------------------------------------------------------------------------------------------
def cmd_batch(w, stage, out=None, root="results_rv46", runs="runs_rv46", pilot_root="results_rv46_pilot", cut_file="logs/rv46/cut_rv46.txt"):
    w = Path(w)
    seed = {"b1": 42, "b2": 43, "b3": 44}[stage]
    cuts = set(Path(w, cut_file).read_text().split("\n")) if Path(w, cut_file).exists() else set()
    rep, all_faults = {}, []
    for tag in TAGS:
        if f"{stage} {tag}" in cuts:
            rep[tag] = {"cut": True}
            continue
        faults, flags, r = [], [], {"files": {}, "answers": {}}
        try:
            ok, tr, ev = losses_ok(w / runs / tag / f"SR_s{seed}" / "trainer_log.json")
            r["losses_pass"] = ok
            if not ok:
                faults.append("[MISSING RUN] the training loss rule failed")
            dls = {}
            for t in TESTS:
                p = w / root / tag / "probs" / f"SR_s{seed}__{t}.json"
                dl = dists(p, w / "data/prompts_rv46" / f"{t}.jsonl")
                dls[t] = dl
                r["files"][t] = mass_rules(dl, f"{tag} {t}", faults, flags)
                check_meta(p, tag, seed, stage, w, faults, (SCORER_MD5, md5f(w / WRAPPER) if (w / WRAPPER).exists() else SCORER_MD5))
                if stage == "b1":  # the pilot's 40 rows of the same adapter, code and card model must come back
                    d = max_lp_diff(w / pilot_root / tag / "probs" / f"SR_s42__head40_{t}.json", p, 40)
                    r["files"][t]["pilot_rows_max_diff"] = d
                    if d > PILOT_EQ_ENV:
                        faults.append(f"[STOP] {t}: the first 40 rows differ from the pilot's by {d:.2e} (> 1e-3)")
                    elif d > PILOT_EQ_EXACT:
                        flags.append(f"{t}: the first 40 rows differ from the pilot's by {d:.2e} (environment; recorded)")
            for t in SHOWN:
                p = w / root / tag / f"SR_s{seed}__{t}.json"
                tab = answer_table(p, w / "data/prompts_rv46" / f"{t}.jsonl", dls[t])
                check_meta(p, tag, seed, stage, w, faults)
                if tab["well_formed"] < 0.98 or tab["other_form"] > 0.02:  # a flag (review 2 M4)
                    flags.append(f"{t}: {tab['well_formed']:.3f} well formed, {tab['other_form']:.3f} another form (>= 0.98 and <= 0.02 expected)")
                flags += [f"{t}: {x}" for x in tab["report_only_flags"]]
                r["answers"][t] = tab
        except (Bad, FileNotFoundError, KeyError, ValueError) as e:
            faults.append(f"[RETRY] unreadable: {type(e).__name__}: {e}")
        r["faults"], r["flags"] = faults, flags
        rep[tag] = r
        all_faults += [f"{tag}: {x}" for x in faults]
        print(f"BATCH {stage} {tag}: {'PASS' if not faults else 'FAULTS ' + str(len(faults))}")
        for x in faults:
            print(f"   FAULT {x}")
        for x in flags:
            print(f"   flag  {x}")
    rep["all_faults"] = all_faults
    rep["verdict"] = verdict(rep, stage)
    if out:
        Path(out).write_text(json.dumps(rep, indent=1, default=str))
    print(f"READER {stage}: {len(all_faults)} fault(s)")
    print_verdict(rep["verdict"], stage)
    return 0 if not all_faults else 1


# ---- re-price ----------------------------------------------------------------------------------------------------------------
def parse_log(text):
    g = lambda pat: [float(x) for x in re.findall(pat, text, re.M)]
    files = [(m[0], int(m[1]), float(m[2])) for m in re.findall(r"^wrote \S+/SR_s\d+__(\S+?)\.json: (\d+) prompts in (\d+)s", text, re.M)]
    ans = [(int(m[0]), float(m[1])) for m in re.findall(r"^wrote \S+: (\d+) answers in (\d+)s", text, re.M)]
    top = lambda pat: max(g(pat) or [0.0])
    tot = lambda pat: sum(g(pat) or [0.0])
    # a retried task's joined logs: staging, training, reproduction and checks counted once (the largest), the scorer's and the job's
    # seconds added over the starts (a start killed at its limit prints no JOB SECONDS: its parts are restated from their rates)
    return {"stage_s": top(r"^STAGE SECONDS (\d+)"), "reproduce_s": top(r"^REPRODUCE SECONDS (\d+)"), "train_s": top(r"^TRAIN SECONDS (\d+)"),
            "probs_s": tot(r"^PROBS SECONDS (\d+)"), "answer_s": g(r"^ANSWER SECONDS (\d+)"), "check_s": top(r"^PILOT CHECK SECONDS (\d+)"),
            "job_s": tot(r"^JOB SECONDS (\d+)"), "files": files, "answers": ans, "has_job": bool(re.search(r"^JOB SECONDS \d+", text, re.M))}


def restate(x, kind):
    """The next stage's time (seconds) of one model's task from one log. kind: 'b1' (from the pilot: 4 x 380 rows and 2 x 380 answers,
    no training), 'train' (the same plus training), 'noline' (2 x 380 rows, from a batch log), 'same' (a batch log, restated as itself)."""
    need(x["has_job"], "a log without a JOB SECONDS line")  # a line of 0 s is a log (a stand-in job can take under a second)
    head = [(n, t) for s, n, t in x["files"] if s.startswith("head40_test_all") or s.startswith("test_all")]
    need(head, "a log without the test files' scorer lines")
    rate = sum(t for _, t in head) / max(1, sum(n for n, _ in head))
    load = max(0.0, x["probs_s"] - sum(t for _, _, t in x["files"]))
    arate = max(t / n for n, t in x["answers"]) if x["answers"] else 0.0
    aload = max(0.0, max(x["answer_s"]) - max(t for _, t in x["answers"])) if x["answers"] and x["answer_s"] else 0.0
    fixed = max(0.0, x["job_s"] - x["stage_s"] - x["reproduce_s"] - x["train_s"] - x["probs_s"] - (max(x["answer_s"]) if x["answer_s"] else 0.0) - x["check_s"])
    if kind == "same":
        return x["job_s"]
    if kind == "noline":
        return x["stage_s"] + load + 2 * 380 * rate + fixed
    t = x["stage_s"] + load + 4 * 380 * rate + aload + 380 * arate + fixed
    return t + (x["train_s"] if kind == "train" else 0.0)


def retry_limit(limit):
    """A timed-out task's retry limit (registration, Stop rules): 1.3 x the limit it ran out at + 0:10:00, rounded up to the minute
    (its measured time is at least that limit; the retry keeps finished outputs, so it needs less)."""
    h, m, s_ = (int(x) for x in limit.split(":"))
    return limit_of(h * 3600 + m * 60 + s_)


def limit_of(sec):
    s = max(FLOOR_S, FACTOR * sec + STAGING_S)
    m = math.ceil(s / 60)
    return f"{m // 60}:{m % 60:02d}:00"


def cmd_reprice(w, stage, limits_out, prices_out, logs="logs/rv46", sacct=None):  # sacct: reserved (the logs' JOB SECONDS are used)
    """pilot -> limits of b1 (and prices of b1, b2, b3); b1 -> limits of b2 (prices b2, b3); b2 -> limits of b3 (prices b3) and of noline."""
    w = Path(w)
    lg = job_logs(w, stage, logs)
    pilot_logs = job_logs(w, "pilot", logs)
    rows, lim_lines = [], []
    for tag in TAGS:
        x = parse_log(lg[(tag, "train")])
        tr = parse_log(pilot_logs[(tag, "train")])["train_s"]
        if stage == "pilot":
            plan = {"b1": restate(x, "b1"), "b2": restate(x, "train"), "b3": restate(x, "train")}
        elif stage == "b1":
            plan = {"b2": x["job_s"] + tr, "b3": x["job_s"] + tr}
        else:
            plan = {"b3": x["job_s"]}
            if tag in KNOWING:
                plan["noline"] = restate(parse_log(job_logs(w, "b1", logs)[(tag, "train")]), "noline")
        nxt = {"pilot": "b1", "b1": "b2", "b2": "b3"}[stage]
        for s, sec in plan.items():
            rows.append((s, tag, sec / 3600, limit_of(sec)))
            if s == nxt or s == "noline":
                lim_lines.append(f"{s} {tag} {limit_of(sec)}")
    order = ("b1", "b2", "b3", "noline")
    rows.sort(key=lambda r: (order.index(r[0]), TAGS.index(r[1])))
    lp = Path(limits_out)
    old = lp.read_text().splitlines() if lp.exists() else []
    have = {tuple(l.split()[:2]) for l in old if l.strip()}
    clash = [l for l in lim_lines if tuple(l.split()[:2]) in have]
    need(not clash, f"limits already written for {clash[:2]}; never over existing lines")
    lp.write_text("\n".join(old + lim_lines) + "\n")
    Path(prices_out).write_text("".join(f"{s} {g} {h:.4f} {l}\n" for s, g, h, l in rows if s != "noline"))
    for s, g, h, l in rows:
        print(f"REPRICE {s} {g}: {h:.3f} GPU-hours, limit {l}")
    print(f"then: python code/rv46/budget_rv46.py --release {prices_out}")
    return 0


# ---- self-test ---------------------------------------------------------------------------------------------------------------
def _grid_lp(lam, mu, follow=0.98, mass=0.95, shift=0.0, rmass=1.0):
    ps = {(h, a): math.exp(-lam - mu) * lam ** h * mu ** a / (math.factorial(h) * math.factorial(a)) for h, a in GRID}
    z = sum(ps.values()) / mass
    out = []
    for r in RESULTS:
        for h, a in GRID:
            own = "home_win" if h > a else "away_win" if h < a else "draw"
            out.append([h, a, r, math.log(ps[(h, a)] / z) + shift, math.log(rmass * (follow if r == own else (1 - follow) / 2))])
    return out


def self_test():
    bad = []

    def chk(c, m):
        if not c:
            bad.append(m)
    # every gate on hand-made rows and files
    with tempfile.TemporaryDirectory() as td:
        w = Path(td)
        pd = w / "data/prompts_rv46"
        pd.mkdir(parents=True)

        def prow(fid, season, res="home_win", score="1-0", elo=(1500, 1500)):
            return {"messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "x"}, {"role": "assistant", "content": "y"}],
                    "metadata": {"fixture_id": fid, "season": season, "result": res, "score": score, "elo_h": elo[0], "elo_a": elo[1]}}
        stems = [f"head40_{t}" for t in TESTS] + [f"long_{t}" for t in TESTS] + ["test_pilot_dc"] + list(TESTS)
        sizes = {s: 40 if s.startswith("head40") else 8 if s.startswith("long") else 260 if s == "test_pilot_dc" else 380 for s in stems}
        prompts = {}
        for s in stems:
            n = sizes[s]
            base = 1000 if "19" in s else 5000 if "25" in s else 9000
            rs = [prow(base + i, 2019, ("home_win", "draw", "away_win")[i % 3], ("1-0", "1-1", "0-1")[i % 3]) for i in range(n)]
            prompts[s] = rs
            (pd / f"{s}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rs))
        (pd / "train_SR_dc.jsonl").write_text("{}\n")
        dc = {}
        for s in stems:
            for r in prompts[s]:
                dc[str(r["metadata"]["fixture_id"])] = {"p": [0.45, 0.27, 0.28]}
        (pd / "dc_rv46.json").write_text(json.dumps(dc))
        # 1. job-time rows check, answers check, losses, anchors
        rows40 = [{"sample_idx": i, "fixture_id": r["metadata"]["fixture_id"], "lead": "", "lp": _grid_lp(1.4, 1.1)} for i, r in enumerate(prompts["head40_test_all19_dc"])]
        f = w / "r.json"
        f.write_text(json.dumps(rows40))
        check_probs(f, pd / "head40_test_all19_dc.jsonl")
        for name, mut in (("a short file", lambda x: x[:-1]), ("a row out of order", lambda x: [x[1], x[0]] + x[2:]),
                          ("a positive log-probability", lambda x: [dict(x[0], lp=[[0, 0, "home_win", 0.5, -1.0]] + x[0]["lp"][1:])] + x[1:]),
                          ("107 rows", lambda x: [dict(x[0], lp=x[0]["lp"][:107])] + x[1:])):
            f.write_text(json.dumps(mut(json.loads(json.dumps(rows40)))))
            try:
                check_probs(f, pd / "head40_test_all19_dc.jsonl")
                bad.append(f"rows check passed {name}")
            except Bad:
                pass
        lg = lambda vals, ev: [{"step": 5 * (i + 1), "loss": v} for i, v in enumerate(vals)] + [{"epoch": i + 1, "eval_loss": e} for i, e in enumerate(ev)]
        (w / "a.json").write_text(json.dumps(lg([2.3, 1.0, 0.3], [0.6, 0.55, 0.6])))
        (w / "b.json").write_text(json.dumps(lg([2.31, 1.01, 0.31], [0.61, 0.56, 0.61])))
        (w / "c.json").write_text(json.dumps(lg([2.3, 1.0, 0.36], [0.6, 0.55, 0.6])))
        (w / "n.json").write_text(json.dumps(lg([2.3, float("nan"), 0.3], [0.6, 0.55, 0.6])))
        (w / "u.json").write_text(json.dumps(lg([0.3, 1.0, 2.3], [0.6, 0.55, 0.6])))
        chk(cmd_losses(w / "a.json") == 0 and cmd_losses(w / "n.json") == 1 and cmd_losses(w / "u.json") == 1, "losses rule")
        chk(cmd_anchor(w / "b.json", w / "a.json") == 0 and cmd_anchor(w / "c.json", w / "a.json") == 1, "training anchor 0.02")
        chk([anchor_reading(x) for x in (0.0, 5e-7, 5e-4, 2e-3)] == ["exact", "exact", "environment, continue", "fault"], "scorer anchor readings")
        # 2. a clean pilot tree
        root = w / "results_rv46_pilot"
        rv38 = w / "results_rv38"

        def write_rows(path, stem, lam=1.4, mu=1.1, follow=0.98, mass=0.95, meta_extra=None, seed=42, stage="pilot", tag="l3i", n=None, rmass=1.0):
            rs = prompts[stem][: n or len(prompts[stem])]
            data = [{"sample_idx": i, "fixture_id": r["metadata"]["fixture_id"], "lead": "", "lp": _grid_lp(lam, mu, follow, mass, rmass=rmass)} for i, r in enumerate(rs)]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))
            m = {"kind": "probs", "code": "code/rv46/form_probs_a1.py", "code_md5": SCORER_MD5, "tag": tag, "form": "SR", "seed": str(seed),
                 "stage": stage, "train_file": "data/prompts_rv46/train_SR_dc.jsonl", "train_md5": md5f(pd / "train_SR_dc.jsonl"), "arithmetic": ARITH}
            m.update(meta_extra or {})
            Path(str(path) + ".meta").write_text("".join(f"{k}\t{v}\n" for k, v in m.items()))
            return data

        def write_answers(path, stem, tag, seed=42, stage="pilot", raw="Score: 1-1\nPrediction: draw\nReasoning: r", n=None):
            rs = prompts[stem][: n or len(prompts[stem])]
            path.write_text(json.dumps([{"fixture_id": r["metadata"]["fixture_id"], "raw_output": raw} for r in rs]))
            m = {"kind": "one_start", "tag": tag, "form": "SR", "seed": str(seed), "stage": stage, "train_file": "data/prompts_rv46/train_SR_dc.jsonl",
                 "train_md5": md5f(pd / "train_SR_dc.jsonl")}
            Path(str(path) + ".meta").write_text("".join(f"{k}\t{v}\n" for k, v in m.items()))
        (w / "logs/rv46").mkdir(parents=True)
        for tag in TAGS:
            for stem in [f"head40_{t}" for t in TESTS] + [f"long_{t}" for t in TESTS] + (["test_pilot_dc"] if tag in KNOWING else []):
                write_rows(root / tag / "probs" / f"SR_s42__{stem}.json", stem, tag=tag)
            for t in ("head40_test_all19_dc", "head40_test_all25_mask_dc"):
                bat = load_json(root / tag / "probs" / f"SR_s42__{t}.json")[:4]
                full = [{"sample_idx": x["sample_idx"], "fixture_id": x["fixture_id"], "lead": "", "pick": [0, 54, 107],
                         "lp": [x["lp"][j] for j in (0, 54, 107)]} for x in bat]
                (root / tag / "probs_check").mkdir(parents=True, exist_ok=True)
                (root / tag / "probs_check" / f"full_SR_s42__{t}.json").write_text(json.dumps(full))
            for t in SHOWN:
                write_answers(root / tag / f"SR_s42__head40_{t}.json", f"head40_{t}", tag)
            rd = w / "runs_rv46_pilot" / tag / "SR_s42"
            rd.mkdir(parents=True)
            (rd / "trainer_log.json").write_text(json.dumps(lg([2.3, 1.0, 0.3], [0.6, 0.55, 0.6])))
            peak = 23180 if tag == "o7i" else 12000
            (w / "logs/rv46" / f"pr-rv46-pilot-{tag}-100{TAGS.index(tag)}.out").write_text(
                f"REPRODUCE same raw output on 8 of 8\nSTAGE SECONDS 60\nREPRODUCE SECONDS 90\nTRAIN SECONDS 300\n"
                f"wrote x/SR_s42__head40_test_all19_dc.json: 40 prompts in 52s\nwrote x/SR_s42__head40_test_all19_mask_dc.json: 40 prompts in 52s\n"
                f"wrote x/SR_s42__head40_test_all25_dc.json: 40 prompts in 52s\nwrote x/SR_s42__head40_test_all25_mask_dc.json: 40 prompts in 52s\n"
                f"wrote x/SR_s42__long_test_all19_dc.json: 8 prompts in 12s\nPROBS SECONDS 440 (9 files)\n"
                f"wrote y: 40 answers in 74s\nANSWER SECONDS 100 head40_test_all19_dc\nwrote y: 40 answers in 76s\nANSWER SECONDS 104 head40_test_all25_dc\n"
                f"PILOT CHECK SECONDS 60\nCARD PEAK MiB {peak}\nJOB SECONDS 1100\nRV46 DONE {tag} train s42\n")
            if tag in KNOWING:
                (root / tag / "anchor").mkdir(parents=True, exist_ok=True)
                (root / tag / "anchor" / "anchor.json").write_text(json.dumps({"reading": "exact"}))
                for t38 in ("test_all25", "test_all25_mask"):  # rv38's no-signal rows: further from Dixon-Coles (flat)
                    p = rv38 / tag / "probs" / f"SR_s42__{t38}.json"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    stem = "head40_test_all25_dc" if t38 == "test_all25" else "head40_test_all25_mask_dc"
                    p.write_text(json.dumps([{"sample_idx": i, "fixture_id": r["metadata"]["fixture_id"], "lead": "", "lp": _grid_lp(1.15, 1.15)}
                                             for i, r in enumerate(prompts[stem])]))
        (w / "logs/rv46/pr-rv46-pilot-l3i-trainanchor-1009.out").write_text("TRAINING ANCHOR PASS: ...\n")
        rc = cmd_pilot(w, w / "pilot.json")
        rep = load_json(w / "pilot.json")
        chk(rc == 0 and not rep["all_faults"], f"a clean pilot has faults: {rep['all_faults'][:4]}")
        # 3. each pilot gate broken on purpose once
        def broken(desc, setup, undo, want):
            setup()
            rc = cmd_pilot(w, w / "pilot.json")
            faults = " | ".join(load_json(w / "pilot.json")["all_faults"])
            undo()
            if rc == 0 or want not in faults:
                bad.append(f"pilot gate not caught: {desc} ({faults[:200]})")

        def swap(path, text):
            old = Path(path).read_text()
            return (lambda: Path(path).write_text(text)), (lambda: Path(path).write_text(old))
        p_l = root / "l3i/probs/SR_s42__head40_test_all25_dc.json"
        p_l_old = p_l.read_text()
        broken("signal not used (the forecaster as far from Dixon-Coles as the twin)",
               lambda: [write_rows(root / "l3i/probs" / f"SR_s42__{s}.json", s, lam=1.15, mu=1.15) for s in ("head40_test_all25_dc", "head40_test_all25_mask_dc")],
               lambda: [write_rows(root / "l3i/probs" / f"SR_s42__{s}.json", s) for s in ("head40_test_all25_dc", "head40_test_all25_mask_dc")], "SIGNAL USE")
        broken("no early skill (a flat forecaster on the pilot set)",
               lambda: write_rows(root / "mn/probs/SR_s42__test_pilot_dc.json", "test_pilot_dc", lam=0.3, mu=3.0, tag="mn"),
               lambda: write_rows(root / "mn/probs/SR_s42__test_pilot_dc.json", "test_pilot_dc", tag="mn"), "EARLY SKILL")
        broken("candidate mass under 0.5", lambda: write_rows(root / "q7i/probs/SR_s42__long_test_all25_dc.json", "long_test_all25_dc", mass=0.3, tag="q7i"),
               lambda: write_rows(root / "q7i/probs/SR_s42__long_test_all25_dc.json", "long_test_all25_dc", tag="q7i"), "candidate mass")
        broken("result lines that do not follow (mass after a score)", lambda: write_rows(root / "o7i/probs/SR_s42__head40_test_all19_dc.json",
               "head40_test_all19_dc", rmass=0.3, tag="o7i"), lambda: write_rows(root / "o7i/probs/SR_s42__head40_test_all19_dc.json", "head40_test_all19_dc", tag="o7i"),
               "candidate mass")
        broken("a scorer other than the registered one", lambda: write_rows(root / "mn/probs/SR_s42__head40_test_all19_dc.json", "head40_test_all19_dc",
               meta_extra={"code_md5": "41e449d528eff87352e858afeaf93a75"}, tag="mn"),
               lambda: write_rows(root / "mn/probs/SR_s42__head40_test_all19_dc.json", "head40_test_all19_dc", tag="mn"), "not the registered scorer")
        broken("a record of another seed", lambda: write_rows(root / "q7i/probs/SR_s42__head40_test_all25_dc.json", "head40_test_all25_dc", seed=43, tag="q7i"),
               lambda: write_rows(root / "q7i/probs/SR_s42__head40_test_all25_dc.json", "head40_test_all25_dc", tag="q7i"), "record seed")
        a1, u1 = swap(root / "l3i/SR_s42__head40_test_all19_dc.json", json.dumps([{"fixture_id": r["metadata"]["fixture_id"], "raw_output": "Prediction: draw"}
                                                                                   for r in prompts["head40_test_all19_dc"]]))
        a1()
        rc = cmd_pilot(w, w / "pilot.json")
        rep = load_json(w / "pilot.json")
        u1()
        chk(rc == 0 and rep["verdict"]["continue"] and any("well formed" in f for f in rep["l3i"]["flags"]),
            "malformed pilot answers should be a flag (review 2 M4), not a fault")
        fp = root / "o7i/probs_check/full_SR_s42__head40_test_all19_dc.json"
        full_bad = json.loads(fp.read_text())
        full_bad[0]["lp"][1][3] -= 0.4
        a2, u2 = swap(fp, json.dumps(full_bad))
        broken("a full pass 0.4 off", a2, u2, "full pass")
        lgp = w / "logs/rv46/pr-rv46-pilot-mn-1001.out"
        a3, u3 = swap(lgp, lgp.read_text().replace("8 of 8", "7 of 8"))
        broken("a reproduction miss", a3, u3, "reproduction")
        an = root / "l3i/anchor/anchor.json"
        a4, u4 = swap(an, json.dumps({"reading": "fault"}))
        broken("a scorer anchor fault", a4, u4, "scorer anchor")
        tl = w / "runs_rv46_pilot/q7i/SR_s42/trainer_log.json"
        a5, u5 = swap(tl, json.dumps(lg([0.3, 1.0, 2.3], [0.6, 0.55, 0.6])))
        broken("rising training loss", a5, u5, "loss rule")
        ol = w / "logs/rv46/pr-rv46-pilot-o7i-1003.out"
        old_o = ol.read_text()
        ol.write_text(old_o.replace("CARD PEAK MiB 23180", "CARD PEAK MiB 23900"))
        cmd_pilot(w, w / "pilot.json")
        rep = load_json(w / "pilot.json")
        chk(rep["o7i"].get("memfix_needed") is True and not rep["all_faults"], "OLMo's card peak over 23,500 MiB is not flagged for the fallback")
        ol.write_text(old_o)
        p_l.write_text(p_l_old)
        # verdicts (review 2, M4-M6): one knowing model failing signal use runs on, not counted; both stop the round; a registered
        # missing control continues; both controls missing stop; a mass fault drops one version

        def refull(tag):  # the full-pass rows again from the batched rows now on disk (the planted change is not a path fault)
            for t in ("head40_test_all19_dc", "head40_test_all25_mask_dc"):
                bat = load_json(root / tag / "probs" / f"SR_s42__{t}.json")[:4]
                (root / tag / "probs_check" / f"full_SR_s42__{t}.json").write_text(json.dumps(
                    [{"sample_idx": x["sample_idx"], "fixture_id": x["fixture_id"], "lead": "", "pick": [0, 54, 107],
                      "lp": [x["lp"][j] for j in (0, 54, 107)]} for x in bat]))
        for s_ in ("head40_test_all25_dc", "head40_test_all25_mask_dc"):
            write_rows(root / "l3i/probs" / f"SR_s42__{s_}.json", s_, lam=1.15, mu=1.15)
        refull("l3i")
        cmd_pilot(w, w / "pilot.json")
        v = load_json(w / "pilot.json")["verdict"]
        chk(v["continue"] and v["not_counted"] == ["l3i"], f"one knowing model failing signal use: {v}")
        for s_ in ("head40_test_all25_dc", "head40_test_all25_mask_dc"):
            write_rows(root / "mn/probs" / f"SR_s42__{s_}.json", s_, lam=1.15, mu=1.15, tag="mn")
        refull("mn")
        cmd_pilot(w, w / "pilot.json")
        v = load_json(w / "pilot.json")["verdict"]
        chk(not v["continue"] and any("neither knowing" in x for x in v["stop"]), f"both knowing models failing signal use: {v}")
        for t_ in ("l3i", "mn"):
            for s_ in ("head40_test_all25_dc", "head40_test_all25_mask_dc"):
                write_rows(root / t_ / "probs" / f"SR_s42__{s_}.json", s_, tag=t_)
            refull(t_)
        cmd_pilot(w, w / "pilot.json", missing=("o7i",))
        v = load_json(w / "pilot.json")["verdict"]
        chk(v["continue"] and v["model_stopped"] == ["o7i"], f"a registered missing control: {v}")
        cmd_pilot(w, w / "pilot.json", missing=("o7i", "q7i"))
        v = load_json(w / "pilot.json")["verdict"]
        chk(not v["continue"], f"both controls missing must stop: {v}")
        write_rows(root / "q7i/probs/SR_s42__long_test_all25_mask_dc.json", "long_test_all25_mask_dc", mass=0.3, tag="q7i")
        cmd_pilot(w, w / "pilot.json")
        v = load_json(w / "pilot.json")["verdict"]
        chk(v["continue"] and v["drops"] == ["q7i hidden"], f"a hidden-version mass fault drops that version: {v}")
        write_rows(root / "q7i/probs/SR_s42__long_test_all25_mask_dc.json", "long_test_all25_mask_dc", tag="q7i")
        chk(retry_limit("1:00:00") == "1:28:00" and retry_limit("0:45:00") == "1:09:00", f"retry limits {retry_limit('1:00:00')} {retry_limit('0:45:00')}")
        # 4. batch 1: the pilot's 40 rows must come back; a batch-1 tree
        for tag in TAGS:
            rd = w / "runs_rv46" / tag / "SR_s42"
            rd.mkdir(parents=True)
            (rd / "trainer_log.json").write_text(json.dumps(lg([2.3, 1.0, 0.3], [0.6, 0.55, 0.6])))
            for t in TESTS:
                write_rows(w / "results_rv46" / tag / "probs" / f"SR_s42__{t}.json", t, stage="b1", tag=tag)
            for t in SHOWN:
                write_answers(w / "results_rv46" / tag / f"SR_s42__{t}.json", t, tag, stage="b1")
        chk(cmd_batch(w, "b1", w / "b1.json") == 0, f"a clean batch 1 has faults: {load_json(w / 'b1.json')['all_faults'][:3]}")
        pb = w / "results_rv46/mn/probs/SR_s42__test_all19_dc.json"
        good = pb.read_text()
        x = json.loads(good)
        x[3]["lp"][7][3] += 5e-4
        pb.write_text(json.dumps(x))
        chk(cmd_batch(w, "b1", w / "b1.json") == 0 and any("environment" in f for f in load_json(w / "b1.json")["mn"]["flags"]),
            "batch 1: a 5e-4 change of the pilot's rows is not read as 'environment'")
        x[3]["lp"][7][3] += 5e-3
        pb.write_text(json.dumps(x))
        chk(cmd_batch(w, "b1", w / "b1.json") == 1, "batch 1: a 5e-3 change of the pilot's rows is not a fault")
        pb.write_text(good)
        ab = w / "results_rv46/l3i/SR_s42__test_all25_dc.json"
        ga = ab.read_text()
        y = json.loads(ga)
        for k in range(10):
            y[k]["raw_output"] = "Score: 1-1"
        ab.write_text(json.dumps(y))
        chk(cmd_batch(w, "b1", w / "b1.json") == 0 and any("well formed" in f for f in load_json(w / "b1.json")["l3i"]["flags"]),
            "batch 1: 10 of 380 malformed answers (97.4%) should be a flag (review 2 M4)")
        ab.write_text(ga)
        (w / "logs/rv46/cut_rv46.txt").write_text("b1 o7i\n")
        chk(cmd_batch(w, "b1", w / "b1.json") == 0 and load_json(w / "b1.json")["o7i"] == {"cut": True}, "a cut task is not skipped")
        (w / "logs/rv46/cut_rv46.txt").unlink()
        # 5. re-price on made-up logs, worked out by hand: rate 52/40 = 1.3 s per prompt; scorer load 440 - (208 + 12) = 220 s; answers
        #    76/40 = 1.9 s each, load 104 - 76 = 28 s; fixed 1100 - 60 - 90 - 300 - 440 - 104 - 60 = 46 s. Batch 1: 60 + 220 + 1520 x 1.3
        #    + 28 + 380 x 1.9 + 46 = 3052 s; limit 1.3 x 3052 + 600 = 4567.6 s -> 77 min -> 1:17:00. Batch 2: + 300 s = 3352 s -> 1:23:00.
        cmd_reprice(w, "pilot", w / "limits.tsv", w / "prices.tsv")
        lim = (w / "limits.tsv").read_text().split("\n")
        pr = (w / "prices.tsv").read_text().split("\n")
        chk("b1 l3i 1:17:00" in lim and len([l for l in lim if l.startswith("b1 ")]) == 4, f"re-price limits: {lim}")
        chk(any(l.startswith("b2 l3i 0.9311 1:23:00") for l in pr), f"re-price prices: {pr[:6]}")
        try:
            cmd_reprice(w, "pilot", w / "limits.tsv", w / "prices.tsv")
            bad.append("re-price wrote over existing limit lines")
        except Bad:
            pass
        chk(limit_of(100) == "0:20:00" and limit_of(3600) == "1:28:00", f"limit floor and rounding: {limit_of(100)}, {limit_of(3600)}")
        # a retried task: its first start killed after the rows (no answers, no JOB SECONDS), the retry did the answers; the two logs
        # joined restate as the whole task did (3052 s for batch 1 above, within the retry's own staging and fixed time)
        whole = (w / "logs/rv46/pr-rv46-pilot-l3i-1000.out").read_text()
        first = whole.split("wrote y: 40 answers")[0] + "STUB: killed\n"
        retry = ("START 2 of at most 2\nSTAGE SECONDS 60\nexists, checked x\nwrote y: 40 answers in 74s\nANSWER SECONDS 100 head40_test_all19_dc\n"
                 "wrote y: 40 answers in 76s\nANSWER SECONDS 104 head40_test_all25_dc\nPILOT CHECK SECONDS 60\nCARD PEAK MiB 12000\nJOB SECONDS 1100\n")
        joined = parse_log(first + retry)
        r_whole, r_join = restate(parse_log(whole), "b1"), restate(joined, "b1")
        chk(abs(r_whole - r_join) < 1.0, f"a retried task's joined logs restate {r_join:.0f} s, the whole log {r_whole:.0f} s")
        zero = "STAGE SECONDS 0\nwrote x/SR_s42__head40_test_all19_dc.json: 40 prompts in 0s\nPROBS SECONDS 0 (9 files)\nJOB SECONDS 0\n"
        chk(restate(parse_log(zero), "b1") == 0.0, "a log whose JOB SECONDS line reads 0 must restate (to the floor), not refuse")
        try:
            restate(parse_log("STAGE SECONDS 3\nwrote x/SR_s42__head40_test_all19_dc.json: 40 prompts in 5s\n"), "b1")
            bad.append("a log without a JOB SECONDS line was not refused")
        except Bad:
            pass
    if bad:
        raise SystemExit(f"read_rv46 SELF-TEST FAILS: {bad}")
    print("read_rv46 SELF-TEST PASSES: rows, answers, losses and both anchors (0.02; exact / environment / fault); a clean pilot passes "
          "and each gate fires when broken (signal use, early skill, candidate mass, result lines after a score, scorer record, seed record, "
          "full pass, reproduction, scorer anchor, rising loss); malformed answers are flags; OLMo's card peak flags the fallback; the "
          "verdicts (one knowing model not counted, both stop; a missing control continues, both stop; a version dropped); batch 1's rows "
          "against the pilot's (exact, environment, fault); a cut task skipped; the re-price and the retry limit worked by hand; a retried task's "
          "joined logs restate like one log; no limit line written twice")


def main():
    if sys.argv[1:] == ["--self-test"]:
        self_test()
        return 0
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("args", nargs="*")
    ap.add_argument("--w", default=".")
    ap.add_argument("--stage")
    ap.add_argument("--out")
    ap.add_argument("--new")
    ap.add_argument("--old")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--sacct")
    ap.add_argument("--limits-out")
    ap.add_argument("--prices-out")
    ap.add_argument("--root")
    ap.add_argument("--runs")
    ap.add_argument("--pilot-root", default="results_rv46_pilot")
    ap.add_argument("--logs", default="logs/rv46")
    ap.add_argument("--rv38-root", default="results_rv38")
    ap.add_argument("--missing", default="")
    ap.add_argument("--limit")
    a = ap.parse_args()
    try:
        if a.cmd == "--self-test" or a.cmd == "self-test":
            self_test()
            return 0
        if a.cmd == "losses":
            return cmd_losses(a.args[0])
        if a.cmd == "reproduce":
            return cmd_reproduce(*a.args[:2])
        if a.cmd == "answers":
            check_answers(*a.args[:2])
            print(f"ANSWERS OK {a.args[0]}")
            return 0
        if a.cmd == "probs":
            check_probs(*a.args[:2])
            print(f"ROWS OK {a.args[0]}")
            return 0
        if a.cmd == "anchor":
            return cmd_anchor(*a.args[:2])
        if a.cmd == "scoreanchor":
            return cmd_scoreanchor(a.new, a.old, a.n, a.out)
        if a.cmd == "pilot":
            return cmd_pilot(a.w, a.out, root=a.root or "results_rv46_pilot", runs=a.runs or "runs_rv46_pilot", logs=a.logs, rv38_root=a.rv38_root,
                             missing=tuple(x for x in (a.missing or "").split(",") if x))
        if a.cmd == "retry-limit":
            print(retry_limit(a.limit))
            return 0
        if a.cmd == "batch":
            return cmd_batch(a.w, a.stage, a.out, root=a.root or "results_rv46", runs=a.runs or "runs_rv46",
                             pilot_root=a.pilot_root, cut_file=f"{a.logs}/cut_rv46.txt")
        if a.cmd == "reprice":
            return cmd_reprice(a.w, a.stage, a.limits_out, a.prices_out, logs=a.logs, sacct=a.sacct)
        ap.error(f"unknown command {a.cmd}")
    except (Bad, FileNotFoundError) as e:
        print(f"READER REFUSED: {e}")
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
