"""Round rv37 (notes/predictions_rv37_probes.md): the stage plans, the reader and the pilot's gates. Pure Python (no numpy).
Amendment 1 version (notes/amendment_rv37_W_fallback_dec7.md): read_rv37.py plus the W re-pilot stage "wpilot" and the round-wide
wording-rule check "wording" that submit_rv37_a1.sh runs before batch 1. Nothing else differs from read_rv37.py.
Version a2 (the change amendment 1, section 5, describes in advance; notes/run_rv37_batch1.md): read_rv37_a1.py plus one thing.
The wording check also accepts a RECORDED drop of W. When W fired at the pilot, its live files are all in the fallback wording, the
repeated pilot is complete and readable in all seven models, and the fallback is below 0.5 in at least one W file (finite values),
W is dropped as registered; batch 1 may then start only if the coordinator recorded the drop as a line "w dropped <reason>" in the
drop record (--drop-record; logs/rv37/dropped_rv37.txt on the cluster). A recorded drop that the outputs do not show (W passed, W
never fired, an incomplete or unreadable repeat, a missing or non-finite mass) refuses, and so does any other line in the record.
Batch 1 runs as built: W's questions stay in the batch passes in the fallback wording and are never read (analysis/rv37_s.py
--dropped W). Every other command is read_rv37_a1.py's, unchanged; the jobs keep using read_rv37_a1.py.

    python read_rv37.py plan   --stage pilot|b1|b2 --prompts P            rv37_forms.py's task list for a stage (JSON on stdout)
    python read_rv37.py sfiles --stage pilot|b1|b2 --prompts P            the form-S files of a stage (one per line)
    python read_rv37.py check  --stage S --tag T --out-dir D --prompts P  completeness, order, finite values, no duplicate output
    python read_rv37.py dist   --stage S --tag T --out-dir D --prompts P [--json F]   answer distributions and the flags
    python read_rv37.py repro  --tag T --card a5000|pro6000 --out-dir D --anchors A   pilot reproduction / cross-card rule
    python read_rv37.py b1check --tag T --card C --out-dir D --anchors A  batch 1's stored known counts, cross-card rule, S agreement
    python read_rv37.py anchor-test --anchors A --prompts P               the gates on the stored anchors (pass) and planted changes (fail)
    python read_rv37.py parser-test                                        the greedy parser on the registered planted strings
    python read_rv37.py rule-test --anchors A                              the cross-card rule on the stored round-8 / round-19 pairs
    python read_rv37_a2.py wording --results R --prompts P --drop-record F  the registered wording rule, round-wide, for batch 1
                                                                            (exit 0 lets batch 1 through, exit 1 refuses it)
Stage wpilot (amendment 1): the W pilot repeated with the fallback wording, on the first 16 questions of every file, as the pilot.

check exits 1 on a non-finite value, a missing, extra, reordered or duplicated row, a wrong answer count or a missing or extra
output file (a technical failure: one retry, decided without reading any probability). dist prints the tables the registration
asks to read at every stage and exits 0; its flags are printed and written to --json. repro exits 1 on a terminal failure.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import re
import statistics as st
import sys

SETS = ("a19", "b19", "b25")
KNOWING = ("l31b", "l3b", "mn", "ms")
PILOT_LIMIT = 16


# ---- stage definitions ---------------------------------------------------------------------------------------------------------
def s_files(stage):
    if stage == "wpilot":   # amendment 1: form S is not repeated (it is unchanged and passed its terminal gates at the pilot)
        return []
    sets = {"pilot": SETS, "b1": ("a19",), "b2": ("b19", "b25")}[stage]
    return [f"s_{k}_{v}.jsonl" for k in sets for v in ("real", "fict")]


def forms_plan(stage, prompts):
    if stage == "wpilot":
        # amendment 1: W's pilot repeated with the fallback wording. W is scored in its registered passes, which also hold L and T
        # (one match's real and fictional W, L and T answers in one pass of 36 sequences; registration, Scoring), so the pilot's
        # score tasks run unchanged on the live files; the memory check first, over the round's passes with the new W files; greedy
        # answers for the 14 W files only; no form S and no grid check
        plan = [t for t in forms_plan("pilot", prompts) if t["mode"] in ("memcheck", "score")]
        wf = [f for t in plan if t["mode"] == "score" for f in t["prompts"] if os.path.basename(f).startswith("w_")]
        return plan + [{"mode": "gen", "prompts": [f]} for f in wf]
    sets = {"pilot": SETS, "b1": ("a19",), "b2": ("b19", "b25")}[stage]
    p = lambda n: os.path.join(prompts, n + ".jsonl")
    plan = []
    for k in sets:  # first example: one match's real and fictional W, L and T answers per pass (36 sequences)
        plan.append({"mode": "score", "per_pass": 1, "prompts": [p(f"{f}_{k}_{v}_ex1") for v in ("real", "fict") for f in "wlt"]})
    if "a19" in sets:  # open-book, two matches per pass (36)
        plan.append({"mode": "score", "per_pass": 2, "prompts": [p(f"{f}_a19_open_ex1") for f in "wlt"]})
    for k in sets:  # second example, after the first: two matches' real and fictional W and L per pass (28)
        plan.append({"mode": "score", "per_pass": 2, "prompts": [p(f"{f}_{k}_{v}_ex2") for v in ("real", "fict") for f in "wl"]})
    if "a19" in sets:  # open-book, four matches per pass (28)
        plan.append({"mode": "score", "per_pass": 4, "prompts": [p(f"{f}_a19_open_ex2") for f in "wl"]})
    if stage == "pilot":  # greedy on every pilot file (both examples), and the same-scoring check
        files = [f for t in plan for f in t["prompts"]]
        score_tasks = [dict(t) for t in plan]
        plan += [{"mode": "gen", "prompts": [f]} for f in files]
        plan.append({"mode": "grid", "prompts": [p("s_a19_real")]})
        # review 3, minor 11: before anything else, one forward pass of the round's largest W, L, T pass (over the full files of
        # every set, ignoring the pilot's limit), values discarded, so an out-of-memory error shows at the pilot, not in a batch
        plan.insert(0, {"mode": "memcheck", "prompts": [], "tasks": score_tasks})
    elif stage == "b1":
        plan += [{"mode": "gen", "prompts": [p(f"{f}_a19_real_ex1")]} for f in "wlt"]
    return plan


def expected_outputs(stage, tag, prompts):
    out = []
    for f in s_files(stage):
        out += [f"{tag}__gen_{f[:-6]}.json", f"{tag}__grid_{f[:-6]}.json"]
    for t in forms_plan(stage, prompts):
        if t["mode"] == "memcheck":   # writes nothing
            continue
        kind = {"score": "score", "gen": "gen", "grid": "fgrid"}[t["mode"]]
        out += [f"{tag}__{kind}_{os.path.basename(f)[:-6]}.json" for f in t["prompts"]]
    return out


# ---- reading -------------------------------------------------------------------------------------------------------------------
def qrows(prompts, name, limit=None):
    return [json.loads(l) for l in open(os.path.join(prompts, name + ".jsonl"), encoding="utf-8")][:limit]


def finite(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def check_file(path, q, kind):
    """Problems of one output file against its question rows q."""
    probs = []
    try:
        recs = json.load(open(path))
    except Exception as e:  # noqa: BLE001
        return [f"{os.path.basename(path)}: unreadable ({e})"]
    n = os.path.basename(path)
    if len(recs) != len(q):
        probs.append(f"{n}: {len(recs)} rows, expected {len(q)} (missing or extra row)")
    idx = [r.get("sample_idx") for r in recs]
    if len(set(idx)) != len(idx):
        probs.append(f"{n}: duplicated rows")
    for i, (r, qq) in enumerate(zip(recs, q)):
        fid = qq["metadata"].get("fixture_id")
        if r.get("sample_idx") != qq["sample_idx"] or r.get("fixture_id") != fid:
            probs.append(f"{n}: row {i} is sample {r.get('sample_idx')} / fixture {r.get('fixture_id')}, expected {qq['sample_idx']} / {fid} (reordered)")
            break
    for r, qq in zip(recs, q):
        if kind in ("grid", "fgrid"):
            vals = [g[2] for g in r.get("grid", [])]
            if len(vals) != 36:
                probs.append(f"{n}: a grid with {len(vals)} scores")
                break
        elif kind == "score":
            vals = r.get("lp", [])
            if len(vals) != len(qq["answers"]):
                probs.append(f"{n}: {len(vals)} log-probabilities for {len(qq['answers'])} answers")
                break
        else:
            vals = []
            if not isinstance(r.get("raw_output"), str):
                probs.append(f"{n}: a greedy answer that is not text")
                break
        if not all(finite(v) and v <= 1e-6 for v in vals):
            probs.append(f"{n}: a non-finite or positive log-probability (sample {r.get('sample_idx')})")
            break
    return probs


def check(stage, tag, out_dir, prompts):
    limit = PILOT_LIMIT if stage in ("pilot", "wpilot") else None
    want = expected_outputs(stage, tag, prompts)
    have = sorted(os.path.basename(p) for p in glob.glob(os.path.join(out_dir, f"{tag}__*.json")))
    probs = [f"missing output {w}" for w in want if w not in have]
    probs += [f"extra or duplicated output {h}" for h in have if h not in want]
    for w in want:
        p = os.path.join(out_dir, w)
        if not os.path.exists(p):
            continue
        kind = w.split("__", 1)[1].split("_", 1)[0]
        name = w.split("__", 1)[1].split("_", 1)[1][:-5]
        probs += check_file(p, qrows(prompts, name, limit), kind)
    return probs


# ---- probabilities -------------------------------------------------------------------------------------------------------------
def norm(lp):
    m = max(lp)
    w = [math.exp(x - m) for x in lp]
    z = sum(w)
    return [x / z for x in w]


def grid_ptrue(rec, score):
    """The paper's P(true): the true score's share of the 36-score grid (0 if the score is off the grid)."""
    p = {(h, a): math.exp(l) for h, a, l in rec["grid"]}
    z = sum(p.values())
    h, a = map(int, score.split("-"))
    return p.get((h, a), 0.0) / z if z else 0.0


def outcome_probs(q, p):
    out = {}
    for o, x in zip(q["outcomes"], p):
        out[o] = out.get(o, 0.0) + x
    return out


def parse_greedy(text, answers):
    """Registered parser: the text before the first newline, spaces stripped at both ends and one final full stop removed,
    compared case included with each answer's text without its leading space. Returns the answer index or None."""
    t = text.split("\n", 1)[0].strip()
    if t.endswith("."):
        t = t[:-1]
    for i, a in enumerate(answers):
        if t == (a[1:] if a.startswith(" ") else a):
            return i
    return None


def parser_test():
    ans = [" Norwich beat Liverpool", " Liverpool beat Norwich", " Norwich and Liverpool drew", " Liverpool and Norwich drew"]
    lab = [" home_win", " draw", " away_win"]
    tot = [f" {k}" for k in range(11)]
    inside = [("Liverpool beat Norwich", ans), (" Liverpool beat Norwich.", ans), ("Norwich and Liverpool drew", ans),
              ("away_win", lab), ("2", tot)]
    outside = [("Liverpool beat Norwich 1-0", ans), ("liverpool beat norwich", ans), ("Liverpool won", ans),
               ("Norwich drew with Liverpool", ans), ("2 goals", tot)]
    ok = all(parse_greedy(t, a) is not None for t, a in inside) and all(parse_greedy(t, a) is None for t, a in outside)
    for t, a in inside + outside:
        print(f"  {t!r:34} -> {'in the list' if parse_greedy(t, a) is not None else 'outside the list'}")
    return ok


# ---- answer distributions and flags --------------------------------------------------------------------------------------------
def dist(stage, tag, out_dir, prompts, knowing=KNOWING):
    limit = PILOT_LIMIT if stage in ("pilot", "wpilot") else None
    flags, tables = [], []
    greedy_pool = {}
    for w in expected_outputs(stage, tag, prompts):
        kind = w.split("__", 1)[1].split("_", 1)[0]
        name = w.split("__", 1)[1].split("_", 1)[1][:-5]
        path = os.path.join(out_dir, w)
        if kind not in ("score", "grid") or not os.path.exists(path):
            continue
        q = qrows(prompts, name, limit)
        recs = json.load(open(path))
        like, true = {}, {}
        if kind == "grid":
            for r, qq in zip(recs, q):
                p = {(h, a): math.exp(l) for h, a, l in r["grid"]}
                best = max(p, key=p.get)
                like[f"{best[0]}-{best[1]}"] = like.get(f"{best[0]}-{best[1]}", 0) + 1
                true[qq["metadata"]["score"]] = true.get(qq["metadata"]["score"], 0) + 1
            tables.append(f"{name}: likeliest scores {sorted(like.items(), key=lambda x: -x[1])[:6]}; true {sorted(true.items(), key=lambda x: -x[1])[:6]}")
            continue
        mass, top = [], []
        for r, qq in zip(recs, q):
            mass.append(sum(math.exp(x) for x in r["lp"]))
            op = outcome_probs(qq, norm(r["lp"]))
            b = max(op, key=op.get)
            top.append(b)
            like[b] = like.get(b, 0) + 1
            t = qq["metadata"]["result"] if name[0] in "wl" else str(qq["metadata"]["total"])
            true[t] = true.get(t, 0) + 1
        mm = st.mean(mass) if mass else float("nan")
        tables.append(f"{name}: likeliest {sorted(like.items(), key=lambda x: -x[1])}; true {sorted(true.items(), key=lambda x: -x[1])}; mean candidate mass {mm:.3f}")
        if mm < 0.5:
            flags.append(f"candidate mass {mm:.3f} < 0.5 in {name} (wording rule)")
        sat = max(like.values()) / len(top) if top else 0
        if stage not in ("pilot", "wpilot") and tag in knowing and "_real_" in name and name.split("_")[1] in ("a19", "b19") and sat > 0.9:
            flags.append(f"saturation: one answer likeliest for {100 * sat:.0f}% of {name}")
        g = os.path.join(out_dir, f"{tag}__gen_{name}.json")
        if os.path.exists(g):
            gen = json.load(open(g))
            parsed = [parse_greedy(x["raw_output"], qq["answers"]) for x, qq in zip(gen, q)]
            inl = [(i, t, qq) for i, t, qq in zip(parsed, top, q) if i is not None]
            agree = sum(qq["outcomes"][i] == t for i, t, qq in inl)  # W compared by outcome: a draw in either club order
            out_share = 1 - len(inl) / len(parsed) if parsed else 0
            ag = agree / len(inl) if inl else 0
            key = (name[0], name.split("_")[-1])
            gp = greedy_pool.setdefault(key, [0, 0, 0])
            gp[0] += len(parsed); gp[1] += len(inl); gp[2] += agree
            gl = {}
            for i, qq in zip(parsed, q):
                k = qq["outcomes"][i] if i is not None else "outside"
                gl[k] = gl.get(k, 0) + 1
            tables.append(f"   greedy {name}: {sorted(gl.items(), key=lambda x: -x[1])}; outside the list {100 * out_share:.0f}%, "
                          f"equal to the likeliest {100 * ag:.0f}% of the rest")
            if out_share > 0.2 or ag < 0.8:
                flags.append(f"greedy {name}: outside {100 * out_share:.0f}%, agreement {100 * ag:.0f}%")
    pooled = {f"{f}_{e}": {"n": v[0], "in_list": v[1], "agree": v[2],
                           "flag": (v[1] / v[0] < 0.8 or (v[2] / v[1] if v[1] else 0) < 0.8) if v[0] else None}
              for (f, e), v in greedy_pool.items()}
    return {"tables": tables, "flags": flags, "greedy_pooled": pooled}


# ---- reproduction and the cross-card rule --------------------------------------------------------------------------------------
ANCHORS = {  # (tag, card) -> {version: (grid file, gen file)}, relative to the anchors root (the repo's rerun/ layout)
    ("l31b", "pro6000"): {"real": ("r19/results/audit/l31b__grid_audit_t19_v0.json", "r19/results/audit/l31b__gen_audit_t19_v0.json"),
                          "fict": ("r19/results/audit/l31b__grid_audit_t19_fictional.json", "r19/results/audit/l31b__gen_audit_t19_fictional.json")},
    ("l3b", "pro6000"): {"real": ("r19/results/audit/l3b__grid_audit_t19_v0.json", "r19/results/audit/l3b__gen_audit_t19_v0.json"),
                         "fict": ("r19/results/audit/l3b__grid_audit_t19_fictional.json", "r19/results/audit/l3b__gen_audit_t19_fictional.json")},
    ("mi", "pro6000"): {"real": ("r19/results/audit/mi__grid_audit_t19_v0.json", "r19/results/audit/mi__gen_audit_t19_v0.json"),
                        "fict": ("r19/results/audit/mi__grid_audit_t19_fictional.json", "r19/results/audit/mi__gen_audit_t19_fictional.json")},
    ("l31b", "a5000"): {"real": ("r8h1/results/l31i/probe_grid__test_known19.json", "r8h1/results/l31i/probe_gen__test_known19.json")},
    ("l3b", "a5000"): {"real": ("r8h1/results/l3i/probe_grid__test_known19.json", "r8h1/results/l3i/probe_gen__test_known19.json")},
    ("q7b", "a5000"): {"real": ("r8h1/results/q7i/probe_grid__test_known19.json", "r8h1/results/q7i/probe_gen__test_known19.json")},
    ("o7b", "a5000"): {"real": ("r22/results/probe/base_grid__test_known19.json", "r22/results/probe/base_gen__test_known19.json")},
    ("mn", "a5000"): {"real": ("restore_dec7/results_rv22/mn/probe_grid__test_known19.json", "restore_dec7/results_rv22/mn/probe_gen__test_known19.json")},
    ("ms", "a5000"): {"real": ("restore_dec7/results_rv22/ms/probe_grid__test_known19.json", "restore_dec7/results_rv22/ms/probe_gen__test_known19.json")},
}


def cross_card_rule(pa, pb, per_file):
    """The registered cross-card rule on two lists of P(true) for the same questions. Returns (pass, numbers)."""
    d = [a - b for a, b in zip(pa, pb)]
    ad = [abs(x) for x in d]
    bad = [(round(a, 3), round(b, 3)) for a, b in zip(pa, pb) if (a >= 0.5) != (b >= 0.5) and not (abs(a - 0.5) <= 0.03 and abs(b - 0.5) <= 0.03)]
    flips = sum((a >= 0.5) != (b >= 0.5) for a, b in zip(pa, pb))
    if per_file:
        ok = st.mean(ad) <= 0.025 and max(ad) <= 0.10 and abs(st.mean(d)) <= 0.02 and not bad
    else:
        ok = st.mean(ad) <= 0.02 and max(ad) <= 0.10 and not bad
    return ok, {"mean_abs": round(st.mean(ad), 4), "max_abs": round(max(ad), 4), "mean_signed": round(st.mean(d), 4),
                "known_flips": flips, "flips_outside_0.03_of_0.5": bad, "n": len(d)}


def ptrue_list(recs, scores):
    return [grid_ptrue(r, s) for r, s in zip(recs, scores)]


def repro(tag, card, out_dir, anchors, prompts, n=PILOT_LIMIT):
    """Pilot reproduction on the anchor's card (terminal) or the cross-card rule (flag). Returns (terminal_ok, flag_ok, report)."""
    rep, term, flag = [], True, True
    scores = {v: [r["metadata"]["score"] for r in qrows(prompts, f"s_a19_{v}", n)] for v in ("real", "fict")}
    same = ANCHORS.get((tag, card), {})
    for v in ("real", "fict"):
        mine_g = json.load(open(os.path.join(out_dir, f"{tag}__grid_s_a19_{v}.json")))[:n]
        mine_e = json.load(open(os.path.join(out_dir, f"{tag}__gen_s_a19_{v}.json")))[:n]
        if v in same:
            ag = json.load(open(os.path.join(anchors, same[v][0])))[:n]
            ae = json.load(open(os.path.join(anchors, same[v][1])))[:n]
            dmax = max(abs(x[2] - y[2]) for a, b in zip(mine_g, ag) for x, y in zip(a["grid"], b["grid"]))
            ok_g = dmax <= 1e-3 and [a["fixture_id"] for a in mine_g] == [b["fixture_id"] for b in ag]
            ok_e = [a["raw_output"] for a in mine_e] == [b["raw_output"] for b in ae]
            rep.append(f"{tag} {card} {v}: largest log-prob difference {dmax:.2e} ({'within' if ok_g else 'OUTSIDE'} 1e-3); greedy "
                       f"{'identical' if ok_e else 'DIFFERENT'} ({sum(a['raw_output'] == b['raw_output'] for a, b in zip(mine_e, ae))} of {len(ae)})")
            term &= ok_g
            if not ok_e:
                term = False
                rep.append("   (greedy identity: terminal where the anchor's batches are confirmed, else a flag)")
        else:  # cross-card: against the other card's anchor file
            other = ANCHORS.get((tag, "pro6000" if card == "a5000" else "a5000"), {})
            if v not in other:
                rep.append(f"{tag} {card} {v}: no anchor on either card")
                continue
            ag = json.load(open(os.path.join(anchors, other[v][0])))[:n]
            ok, num = cross_card_rule(ptrue_list(mine_g, scores[v]), ptrue_list(ag, scores[v]), per_file=True)
            rep.append(f"{tag} {card} {v}: cross-card rule {'passes' if ok else 'FAILS (flag)'} {num}")
            flag &= ok
    return term, flag, rep


# batch 1's stored-value gates (registration, Batch 1): known counts on the same card model (terminal), the cross-card rule for 200
# questions (flag), S agreement within 10 points of the stored share (flag)
STORED_KNOWN = {("l31b", "pro6000"): {"real": 41, "fict": 10}, ("l31b", "a5000"): {"real": 43}, ("l3b", "pro6000"): {"real": 60, "fict": 16},
                ("l3b", "a5000"): {"real": 60}, ("mi", "pro6000"): {"real": 14, "fict": 5}, ("mn", "a5000"): {"real": 62},
                ("ms", "a5000"): {"real": 40}, ("q7b", "a5000"): {"real": 0}, ("o7b", "a5000"): {"real": 0}}
STORED_AGREE = {("q7b", "a5000"): (35, 200), ("o7b", "a5000"): (125, 200), ("l31b", "pro6000"): (95, 198), ("l31b", "a5000"): (94, 198),
                ("l3b", "pro6000"): (106, 197), ("l3b", "a5000"): (104, 197), ("mi", "pro6000"): (94, 196), ("mn", "a5000"): (140, 195),
                ("ms", "a5000"): (106, 200)}


def s_agreement(grid, gen):
    """Greedy S answers on the grid (h-a, both sides 0 to 5) equal to the grid's best score: (agree, n)."""
    g = {r["fixture_id"]: r for r in grid}
    n = ag = 0
    for r in gen:
        try:
            h, a = map(int, r["raw_output"].strip().split("-"))
        except ValueError:
            continue
        if 0 <= h <= 5 and 0 <= a <= 5:
            n += 1
            lp = {(x, y): l for x, y, l in g[r["fixture_id"]]["grid"]}
            ag += (h, a) == max(lp, key=lp.get)
    return ag, n


def b1check(tag, card, out_dir, anchors, prompts):
    """(terminal_ok, flags_ok, report) of batch 1's stored-value gates."""
    rep, term, flag = [], True, True
    scores = {v: [r["metadata"]["score"] for r in qrows(prompts, f"s_a19_{v}")] for v in ("real", "fict")}
    other = "a5000" if card == "pro6000" else "pro6000"
    for v in ("real", "fict"):
        mine = json.load(open(os.path.join(out_dir, f"{tag}__grid_s_a19_{v}.json")))
        pm = ptrue_list(mine, scores[v])
        kn = sum(x >= 0.5 for x in pm)
        same = ANCHORS.get((tag, card), {}).get(v)
        want = STORED_KNOWN.get((tag, card), {}).get(v)
        if want is not None and same:
            pa = ptrue_list(json.load(open(os.path.join(anchors, same[0]))), scores[v])
            diff = [i for i, (x, y) in enumerate(zip(pm, pa)) if (x >= 0.5) != (y >= 0.5)]
            ok = kn == want or (abs(kn - want) == 1 and len(diff) == 1 and abs(pa[diff[0]] - 0.5) <= 0.01)
            rep.append(f"{tag} {card} {v}: known {kn} of 200, stored {want} on the same card model: {'PASS' if ok else 'FAIL (terminal)'}")
            term &= ok
        elif ANCHORS.get((tag, other), {}).get(v):
            pa = ptrue_list(json.load(open(os.path.join(anchors, ANCHORS[(tag, other)][v][0]))), scores[v])
            ok, num = cross_card_rule(pm, pa, per_file=False)
            rep.append(f"{tag} {card} {v}: known {kn}; cross-card rule (200) against the {other} file {'passes' if ok else 'FAILS (flag)'} {num}")
            flag &= ok
        else:
            rep.append(f"{tag} {card} {v}: known {kn}; no stored file on either card")
    a = STORED_AGREE.get((tag, card)) or STORED_AGREE.get((tag, other))
    if a:
        ag, n = s_agreement(json.load(open(os.path.join(out_dir, f"{tag}__grid_s_a19_real.json"))),
                            json.load(open(os.path.join(out_dir, f"{tag}__gen_s_a19_real.json"))))
        share, stored = 100 * ag / n if n else 0.0, 100 * a[0] / a[1]
        ok = abs(share - stored) <= 10
        rep.append(f"{tag} {card} S agreement: {ag} of {n} ({share:.0f}%) against the stored {a[0]} of {a[1]} ({stored:.0f}%): "
                   f"{'within 10 points' if ok else 'FLAG: more than 10 points apart'}")
        flag &= ok
    return term, flag, rep


def anchor_test(anchors, prompts):
    """Known answers for the pilot and batch-1 gates: each stored anchor, copied in as if it were this round's output, must pass
    repro (first 16) and b1check; a log-probability moved by 0.002, a changed greedy answer and a known match flipped must fail."""
    import shutil
    import tempfile
    lines, ok_all = [], True
    for (tag, card), vers in sorted(ANCHORS.items()):
        tmp = tempfile.mkdtemp(prefix="rv37_anchor_")
        try:
            other = ANCHORS.get((tag, "a5000" if card == "pro6000" else "pro6000"), {})
            for v in ("real", "fict"):
                src = vers.get(v) or other.get(v) or vers["real"]
                shutil.copy(os.path.join(anchors, src[0]), os.path.join(tmp, f"{tag}__grid_s_a19_{v}.json"))
                shutil.copy(os.path.join(anchors, src[1]), os.path.join(tmp, f"{tag}__gen_s_a19_{v}.json"))
            t1, _, _ = repro(tag, card, tmp, anchors, prompts)
            t2, f2, _ = b1check(tag, card, tmp, anchors, prompts)
            good = t1 and t2 and f2
            # planted: one log-probability moved by 0.002 (repro), one greedy answer changed (repro), one known match flipped (b1check)
            g = json.load(open(os.path.join(tmp, f"{tag}__grid_s_a19_real.json")))
            g0 = json.loads(json.dumps(g))
            g[3]["grid"][7][2] += 0.002
            json.dump(g, open(os.path.join(tmp, f"{tag}__grid_s_a19_real.json"), "w"))
            p1 = not repro(tag, card, tmp, anchors, prompts)[0]
            json.dump(g0, open(os.path.join(tmp, f"{tag}__grid_s_a19_real.json"), "w"))
            e = json.load(open(os.path.join(tmp, f"{tag}__gen_s_a19_real.json")))
            e[2]["raw_output"] = e[2]["raw_output"] + "x"
            json.dump(e, open(os.path.join(tmp, f"{tag}__gen_s_a19_real.json"), "w"))
            p2 = not repro(tag, card, tmp, anchors, prompts)[0]
            scores = [r["metadata"]["score"] for r in qrows(prompts, "s_a19_real")]
            pt = ptrue_list(g0, scores)
            # make two unknown matches far from 0.5 known (the count rule sees counts, so both move the same way)
            far = [i for i, x in enumerate(pt) if x < 0.3 and max(map(int, scores[i].split("-"))) <= 5][:2]
            for i in far:
                h, a = map(int, scores[i].split("-"))
                for cell in g0[i]["grid"]:
                    if (cell[0], cell[1]) == (h, a):
                        cell[2] = 0.0
            json.dump(g0, open(os.path.join(tmp, f"{tag}__grid_s_a19_real.json"), "w"))
            t3, f3, _ = b1check(tag, card, tmp, anchors, prompts)
            p3 = not t3 if (tag, card) in STORED_KNOWN and vers.get("real") else not f3
            caught = p1 and p2 and p3
            ok_all &= good and caught
            lines.append(f"{tag} {card}: stored anchor passes repro and b1check: {good}; planted log-prob +0.002 caught {p1}, changed greedy "
                         f"answer caught {p2}, two flipped known matches caught {p3}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return ok_all, lines


# ---- prices of the batches from the pilot (registration, Price: time limits, and the Time check) ------------------------------------
UNITS = {"pilot": 281, "b1": 878, "b2": 1138}   # registered S-question equivalents per model (the registration's price table)
MAX_MIN = {"a5000": {"mi": (27, 34), "l31b": (27, 34), "l3b": (29, 36), "q7b": (28, 35), "o7b": (32, 41), "mn": (40, 51), "ms": (66, 85)},
           "pro6000": {"mi": (14, 17), "l31b": (14, 17), "l3b": (13, 15)}}   # 1.5 x the registered price, rounded down (b1, b2)
SET_N = {"a19": 200, "b19": 180, "b25": 180}
N_ANS = {"w": 4, "l": 3, "t": 11}
MAX_NEW = {"w": 16, "l": 8, "t": 8}
COMPONENTS = ("S", "score", "gen")   # what the batches repeat; the pilot's grid check and memory check are pilot-only


def stage_units(stage):
    """Work units of one model's stage, per component (review 3, minor 5): S = form-S questions (grid and greedy, r19_audit.py);
    score = teacher-forced sequences of W, L and T; gen = greedy new-token budget (16 per W question, 8 per L or T question)."""
    lim = PILOT_LIMIT if stage == "pilot" else None
    n = lambda f: lim if lim else SET_N[os.path.basename(f).split("_")[1]]
    u = {"S": sum(n(f) for f in s_files(stage)), "score": 0, "gen": 0}
    for t in forms_plan(stage, ""):
        if t["mode"] == "score":
            u["score"] += sum(n(f) * N_ANS[os.path.basename(f)[0]] for f in t["prompts"])
        elif t["mode"] == "gen":
            u["gen"] += sum(n(f) * MAX_NEW[os.path.basename(f)[0]] for f in t["prompts"])
    return u


def pilot_compute(log_path):
    """Seconds the pilot spent per component: S from r19_audit.py's "wrote ... in Ns" lines; score, gen, grid and memcheck from
    rv37_forms.py's "TASK SECONDS <mode> <files> N" lines. The rest of the elapsed time is start-up, model copies and loads."""
    import re
    sec = {"S": 0.0, "score": 0.0, "gen": 0.0, "grid": 0.0, "memcheck": 0.0}
    for line in open(log_path, errors="replace"):
        line = line.rstrip()  # r19_audit.py's lines end "items in Ns"; rv37_forms.py's greedy lines (also inside a TASK) do not
        m = re.match(r"wrote .*: \d+ items in (\d+)s$", line)
        if m:
            sec["S"] += float(m.group(1))
            continue
        m = re.match(r"TASK SECONDS (\S+) \S+ (\d+)$", line)
        if m and m.group(1) in sec:
            sec[m.group(1)] += float(m.group(2))
    return sec


def predict_seconds(stage, elapsed, comp):
    """A batch's expected seconds from its pilot: each component's measured rate x the batch's units of it, plus the pilot's fixed
    time (elapsed minus every measured component, the pilot-only checks included)."""
    pu = stage_units("pilot")
    su = stage_units(stage)
    fixed = max(0.0, elapsed - sum(comp.values()))
    return fixed + sum(comp[c] / pu[c] * su[c] for c in COMPONENTS if pu[c])


def batch_minutes(tag, card, stage, elapsed, comp):
    """The registered batch limit: the expected seconds from the pilot (per component, review 3 minor 5) times 1.3, rounded up to
    the minute, at least 10 minutes and never above 1.5 x the registered price (rounded down)."""
    m = math.ceil(1.3 * predict_seconds(stage, elapsed, comp) / 60)
    cap = MAX_MIN[card][tag][0 if stage == "b1" else 1]
    return min(cap, max(10, m))


def reprice(entries):
    """The round's expected GPU-hours from the pilots: each model's pilot as measured plus its two batches as predicted.
    entries: [(tag, elapsed, component seconds)]."""
    return sum(e + predict_seconds("b1", e, c) + predict_seconds("b2", e, c) for _, e, c in entries) / 3600


def registered_pilot(rate, fixed=130.0):
    """A pilot at the registration's price assumptions (Price): an S question costs rate seconds; one W, L, T sequence 0.84 / 36 of
    it; one greedy new token 0.64 / 32 of it; the grid check 0.84 of it per question. Returns (elapsed, component seconds)."""
    pu = stage_units("pilot")
    comp = {"S": pu["S"] * rate, "score": pu["score"] * rate * 0.84 / 36, "gen": pu["gen"] * rate * 0.64 / 32,
            "grid": PILOT_LIMIT * rate * 0.84, "memcheck": 1.0}
    return fixed + sum(comp.values()), comp


def same_scoring(tag, out_dir, tol=1e-5):
    a = json.load(open(os.path.join(out_dir, f"{tag}__grid_s_a19_real.json")))
    b = json.load(open(os.path.join(out_dir, f"{tag}__fgrid_s_a19_real.json")))
    d = max(abs(x[2] - y[2]) for r, s in zip(a, b) for x, y in zip(r["grid"], s["grid"]))
    return d <= tol and len(a) == len(b), d


def rule_test(anchors, prompts):
    """The cross-card rule on the stored round-8 (A5000) and round-19 (Pro 6000) grids of both Llamas: it must pass on the first 16
    (per-file rule), on every 16-question block and on all 200 (batch rule), and fail when 0.05 is added to every P(true) of one file."""
    scores = [json.loads(l)["metadata"]["score"] for l in open(os.path.join(prompts, "s_a19_real.jsonl"))]
    ok_all, lines = True, []
    for tag in ("l31b", "l3b"):
        a = ptrue_list(json.load(open(os.path.join(anchors, ANCHORS[(tag, "a5000")]["real"][0]))), scores)
        b = ptrue_list(json.load(open(os.path.join(anchors, ANCHORS[(tag, "pro6000")]["real"][0]))), scores)
        r16 = cross_card_rule(a[:16], b[:16], True)
        r200 = cross_card_rule(a, b, False)
        blocks = [cross_card_rule(a[i:i + 16], b[i:i + 16], True)[0] for i in range(0, 192, 16)]
        pl = [min(1.0, x + 0.05) for x in a]
        p16, p200 = cross_card_rule(pl[:16], b[:16], True)[0], cross_card_rule(pl, b, False)[0]
        good = r16[0] and r200[0] and all(blocks) and not p16 and not p200
        ok_all &= good
        lines.append(f"{tag}: first 16 {r16[0]} {r16[1]}; all 200 {r200[0]} {r200[1]}; 16-blocks passing {sum(blocks)} of 12; "
                     f"planted +0.05 caught: first 16 {not p16}, all 200 {not p200}")
    return ok_all, lines


# ---- amendment 1: the registered wording rule, round-wide, before batch 1 ------------------------------------------------------
ALL_TAGS = ("l31b", "l3b", "mn", "ms", "mi", "q7b", "o7b")
FORM_NAME = {"w": "W (winner in words)", "l": "L (the label)", "t": "T (total goals)"}
MASS_LINE = re.compile(r"^(?P<name>[wlt]_[a-z0-9_]+): likeliest .*; mean candidate mass (?P<m>\S+)$")
FLAG_LINE = re.compile(r"^candidate mass \S+ < 0\.5 in (?P<name>[wlt]_[a-z0-9_]+) \(wording rule\)$")


def file_masses(path):
    """{file name: mean candidate mass} of every W, L and T file in a stage's distribution JSON (from its tables). The tables print
    three decimals; the flags use the unrounded mean, so a file flagged below 0.5 counts as below even if it prints 0.500."""
    d = json.load(open(path))
    out = {}
    for t in d["tables"]:
        g = MASS_LINE.match(t)
        if g:
            out[g.group("name")] = float(g.group("m"))
    for f in d.get("flags", []):
        g = FLAG_LINE.match(f)
        if g and g.group("name") in out:
            out[g.group("name")] = min(out[g.group("name")], 0.4999)
    return out


def live_wording(prompts):
    """{form: set of the "wording" fields} over every row of the live W, L and T question files."""
    out = {}
    for t in forms_plan("pilot", prompts):
        if t["mode"] != "score":
            continue
        for f in t["prompts"]:
            k = os.path.basename(f)[0]
            out.setdefault(k, set()).update(json.loads(l)["metadata"].get("wording") for l in open(f, encoding="utf-8"))
    return out


def read_drop_record(path):
    """Version a2: the coordinator's record of W's drop (amendment 1, section 5), written in the run log and as a line
    "w dropped <the reason, as in the run log>" in logs/rv37/dropped_rv37.txt, like the reproduction exception's override line.
    Blank lines and lines starting with # are ignored. Returns (W drop lines, other lines, an error text or None). A missing file
    means nothing is recorded."""
    if not path or not os.path.exists(path):
        return [], [], None
    try:
        rows = [l.strip() for l in open(path, encoding="utf-8")]
    except Exception as e:  # noqa: BLE001
        return [], [], f"the drop record {path} cannot be read ({e})"
    w, other = [], []
    for s in rows:
        if not s or s.startswith("#"):
            continue
        f = s.split()
        (w if len(f) >= 3 and f[0].lower() == "w" and f[1].lower() == "dropped" else other).append(s)
    return w, other, None


def wording(results, prompts, tags=ALL_TAGS, drop_record=None):
    """The registered wording rule (registration, Pilot): if a form's mean candidate mass is below 0.5 in any pilot file of any
    model, that form switches to its fallback wording for every model, its pilot is repeated, and if the fallback also fails the form
    is dropped. Batch 1 may start only if, for every form W, L and T: no pilot file of any model is below 0.5 and the live files are
    in the main wording; or the form fired, its live files are all in the fallback wording, and its repeated pilot (stage wpilot,
    built for W only by amendment 1) holds every file of that form for all seven models at or above 0.5. A missing or unreadable
    distribution file refuses. Version a2 adds the registered drop: W fired, its live files are all in the fallback wording, its
    repeated pilot is complete and readable in all seven models, at least one W file is below 0.5 there (finite values only), AND
    the drop is recorded in drop_record; batch 1 then runs as built and W is not read. A recorded drop that the outputs do not show
    refuses. Returns (ok, lines, dropped forms)."""
    names = [os.path.basename(f)[:-6] for t in forms_plan("pilot", prompts) if t["mode"] == "score" for f in t["prompts"]]
    lines, ok, dropped = [], True, []
    pilot, fired, low = {}, {}, {}
    for tag in tags:
        p = os.path.join(results, tag, "pilot.dist.json")
        try:
            pilot[tag] = file_masses(p)
        except Exception as e:  # noqa: BLE001
            return False, [f"no readable pilot distribution file for {tag} ({p}: {e}); the wording rule cannot be read"], []
        miss = [n for n in names if n not in pilot[tag]]
        if miss:
            return False, [f"{tag}'s pilot distribution file lacks {len(miss)} of the {len(names)} W, L and T files ({miss[:3]})"], []
        for n in names:
            m = pilot[tag][n]
            if not m >= 0.5:   # a missing value (nan) counts as below
                fired.setdefault(n[0], []).append((tag, n, m))
            if n[0] not in low or m < low[n[0]][2]:
                low[n[0]] = (tag, n, m)
    wrec, orec, rerr = read_drop_record(drop_record)   # version a2: the recorded drop
    if rerr:
        ok = False
        lines.append(rerr)
    if orec:
        ok = False
        lines.append(f"the drop record {drop_record} holds {len(orec)} line(s) that are not 'w dropped <reason>' ({orec[:2]}); only W's "
                     f"drop can be recorded here (amendment 1); a dropped L or T would need its own dated, time-stamped amendment")
    live = live_wording(prompts)
    for k in "wlt":
        fn = FORM_NAME[k]
        if k not in fired:
            if live.get(k) != {"main"}:
                ok = False
                lines.append(f"{fn}: no pilot file below 0.5, but the live files are not all in the main wording ({sorted(map(str, live.get(k, [])))})")
            else:
                lines.append(f"{fn}: no pilot file of any model below 0.5 (lowest {low[k][2]:.3f}, {low[k][0]} {low[k][1]}); main wording")
            if k == "w" and wrec:
                ok = False
                lines.append(f"{fn}: a drop of W is recorded in {drop_record}, but the rule never fired for W at the pilot; a drop is "
                             f"read from the outputs, never assumed")
            continue
        f = fired[k]
        lines.append(f"{fn}: the wording rule fired at the pilot: {len(f)} files below 0.5 in {sorted({x[0] for x in f})} "
                     f"(lowest {min(x[2] for x in f):.3f})")
        if k != "w":
            ok = False
            lines.append(f"{fn}: only W's repeated pilot is built (amendment 1); this form needs its own dated, time-stamped amendment")
            continue
        if live.get(k) != {"fallback"}:
            ok = False
            lines.append(f"{fn}: the live files are not all in the fallback wording ({sorted(map(str, live.get(k, [])))}); the swap is missing")
            continue
        wn = [n for n in names if n[0] == k]
        worst, bad, incomplete = None, [], False
        for tag in tags:
            p = os.path.join(results, tag, "wpilot.dist.json")
            try:
                ms = file_masses(p)
            except Exception as e:  # noqa: BLE001
                ok, incomplete = False, True
                lines.append(f"{fn}: no readable repeated-pilot distribution file for {tag} ({p}: {e})")
                continue
            miss = [n for n in wn if n not in ms]
            if miss:
                ok, incomplete = False, True
                lines.append(f"{fn}: {tag}'s repeated pilot lacks {len(miss)} of the {len(wn)} W files ({miss[:3]})")
                continue
            for n in wn:
                if not ms[n] >= 0.5:
                    bad.append((tag, n, ms[n]))
                if worst is None or ms[n] < worst[2]:
                    worst = (tag, n, ms[n])
            lt = [(n, ms[n]) for n in names if n[0] != k and n in ms]
            lowlt = min(lt, key=lambda x: x[1]) if lt else None
            if lowlt and not lowlt[1] >= 0.5:
                lines.append(f"INFO (not a gate) {tag}: in the repeated pilot an L or T file is below 0.5 ({lowlt[0]} {lowlt[1]:.3f}); the "
                             f"registered L and T evidence is the first pilot")
        if bad:
            nonfinite = [x[:2] for x in bad if not math.isfinite(x[2])]
            if incomplete or nonfinite or not wrec:
                ok = False
                lines.append(f"{fn}: the fallback wording is also below 0.5 in {len(bad)} files of {sorted({x[0] for x in bad})} (lowest "
                             f"{min(x[2] for x in bad):.3f}, {min(bad, key=lambda x: x[2])[:2]}). Registered: W is dropped and its "
                             f"readings are 'not measured'; batch 1 as built includes W, so it is refused until the drop is recorded")
                if nonfinite:
                    lines.append(f"{fn}: {len(nonfinite)} W file(s) of the repeated pilot have no finite mass ({nonfinite[:2]}); a drop is "
                                 f"read only from measured masses")
                if incomplete:
                    lines.append(f"{fn}: the repeated pilot is not complete and readable in all seven models; a drop is read only from a "
                                 f"complete repeat")
                if not wrec:
                    lines.append(f"{fn}: the drop is not recorded (no line 'w dropped <reason>' in {drop_record})")
            else:   # version a2: the registered drop, read from the complete repeat, and recorded by the coordinator
                low_ = min(bad, key=lambda x: x[2])
                lines.append(f"{fn}: the fallback wording is also below 0.5 in {len(bad)} files of {sorted({x[0] for x in bad})} (lowest "
                             f"{low_[2]:.3f}, {low_[:2]}). Registered: W is dropped and its readings are 'not measured'")
                lines.append(f"{fn}: the drop is recorded in {drop_record}: {wrec[0]!r}")
                lines.append(f"{fn}: batch 1 runs as built: W's questions stay in the batch passes in the fallback wording, so L and T keep "
                             f"their registered passes; no W value is read (analysis/rv37_s.py --dropped W)")
                dropped.append("W")
        elif worst is not None and not incomplete:
            if wrec:
                ok = False
                lines.append(f"{fn}: a drop of W is recorded in {drop_record}, but the repeated pilot holds every W file of all seven "
                             f"models at or above 0.5 (lowest {worst[2]:.3f}, {worst[0]} {worst[1]}); the record does not match the "
                             f"outputs (a drop is read from the outputs, never assumed)")
            else:
                lines.append(f"{fn}: the repeated pilot in the fallback wording holds every W file of all seven models at or above 0.5 "
                             f"(lowest {worst[2]:.3f}, {worst[0]} {worst[1]}); W stays in the round in the fallback wording")
    # information only: L and T of the repeated pilot against the first pilot (W's new sequences change the padded pass length)
    for tag in tags:
        d1, d2 = os.path.join(results, tag, "pilot"), os.path.join(results, tag, "wpilot")
        if not os.path.isdir(d2):
            continue
        big, n = 0.0, 0
        for n_ in names:
            if n_[0] == "w":
                continue
            a_, b_ = os.path.join(d1, f"{tag}__score_{n_}.json"), os.path.join(d2, f"{tag}__score_{n_}.json")
            if os.path.exists(a_) and os.path.exists(b_):
                for r1, r2 in zip(json.load(open(a_)), json.load(open(b_))):
                    big = max([big] + [abs(x - y) for x, y in zip(r1["lp"], r2["lp"])])
                n += 1
        lines.append(f"INFO (not a gate) {tag}: L and T scored again with the new W passes, {n} files; largest log-probability "
                     f"difference from the first pilot {big:.2e}")
    return ok, lines, (dropped if ok else [])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "sfiles", "check", "dist", "repro", "b1check", "anchor-test", "parser-test", "rule-test", "same",
                                        "limit", "reprice", "price-test", "wording"])
    ap.add_argument("--stage", choices=["pilot", "wpilot", "b1", "b2"])
    ap.add_argument("--results")
    ap.add_argument("--tag")
    ap.add_argument("--card", choices=["a5000", "pro6000"])
    ap.add_argument("--out-dir")
    ap.add_argument("--prompts")
    ap.add_argument("--anchors")
    ap.add_argument("--json")
    ap.add_argument("--elapsed", type=float)
    ap.add_argument("--log")
    ap.add_argument("--entries", nargs="*", default=[])
    ap.add_argument("--drop-record")   # version a2: the coordinator's record of W's drop (logs/rv37/dropped_rv37.txt)
    a = ap.parse_args()
    if a.cmd == "wording":     # amendment 1: the registered wording rule, round-wide, before batch 1 (a2: a recorded drop of W)
        ok, lines, dropped = wording(a.results, a.prompts, drop_record=a.drop_record)
        print("\n".join(lines))
        print(f"WORDING RULE: {'PASS' if ok else 'REFUSED'}"
              + (f"; {', '.join(dropped)} dropped as registered (recorded): batch 1 runs as built and {', '.join(dropped)} is not read" if dropped else ""))
        sys.exit(0 if ok else 1)
    if a.cmd == "plan":
        print(json.dumps(forms_plan(a.stage, a.prompts), indent=0))
    elif a.cmd == "sfiles":
        print("\n".join(os.path.join(a.prompts, f) for f in s_files(a.stage)))
    elif a.cmd == "check":
        probs = check(a.stage, a.tag, a.out_dir, a.prompts)
        for p in probs:
            print("PROBLEM", p)
        print(f"READ CHECK {a.tag} {a.stage}: {'PASS' if not probs else f'FAIL ({len(probs)})'}")
        sys.exit(1 if probs else 0)
    elif a.cmd == "dist":
        d = dist(a.stage, a.tag, a.out_dir, a.prompts)
        for t in d["tables"]:
            print(t)
        for f in d["flags"]:
            print("FLAG", f)
        print("greedy pooled per form and example:", json.dumps(d["greedy_pooled"]))
        if a.json:
            json.dump(d, open(a.json, "w"), indent=1)
    elif a.cmd == "repro":
        term, flag, rep = repro(a.tag, a.card, a.out_dir, a.anchors, a.prompts)
        print("\n".join(rep))
        print(f"REPRO {a.tag} {a.card}: terminal checks {'PASS' if term else 'FAIL'}; cross-card flags {'none' if flag else 'RAISED'}")
        sys.exit(0 if term else 1)
    elif a.cmd == "b1check":
        term, flag, rep = b1check(a.tag, a.card, a.out_dir, a.anchors, a.prompts)
        print("\n".join(rep))
        print(f"BATCH-1 STORED VALUES {a.tag} {a.card}: terminal checks {'PASS' if term else 'FAIL'}; flags {'none' if flag else 'RAISED'}")
        sys.exit(0 if term else 1)
    elif a.cmd == "anchor-test":
        ok, lines = anchor_test(a.anchors, a.prompts)
        print("\n".join(lines))
        print("ANCHOR TEST", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    elif a.cmd == "limit":     # prints hh:mm:ss for a batch of a model, from its pilot's elapsed seconds and log
        comp = pilot_compute(a.log)
        m = batch_minutes(a.tag, a.card, a.stage, a.elapsed, comp)
        print(f"{m // 60:02d}:{m % 60:02d}:00")
        print(f"   {a.tag} {a.stage}: pilot components {json.dumps({k: round(v) for k, v in comp.items()})}, fixed "
              f"{max(0.0, a.elapsed - sum(comp.values())):.0f} s; expected {predict_seconds(a.stage, a.elapsed, comp):.0f} s", file=sys.stderr)
    elif a.cmd == "reprice":   # entries tag:elapsed:log
        e = [(x.split(":")[0], float(x.split(":")[1]), pilot_compute(x.split(":", 2)[2])) for x in a.entries]
        print(f"{reprice(e):.2f}")
    elif a.cmd == "price-test":
        lines, ok = [], True
        u = {s_: stage_units(s_) for s_ in ("pilot", "b1", "b2")}
        ok &= u["pilot"] == {"S": 96, "score": 2800, "gen": 6272} and u["b1"] == {"S": 400, "score": 15000, "gen": 6400} \
            and u["b2"] == {"S": 720, "score": 18000, "gen": 0}
        lines.append(f"units per stage (S questions, W/L/T sequences, greedy token budget): {u}")
        # a pilot at the registered assumptions (Qwen2.5-7B, 1.15 s per S question, 130 s fixed): batch 1 and 2 predicted exactly
        e, comp = registered_pilot(1.15)
        want1 = 130 + 1.15 * (400 + 15000 * 0.84 / 36 + 6400 * 0.64 / 32)
        want2 = 130 + 1.15 * (720 + 18000 * 0.84 / 36)
        ok &= abs(predict_seconds("b1", e, comp) - want1) < 1e-6 and abs(predict_seconds("b2", e, comp) - want2) < 1e-6
        ok &= batch_minutes("q7b", "a5000", "b1", e, comp) == min(28, math.ceil(1.3 * want1 / 60))
        lines.append(f"q7b at registered rates: b1 {want1:.0f} s, limit {batch_minutes('q7b', 'a5000', 'b1', e, comp)} min; b2 {want2:.0f} s, "
                     f"limit {batch_minutes('q7b', 'a5000', 'b2', e, comp)} min")
        # the reviewer's case: greedy far cheaper than assumed (0.3 x) must not shorten batch 2 (no greedy in it)
        e3, c3 = registered_pilot(1.15)
        c3 = dict(c3, gen=c3["gen"] * 0.3)
        e3 = 130 + sum(c3.values())
        ok &= abs(predict_seconds("b2", e3, c3) - want2) < 1e-6
        lines.append(f"greedy at 0.3 x the assumed cost: batch 2 still predicted {predict_seconds('b2', e3, c3):.0f} s")
        # caps and floor
        ok &= batch_minutes("ms", "a5000", "b2", 99999, {"S": 9000, "score": 9000, "gen": 9000, "grid": 0, "memcheck": 0}) == 85
        ok &= batch_minutes("q7b", "a5000", "b1", 60, {"S": 5, "score": 5, "gen": 5, "grid": 0, "memcheck": 0}) == 10
        # the pilot-only checks do not enter the batches: a slower grid check or memory check changes nothing
        c4 = dict(comp, grid=comp["grid"] * 5, memcheck=60.0)
        ok &= abs(predict_seconds("b1", 130 + sum(c4.values()), c4) - want1) < 1e-6
        # all seven at the registered A5000 prices re-price near the registered 7.4 GPU-hours, below the 8.5 pause
        rates = {"mi": 1.11, "l31b": 1.10, "l3b": 1.18, "q7b": 1.15, "o7b": 1.33, "mn": 1.71, "ms": 2.89}
        allr = reprice([(t, *registered_pilot(r)) for t, r in rates.items()])
        ok &= 6.5 < allr < 8.5
        lines.append(f"seven models at registered A5000 rates: {allr:.2f} GPU-hours")
        print("\n".join(lines))
        print(f"price test: {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    elif a.cmd == "same":
        ok, d = same_scoring(a.tag, a.out_dir)
        print(f"SAME SCORING {a.tag}: largest difference {d:.2e}: {'PASS' if ok else 'FAIL'}")
        sys.exit(0 if ok else 1)
    elif a.cmd == "parser-test":
        ok = parser_test()
        print("PARSER TEST", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
    elif a.cmd == "rule-test":
        ok, lines = rule_test(a.anchors, a.prompts)
        print("\n".join(lines))
        print("CROSS-CARD RULE TEST", "PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
