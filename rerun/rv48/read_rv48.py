"""Round rv48's reader (notes/predictions_rv48_skill_2000.md: The gate, Batches, Time limits). New file: it runs rv46's reader
(read_rv46.py, byte copy, md5 80376531f57f2b5479eb5b9cb049929e, unchanged) and changes only what rv48 needs:
  1. the models: Mistral-Nemo (mn, the knowing model) and Qwen2.5-7B (q7i, the one control); the paths: results_rv48[_pilot],
     runs_rv48[_pilot], logs/rv48, job names pr-rv48-<stage>-<tag>, the training file data/prompts_rv48/train_SR2000_dc.jsonl, the
     memory fallback code/rv48/fp_mem_rv46.py; the tests stay rv46's (data/prompts_rv46), as do their Dixon-Coles side file and rv38's
     no-line twin rows for the signal-use gate;
  2. the gate (stage "pilot"): Mistral-Nemo alone, rv46's pilot gates unchanged (reproduction, losses, rows, masses, three readings,
     full pass, answers as flags, card peak, signal use against rv38's seed-42 twin, early skill on the 260 after-cutoff matches);
     the scorer anchor is read only if it ran (it runs only if the cluster's package versions differ from Dec 13's list); no training
     anchor (rv46's passed on Dec 14; Mistral-Nemo has none). Added, reported and never a gate: the swap check (swap_rv48.py);
  3. the verdict: Mistral-Nemo not counted (a failed signal-use or early-skill gate) stops the round (it is the only knowing model);
     Qwen2.5-7B stopped at a batch stops the round (it is the only control: H1-H3 would have no placebo and no net);
  4. batch 1: Mistral-Nemo's first 40 rows must equal the gate's (rv46's rule); Qwen2.5-7B trains its seed-42 adapter in batch 1 (it has
     no gate task), so it has no such check;
  5. the re-price: from the gate, Mistral-Nemo as rv46 (restate); Qwen2.5-7B, which has no gate log, from Mistral-Nemo's measured
     2,000-row training time x 338/378 (rv38's Qwen/Mistral-Nemo training ratio) + rv38's Qwen batch-2 time without training x 1.10
     (3,016 s x 1.10); after batch 1 each model from its own log (Qwen's batch-1 log already holds its training).
Draft 2 (review notes/review_rv48_dec14.md): B1, a dropped version (candidate or grid mass under 0.5) of Mistral-Nemo at any stage,
or of Qwen2.5-7B at a batch, stops the round (rv46's analysis cannot read a model without both versions, so every test would read "not
completed"); a low mass on the two swap files is a flag, not a drop, and the swap check is read in its own try (a read error is a flag,
never a retry of the gate). B2, the swap check's reading is the signed slope (swap_rv48.py).
Blindness as rv46: no 2019-20 accuracy, true-score probability, names gain or counted measure is printed; the only outcomes read are
the pilot set's (early skill). The swap check reads no outcome.

    python read_rv48.py pilot --w W [--root R --runs R --logs L --out F]    the gate
    python read_rv48.py batch --stage b1|b2|b3 --w W [--root R --runs R --pilot-root R --out F]
    python read_rv48.py reprice --stage pilot|b1|b2 --w W --limits-out F --prices-out F [--logs L]
    python read_rv48.py --self-test
    python read_rv48.py losses|reproduce|answers|probs|anchor|scoreanchor|retry-limit ...     rv46's job-time checks, unchanged
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if hashlib.md5((HERE / "read_rv46.py").read_bytes()).hexdigest() != "80376531f57f2b5479eb5b9cb049929e":
    raise SystemExit("read_rv46.py is not rv46's reader (md5 80376531...)")
import read_rv46 as R  # noqa: E402
import swap_rv48 as SW  # noqa: E402

TAGS, KNOWING, CONTROL = ("mn", "q7i"), ("mn",), "q7i"
TRAIN_FILE = "data/prompts_rv48/train_SR2000_dc.jsonl"
P46 = "data/prompts_rv46"
LOGS = "logs/rv48"
Q7I_TRAIN_RATIO = 338 / 378           # rv38's measured training seconds, Qwen2.5-7B / Mistral-Nemo (batch 2)
Q7I_NONTRAIN_S = (3354 - 338) * 1.10  # rv38's Qwen2.5-7B batch-2 job without its training, x 1.10 for the line (rv46's factor)
R.TAGS, R.KNOWING = TAGS, KNOWING
R.WRAPPER = "code/rv48/fp_mem_rv46.py"
Bad, need = R.Bad, R.need


def job_logs(w, stage, logs=LOGS):
    out = {}
    for p in sorted(Path(w, logs).glob(f"pr-rv48-{stage}-*.out"), key=lambda p: (p.stat().st_mtime, p.name)):
        m = re.match(rf"pr-rv48-{stage}-(mn|q7i)(?:-(scoreanchor))?-\d+\.out$", p.name)
        if m:
            k = (m[1], m[2] or "train")
            out[k] = out.get(k, "") + p.read_text(errors="replace")
    return out


def check_meta(path, tag, seed, stage, w, faults, scorer_ok=(R.SCORER_MD5,)):
    try:
        m = R.meta_of(path)
    except FileNotFoundError:
        faults.append(f"[MODEL] {path}: no .meta record")
        return
    want = {"tag": tag, "form": "SR", "seed": str(seed), "stage": stage, "train_file": TRAIN_FILE}
    for k, v in want.items():
        if m.get(k) != v:
            faults.append(f"[MODEL] {path}: record {k} = {m.get(k)!r}, not {v!r}")
    if Path(w, TRAIN_FILE).exists() and m.get("train_md5") != R.md5f(Path(w, TRAIN_FILE)):
        faults.append(f"[MODEL] {path}: record train_md5 is not the training file's")
    if m.get("kind") == "probs" and (m.get("code_md5") not in scorer_ok or m.get("arithmetic") != R.ARITH):
        faults.append(f"[STOP] {path}: scored by {m.get('code')} ({m.get('code_md5')}) in {m.get('arithmetic')!r}, not the registered scorer")


R.job_logs, R.check_meta = job_logs, check_meta


def verdict(rep, stage):
    v = {"stop": [], "not_counted": [], "drops": [], "missing_runs": [], "model_stopped": [], "retry": [], "env": []}
    for tag in TAGS:
        r = rep.get(tag)
        if r is None:
            continue
        for f in r.get("faults", []):
            cls = f[1:f.index("]")] if f.startswith("[") else "MODEL"
            key = {"STOP": "stop", "NOT COUNTED": "not_counted", "MISSING RUN": "missing_runs", "RETRY": "retry", "ENV": "env"}.get(cls)
            if cls.startswith("DROP"):
                v["drops"].append(f"{tag} {cls.split()[1]}")
            elif key == "stop" or key == "retry":
                v[key].append(f"{tag}: {f}")
            elif key in ("not_counted", "env"):
                v[key].append(tag)
            elif key == "missing_runs":
                v[key].append(f"{tag} {stage}")
            else:
                v["model_stopped"].append(tag)
    for k in v:
        v[k] = sorted(set(v[k]))
    if "mn" in set(v["not_counted"]) | set(v["model_stopped"]):
        v["stop"].append("Mistral-Nemo, the only knowing model, cannot be counted")
    if stage != "pilot" and CONTROL in v["model_stopped"]:
        v["stop"].append("Qwen2.5-7B, the only control, cannot be read (H1-H3 not completed)")
    if any(d.startswith("mn ") for d in v["drops"]):  # draft 2, review B1
        v["stop"].append("a version of Mistral-Nemo is dropped: the analysis cannot read it (every test not completed)")
    if stage != "pilot" and any(d.startswith(f"{CONTROL} ") for d in v["drops"]):
        v["stop"].append("a version of Qwen2.5-7B is dropped: the only control cannot be read (H1-H3 not completed)")
    v["continue"] = not v["stop"]
    return v


R.verdict = verdict


def cmd_gate(w, out=None, root="results_rv48_pilot", runs="runs_rv48_pilot", logs=LOGS, rv38_root="results_rv38"):
    w = Path(w)
    dc = R.load_json(w / P46 / "dc_rv46.json")
    logs_by = job_logs(w, "pilot", logs)
    tag, faults, flags, r = "mn", [], [], {}
    try:
        text = logs_by.get((tag, "train"), "")
        r["reproduce"] = "8 of 8" if "REPRODUCE same raw output on 8 of 8" in text else "MISS or absent"
        if r["reproduce"] != "8 of 8":
            faults.append("[ENV] the 8-answer reproduction did not give 8 of 8 (rv38's rule decides: environment or fault, from the job log)")
        ok, tr, ev = R.losses_ok(w / runs / tag / "SR_s42" / "trainer_log.json")
        r["losses"] = {"first": tr[0][1], "last": tr[-1][1], "eval": [v for _, v in ev], "logged": len(tr), "pass": ok}
        if not ok:
            faults.append("[MODEL] the training loss rule failed")
        r["train_seconds"] = R.parse_log(text)["train_s"] if text else None
        stems = [f"head40_{t}" for t in R.TESTS] + [f"long_{t}" for t in R.TESTS] + ["test_pilot_dc"]
        r["files"] = {}
        for stem in stems:
            p = w / root / tag / "probs" / f"SR_s42__{stem}.json"
            dl = R.dists(p, w / P46 / f"{stem}.jsonl")
            x = R.mass_rules(dl, f"{tag} {stem}", faults, flags)
            if x["median_grid_mass"] < 0.5:
                faults.append(f"[DROP {'hidden' if '_mask' in stem else 'shown'}] {tag} {stem}: median grid mass {x['median_grid_mass']:.3f} under 0.5")
            if x["spread_max"] > 0.05:
                faults.append(f"[STOP] {tag} {stem}: a score line's three readings differ by {x['spread_max']:.4f} > 0.05")
            if stem.startswith("head40_test_all"):
                x["consistency_c"] = statistics.mean(d["c"] for _, d, _ in dl)
                if x["consistency_c"] < 0.95:
                    flags.append(f"{tag} {stem}: consistency c {x['consistency_c']:.3f} under 0.95 (a flag; nothing changes)")
            check_meta(p, tag, 42, "pilot", w, faults, (R.SCORER_MD5, R.md5f(w / R.WRAPPER) if (w / R.WRAPPER).exists() else R.SCORER_MD5))
            r["files"][stem] = x
        r["full_pass_max_diff"] = R.full_pass(w, root, tag)
        if r["full_pass_max_diff"] > 0.25:
            faults.append(f"[STOP] full pass against batched {r['full_pass_max_diff']:.3f} > 0.25")
        r["answers"] = {}
        for t in R.SHOWN:
            stem = f"head40_{t}"
            p = w / root / tag / f"SR_s42__{stem}.json"
            dl = R.dists(w / root / tag / "probs" / f"SR_s42__{stem}.json", w / P46 / f"{stem}.jsonl")
            tab = R.answer_table(p, w / P46 / f"{stem}.jsonl", dl)
            check_meta(p, tag, 42, "pilot", w, faults)
            if tab["well_formed"] < 1.0 or tab["other_form"] > 0:
                flags.append(f"{tag} {stem}: {tab['well_formed']:.3f} well formed, {tab['other_form']:.3f} another form (40 of 40 expected)")
            flags += [f"{tag} {stem}: {x}" for x in tab["report_only_flags"]]
            r["answers"][stem] = tab
        r["card_peak_mib"] = R.card_peak(text)
        if r["card_peak_mib"] is None:
            faults.append("[RETRY] no CARD PEAK line in the job log")
        r["signal_use"] = R.signal_use(w, root, tag, dc, rv38_root)
        if not r["signal_use"]["passes"]:
            faults.append(f"[NOT COUNTED] SIGNAL USE: distance from Dixon-Coles {r['signal_use']['tv_rv46']:.4f} is more than two-thirds of the "
                          f"192-match no-line twin's {r['signal_use']['tv_rv38_no_signal']:.4f}")
        r["early_skill"] = R.early_skill(w, root, tag, dc)
        if not r["early_skill"]["passes"]:
            faults.append(f"[NOT COUNTED] EARLY SKILL: RPS {r['early_skill']['gap']:+.2f} points from Dixon-Coles on {r['early_skill']['n']} "
                          "after-cutoff matches, over +1.0")
        a = w / root / tag / "anchor" / "anchor.json"
        r["scorer_anchor"] = R.load_json(a)["reading"] if a.exists() else "not run (registered: only if the package versions changed)"
        if r["scorer_anchor"] == "fault":
            faults.append("[STOP] the scorer anchor reads fault")
    except (Bad, SW.Bad, FileNotFoundError, KeyError, StopIteration, ValueError) as e:
        faults.append(f"[RETRY] unreadable: {type(e).__name__}: {e}")
    # the swap check (reported only; draft 2, review B1): its own try; a low mass or a read error is a flag, never a drop or a retry
    try:
        for stem in [s for _, s in SW.PAIRS]:
            dl = R.dists(w / root / tag / "probs" / f"SR_s42__{stem}.json", w / "data/prompts_rv48" / f"{stem}.jsonl")
            sf, sfl = [], []
            x = R.mass_rules(dl, f"{tag} {stem}", sf, sfl)
            flags += [f"swap file (reported only): {f}" for f in sf + sfl]
            if x["median_grid_mass"] < 0.5:
                flags.append(f"swap file (reported only): {tag} {stem}: median grid mass {x['median_grid_mass']:.3f} under 0.5")
            r["files"][stem] = x
        r["swap_check_reported"] = SW.read_gate(w, root, tag)
    except (Bad, SW.Bad, FileNotFoundError, KeyError, StopIteration, ValueError, ZeroDivisionError) as e:
        flags.append(f"the swap check could not be read (reported only; nothing changes): {type(e).__name__}: {e}")
    r["faults"], r["flags"] = faults, flags
    rep = {tag: r, "all_faults": [f"{tag}: {x}" for x in faults]}
    rep["verdict"] = verdict(rep, "pilot")
    if out:
        Path(out).write_text(json.dumps(rep, indent=1, default=str))
    sw = r.get("swap_check_reported")
    print(f"GATE mn: {'PASS' if not faults else 'FAULTS ' + str(len(faults))}"
          + (f"; signal use {r['signal_use']['ratio']:.3f} of the 192-match twin's distance" if "signal_use" in r else "")
          + (f"; early skill {r['early_skill']['gap']:+.2f} RPS points" if "early_skill" in r else "")
          + (f"; swap check (reported) slope {sw['slope']:.3f} [{sw['slope_ci90_resampled'][0]:.3f}, {sw['slope_ci90_resampled'][1]:.3f}]: "
             f"{sw['wording']} (TV ratio {sw['tv_ratio_reported']:.3f})" if sw else "")
          + (f"; training {r.get('train_seconds')} s; card peak {r.get('card_peak_mib')} MiB" if r.get("card_peak_mib") else ""))
    for x in faults:
        print(f"   FAULT {x}")
    for x in flags:
        print(f"   flag  {x}")
    print(f"READER pilot: {len(faults)} fault(s)")
    R.print_verdict(rep["verdict"], "pilot")
    return 0 if not faults else 1


def cmd_batch(w, stage, out=None, root="results_rv48", runs="runs_rv48", pilot_root="results_rv48_pilot", cut_file=f"{LOGS}/cut_rv48.txt"):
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
            ok, tr, ev = R.losses_ok(w / runs / tag / f"SR_s{seed}" / "trainer_log.json")
            r["losses_pass"] = ok
            if not ok:
                faults.append("[MISSING RUN] the training loss rule failed")
            dls = {}
            for t in R.TESTS:
                p = w / root / tag / "probs" / f"SR_s{seed}__{t}.json"
                dl = R.dists(p, w / P46 / f"{t}.jsonl")
                dls[t] = dl
                r["files"][t] = R.mass_rules(dl, f"{tag} {t}", faults, flags)
                check_meta(p, tag, seed, stage, w, faults, (R.SCORER_MD5, R.md5f(w / R.WRAPPER) if (w / R.WRAPPER).exists() else R.SCORER_MD5))
                if stage == "b1" and tag in KNOWING:  # the gate's 40 rows of the same adapter, code and card model must come back
                    d = R.max_lp_diff(w / pilot_root / tag / "probs" / f"SR_s42__head40_{t}.json", p, 40)
                    r["files"][t]["pilot_rows_max_diff"] = d
                    if d > R.PILOT_EQ_ENV:
                        faults.append(f"[STOP] {t}: the first 40 rows differ from the gate's by {d:.2e} (> 1e-3)")
                    elif d > R.PILOT_EQ_EXACT:
                        flags.append(f"{t}: the first 40 rows differ from the gate's by {d:.2e} (environment; recorded)")
            for t in R.SHOWN:
                p = w / root / tag / f"SR_s{seed}__{t}.json"
                tab = R.answer_table(p, w / P46 / f"{t}.jsonl", dls[t])
                check_meta(p, tag, seed, stage, w, faults)
                if tab["well_formed"] < 0.98 or tab["other_form"] > 0.02:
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
    R.print_verdict(rep["verdict"], stage)
    return 0 if not all_faults else 1


def cmd_reprice(w, stage, limits_out, prices_out, logs=LOGS):
    """gate -> limits of b1 (prices b1-b3); b1 -> limits of b2 (prices b2, b3); b2 -> limits of b3 (prices b3)."""
    w = Path(w)
    lg = job_logs(w, stage, logs)
    gate = R.parse_log(job_logs(w, "pilot", logs)[("mn", "train")])
    rows, lim_lines = [], []
    nxt = {"pilot": "b1", "b1": "b2", "b2": "b3"}[stage]
    for tag in TAGS:
        if stage == "pilot":
            if tag == "mn":
                x = R.parse_log(lg[("mn", "train")])
                plan = {"b1": R.restate(x, "b1"), "b2": R.restate(x, "train"), "b3": R.restate(x, "train")}
            else:  # Qwen has no gate task: its 2,000-row training from Mistral-Nemo's measured one, its scoring from rv38's measured time
                q = gate["train_s"] * Q7I_TRAIN_RATIO + Q7I_NONTRAIN_S
                plan = {"b1": q, "b2": q, "b3": q}
        else:
            x = R.parse_log(lg[(tag, "train")])
            need(x["has_job"], f"{stage} {tag}: no JOB SECONDS line")
            if stage == "b1":
                s = x["job_s"] + (gate["train_s"] if tag == "mn" else 0.0)  # Qwen's batch-1 job already trained
                plan = {"b2": s, "b3": s}
            else:
                plan = {"b3": x["job_s"]}
        for s, sec in plan.items():
            rows.append((s, tag, sec / 3600, R.limit_of(sec)))
            if s == nxt:
                lim_lines.append(f"{s} {tag} {R.limit_of(sec)}")
    order = ("b1", "b2", "b3")
    rows.sort(key=lambda r: (order.index(r[0]), TAGS.index(r[1])))
    lp = Path(limits_out)
    old = lp.read_text().splitlines() if lp.exists() else []
    have = {tuple(l.split()[:2]) for l in old if l.strip()}
    clash = [l for l in lim_lines if tuple(l.split()[:2]) in have]
    need(not clash, f"limits already written for {clash[:2]}; never over existing lines")
    lp.write_text("\n".join(old + lim_lines) + "\n")
    Path(prices_out).write_text("".join(f"{s} {g} {h:.4f} {l}\n" for s, g, h, l in rows))
    for s, g, h, l in rows:
        print(f"REPRICE {s} {g}: {h:.3f} GPU-hours, limit {l}")
    print(f"then: python code/rv48/budget_rv48.py --release {prices_out}")
    return 0


# ---- self-test: stand-in trees built here from rv46's stand-in model (stub_rv46.py, byte copy) --------------------------------
def _tree(base: Path, scen: str, here_root: Path):
    """A tiny stand-in workspace: rv46's test files (head40, long, pilot set), rv48's swap files and training file, rv38's twin rows,
    the gate's outputs written by stub_rv46.py as the job would, a stand-in job log."""
    w = base / scen
    for d in ("data", "logs/rv48", "results_rv38/mn/probs", f"results_rv48_pilot/mn/probs", "runs_rv48_pilot/mn"):
        (w / d).mkdir(parents=True, exist_ok=True)
    shutil.copytree(here_root / "rerun/rv46/data/prompts_rv46", w / P46)
    shutil.copytree(here_root / "rerun/rv48/data/prompts_rv48", w / "data/prompts_rv48")
    py = [sys.executable, "-I", "-B", str(HERE / "stub_rv46.py")]
    env = {"PATH": "/usr/bin:/bin", "STUB_SCENARIO": scen, "STUB_TAG": "mn"}
    run = lambda *a: subprocess.run(py + list(a), cwd=w, env=env, check=True, capture_output=True, text=True)
    run("train_adapter.py", "--train", TRAIN_FILE, "--eval", f"{P46}/eval_SR_dc.jsonl", "--out", "runs_rv48_pilot/mn/SR_s42", "--seed", "42")
    files = [f"{P46}/head40_{t}.jsonl" for t in R.TESTS] + [f"{P46}/long_{t}.jsonl" for t in R.TESTS] + [f"{P46}/test_pilot_dc.jsonl"] + \
            [f"data/prompts_rv48/{s}.jsonl" for _, s in SW.PAIRS]
    run("form_probs_a1.py", "--form", "SR", "--adapter", "runs_rv48_pilot/mn/SR_s42", "--out-dir", "results_rv48_pilot/mn/probs", "--name", "SR_s42",
        "--prompts", *files)
    (w / "results_rv48_pilot/mn/probs_check").mkdir()
    run("form_probs_a1.py", "--form", "SR", "--path", "full", "--adapter", "runs_rv48_pilot/mn/SR_s42", "--out-dir", "results_rv48_pilot/mn/probs_check",
        "--name", "full_SR_s42", "--limit", "4", "--prompts", f"{P46}/head40_test_all19_dc.jsonl", f"{P46}/head40_test_all25_mask_dc.jsonl")
    for t in R.SHOWN:
        run("eval_one_start.py", "--mode", "qlora", "--adapter", "runs_rv48_pilot/mn/SR_s42", "--prompts", f"{P46}/head40_{t}.jsonl",
            "--out", f"results_rv48_pilot/mn/SR_s42__head40_{t}.json")
    # rv38's no-line twin rows (stand-ins: Elo-based, no line), first 40 matches of 2025-26 shown and hidden
    for t in ("test_all25", "test_all25_mask"):
        src = w / "data" / f"{t}_noline_head40.jsonl"
        src.write_text("".join(json.dumps({**r, "messages": [r["messages"][0], {**r["messages"][1], "content": r["messages"][1]["content"].split(
            "\n\nStatistical forecast")[0] + "\n\nPredict result, score, and reasoning."}, r["messages"][2]]}) + "\n"
            for r in R.rows_of(w / P46 / f"head40_{t}_dc.jsonl")))
        sub = w / "data/prompts_rv32"
        sub.mkdir(exist_ok=True)
        shutil.copy(src, sub / f"{t}.jsonl")
        run("form_probs_a1.py", "--form", "SR", "--adapter", "runs_rv38/mn/SR_s42", "--out-dir", "results_rv38/mn/probs", "--name", "SR_s42",
            "--prompts", f"data/prompts_rv32/{t}.jsonl")
    # the job's metadata records, as rv48_job.sbatch writes them
    tmd5 = R.md5f(w / TRAIN_FILE)
    for p in list((w / "results_rv48_pilot/mn/probs").glob("*.json")) + list((w / "results_rv48_pilot/mn").glob("SR_s42__*.json")):
        kind = "probs" if p.parent.name == "probs" else "one_start"
        p.with_name(p.name + ".meta").write_text(f"kind\t{kind}\ncode_md5\t{R.SCORER_MD5 if kind == 'probs' else 'x'}\ntag\tmn\nform\tSR\nseed\t42\n"
                                                 f"stage\tpilot\ntrain_file\t{TRAIN_FILE}\ntrain_md5\t{tmd5}\narithmetic\t{R.ARITH}\n")
    (w / "logs/rv48/pr-rv48-pilot-mn-1.out").write_text(
        "STAGE SECONDS 60\nREPRODUCE SECONDS 120\nREPRODUCE same raw output on 8 of 8\nTRAIN SECONDS 4300\n"
        + "".join(f"wrote results_rv48_pilot/mn/probs/.part_SR_s42/SR_s42__{Path(f).stem}.json: {len(R.rows_of(w / f))} prompts in "
                  f"{round(2.2 * len(R.rows_of(w / f)))}s\n" for f in files)
        + "PROBS SECONDS 1400\nwrote x: 40 answers in 90s\nwrote y: 40 answers in 90s\nANSWER SECONDS 120\nANSWER SECONDS 118\n"
          "PILOT CHECK SECONDS 80\nCARD PEAK MiB 17800\nJOB SECONDS 6200\n")
    return w


def self_test():
    bad = []
    r = subprocess.run([sys.executable, "-I", "-B", str(HERE / "read_rv46.py"), "--self-test"], capture_output=True, text=True)
    if r.returncode != 0 or "SELF-TEST PASSES" not in r.stdout:
        bad.append(f"rv46's reader self-test: {r.stdout[-300:]} {r.stderr[-300:]}")
    else:
        print("rv46's reader self-test passes unchanged (separate process)")
    root = HERE.parent.parent
    base = Path(tempfile.mkdtemp(prefix="rv48_read_"))
    try:
        import contextlib
        import io
        for scen, want in (("ok", "CONTINUE"), ("ignore", "STOP")):
            w = _tree(base, scen, root)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = cmd_gate(w, out=w / "gate.json")
            o = buf.getvalue()
            rep = json.loads((w / "gate.json").read_text())
            sw = rep["mn"].get("swap_check_reported") or {}
            if f"VERDICT pilot: {want}" not in o:
                bad.append(f"gate '{scen}': verdict not {want}: {o[-400:]}")
            if scen == "ok" and not (rc == 0 and sw.get("slope", 0) > 0.9 and sw.get("wording") == "follows the line"):
                bad.append(f"gate 'ok' (a stand-in that copies the line): rc {rc}, swap {sw}")
            if scen == "ignore" and not (abs(sw.get("slope", 1)) < 0.01 and "SIGNAL USE" in o):
                bad.append(f"gate 'ignore' (a stand-in that ignores the line): swap {sw}; {o[-300:]}")
            print(f"gate '{scen}': {[x for x in o.splitlines() if x.startswith(('GATE', 'VERDICT'))]}")
        # the re-price from the gate's log: Mistral-Nemo restated; Qwen from Mistral-Nemo's training x 338/378 + rv38's scoring x 1.10
        w = base / "ok"
        rc = cmd_reprice(w, "pilot", w / "lim.tsv", w / "pr.tsv")
        lines = (w / "lim.tsv").read_text().split()
        prices = [l.split() for l in (w / "pr.tsv").read_text().splitlines()]
        q = [float(p[2]) for p in prices if p[1] == "q7i"]
        if rc != 0 or len(prices) != 6 or (w / "lim.tsv").read_text().count("b1 ") != 2 or \
                any(abs(x - (4300 * Q7I_TRAIN_RATIO + Q7I_NONTRAIN_S) / 3600) > 1e-3 for x in q):
            bad.append(f"re-price from the gate: rc {rc}, {prices}, {lines}")
        try:
            cmd_reprice(w, "pilot", w / "lim.tsv", w / "pr2.tsv")
            bad.append("the re-price wrote over existing limit lines")
        except Bad:
            print("refused as it should: limits already written (never over existing lines)")
        # the verdict: Qwen stopped at a batch stops the round; at the gate Qwen is not read
        v = verdict({"mn": {"faults": []}, "q7i": {"faults": ["[MODEL] a record fault"]}}, "b2")
        v0 = verdict({"mn": {"faults": ["[NOT COUNTED] SIGNAL USE: x"]}}, "pilot")
        if v["continue"] or v0["continue"] or not verdict({"mn": {"faults": []}}, "pilot")["continue"]:
            bad.append(f"verdicts: {v} / {v0}")
        # draft 2, review B1: a dropped version of Mistral-Nemo (gate or batch) or of Qwen (batch) stops the round
        for rep_, st, name in (({"mn": {"faults": ["[DROP hidden] mn head40_test_all25_mask_dc: candidate mass 0.4"]}}, "pilot", "mn hidden dropped at the gate"),
                               ({"mn": {"faults": ["[DROP shown] mn test_all19_dc: candidate mass 0.4"]}, "q7i": {"faults": []}}, "b2", "mn shown dropped at batch 2"),
                               ({"mn": {"faults": []}, "q7i": {"faults": ["[DROP hidden] q7i test_all25_mask_dc: candidate mass 0.4"]}}, "b1", "q7i hidden dropped at batch 1")):
            vv = verdict(rep_, st)
            if vv["continue"] or not any("dropped" in x for x in vv["stop"]):
                bad.append(f"verdict with {name}: {vv}")
            else:
                print(f"verdict STOP as it should: {name}")
        # draft 2, review B1: a swap file that cannot be read is a flag; the gate still reads CONTINUE
        (w / "results_rv48_pilot/mn/probs/SR_s42__swap_head40_test_all25_mask_dc.json").rename(w / "swap_moved_aside.json")
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cmd_gate(w, out=w / "gate2.json")
        o = buf.getvalue()
        if rc != 0 or "VERDICT pilot: CONTINUE" not in o or "the swap check could not be read" not in o:
            bad.append(f"a missing swap file must be a flag, not a fault: rc {rc}; {o[-300:]}")
        else:
            print("a missing swap file is a flag (reported only); the gate reads CONTINUE")
    finally:
        shutil.rmtree(base, ignore_errors=True)
    if bad:
        raise SystemExit(f"read_rv48 SELF-TEST FAILS: {bad}")
    print("read_rv48 SELF-TEST PASSES")


def main() -> int:
    if len(sys.argv) > 1 and sys.argv[1] == "--self-test":
        self_test()
        return 0
    if len(sys.argv) > 1 and sys.argv[1] in ("pilot", "batch", "reprice"):
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--w", required=True)
        ap.add_argument("--stage")
        ap.add_argument("--out")
        ap.add_argument("--root")
        ap.add_argument("--runs")
        ap.add_argument("--pilot-root")
        ap.add_argument("--logs", default=LOGS)
        ap.add_argument("--limits-out")
        ap.add_argument("--prices-out")
        a = ap.parse_args()
        try:
            if a.cmd == "pilot":
                return cmd_gate(a.w, a.out, a.root or "results_rv48_pilot", a.runs or "runs_rv48_pilot", a.logs)
            if a.cmd == "batch":
                return cmd_batch(a.w, a.stage, a.out, a.root or "results_rv48", a.runs or "runs_rv48", a.pilot_root or "results_rv48_pilot")
            return cmd_reprice(a.w, a.stage, a.limits_out, a.prices_out, a.logs)
        except Bad as e:
            print(f"REFUSED: {e}")
            return 2
    return R.main()


if __name__ == "__main__":
    sys.exit(main())
