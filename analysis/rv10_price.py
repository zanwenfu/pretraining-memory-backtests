"""Prices of blind reviews 10, 11, 12 and 13's GPU runs (notes/predictions_rv10.md, notes/predictions_rv12.md): the result-only
arm with the standard adapters re-evaluated on the same 380-match tests (review 10, item 11), the stronger anonymisation
(review 10, item 12), the standard adapters on all 380 matches of three seasons and 20-shot prompting (review 11, items 9 and
10), what a +-2 equivalence test of the stated result could show, the answer-format grid and the main arms re-decoded with
the repetition penalty off (review 12, items 8 and 9), the grid's no-reasoning-line cell for the 70B, the answer grids
that would give the four other small knowing models an RPS backtest, and the line split on a second large knowing model
(review 13); the real Premier League arm without the reasoning line for the 70B and Llama-3.1-8B, the rest of their 2x2,
and the planted-memory check (review 14). Nothing is run on a GPU here.

    python analysis/rv10_price.py

Every stage is timed from the logs of the same job type on this cluster (rerun/rv10/log_seconds.tsv, read from the round-10 S
main-arm jobs, which trained one 192-match arm and answered six 200-match tests, and from the grid correction's answer-
probability jobs), and the job totals are checked against the accounting (rerun/compute/sacct_2026-10-22_to_nov02c.txt):
  train      mean TRAIN SECONDS of the model's round-10 S runs (three epochs on 192 matches; the result-only target is a few
             tokens shorter, so this is an upper bound)
  answer     mean EVAL SECONDS per 200-prompt test (model load included), scaled by prompts for a 180-prompt test. Answer
             processes share the GPU at the counts measured in round 21 (PAR in rerun/rv10/submit_rv10.sh), so a job's
             answer stage takes ceil(tests / PAR) test times
  probs      three result openings per prompt, prompt computed once: priced at the cached 108-opening grid's time per
             prompt (Mistral-7B, the grid correction), an upper bound, scaled to each model by its answer time
  stage      the 70B's copy to node-local disk, once per job
Each job is one GPU; GPU-hours are job hours. Wall clock assumes every job of a step starts at once. Writes
analysis/rv10_price.json.
"""
from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LOGS = HERE.parent / "rerun" / "rv10" / "log_seconds.tsv"
SACCT = HERE.parent / "rerun" / "compute" / "sacct_2026-10-22_to_nov02c.txt"
SIX = ("l31i", "l3i", "mi", "g2i", "g3i", "l70i")
MIN = ("l31i", "mi", "g2i", "l70i")
FAMILY = ("l31i", "mi", "g2i", "g3i", "l70i")
PAR = {"l31i": 3, "l3i": 3, "mi": 4, "g2i": 2, "g3i": 2, "l70i": 1}
N200, N180 = 4, 4  # tests per job: 2019-20 and 2025-26, names shown and hidden; the 200 main-design matches and the other 180


def measured():
    st = defaultdict(list)
    for r in csv.DictReader(open(LOGS), delimiter="\t"):
        st[(r["tag"], r["stage"])].append(int(r["seconds"]))
        if r["stage"] == "grid108_cached" and r["prompts"] == "200":
            st[("grid", "per_prompt")].append(int(r["seconds"]) / 200)
    m = {t: {"train_s": float(np.mean(st[(t, "train")])), "test200_s": float(np.mean(st[(t, "eval")])),
             "n_train": len(st[(t, "train")]), "n_tests": len(st[(t, "eval")])} for t in SIX}
    m["l70i"]["stage_s"] = float(np.mean(st[("l70i", "stage")]))
    grid = float(np.mean(st[("grid", "per_prompt")]))
    for t in SIX:
        m[t]["probs_per_prompt_s"] = grid * m[t]["test200_s"] / m["mi"]["test200_s"]
    # The accounting check: each round-10 S job's elapsed time against the sum of its logged stages.
    el = {}
    for i, line in enumerate(open(SACCT)):
        f = line.rstrip("\n").split("|")
        if i and len(f) >= 7 and f[1].startswith("r10s-") and "pilot" not in f[1] and "grid" not in f[1] and f[6].startswith("COMPLETED"):
            el[f[0]] = int(f[4])
    gap = defaultdict(list)
    tot = defaultdict(int)
    tag_of = {}
    for r in csv.DictReader(open(LOGS), delimiter="\t"):
        if r["log"].startswith("r10s-"):
            j = r["log"].rsplit("-", 1)[1][:-4]
            tot[j] += int(r["seconds"])
            tag_of[j] = r["log"].split("-")[1]
    for j, s in tot.items():
        if j in el:
            gap[tag_of[j]].append(el[j] - s)
    for t in SIX:
        m[t]["job_minus_stages_s"] = float(np.mean(gap[t])) if gap[t] else None
        m[t]["jobs_matched"] = len(gap[t])
    return m, grid


def job_s(m, t, task, pilot=False):
    x = m[t]
    over = 60 + x.get("stage_s", 0.0) + max(0.0, x["job_minus_stages_s"] or 0.0)
    test200, test180 = x["test200_s"], x["test200_s"] * 180 / 200
    probs = x["probs_per_prompt_s"] * (N200 * 200 + N180 * 180) + test200 * 0.05  # plus one model load, about a twentieth of a test
    if pilot:  # one epoch, 8 prompts per test: the loads dominate
        load = 0.05 * test200 + 30
        return over + (x["train_s"] / 3 if task == "train" else load) + 8 * load + load
    if task == "train":
        rounds = math.ceil(8 / PAR[t])
        return over + x["train_s"] + rounds * test200 + probs
    rounds = math.ceil(N180 / PAR[t])
    return over + rounds * test180 + probs


def alone_s(m, t, task):
    x = m[t]
    over = 60 + x.get("stage_s", 0.0)
    probs = x["probs_per_prompt_s"] * (N200 * 200 + N180 * 180)
    if task == "train":
        return over + x["train_s"] + N200 * x["test200_s"] + N180 * x["test200_s"] * 0.9 + probs
    return over + N180 * x["test200_s"] * 0.9 + probs


def version(m, models, seeds=3, pools=2):
    h = lambda s: s / 3600
    fam = [t for t in FAMILY if t in models]
    pilot = sum(h(job_s(m, t, "train", True) + job_s(m, t, "reeval", True)) for t in fam)
    runs = {t: seeds * pools for t in models}
    train = sum(runs[t] * h(job_s(m, t, "train")) for t in models)
    reeval = sum(runs[t] * h(job_s(m, t, "reeval")) for t in models)
    train_alone = sum(runs[t] * h(alone_s(m, t, "train")) for t in models)
    reeval_alone = sum(runs[t] * h(alone_s(m, t, "reeval")) for t in models)
    # Wall clock: the pilot, then each family's first seed to the end, then the rest and the re-evaluations together.
    first = max(h(job_s(m, t, "train")) for t in fam)
    wall = max(h(job_s(m, t, "train", True)) for t in fam) + first + max(h(job_s(m, t, "train")) for t in models)
    per = {t: {"result_only_run_h": h(job_s(m, t, "train")), "reeval_run_h": h(job_s(m, t, "reeval")), "runs": runs[t]} for t in models}
    return {"models": list(models), "result_only_runs": sum(runs.values()), "reeval_runs": sum(runs.values()),
            "gpu_h_pilot": pilot, "gpu_h_result_only": train, "gpu_h_reeval": reeval, "gpu_h": pilot + train + reeval,
            "gpu_h_if_nothing_shared": pilot + train_alone + reeval_alone, "wall_h_if_gpus_free": wall, "per_model": per}


def anon(m, models, seeds):
    """Item 12: the stronger-anonymised 2019-20 and 2025-26 tests (200 matches each, names hidden, season hidden, Elo and table
    jittered) on the existing real Premier League adapters; the names-shown answers exist."""
    h = lambda s: s / 3600
    per = {}
    for t in models:
        x = m[t]
        per[t] = h(60 + x.get("stage_s", 0.0) + math.ceil(2 / PAR[t]) * x["test200_s"])
    return {"models": list(models), "seeds": seeds, "runs": len(models) * seeds, "gpu_h": seeds * sum(per.values()),
            "wall_h_if_gpus_free": max(per.values()) * 2, "per_run_h": per}


RR = HERE.parent / "rerun"
CELLS = ("known_real", "known_fake", "unknown_real", "unknown_fake")
SEEDS = (42, 43, 44, 45, 46)


def reeval380(m, models):
    """Blind review 11, item 9: the standard adapters (four cells, five seeds) on all 380 matches of 2019-20, 2021-22 and
    2025-26, names shown and hidden. Per adapter: the six 180-match tests (2019-20 and 2025-26 exist as prompt files; the
    2021-22 ones are built on CPU first), and the 200-match 2021-22 tests where no saved answer exists (round 11's files).
    Small models: one job per adapter, PAR answer processes at once; the 70B: one job per cell (five adapters, one copy to
    local disk), alone on its GPU. A 180-match test is priced as 0.9 of a 200-match one."""
    h = lambda x: x / 3600
    per, todo = {}, {}
    for t in models:
        x = m[t]
        n200 = {}
        for c in CELLS:
            for sd in SEEDS:
                n200[(c, sd)] = sum(not (RR / "r11s" / "results" / "test21" / t / f"{c}_s{sd}__{tt}.json").exists()
                                    for tt in ("test_known21", "test_known21_mask"))
        todo[t] = {"tests_180": 6 * len(n200), "tests_200_missing": sum(n200.values())}
        if t == "l70i":
            per[t] = h(sum(x["stage_s"] + 60 + sum(n200[(c, sd)] * x["test200_s"] + 6 * 0.9 * x["test200_s"] for sd in SEEDS)
                           for c in CELLS))
            per[t + "_wall"] = h(max(x["stage_s"] + 60 + sum(n200[(c, sd)] * x["test200_s"] + 6 * 0.9 * x["test200_s"] for sd in SEEDS)
                                     for c in CELLS))
        else:
            jobs = [60 + math.ceil((n200[k] + 6) / PAR[t]) * x["test200_s"] for k in n200]
            per[t], per[t + "_wall"] = h(sum(jobs)), h(max(jobs))
    return {"models": list(models), "adapters": 20 * len(models), "to_answer": todo, "gpu_h": sum(per[t] for t in models),
            "wall_h_if_gpus_free": max(per[t + "_wall"] for t in models), "per_model_gpu_h": {t: per[t] for t in models},
            "cpu_first": "build the 2021-22 180-match prompt files (shown and hidden) from the saved 2021-22 fixtures"}


def fewshot20(m, models, tests=4, factor=1.5):
    """Blind review 11, item 10: 20-shot prompting in the same output format, no adapter, names shown and hidden, 2019-20 and
    2025-26 (the 200-match tests of the 5-shot baseline; tests=8 adds the other 180 of each). One job per model. A 5-shot
    test took about as long as a fine-tuned one (round 8 H1 logs: Gemma-2 1,019 s, Gemma-3 1,301 s, Llama-3-8B 552 s, Mistral
    722 s per 200 prompts); twenty shots make the prompt about four times longer, priced as factor (1.5) times the
    fine-tuned test time, an estimate the pilot measures. Needs eval_adapter.py's 4,096-token limit raised (20 shots are about
    5,000 tokens) and 20 demonstrations drawn from the Premier League 2016-18 pool, named and anonymised (CPU)."""
    h = lambda x: x / 3600
    per = {}
    for t in models:
        x = m[t]
        per[t] = h(60 + x.get("stage_s", 0.0) + math.ceil(tests / PAR[t]) * factor * x["test200_s"])
    return {"models": list(models), "tests_per_model": tests, "gpu_h": sum(per.values()), "wall_h_if_gpus_free": max(per.values()),
            "per_model_gpu_h": per, "factor": factor}


def projection():
    """What a +-2 equivalence test of the stated result could show: the club-aware 90% half-width of the real Premier League
    arm's stated-result unlock, from the observed variance (rv10_s.json, power), at 380 matches of one pre-cutoff season and
    with two pre-cutoff seasons averaged (2019-20 and 2021-22, each 380, against 2025-26), five seeds. The club variance is
    split evenly between the before and after terms and scaled by 200/380; the seed variance is kept."""
    from scipy import stats
    Pw = json.load(open(HERE / "rv10_s.json"))["power"]
    out = {}
    for t in SIX:
        e = Pw[t]["stated"]
        q = stats.t.ppf(0.95, e["df"])
        one = q * math.sqrt(e["se_club"] ** 2 * 200 / 380 + e["se_seed"] ** 2)
        two = q * math.sqrt(0.75 * e["se_club"] ** 2 * 200 / 380 + e["se_seed"] ** 2)
        now = q * e["se"]
        out[t] = {"point_200": e["point"], "hw90_200": now, "hw90_380_one_season": one, "hw90_380_two_seasons": two,
                  "zero_effect_passes_pm2_two_seasons": bool(two < 2.0)}
    return out


GRID = ("l70i", "l31i", "l3i")


def format_grid(m, full=True):
    """Blind review 12, item 8 (notes/predictions_rv12.md): five answer formats on the real Premier League pool, the 70B,
    Llama-3.1-8B and Llama-3-8B, seeds 42-44; tests: the four 200-match tests (2019-20 and 2025-26, names shown and hidden),
    and in the full version also the other 180 matches of each (four more tests). What exists is reused:
      (i)   result only: new training (rerun/rv10's files), answers, and the three result openings' probabilities;
      (ii)  probabilities only: new training (rerun/rv12's files), answers;
      (iii) reason, then probabilities: round 19's adapters for the 70B and Llama-3.1-8B answered the 200-match tests; the
            full version adds their 180-match tests and trains Llama-3-8B;
      (iv)  result, then score: the main design's adapters answered the 200-match tests; their answer-probability grids exist
            for the 70B and Llama-3.1-8B with names shown on the 200; the rest of the grids (and the 180-match answers in the
            full version) are new;
      (v)   score, then result: round 11's adapters for the 70B and Llama-3.1-8B answered three of the 200-match tests (not
            2025-26 with names hidden); the grids, in the score-first order, are new; the full version trains Llama-3-8B.
    One job per adapter, so every cell runs at once; a small model's job answers PAR tests at once, the 70B's one at a time
    with its own copy to local disk. Grids and openings are priced at the cached 108-opening grid's time per prompt."""
    h = lambda s: s / 3600
    n200, n180 = 4, (4 if full else 0)
    allp = n200 * 200 + n180 * 180
    cells = {}
    for t in GRID:
        old = t != "l3i"  # round 19 and round 11 adapters exist for the 70B and Llama-3.1-8B
        c = cells[t] = {
            "i": dict(train=True, a200=n200, a180=n180, probs=allp),
            "ii": dict(train=True, a200=n200, a180=n180, probs=0),
            "iii": dict(train=False, a200=0, a180=n180, probs=0) if old else (dict(train=True, a200=n200, a180=n180, probs=0) if full else None),
            "iv": dict(train=False, a200=0, a180=n180, probs=(2 * 200 if old else n200 * 200) + n180 * 180),
            "v": dict(train=False, a200=1, a180=n180, probs=allp) if old else (dict(train=True, a200=n200, a180=n180, probs=allp) if full else None)}
        cells[t] = {k: v for k, v in c.items() if v is not None and (v["train"] or v["a200"] or v["a180"] or v["probs"])}
    per, wall, gpu, runs = {}, {}, 0.0, {"train": 0, "eval": 0}
    for t, cs in cells.items():
        x = m[t]
        over = 60 + x.get("stage_s", 0.0) + max(0.0, x["job_minus_stages_s"] or 0.0)
        for f, c in cs.items():
            ans = math.ceil((c["a200"] + c["a180"]) / PAR[t]) * x["test200_s"] if c["a200"] + c["a180"] else 0.0
            probs = x["probs_per_prompt_s"] * c["probs"] + (x["test200_s"] * 0.05 if c["probs"] else 0.0)
            one = (x["train_s"] if c["train"] else 0.0) + ans + probs
            job = over + one  # one job per adapter, so every cell runs at once
            g = 3 * h(job)
            wall[(t, f)] = h(job)
            per[f"{t} {f}"] = {"gpu_h": g, "train": c["train"], "answers_200": c["a200"], "answers_180": c["a180"], "probability_prompts": c["probs"]}
            gpu += g
            runs["train" if c["train"] else "eval"] += 3
    pilot = sum(h(job_s(m, t, "train", True)) for t in GRID)  # one epoch, 8 prompts per test, one model per family
    first = max(wall[k] for k in wall if cells[k[0]][k[1]]["train"])
    return {"models": list(GRID), "version": "full: 380 matches per season" if full else "minimal: the 200-match tests",
            "runs": runs, "gpu_h_pilot": pilot, "gpu_h_cells": gpu, "gpu_h": pilot + gpu,
            "wall_h_if_gpus_free": h(job_s(m, "l70i", "train", True)) + first + max(wall.values()), "per_cell": per,
            "cells": {f"{t} {f}": c for t, cs in cells.items() for f, c in cs.items()}}


def redecode(m, models, cells, seeds):
    """Blind review 12, item 9: the main arms re-decoded with the repetition penalty off (1.0 instead of 1.1), the same
    adapters, prompts, temperature, top-p and evaluation seed: the four 200-match tests per adapter. One job per adapter
    (small models answer PAR tests at once; the 70B's job copies it to local disk), so everything runs at once. Sharing one
    copy across a 70B cell's five seeds would save 0.23 GPU-hours per seed but take five times as long."""
    h = lambda s: s / 3600
    per, walls = {}, []
    for t in models:
        x = m[t]
        over = 60 + x.get("stage_s", 0.0) + max(0.0, x["job_minus_stages_s"] or 0.0)
        job = over + math.ceil(4 / PAR[t]) * x["test200_s"]
        per[t] = cells * seeds * h(job)
        walls.append(h(job))
    return {"models": list(models), "cells": cells, "seeds": seeds, "adapters": len(models) * cells * seeds,
            "gpu_h": sum(per.values()), "wall_h_if_gpus_free": max(walls), "per_model_gpu_h": per}


def no_reason70(m, full=True):
    """Blind review 13, cell (vi) of the format grid: the 70B trained on result-then-score targets without the reasoning line
    (real Premier League pool, seeds 42-44), answering the 200-match tests (and in the full version the other 180 of each),
    with the 108-opening answer grid on every prompt for the stated and implied results' RPS. One job per adapter; the
    pilot is the grid's (one epoch, 8 prompts per test) for this format."""
    h = lambda s: s / 3600
    x = m["l70i"]
    n200, n180 = 4, (4 if full else 0)
    over = 60 + x["stage_s"] + max(0.0, x["job_minus_stages_s"] or 0.0)
    probs = x["probs_per_prompt_s"] * (n200 * 200 + n180 * 180) + x["test200_s"] * 0.05
    job = over + x["train_s"] + (n200 + n180) * x["test200_s"] * (1.0 if not n180 else (n200 + 0.9 * n180) / (n200 + n180)) + probs
    pilot = h(job_s(m, "l70i", "train", True))
    return {"models": ["l70i"], "seeds": 3, "runs": {"train": 3}, "gpu_h_pilot": pilot, "gpu_h_cell": 3 * h(job),
            "gpu_h": pilot + 3 * h(job), "wall_h_if_gpus_free": pilot + h(job), "per_run_h": h(job)}


def rps_grids(m, models=("l3i", "mi", "g2i", "g3i"), seeds=5, tests=2):
    """Blind review 13, item 1: the 108-opening answer grid for the main design's real Premier League adapters of the four
    small knowing models without one (seeds 42-46), on the 200-match tests: names shown on 2019-20 and 2025-26 (tests=2,
    the RPS against the market), or also names hidden (tests=4, the RPS unlock). One job per adapter, no training."""
    h = lambda s: s / 3600
    per, walls = {}, []
    for t in models:
        x = m[t]
        job = 60 + max(0.0, x["job_minus_stages_s"] or 0.0) + x["probs_per_prompt_s"] * tests * 200 + x["test200_s"] * 0.05
        per[t] = seeds * h(job)
        walls.append(h(job))
    return {"models": list(models), "seeds": seeds, "tests": tests, "adapters": len(models) * seeds, "gpu_h": sum(per.values()),
            "wall_h_if_gpus_free": max(walls), "per_model_gpu_h": per}


def second_large(m, full=False, params=27.0):
    """Blind review 13, item 7b: the line split on a second large knowing model. No such model's weights are cached on the
    cluster (Gemma-2-27B and Gemma-3-27B have only their configuration files; Llama-3-70B is absent), and Gemma models are
    gated, so the download needs the owner's Hugging Face access. This is an estimate, not a measurement: each stage time is
    interpolated linearly in parameters between Gemma-2-9B and the 70B, and the model is copied to local disk like the 70B.
    Cells: the base model's direct question with the answer grid on the Premier League pool and the 2019-20 test (the
    knowing screen, 392 prompts); the real Premier League arm in the usual order and with the score first, seeds 42-44,
    answering the 200-match tests (and the other 180 in the full version) with the answer grid on every prompt."""
    h = lambda s: s / 3600
    a, b = m["g2i"], m["l70i"]
    f = (params - 9.0) / (70.0 - 9.0)
    lin = lambda k: a[k] + f * (b[k] - a[k])
    train, test, ppp, stage = lin("train_s"), lin("test200_s"), lin("probs_per_prompt_s"), f * b["stage_s"]
    n200, n180 = 4, (4 if full else 0)
    over = 60 + stage
    probe = over + ppp * 392 + 0.05 * test
    job = over + train + (n200 + 0.9 * n180) * test + ppp * (n200 * 200 + n180 * 180) + 0.05 * test
    return {"model": f"a {params:.0f}B model (Gemma-2-27B), not cached", "estimate": "linear in parameters between Gemma-2-9B and the 70B",
            "gpu_h_probe": h(probe), "gpu_h_arms": 2 * 3 * h(job), "gpu_h": h(probe) + 2 * 3 * h(job),
            "wall_h_if_gpus_free": h(probe) + h(job), "per_run_h": h(job), "download": "about 55 GB (bf16), gated: needs the owner's access"}


def no_reason_pair(m, models=("l70i", "l31i"), seeds=3, grid_tests=2):
    """Blind review 14, item 12: the real Premier League arm retrained without the reasoning line (result then score), the
    70B and Llama-3.1-8B, seeds 42-44, answering the four 200-match tests (2019-20 and 2025-26, names shown and hidden),
    with the 108-opening answer grid on the two names-shown tests for the RPS read-out. One job per adapter. Pilots: the
    short check (one epoch, 8 prompts per test) and one seed run to the end before the other two are released."""
    h = lambda s: s / 3600
    per, out = {}, {}
    for t in models:
        x = m[t]
        over = 60 + x.get("stage_s", 0.0) + max(0.0, x["job_minus_stages_s"] or 0.0)
        job = over + x["train_s"] + math.ceil(4 / PAR[t]) * x["test200_s"] + x["probs_per_prompt_s"] * grid_tests * 200 + x["test200_s"] * 0.05
        out[t] = {"per_run_h": h(job), "gpu_h_seeds": seeds * h(job), "gpu_h_short_pilot": h(job_s(m, t, "train", True))}
        per[t] = out[t]["gpu_h_short_pilot"] + seeds * h(job)
    return {"models": list(models), "seeds": seeds, "per_model": out, "gpu_h": sum(per.values()),
            "wall_h_if_gpus_free": max(out[t]["gpu_h_short_pilot"] for t in models) + 2 * max(out[t]["per_run_h"] for t in models),
            "note": "wall: short pilot, then one seed to the end, then the other two at once"}


def no_reason_rest(m, models=("l70i", "l31i"), seeds=3, cells=("known_fake", "unknown_real")):
    """Blind review 14, item 12, the rest of the 2x2 without the reasoning line: the fake Premier League and real League Two
    arms of both models, seeds 42-44, the four 200-match tests, no answer grid. One job per adapter."""
    h = lambda s: s / 3600
    out = {}
    for t in models:
        x = m[t]
        over = 60 + x.get("stage_s", 0.0) + max(0.0, x["job_minus_stages_s"] or 0.0)
        job = over + x["train_s"] + math.ceil(4 / PAR[t]) * x["test200_s"] + x["test200_s"] * 0.05
        out[t] = {"per_run_h": h(job), "gpu_h": len(cells) * seeds * h(job)}
    return {"models": list(models), "cells": list(cells), "seeds": seeds, "per_model": out,
            "gpu_h": sum(v["gpu_h"] for v in out.values()), "wall_h_if_gpus_free": max(v["per_run_h"] for v in out.values())}


def planted(m, ratio=4087 / 4900, plant_tokens=2.5, retry=2.0, merge_s=300.0, seeds=3):
    """Blind review 14, item 13 (notes/predictions_rv14_planted.md, a draft): planted memory in Qwen2.5-7B-Instruct. No
    Qwen2.5-7B stage times are in the round-10 logs, so Mistral-7B's are used, scaled by the accounting ratio of the two
    models' identical round-8 jobs (r8h1-q7i-known_real against r8h1-mi-known_real, seed 42: 4,087 s against 4,900 s; seed
    43: 4,376 against 5,283). Steps: (1) the direct question with the answer grid on the 200 2019-20 test matches, before
    planting; (2) LoRA continued pretraining on the score statements, priced by tokens against one arm's training (about
    250,000 statement tokens against the arm's about 99,000: 192 examples, three epochs, characters / 4), then merging the
    adapter into the weights (merge_s, an allowance, not measured); (3) the direct question on the 2019-20 and 2025-26 tests,
    400 prompts (the planting gate); (4) the real Premier League arm on the planted model, seeds 42-44, the four 200-match
    tests. If the gate fails, one retry at twice the dose (priced as gpu_h_retry). Pilot: steps 1-3 before any arm."""
    h = lambda s: s / 3600
    x = m["mi"]
    over = 60 + max(0.0, x["job_minus_stages_s"] or 0.0)
    gate = lambda n: x["probs_per_prompt_s"] * n + 0.05 * x["test200_s"]
    plant = ratio * (over + gate(200) + plant_tokens * x["train_s"] + merge_s + gate(400))
    again = ratio * (over + retry * plant_tokens * x["train_s"] + merge_s + gate(400))
    arm = ratio * (over + x["train_s"] + math.ceil(4 / PAR["mi"]) * x["test200_s"])
    return {"model": "Qwen2.5-7B-Instruct (Mistral-7B stage times x %.2f)" % ratio, "gpu_h_plant_and_gate": h(plant),
            "gpu_h_retry": h(again), "gpu_h_arms": seeds * h(arm), "per_arm_h": h(arm), "gpu_h": h(plant) + seeds * h(arm),
            "gpu_h_with_retry": h(plant) + h(again) + seeds * h(arm), "wall_h_if_gpus_free": h(plant) + h(arm), "seeds": seeds}


def main():
    m, grid = measured()
    P = {"result_only": {"full": version(m, SIX), "minimal": version(m, MIN)},
         "anonymisation": {"full": anon(m, SIX, 5), "minimal": anon(m, SIX, 3)},
         "reeval_380_three_seasons": {"full": reeval380(m, SIX), "minimal": reeval380(m, MIN)},
         "fewshot20": {"full": fewshot20(m, SIX), "full_380": fewshot20(m, SIX, tests=8)},
         "format_grid": {"full": format_grid(m, True), "minimal": format_grid(m, False)},
         "redecode_penalty_off": {"full": redecode(m, SIX, 4, 5), "minimal": redecode(m, SIX, 2, 5)},
         "no_reason70": {"full": no_reason70(m, True), "minimal": no_reason70(m, False)},
         "rps_grids_small": {"full": rps_grids(m, tests=4), "minimal": rps_grids(m, tests=2)},
         "second_large": {"full": second_large(m, True), "minimal": second_large(m, False)},
         "no_reason_pair": {"real_pl": no_reason_pair(m)},
         "no_reason_rest": {"fake_pl_real_lt": no_reason_rest(m)},
         "planted": {"draft": planted(m)}}
    P["format_grid_with_vi"] = {v: {"models": ["l70i", "l31i", "l3i"], "gpu_h": P["format_grid"][v]["gpu_h"] + P["no_reason70"][v]["gpu_h"],
                                    "wall_h_if_gpus_free": max(P["format_grid"][v]["wall_h_if_gpus_free"], P["no_reason70"][v]["wall_h_if_gpus_free"])}
                                for v in ("full", "minimal")}
    out = {"status": "post hoc: priced after blind reviews 10, 11, 12, 13 and 14 on Nov 3, 2026; nothing run", "measured": m,
           "equivalence_projection": projection(),
           "grid_per_prompt_s": grid, "par": PAR, "prices": P, "definitions": __doc__,
           "sources": [str(LOGS.relative_to(HERE.parent)), str(SACCT.relative_to(HERE.parent))]}
    (HERE / "rv10_price.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for k, v in P.items():
        for ver, x in v.items():
            print(f"{k:24s} {ver:8s} GPU-h {x['gpu_h']:6.1f}  wall {x['wall_h_if_gpus_free']:4.1f} h  models {' '.join(x.get('models', [x.get('model', '')]))}")
    for t, e in out["equivalence_projection"].items():
        print(t, {k: round(v, 2) if isinstance(v, float) else v for k, v in e.items()})
    for t in SIX:
        print(t, {k: round(v, 1) if isinstance(v, float) else v for k, v in m[t].items()})


if __name__ == "__main__":
    main()
