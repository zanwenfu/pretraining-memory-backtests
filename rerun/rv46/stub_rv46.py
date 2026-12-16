"""Round rv46's stand-in for every model call in the dry run (rv46_job.sbatch with STUB=<scenario>; no GPU, no model). Called as
    python stub_rv46.py <the real script's path> <its arguments>
and dispatched on the script's name: train_adapter.py (an adapter file and a trainer log), eval_one_start.py / eval_adapter.py (sampled
answers in the answer codes' format), form_probs_a1.py / fp_mem_rv46.py (form SR's 108 rows per prompt in the scorer's format, with the
scorer's log lines). Values are deterministic (from the adapter path, the seed and the fixture), so a rerun gives the same files.
STUB_BREAK (one at a time) plants a fault the job or the reader must catch: nanloss, risingloss, prefix, arith, short, nan, fullpass,
noanswer, misorder, fail_25 (the 2025-26 answer process dies; the retry drill). A rv46-only check: the stand-in scorer refuses prompts that lack the Dixon-Coles line unless they are rv32's (the
anchors and the no-line scoring) or rv30's and rv22's reproduction prompts.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys
from pathlib import Path

RESULTS = ("home_win", "draw", "away_win")
GRID = tuple((h, a) for h in range(6) for a in range(6))
BREAK = os.environ.get("STUB_BREAK", "")


def h01(*xs) -> float:
    return int(hashlib.md5("|".join(map(str, xs)).encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


def arg(args, k, default=None):
    return args[args.index(k) + 1] if k in args else default


def args_after(args, k):
    i = args.index(k) + 1
    out = []
    while i < len(args) and not args[i].startswith("--"):
        out.append(args[i])
        i += 1
    return out


def rows_of(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def train(args):
    out = Path(arg(args, "--out"))
    out.mkdir(parents=True, exist_ok=True)
    seed = arg(args, "--seed")
    blob = hashlib.md5(f"{arg(args, '--train')}|{seed}|{os.environ.get('STUB_TAG')}".encode()).digest() * 64
    (out / "adapter_model.safetensors").write_bytes(blob)
    (out / "adapter_config.json").write_text(json.dumps({"stub": True, "seed": seed}))
    log = []
    for i in range(36):
        v = 2.3 * math.exp(-i / 12) + 0.25 + 0.01 * h01(seed, i)
        if BREAK == "risingloss":
            v = 0.3 + 0.05 * i
        if BREAK == "nanloss" and i == 20:
            v = float("nan")
        log.append({"step": 5 * (i + 1), "loss": v})
        if (i + 1) % 12 == 0:
            log.append({"epoch": (i + 1) // 12, "eval_loss": 0.6 + 0.01 * h01(seed, "e", i)})
    (out / "trainer_log.json").write_text(json.dumps(log))
    print(f"stub training: {out}")


def answer_of(adapter, r):
    """A plausible score-first answer, deterministic."""
    u = h01(adapter, r["metadata"]["fixture_id"])
    h, a = (1, 1) if u < 0.3 else (2, 1) if u < 0.55 else (1, 0) if u < 0.7 else (2, 0) if u < 0.8 else (0, 1) if u < 0.9 else (1, 2)
    res = "home_win" if h > a else "away_win" if h < a else "draw"
    return f"Score: {h}-{a}\nPrediction: {res}\nReasoning: stand-in."


def answers(args):
    p, o = arg(args, "--prompts"), arg(args, "--out")
    if BREAK == "fail_25" and "test_all25" in p:  # a planted death of one answer process (the retry drill)
        raise SystemExit("stand-in answer process killed (planted)")
    rows = rows_of(p)[: int(arg(args, "--limit", 10 ** 9))]
    ad = arg(args, "--adapter")
    out = [{"fixture_id": r["metadata"]["fixture_id"], "raw_output": answer_of(ad, r)} for r in rows]
    if BREAK == "noanswer":
        out = out[:-1]
    if BREAK == "misorder" and len(out) > 2:
        out[0], out[1] = out[1], out[0]
    json.dump(out, open(o, "w"))
    print(f"wrote {o}: {len(out)} answers in 3s")


def lp_rows(adapter, r, scen):
    """108 rows [h, a, r, lp_score, lp_result]: a Poisson-like grid, the result line following its score. With the Dixon-Coles line in
    the prompt the grid takes the line's expected goals (a stand-in forecaster that reads the line, scenario "ignore" excepted); without
    it, rates from the prompt's Elo ratings, pulled toward the average (a stand-in for rv38's no-signal forecaster)."""
    md = r["metadata"]
    m = re.search(r"expected goals: home (\d+\.\d\d), away (\d+\.\d\d)", r["messages"][1]["content"])
    if m and scen != "ignore":
        lam, mu = float(m[1]), float(m[2])
    else:
        d = (md.get("elo_h", 1500) + 60 - md.get("elo_a", 1500)) / 400
        lam, mu = 1.35 * math.exp(0.2 * d), 1.1 * math.exp(-0.2 * d)
    ps = {}
    for h, a in GRID:
        ps[(h, a)] = math.exp(-lam - mu) * lam ** h * mu ** a / (math.factorial(h) * math.factorial(a))
    z = sum(ps.values()) / 0.95
    out = []
    for res in RESULTS:
        for h, a in GRID:
            ls = math.log(ps[(h, a)] / z) + 0.001 * (h01(adapter, md["fixture_id"], h, a) - 0.5)
            own = "home_win" if h > a else "away_win" if h < a else "draw"
            lr = math.log(0.98) if res == own else math.log(0.01)
            out.append([h, a, res, ls, lr])
    return out


def scorer(args):
    form = arg(args, "--form")
    if form != "SR":
        raise SystemExit("rv46 scores form SR only")
    od, name = Path(arg(args, "--out-dir")), arg(args, "--name")
    lim = int(arg(args, "--limit", 10 ** 9))
    path = arg(args, "--path", "auto")
    ad = arg(args, "--adapter")
    scen = os.environ.get("STUB_SCENARIO", "")
    arith = "as registered" if BREAK == "arith" else "float32 with TF32 products (version a1: forms T and SR)"
    print(f"SCORING ARITHMETIC {arith}; load nf4; COMPUTE_DTYPE stub; TF32 True", flush=True)
    for p in args_after(args, "--prompts"):
        rows = rows_of(p)[:lim]
        for r in rows:
            u = r["messages"][1]["content"]
            if "Statistical forecast (Dixon-Coles" not in u and "/prompts_rv32/" not in p and "/prompts_rv30/" not in p and "/prompts_r7f2/" not in p:
                raise SystemExit(f"stand-in scorer: a prompt of {p} has no Dixon-Coles line")
        out = []
        for i, r in enumerate(rows):
            lp = lp_rows(ad, r, scen)
            if path == "full":
                lp = [lp[j] for j in (0, 54, 107)]
                if BREAK == "fullpass":
                    lp = [[x[0], x[1], x[2], x[3] - 0.5, x[4]] for x in lp]
            if BREAK == "nan" and i == 1:
                lp[3][3] = float("nan")
            rec = {"sample_idx": i, "fixture_id": r["metadata"]["fixture_id"], "lead": "", "lp": lp}
            if path == "full":
                rec["pick"] = [0, 54, 107]
            out.append(rec)
        if BREAK == "short":
            out = out[:-1]
        print(f"prefix mismatches: {1 if BREAK == 'prefix' else 0}")
        dest = od / f"{name}__{Path(p).stem}.json"
        json.dump(out, open(dest, "w"), allow_nan=True)
        print(f"wrote {dest}: {len(out)} prompts in {max(1, len(out) // 20)}s", flush=True)
    print("PEAK CARD MEMORY 9.99 GB")


def main():
    script, args = Path(sys.argv[1]).name, sys.argv[2:]
    if script == "train_adapter.py":
        train(args)
    elif script in ("eval_one_start.py", "eval_adapter.py"):
        answers(args)
    elif script in ("form_probs_a1.py", "fp_mem_rv46.py"):
        if script == "fp_mem_rv46.py":
            print("MEMORY FALLBACK expandable_segments:True; empty_cache after every prompt (form_probs_a1.py unchanged)")
        scorer(args)
    else:
        raise SystemExit(f"stub_rv46: unknown script {script}")


if __name__ == "__main__":
    main()
