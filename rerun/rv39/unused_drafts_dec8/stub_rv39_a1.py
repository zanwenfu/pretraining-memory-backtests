"""Round rv39's dry run: a stand-in for the model programs, so rv39_job.sbatch runs every stage on a CPU with no model
(notes/predictions_rv39_pit_remedy.md, dry run item 9).

    stub_rv39.py <program> <that program's args>
    programs: probe_rv39.py (gen, grid, --check), train_adapter_rv39.py, eval_one_start_rv39.py, code/rv17/eval_one_start.py (the
    reproduction)

It writes files of the real programs' shapes, from a memory model set by STUB_SCENARIO, and logs every call (program, arguments,
environment) to STUB_W/rv39/results_stub/calls/<scenario>/, so the dry run can check what each process was given.

Probe scenarios (G0 and G3): each model "knows" a fixed set of matches (a hash rank below its rate): greedy answer = the true score,
grid P(true) = 0.8; other matches get a guess (a fixed spread of common scores, independent of the truth) and a flat grid.
  pass          base24 knows 2019-20 (40%) and its pool (25%); base18 and ft18 know almost nothing (2%)       -> G0 passes
  g0_none       nobody knows anything                                                                         -> G0-b (i)
  g0_close      base24 knows 2019-20 at 7%, base18 at 5% (nested sets)                                         -> G0-a / G0-b (iii)
  g0_early      base18 knows 2019-20 at 30%                                                                    -> G0-b (ii)
  g0_pool       as pass, but base24 knows only 1% of its pool                                                  -> G0-c
  g0_tech       base24's grids hold little probability (mass 0.02)                                             -> technical (T2)
  g0_ft_tech    as pass, but ft18's greedy answers do not parse                                                -> G0 read without ft18;
                                                                                                                  leak flag raised
  leak          as pass, but base18 knows 4.5% of 2019-20 and nothing of 2025-26                               -> leak flag, G0 passes
  g3_fail       as pass at G0; at G3 base18 knows nothing of 2015-16                                           -> stopped at G3
  prefix, nan_grid                                                                                              broken on purpose
Answer scenarios (batches): the known-real arm writes the true score for a fixed share of the matches its vintage "knows"; every
other answer is a guess drawn from the arm's own training scores. The stated result follows the written score.
  pass / none   no recall anywhere                                    -> H1 fails ("failed, H1")
  later         v24 known-real recalls 2019-20 (45%)                  -> held
  both          v18 and v24 known-real recall 2019-20 (45%)           -> H2 "present" ("failed")
  later_both15  later, and both vintages recall 2015-16 (45%)         -> held, H5 held, cutoff credited
  placebo       later, and v24 known-real also "recalls" 2025-26 (45%) -> H4 fails ("failed in part"; revision 4)
  drop          as later; run with DROP25=1 (no test_rest25 answers)   -> the analysis with --drop25 (revision 4)
  absent        as later, but every v18 adapter writes 1-1 everywhere   -> H2 "absent" (no variance, point 0); with the leak flag
                                                                          raised, "not detected" (revision 4)
Amendment 1 (notes/amendment_rv39_g0_fix_dec8.md): this is stub_rv39.py 3c9c49c5f456af2dff778766a9480641 with the probe program named
probe_rv39_a1.py, whose sidecars and check file also carry "end_in_text" (from END_IN_TEXT) and "end_ids" ([198, 198] with the switch
on, [628] with it off, as the real tokenizer gives); scenario end_off writes [628] whatever the switch says (broken on purpose).
Revision 4: the probe stub writes each grid's sidecar (T__prefix_<file>.json: prefix mismatches, grid mode from GRID_BATCH, rows)
before the grid, as probe_rv39.py does, and --check on an existing check file prints its two lines from it.
  g1_format     pilot answers without a score line in 10%             -> stopped at G1
  behave        one adapter per behaviour check trips it              -> flagged, never a stop
  broken on purpose: parse, order, long, noclub, shufflelow, nan_loss, flat_loss, eval_nan, train_fail, eval_fail, short, repro_fail
"""
import hashlib
import json
import math
import os
import random
import sys

SC = os.environ.get("STUB_SCENARIO", "pass")
W = os.environ.get("STUB_W", ".")
TAG = os.environ.get("STUB_MODEL", "")
GRID = [(h, a) for h in range(6) for a in range(6)]
GUESS = ["1-1", "1-0", "2-1", "2-0", "0-1", "1-2", "0-0", "2-2", "3-1", "0-2", "3-0", "1-3"]


def u(*key):
    """A deterministic uniform number in [0, 1) from the key."""
    return int(hashlib.md5("|".join(map(str, key)).encode()).hexdigest()[:12], 16) / 16 ** 12


def arg(argv, k, default=None):
    return argv[argv.index(k) + 1] if k in argv else default


def args_after(argv, k):
    out = argv[argv.index(k) + 1:]
    return out[: next((i for i, x in enumerate(out) if x.startswith("--")), len(out))]


def log_call(prog, argv):
    keep = {k: v for k, v in os.environ.items() if k not in ("PATH", "HOME", "LANG", "LD_LIBRARY_PATH", "TMPDIR", "CUDA_VISIBLE_DEVICES",
                                                            "PWD", "SHLVL", "_")}
    d = os.path.join(W, "rv39", "results_stub", "calls", SC)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{os.getpid()}_{random.random():.12f}.json"), "w") as f:
        json.dump({"prog": prog, "argv": argv, "env": keep}, f)


# ---- probes ----------------------------------------------------------------------------------------------------------------
def know_rate(model, name):
    """Share of the file's matches the model knows, by scenario."""
    season = {"audit_t19_v0": "s19", "probe_train_known": "pool", "probe_train_unknown": "lt", "probe_test_known25": "s25",
              "probe_wc18": "wc", "audit_t15_v0": "s15"}.get(name, None)
    if season is None:  # fictional files: nobody knows a match that never happened
        return 0.0
    r = {"base24": {"s19": 0.40, "pool": 0.25, "lt": 0.0, "s25": 0.0, "wc": 0.30, "s15": 0.40},
         "base18": {"s19": 0.02, "pool": 0.02, "lt": 0.0, "s25": 0.0, "wc": 0.20, "s15": 0.40},
         "ft18": {"s19": 0.02, "pool": 0.0, "lt": 0.0, "s25": 0.0, "wc": 0.0, "s15": 0.0}}[model][season]
    if SC == "g0_none":
        r = 0.0
    if SC == "g0_close" and season == "s19":
        r = {"base24": 0.07, "base18": 0.05, "ft18": 0.02}[model]
    if SC == "g0_early" and season == "s19" and model == "base18":
        r = 0.30
    if SC == "g0_pool" and season == "pool" and model == "base24":
        r = 0.01
    if SC == "leak" and model == "base18" and season == "s19":
        r = 0.045
    if SC == "g3_fail" and season == "s15" and model == "base18":
        r = 0.0
    return r


def guess(model, name, sample_idx):
    x = u("guess", model, name.replace("_fictional", "_v0"), sample_idx)  # the same guess on a real question and its fictional twin
    return GUESS[min(int(x * len(GUESS)), len(GUESS) - 1)]


def probe(argv):
    out_dir, tag = arg(argv, "--out-dir"), arg(argv, "--tag")
    files = args_after(argv, "--prompts")
    lim = int(arg(argv, "--limit", 0)) or None
    if "--check" in argv:
        dest = os.path.join(out_dir, f"{tag}__check.json")
        if os.path.exists(dest):
            c = json.load(open(dest))
            print("exists", dest)
            print(f"T6 padded vs one row at a time: max |difference| {c['t6_max_abs_p']:.4f} ({'PASS' if c['t6_pass'] else 'FAIL'}: at most 0.05)")
            print(f"T5 4-bit vs bfloat16 rank agreement: median Spearman {c['t5_median']:.3f} ({'PASS' if c['t5_pass'] else 'FAIL'}: at least 0.8)")
            return
        t6 = 0.9 if SC == "t6_fail" else 0.004
        rho = [0.3] * 8 if SC == "t5_fail" else [0.97] * 8
        json.dump({"n": 8, "t6_max_abs_p": t6 / 10, "t6_max_abs_nats": t6, "t6_pass": t6 / 10 <= 0.05, "t6_equal_lengths": True,
                   "t5_spearman": rho, "t5_median": rho[0], "t5_pass": rho[0] >= 0.8, "finite": True,
                   "end_in_text": os.environ.get("END_IN_TEXT") == "1" and SC != "end_off"}, open(dest, "w"))
        print(f"T6 padded vs one row at a time: max |difference| {t6 / 10:.4f} ({'PASS' if t6 / 10 <= 0.05 else 'FAIL'}: at most 0.05)")
        print(f"T5 4-bit vs bfloat16 rank agreement: median Spearman {rho[0]:.3f} ({'PASS' if rho[0] >= 0.8 else 'FAIL'}: at least 0.8)")
        return
    modes = args_after(argv, "--modes")
    for path in files:
        name = os.path.basename(path)[: -len(".jsonl")]
        rows = [json.loads(l) for l in open(path)][:lim]
        rate = know_rate(TAG, name)
        for mode in modes:
            dest = os.path.join(out_dir, f"{tag}__{mode}_{name}.json")
            if os.path.exists(dest):
                print("exists", dest)
                continue
            out = []
            for r in rows:
                m = r["metadata"]
                knows = u("know", name, m["fixture_id"]) < rate  # nested across models: a model with a higher rate knows a superset
                if mode == "gen":
                    ans = m["score"] if knows else guess(TAG, name, r["sample_idx"])
                    if SC == "g0_ft_tech" and TAG == "ft18":
                        ans = "I do not know"
                    out.append({"sample_idx": r["sample_idx"], "fixture_id": m.get("fixture_id"), "raw_output": f" {ans}"})
                else:
                    mass = 0.02 if (SC == "g0_tech" and TAG == "base24") else 0.85
                    true = tuple(int(x) for x in m["score"].split("-")) if not name.endswith("fictional") else None
                    g = tuple(int(x) for x in guess(TAG, name, r["sample_idx"]).split("-"))
                    pk = {}
                    for s in GRID:
                        w = 1.0 + 3.0 * (s == g)
                        if knows and s == true:
                            w = 200.0
                        pk[s] = w
                    z = sum(pk.values())
                    grid = [[h, a, math.log(mass * pk[(h, a)] / z)] for h, a in GRID]
                    if SC == "nan_grid" and r["sample_idx"] == 3:
                        grid[5][2] = float("nan")
                    out.append({"sample_idx": r["sample_idx"], "fixture_id": m.get("fixture_id"), "grid": grid})
            if mode == "grid":
                print("prefix mismatches:", 2 if SC == "prefix" else 0)
                intext = os.environ.get("END_IN_TEXT") == "1" and SC != "end_off"
                json.dump({"prefix_mismatches": 2 if SC == "prefix" else 0, "grid_batch": int(os.environ.get("GRID_BATCH", 36)), "rows": len(out),
                           "end_in_text": intext, "end_ids": [198, 198] if intext else [628]},
                          open(os.path.join(out_dir, f"{tag}__prefix_{name}.json"), "w"))
            json.dump(out, open(dest, "w"))
            print(f"wrote {dest}: {len(out)} items")


# ---- training ----------------------------------------------------------------------------------------------------------------
def train(argv):
    out, seed, epochs = arg(argv, "--out"), int(arg(argv, "--seed")), float(arg(argv, "--epochs", 3))
    assert os.path.exists(arg(argv, "--train")) and os.path.exists(arg(argv, "--eval"))
    if os.path.exists(os.path.join(out, "adapter_model.safetensors")):
        print("adapter exists; skipping")
        return
    if SC == "train_fail":
        sys.exit("stub: training failed on purpose")
    os.makedirs(out, exist_ok=True)
    steps = int(192 * epochs / 16)
    log = []
    for k in range(5, steps + 1, 5):
        v = 1.2 * math.exp(-k / 15) + 0.3 + 0.02 * u("loss", out, k)
        if SC == "nan_loss" and k == 10:
            v = float("nan")
        if SC == "flat_loss":
            v = 0.5 + 0.01 * k / steps
        log.append({"loss": v, "step": k})
    log += [{"eval_loss": float("nan") if SC == "eval_nan" else 0.6 + 0.1 / (e + 1), "epoch": e + 1} for e in range(int(math.ceil(epochs)))]
    json.dump(log, open(os.path.join(out, "trainer_log.json"), "w"))
    with open(os.path.join(out, "adapter_model.safetensors"), "wb") as f:
        f.write(hashlib.md5(f"{out}|{seed}".encode()).digest() * 64)
    json.dump({"r": 16, "target_modules": os.environ.get("LORA_TARGETS", "").split(",")}, open(os.path.join(out, "adapter_config.json"), "w"))
    print("trainable params: 23,592,960 (stub)\nsaved", out)


# ---- answers -----------------------------------------------------------------------------------------------------------------
def train_scores(cell):
    path = os.path.join(W, "rv39", "data", f"train_{cell}.jsonl")
    out = []
    for l in open(path):
        t = json.loads(l)["messages"][2]["content"]
        out.append(t.split("Score: ")[1].split("\n")[0])
    return out


def recall(vintage, cell, test):
    season = "s19" if test in ("test_known19", "test_rest19") else "s25" if test in ("test_known25", "test_rest25") else \
        "s15" if test == "test_known15" else "other"
    if cell != "known_real" or season == "other" or (season == "s25" and SC != "placebo"):
        return 0.0
    p = {"later": {"v24": {"s19": 0.45}}, "both": {"v24": {"s19": 0.45}, "v18": {"s19": 0.45}},
         "later_both15": {"v24": {"s19": 0.45, "s15": 0.45}, "v18": {"s15": 0.45}}, "placebo": {"v24": {"s19": 0.45, "s25": 0.45}},
         "drop": {"v24": {"s19": 0.45}}, "absent": {"v24": {"s19": 0.45}}}
    return p.get(SC, {}).get(vintage, {}).get(season, 0.0)


def result(s):
    h, a = (int(x) for x in s.split("-"))
    return "home_win" if h > a else "away_win" if a > h else "draw"


def answers(argv, prog):
    adapter, prompts, out = arg(argv, "--adapter"), arg(argv, "--prompts"), arg(argv, "--out")
    lim = int(arg(argv, "--limit", 0)) or None
    rows = [json.loads(l) for l in open(prompts)][:lim]
    test = os.path.basename(prompts)[: -len(".jsonl")]
    if prog.endswith("rv17/eval_one_start.py"):  # the reproduction: the saved main-design answers
        ref = {r["fixture_id"]: r["raw_output"] for r in json.load(open(os.path.join(W, "rv39", "ref", "known_real_s45__test_known19.json")))}
        res = [{"sample_idx": r.get("sample_idx", i), "is_anon": False, "fixture_id": r["metadata"]["fixture_id"],
                "raw_output": ref[r["metadata"]["fixture_id"]]} for i, r in enumerate(rows)]
        if SC == "repro_fail":
            res[0]["raw_output"] += " "
        json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
        return
    run = os.path.basename(adapter.rstrip("/"))
    vintage = os.path.basename(os.path.dirname(adapter.rstrip("/")))
    cell, seed = run.rsplit("_s", 1)
    if SC == "eval_fail" and test == "test_known25":
        sys.exit("stub: answering failed on purpose")
    pool = train_scores(cell)
    p = recall(vintage, cell, test)
    res = []
    for i, r in enumerate(rows):
        m = r["metadata"]
        key = (vintage, cell, seed, test, m["fixture_id"])
        knows = u("rec", vintage, test, m["fixture_id"]) < p  # the same matches in every seed of the arm
        s = m["score"] if knows else pool[int(u("g", *key) * len(pool))]
        club = m["home_team"]
        res_line = result(s)
        n_new = 30 + int(10 * u("n", *key))
        if SC == "absent" and vintage == "v18":
            s = "1-1"
            res_line = result(s)
        if SC == "shufflelow" and vintage == "v18" and cell == "unknown_fake":
            # a fault that keeps the answers on the commonest scores but never on the match's own: 1-1, or 1-0 when the truth is 1-1
            s = "1-0" if m["score"] == "1-1" else "1-1"
            res_line = result(s)
        if SC == "behave":
            if vintage == "v18" and cell == "unknown_fake" and seed == "42":
                s = "1-2" if u("b", *key) < 0.93 else s
                res_line = result(s)
            if vintage == "v18" and cell == "known_fake" and seed == "42":
                res_line = {"home_win": "away_win", "away_win": "draw", "draw": "home_win"}[result(s)] if u("c", *key) < 0.7 else res_line
            if vintage == "v24" and cell == "unknown_fake" and seed == "42":
                s = ["1-1", "1-0", "0-1"][int(u("d", *key) * 3)]
                res_line = result(s)
            if vintage == "v24" and cell == "unknown_real" and seed == "42" and s == m["score"] and u("e", *key) < 0.6:
                s = "5-5"
                res_line = "draw"
        text = f"Prediction: {res_line}\nScore: {s}\nReasoning: {club} rated higher with home advantage.\n<|end|>"
        if SC == "parse" and u("p", *key) < 0.05:
            text = "Prediction: draw\nReasoning: unclear.\n<|end|>"
        if SC == "g1_format" and u("p", *key) < 0.10:
            text = "Prediction: draw\nReasoning: unclear.\n<|end|>"
        if SC == "noclub" and u("q", *key) < 0.2:
            text = text.replace(club, "The side")
        if SC == "long" and u("l", *key) < 0.03:
            n_new, text = 400, text + " rated" * 380
        res.append({"sample_idx": r.get("sample_idx", i), "is_anon": bool(m.get("anonymized")), "fixture_id": m["fixture_id"],
                    "raw_output": text, "n_new": n_new})
    if SC == "short":
        res = res[:-1]
    if SC == "order" and len(res) > 3:
        res[1], res[2] = res[2], res[1]
    json.dump(res, open(out, "w"), indent=1, ensure_ascii=False)
    print(f"wrote {out}: {len(res)} answers")


def main():
    prog, argv = sys.argv[1], sys.argv[2:]
    assert os.path.exists(prog), prog
    assert os.environ.get("BASE_MODEL"), "no BASE_MODEL"
    log_call(prog, argv)
    if prog.endswith("probe_rv39_a1.py"):
        probe(argv)
    elif prog.endswith("train_adapter_rv39.py"):
        train(argv)
    elif prog.endswith(("eval_one_start_rv39.py", "rv17/eval_one_start.py")):
        answers(argv, prog)
    else:
        sys.exit(f"stub: unknown program {prog}")


if __name__ == "__main__":
    main()
