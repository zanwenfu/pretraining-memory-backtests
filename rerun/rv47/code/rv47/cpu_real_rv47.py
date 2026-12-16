"""Round rv47 free dry run with the REAL tokenizers and models, on a cluster CPU node (no GPU): one model per job
(code/rv47/cpu_real_rv47.sbatch). It must pass before the stamp; a model that fails a terminal step leaves the round in a dated note.

  1. TOKENS (terminal): every window prompt of every file (P and A, four windowed versions, 61 values each): rv45's span rule for the
     answer " <value>\\n" (the prompt's ids kept, the decoded text exact, the spans distinct and non-empty). Every training and
     evaluation text (prompt + completion + end token) is shorter than 768 tokens. Review minor 4: the answer lengths in tokens of
     every value the round can write (every window value, every truth, -9.9 .. 19.9) with the leading space and the newline; the
     greedy step's 8 new tokens must hold the longest. The "not published" rows tokenize without error.
  2. THE TRAINER'S OWN LABELS (terminal; review minor 8): train_rv47.py --capture --tiny (the real tokenizer and TRL's preparation, a
     2-layer stand-in model): for every training and evaluation row, the labels are -100 on every prompt position and equal the
     input ids on the completion; the completion's ids, less the end token, equal the scorer's span ids for the row's truth; the last
     label is the end token.
  3. THE MODEL ON CPU (terminal since the second review, M6; every model):
     a. two training steps of train_rv47.py (one row each, --cpu-check) in 4-bit NF4 on the CPU (bitsandbytes' CPU backend); if they
        fail, the same two steps unquantised (NO_QUANT=1), the 4-bit error text recorded; one must complete;
     b. answer_rv47.py --stage dry with that adapter: the arithmetic check (float32 everywhere), greedy answers on two prompts of every
        pilot file (shapes only, no truth read), the cached scorer against rv45's full-row scorer on two prompts (its verdict recorded;
        the pilot's is the gate); a 4-bit answer failure is retried once on the unquantised base (RV47_FORCE_UNQUANT=1); one must exit 0;
     c. PIT-4B: whether its own code trains and answers in 4-bit (else the registered NO_QUANT fallback is written to the run log
        before the stamp).
  Peak memory (CPU) recorded. Writes OUT/cpu_real_<tag>.json and prints "CPU REAL <tag>: PASS" or "FAIL" (terminal steps only).

    python cpu_real_rv47.py --tag T --model DIR --prompts DIR --out DIR --rv45-code DIR
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import subprocess
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpi_rv47 as C  # noqa: E402
import tok_rv47 as T  # noqa: E402


def jl(p):
    return [json.loads(x) for x in open(p, encoding="utf-8")]


def ids_of(tok, text):
    return tok(text, add_special_tokens=True)["input_ids"]


def tokens_step(tag, tok, prompts):
    res = {"span_failures": 0, "windows": 0, "longest_train_text": 0, "longest_prompt": 0, "answer_tokens_max": 0, "detail": []}
    plan = json.load(open(os.path.join(prompts, "plan_rv47.json")))
    names = sorted(plan["stages"]["b2"]["windows"])
    for name in names:
        for r in jl(os.path.join(prompts, f"{name}.jsonl")):
            p = r["prompt"]
            p_ids = ids_of(tok, p)
            res["longest_prompt"] = max(res["longest_prompt"], len(p_ids))
            spans = []
            for c in r["window"]:
                x = ids_of(tok, p + " " + c + "\n")
                sp = x[len(p_ids):]
                bad = x[:len(p_ids)] != p_ids or not sp or tok.decode(p_ids + sp, skip_special_tokens=True,
                                                                         clean_up_tokenization_spaces=False) != p + " " + c + "\n"
                if bad:
                    res["span_failures"] += 1
                    if len(res["detail"]) < 5:
                        res["detail"].append([r["id"], c])
                spans.append(tuple(sp))
            res["span_failures"] += len(spans) - len(set(spans))
            res["windows"] += 1
    for name in sorted(plan["stages"]["b2"]["answers"]):
        for r in jl(os.path.join(prompts, f"{name}.jsonl")):
            res["longest_prompt"] = max(res["longest_prompt"], len(ids_of(tok, r["prompt"])))
    for f in ("train_rv47.jsonl", "eval_rv47.jsonl"):
        for r in jl(os.path.join(prompts, f)):
            res["longest_train_text"] = max(res["longest_train_text"], len(ids_of(tok, r["prompt"] + r["completion"])) + 1)
    ctx = "Forecast, change from a year earlier, %, one decimal:"
    c_ids = ids_of(tok, ctx)
    for v in range(-99, 200):
        n = len(ids_of(tok, ctx + " " + C.fmt(v) + "\n")) - len(c_ids)
        res["answer_tokens_max"] = max(res["answer_tokens_max"], n)
    res["pass"] = res["span_failures"] == 0 and res["longest_train_text"] < 768 and res["answer_tokens_max"] <= 8
    return res


def capture_step(tag, tok, model_dir, prompts, out):
    cap = os.path.join(out, f"capture_{tag}.json")
    cmd = [sys.executable, os.path.join(HERE, "train_rv47.py"), "--tag", tag, "--model", model_dir, "--train",
           os.path.join(prompts, "train_rv47.jsonl"), "--eval", os.path.join(prompts, "eval_rv47.jsonl"), "--out",
           os.path.join(out, f"capture_run_{tag}"), "--seed", "42", "--capture", cap, "--tiny"]
    p = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, "COMPUTE_DTYPE": "bfloat16"})
    if p.returncode != 0:
        return {"pass": False, "error": p.stderr[-800:]}
    d = json.load(open(cap))
    rows = jl(os.path.join(prompts, "train_rv47.jsonl")) + jl(os.path.join(prompts, "eval_rv47.jsonl"))
    bad, n = [], 0
    for r, c in zip(rows, d["rows"]):
        n += 1
        p_ids = ids_of(tok, r["prompt"])
        ids, lab = c["input_ids"], c["labels"]
        k = len(p_ids)
        span = ids_of(tok, r["prompt"] + r["completion"])[k:]
        ok = (ids[:k] == p_ids and all(x == -100 for x in lab[:k]) and lab[k:] == ids[k:] and ids[k:-1] == span
              and ids[-1] == d["eos_id"] and lab[-1] == d["eos_id"])
        if not ok and len(bad) < 5:
            bad.append({"i": c["i"], "split": c["split"], "prompt_len": k, "ids_tail": ids[k - 2:], "labels_tail": lab[k - 2:], "span": span})
    return {"pass": not bad and n == len(d["rows"]) == len(rows), "rows": n, "faults": bad}


def run_train(tag, model_dir, prompts, run, env):
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.join(HERE, "train_rv47.py"), "--tag", tag, "--model", model_dir, "--train",
                        os.path.join(prompts, "train_rv47.jsonl"), "--eval", os.path.join(prompts, "eval_rv47.jsonl"), "--out", run,
                        "--seed", "42", "--max-steps", "2", "--epochs", "1", "--cpu-check"], capture_output=True, text=True, env=env)
    out = {"exit": p.returncode, "seconds": round(time.time() - t0), "tail": (p.stdout + p.stderr)[-1500:]}
    if p.returncode == 0:
        log = json.load(open(os.path.join(run, "trainer_log.json")))
        out["losses"] = [x.get("loss") for x in log if "loss" in x]
        out["eval_losses"] = [x.get("eval_loss") for x in log if "eval_loss" in x]
    return out


def run_answers(tag, model_dir, run, prompts, ans, rv45_code, env):
    t0 = time.time()
    p = subprocess.run([sys.executable, os.path.join(HERE, "answer_rv47.py"), "run", "--tag", tag, "--stage", "dry", "--model", model_dir,
                        "--adapter", run, "--prompts", prompts, "--out", ans, "--rv45-code", rv45_code], capture_output=True, text=True, env=env)
    out = {"exit": p.returncode, "seconds": round(time.time() - t0), "tail": (p.stdout + p.stderr)[-1500:]}
    if p.returncode == 0:
        sc = json.load(open(os.path.join(ans, "scorer_check.json")))
        out["scorer_check"] = {"verdict": sc["verdict"], "max_abs_diff": sc.get("max_abs_diff"), "error": sc.get("error")}
        ck = json.load(open(os.path.join(ans, "checks.json")))
        out["windows_dropped"] = ck.get("windows_dropped")
        shapes = {}
        for f in sorted(os.listdir(ans)):
            if f.startswith("answers_"):
                for r in jl(os.path.join(ans, f)):
                    shapes[f[8:-6]] = shapes.get(f[8:-6], []) + [r["value"] is not None]
        out["answer_shapes_parsed"] = {k: f"{sum(v)}/{len(v)}" for k, v in shapes.items()}
    return out


def model_step(tag, model_dir, prompts, out, rv45_code):
    """Review 2, M6 (terminal): two training steps in 4-bit on the CPU; if they fail, the same two steps unquantised (NO_QUANT=1, the
    same code otherwise; the 4-bit error text is recorded); one of the two must complete. Then the answer step (--stage dry) with that
    adapter; if a 4-bit answer step fails, once more on the unquantised base (RV47_FORCE_UNQUANT=1, CPU only); one must exit 0. The run
    log says which path passed; a 4-bit failure on the CPU alone is bitsandbytes' CPU backend, not a fault of the card's path, only if
    the unquantised path passed with the same code."""
    res = {}
    env = {**os.environ, "COMPUTE_DTYPE": "bfloat16", "RV47_DEVICE": "cpu"}
    run4, runu = os.path.join(out, f"run_{tag}_4bit"), os.path.join(out, f"run_{tag}_unquant")
    res["train_4bit"] = run_train(tag, model_dir, prompts, run4, env)
    run = run4
    if res["train_4bit"]["exit"] != 0:
        res["train_unquant"] = run_train(tag, model_dir, prompts, runu, {**env, "NO_QUANT": "1"})
        run = runu if res["train_unquant"]["exit"] == 0 else None
    res["train_pass"] = run is not None
    if run is None:
        res["answers_pass"] = False
        return res
    ans4 = os.path.join(out, f"answers_{tag}")
    res["answers"] = run_answers(tag, model_dir, run, prompts, ans4, rv45_code, env)
    if res["answers"]["exit"] != 0 and run == run4:
        res["answers_unquant"] = run_answers(tag, model_dir, run, prompts, ans4 + "_unquant", rv45_code, {**env, "RV47_FORCE_UNQUANT": "1"})
        res["answers_pass"] = res["answers_unquant"]["exit"] == 0
    else:
        res["answers_pass"] = res["answers"]["exit"] == 0
    res["path"] = ("4-bit" if run == run4 else "unquantised") + " training; " + (
        "4-bit answers" if res["answers"]["exit"] == 0 else ("unquantised answers" if res.get("answers_unquant", {}).get("exit") == 0 else "no answers"))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(T.MODELS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rv45-code", required=True)
    ap.add_argument("--skip-model", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    tok = T.load_tokenizer(a.tag, a.model)
    res = {"tag": a.tag, "pad": tok.pad_token, "pad_id": tok.pad_token_id, "eos_id": tok.eos_token_id}
    res["tokens"] = tokens_step(a.tag, tok, a.prompts)
    print("TOKENS", a.tag, json.dumps({k: v for k, v in res["tokens"].items() if k != "detail"}), flush=True)
    res["capture"] = capture_step(a.tag, tok, a.model, a.prompts, a.out)
    print("CAPTURE", a.tag, json.dumps({k: v for k, v in res["capture"].items() if k != "faults"}), flush=True)
    if not a.skip_model:
        res["model"] = model_step(a.tag, a.model, a.prompts, a.out, a.rv45_code)
        print("MODEL", a.tag, json.dumps(res["model"])[:3000], flush=True)
    res["seconds"] = round(time.time() - t0)
    res["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2 ** 20, 1)
    m = res.get("model", {})
    terminal = res["tokens"]["pass"] and res["capture"]["pass"] and (a.skip_model or (m.get("train_pass") and m.get("answers_pass")))
    res["verdict"] = "PASS" if terminal else "FAIL"
    json.dump(res, open(os.path.join(a.out, f"cpu_real_{a.tag}.json"), "w"), indent=1)
    sc = (m.get("answers") or {}).get("scorer_check") or (m.get("answers_unquant") or {}).get("scorer_check")
    print(f"CPU REAL {a.tag}: {res['verdict']} (terminal steps: tokens {res['tokens']['pass']}, labels {res['capture']['pass']}, "
          f"training {m.get('train_pass')}, answers {m.get('answers_pass')}; path {m.get('path')}); scorer check {sc} "
          f"(an 'error' field, not a number, is explained in the run log before the stamp)", flush=True)
    return 0 if terminal else 1


if __name__ == "__main__":
    sys.exit(main())
