"""Round rv47 (notes/predictions_rv47_cpi_forecaster.md, "Answers"): one trained adapter answers every version of the stage's
prompts. The base model's code paths are rv45's (rerun/rv45/code/rv45/probe_rv45.py, md5 9b88348f60b4a89fdad6b285fa00a1d4, imported
read-only after an md5 check, never copied): float32 arithmetic (float32_arithmetic, check_arithmetic), the greedy step (greedy: no
repetition penalty, left padding, float32 logits), the full-row teacher-forced scorer (score_pass), free_cache and peak_gb.

New here:
  - the load: the base model in 4-bit NF4 with double quantisation (as trained), dequantised to float32 for each product
    (bnb_4bit_compute_dtype float32), the adapter attached with PEFT, then rv45's float32_arithmetic over the whole wrapped model;
  - the point forecast: rv45's greedy step with at most 8 new tokens (review minor 4), fixed batches of 16 in each prompt file's order
    (PIT-4B one at a time, as rv45); the parsed value is the first number of the form -?[0-9]+.[0-9] (cpi_rv47.parse_answer);
  - the window scorer (secondary measures): the prompt runs once, its cache is copied and repeated for the 61 candidates, and each
    candidate's span (" " + value + "\\n", the tokens after the prompt's) is scored in one right-padded pass on that cache. Its check:
    on the stage's scorer-check prompts it must equal rv45's full-row score_pass within 1e-3 nats on every candidate, else the window
    measures are dropped for that model (registration: never run with full rows, about 40 GPU-hours);
  - span checks on every window prompt (prefix kept, the decoded text exact, spans distinct and non-empty): a failure exits 12;
  - the memory check on the card before anything is answered: the stage's longest greedy batch (out of memory: exit 14); then the
    scorer check (pilot); then the longest window prompt, only if the windows are still wanted. Any error in the scorer check, the
    window memory check or the window scoring (out of memory, a cache the scorer cannot repeat, a model refusing a cached prefix)
    drops the window measures for that model, records why in checks.json ("windows_dropped"), and the answers go on (review 2, B1).
  - RV47_FORCE_UNQUANT=1 (the CPU check only; refused on the card): answer on the unquantised bfloat16 base (review 2, M6).

    python answer_rv47.py run --tag T --stage S --model DIR --adapter DIR --prompts DIR --out DIR --rv45-code DIR [--windows yes|no]
        stages: pilot | b1 | b2 | b3 (plan_rv47.json) | dry (CPU: 2 prompts per file of the pilot's list, the scorer check on 2 prompts)
Exit codes: 2 arguments or plan, 5 rv45's probe is not the pinned one, 12 a span check failed, 14 out of memory in the greedy memory check,
15 the arithmetic is not float32. Outputs in --out: answers_<file>.jsonl, windows_<file>.jsonl, scorer_check.json, checks.json, MD5SUMS.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpi_rv47 as C  # noqa: E402
import tok_rv47 as T  # noqa: E402

RV45_PROBE_MD5 = "9b88348f60b4a89fdad6b285fa00a1d4"
DEVICE = os.environ.get("RV47_DEVICE", "cuda")
TOL = 1e-3
MAX_NEW = 8


def rv45_probe(code_dir):
    """rv45's probe module, read-only, after its md5 check; its device follows ours."""
    p = os.path.join(code_dir, "probe_rv45.py")
    got = hashlib.md5(open(p, "rb").read()).hexdigest()
    if got != RV45_PROBE_MD5:
        print(f"REFUSED: {p} md5 {got}, not rv45's pinned {RV45_PROBE_MD5}", flush=True)
        sys.exit(5)
    os.environ["RV45_DEVICE"] = DEVICE
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    return importlib.import_module("probe_rv45")


def ids_of(tok, text):
    return tok(text, add_special_tokens=True)["input_ids"]


def span_of(tok, prompt, p_ids, c):
    x = ids_of(tok, prompt + " " + c + "\n")
    return {"c": c, "ids": x, "k": len(p_ids), "n": len(x), "prefix_ok": x[:len(p_ids)] == p_ids, "span": x[len(p_ids):]}


def span_checks(tok, prompt, rows):
    p_ids = ids_of(tok, prompt)
    f = {"prefix": 0, "decode": 0, "unique": 0, "empty": 0}
    for r in rows:
        if not r["prefix_ok"]:
            f["prefix"] += 1
        if not r["span"]:
            f["empty"] += 1
        dec = tok.decode(p_ids + r["span"], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if dec != prompt + " " + r["c"] + "\n":
            f["decode"] += 1
    f["unique"] = len(rows) - len({tuple(r["span"]) for r in rows})
    return f


def expand_cache(cache, n):
    """A copy of the prompt's cache repeated n times along the batch (the prompt's own cache is never changed)."""
    c = copy.deepcopy(cache)
    if hasattr(c, "batch_repeat_interleave"):
        c.batch_repeat_interleave(n)
        return c
    if isinstance(c, (tuple, list)):
        return tuple(tuple(t.repeat_interleave(n, dim=0) for t in layer) for layer in c)
    raise TypeError(f"cache of type {type(c).__name__} cannot be repeated")


def score_cached(model, tok, prompt, cands, dev):
    """Per candidate c: the log-probability of its span given the prompt, with the prompt run once."""
    import torch
    p_ids = ids_of(tok, prompt)
    rows = [span_of(tok, prompt, p_ids, c) for c in cands]
    spans = [r["span"] for r in rows]
    P = len(p_ids)
    with torch.no_grad():
        out = model(input_ids=dev(torch.tensor([p_ids])), use_cache=True, logits_to_keep=1)
        first = torch.log_softmax(out.logits[0, -1].float(), -1)
        cache = expand_cache(out.past_key_values, len(spans))
        L = max(len(s) for s in spans)
        ids = torch.full((len(spans), L), tok.pad_token_id, dtype=torch.long)
        att = torch.zeros((len(spans), P + L), dtype=torch.long)
        att[:, :P] = 1
        for j, s in enumerate(spans):
            ids[j, :len(s)] = torch.tensor(s)
            att[j, P:P + len(s)] = 1
        out2 = model(input_ids=dev(ids), attention_mask=dev(att), past_key_values=cache, use_cache=True)
        lp2 = torch.log_softmax(out2.logits.float(), -1)
        if out2.logits.dtype != torch.float32 or out.logits.dtype != torch.float32:
            print("REFUSED: the cached scorer's logits are not float32", flush=True)
            sys.exit(15)
        res = []
        for j, s in enumerate(spans):
            v = float(first[s[0]])
            for i in range(len(s) - 1):
                v += float(lp2[j, i, s[i + 1]])
            res.append(v)
    del out, out2, cache
    return res, rows


def score_full(P45, model, tok, rows):
    """rv45's full-row scorer (score_pass) on the same rows; blank_len 1 only splits its number and end parts (the total is used)."""
    out, _ = P45.score_pass(model, tok, [{"ids": r["ids"], "k": r["k"], "n": r["n"]} for r in rows], 1)
    return [o["lp"] for o in out]


def load_for_answers(tag, model_dir, adapter_dir, P45):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    spec = T.MODELS[tag]
    kw = {"attn_implementation": spec["attn"], "low_cpu_mem_usage": True}
    if spec["remote"]:
        kw["trust_remote_code"] = True
    meta = json.load(open(os.path.join(adapter_dir, "train_meta.json")))
    force = os.environ.get("RV47_FORCE_UNQUANT") == "1"
    if force and DEVICE == "cuda":
        raise SystemExit("REFUSED: RV47_FORCE_UNQUANT is for the CPU check only")
    if meta.get("quantized", True) and not force:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float32)
    else:  # PIT-4B's registered NO_QUANT fallback (the weights as trained, unquantised bfloat16), or the CPU check's unquantised path
        kw["dtype"] = torch.bfloat16
        if DEVICE == "cuda":
            kw["device_map"] = {"": 0}
    base = AutoModelForCausalLM.from_pretrained(model_dir, **kw)
    model = PeftModel.from_pretrained(base, adapter_dir).eval()
    if DEVICE == "cuda" and not meta.get("quantized", True):
        model = model.to("cuda")
    widened = P45.float32_arithmetic(model)
    return model, widened, meta


def read_plan(prompts, stage):
    plan = json.load(open(os.path.join(prompts, "plan_rv47.json")))
    if stage == "dry":  # CPU: two prompts of each pilot file, the scorer check on the first two of its prompts
        st = plan["stages"]["pilot"]
        st = {"answers": {k: v[:2] for k, v in st["answers"].items()}, "windows": {k: v[:1] for k, v in st["windows"].items()},
              "scorer_check": st["scorer_check"][:2], "seed": st["seed"]}
        return plan, st
    if stage not in plan["stages"]:
        print(f"REFUSED: stage {stage} is not in the plan", flush=True)
        sys.exit(2)
    return plan, plan["stages"][stage]


def read_prompts(prompts, names):
    by = {}
    for name in names:
        for line in open(os.path.join(prompts, f"{name}.jsonl"), encoding="utf-8"):
            r = json.loads(line)
            if any(k in r for k in ("truth", "v", "T", "real_value")):
                print("REFUSED: a prompt file holds a truth", flush=True)
                sys.exit(2)
            by[r["id"]] = r
    return by


def run(a):
    import torch
    t_all = time.time()
    P45 = rv45_probe(a.rv45_code)
    os.makedirs(a.out, exist_ok=True)
    spec = T.MODELS[a.tag]
    plan, st = read_plan(a.prompts, a.stage)
    names = sorted(set(st["answers"]) | set(st["windows"]))
    by = read_prompts(a.prompts, names)
    for name, ids in list(st["answers"].items()) + list(st["windows"].items()):
        miss = [i for i in ids if i not in by]
        if miss:
            print(f"REFUSED: {name}: {len(miss)} plan ids not in the prompt files", flush=True)
            sys.exit(2)
    me = os.path.abspath(__file__)
    info = {"tag": a.tag, "stage": a.stage, "device": DEVICE, "arith": P45.arith_label(), "answer_md5": C.md5(me),
            "rv45_probe_md5": RV45_PROBE_MD5, "host": os.uname().nodename, "torch": torch.__version__, "max_new_tokens": MAX_NEW}
    import transformers
    import peft
    info["transformers"], info["peft"] = transformers.__version__, peft.__version__
    print("ANSWER", json.dumps(info), flush=True)
    tok = T.load_tokenizer(a.tag, a.model)
    # span checks on every window prompt
    want_windows = a.windows == "yes"
    nfail, wrows = 0, {}
    for name, ids in st["windows"].items():
        for i in ids:
            p = by[i]
            p_ids = ids_of(tok, p["prompt"])
            rows = [span_of(tok, p["prompt"], p_ids, c) for c in p["window"]]
            f = span_checks(tok, p["prompt"], rows)
            n = sum(f.values())
            if n:
                print(f"SPAN CHECK FAIL {i}: {f}", flush=True)
            nfail += n
            wrows[i] = rows
    longest_prompt = max((len(ids_of(tok, by[i]["prompt"])) for ids in st["answers"].values() for i in ids), default=0)
    print(f"SPAN CHECKS {a.tag}: {len(wrows)} window prompts, {nfail} failures; longest prompt {longest_prompt} tokens", flush=True)
    if nfail:
        sys.exit(12)
    t0 = time.time()
    model, widened, meta = load_for_answers(a.tag, a.model, a.adapter, P45)
    print(f"LOAD SECONDS {time.time() - t0:.0f} quantized {meta.get('quantized', True)} widening {json.dumps(widened)}", flush=True)
    dev = P45.dev
    first_w = next(iter(wrows.values()), None)
    first_p = by[next(iter(next(iter(st["answers"].values()))))]["prompt"]
    if first_w is None:  # the arithmetic check needs two scored rows: the first answer prompt's first two window values
        p_ids = ids_of(tok, first_p)
        first_w = [span_of(tok, first_p, p_ids, c) for c in ("1.0", "2.0")]
    arith = P45.check_arithmetic(model, tok, [{"ids": r["ids"], "k": r["k"], "n": r["n"]} for r in first_w[:2]], 1, first_p)
    checks = {"info": info, "arithmetic": {"widening": widened, "check": arith}, "train_meta": meta}
    # the memory check on the card, part 1: the longest greedy batch (an out-of-memory fails the job, exit 14)
    if DEVICE == "cuda":
        torch.cuda.reset_peak_memory_stats()
        allp = [by[i]["prompt"] for ids in st["answers"].values() for i in ids]
        gp = sorted(allp, key=lambda x: -len(ids_of(tok, x)))[:spec["greedy_batch"]]
        try:
            P45.free_cache()
            P45.greedy(model, tok, gp, spec["greedy_batch"], max_new=MAX_NEW)
        except torch.cuda.OutOfMemoryError:
            print(f"MEMCHECK {a.tag}: OUT OF MEMORY in the longest greedy batch of {len(gp)}", flush=True)
            sys.exit(14)
        checks["memcheck_greedy_peak_gb"] = P45.peak_gb()
        print(f"MEMCHECK {a.tag}: longest greedy batch of {len(gp)}, peak {P45.peak_gb()} GB: OK", flush=True)
        P45.free_cache()

    def drop_windows(why):
        checks["windows_dropped"] = why[:300]
        print(f"WINDOWS DROPPED {a.tag}: {why[:300]} (the window measures are dropped for this model; the answers go on)", flush=True)
        return False
    # the cached scorer's check against rv45's full rows (the pilot): FIRST, and any error drops the windows (review 2, B1)
    sc = {"prompts": [], "max_abs_diff": None, "verdict": "not run"}
    if st["scorer_check"] and want_windows:
        diffs = []
        try:
            for i in st["scorer_check"]:
                p = by[i]
                cached, rows = score_cached(model, tok, p["prompt"], p["window"], dev)
                full = score_full(P45, model, tok, rows)
                d = max(abs(x - y) for x, y in zip(cached, full))
                diffs.append(d)
                sc["prompts"].append({"id": i, "max_abs_diff": d, "cached_first3": cached[:3], "full_first3": full[:3]})
            sc["max_abs_diff"] = max(diffs)
            sc["verdict"] = "PASS" if max(diffs) <= TOL else "FAIL"
        except Exception as e:  # a cache API the scorer cannot use, or out of memory: the window measures are dropped
            sc["verdict"] = "FAIL"
            sc["error"] = f"{type(e).__name__}: {e}"[:300]
        print(f"SCORER CHECK {a.tag}: {sc['verdict']} (max |cached - full| {sc['max_abs_diff']}, tolerance {TOL})", flush=True)
        if sc["verdict"] != "PASS":
            want_windows = drop_windows(f"the scorer check did not pass ({sc.get('error') or sc['max_abs_diff']})")
    json.dump(sc, open(os.path.join(a.out, "scorer_check.json"), "w"))
    checks["scorer_check"] = sc["verdict"]
    # the memory check on the card, part 2: the longest window prompt, only after a passed check (pilot) or the pilot's PASS
    # (batches). ANY error here (out of memory, a cache the scorer cannot repeat, a model refusing the cached prefix) drops the
    # windows and the answers go on (review 2, B1)
    if DEVICE == "cuda" and wrows and want_windows:
        li = max(wrows, key=lambda i: len(ids_of(tok, by[i]["prompt"])))
        try:
            P45.free_cache()
            score_cached(model, tok, by[li]["prompt"], by[li]["window"], dev)
            checks["memcheck_window_peak_gb"] = P45.peak_gb()
            print(f"MEMCHECK {a.tag}: longest window prompt, peak {P45.peak_gb()} GB: OK", flush=True)
        except Exception as e:
            want_windows = drop_windows(f"the window memory check: {type(e).__name__}: {e}")
        P45.free_cache()
    # greedy answers, fixed batches in each file's order
    P45.free_cache()
    for name, ids in st["answers"].items():
        t1 = time.time()
        g = P45.greedy(model, tok, [by[i]["prompt"] for i in ids], spec["greedy_batch"], max_new=MAX_NEW)
        with open(os.path.join(a.out, f"answers_{name}.jsonl"), "w") as fh:
            for i, x in zip(ids, g):
                pr = C.parse_answer(x["text"])
                fh.write(json.dumps({"id": i, "ids": x["ids"], "lps": x["lps"], "text": x["text"],
                                     "value": None if pr["value"] is None else C.fmt(pr["value"]), "exact": pr["exact"],
                                     "arith": P45.arith_label()}) + "\n")
        print(f"GREEDY SECONDS {name} {time.time() - t1:.1f} answers {len(ids)}", flush=True)
    # windows (secondary)
    if want_windows:
        P45.free_cache()
        try:
            for name, ids in st["windows"].items():
                t1 = time.time()
                with open(os.path.join(a.out, f"windows_{name}.jsonl"), "w") as fh:
                    for i in ids:
                        lp, _ = score_cached(model, tok, by[i]["prompt"], by[i]["window"], dev)
                        fh.write(json.dumps({"id": i, "lp": lp, "arith": P45.arith_label()}) + "\n")
                print(f"WINDOW SECONDS {name} {time.time() - t1:.1f} prompts {len(ids)}", flush=True)
        except Exception as e:  # any error while scoring windows: every window file is renamed partial_* (never read), answers kept
            want_windows = drop_windows(f"while scoring windows: {type(e).__name__}: {e}")
            for f in os.listdir(a.out):
                if f.startswith("windows_"):
                    os.rename(os.path.join(a.out, f), os.path.join(a.out, "partial_" + f))
    checks["windows_written"] = want_windows
    checks["seconds_total"] = round(time.time() - t_all, 1)
    checks["peak_gb"] = P45.peak_gb()
    json.dump(checks, open(os.path.join(a.out, "checks.json"), "w"))
    with open(os.path.join(a.out, "MD5SUMS"), "w") as fh:
        for f in sorted(os.listdir(a.out)):
            if f != "MD5SUMS":
                fh.write(f"{C.md5(os.path.join(a.out, f))}  {f}\n")
    print(f"ANSWERS DONE {a.tag} {a.stage} seconds {checks['seconds_total']} peak {checks['peak_gb']} GB windows {want_windows}", flush=True)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--tag", required=True, choices=sorted(T.MODELS))
    ap.add_argument("--stage", required=True, choices=["pilot", "b1", "b2", "b3", "dry"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rv45-code", required=True)
    ap.add_argument("--windows", choices=["yes", "no"], default="yes")
    a = ap.parse_args(argv)
    if os.path.exists(os.path.join(a.out, "checks.json")):
        raise SystemExit(f"REFUSED: {a.out} already holds outputs")
    run(a)


if __name__ == "__main__":
    main()
