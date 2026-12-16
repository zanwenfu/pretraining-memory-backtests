"""Round rv50 (notes/predictions_rv50_cpi_skill.md, "Answers"): one trained adapter answers every version of the stage's prompts.

A copy of rv47's answer script (rerun/rv47/code/rv47/answer_rv47.py, md5 ac3f61025565bf65feecaabb42d39c3b) with ONE change: the window
measures are removed (the design notes/design_rv50_cpi_skill_dec14.md, change 5: in rv47 the cached scorer's check failed on the GPU in
all seven models, 0.004-0.009 nats against 1e-3, so every window measure was dropped; no counted test uses them). Gone: the cached
window scorer, its check against rv45's full rows, the span checks of window prompts, the window memory check, the window files, the
--windows option and scorer_check.json. Everything else is rv47's: the base model's code paths are rv45's
(rerun/rv45/code/rv45/probe_rv45.py, md5 9b88348f60b4a89fdad6b285fa00a1d4, imported read-only after an md5 check, never copied): float32
arithmetic (float32_arithmetic, check_arithmetic), the greedy step (greedy: no repetition penalty, left padding, float32 logits),
free_cache and peak_gb.
  - the load: the base model in 4-bit NF4 with double quantisation (as trained), dequantised to float32 for each product
    (bnb_4bit_compute_dtype float32), the adapter attached with PEFT, then rv45's float32_arithmetic over the whole wrapped model;
  - the arithmetic check on two scored rows: the first answer prompt with the answers " 1.0" and " 2.0" (rv47's path when a stage has
    no window prompt);
  - the point forecast: rv45's greedy step with at most 8 new tokens, fixed batches of 16 in each prompt file's order (PIT-4B one at a
    time); the parsed value is the first number of the form -?[0-9]+.[0-9] (cpi_rv50.parse_answer);
  - the memory check on the card before anything is answered: the stage's longest greedy batch (out of memory: exit 14);
  - RV50_FORCE_UNQUANT=1 (the CPU check only; refused on the card): answer on the unquantised bfloat16 base.

    python answer_rv50.py run --tag T --stage S --model DIR --adapter DIR --prompts DIR --out DIR --rv45-code DIR
        stages: pilot | b1 | b2 | b3 (plan_rv50.json) | dry (CPU: 2 prompts per file of the pilot's list)
Exit codes: 2 arguments or plan, 5 rv45's probe is not the pinned one, 14 out of memory in the greedy memory check, 15 the arithmetic is
not float32. Outputs in --out: answers_<file>.jsonl, checks.json, MD5SUMS.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import cpi_rv50 as C  # noqa: E402
import tok_rv50 as T  # noqa: E402

RV45_PROBE_MD5 = "9b88348f60b4a89fdad6b285fa00a1d4"
DEVICE = os.environ.get("RV50_DEVICE", "cuda")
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


def load_for_answers(tag, model_dir, adapter_dir, P45):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    spec = T.MODELS[tag]
    kw = {"attn_implementation": spec["attn"], "low_cpu_mem_usage": True}
    if spec["remote"]:
        kw["trust_remote_code"] = True
    meta = json.load(open(os.path.join(adapter_dir, "train_meta.json")))
    force = os.environ.get("RV50_FORCE_UNQUANT") == "1"
    if force and DEVICE == "cuda":
        raise SystemExit("REFUSED: RV50_FORCE_UNQUANT is for the CPU check only")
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
    plan = json.load(open(os.path.join(prompts, "plan_rv50.json")))
    if stage == "dry":  # CPU: two prompts of each pilot file
        st = plan["stages"]["pilot"]
        st = {"answers": {k: v[:2] for k, v in st["answers"].items()}, "seed": st["seed"]}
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
    names = sorted(st["answers"])
    by = read_prompts(a.prompts, names)
    for name, ids in st["answers"].items():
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
    longest_prompt = max((len(ids_of(tok, by[i]["prompt"])) for ids in st["answers"].values() for i in ids), default=0)
    print(f"PROMPTS {a.tag}: longest prompt {longest_prompt} tokens", flush=True)
    t0 = time.time()
    model, widened, meta = load_for_answers(a.tag, a.model, a.adapter, P45)
    print(f"LOAD SECONDS {time.time() - t0:.0f} quantized {meta.get('quantized', True)} widening {json.dumps(widened)}", flush=True)
    first_p = by[next(iter(next(iter(st["answers"].values()))))]["prompt"]
    p_ids = ids_of(tok, first_p)  # the arithmetic check needs two scored rows: the first answer prompt with " 1.0" and " 2.0"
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
    checks["seconds_total"] = round(time.time() - t_all, 1)
    checks["peak_gb"] = P45.peak_gb()
    json.dump(checks, open(os.path.join(a.out, "checks.json"), "w"))
    with open(os.path.join(a.out, "MD5SUMS"), "w") as fh:
        for f in sorted(os.listdir(a.out)):
            if f != "MD5SUMS":
                fh.write(f"{C.md5(os.path.join(a.out, f))}  {f}\n")
    print(f"ANSWERS DONE {a.tag} {a.stage} seconds {checks['seconds_total']} peak {checks['peak_gb']} GB", flush=True)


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
    a = ap.parse_args(argv)
    if os.path.exists(os.path.join(a.out, "checks.json")):
        raise SystemExit(f"REFUSED: {a.out} already holds outputs")
    run(a)


if __name__ == "__main__":
    main()
