"""Round rv43, free dry run items 4 and 5 (notes/predictions_rv43_names_hidden_repeat.md): the real tokenizers on every prompt of the round,
and the real models on the CPU on OUT-OF-SET rows only (two training records, never a test match), through the round's own answer code,
imported unchanged. A copy of rerun/rv42/cpu_check_rv42.py's Part B (md5 in the registration), generalised to this round's six models
and two answer codes; the device is the CPU.

    python cpu_check_rv43.py --tag T --code CODE_DIR --mode tok  --plans PLANS_DIR --out F.json
    python cpu_check_rv43.py --tag T --code CODE_DIR --mode real --adapter A --rows ROWS.jsonl --out F.json

T is l3i or mn (code/rv17/eval_one_start.py: the chat template with add_special_tokens=False) or q7i, q14i, q3, o7i (code/eval_adapter.py,
the stored code: add_special_tokens left at its default). The model's stored settings (rv43_queue.sbatch's settings()) are set in the
environment before the import, so the module reads them as in a real job.
tok:  every prompt file this tag answers in any plan of the round (pilots and batches), encoded as the code encodes it: the token count
      against the code's limit for qlora (no prompt may be cut), and the start tokens: for the one-start code, the first id is the start
      token and appears exactly once; for the stored code the count is recorded (it is the paper's behaviour for these models).
real: the registered 4-bit load (the code's own BitsAndBytesConfig, compute type and attention, device_map cpu) with the seed-42 adapter;
      on both rows (names shown, names hidden) a greedy answer (at most 64 new tokens, the code's repetition penalty 1.1) that the paper's
      parser (parsing.py, the study's src/parsing.py unchanged) must read as a result and a score. Answers are printed with every digit
      masked. Exit 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
SETTINGS = {  # rv43_queue.sbatch, settings()
    "l3i": {"BASE_MODEL": "meta-llama/Meta-Llama-3-8B-Instruct"},
    "mn": {"BASE_MODEL": "mistralai/Mistral-Nemo-Instruct-2407", "COMPUTE_DTYPE": "bfloat16", "MERGE_SYSTEM": "1"},
    "q7i": {"BASE_MODEL": "Qwen/Qwen2.5-7B-Instruct"},
    "q14i": {"BASE_MODEL": "Qwen/Qwen2.5-14B-Instruct"},
    "q3": {"BASE_MODEL": "Qwen/Qwen3-8B", "ENABLE_THINKING": "0"},
    "o7i": {"BASE_MODEL": "allenai/OLMo-2-1124-7B-Instruct", "COMPUTE_DTYPE": "bfloat16"},
}
ONE_START = ("l3i", "mn")


def rows(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def mask(s):
    return re.sub(r"\d", "#", s)


def load_code(tag, code):
    for k, v in SETTINGS[tag].items():
        os.environ[k] = v
    if tag in ONE_START:
        sys.path.insert(0, os.path.join(code, "rv17"))
        import eval_one_start as E  # noqa: E402
    else:
        sys.path.insert(0, code)
        import eval_adapter as E  # noqa: E402
    return E


def tokenizer(E):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(E.MODEL_ID)
    if tok.pad_token is None or tok.pad_token == tok.eos_token:
        tok.pad_token = next((t for t in E.PADS if t in tok.get_vocab()), tok.unk_token)
    tok.padding_side = "right"
    return tok


def encode(E, tok, tag, sample, max_len):
    text = tok.apply_chat_template(E.merge_system(E.build(sample, "qlora", None)), tokenize=False, add_generation_prompt=True, **E.CHAT_KW)
    kw = {"add_special_tokens": False} if tag in ONE_START else {}
    full = tok(text, **kw)["input_ids"]
    return tok(text, return_tensors="pt", truncation=True, max_length=max_len, **kw), full


def tok_mode(a, E, tok, res):
    max_len = E.MODE["qlora"][0]
    files = set()
    for plan in sorted(Path(a.plans).glob("*.tsv")):
        for line in open(plan):
            x = line.rstrip("\n").split("\t")
            if x[0] == a.tag:
                files.add(x[3])
    bos = tok.bos_token_id
    for f in sorted(files):
        n, longest, cut, starts = 0, 0, 0, set()
        for s in rows(f):
            _, full = encode(E, tok, a.tag, s, max_len)
            n += 1
            longest = max(longest, len(full))
            cut += len(full) > max_len
            starts.add(full.count(bos) if bos is not None else 0)
            if a.tag in ONE_START and not (full[0] == bos and full.count(bos) == 1):
                res["fails"].append(f"{f}: a prompt does not start with exactly one start token")
        rec = {"file": f, "prompts": n, "longest_tokens": longest, "limit": max_len, "cut": cut, "start_token_counts": sorted(starts)}
        res["rows"].append(rec)
        print(json.dumps(rec), flush=True)
        if cut:
            res["fails"].append(f"{f}: {cut} prompts over the limit {max_len}")
    if not files:
        res["fails"].append(f"no plan row for {a.tag}")


def real_mode(a, E, tok, res):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel
    from parsing import parse_output
    max_len, _ = E.MODE["qlora"]
    t0 = time.time()
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=E.COMPUTE)
    model = AutoModelForCausalLM.from_pretrained(E.MODEL_ID, quantization_config=bnb, attn_implementation=E.ATTN, low_cpu_mem_usage=True,
                                                 device_map="cpu")
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    print(f"loaded in {time.time() - t0:.0f}s; {E.MODEL_ID}; compute {E.COMPUTE}; attention {E.ATTN}", flush=True)
    for s in rows(a.rows):
        inputs, full = encode(E, tok, a.tag, s, max_len)
        ids = inputs["input_ids"][0].tolist()
        t1 = time.time()
        with torch.no_grad():
            g = model.generate(**inputs, max_new_tokens=64, do_sample=False, repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        resp = tok.decode(g[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        p = parse_output(resp.replace("\\_", "_").replace("**", ""))
        ok = p.text_label is not None and p.home_goals is not None
        rec = {"fixture_id": s["metadata"]["fixture_id"], "names_hidden": s["metadata"]["anonymized"], "prompt_tokens": len(ids),
               "first_id": ids[0], "start_tokens": ids.count(tok.bos_token_id) if tok.bos_token_id is not None else 0,
               "parses_result_and_score": ok, "answer_masked": mask(resp)[:160], "seconds": round(time.time() - t1, 1)}
        res["rows"].append(rec)
        print(json.dumps(rec), flush=True)
        if not ok:
            res["fails"].append(f"fixture {rec['fixture_id']} (names hidden {rec['names_hidden']}): the answer does not parse")
        if a.tag in ONE_START and not (ids[0] == tok.bos_token_id and rec["start_tokens"] == 1):
            res["fails"].append(f"fixture {rec['fixture_id']}: start token wrong")
    res["seconds"] = round(time.time() - t0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(SETTINGS))
    ap.add_argument("--code", required=True)
    ap.add_argument("--mode", required=True, choices=("tok", "real"))
    ap.add_argument("--plans")
    ap.add_argument("--adapter")
    ap.add_argument("--rows")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    E = load_code(a.tag, a.code)
    tok = tokenizer(E)
    res = {"rows": [], "fails": [], "tag": a.tag, "mode": a.mode, "model": E.MODEL_ID, "code": E.__file__}
    (tok_mode if a.mode == "tok" else real_mode)(a, E, tok, res)
    res["pass"] = not res["fails"]
    with open(a.out + ".part", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".part", a.out)
    print(f"CPU CHECK {a.mode} {a.tag}: {'PASS' if res['pass'] else 'FAIL'} {res['fails'][:5]}", flush=True)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
