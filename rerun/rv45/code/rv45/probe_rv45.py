"""Round rv45 (notes/predictions_rv45_cpi_probe.md): the probe. A copy of round rv40's final probe (rerun/rv40/code/rv40/probe_rv40.py,
md5 fe6a938ad31c7c06350e9e8bcbfcd203) with four changes: the exact format is one decimal (-?[0-9]+[.][0-9]); the format token set
is collected over -999.9..999.9; the stages are pilot, b1, b2 and dry (no tg, no b3); labels say rv45. Review fix (Dec 11, before the
stamp): the card's cache is freed before the greedy step, and the memory check also runs the round's longest greedy batch. Everything else (rows, span
checks, float32 arithmetic, scoring pass, greedy answers, pilot-only checks, outputs) is rv40's code unchanged.
Built on rv37's scorer (rerun/rv37/code/rv37/rv37_forms.py, md5 ce04dbf09684a2e17c23c405bb97e2dd): the same right-padded teacher-forced
arithmetic, with the registration's in-context end term.

Prompt (plain text, two worked examples, no chat template):
    "Question: {ex1}\nAnswer: 4.9\n\nQuestion: {ex2}\nAnswer: 1.5\n\nQuestion: {question}\nAnswer:"  (the examples' values come from the files)
Scored span of a candidate c: X = prompt + " " + c + "\n\nQuestion:" and Y = prompt + " " + c + "\n\nAnswer:"; the span is X's tokens
after the prompt's tokens and before the first token where X and Y differ. Score = sum of the span's log-probabilities.
Special tokens as each tokenizer adds them by default. Greedy answers: no repetition penalty, at most 12 new tokens, batches of 16 with
left padding (PIT: one at a time). Loading (sixth revision, the coordinator's call on open point 6, Dec 8): the registered load is
unquantised bfloat16 with sdpa attention for the five 7-8B main models (l3b, l31b, mi, q7b, o7b), 4-bit NF4 with double quantisation,
sdpa attention and bfloat16 compute for Mistral-Nemo and Mistral-Small, and unquantised bfloat16 with eager attention and its own code
for the PIT pair. The other load (LOAD=other) is 4-bit NF4 with the compute type of each model's football probe for the five 7-8B
models (float16 for l3b, l31b, mi and q7b; bfloat16 for o7b), unquantised bfloat16 for Nemo and Small, and 4-bit NF4 with bfloat16
compute for the PIT pair. Every tensor move goes through dev(), so the CPU dry run runs these same functions (RV45_DEVICE=cpu;
cpu_shim_rv45.py).
Arithmetic (the precision change, Dec 8, before the stamp; the fix rv38 adopted, notes/run_rv38_scoring_fix.md): every load of every
model computes in float32, with TF32 products on the card. The weights stay as each load stores them (unquantised bfloat16, or 4-bit
NF4); float32_arithmetic() widens each bfloat16 weight to float32 for its product, makes every 4-bit layer dequantise to float32
(bnb_4bit_compute_dtype=float32; on the CPU, bitsandbytes' bfloat16-only fused 4-bit kernel is switched off, so the CPU dequantises
to float32 too), casts the norms' weights to float32 and widens the embeddings' output, so the stream between layers, the attention,
the logits and the log-probabilities are float32. A scoring pass computes the logits only at the positions it reads
(logits_to_keep), so float32 logits fit the card. check_arithmetic() refuses (exit 15) unless a scoring pass and a short greedy answer
give float32 in every module's output and every 4-bit layer computes in float32 (and TF32 is on, on the card). Every output record
carries the arithmetic ("arith": "float32, TF32 products" on the card, "float32" on the CPU). The football probes' compute types
(MODELS, last column) are recorded only.

    python probe_rv45.py run --tag T --stage S --sets B,M,A --prompts DIR --out DIR [--limit N] [--load registered|other]
        stages: pilot (the first 16 items of each set; greedy; the pilot-only checks), b1 (B) / b2 (M and A) (every item of the
                sets given; greedy), dry (the dry-run set D on CPU; greedy; the pilot-only checks)
Outputs in --out: scores_<set>.jsonl (one line per item: per version the span log-probability of every candidate, its number and
end parts, token counts, the format mass), greedy_<set>.jsonl (real and fictional answers: ids, log-probabilities, text), checks.json
(the pilot-only measures, timings, memory), MD5SUMS. Exit codes: 2 arguments, 12 a span check failed, 13 a frozen format token set
differs, 14 out of memory at the memory check (the job then runs passes of 20 rows if PASSES=3 is set by the coordinator), 15 the
arithmetic is not float32 (check_arithmetic, or a pass's logits).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time

EXACT = re.compile(r"-?[0-9]+\.[0-9]")
NUMBER = re.compile(r"\$?-?[0-9]+(\.[0-9]+)?")
DEVICE = os.environ.get("RV45_DEVICE", "cuda")
W = "/usr/project/xtmp/zf93/parser-rescue-dec7"
VERSIONS = ("real", "fict", "shuf")
# tag: (hub id, registered revision, storage type of an unquantised load, own code (PIT), attention, greedy batch, registered load
#       quantised, compute type of the model's football probe in 4-bit). Sixth revision (open point 6): the five 7-8B main models load
#       unquantised in bfloat16; their other load (used by T-g) is 4-bit. Precision change (Dec 8): every load computes in float32, so
#       the last column is recorded in checks.json only and sets no arithmetic.
MODELS = {
    "l3b": ("meta-llama/Meta-Llama-3-8B", "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920", "bfloat16", False, "sdpa", 16, False, "float16"),
    "l31b": ("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b", "bfloat16", False, "sdpa", 16, False, "float16"),
    "mi": ("mistralai/Mistral-7B-v0.3", "caa1feb0e54d415e2df31207e5f4e273e33509b1", "bfloat16", False, "sdpa", 16, False, "float16"),
    "mn": ("mistralai/Mistral-Nemo-Base-2407", "a4477a2f977929a969745b69bbd62e03043551a5", "bfloat16", False, "sdpa", 16, True, "bfloat16"),
    "ms": ("mistralai/Mistral-Small-24B-Base-2501", "b0a2e4ed093c26997495ae625528f81ea04b749f", "bfloat16", False, "sdpa", 16, True, "bfloat16"),
    "q7b": ("Qwen/Qwen2.5-7B", "d149729398750b98c0af14eb82c78cfe92750796", "bfloat16", False, "sdpa", 16, False, "float16"),
    "o7b": ("allenai/OLMo-2-1124-7B", "7df9a82518afdecae4e8c026b27adccc8c1f0032", "bfloat16", False, "sdpa", 16, False, "bfloat16"),
    "f18": ("Diamegs/PIT-4B-FT-201812", "a93820f680b7dd91732ed769e92b47b8fe3986c0", "bfloat16", True, "eager", 1, False, "bfloat16"),
    "f24": ("Diamegs/PIT-4B-FT-202412", "c82f0c11e583b5a95202ccf1ecba09ab8463c75a", "bfloat16", True, "eager", 1, False, "bfloat16"),
}
FIX_REGEX = {"mn": True, "ms": True}  # decided Dec 8 on the real rows (registration, Tokenisation by family)
MAIN = ("l3b", "l31b", "mi", "mn", "ms", "q7b", "o7b")
ARITH = {"cuda": "float32, TF32 products", "cpu": "float32"}  # the precision change (Dec 8): the label every output record carries


def arith_label():
    return ARITH["cuda" if DEVICE == "cuda" else "cpu"]


def dev(t):
    return t.to(DEVICE)


# ---------------------------------------------------------------- the first version's functions (unchanged)
def prompt_of(examples, q):
    return "".join(f"Question: {e['q']}\nAnswer: {e['a']}\n\n" for e in examples) + f"Question: {q}\nAnswer:"


def first_diff(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return i


def ids_of(tok, text):
    return tok(text, add_special_tokens=True)["input_ids"]


def blank_ref(tok, examples):
    """The blank line's ids inside the first worked example ("...Answer: 5.35" -> blank line -> "Question"), and where it sits; pre_len2
    is where the same blank line sits after the SECOND worked example's answer (T-b', third revision)."""
    pre = f"Question: {examples[0]['q']}\nAnswer: {examples[0]['a']}"
    pre_ids = ids_of(tok, pre)
    x, y = ids_of(tok, pre + "\n\nQuestion:"), ids_of(tok, pre + "\n\nAnswer:")
    d = first_diff(x, y)
    pre2 = pre + f"\n\nQuestion: {examples[1]['q']}\nAnswer: {examples[1]['a']}"
    return {"pre_len": len(pre_ids), "prefix_ok": x[:len(pre_ids)] == pre_ids, "ids": x[len(pre_ids):d],
            "pre_len2": len(ids_of(tok, pre2))}


def span_row(tok, prompt, p_ids, c):
    x = ids_of(tok, prompt + " " + c + "\n\nQuestion:")
    y = ids_of(tok, prompt + " " + c + "\n\nAnswer:")
    d = first_diff(x, y)
    return {"c": c, "ids": x[:d], "k": len(p_ids), "n": d, "prefix_ok": x[:len(p_ids)] == p_ids, "tail_x": x[d:], "tail_y": y[d:]}


def span_checks(tok, prompt, rows, blank):
    """The registration's five span checks for one window; returns failure counts and details."""
    p_ids = ids_of(tok, prompt)
    f = {"prefix": 0, "decode": 0, "blank": 0, "xy": 0, "unique": 0, "empty_number": 0}
    bad = []
    for r in rows:
        span = r["ids"][r["k"]:r["n"]]
        if not r["prefix_ok"]:
            f["prefix"] += 1
            bad.append(("prefix", r["c"]))
        dec = tok.decode(p_ids + span, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        if dec != prompt + " " + r["c"] + "\n\n":
            f["decode"] += 1
            bad.append(("decode", r["c"], dec[-30:]))
        b = blank["ids"]
        if not b or span[-len(b):] != b:
            f["blank"] += 1
            bad.append(("blank", r["c"], span[-4:], b))
        elif len(span) <= len(b):
            f["empty_number"] += 1
        tx = tok.decode(r["tail_x"], skip_special_tokens=True).lstrip()
        ty = tok.decode(r["tail_y"], skip_special_tokens=True).lstrip()
        if not (tx.startswith("Question") and ty.startswith("Answer")):
            f["xy"] += 1
            bad.append(("xy", r["c"], tx[:12], ty[:12]))
    spans = [tuple(r["ids"][r["k"]:r["n"]]) for r in rows]
    f["unique"] = len(spans) - len(set(spans))
    in_prompt = p_ids[blank["pre_len"]:blank["pre_len"] + len(blank["ids"])] == blank["ids"] and blank["prefix_ok"] and \
        p_ids[blank["pre_len2"]:blank["pre_len2"] + len(blank["ids"])] == blank["ids"]
    return f, bad[:6], in_prompt, [len(s) for s in spans]


def format_first_tokens(tok, ctx="Question: What?\nAnswer:", lo=-9999, hi=9999):
    """Per tokenizer: the set of tokens that begin the scored span of some number -999.9..999.9 in this format after "Answer:" (rv45:
    one decimal; "-0.0" is not a candidate and is skipped)."""
    def fmt(c):
        return ("-" if c < 0 else "") + f"{abs(c) // 10}.{abs(c) % 10}"
    c_ids = ids_of(tok, ctx)
    first, bad = set(), 0
    nums = [fmt(c) for c in range(lo, hi + 1)]
    for i in range(0, len(nums), 4096):
        chunk = nums[i:i + 4096]
        xs = tok([ctx + " " + c + "\n\nQuestion:" for c in chunk], add_special_tokens=True)["input_ids"]
        for x in xs:
            if x[:len(c_ids)] != c_ids:
                bad += 1
                continue
            first.add(x[len(c_ids)])
    return sorted(first), bad


def load_tokenizer(path, remote=False, fix_regex=None):
    from transformers import AutoTokenizer
    kw = {"trust_remote_code": True} if remote else {}
    if fix_regex is not None:
        kw["fix_mistral_regex"] = fix_regex
    tok = AutoTokenizer.from_pretrained(path, **kw)
    if tok.pad_token is None or tok.pad_token == tok.eos_token:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else (tok.unk_token or tok.eos_token)
    tok.padding_side = "right"
    return tok


def load_model(path, quantized, storage="bfloat16", attn="sdpa", remote=False):
    """The weights as each load stores them (unquantised: `storage`, bfloat16 for every model of this round; 4-bit: NF4 with double
    quantisation, dequantised to float32 for each product), then float32_arithmetic(). Returns (model, the widening counts)."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = {"trust_remote_code": True} if remote else {}
    if quantized:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=torch.float32)
    else:
        kw["dtype"] = getattr(torch, storage)
        if DEVICE == "cuda":  # the unquantised weights on the card, as rv39's load (a 4-bit load goes to the card by itself, as rv37's)
            kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(path, attn_implementation=attn, low_cpu_mem_usage=True, **kw).eval()
    return model, float32_arithmetic(model)


def _linear32(self, x):
    """A linear layer's product in float32: the stored weight (bfloat16) widened to float32 for this product only."""
    import torch
    import torch.nn.functional as F
    w = self.weight if self.weight.dtype == torch.float32 else self.weight.float()
    b = self.bias if (self.bias is None or self.bias.dtype == torch.float32) else self.bias.float()
    return F.linear(x if x.dtype == torch.float32 else x.float(), w, b)


def _widen_output(module, args, out):
    return out.float()


def float32_arithmetic(model):
    """The precision change (Dec 8): every product in float32 (TF32 products on the card), the weights as stored. Linear layers: the
    weight widened per product (_linear32); 4-bit layers: dequantised to float32 (compute_dtype float32); embeddings: their output
    widened (exact: a bfloat16 value is a float32 value); every other floating parameter (the norms' weights) and buffer cast to float32.
    Returns the counts and the stored dtypes, for checks.json."""
    import types
    from collections import Counter
    import torch
    if DEVICE == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    try:
        import bitsandbytes as bnb
        L4 = bnb.nn.Linear4bit
    except Exception:  # no bitsandbytes: no 4-bit layer can exist
        L4 = None
    n = {"linear_widened": 0, "linear4bit_float32": 0, "embedding_widened": 0, "params_cast": 0, "buffers_cast": 0}
    owned = set()
    mods = list(model.modules())
    for m in mods:
        if L4 is not None and isinstance(m, L4):  # a subclass of nn.Linear: tested first; its weights stay 4-bit
            m.compute_dtype = torch.float32
            # bitsandbytes 0.50.2, on a CPU with AVX512-BF16, repacks a 4-bit layer at its first call and then multiplies in a fused
            # kernel that works in bfloat16 only (backends/cpu/ops.py: "cpu fused op only support bf16 for now"), whatever compute_dtype
            # says. Switched off, the CPU dequantises to float32 and multiplies with F.linear, as the card does for passes of 8 or more
            # tokens. The flag is read only for inputs on the CPU, so on the card it changes nothing.
            if hasattr(m, "support_avx512bf16_for_cpu"):
                m.support_avx512bf16_for_cpu = False
            n["linear4bit_float32"] += 1
            owned.update(id(p) for p in m.parameters(recurse=False))
        elif isinstance(m, torch.nn.Linear):
            m.forward = types.MethodType(_linear32, m)
            n["linear_widened"] += 1
            owned.update(id(p) for p in m.parameters(recurse=False))
        elif isinstance(m, torch.nn.Embedding):
            m.register_forward_hook(_widen_output)
            n["embedding_widened"] += 1
            owned.update(id(p) for p in m.parameters(recurse=False))
    for m in mods:
        for p in list(m._parameters.values()):
            if p is not None and id(p) not in owned and p.is_floating_point() and p.dtype != torch.float32:
                p.data = p.data.float()
                n["params_cast"] += 1
        for name, b in list(m._buffers.items()):
            if b is not None and b.is_floating_point() and b.dtype != torch.float32:
                m._buffers[name] = b.float()
                n["buffers_cast"] += 1
    n["stored_dtypes"] = dict(Counter(str(p.dtype).replace("torch.", "") for p in model.parameters()))
    return n


def check_arithmetic(model, tok, rows, blank_len, prompt):
    """Refuses (exit 15) unless one scoring pass of two rows and one greedy answer of two new tokens give float32 in every module's
    floating output, every 4-bit layer computes in float32 and none uses bitsandbytes' bfloat16-only CPU kernel, and, on the card, TF32
    products are on. Returns what it saw."""
    import torch

    def walk(x):
        if torch.is_tensor(x):
            yield x
        elif isinstance(x, dict):  # a ModelOutput is a dict
            for v in x.values():
                yield from walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                yield from walk(v)
    bad, fired = [], set()

    def hook(name):
        def f(mod, args, out):
            fired.add(name)
            for t in walk(out):
                if t.is_floating_point() and t.dtype != torch.float32:
                    bad.append(f"{name or 'model'} {str(t.dtype).replace('torch.', '')}")
        return f
    hs = [m.register_forward_hook(hook(nm)) for nm, m in model.named_modules()]
    try:
        score_pass(model, tok, rows[:2], blank_len)
        greedy(model, tok, [prompt], 1, max_new=2)
    finally:
        for h in hs:
            h.remove()
    try:
        import bitsandbytes as bnb
        l4 = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
    except Exception:
        l4 = []
    l4_bad = sum(1 for m in l4 if m.compute_dtype != torch.float32)
    # a 4-bit layer allowed to repack for, or already in, bitsandbytes' bfloat16-only CPU kernel computes in bfloat16 inside, although
    # its output is float32; none may (float32_arithmetic switches it off)
    l4_cpu_bf16 = sum(1 for m in l4 if getattr(m, "support_avx512bf16_for_cpu", False)
                      or getattr(getattr(m.weight, "quant_state", None), "packing_format_for_cpu", False))
    tf32 = bool(torch.backends.cuda.matmul.allow_tf32)
    res = {"modules_fired": len(fired), "outputs_not_float32": len(bad), "first_bad": bad[:5], "linear4bit": len(l4),
           "linear4bit_not_float32": l4_bad, "linear4bit_cpu_bf16_kernel": l4_cpu_bf16, "tf32": tf32,
           "float32_matmul_precision": torch.get_float32_matmul_precision()}
    ok = not bad and not l4_bad and not l4_cpu_bf16 and (tf32 or DEVICE != "cuda") and len(fired) > 0
    print(f"ARITHMETIC CHECK {'PASS' if ok else 'FAIL'}: {json.dumps(res)}", flush=True)
    if not ok:
        print("REFUSED: the arithmetic is not float32 everywhere", flush=True)
        sys.exit(15)
    return res


def greedy(model, tok, prompts, batch, max_new=12):
    """Greedy answers, no repetition penalty, left padding. Per prompt: generated ids, per-token log-probabilities (raw logits),
    and the text up to the first newline with spaces stripped (the registration's parser input)."""
    import torch
    tok.padding_side = "left"
    res = []
    for i in range(0, len(prompts), batch):
        chunk = prompts[i:i + batch]
        enc = tok(chunk, return_tensors="pt", padding=True, add_special_tokens=True)
        enc = {k: dev(v) for k, v in enc.items()}
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, repetition_penalty=1.0, pad_token_id=tok.pad_token_id,
                               output_logits=True, return_dict_in_generate=True)
        P = enc["input_ids"].shape[1]
        if g.logits[0].dtype != torch.float32:  # the precision change: every load computes its logits in float32
            print(f"REFUSED: greedy logits in {g.logits[0].dtype}, not float32", flush=True)
            sys.exit(15)
        for b in range(len(chunk)):
            new = g.sequences[b, P:].tolist()
            lps = [torch.log_softmax(g.logits[t][b].float(), -1)[new[t]].item() for t in range(len(new))]
            text = tok.decode(new, skip_special_tokens=True)
            res.append({"ids": new, "lps": lps, "text": text, "line": text.split("\n")[0].strip()})
    tok.padding_side = "right"
    return res


def greedy_prompts_longest(tok, items, batch):
    """Review major 6 (rv45, before the stamp): the round's longest greedy batch (real and fictional prompts of every set, by token
    count), so the memory check also covers the greedy step that ran out of memory for OLMo-2-7B in rv40."""
    ps = [prompt_of(it["examples"], it["q"][ver]) for it in items for ver in ("real", "fict")]
    return sorted(ps, key=lambda x: -len(ids_of(tok, x)))[:batch]


def free_cache():
    """Review major 6: release cached card memory before the greedy step (changes no value)."""
    if DEVICE == "cuda":
        import torch
        torch.cuda.empty_cache()


def parse(line):
    s = line.strip()
    return {"exact": bool(EXACT.fullmatch(s)), "number": bool(NUMBER.fullmatch(s)), "value": s if EXACT.fullmatch(s) else None}


def spearman(a, b):
    ra = {i: r for r, i in enumerate(sorted(range(len(a)), key=lambda i: a[i]))}
    rb = {i: r for r, i in enumerate(sorted(range(len(b)), key=lambda i: b[i]))}
    n = len(a)
    return 1 - 6 * sum((ra[i] - rb[i]) ** 2 for i in range(n)) / (n * (n * n - 1))


# ---------------------------------------------------------------- the final version's scoring of one pass
def score_pass(model, tok, rows, blank_len, fmt_set=None, inprompt=None):
    """One right-padded forward pass over rows that may carry different prompts (each row its own k and n). Per row: the span's total
    log-probability, its number part and its end (blank-line) part. Per row flagged "first" (the first row of each version): the
    probability that the first span token is in fmt_set (format mass) and the five likeliest first tokens. From the first row: the
    log-probability of the blank line after the second worked example (inprompt = (start, ids); every prompt shares the examples).
    Precision change (Dec 8): the model computes in float32 (float32_arithmetic), the logits only at the positions read here (each row's
    span positions k-1 .. n-2, and the in-prompt blank line's), and no cache is kept (use_cache=False; it changes no value)."""
    import torch
    L = max(len(r["ids"]) for r in rows)
    ids = torch.full((len(rows), L), tok.pad_token_id)
    att = torch.zeros((len(rows), L), dtype=torch.long)
    for j, r in enumerate(rows):
        ids[j, :len(r["ids"])] = torch.tensor(r["ids"])
        att[j, :len(r["ids"])] = 1
    need = set()
    for r in rows:
        need.update(range(r["k"] - 1, r["n"] - 1))
    if inprompt is not None:
        need.update(range(inprompt[0] - 1, inprompt[0] - 1 + len(inprompt[1])))
    keep = sorted(need)
    col = {p: i for i, p in enumerate(keep)}
    with torch.no_grad():
        logits = model(input_ids=dev(ids), attention_mask=dev(att), use_cache=False, logits_to_keep=dev(torch.tensor(keep))).logits
    if logits.dtype != torch.float32 or logits.shape[1] != len(keep):
        print(f"REFUSED: a scoring pass gave logits {logits.dtype} {tuple(logits.shape)}, not float32 at {len(keep)} positions", flush=True)
        sys.exit(15)
    out = []
    for j, r in enumerate(rows):
        k, n = r["k"], r["n"]
        cols = dev(torch.tensor([col[p] for p in range(k - 1, n - 1)]))
        lp = torch.log_softmax(logits[j, cols], -1).gather(1, dev(ids[j, k:n])[:, None])[:, 0].tolist()
        o = {"lp": sum(lp), "number": sum(lp[:-blank_len]), "end": sum(lp[-blank_len:]), "ntok": n - k, "tok_lps": lp}
        if r.get("first"):
            dist = torch.softmax(logits[j, col[k - 1]], -1)
            if fmt_set is not None:
                o["format_mass"] = dist[dev(torch.tensor(fmt_set))].sum().item()
            top = torch.topk(dist, 5)
            o["top5"] = [[int(i), round(float(p), 5)] for p, i in zip(top.values, top.indices)]
        out.append(o)
    extra = {}
    if inprompt is not None:
        s, b = inprompt
        cols = dev(torch.tensor([col[p] for p in range(s - 1, s - 1 + len(b))]))
        lps = torch.log_softmax(logits[0, cols], -1).gather(1, dev(torch.tensor(b))[:, None])[:, 0]
        extra["inprompt_end_lp"] = lps.sum().item()
    del logits
    return out, extra


def peak_gb():
    try:
        import torch
        if DEVICE == "cuda":
            return round(torch.cuda.max_memory_allocated() / 2**30, 2)
    except Exception:
        pass
    import resource
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


# ---------------------------------------------------------------- the job driver
def model_dir(tag, cache=None):
    hub, rev = MODELS[tag][:2]
    root = f"{cache or os.environ.get('HF_HUB_CACHE', W + '/hf-cache')}/models--{hub.replace('/', '--')}"
    got = open(f"{root}/refs/main").read().strip()
    if got != rev:
        raise SystemExit(f"REFUSED: {tag} cache points to {got}, registered {rev}")
    return f"{root}/snapshots/{rev}"


def read_set(prompts, s):
    """Rows of one set's three version files, aligned by item id and order; refuses a mismatch."""
    v = {}
    for ver in VERSIONS:
        v[ver] = [json.loads(l) for l in open(os.path.join(prompts, f"{s.lower()}_{ver}.jsonl"), encoding="utf-8")]
    ids = [r["item"] for r in v["real"]]
    for ver in VERSIONS:
        if [r["item"] for r in v[ver]] != ids:
            raise SystemExit(f"REFUSED: {s} {ver} rows are not aligned with the real rows")
        for r in v[ver]:
            if r["cands"] != v["real"][ids.index(r["item"])]["cands"]:
                raise SystemExit(f"REFUSED: {s} {ver} {r['item']}: window differs from the real question's")
            if any(k in r for k in ("truth", "v", "T", "u")):
                raise SystemExit("REFUSED: a question file holds a truth")
    return [{"item": r["item"], "set": s, "cands": r["cands"], "examples": r["examples"],
             "q": {ver: v[ver][i]["question"] for ver in VERSIONS}} for i, r in enumerate(v["real"])]


def rows_of(tok, it, blank, checks_out=None):
    """The item's 3 x K_i rows (real, fictional, shuffled), each version's span checks; the first row of each version is marked."""
    rows = []
    for ver in VERSIONS:
        prompt = prompt_of(it["examples"], it["q"][ver])
        p_ids = ids_of(tok, prompt)
        rr = [span_row(tok, prompt, p_ids, c) for c in it["cands"]]
        f, bad, in_prompt, lens = span_checks(tok, prompt, rr, blank)
        fails = sum(v for k, v in f.items() if k != "empty_number") + (0 if in_prompt else 1)
        if checks_out is not None:
            checks_out.append({"item": it["item"], "ver": ver, "fails": fails, "detail": [list(map(str, b)) for b in bad]})
        for j, r in enumerate(rr):
            r["ver"], r["first"] = ver, j == 0
        rows += rr
    return rows


def frozen_format_set(tag, tok, path):
    """The tag's format token set, frozen at the dry run (format_sets_rv45.json); recomputed here, and the job refuses a difference."""
    got, bad = format_first_tokens(tok)
    if path and os.path.exists(path):
        want = json.load(open(path))[tag]
        if want != got:
            print(f"REFUSED: the {tag} format token set differs from the frozen one ({len(got)} against {len(want)})", flush=True)
            sys.exit(13)
    return got, bad


def run(a):
    import torch
    tag, stage = a.tag, a.stage
    hub, rev, storage, remote, attn, gbatch, q_reg, football_4bit = MODELS[tag]
    quant = q_reg if a.load == "registered" else (not q_reg)
    if os.environ.get("RV45_CPU_COMPUTE"):  # the precision change: float32 everywhere, so the old CPU-only compute departure is gone
        raise SystemExit("REFUSED: RV45_CPU_COMPUTE is set; every load computes in float32 (precision change, Dec 8)")
    AR = arith_label()
    os.makedirs(a.out, exist_ok=True)
    t_all = time.time()
    me = os.path.abspath(__file__)
    info = {"tag": tag, "stage": stage, "load": a.load, "quantized": quant,
            "weights": "4-bit NF4, double quantisation" if quant else f"unquantised {storage}", "compute_dtype": "float32",
            "arith": AR, "football_probe_4bit_compute": football_4bit, "attn": attn, "device": DEVICE, "cpu_departure": None,
            "probe_md5": hashlib.md5(open(me, "rb").read()).hexdigest(), "host": os.uname().nodename, "torch": torch.__version__}
    import transformers
    info["transformers"] = transformers.__version__
    print("PROBE", json.dumps(info), flush=True)
    path = model_dir(tag)
    tok = load_tokenizer(path, remote=remote, fix_regex=FIX_REGEX.get(tag))
    fmt, fmt_bad = frozen_format_set(tag, tok, a.format_sets)
    sets = [s for s in a.sets.split(",") if s]
    items = []
    for s in sets:
        its = read_set(a.prompts, s)
        if a.limit:
            its = its[:a.limit]
        items += its
    ex = items[0]["examples"]
    blank = blank_ref(tok, ex)
    bl = len(blank["ids"])
    span_log = []
    rows_by = {it["item"]: rows_of(tok, it, blank, span_log) for it in items}
    nfail = sum(x["fails"] for x in span_log)
    print(f"SPAN CHECKS {tag}: {len(span_log)} windows, {nfail} failures; blank line {blank['ids']}; first ids "
          f"{ids_of(tok, prompt_of(ex, items[0]['q']['real']))[:5]}; format set {len(fmt)} tokens", flush=True)
    if nfail:
        json.dump(span_log, open(os.path.join(a.out, "span_failures.json"), "w"))
        print("REFUSED: a span check failed", flush=True)
        sys.exit(12)
    t0 = time.time()
    model, widened = load_model(path, quant, storage, attn, remote)
    print(f"LOAD SECONDS {time.time() - t0:.0f} ({info['weights']}, arithmetic {AR}, {attn}) class {type(model).__name__}; "
          f"widening {json.dumps(widened)}", flush=True)
    it0 = items[0]
    arith = check_arithmetic(model, tok, rows_by[it0["item"]], bl, prompt_of(it0["examples"], it0["q"]["real"]))
    info["arithmetic"] = {"label": AR, "widening": widened, "check": arith}
    checks = {"info": info, "format_set_size": len(fmt), "format_set_ctx_mismatch": fmt_bad, "blank_ids": blank["ids"]}
    passes = int(os.environ.get("PASSES", "1"))
    # memory check: the round's longest item (all three sets' files, or the sets given at the dry run), one pass, before scoring
    if stage != "dry" and DEVICE == "cuda":
        allits = [it for s in ("B", "M", "A") if os.path.exists(os.path.join(a.prompts, f"{s.lower()}_real.jsonl")) for it in read_set(a.prompts, s)]
        def item_len(it):  # the padded pass's size: rows x the longest row (tokenizer only)
            ls = [len(ids_of(tok, prompt_of(it["examples"], it["q"][v]) + " " + c + "\n\nQuestion:")) for v in VERSIONS for c in it["cands"]]
            return len(ls) * max(ls)
        longest = max(allits, key=item_len)
        lr = rows_of(tok, longest, blank)
        torch.cuda.reset_peak_memory_stats()
        try:
            for part in ([lr] if passes == 1 else [[r for r in lr if r["ver"] == v] for v in VERSIONS]):
                score_pass(model, tok, part, bl)
        except torch.cuda.OutOfMemoryError:
            print(f"MEMCHECK {tag}: OUT OF MEMORY on {len(lr)} rows (longest item {longest['item']}); set PASSES=3", flush=True)
            sys.exit(14)
        checks["memcheck"] = {"item": longest["item"], "rows": len(lr), "max_len": max(len(r["ids"]) for r in lr), "peak_gb": peak_gb(),
                              "passes": passes}
        print(f"MEMCHECK {tag}: {len(lr)} rows, longest {checks['memcheck']['max_len']} tokens, peak {peak_gb()} GB, passes {passes}: OK", flush=True)
        if stage != "tg":
            gp = greedy_prompts_longest(tok, allits, gbatch)
            free_cache()
            try:
                greedy(model, tok, gp, gbatch)
            except torch.cuda.OutOfMemoryError:
                print(f"MEMCHECK {tag}: OUT OF MEMORY in the greedy step ({len(gp)} longest prompts)", flush=True)
                sys.exit(14)
            checks["memcheck"]["greedy_peak_gb"] = peak_gb()
            print(f"MEMCHECK {tag}: greedy batch of the {len(gp)} longest prompts, peak {peak_gb()} GB: OK", flush=True)
            free_cache()
    # scoring
    for s in sets:
        sits = [it for it in items if it["set"] == s]
        t1, nrows = time.time(), 0
        with open(os.path.join(a.out, f"scores_{s}.jsonl"), "w") as fh:
            for it in sits:
                rows = rows_by[it["item"]]
                nrows += len(rows)
                outs, extra = [], {}
                parts = [rows] if passes == 1 else [[r for r in rows if r["ver"] == v] for v in VERSIONS]
                for part in parts:
                    o, e = score_pass(model, tok, part, bl, fmt, (blank["pre_len2"], blank["ids"]))
                    outs += o
                    extra = extra or e
                rec = {"item": it["item"], "set": s, "K": len(it["cands"]), "inprompt_end_lp": extra.get("inprompt_end_lp"), "arith": AR}
                for ver in VERSIONS:
                    oo = [o for o, r in zip(outs, rows) if r["ver"] == ver]
                    rec[ver] = {"lp": [o["lp"] for o in oo], "number": [o["number"] for o in oo], "end": [o["end"] for o in oo],
                                "ntok": [o["ntok"] for o in oo], "format_mass": oo[0].get("format_mass"), "top5": oo[0].get("top5")}
                fh.write(json.dumps(rec) + "\n")
        print(f"TASK SECONDS score {s} {time.time() - t1:.1f} rows {nrows} items {len(sits)}", flush=True)
    checks["peak_gb_scoring"] = peak_gb()
    # greedy answers (real and fictional); rv45: free the card's cache first (review major 6)
    free_cache()
    gen_by = {}
    if stage != "tg":
        for s in sets:
            sits = [it for it in items if it["set"] == s]
            t2 = time.time()
            prompts = [prompt_of(it["examples"], it["q"][ver]) for it in sits for ver in ("real", "fict")]
            g = greedy(model, tok, prompts, gbatch)
            with open(os.path.join(a.out, f"greedy_{s}.jsonl"), "w") as fh:
                for k, it in enumerate(sits):
                    for j, ver in enumerate(("real", "fict")):
                        x = g[2 * k + j]
                        gen_by[(it["item"], ver)] = x
                        fh.write(json.dumps({"item": it["item"], "set": s, "ver": ver, "ids": x["ids"], "lps": x["lps"], "text": x["text"],
                                             "line": x["line"], "arith": AR}) + "\n")
            print(f"GREEDY SECONDS {s} {time.time() - t2:.1f} answers {len(prompts)}", flush=True)
    # pilot-only checks: T-b and T-c on the model's own exact-format answers to real questions; T-d padding
    if stage in ("pilot", "dry"):
        e = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        eos = set(e if isinstance(e, list) else ([e] if e is not None else [])) | ({tok.eos_token_id} if tok.eos_token_id is not None else set())
        own = []
        t3 = time.time()
        for it in items:
            x = gen_by.get((it["item"], "real"))
            if x is None:
                continue
            pr = parse(x["line"])
            rec = {"item": it["item"], "set": it["set"], "exact": pr["exact"], "number": pr["number"], "arith": AR}
            if pr["exact"]:
                prompt = prompt_of(it["examples"], it["q"]["real"])
                r = span_row(tok, prompt, ids_of(tok, prompt), pr["value"])
                span = r["ids"][r["k"]:r["n"]]
                nb = len(span) - bl
                o, _ = score_pass(model, tok, [r], bl)
                rec["number_ids_equal"] = x["ids"][:nb] == span[:nb]
                rec["whole_span_equal"] = x["ids"][:len(span)] == span
                rec["after_number_is_eos"] = len(x["ids"]) > nb and x["ids"][nb] in eos
                rec["own_end_prob"] = float(torch.tensor(o[0]["end"]).exp())
                if rec["number_ids_equal"]:
                    rec["lp_abs_diff_number"] = abs(sum(x["lps"][:nb]) - o[0]["number"])
            own.append(rec)
        checks["own_answers"] = own
        # T-d: eight items scored one row at a time against the padded pass (dry run on CPU: the first item's real rows only, to run
        # the same code at a CPU cost)
        tdi = items[:8] if stage == "pilot" else items[:1]
        td = []
        for it in tdi:
            rows = rows_by[it["item"]] if stage == "pilot" else [r for r in rows_by[it["item"]] if r["ver"] == "real"]
            padded, _ = score_pass(model, tok, rows, bl)
            single = [score_pass(model, tok, [r], bl)[0][0] for r in rows]
            td.append({"item": it["item"], "padded": [o["lp"] for o in padded], "single": [o["lp"] for o in single],
                       "ver": [r["ver"] for r in rows], "arith": AR})
        checks["padding"] = td
        print(f"PILOT CHECKS SECONDS {time.time() - t3:.1f}", flush=True)
    checks["seconds_total"] = round(time.time() - t_all, 1)
    checks["peak_gb"] = peak_gb()
    json.dump(checks, open(os.path.join(a.out, "checks.json"), "w"))
    with open(os.path.join(a.out, "MD5SUMS"), "w") as fh:
        for f in sorted(os.listdir(a.out)):
            if f != "MD5SUMS":
                fh.write(f"{hashlib.md5(open(os.path.join(a.out, f), 'rb').read()).hexdigest()}  {f}\n")
    print(f"PROBE DONE {tag} {stage} items {len(items)} seconds {checks['seconds_total']} peak {checks['peak_gb']} GB", flush=True)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run"])
    ap.add_argument("--tag", required=True, choices=sorted(MODELS))
    ap.add_argument("--stage", required=True, choices=["pilot", "b1", "b2", "dry"])
    ap.add_argument("--sets", required=True)
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--load", choices=["registered", "other"], default="registered")
    ap.add_argument("--format-sets", default=None)
    a = ap.parse_args(argv)
    if os.path.exists(os.path.join(a.out, "checks.json")):
        raise SystemExit(f"REFUSED: {a.out} already holds outputs")
    run(a)


if __name__ == "__main__":
    main()
