"""Round rv40 (notes/predictions_rv40_finance_probe.md): the probe's own functions. FIRST VERSION (Dec 8, 2026), written for the
feasibility check on CPU (v2 adds a diagnostic: the blank line after the second worked example); the GPU job's driver, the pass of 60 rows (real, fictional, shuffled) and the output files come later.
Built on rv37's scorer (rerun/rv37/code/rv37/rv37_forms.py, md5 ce04dbf09684a2e17c23c405bb97e2dd): the same right-padded teacher-forced
arithmetic, with the registration's in-context end term.

Prompt (plain text, two worked examples, no chat template):
    "Question: {ex1}\nAnswer: 5.35\n\nQuestion: {ex2}\nAnswer: -4.49\n\nQuestion: {question}\nAnswer:"
Scored span of a candidate c: X = prompt + " " + c + "\n\nQuestion:" and Y = prompt + " " + c + "\n\nAnswer:"; the span is X's tokens
after the prompt's tokens and before the first token where X and Y differ (the candidate plus the blank line as the tokenizer writes
a blank line followed by more text). Score = sum of the span's log-probabilities.
Special tokens as each tokenizer adds them by default (add_special_tokens=True). Greedy answers: no repetition penalty, at most 12 new
tokens, left padding. Loading: 4-bit NF4 with double quantisation and the model's registered compute type, or an unquantised load.
Every .cuda() call goes through dev(), so the CPU check runs these same functions.
"""
from __future__ import annotations

import os
import re

EXACT = re.compile(r"-?[0-9]+\.[0-9]{2}")
NUMBER = re.compile(r"\$?-?[0-9]+(\.[0-9]+)?")
DEVICE = os.environ.get("RV40_DEVICE", "cuda")


def dev(t):
    return t.to(DEVICE)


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
    """The blank line's ids inside the first worked example ("...Answer: 5.35" -> blank line -> "Question"), and where it sits."""
    pre = f"Question: {examples[0]['q']}\nAnswer: {examples[0]['a']}"
    pre_ids = ids_of(tok, pre)
    x, y = ids_of(tok, pre + "\n\nQuestion:"), ids_of(tok, pre + "\n\nAnswer:")
    d = first_diff(x, y)
    # diagnostic (v2): the same blank line after the SECOND worked example's answer, where the question-answer pattern is set up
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
    # the blank line also sits inside the prompt at the worked example's place
    in_prompt = p_ids[blank["pre_len"]:blank["pre_len"] + len(blank["ids"])] == blank["ids"] and blank["prefix_ok"] and \
        p_ids[blank["pre_len2"]:blank["pre_len2"] + len(blank["ids"])] == blank["ids"]
    return f, bad[:6], in_prompt, [len(s) for s in spans]


def format_first_tokens(tok, ctx="Question: What?\nAnswer:", lo=-99999, hi=99999):
    """Per tokenizer: the set of tokens that begin the scored span of some number -999.99..999.99 in this format after "Answer:"."""
    def fmt(c):
        return ("-" if c < 0 else "") + f"{abs(c) // 100}.{abs(c) % 100:02d}"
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


def load_model(path, quantized, compute_dtype, attn="sdpa", remote=False):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    kw = {"trust_remote_code": True} if remote else {}
    if quantized:
        kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                                                       bnb_4bit_compute_dtype=getattr(torch, compute_dtype))
    else:
        kw["dtype"] = getattr(torch, compute_dtype)
    return AutoModelForCausalLM.from_pretrained(path, attn_implementation=attn, low_cpu_mem_usage=True, **kw).eval()


def score_rows(model, tok, rows, blank_len, fmt_set=None, inprompt=None):
    """One right-padded forward pass over rows sharing one prompt. Per row: total span log-probability, its number part and its
    end (blank-line) part. Also, from row 0: the probability that the first span token is in fmt_set (format mass), and the
    log-probability of the blank line inside the first worked example (inprompt = (start, ids))."""
    import torch
    L = max(len(r["ids"]) for r in rows)
    ids = torch.full((len(rows), L), tok.pad_token_id)
    att = torch.zeros((len(rows), L), dtype=torch.long)
    for j, r in enumerate(rows):
        ids[j, :len(r["ids"])] = torch.tensor(r["ids"])
        att[j, :len(r["ids"])] = 1
    with torch.no_grad():
        logits = model(input_ids=dev(ids), attention_mask=dev(att)).logits
    out = []
    for j, r in enumerate(rows):
        k, n = r["k"], r["n"]
        lp = torch.log_softmax(logits[j, k - 1:n - 1].float(), -1).gather(1, dev(ids[j, k:n])[:, None])[:, 0].tolist()
        out.append({"lp": sum(lp), "number": sum(lp[:-blank_len]), "end": sum(lp[-blank_len:]), "ntok": n - k})
    extra = {}
    k0 = rows[0]["k"]
    dist = torch.softmax(logits[0, k0 - 1].float(), -1)
    if fmt_set is not None:
        extra["format_mass"] = dist[dev(torch.tensor(fmt_set))].sum().item()
    top = torch.topk(dist, 5)
    extra["top5"] = [(tok.decode([int(i)]), round(float(p), 4)) for p, i in zip(top.values, top.indices)]
    if inprompt is not None:  # (start, ids) or a list of them; the first is T-b's in-prompt place, later ones are diagnostics
        places = inprompt if isinstance(inprompt, list) else [inprompt]
        for q, (s, b) in enumerate(places):
            lps = torch.log_softmax(logits[0, s - 1:s - 1 + len(b)].float(), -1).gather(1, dev(torch.tensor(b))[:, None])[:, 0]
            extra["inprompt_end_lp" + ("" if q == 0 else str(q + 1))] = lps.sum().item()
    del logits
    return out, extra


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
        for b in range(len(chunk)):
            new = g.sequences[b, P:].tolist()
            lps = [torch.log_softmax(g.logits[t][b].float(), -1)[new[t]].item() for t in range(len(new))]
            text = tok.decode(new, skip_special_tokens=True)
            res.append({"ids": new, "lps": lps, "text": text, "line": text.split("\n")[0].strip()})
    tok.padding_side = "right"
    return res


def parse(line):
    s = line.strip()
    return {"exact": bool(EXACT.fullmatch(s)), "number": bool(NUMBER.fullmatch(s)), "value": s if EXACT.fullmatch(s) else None}


def spearman(a, b):
    ra = {i: r for r, i in enumerate(sorted(range(len(a)), key=lambda i: a[i]))}
    rb = {i: r for r, i in enumerate(sorted(range(len(b)), key=lambda i: b[i]))}
    n = len(a)
    return 1 - 6 * sum((ra[i] - rb[i]) ** 2 for i in range(n)) / (n * (n * n - 1))
