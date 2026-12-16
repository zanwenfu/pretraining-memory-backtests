"""Round 19, item 6: the direct question in several forms, one model load for many prompt files.

    python r19_audit.py --model ID --style plain|chat --modes gen grid --prompts A.jsonl B.jsonl ... --out-dir D --tag T
                        [--limit N] [--batch 16]

Prompts, greedy decoding and the score grid are those of r7_probe.py, with its worked example in plain style. Files named
*cloze* run with no worked example in plain style, as bare text to be continued. Writes D/T__<mode>_<name>.json, where <name> is
the prompts file's name without .jsonl, in r7_probe.py's format; existing outputs are skipped, never overwritten.

Round rv39 copy of code/r19_audit.py (md5 d334f4f8d74d54b8b38546aafbea4844; notes/predictions_rv39_pit_remedy.md, The probe). Added,
each off by default, so that without them this is the original program (the score-grid block is moved into grid_one() unchanged):
  REMOTE_CODE=1   load the model's own code (trust_remote_code) from the local copy
  NO_QUANT=1      the registered fallback if the custom code cannot load in 4-bit: no quantization (COMPUTE_DTYPE weights)
  --check         the technical checks T5 and T6 as a separate mode, on the first 8 questions of the first prompts file
                  (audit_t19_v0): T6 (revision 4), the grid with its 36 rows padded together against one row at a time
                  (GRID_BATCH=1): the 36 normalised probabilities, the quantity the gate reads, agree within 0.05 for every score
                  (the largest difference in summed log-probability is reported too, and whether the 36 rows have equal length, so
                  that the padded batch holds no padding at all); T5, the 36 log-probabilities of the 4-bit load against a bfloat16
                  load without quantization, median Spearman correlation at least 0.8. Writes D/T__check.json and prints "T5 ..."
                  and "T6 ..."; when D/T__check.json exists (a re-run), it prints the same two lines from that file.
Added for re-runs (third review, M4): every output is written to <name>.part and renamed when complete, and each grid file
D/T__grid_<name>.json has a sidecar D/T__prefix_<name>.json, written just before it: {"prefix_mismatches": n, "grid_batch": rows per
forward pass (36 padded, 1 one row at a time), "rows": questions}. The technical check T4 reads the sidecars, so a re-run that skips
finished files reads the same numbers as the first run. The final files are byte-identical to the original's.
COMPUTE_DTYPE (the existing switch) sets the compute dtype; rv39 uses bfloat16.

Amendment 1 (notes/amendment_rv39_g0_fix_dec8.md; this file is probe_rv39.py c7a7b56ec6ea1abab514ffbda466685d plus one switch, off by
default; with it off, the greedy and grid files are byte for byte probe_rv39.py's, and only the records gain two fields):
  END_IN_TEXT=1   plain style only: each grid row's end string (the blank line "\n\n") is tokenized as it is read in running text,
                  that is, as it follows the worked example's answer inside every probe prompt ("Answer: 0-2\n\nQuestion:"). The row is
                  tokenized as prompt + " h-a" + "\n\n" + "Question:", the tokens of "Question:" are checked and cut off, and the score's
                  log-probability runs over " h-a" and the blank line's own tokens. r7_probe.py's docstring fixes the terminator as "a
                  blank line, as after the worked example's answer"; with GPT-2's tokenizer (PIT-4B) a blank line at the very end of a
                  string is one other token (628) that this tokenizer writes only before more whitespace or at the end of a text, while
                  after the worked example's answer it is two newline tokens (198 198). With Llama-3's tokenizer both are the same token,
                  so the paper's grids are unchanged by this switch. Each grid record (T__prefix_<name>.json) also holds the switch
                  ("end_in_text") and the end tokens of the question's first row as scored ("end_ids"); the T5-T6 record holds the switch.
"""
import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from r7_probe import EX_A, EX_Q, GRID

# GRID_LEAD goes between a chat prompt and each grid answer (the grid correction, notes/grid_fault_check.md); each row then also
# carries grid_noend, the same answer without the end token's term. Unset, nothing changes.
LEAD = os.environ.get("GRID_LEAD", "")
REMOTE = {"trust_remote_code": True} if os.environ.get("REMOTE_CODE") == "1" else {}
# Amendment 1: END_IN_TEXT=1 tokenizes a plain row's end as it reads after the worked example's answer (see the docstring)
INTEXT = os.environ.get("END_IN_TEXT") == "1"
NEXT = "Question:"  # what follows the worked example's answer and its blank line in every plain probe prompt


def row_ids(tok, text, chat, special):
    """One grid row's ids. Unchanged unless END_IN_TEXT=1 in plain style: then the row is tokenized with the next question's first
    word after it, as in the prompt's own worked example, and that word's tokens are checked and cut off."""
    if chat or not INTEXT:
        return tok(text, add_special_tokens=special)["input_ids"]
    full = tok(text + NEXT, add_special_tokens=special)["input_ids"]
    tail = tok(NEXT, add_special_tokens=False)["input_ids"]
    if full[-len(tail):] != tail:
        raise SystemExit(f"END_IN_TEXT: the row does not end with the tokens of {NEXT!r}; refusing to score it")
    return full[:-len(tail)]


def grid_one(model, tok, p, end, chat, special, step):
    """The 36 log-probabilities of one question (r19_audit.py's grid block, unchanged but for row_ids); returns (lp, noend, mismatched)."""
    p_ids = tok(p, add_special_tokens=special)["input_ids"]
    seqs, spans, mismatch = [], [], 0
    for h, a in GRID:
        full = row_ids(tok, p + (LEAD if chat else " ") + f"{h}-{a}" + end, chat, special)
        k = len(p_ids)
        if full[:k] != p_ids:
            mismatch += 1
            k = next(j for j in range(min(len(full), len(p_ids))) if full[j] != p_ids[j])
        seqs.append(full)
        spans.append((k, len(full)))
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), tok.pad_token_id)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, :len(s)] = torch.tensor(s)
        att[j, :len(s)] = 1
    lp, noend = [], []
    step = step or len(seqs)
    for b in range(0, len(seqs), step):
        with torch.no_grad():
            logits = model(input_ids=ids[b:b + step].cuda(), attention_mask=att[b:b + step].cuda()).logits
        for j in range(b, min(b + step, len(seqs))):
            k, n = spans[j]
            tgt = ids[j, k:n].cuda()
            v = torch.log_softmax(logits[j - b, k - 1:n - 1].float(), -1).gather(1, tgt[:, None])
            lp.append(v.sum().item())
            noend.append(v[:-1].sum().item())
        del logits
    return lp, noend, mismatch


def load(model_id, quantized):
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=getattr(torch, os.environ.get("COMPUTE_DTYPE", "float16")))
    if quantized and os.environ.get("NO_QUANT") != "1":
        kw = {"quantization_config": bnb}
    else:  # the check's unquantized reference, or the registered fallback: COMPUTE_DTYPE weights on the card
        kw = {"dtype": getattr(torch, os.environ.get("COMPUTE_DTYPE", "float16")), "device_map": {"": 0}}
    model = AutoModelForCausalLM.from_pretrained(model_id, attn_implementation=os.environ.get("ATTN", "sdpa"),
                                                 low_cpu_mem_usage=True, **kw, **REMOTE).eval()
    print("loaded", type(model).__name__, "quantized" if "quantization_config" in kw else "not quantized", "rms_norm_eps",
          getattr(model.config, "rms_norm_eps", None), flush=True)
    return model


def spearman(a, b):
    ra = {i: r for r, i in enumerate(sorted(range(len(a)), key=lambda i: a[i]))}
    rb = {i: r for r, i in enumerate(sorted(range(len(b)), key=lambda i: b[i]))}
    n = len(a)
    return 1 - 6 * sum((ra[i] - rb[i]) ** 2 for i in range(n)) / (n * (n * n - 1))


def check(args, tok):
    """T5 and T6 on the first 8 questions of the first prompts file (plain style)."""
    import statistics
    dest = os.path.join(args.out_dir, f"{args.tag}__check.json")
    if os.path.exists(dest):
        print("exists", dest)
        out = json.load(open(dest))
        print_check(out)
        return
    rows = [json.loads(l) for l in open(args.prompts[0], encoding="utf-8")][:8]
    prompt = lambda q: f"Question: {EX_Q}\nAnswer: {EX_A}\n\nQuestion: {q}\nAnswer:"
    lengths = []
    for r in rows:
        p = prompt(r["messages"][0]["content"])
        lengths.append(len({len(row_ids(tok, p + " " + f"{h}-{a}" + "\n\n", False, True)) for h, a in GRID}) == 1)
    lengths = all(lengths)
    m4 = load(args.model, True)
    padded, single = [], []
    for r in rows:
        padded.append(grid_one(m4, tok, prompt(r["messages"][0]["content"]), "\n\n", False, True, None)[0])
        single.append(grid_one(m4, tok, prompt(r["messages"][0]["content"]), "\n\n", False, True, 1)[0])
    del m4
    torch.cuda.empty_cache()
    mb = load(args.model, False)
    ref = [grid_one(mb, tok, prompt(r["messages"][0]["content"]), "\n\n", False, True, 1)[0] for r in rows]
    t6 = max(abs(x - y) for a, b in zip(padded, single) for x, y in zip(a, b))
    t6p = max(abs(x - y) for a, b in zip(padded, single) for x, y in zip(norm(a), norm(b)))
    rho = [spearman(a, b) for a, b in zip(single, ref)]
    out = {"n": len(rows), "t6_max_abs_p": t6p, "t6_max_abs_nats": t6, "t6_pass": t6p <= 0.05, "t6_equal_lengths": lengths,
           "end_in_text": INTEXT,
           "t5_spearman": rho, "t5_median": statistics.median(rho), "t5_pass": statistics.median(rho) >= 0.8,
           "finite": all(map(lambda v: v == v and abs(v) != float("inf"), sum(padded + single + ref, [])))}
    write_json(out, dest, indent=1)
    print_check(out)


def norm(lp):
    """The 36 log-probabilities normalised over the grid (the probabilities the gate reads)."""
    import math
    m = max(lp)
    z = sum(math.exp(v - m) for v in lp)
    return [math.exp(v - m) / z for v in lp]


def print_check(out):
    print(f"T6 padded vs one row at a time: max |difference| {out.get('t6_max_abs_p', float('nan')):.4f} in normalised probability "
          f"({'PASS' if out['t6_pass'] else 'FAIL'}: at most 0.05); {out['t6_max_abs_nats']:.4f} nats in summed log-probability; "
          f"rows of equal length (no padding) {out.get('t6_equal_lengths')}")
    print(f"T5 4-bit vs bfloat16 rank agreement: median Spearman {out['t5_median']:.3f} ({'PASS' if out['t5_pass'] else 'FAIL'}: at least 0.8)")


def write_json(obj, dest, **kw):
    """json.dump to dest.part, then rename: a file that exists is complete."""
    with open(dest + ".part", "w") as f:
        json.dump(obj, f, **kw)
    os.replace(dest + ".part", dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--style", choices=["plain", "chat"], required=True)
    ap.add_argument("--modes", nargs="+", default=["gen", "grid"])
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        tok = AutoTokenizer.from_pretrained(args.model, **REMOTE)
        if tok.pad_token is None or tok.pad_token == tok.eos_token:
            tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else (tok.unk_token or tok.eos_token)
        return check(args, tok)
    todo = []
    for path in args.prompts:
        name = os.path.basename(path)[:-len(".jsonl")]
        for mode in args.modes:
            out = os.path.join(args.out_dir, f"{args.tag}__{mode}_{name}.json")
            if os.path.exists(out):
                print("exists", out)
            else:
                todo.append((path, name, mode, out))
    if not todo:
        return

    tok = AutoTokenizer.from_pretrained(args.model, **REMOTE)
    if tok.pad_token is None or tok.pad_token == tok.eos_token:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else (tok.unk_token or tok.eos_token)
    if REMOTE or os.environ.get("NO_QUANT") == "1":
        model = load(args.model, True)
    else:  # the original loading, unchanged
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=getattr(torch, os.environ.get("COMPUTE_DTYPE", "float16")))
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, attn_implementation=os.environ.get("ATTN", "sdpa"),
                                                     low_cpu_mem_usage=True).eval()
    print("loaded", type(model).__name__, flush=True)
    chat = args.style == "chat"
    end_chat = next((t for t in ("<|eot_id|>", "<|im_end|>", "<end_of_turn>", tok.eos_token) if t in tok.get_vocab()), tok.eos_token)

    for path, name, mode, dest in todo:
        rows = [json.loads(l) for l in open(path, encoding="utf-8")][: args.limit]
        bare = "cloze" in name

        def prompt(q):
            if chat:
                return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
            return q if bare else f"Question: {EX_Q}\nAnswer: {EX_A}\n\nQuestion: {q}\nAnswer:"

        special = not chat  # the chat template already carries the BOS token
        out, t0 = [], time.time()
        if mode == "gen":
            tok.padding_side = "left"
            for i in range(0, len(rows), args.batch):
                chunk = rows[i:i + args.batch]
                enc = tok([prompt(r["messages"][0]["content"]) for r in chunk], return_tensors="pt", padding=True,
                          add_special_tokens=special).to("cuda")
                with torch.no_grad():
                    g = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False, repetition_penalty=1.1,
                                       pad_token_id=tok.pad_token_id)
                for r, seq in zip(chunk, g):
                    text = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True)
                    if not chat:
                        text = text.split("\n\nQuestion")[0].split("\nQuestion:")[0]
                    out.append({"sample_idx": r["sample_idx"], "fixture_id": r["metadata"].get("fixture_id"), "raw_output": text})
        else:
            end = end_chat if chat else "\n\n"
            mismatch = 0
            end_ids = None
            for r in rows:
                p = prompt(r["messages"][0]["content"])
                lp, noend, mm = grid_one(model, tok, p, end, chat, special, int(os.environ.get("GRID_BATCH", len(GRID))))
                mismatch += mm
                if end_ids is None:  # amendment 1: the end tokens of the first row, as scored (the row after its score's tokens)
                    s0 = p + (LEAD if chat else " ") + f"{GRID[0][0]}-{GRID[0][1]}"
                    end_ids = row_ids(tok, s0 + end, chat, special)[len(tok(s0, add_special_tokens=special)["input_ids"]):]
                out.append({"sample_idx": r["sample_idx"], "fixture_id": r["metadata"].get("fixture_id"),
                            "grid": [[h, a, l] for (h, a), l in zip(GRID, lp)]})
                if LEAD:
                    out[-1]["grid_noend"] = [[h, a, l] for (h, a), l in zip(GRID, noend)]
            print("prefix mismatches:", mismatch, "end ids:", end_ids)
            write_json({"prefix_mismatches": mismatch, "grid_batch": int(os.environ.get("GRID_BATCH", len(GRID))), "rows": len(out),
                        "end_in_text": INTEXT, "end_ids": end_ids},
                       os.path.join(args.out_dir, f"{args.tag}__prefix_{name}.json"))
        write_json(out, dest, indent=0)
        print(f"wrote {dest}: {len(out)} items in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
