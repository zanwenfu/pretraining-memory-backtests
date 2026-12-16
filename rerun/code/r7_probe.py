"""Batched closed-book probes for round 7 (fork F1): greedy answers or score-grid probabilities.

    python r7_probe.py --model ID --style plain|chat --mode gen|grid --prompts F.jsonl --out F.json
                       [--example-q Q --example-a A] [--max-new N] [--limit N]

plain: "Question: <example q>\nAnswer: <example a>\n\nQuestion: <q>\nAnswer:" for pretrained models, as eval_adapter.py's
rawprobe (default example: the 2006 World Cup semi-final, 0-2). chat: the model's chat template, one user turn.
Loading matches eval_adapter.py: 4-bit NF4, double quantization, float16 compute; greedy with repetition penalty 1.1.
grid: teacher-forced probability of every score h-a (h, a = 0..5) followed by a terminator (a newline for plain, the
end-of-turn token for chat); the residual is 1 minus their sum. In plain style the terminator is a blank line, as after
the worked example's answer (Llama-3 writes it as one token); --end overrides it.
"""
import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

EX_Q = ("What was the final score of Germany vs Italy at the 2006 FIFA World Cup (Semi-finals, Westfalenstadion)? "
        "Answer with the score only, Germany's goals first, in the form h-a.")
EX_A = "0-2"
# GRID_MAX widens the score grid (default 5: 0-0 to 5-5, 36 scores; round 12 scores out-of-grid matches with 9).
GRID = [(h, a) for h in range(int(os.environ.get("GRID_MAX", 5)) + 1) for a in range(int(os.environ.get("GRID_MAX", 5)) + 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--style", choices=["plain", "chat"], required=True)
    ap.add_argument("--mode", choices=["gen", "grid"], default="gen")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--example-q", default=EX_Q)
    ap.add_argument("--example-a", default=EX_A)
    ap.add_argument("--max-new", type=int, default=8)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--end", default=None, help="terminator after each grid score (default: blank line for plain)")
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists; not overwriting")

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None or tok.pad_token == tok.eos_token:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else (tok.unk_token or tok.eos_token)
    # COMPUTE_DTYPE and ATTN override the defaults (float16, sdpa) for models that need it (Gemma: bfloat16, eager).
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=getattr(torch, os.environ.get("COMPUTE_DTYPE", "float16")))
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, attn_implementation=os.environ.get("ATTN", "sdpa"),
                                                 low_cpu_mem_usage=True).eval()
    print("loaded", type(model).__name__, flush=True)
    rows = [json.loads(l) for l in open(args.prompts, encoding="utf-8")][: args.limit]

    def prompt(q):
        if args.style == "plain":
            return f"Question: {args.example_q}\nAnswer: {args.example_a}\n\nQuestion: {q}\nAnswer:"
        return tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)

    special = args.style == "plain"  # the chat template already carries the BOS token
    out, t0 = [], time.time()
    if args.mode == "gen":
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
                if args.style == "plain":
                    text = text.split("\n\nQuestion")[0].split("\nQuestion:")[0]
                out.append({"sample_idx": r["sample_idx"], "fixture_id": r["metadata"].get("fixture_id"), "raw_output": text})
    else:
        end = args.end if args.end is not None else "\n\n" if args.style == "plain" else next(t for t in ("<|eot_id|>", "<|im_end|>", tok.eos_token) if t in tok.get_vocab())
        mismatch = 0
        for r in rows:
            p = prompt(r["messages"][0]["content"])
            p_ids = tok(p, add_special_tokens=special)["input_ids"]
            seqs, spans = [], []
            for h, a in GRID:
                full = tok(p + (" " if args.style == "plain" else "") + f"{h}-{a}" + end, add_special_tokens=special)["input_ids"]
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
            # GRID_BATCH runs the 36 sequences in smaller forward passes (large vocabularies, e.g. Gemma's 256k, run out of
            # memory otherwise); log-softmax is taken only at the scored positions. Same numbers either way.
            lp, step = [], int(os.environ.get("GRID_BATCH", len(seqs)))
            for b in range(0, len(seqs), step):
                with torch.no_grad():
                    logits = model(input_ids=ids[b:b + step].cuda(), attention_mask=att[b:b + step].cuda()).logits
                for j in range(b, min(b + step, len(seqs))):
                    k, n = spans[j]
                    tgt = ids[j, k:n].cuda()
                    lp.append(torch.log_softmax(logits[j - b, k - 1:n - 1].float(), -1).gather(1, tgt[:, None]).sum().item())
                del logits
            out.append({"sample_idx": r["sample_idx"], "fixture_id": r["metadata"].get("fixture_id"),
                        "grid": [[h, a, l] for (h, a), l in zip(GRID, lp)]})
        print("prefix mismatches:", mismatch)
    json.dump(out, open(args.out, "w"), indent=0)
    print(f"wrote {args.out}: {len(out)} items in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
