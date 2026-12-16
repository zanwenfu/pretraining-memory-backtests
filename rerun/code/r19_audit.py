"""Round 19, item 6: the direct question in several forms, one model load for many prompt files.

    python r19_audit.py --model ID --style plain|chat --modes gen grid --prompts A.jsonl B.jsonl ... --out-dir D --tag T
                        [--limit N] [--batch 16]

Prompts, greedy decoding and the score grid are those of r7_probe.py, with its worked example in plain style. Files named
*cloze* run with no worked example in plain style, as bare text to be continued. Writes D/T__<mode>_<name>.json, where <name> is
the prompts file's name without .jsonl, in r7_probe.py's format; existing outputs are skipped, never overwritten.
"""
import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from r7_probe import EX_A, EX_Q, GRID

# GRID_LEAD goes between a chat prompt and each grid answer (the grid correction, notes/grid_fault_check.md); each row then also
# carries grid_noend, the same answer without the end token's term. Unset, nothing changes.
LEAD = os.environ.get("GRID_LEAD", "")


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
    args = ap.parse_args()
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

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None or tok.pad_token == tok.eos_token:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else (tok.unk_token or tok.eos_token)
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
            for r in rows:
                p = prompt(r["messages"][0]["content"])
                p_ids = tok(p, add_special_tokens=special)["input_ids"]
                seqs, spans = [], []
                for h, a in GRID:
                    full = tok(p + (LEAD if chat else " ") + f"{h}-{a}" + end, add_special_tokens=special)["input_ids"]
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
                lp, noend, step = [], [], int(os.environ.get("GRID_BATCH", len(seqs)))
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
                out.append({"sample_idx": r["sample_idx"], "fixture_id": r["metadata"].get("fixture_id"),
                            "grid": [[h, a, l] for (h, a), l in zip(GRID, lp)]})
                if LEAD:
                    out[-1]["grid_noend"] = [[h, a, l] for (h, a), l in zip(GRID, noend)]
            print("prefix mismatches:", mismatch)
        json.dump(out, open(dest, "w"), indent=0)
        print(f"wrote {dest}: {len(out)} items in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
