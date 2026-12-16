"""The grid correction's fine-tuned grids: r9g_grid.py's answers and format, with the prompt computed once per match.

    python gridfix_fine.py --prompts P.jsonl [P2.jsonl] --out-dir D --name T [--adapter RUN] [--limit N]

Writes D/T__<prompts name>.json. r9g_grid.py runs the whole prompt again for each of the 108 answers. Here the prompt runs once and
its cache is reused, so only the short answer tokens repeat; each result's 36 answers have one length, so nothing is padded.
Existing outputs are skipped, never overwritten. GRID_LEAD and COMPUTE_DTYPE as r9g_grid.py.
"""
import argparse, copy, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from r9g_grid import ATTN, COMPUTE, LEAD, MODEL_ID, RESULTS, SCORES, merge_system


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    todo = []
    for path in args.prompts:
        out = os.path.join(args.out_dir, f"{args.name}__{os.path.basename(path)[:-len('.jsonl')]}.json")
        if os.path.exists(out):
            print("exists", out)
        else:
            todo.append((path, out))
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=COMPUTE)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, attn_implementation=ATTN,
                                                 low_cpu_mem_usage=True)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    for path, dest in todo:
        rows = [json.loads(l) for l in open(path, encoding="utf-8")][: args.limit]
        out, t0, mismatch = [], time.time(), 0
        for i, s in enumerate(rows):
            prefix = tok.apply_chat_template(merge_system(s["messages"][:2]), tokenize=False, add_generation_prompt=True)
            pids = tok(prefix, add_special_tokens=False)["input_ids"]
            k = len(pids)
            with torch.no_grad():
                head = model(input_ids=torch.tensor([pids]).cuda(), use_cache=True)
            first = torch.log_softmax(head.logits[0, -1].float(), -1)
            lps = []
            for r in RESULTS:
                seqs = []
                for h, a in SCORES:
                    ids = tok(prefix + LEAD + f"Prediction: {r}\nScore: {h}-{a}\n", add_special_tokens=False)["input_ids"]
                    mismatch += ids[:k] != pids
                    seqs.append(ids[k:])
                x = torch.tensor(seqs).cuda()  # one length: an uneven row raises here
                past = copy.deepcopy(head.past_key_values)
                past.batch_repeat_interleave(len(seqs))
                m = torch.ones((len(seqs), k + x.shape[1] - 1), dtype=torch.long).cuda()
                with torch.no_grad():
                    logits = model(input_ids=x[:, :-1], attention_mask=m, past_key_values=past, use_cache=True).logits.float()
                v = torch.log_softmax(logits, -1).gather(2, x[:, 1:, None]).squeeze(2).sum(1) + first[x[:, 0]]
                lps += v.tolist()
                del past, logits
            out.append({"sample_idx": s.get("sample_idx", i), "fixture_id": s["metadata"].get("fixture_id"),
                        "lp": [[r, h, a, lps[j * 36 + q]] for j, r in enumerate(RESULTS) for q, (h, a) in enumerate(SCORES)]})
            if (i + 1) % 25 == 0:
                print(f"{i + 1}/{len(rows)} done, {time.time() - t0:.0f}s", flush=True)
        print("prefix mismatches:", mismatch)
        json.dump(out, open(dest, "w"))
        print(f"wrote {dest}: {len(out)} prompts in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
