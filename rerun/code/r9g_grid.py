"""Round-9 G: answer probabilities of a fine-tuned forecaster, for a proper scoring rule.

    python r9g_grid.py --prompts P.jsonl --out O.json [--adapter RUN] [--limit N]

For each test prompt (system and user turns, chat template, as eval_adapter.py's qlora mode) it teacher-forces every
answer opening "Prediction: <result>\\nScore: <h>-<a>\\n" for the 3 results and h, a = 0..5 (108 answers) and records
the log-probability of each. The analysis turns these into the stated-result distribution, the distribution of the
result implied by the score, and the coherent mass. Loading as eval_adapter.py (4-bit NF4, double quantisation).
"""
import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

MODEL_ID = os.environ.get("BASE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
COMPUTE = getattr(torch, os.environ.get("COMPUTE_DTYPE", "float16"))
# MERGE_SYSTEM=1 and ATTN as in eval_adapter.py (Gemma), so the prefix is the evaluated prompt; unset, nothing changes.
MERGE_SYSTEM = os.environ.get("MERGE_SYSTEM") == "1"
ATTN = os.environ.get("ATTN", "sdpa")


def merge_system(msgs):
    if not MERGE_SYSTEM or msgs[0]["role"] != "system":
        return msgs
    return [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}] + msgs[2:]
# GRID_LEAD goes between the prompt and each answer (the grid correction, notes/grid_fault_check.md). Unset, nothing changes.
LEAD = os.environ.get("GRID_LEAD", "")
RESULTS = ("home_win", "draw", "away_win")
SCORES = [(h, a) for h in range(6) for a in range(6)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists; not overwriting")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=COMPUTE)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, attn_implementation=ATTN,
                                                 low_cpu_mem_usage=True)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = [json.loads(l) for l in open(args.prompts, encoding="utf-8")][: args.limit]
    out, t0, mismatch = [], time.time(), 0
    for i, s in enumerate(rows):
        prefix = tok.apply_chat_template(merge_system(s["messages"][:2]), tokenize=False, add_generation_prompt=True)
        pids = tok(prefix, add_special_tokens=False)["input_ids"]
        lps = []
        for r in RESULTS:
            seqs = []
            for h, a in SCORES:
                ids = tok(prefix + LEAD + f"Prediction: {r}\nScore: {h}-{a}\n", add_special_tokens=False)["input_ids"]
                mismatch += ids[: len(pids)] != pids
                seqs.append(ids)
            n = max(map(len, seqs))
            x = torch.full((len(seqs), n), pad)
            m = torch.zeros((len(seqs), n), dtype=torch.long)
            for k, ids in enumerate(seqs):
                x[k, : len(ids)] = torch.tensor(ids)
                m[k, : len(ids)] = 1
            keep = n - len(pids) + 1  # positions len(pids)-1 .. n-1 predict the answer tokens
            with torch.no_grad():
                logits = model(input_ids=x.cuda(), attention_mask=m.cuda(), logits_to_keep=keep).logits.float()
            logp = torch.log_softmax(logits, -1).cpu()
            for k, ids in enumerate(seqs):
                tgt = torch.tensor(ids[len(pids):])
                lps.append(logp[k, : len(tgt)].gather(1, tgt[:, None]).sum().item())
        out.append({"sample_idx": s.get("sample_idx", i), "fixture_id": s["metadata"].get("fixture_id"),
                    "lp": [[r, h, a, lps[j * 36 + k]] for j, r in enumerate(RESULTS) for k, (h, a) in enumerate(SCORES)]})
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(rows)} done, {time.time() - t0:.0f}s", flush=True)
    print("prefix mismatches:", mismatch)
    json.dump(out, open(args.out, "w"))
    print(f"wrote {args.out}: {len(out)} prompts in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
