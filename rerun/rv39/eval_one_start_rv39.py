"""Generate answers exactly as the notebooks that produced the saved predictions did.

Round rv39 copy of code/rv17/eval_one_start.py (md5 96bc1635ae11cada547e53e9a9930f3b; notes/predictions_rv39_pit_remedy.md, Answer
settings). Added switches, each unset by default, so that unset this is the original program except for one added field:
  REMOTE_CODE=1        load the model's own code (trust_remote_code) from the local copy
  CHAT_TEMPLATE=FILE   the tokenizer's chat template, read from FILE (rerun/rv39/pit_chat_template.jinja)
  NO_QUANT=1           the registered fallback if the custom code cannot load in 4-bit: no quantization; the weights load in
                       COMPUTE_DTYPE on the card (dtype and device_map={"": 0}, as the probe copy's fallback; third review, M3)
Added field: each answer also records n_new, its number of new tokens (so the 400-token check can be read).
No stopping rule is passed: generation stops at the end token(s) of the model's generation settings, or, for a model whose generate()
adds its own stop when the caller passes none (PIT-4B-FT: the "<|end|>" run), there too, or at the token limit.

    python eval_adapter.py --mode qlora --adapter ID_OR_PATH --prompts P.jsonl --out O.json
    python eval_adapter.py --mode icl --demos DATA/icl_demos.json --prompts P.jsonl --out O.json
    python eval_adapter.py --mode cot --prompts P.jsonl --out O.json
    python eval_adapter.py --mode probe --prompts DATA/probe_recall.jsonl --out O.json

Shared with the notebooks: 4-bit NF4 loading with double quantization and float16 compute,
sdpa attention, the pad token, the chat template, and sampling at temperature 0.1, top-p 0.9,
repetition penalty 1.1. Per mode, as in the notebooks: QLoRA (notebooks/04) truncates prompts
at 768 tokens and generates 400 tokens; ICL (notebooks/03) puts the eval row's system message,
then the five demo turns, then the question, truncates at 2048 and generates 300 (we allow 4096: no Llama prompt exceeds 2048,
but 59 of 128 Qwen ICL prompts do, and right truncation would cut off the question); CoT
(notebooks/03b) appends the scaffold to the system message and generates 1024. Probes ask one
short question with no system message and decode greedily.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

# BASE_MODEL selects a second model for the reproduction; Llama is the default and the original.
MODEL_ID = os.environ.get("BASE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
COMPUTE = getattr(torch, os.environ.get("COMPUTE_DTYPE", "float16"))
REMOTE = {"trust_remote_code": True} if os.environ.get("REMOTE_CODE") == "1" else {}
COT_SCAFFOLD = (
    "\n\nBefore your final answer, reason step-by-step:\n"
    "Step 1: Compare the two teams' squad goal output. Which is higher and by how much?\n"
    "Step 2: Compare the quality of each team's top scorer.\n"
    "Step 3: Compare defensive stats (tackles, clean sheets, defensive rating).\n"
    "Step 4: Identify any conflicts between these signals and weigh them.\n"
    "Step 5: Based on the above, predict the outcome.\n\n"
    "After your reasoning, conclude in EXACTLY this format on separate lines:\n"
    "Prediction: <home_win|away_win|draw>\n"
    "Score: <home_goals>-<away_goals>\n"
    "Reasoning: <one sentence summary>\n"
    "Keep your step-by-step reasoning concise (2-3 sentences per step) so you have room for the conclusion."
)
# ENABLE_THINKING=0 turns off Qwen3's thinking block in the chat template; unset, nothing is passed (the default).
CHAT_KW = {"enable_thinking": False} if os.environ.get("ENABLE_THINKING") == "0" else {}
# MERGE_SYSTEM=1 puts the system text at the top of the first user turn, for chat templates without a system role
# (Gemma); ATTN overrides the attention implementation (Gemma-2: eager). Unset, nothing changes.
MERGE_SYSTEM = os.environ.get("MERGE_SYSTEM") == "1"
ATTN = os.environ.get("ATTN", "sdpa")


def merge_system(msgs):
    if not MERGE_SYSTEM or msgs[0]["role"] != "system":
        return msgs
    return [{"role": "user", "content": msgs[0]["content"] + "\n\n" + msgs[1]["content"]}] + msgs[2:]


# Pad tokens to try before <unk>: Llama-3.1's reserved pad, then a reserved token for Meta-Llama-3, which has neither.
PADS = ("<|finetune_right_pad_id|>", "<|reserved_special_token_0|>")
# PROBE_TOKENS gives probes more room (the "who won?" probe and Llama-2, which restates the question first).
MODE = {"qlora": (768, 400), "base": (768, 400), "icl": (4096, 300), "cot": (2048, 1024),
        "probe": (2048, int(os.environ.get("PROBE_TOKENS", 24))), "rawprobe": (2048, int(os.environ.get("PROBE_TOKENS", 24)))}
# rawprobe: the probe question as plain text for a pretrained model with no chat template, after one worked example
# in the same form from the 2006 World Cup, which is in none of our sets.
RAW_EXAMPLE = {
    "score": ("What was the final score of Germany vs Italy at the 2006 FIFA World Cup (Semi-finals, Westfalenstadion)? "
              "Answer with the score only, Germany's goals first, in the form h-a.", "0-2"),
    "winner": ("Who won Germany vs Italy at the 2006 FIFA World Cup (Semi-finals, Westfalenstadion)? A match decided by a "
               "penalty shoot-out counts as a draw. Answer with only the winning team's name, or only the word draw.", "Italy"),
}


def build(sample, mode, demos):
    if mode in ("qlora", "base"):
        return sample["messages"][:2]
    if mode == "icl":
        anon = bool(sample["metadata"].get("anonymized"))
        msgs = [sample["messages"][0]]
        for user, assistant in demos["anon" if anon else "named"]:
            msgs += [{"role": "user", "content": user["content"]}, {"role": "assistant", "content": assistant["content"]}]
        return msgs + [sample["messages"][1]]
    if mode == "cot":
        return [{"role": "system", "content": sample["messages"][0]["content"] + COT_SCAFFOLD}, sample["messages"][1]]
    return sample["messages"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(MODE), default="qlora")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--demos", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--prefill", default="", help="text that starts the assistant turn (probes only)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    max_len, max_new = MODE[args.mode]
    # MAX_NEW and REP_PENALTY override the token limit and the repetition penalty (round 15's decoding check); unset,
    # every run keeps the settings above.
    max_new = int(os.environ.get("MAX_NEW", max_new))

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, **REMOTE)
    if os.environ.get("CHAT_TEMPLATE"):
        tokenizer.chat_template = open(os.environ["CHAT_TEMPLATE"], encoding="utf-8").read()
    if tokenizer.pad_token is None or tokenizer.pad_token == tokenizer.eos_token:
        # Llama reserves this token for padding; models without it (Mistral) pad with <unk>.
        tokenizer.pad_token = next((t for t in PADS if t in tokenizer.get_vocab()), tokenizer.unk_token)
    tokenizer.padding_side = "right"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                             bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=COMPUTE)
    # NO_QUANT: COMPUTE_DTYPE weights placed on the card (the 4-bit path places them there itself)
    quant = {"dtype": COMPUTE, "device_map": {"": 0}} if os.environ.get("NO_QUANT") == "1" else {"quantization_config": bnb}
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **quant,
                                                 attn_implementation=ATTN, low_cpu_mem_usage=True, **REMOTE)
    print("loaded", type(model).__name__, "dtype", model.dtype, "rms_norm_eps", getattr(model.config, "rms_norm_eps", None), flush=True)
    if args.mode == "qlora":
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()
    demos = json.load(open(args.demos)) if args.demos else None

    rows = [json.loads(line) for line in open(args.prompts, encoding="utf-8")]
    if args.limit:
        rows = rows[: args.limit]
    gen = dict(max_new_tokens=max_new, repetition_penalty=float(os.environ.get("REP_PENALTY", 1.1)), pad_token_id=tokenizer.pad_token_id)
    if "<end_of_turn>" in tokenizer.get_vocab():
        # Gemma ends its turn with <end_of_turn>; Gemma-2's generation config stops only at <eos>, so answers ran on to
        # the token limit with extra turns. No other model has this token.
        eos = model.generation_config.eos_token_id
        gen["eos_token_id"] = sorted({*(eos if isinstance(eos, list) else [eos]), tokenizer.convert_tokens_to_ids("<end_of_turn>")})
    gen.update(dict(do_sample=False) if args.mode in ("probe", "rawprobe") else dict(do_sample=True, temperature=0.1, top_p=0.9))
    results, t0 = [], time.time()
    for i, sample in enumerate(rows):
        if args.mode == "rawprobe":
            q = sample["messages"][0]["content"]
            ex_q, ex_a = RAW_EXAMPLE["winner" if q.startswith("Who won") else "score"]
            text = f"Question: {ex_q}\nAnswer: {ex_a}\n\nQuestion: {q}\nAnswer:"
        else:
            text = tokenizer.apply_chat_template(merge_system(build(sample, args.mode, demos)), tokenize=False, add_generation_prompt=True,
                                                 **CHAT_KW)
        text += args.prefill
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=max_len, add_special_tokens=False).to("cuda")
        with torch.no_grad():
            out = model.generate(**inputs, **gen)
        resp = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        results.append({"sample_idx": sample.get("sample_idx", i), "is_anon": bool(sample["metadata"].get("anonymized")),
                        "fixture_id": sample["metadata"].get("fixture_id"), "raw_output": resp,
                        "n_new": int(out[0].shape[0] - inputs["input_ids"].shape[1])})
        if (i + 1) % 16 == 0:
            print(f"{i + 1}/{len(rows)} done, {time.time() - t0:.0f}s", flush=True)
    json.dump(results, open(args.out, "w"), indent=1, ensure_ascii=False)
    print(f"wrote {args.out}: {len(results)} answers in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
