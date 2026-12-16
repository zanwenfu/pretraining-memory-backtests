"""Train one QLoRA adapter exactly as notebooks/04 cells 10-13 did.

Two library changes since the notebook ran: warm-up is given as warmup_steps=0.1 (a ratio,
as warmup_ratio=0.1 was), and the optimizer is pinned to adamw_torch, the old default.

    python train_adapter.py --train DATA/train_n192.jsonl --eval DATA/eval.jsonl --out RUNS/n192_s42 --seed 42
"""
from __future__ import annotations

import argparse
import json
import os

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

# BASE_MODEL selects a second model for the reproduction; Llama is the default and the original.
MODEL_ID = os.environ.get("BASE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
COMPUTE = getattr(torch, os.environ.get("COMPUTE_DTYPE", "float16"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=float, default=3)
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "adapter_model.safetensors")):
        print("adapter exists; skipping")
        return
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    if tokenizer.pad_token is None or tokenizer.pad_token == tokenizer.eos_token:
        # Llama reserves this token for padding; models without it (Mistral) pad with <unk>.
        # Meta-Llama-3 has neither: it pads with a reserved token.
        pads = ("<|finetune_right_pad_id|>", "<|reserved_special_token_0|>")
        tokenizer.pad_token = next((t for t in pads if t in tokenizer.get_vocab()), tokenizer.unk_token)
    assert tokenizer.pad_token_id != tokenizer.eos_token_id
    tokenizer.padding_side = "right"

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                             bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=COMPUTE)
    # MULTIMODAL=1 (Gemma-3, which loads as its image-text class): LoRA on the language model's layers only, and
    # use_cache is set on the config after loading, since that class does not take it as a keyword. Unset, as before.
    multimodal = os.environ.get("MULTIMODAL") == "1"
    targets = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05,
                             target_modules=rf".*language_model.*\.({'|'.join(targets)})" if multimodal else targets,
                             task_type=TaskType.CAUSAL_LM)
    cfg = SFTConfig(output_dir=args.out, max_length=768, packing=False, num_train_epochs=args.epochs,
                    per_device_train_batch_size=1, gradient_accumulation_steps=16, gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False}, learning_rate=2e-4,
                    lr_scheduler_type="cosine", warmup_steps=0.1, optim="adamw_torch", weight_decay=0.01, max_grad_norm=1.0,
                    eval_strategy="epoch", fp16=False, bf16=False, logging_strategy="steps", logging_steps=5,
                    report_to="none", save_strategy="no", push_to_hub=False, seed=args.seed)

    train_ds = load_dataset("json", data_files=args.train, split="train")
    eval_ds = load_dataset("json", data_files=args.eval, split="train")
    if os.environ.get("MERGE_SYSTEM") == "1":
        # Chat templates without a system role (Gemma): the system text goes at the top of the user turn, as in eval_adapter.py.
        def merge(ex):
            m = ex["messages"]
            if m[0]["role"] == "system":
                m = [{"role": "user", "content": m[0]["content"] + "\n\n" + m[1]["content"]}] + m[2:]
            return {"messages": m}
        train_ds, eval_ds = train_ds.map(merge), eval_ds.map(merge)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, quantization_config=bnb, attn_implementation=os.environ.get("ATTN", "sdpa"),
                                                 dtype=COMPUTE, low_cpu_mem_usage=True, **({} if multimodal else {"use_cache": False}))
    if multimodal:
        model.config.use_cache = False
        model.config.get_text_config().use_cache = False
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=eval_ds,
                         peft_config=peft_config, processing_class=tokenizer)
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.model.config.use_cache = True
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    with open(os.path.join(args.out, "trainer_log.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2, default=str)
    print("saved", args.out)


if __name__ == "__main__":
    main()
