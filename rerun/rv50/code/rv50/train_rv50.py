"""Round rv50: train one QLoRA adapter (notes/predictions_rv50_cpi_skill.md, "Training").

rv50 (a copy of rv47's rerun/rv47/code/rv47/train_rv47.py, md5 84761e232b558c9d3212827935c387db) changes ONE setting: one epoch, not
three (--epochs defaults to 1; the design notes/design_rv50_cpi_skill_dec14.md, change 2: rv47's 1999 evaluation loss was lowest after
the first epoch in all six main models and rose after). The data are 1,200 rows (600 months, year shown and hidden), so one epoch is
75 optimizer steps of 16 rows; the evaluation loss is logged once, at the end. Everything below is rv47's text, unchanged.

A copy of the football training script rerun/code/train_adapter.py (md5 a0df64506cc6f1cc324b0ad097b87cf4; football's settings: 4-bit
NF4 with double quantisation, LoRA rank 16, alpha 32, dropout 0.05 on the seven projections, AdamW (adamw_torch), learning rate 2e-4,
cosine schedule, warm-up 0.1 of the steps, weight decay 0.01, gradient clip 1.0, batch 1 with 16 accumulated, 3 epochs, at most 768
tokens, gradient checkpointing, evaluation each epoch, nothing saved before the end). Every change from it:
  1. Plain text, no chat template: each row is {"prompt": ..., "completion": " 3.2\\n"} (TRL's prompt-completion form), and the loss
     covers the completion only (completion_only_loss=True, set explicitly; TRL appends the end token to the completion). Review
     minor 8: the CPU dry run reads the trainer's own prepared ids and label mask (--capture) and checks them against the scorer's span.
  2. The tokenizer is loaded by tok_rv50.load_tokenizer(tag, path), the same function the answer script uses (Mistral-Nemo and
     Mistral-Small with fix_mistral_regex=True, as rv45 scored them; the pad token rule of train_adapter.py; PIT-4B: its own code and
     an added pad token <|pad|>, rv39's change 5).
  3. Compute type bfloat16 for every model (review minor 8: football used float16 for Llama and Qwen instruct models; here the base
     models' stored weights are bfloat16, and float16 risks overflow in Qwen2.5 and Mistral-Small), given by COMPUTE_DTYPE from the job.
  4. PIT-4B (tag f24): its own code (trust_remote_code), LoRA on c_q, c_k, c_v, c_proj, c_fc (rv39's change 2), eager attention.
     NO_QUANT=1, the registered fallback if its custom code cannot load in 4-bit at the CPU dry run: unquantised bfloat16 weights.
  5. MEM_FALLBACK=1, the one registered retry for Mistral-Small after an out-of-memory at the card (review M4): the paged 8-bit AdamW
     optimizer, and the input and output embeddings (frozen) cast back to bfloat16 after the trainer's preparation.
  6. The seed is also given to the data order (TRL's sampler uses args.seed; unchanged) and printed; the peak card memory, the step
     losses and the evaluation losses are written to trainer_log.json (as before) and train_meta.json (new).
  7. --capture FILE (CPU dry run only): build the trainer exactly as for training, write the prepared ids, completion masks and the
     collator's labels of every row to FILE, and stop before the first step. --tiny makes the model a 2-layer random stand-in of the
     same vocabulary (the tokenizer and TRL's preparation are the real ones).
  8. --max-steps N and --cpu-check (CPU dry run only; review 2, M6): stop after N optimizer steps of one row each (no accumulation);
     on the CPU, NO_QUANT=1 is allowed for every model (the second try when bitsandbytes' CPU backend cannot train in 4-bit).
The 1999 evaluation loss is logged only; it never chooses a checkpoint (save_strategy "no", the end weights are saved).

    python train_rv50.py --tag TAG --model DIR --train FILE --eval FILE --out DIR --seed S [--capture FILE [--tiny]] [--max-steps N]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tok_rv50  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=sorted(tok_rv50.MODELS))
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--eval", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=float, default=1)  # rv50: one epoch
    ap.add_argument("--capture", default=None)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--cpu-check", action="store_true")
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "adapter_model.safetensors")):
        print("adapter exists; skipping")
        return
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, TaskType
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    spec = tok_rv50.MODELS[args.tag]
    compute = getattr(torch, os.environ.get("COMPUTE_DTYPE", "bfloat16"))
    if compute != torch.bfloat16:
        raise SystemExit("REFUSED: rv50 trains in bfloat16 compute (COMPUTE_DTYPE)")
    remote = {"trust_remote_code": True} if spec["remote"] else {}
    tokenizer = tok_rv50.load_tokenizer(args.tag, args.model)
    assert tokenizer.pad_token_id != tokenizer.eos_token_id
    tokenizer.padding_side = "right"
    no_quant = os.environ.get("NO_QUANT") == "1"
    if no_quant and args.tag != "f24" and torch.cuda.is_available():
        raise SystemExit("REFUSED: on the card NO_QUANT is PIT-4B's registered fallback only (the CPU check may use it for any model)")
    if args.cpu_check and torch.cuda.is_available():
        raise SystemExit("REFUSED: --cpu-check is for the CPU dry run only")
    mem_fb = os.environ.get("MEM_FALLBACK") == "1"
    if mem_fb and args.tag != "ms":
        raise SystemExit("REFUSED: MEM_FALLBACK is Mistral-Small's registered retry only")
    peft_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=list(spec["lora"]), task_type=TaskType.CAUSAL_LM)
    cfg = SFTConfig(output_dir=args.out, max_length=768, packing=False, num_train_epochs=args.epochs,
                    per_device_train_batch_size=1, gradient_accumulation_steps=1 if args.cpu_check else 16, gradient_checkpointing=True,
                    gradient_checkpointing_kwargs={"use_reentrant": False}, learning_rate=2e-4,
                    lr_scheduler_type="cosine", warmup_steps=0.1, optim="paged_adamw_8bit" if mem_fb else "adamw_torch",
                    weight_decay=0.01, max_grad_norm=1.0, eval_strategy="epoch", fp16=False, bf16=False, logging_strategy="steps",
                    logging_steps=5, report_to="none", save_strategy="no", push_to_hub=False, seed=args.seed,
                    completion_only_loss=True, max_steps=args.max_steps, use_cpu=not torch.cuda.is_available())
    train_ds = load_dataset("json", data_files=args.train, split="train")
    eval_ds = load_dataset("json", data_files=args.eval, split="train")
    for ds in (train_ds, eval_ds):
        if sorted(ds.column_names) != ["completion", "prompt"]:
            raise SystemExit(f"REFUSED: the rows must hold prompt and completion only, not {ds.column_names}")
    t0 = time.time()
    if args.tiny:  # the CPU capture's stand-in: the real tokenizer and TRL preparation, a 2-layer random model of the same vocabulary
        from transformers import LlamaConfig, LlamaForCausalLM
        model = LlamaForCausalLM(LlamaConfig(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                                             num_attention_heads=4, num_key_value_heads=4, max_position_embeddings=2048))
        peft_config = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["q_proj", "v_proj"], task_type=TaskType.CAUSAL_LM)
    else:
        kw = dict(attn_implementation=spec["attn"], dtype=compute, low_cpu_mem_usage=True, use_cache=False, **remote)
        if not no_quant:
            kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                                                           bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute)
        model = AutoModelForCausalLM.from_pretrained(args.model, **kw)
        if spec["pad_added"] and len(tokenizer) > model.get_input_embeddings().weight.shape[0]:
            raise SystemExit("REFUSED: the added pad token is outside the embedding (rv39 change 5 expects room)")
    print(f"LOAD SECONDS {time.time() - t0:.0f} tag {args.tag} quantized {not no_quant and not args.tiny} compute {compute} "
          f"seed {args.seed} mem_fallback {mem_fb}", flush=True)
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds, eval_dataset=eval_ds, peft_config=peft_config,
                         processing_class=tokenizer)
    if mem_fb:
        for emb in (trainer.model.get_input_embeddings(), trainer.model.get_output_embeddings()):
            if emb is not None and emb.weight.dtype == torch.float32:
                emb.weight.requires_grad_(False)
                emb.to(torch.bfloat16)
        print("MEM FALLBACK: paged 8-bit AdamW; embeddings and output layer in bfloat16 (frozen)", flush=True)
    if args.capture:
        rows = []
        for name, ds in (("train", trainer.train_dataset), ("eval", trainer.eval_dataset)):
            for i in range(len(ds)):
                r = ds[i]
                batch = trainer.data_collator([r])
                rows.append({"split": name, "i": i, "input_ids": list(map(int, r["input_ids"])),
                             "completion_mask": list(map(int, r.get("completion_mask", []))),
                             "labels": [int(x) for x in batch["labels"][0].tolist()]})
        json.dump({"tag": args.tag, "eos_id": tokenizer.eos_token_id, "pad_id": tokenizer.pad_token_id, "rows": rows}, open(args.capture, "w"))
        print(f"CAPTURE {len(rows)} rows -> {args.capture}", flush=True)
        return
    trainer.model.print_trainable_parameters()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t1 = time.time()
    trainer.train()
    secs = time.time() - t1
    trainer.model.config.use_cache = True
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    with open(os.path.join(args.out, "trainer_log.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=2, default=str)
    peak = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if torch.cuda.is_available() else None
    meta = {"tag": args.tag, "seed": args.seed, "train_seconds": round(secs, 1), "peak_gb": peak, "quantized": not no_quant,
            "compute": str(compute), "mem_fallback": mem_fb, "max_steps": args.max_steps, "lora_targets": list(spec["lora"])}
    json.dump(meta, open(os.path.join(args.out, "train_meta.json"), "w"))
    print(f"TRAIN PEAK GB {peak} seconds {secs:.0f}", flush=True)
    print("saved", args.out)


if __name__ == "__main__":
    main()
