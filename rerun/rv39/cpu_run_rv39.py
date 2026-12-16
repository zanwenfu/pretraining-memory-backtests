"""Round rv39's dry-run helper (CPU only; notes/predictions_rv39_pit_remedy.md, dry run items 4-7 and "with the switches off each copy
behaves as the original"): run one of the paper's programs, or one of rv39's copies, unchanged, on a CPU.

    python cpu_run_rv39.py SCRIPT [the script's arguments]

Before the script runs as __main__, four things are patched in the libraries (never in the script):
  - from_pretrained drops quantization_config and device_map, so the weights load unquantized on the CPU (4-bit NF4 needs the GPU);
  - BatchEncoding.to("cuda") and Tensor.cuda() stay on the CPU;
  - FORCE_IDS=[...] (optional): generate() is given a logits processor that forces these token ids, then token FORCE_FILL forever, so a
    stop rule can be seen to stop the answer (or not, then it runs to the token limit); every generate() call's keyword arguments, as the
    program passed them and as the model's generate() passed them on, go to FORCE_LOG;
  - CPU_SEED=N (optional): Python's, numpy's and torch's random state set to N before the program starts, so that two programs can be
    compared under the same random state (LoRA's random start is drawn before the trainer sets its own seed);
  - CAPTURE_TRAIN=FILE (optional): when the trainer starts, the first 4 tokenized training examples, the embedding's rows, the pad and
    end ids, the trainable parameter count and the LoRA-wrapped module names go to FILE, before training proceeds;
  - KW_LOG=FILE (optional; revision 4, third review M3): the model's from_pretrained keyword arguments, exactly as the program passed
    them, go to FILE, and the program stops there with exit 0, before any weight is read.
"""
import json
import os
import runpy
import sys

import torch
import transformers
from transformers.tokenization_utils_base import BatchEncoding

_fp = transformers.AutoModelForCausalLM.from_pretrained


def from_pretrained(*a, **k):
    if os.environ.get("KW_LOG"):
        q = k.get("quantization_config")
        rec = {key: (repr(v) if key != "quantization_config" else
                     {"load_in_4bit": getattr(q, "load_in_4bit", None), "compute_dtype": repr(getattr(q, "bnb_4bit_compute_dtype", None)),
                      "quant_type": getattr(q, "bnb_4bit_quant_type", None), "double_quant": getattr(q, "bnb_4bit_use_double_quant", None)})
               for key, v in k.items()}
        with open(os.environ["KW_LOG"], "w") as f:
            json.dump(rec, f)
        sys.exit(0)
    k.pop("quantization_config", None)
    k.pop("device_map", None)
    return _fp(*a, **k)


transformers.AutoModelForCausalLM.from_pretrained = from_pretrained
_to = BatchEncoding.to
BatchEncoding.to = lambda self, device, *a, **k: _to(self, "cpu" if str(device).startswith("cuda") else device, *a, **k)
torch.Tensor.cuda = lambda self, *a, **k: self

if os.environ.get("FORCE_IDS"):
    from transformers import LogitsProcessor, LogitsProcessorList
    from transformers.generation.utils import GenerationMixin

    FORCE = json.loads(os.environ["FORCE_IDS"])
    FILL = int(os.environ.get("FORCE_FILL", "1395"))

    class Force(LogitsProcessor):
        def __init__(self, start):
            self.start = start

        def __call__(self, input_ids, scores):
            k = input_ids.shape[1] - self.start
            t = FORCE[k] if k < len(FORCE) else FILL
            out = torch.full_like(scores, -float("inf"))
            out[:, t] = 0.0
            return out

    _gen = GenerationMixin.generate

    def generate(self, *a, **k):
        n = (k.get("input_ids") if k.get("input_ids") is not None else a[0]).shape[1]
        rec = {"class": type(self).__name__, "keys": sorted(k), "stopping_criteria": [type(s).__name__ for s in (k.get("stopping_criteria") or [])],
               "stop_sequences": [getattr(s, "sequences", None) for s in (k.get("stopping_criteria") or [])],
               "eos_token_id": k.get("eos_token_id", getattr(self.generation_config, "eos_token_id", None)),
               "max_new_tokens": k.get("max_new_tokens"), "do_sample": k.get("do_sample"), "temperature": k.get("temperature"),
               "top_p": k.get("top_p"), "repetition_penalty": k.get("repetition_penalty")}
        with open(os.environ["FORCE_LOG"], "a") as f:
            f.write(json.dumps(rec) + "\n")
        k["logits_processor"] = LogitsProcessorList([Force(n)])
        return _gen(self, *a, **k)

    GenerationMixin.generate = generate
    try:  # what the answer program itself passes (before the model's own generate() adds anything)
        import peft

        _pg = peft.PeftModelForCausalLM.generate

        def pgen(self, *a, **k):
            with open(os.environ["FORCE_LOG"], "a") as f:
                f.write(json.dumps({"class": "PeftModelForCausalLM (as the program called it)", "keys": sorted(k),
                                    "stopping_criteria": "stopping_criteria" in k, "stop_strings": "stop_strings" in k}) + "\n")
            return _pg(self, *a, **k)

        peft.PeftModelForCausalLM.generate = pgen
    except ImportError:
        pass

if os.environ.get("CAPTURE_TRAIN"):
    import trl

    _train = trl.SFTTrainer.train

    def train(self, *a, **k):
        ds = self.train_dataset
        tok = self.processing_class
        m = self.model
        names = sorted({n.rsplit(".", 1)[-1] for n, mod in m.named_modules() if hasattr(mod, "lora_A")})
        wrapped = sum(1 for n, mod in m.named_modules() if hasattr(mod, "lora_A"))
        rec = {"first4": [list(ds[i]["input_ids"]) for i in range(min(4, len(ds)))],
               "max_len": max(len(x) for x in ds["input_ids"]), "n": len(ds),
               "embedding_rows": int(m.get_input_embeddings().weight.shape[0]), "pad_id": tok.pad_token_id, "eos_id": tok.eos_token_id,
               "tokenizer_size": len(tok), "trainable": int(sum(p.numel() for p in m.parameters() if p.requires_grad)),
               "lora_module_kinds": names, "lora_modules": wrapped, "collator_pad": getattr(self.data_collator, "pad_token_id", None),
               "gradient_checkpointing": bool(self.args.gradient_checkpointing)}
        json.dump(rec, open(os.environ["CAPTURE_TRAIN"], "w"))
        return _train(self, *a, **k)

    trl.SFTTrainer.train = train

if os.environ.get("CPU_SEED"):  # the same random state before the program starts (LoRA's random start is drawn before the trainer seeds)
    import random

    import numpy as np
    random.seed(int(os.environ["CPU_SEED"]))
    np.random.seed(int(os.environ["CPU_SEED"]))
    torch.manual_seed(int(os.environ["CPU_SEED"]))

script, sys.argv = sys.argv[1], sys.argv[1:]
sys.path.insert(0, os.path.dirname(os.path.abspath(script)))
runpy.run_path(script, run_name="__main__")
