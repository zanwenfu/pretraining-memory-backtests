"""Round rv24, the real-sbatch test of the queue (audit R1): run the real answer code under the real Python with the model call stubbed.
No GPU, no model weights; the tokenizer, the chat template and the prompts are the real ones.

    venv/bin/python code/rv24/stub_model.py code/rv17/eval_one_start.py --mode ... --prompts ... --out ...

Before the answer code runs, the model loader returns a stand-in whose generate() appends a fixed answer to the prompt's tokens, the adapter
loader returns the model unchanged (after reading the adapter's config), and moving the tokens to the card does nothing. At exit one JSON
line is appended to $STUBLOG: the interpreter, the environment the process got, the model and loader settings the code asked for (compute
type, attention), the adapter and the base model it names, the generation settings, and the first prompt's leading tokens (how many
start tokens it has).
"""
import atexit
import json
import os
import runpy
import sys

ENV0 = sorted(os.environ)  # before torch's import, which sets TORCHINDUCTOR_CACHE_DIR itself
import peft
import torch
import transformers
from transformers import GenerationConfig
from transformers.tokenization_utils_base import BatchEncoding

ANSWER = "Prediction: home_win\nScore: 2-1\nReasoning: stand-in answer."
SETTINGS = ("BASE_MODEL", "COMPUTE_DTYPE", "ENABLE_THINKING", "MERGE_SYSTEM", "ATTN", "PROBE_TOKENS", "MAX_NEW", "REP_PENALTY")
rec = {"exe": sys.executable, "argv": sys.argv[1:], "transformers": transformers.__version__, "env_keys": ENV0, "env_keys_after_imports": sorted(os.environ),
       "settings": {k: os.environ[k] for k in SETTINGS if k in os.environ},
       "hf": {k: os.environ.get(k) for k in ("HF_HUB_CACHE", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_TOKEN")}, "generate_calls": 0}


class Stand:
    def __init__(self, model_id, kw):
        q = kw.get("quantization_config")
        rec["model"] = {"id": model_id, "attn_implementation": kw.get("attn_implementation"),
                        "compute_dtype": str(getattr(q, "bnb_4bit_compute_dtype", None)), "load_in_4bit": getattr(q, "load_in_4bit", None)}
        try:
            self.generation_config = GenerationConfig.from_pretrained(model_id)
        except OSError:
            self.generation_config = GenerationConfig()
        self.tok = transformers.AutoTokenizer.from_pretrained(model_id)

    def eval(self):
        return self

    def generate(self, input_ids=None, attention_mask=None, **gen):
        if not rec["generate_calls"]:
            ids = input_ids[0].tolist()
            bos = self.tok.bos_token_id
            rec["gen"] = {k: (v if isinstance(v, (int, float, bool, list, type(None))) else str(v)) for k, v in gen.items()}
            rec["first_ids"] = ids[:4]
            rec["bos_id"] = bos
            rec["leading_bos"] = next((i for i, t in enumerate(ids) if t != bos), len(ids)) if bos is not None else None
            rec["prompt_tokens"] = len(ids)
        rec["generate_calls"] += 1
        tail = torch.tensor([self.tok(ANSWER, add_special_tokens=False)["input_ids"]], dtype=input_ids.dtype)
        return torch.cat([input_ids, tail], dim=1)


def load_model(model_id, *a, **kw):
    return Stand(model_id, kw)


def load_adapter(model, path, *a, **kw):
    cfg = json.load(open(os.path.join(path, "adapter_config.json")))
    rec["adapter"] = {"path": path, "base": cfg.get("base_model_name_or_path")}
    return model


@atexit.register
def write():
    with open(os.environ["STUBLOG"], "a") as f:
        f.write(json.dumps(rec) + "\n")


transformers.AutoModelForCausalLM.from_pretrained = load_model
peft.PeftModel.from_pretrained = load_adapter
BatchEncoding.to = lambda self, *a, **kw: self
code, sys.argv = sys.argv[1], sys.argv[1:]
rec["code"] = code
runpy.run_path(code, run_name="__main__")
