"""Round rv47: the model table and the one tokenizer loader that training and answering share (so the trained text and the scored
text are tokenized the same way). Revisions are rv45's (rerun/rv45/code/rv45/probe_rv45.py, MODELS), the cluster cache's pinned
snapshots. Imports transformers only inside load_tokenizer.

Cards (review M4): every model runs on an RTX A5000 (24 GB) except Mistral-Small-24B, which runs every job (pilot, batches, retry)
on an RTX A6000 (48 GB), one card model for all its versions and seeds so its contrasts stay within one card model.
"""
from __future__ import annotations

SEVEN = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MODELS = {
    "l3b": {"hub": "meta-llama/Meta-Llama-3-8B", "rev": "8cde5ca8380496c9a6cc7ef3a8b46a0372a1d920", "remote": False, "attn": "sdpa",
            "lora": SEVEN, "fix_regex": None, "pad_added": None, "card": "a5000", "greedy_batch": 16, "main": True},
    "l31b": {"hub": "meta-llama/Llama-3.1-8B", "rev": "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b", "remote": False, "attn": "sdpa",
             "lora": SEVEN, "fix_regex": None, "pad_added": None, "card": "a5000", "greedy_batch": 16, "main": True},
    "mi": {"hub": "mistralai/Mistral-7B-v0.3", "rev": "caa1feb0e54d415e2df31207e5f4e273e33509b1", "remote": False, "attn": "sdpa",
           "lora": SEVEN, "fix_regex": None, "pad_added": None, "card": "a5000", "greedy_batch": 16, "main": True},
    "q7b": {"hub": "Qwen/Qwen2.5-7B", "rev": "d149729398750b98c0af14eb82c78cfe92750796", "remote": False, "attn": "sdpa",
            "lora": SEVEN, "fix_regex": None, "pad_added": None, "card": "a5000", "greedy_batch": 16, "main": True,
            "pad_existing": "<|fim_pad|>"},
    "mn": {"hub": "mistralai/Mistral-Nemo-Base-2407", "rev": "a4477a2f977929a969745b69bbd62e03043551a5", "remote": False, "attn": "sdpa",
           "lora": SEVEN, "fix_regex": True, "pad_added": None, "card": "a5000", "greedy_batch": 16, "main": True},
    "ms": {"hub": "mistralai/Mistral-Small-24B-Base-2501", "rev": "b0a2e4ed093c26997495ae625528f81ea04b749f", "remote": False,
           "attn": "sdpa", "lora": SEVEN, "fix_regex": True, "pad_added": None, "card": "a6000", "greedy_batch": 16, "main": True},
    "f24": {"hub": "Diamegs/PIT-4B-FT-202412", "rev": "c82f0c11e583b5a95202ccf1ecba09ab8463c75a", "remote": True, "attn": "eager",
            "lora": ("c_q", "c_k", "c_v", "c_proj", "c_fc"), "fix_regex": None, "pad_added": "<|pad|>", "card": "a5000",
            "greedy_batch": 1, "main": False},
}
MAIN = tuple(t for t, m in MODELS.items() if m["main"])
PADS = ("<|finetune_right_pad_id|>", "<|reserved_special_token_0|>")


def load_tokenizer(tag, path):
    """The tokenizer as train_adapter.py set it up (pad: Llama's reserved pad token, else <unk>; never the end token), with rv45's
    fix_mistral_regex for Mistral-Nemo and Mistral-Small, PIT's own code and added pad token (rv39 changes 1 and 5), and Qwen2.5-7B
    base's <|fim_pad|> (its own pad is its end token and it has no <unk>; train_adapter.py's rule would leave no pad). Training uses
    batch 1, so no pad token enters a training text; answering masks pads."""
    from transformers import AutoTokenizer
    m = MODELS[tag]
    kw = {}
    if m["remote"]:
        kw["trust_remote_code"] = True
    if m["fix_regex"] is not None:
        kw["fix_mistral_regex"] = m["fix_regex"]
    tok = AutoTokenizer.from_pretrained(path, **kw)
    if m["pad_added"]:
        tok.add_special_tokens({"pad_token": m["pad_added"]})
    elif m.get("pad_existing"):  # Qwen2.5-7B base: its pad token is its end token, and it has no <unk>; an unused special token pads
        if m["pad_existing"] not in tok.get_vocab():
            raise SystemExit(f"REFUSED: {tag}: {m['pad_existing']} is not in the vocabulary")
        tok.pad_token = m["pad_existing"]
    elif tok.pad_token is None or tok.pad_token == tok.eos_token:
        tok.pad_token = next((t for t in PADS if t in tok.get_vocab()), tok.unk_token)
    if tok.pad_token is None or tok.pad_token_id == tok.eos_token_id:
        raise SystemExit(f"REFUSED: {tag}: no pad token distinct from the end token")
    tok.padding_side = "right"
    return tok
