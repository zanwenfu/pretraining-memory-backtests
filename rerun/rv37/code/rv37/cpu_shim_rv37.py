"""Round rv37 free dry run: run the real, unchanged GPU programs (code/r19_audit.py, code/rv37/rv37_forms.py) on a CPU with a tiny
random model, to prove that rv37_forms.py scores exactly as r19_audit.py does before any GPU job.

    python cpu_shim_rv37.py --tokenizer HUB_ID SCRIPT [the script's arguments]

Patches, in this process only: torch's .cuda() and .to("cuda") stay on the CPU; AutoModelForCausalLM.from_pretrained returns a tiny
Llama-architecture model with random weights (seed 37, float32, 2 layers, width 64) on the given tokenizer's vocabulary, ignoring
the 4-bit settings; AutoTokenizer.from_pretrained loads the named tokenizer from the offline cache. Nothing else changes: prompts,
answer spans, padding, the forward passes and the files written are the programs' own.
"""
import runpy
import sys

import torch
import transformers


def main():
    a = sys.argv[1:]
    assert a[0] == "--tokenizer"
    tok_id, script, rest = a[1], a[2], a[3:]
    real_tok = transformers.AutoTokenizer.from_pretrained
    tok = real_tok(tok_id)
    vocab = len(tok)

    def fake_model(*args, **kw):
        torch.manual_seed(37)
        cfg = transformers.LlamaConfig(vocab_size=vocab, hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4,
                                       num_key_value_heads=4, max_position_embeddings=1024, pad_token_id=None,
                                       bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id)
        m = transformers.LlamaForCausalLM(cfg).float().eval()
        m.config._attn_implementation = "sdpa"
        return m

    transformers.AutoModelForCausalLM.from_pretrained = staticmethod(fake_model)
    transformers.AutoTokenizer.from_pretrained = staticmethod(lambda *x, **k: real_tok(tok_id))
    torch.Tensor.cuda = lambda self, *x, **k: self
    _to = torch.Tensor.to
    torch.Tensor.to = lambda self, *x, **k: self if (x and x[0] == "cuda") else _to(self, *x, **k)
    _bto = transformers.BatchEncoding.to
    transformers.BatchEncoding.to = lambda self, dev, *x, **k: self if dev == "cuda" else _bto(self, dev, *x, **k)
    sys.argv = [script] + rest
    sys.path.insert(0, str(__import__("pathlib").Path(script).resolve().parent))
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
