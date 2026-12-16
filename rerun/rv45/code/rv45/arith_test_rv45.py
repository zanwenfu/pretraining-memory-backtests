"""Round rv45, the precision change (Dec 8, 2026; notes/predictions_rv45_finance_probe.md, "The precision change"): the arithmetic
self-test on tiny random models, on the CPU (free; no weights are read, only the cached tokenizers and PIT's own code from its pinned copy).

    RV45_DEVICE=cpu python arith_test_rv45.py --prompts data/prompts_rv45

For each architecture the round loads (Llama, Qwen2, Mistral, OLMo-2 through transformers; PIT through its own code), on the dry-run
set D's first item's real rows (probe_rv45's own row building):
  1. a bfloat16 model widened by probe_rv45.float32_arithmetic gives the same span log-probabilities as a float32 copy of the same
     weights (largest difference at most 1e-6), and probe_rv45.check_arithmetic passes on it;
  2. score_pass's logits at the kept positions give the same span log-probabilities as the full logits, and the padded pass equals one
     row at a time (each at most 1e-4: float32 rounding of sums near 60 is about 1e-5);
  3. broken on purpose: the bfloat16 model left as it is, and the widened model with its embedding's widening removed, are refused (15).
And for a 4-bit tiny Llama (bitsandbytes on the CPU) loaded by probe_rv45.load_model: every 4-bit layer computes in float32, none uses
bitsandbytes' bfloat16-only CPU kernel, and the check passes; broken on purpose, a 4-bit layer allowed that kernel again, and a 4-bit
layer set back to bfloat16 compute, are each refused (15).
Prints one PASS or FAIL line per case and "ARITH SELFTEST PASSES" or "ARITH SELFTEST FAILS" (exit 0 or 1).
"""
import argparse
import copy
import os
import sys
import tempfile

os.environ["RV45_DEVICE"] = "cpu"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import probe_rv45 as P  # noqa: E402


def refused(f):
    """The exit code if f() exits, else None."""
    try:
        f()
    except SystemExit as e:
        return e.code
    return None


def randomize(m, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            if p.dim() == 1:
                p.copy_(1.0 + 0.1 * torch.randn(p.shape, generator=g))
            else:
                p.copy_(0.08 * torch.randn(p.shape, generator=g))
    return m


def lps(model, tok, rows, bl):
    return [o["lp"] for o in P.score_pass(model, tok, rows, bl)[0]]


def full_lps(model, tok, rows):
    """The span log-probabilities from the whole logits matrix (no logits_to_keep), for the kept-positions check."""
    import torch
    L = max(len(r["ids"]) for r in rows)
    ids = torch.full((len(rows), L), tok.pad_token_id)
    att = torch.zeros((len(rows), L), dtype=torch.long)
    for j, r in enumerate(rows):
        ids[j, :len(r["ids"])] = torch.tensor(r["ids"])
        att[j, :len(r["ids"])] = 1
    with torch.no_grad():
        lg = model(input_ids=ids, attention_mask=att, use_cache=False).logits
    return [float(torch.log_softmax(lg[j, r["k"] - 1:r["n"] - 1], -1).gather(1, ids[j, r["k"]:r["n"]][:, None]).sum())
            for j, r in enumerate(rows)]


def mx(a, b):
    return max(abs(x - y) for x, y in zip(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    a = ap.parse_args()
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig, MistralConfig, Olmo2Config, Qwen2Config
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
    res = {}
    it = P.read_set(a.prompts, "D")[0]
    prompt = P.prompt_of(it["examples"], it["q"]["real"])
    hf_tok = P.load_tokenizer(P.model_dir("mi"))  # Mistral-7B v0.3's tokenizer (32,768 tokens) for the four library architectures
    pit_path = P.model_dir("f18")
    pit_tok = P.load_tokenizer(pit_path, remote=True)
    common = dict(hidden_size=64, intermediate_size=128, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=1024, tie_word_embeddings=False)
    archs = [("llama", LlamaConfig, hf_tok), ("qwen2", Qwen2Config, hf_tok), ("mistral", MistralConfig, hf_tok),
             ("olmo2", Olmo2Config, hf_tok), ("pit", None, pit_tok)]
    for k, (name, C, tok) in enumerate(archs):
        blank = P.blank_ref(tok, it["examples"])
        bl = len(blank["ids"])
        rows = [r for r in P.rows_of(tok, it, blank) if r["ver"] == "real"][:12]
        if C is None:
            cfg = AutoConfig.from_pretrained(pit_path, trust_remote_code=True)
            cfg.n_layer, cfg.n_embd, cfg.n_head = 2, 64, 4
            m = AutoModelForCausalLM.from_config(cfg, trust_remote_code=True, attn_implementation="eager")
        else:
            cfg = C(vocab_size=len(tok), pad_token_id=tok.pad_token_id, **common)
            m = AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa")
        m = randomize(m, 100 + k).to(torch.bfloat16).eval()
        ref = copy.deepcopy(m).float()  # a float32 copy of the same (bfloat16-valued) weights
        w = copy.deepcopy(m)
        n = P.float32_arithmetic(w)
        lw, lr = lps(w, tok, rows, bl), lps(ref, tok, rows, bl)
        d = mx(lw, lr)
        res[f"{name}: widened bfloat16 equals a float32 copy (max {d:.2e}; widened {n['linear_widened']} linear, "
            f"{n['embedding_widened']} embedding, {n['params_cast']} parameters cast; stored {n['stored_dtypes']})"] = d <= 1e-6
        ck = refused(lambda: P.check_arithmetic(w, tok, rows, bl, prompt))
        res[f"{name}: check_arithmetic passes on the widened model"] = ck is None
        # rv45 review major 6: the memory check's longest greedy batch (greedy_prompts_longest, free_cache, greedy) runs on every
        # architecture, at the probe's greedy batch size (PIT one at a time)
        gb = 1 if name == "pit" else 4
        gp = P.greedy_prompts_longest(tok, P.read_set(a.prompts, "D"), gb)
        P.free_cache()
        gg = P.greedy(w, tok, gp, gb, max_new=3)
        res[f"{name}: the memory check's longest greedy batch runs ({len(gp)} prompts)"] = len(gg) == len(gp) == gb and \
            all(len(P.ids_of(tok, gp[0])) >= len(P.ids_of(tok, x)) for x in gp)
        d2 = mx(lw, full_lps(w, tok, rows))
        res[f"{name}: kept positions equal the full logits (max {d2:.2e})"] = d2 <= 1e-4
        single = [P.score_pass(w, tok, [r], bl)[0][0]["lp"] for r in rows]
        d3 = mx(lw, single)
        res[f"{name}: padded pass equals one row at a time in float32 (max {d3:.2e})"] = d3 <= 1e-4
        res[f"{name}: broken on purpose, the bfloat16 model left as it is, refused"] = refused(
            lambda: P.check_arithmetic(m, tok, rows, bl, prompt)) == 15
        w2 = copy.deepcopy(m)
        P.float32_arithmetic(w2)
        for e in w2.modules():
            if isinstance(e, torch.nn.Embedding):
                e._forward_hooks.clear()
        res[f"{name}: broken on purpose, the embedding's widening removed, refused"] = refused(
            lambda: P.check_arithmetic(w2, tok, rows, bl, prompt)) == 15
    # 4-bit (bitsandbytes on the CPU), through the probe's own load_model
    tok = hf_tok
    blank = P.blank_ref(tok, it["examples"])
    bl = len(blank["ids"])
    rows = [r for r in P.rows_of(tok, it, blank) if r["ver"] == "real"][:12]
    cfg = LlamaConfig(vocab_size=len(tok), pad_token_id=tok.pad_token_id, **common)
    m = randomize(AutoModelForCausalLM.from_config(cfg, attn_implementation="sdpa"), 7).to(torch.bfloat16).eval()
    with tempfile.TemporaryDirectory() as td:
        m.save_pretrained(td)
        q, n = P.load_model(td, True, "bfloat16", "sdpa", False)
        res[f"4-bit llama: every 4-bit layer set to float32 ({n['linear4bit_float32']} layers; stored {n['stored_dtypes']})"] = \
            n["linear4bit_float32"] > 0
        ck = refused(lambda: P.check_arithmetic(q, tok, rows, bl, prompt))
        res["4-bit llama: check_arithmetic passes"] = ck is None
        lq = lps(q, tok, rows, bl)
        res["4-bit llama: finite log-probabilities"] = all(abs(x) < 1e30 for x in lq)
        import bitsandbytes as bnb
        l4s = [x for x in q.modules() if isinstance(x, bnb.nn.Linear4bit)]
        res[f"4-bit llama: no 4-bit layer uses bitsandbytes' bfloat16-only CPU kernel (AVX512-BF16 on this CPU: "
            f"{bool(bnb.functional.has_avx512bf16())})"] = not any(
            getattr(x, "support_avx512bf16_for_cpu", False) or getattr(x.weight.quant_state, "packing_format_for_cpu", False) for x in l4s)
        l4s[1].support_avx512bf16_for_cpu = True
        res["4-bit llama: broken on purpose, one 4-bit layer allowed the bfloat16 CPU kernel again, refused"] = refused(
            lambda: P.check_arithmetic(q, tok, rows, bl, prompt)) == 15
        l4s[1].support_avx512bf16_for_cpu = False
        l4 = l4s[0]
        l4.compute_dtype = torch.bfloat16
        if hasattr(l4, "compute_type_is_set"):
            l4.compute_type_is_set = True
        res["4-bit llama: broken on purpose, one 4-bit layer back to bfloat16 compute, refused"] = refused(
            lambda: P.check_arithmetic(q, tok, rows, bl, prompt)) == 15
    bad = [k for k, v in res.items() if v is not True]
    for k, v in res.items():
        print(("PASS " if v is True else "FAIL ") + k, flush=True)
    print("ARITH SELFTEST", "PASSES" if not bad else f"FAILS ({len(bad)} of {len(res)})", flush=True)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
