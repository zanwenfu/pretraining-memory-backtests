"""Round rv39, amendment 1 (notes/amendment_rv39_g0_fix_dec8.md): the CPU helper for G0's cause search and the free dry run that loads
each real PIT-4B vintage. CPU only; no GPU. It reads 4 training-pool questions (never an analysis match) and never a true score.

    python cpu_probe_rv39_a1.py diag TAG MODEL_DIR PROBE_A1 PROMPTS OUT.json [N=4]
    python cpu_probe_rv39_a1.py run PROBE_A1 [probe_rv39_a1.py's own arguments]

Patched in the libraries (never in the probe): Tensor.cuda() and BatchEncoding.to("cuda") stay on the CPU, and a device_map that names
card 0 is read as the CPU. Unlike cpu_run_rv39.py, quantization is KEPT: the 4-bit NF4 load runs through bitsandbytes' own CPU backend,
so the registered loading (4-bit NF4, double quantization, bfloat16 compute, the repository's own config) is what is measured.

diag: for one vintage, on the first N questions of PROMPTS, in the probe's plain form (r7_probe.py's worked example, no start token):
  - greedy answers (8 new tokens, repetition penalty 1.1, one question at a time), shown ONLY as their shape with every digit written
    '#', and the share that the reader's score pattern parses (T3's measure); loads: float32, bfloat16, 4-bit (the registered one);
    and, as causes to rule in or out, the same with the other vintage family's rms_norm_eps and with a start token (id 50256) in front;
  - the 36-score grid through probe_rv39_a1.grid_one, with the original end (END_IN_TEXT off: the blank line as token 628) and with
    amendment 1's end (on: 198 198): the median grid mass (T2's measure), in 4-bit and in bfloat16;
  - T5's measure: the median Spearman correlation of the 4-bit and the bfloat16 grids, with each end.
  No true score is read; the probabilities of single scores are not written.
"""
import importlib.util
import json
import math
import os
import re
import runpy
import statistics
import sys
import time

import torch
import transformers
from transformers.tokenization_utils_base import BatchEncoding

torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
_to = BatchEncoding.to
BatchEncoding.to = lambda self, device, *a, **k: _to(self, "cpu" if str(device).startswith("cuda") else device, *a, **k)
torch.Tensor.cuda = lambda self, *a, **k: self
_fp = transformers.AutoModelForCausalLM.from_pretrained


def from_pretrained(*a, **k):
    if k.get("device_map") in ({"": 0}, {"": "cuda"}, {"": "cuda:0"}):
        k["device_map"] = {"": "cpu"}
    m = _fp(*a, **k)
    print("  load:", {key: (repr(v) if key != "quantization_config" else "4-bit NF4 " + repr(getattr(v, "bnb_4bit_compute_dtype", None)))
                      for key, v in k.items()}, "-> embedding dtype", m.get_input_embeddings().weight.dtype, flush=True)
    return m


transformers.AutoModelForCausalLM.from_pretrained = from_pretrained
SCORE = re.compile(r"(\d+)\s*-\s*(\d+)")  # read_rv39.py's T3 pattern


def probe_module(path):
    spec = importlib.util.spec_from_file_location("probe_rv39_a1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def set_eps(model, eps):
    for m in model.modules():
        if hasattr(m, "rms_eps"):
            m.rms_eps = eps
    model.config.rms_norm_eps = eps


def greedy(model, tok, prompts, bos=False):
    """The probe's gen step for one question at a time; returns (shape with digits masked, parses)."""
    tok.padding_side = "left"
    out = []
    for p in prompts:
        enc = tok([p], return_tensors="pt", padding=True, add_special_tokens=True).to("cuda")
        if bos:
            one = torch.full((1, 1), 50256, dtype=enc["input_ids"].dtype)
            enc = {"input_ids": torch.cat([one, enc["input_ids"]], 1), "attention_mask": torch.cat([torch.ones_like(one), enc["attention_mask"]], 1)}
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=8, do_sample=False, repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        text = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        text = text.split("\n\nQuestion")[0].split("\nQuestion:")[0]
        out.append((re.sub(r"\d", "#", text), SCORE.search(text) is not None))
    return out


def grids(P, model, tok, prompts, intext):
    P.INTEXT = intext
    res = []
    for p in prompts:
        lp, _, mm = P.grid_one(model, tok, p, "\n\n", False, True, None)
        assert mm == 0, "prefix mismatch"
        res.append(lp)
    return res


def mass(lps):
    return [sum(math.exp(v) for v in lp) for lp in lps]


def diag(tag, model_dir, probe_path, prompts_path, out_path, n=4):
    os.environ.update(REMOTE_CODE="1", COMPUTE_DTYPE="bfloat16", ATTN="eager")
    P = probe_module(probe_path)
    rows = [json.loads(l) for l in open(prompts_path, encoding="utf-8")][:n]
    prompts = [f"Question: {P.EX_Q}\nAnswer: {P.EX_A}\n\nQuestion: {r['messages'][0]['content']}\nAnswer:" for r in rows]
    tok = transformers.AutoTokenizer.from_pretrained(model_dir, **P.REMOTE)
    if tok.pad_token is None or tok.pad_token == tok.eos_token:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else (tok.unk_token or tok.eos_token)
    # the end tokens as scored, each way (tokenizer only)
    s0 = prompts[0] + " 1-1"
    base = len(tok(s0)["input_ids"])
    P.INTEXT = False
    end_old = P.row_ids(tok, s0 + "\n\n", False, True)[base:]
    P.INTEXT = True
    end_new = P.row_ids(tok, s0 + "\n\n", False, True)[base:]
    R = {"tag": tag, "model_dir": model_dir, "prompts": prompts_path, "rows": [r["sample_idx"] for r in rows], "n": n,
         "end_ids_original": end_old, "end_ids_amended": end_new, "steps": {}}
    print(tag, "end ids original", end_old, "amended", end_new, flush=True)

    def step(name, fn):
        t0 = time.time()
        v = fn()
        R["steps"][name] = {"seconds": round(time.time() - t0, 1), **v}
        print(f"{name} ({time.time() - t0:.0f}s): {json.dumps(v)}", flush=True)
        json.dump(R, open(out_path + ".part", "w"), indent=1)

    def g_summary(gs):
        return {"shapes": [s for s, _ in gs], "parse_pct": 100 * sum(ok for _, ok in gs) / len(gs)}

    # A. float32, unquantized (the file's own dtype)
    m = transformers.AutoModelForCausalLM.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="eager",
                                                          low_cpu_mem_usage=True, **P.REMOTE).eval()
    eps0 = m.config.rms_norm_eps
    other = 0.0078125 if eps0 < 1e-3 else 1.1920928955078125e-07
    R["rms_norm_eps_config"], R["rms_norm_eps_other"] = eps0, other
    step("greedy_f32", lambda: g_summary(greedy(m, tok, prompts)))
    step("greedy_f32_bos", lambda: g_summary(greedy(m, tok, prompts, bos=True)))
    set_eps(m, other)
    step("greedy_f32_other_eps", lambda: g_summary(greedy(m, tok, prompts)))
    set_eps(m, eps0)
    # B. bfloat16, unquantized: T5's reference (probe_rv39.load(quantized=False) loads the same file with dtype bfloat16)
    m = m.to(torch.bfloat16)
    keep = {}
    step("greedy_bf16", lambda: g_summary(greedy(m, tok, prompts)))

    def bf_grids():
        keep["bf_old"], keep["bf_new"] = grids(P, m, tok, prompts, False), grids(P, m, tok, prompts, True)
        return {"mass_original_median": statistics.median(mass(keep["bf_old"])), "mass_amended_median": statistics.median(mass(keep["bf_new"])),
                "mass_original": mass(keep["bf_old"]), "mass_amended": mass(keep["bf_new"])}
    step("grid_bf16", bf_grids)
    del m
    # C. 4-bit NF4 with bfloat16 compute: the registered load (probe_rv39_a1.load(quantized=True)), on bitsandbytes' CPU backend
    m = P.load(model_dir, True)
    step("greedy_4bit", lambda: g_summary(greedy(m, tok, prompts)))

    def q4_grids():
        keep["q_old"], keep["q_new"] = grids(P, m, tok, prompts, False), grids(P, m, tok, prompts, True)
        t5o = [P.spearman(a, b) for a, b in zip(keep["q_old"], keep["bf_old"])]
        t5n = [P.spearman(a, b) for a, b in zip(keep["q_new"], keep["bf_new"])]
        fin = all(math.isfinite(v) for g in keep["q_old"] + keep["q_new"] for v in g)
        return {"mass_original_median": statistics.median(mass(keep["q_old"])), "mass_amended_median": statistics.median(mass(keep["q_new"])),
                "mass_original": mass(keep["q_old"]), "mass_amended": mass(keep["q_new"]), "finite": fin,
                "t5_original_median": statistics.median(t5o), "t5_amended_median": statistics.median(t5n), "t5_original": t5o, "t5_amended": t5n}
    step("grid_4bit", q4_grids)
    step("greedy_4bit_bos", lambda: g_summary(greedy(m, tok, prompts, bos=True)))
    set_eps(m, other)
    step("greedy_4bit_other_eps", lambda: g_summary(greedy(m, tok, prompts)))
    set_eps(m, eps0)
    os.replace(out_path + ".part", out_path)
    print("DIAG DONE", tag, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "diag":
        diag(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], int(sys.argv[7]) if len(sys.argv) > 7 else 4)
    elif sys.argv[1] == "run":
        script = sys.argv[2]
        sys.argv = [script] + sys.argv[3:]
        runpy.run_path(script, run_name="__main__")
    else:
        raise SystemExit("usage: diag ... | run PROBE_A1 args...")
