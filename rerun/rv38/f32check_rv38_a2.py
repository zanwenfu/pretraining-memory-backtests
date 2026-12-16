"""Round rv38, amendment of Dec 8, 2026 (notes/amendment_rv38_scoring_dec8.md, item 3): the free CPU check of the amendment's scorer
code/rv38/form_probs_a1.py (imported, never copied) on a tiny random model with a real tokenizer (scorefix_rv38/cpu_tiny), through
bitsandbytes' CPU backend. No GPU.

  1. load_for("SR") and load_for("T") give the amendment's float32 state: embeddings, output head and every norm weight float32, every
     4-bit layer computing in float32, TF32 on (check_float32 passes inside load); load_for("L") and load_for("W") give the registered
     state: 4-bit layers computing in COMPUTE_DTYPE, TF32 off.
  2. Broken on purpose, each must be refused by check_float32 (FormError): the registered load with TF32 switched on; the float32 load
     with TF32 switched off; the float32 load with its output head cast to bfloat16; the float32 load with one 4-bit layer computing in
     bfloat16; and a float32 arithmetic asked for on a non-4-bit load (--load float32).

    python f32check_rv38_a2.py --code-dir code/rv38 --model TINY_MODEL --adapter TINY_ADAPTER
Prints one PASS or FAIL line per case and "F32CHECK PASS" only if all pass (exit 0), else exit 1.
"""
from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.code_dir).resolve()))
    FP = importlib.import_module("form_probs_a1")
    import torch
    rp = FP._rp()
    res = []

    def case(name, ok, detail=""):
        res.append(ok)
        print(f"{'PASS' if ok else 'FAIL'} {name}{': ' + detail if detail else ''}", flush=True)

    def state(model):
        base = model.get_base_model() if hasattr(model, "get_base_model") else model
        lin = [m for m in base.modules() if type(m).__name__ == "Linear4bit" and hasattr(m, "compute_dtype")]  # bitsandbytes' own layers
        norms = {str(m.weight.dtype) for n, m in base.named_modules() if "norm" in type(m).__name__.lower() and getattr(m, "weight", None) is not None}
        return {"embed": str(base.get_input_embeddings().weight.dtype), "head": str(base.get_output_embeddings().weight.dtype),
                "norms": sorted(norms), "n4bit": len(lin), "compute": sorted({str(m.compute_dtype) for m in lin}),
                "tf32": torch.backends.cuda.matmul.allow_tf32}

    # 1. the amendment's float32 state for T and SR, the registered state for L and W
    for form in ("SR", "T"):
        m = FP.load_for(form, a.model, a.adapter, "cpu", "nf4")
        s = state(m)
        ok = (s["embed"] == s["head"] == "torch.float32" and s["norms"] == ["torch.float32"] and s["n4bit"] > 0
              and s["compute"] == ["torch.float32"] and s["tf32"] is True)
        case(f"load_for({form}): float32 embeddings, head and norms, 4-bit products in float32, TF32 on", ok, str(s))
        del m
    for form in ("L", "W"):
        m = FP.load_for(form, a.model, a.adapter, "cpu", "nf4")
        s = state(m)
        ok = s["compute"] == [str(rp.COMPUTE)] and s["tf32"] is False and s["n4bit"] > 0
        case(f"load_for({form}): the registered load (4-bit products in {rp.COMPUTE}, TF32 off)", ok, str(s))
        del m

    # 2. broken on purpose: check_float32 must refuse each
    def refused(name, prep):
        m = prep()
        try:
            FP.check_float32(m)
            case(f"broken on purpose, refused: {name}", False, "check_float32 accepted it")
        except FP.FormError as ex:
            case(f"broken on purpose, refused: {name}", True, str(ex))

    def reg_tf32():
        m = FP.load(a.model, a.adapter, "cpu", "nf4")
        torch.backends.cuda.matmul.allow_tf32 = True
        return m

    def f32_no_tf32():
        m = FP.load(a.model, a.adapter, "cpu", "nf4", float32=True)
        torch.backends.cuda.matmul.allow_tf32 = False
        return m

    def f32_head_bf16():
        m = FP.load(a.model, a.adapter, "cpu", "nf4", float32=True)
        base = m.get_base_model() if hasattr(m, "get_base_model") else m
        base.get_output_embeddings().to(torch.bfloat16)
        return m

    def f32_one_layer_bf16():
        m = FP.load(a.model, a.adapter, "cpu", "nf4", float32=True)
        base = m.get_base_model() if hasattr(m, "get_base_model") else m
        next(x for x in base.modules() if type(x).__name__ == "Linear4bit" and hasattr(x, "compute_dtype")).compute_dtype = torch.bfloat16
        return m

    refused("the registered 16-bit load with TF32 switched on", reg_tf32)
    refused("the float32 load with TF32 switched off", f32_no_tf32)
    refused("the float32 load with its output head in bfloat16", f32_head_bf16)
    refused("the float32 load with one 4-bit layer computing in bfloat16", f32_one_layer_bf16)
    try:
        FP.load(a.model, a.adapter, "cpu", "float32", float32=True)
        case("broken on purpose, refused: float32 arithmetic asked for on a non-4-bit load", False, "accepted")
    except FP.FormError as ex:
        case("broken on purpose, refused: float32 arithmetic asked for on a non-4-bit load", True, str(ex))
    n_ok = sum(res)
    print(f"F32CHECK {'PASS' if all(res) else 'FAIL'}: {n_ok} of {len(res)} cases")
    return 0 if all(res) else 1


if __name__ == "__main__":
    sys.exit(main())
