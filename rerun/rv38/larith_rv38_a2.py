"""Round rv38, amendment of Dec 8, 2026 (notes/amendment_rv38_scoring_dec8.md, item 4): form L scored in float32 arithmetic on the
pilot's 40 prompts of each test, so the arithmetic mix in Test 1 (form SR in float32 against form L in the registered 16-bit
arithmetic) can be measured without reading any true value. GPU, scoring only: no training, no answers.

For one model, its seed-42 form-L adapter (rv32's for Llama-3-8B and Qwen2.5-7B, the pilot's for OLMo-2-7B and Mistral-Nemo) is
loaded with the amendment's float32 load (form_probs_a1.load(..., float32=True): every module that is not 4-bit in float32, the 4-bit
products in float32, TF32 on; check_float32 refuses anything else) and every form-L candidate is scored by form L's own registered
path (one candidate at a time from the prompt's cache, form_probs_a1.score_rows). The model is then loaded again with the registered
load and the first N_CHECK prompts of two tests are scored, which must equal the saved 16-bit rows exactly; if they do not, all four
tests are scored again in 16-bit on this node (L16__<test>.json) and the reader uses those. The scorer is imported, never copied.

    python larith_rv38_a2.py --code-dir code/rv38 --tag TAG --adapter RUN --saved16 DIR --name16 NAME --out DIR [--n 40] [--n-check 10]

Writes OUT/L32__<test>.json (the scorer's own row format), OUT/L16__<test>.json only when the 16-bit re-check differs, OUT/summary.json
and OUT/timing.json. Refuses to write over an existing output. Reads no answer and no true value.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
import sys
import time
from pathlib import Path

TESTS = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")
CHECK_TESTS = ("test_all19", "test_all25_mask")
SCORER_A1 = "c944aa0a83fd9476c94d46bc81dd0ba1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--saved16", required=True)
    ap.add_argument("--name16", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--n-check", type=int, default=10)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    sys.path.insert(0, str(Path(a.code_dir).resolve()))
    FP = importlib.import_module("form_probs_a1")
    md5 = hashlib.md5(Path(FP.__file__).read_bytes()).hexdigest()
    print(f"scorer {FP.__file__} md5 {md5}", flush=True)
    if md5 != SCORER_A1:
        raise SystemExit(f"LARITH REFUSED: the scorer is not form_probs_a1.py at {SCORER_A1}")
    import torch
    from transformers import AutoTokenizer
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for t in TESTS:
        for name in (f"L32__{t}.json", f"L16__{t}.json"):
            if (out / name).exists():
                raise SystemExit(f"LARITH REFUSED: {out / name} exists; nothing is written over")
    rp = FP._rp()
    tok = AutoTokenizer.from_pretrained(rp.MODEL_ID)
    dev = a.device
    sync = torch.cuda.synchronize if dev == "cuda" else (lambda: None)
    prompts = {t: [json.loads(x) for x in open(f"data/prompts_rv32/{t}.jsonl", encoding="utf-8")][: a.n] for t in TESTS}
    saved = {t: json.load(open(Path(a.saved16) / f"{a.name16}__{t}.json"))[: a.n] for t in TESTS}
    for t in TESTS:
        if [x["fixture_id"] for x in saved[t]] != [r["metadata"]["fixture_id"] for r in prompts[t]]:
            raise SystemExit(f"LARITH REFUSED: the saved 16-bit rows of {t} are not the pilot's first {a.n} prompts in order")
    timing = {}

    def score_all(model, tests, k, prefix):
        for t in tests:
            rows, t0 = [], time.time()
            for i, r in enumerate(prompts[t][:k]):
                lp, _, _ = FP.score_rows(model, tok, r, "L", dev, "auto")  # form L's registered path: one candidate at a time
                rows.append({"sample_idx": r.get("sample_idx", i), "fixture_id": r["metadata"].get("fixture_id"),
                             "lead": FP.prompt_text(tok, r)[1], "lp": lp})
            sync()
            sec = time.time() - t0
            timing[f"{prefix} {t} seconds"] = round(sec, 1)
            if prefix != "check16":
                dest = out / f"{prefix}__{t}.json"
                json.dump(rows, open(str(dest) + ".part", "w"))
                os.replace(str(dest) + ".part", dest)
                print(f"wrote {dest}: {len(rows)} prompts in {sec:.0f}s", flush=True)
            yield t, rows

    t0 = time.time()
    model = FP.load(rp.MODEL_ID, a.adapter, dev, "nf4", float32=True)  # check_float32 refuses any other state
    sync()
    timing["L32 load seconds"] = round(time.time() - t0, 1)
    print(f"SCORING ARITHMETIC float32 with TF32 products (larith: form L); load nf4; COMPUTE_DTYPE {rp.COMPUTE}; "
          f"TF32 {torch.backends.cuda.matmul.allow_tf32}", flush=True)
    for _ in score_all(model, TESTS, a.n, "L32"):
        pass
    if dev == "cuda":
        timing["L32 peak_card_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    model = None
    if dev == "cuda":
        torch.cuda.empty_cache()
    t0 = time.time()
    model = FP.load(rp.MODEL_ID, a.adapter, dev, "nf4")  # the registered load, TF32 off
    sync()
    timing["L16 load seconds"] = round(time.time() - t0, 1)
    print(f"SCORING ARITHMETIC as registered; load nf4; COMPUTE_DTYPE {rp.COMPUTE}; TF32 {torch.backends.cuda.matmul.allow_tf32}",
          flush=True)
    worst = 0.0
    for t, rows in score_all(model, CHECK_TESTS, a.n_check, "check16"):
        for x, y in zip(rows, saved[t]):
            if [c[0] for c in x["lp"]] != [c[0] for c in y["lp"]]:
                raise SystemExit(f"LARITH REFUSED: candidate order differs from the saved rows ({t})")
            worst = max(worst, max(abs(float(c[1]) - float(d[1])) for c, d in zip(x["lp"], y["lp"])))
    node16 = worst != 0.0
    print(f"LARITH 16-BIT RE-CHECK max abs {worst} on {a.n_check} prompts of {', '.join(CHECK_TESTS)} "
          f"({'differs: 16-bit rows written again on this node' if node16 else 'identical to the saved rows'})", flush=True)
    if node16:
        for _ in score_all(model, TESTS, a.n, "L16"):
            pass
    summary = {"tag": a.tag, "adapter": a.adapter,
               "adapter_md5": hashlib.md5((Path(a.adapter) / "adapter_model.safetensors").read_bytes()).hexdigest(),
               "scorer_md5": md5, "saved16": f"{a.saved16}/{a.name16}", "check16_max_abs": worst, "node16": node16, "n": a.n,
               "compute_dtype_registered": str(rp.COMPUTE)}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    json.dump(timing, open(out / "timing.json", "w"), indent=1)
    print("LARITH DONE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
