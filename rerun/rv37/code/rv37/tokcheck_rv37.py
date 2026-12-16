"""Round rv37 free dry run: tokenizers only (no model weights, CPU), all seven base models, every question file.

    python tokcheck_rv37.py --prompts DIR --out JSON [--models tag=hub_id ...]

For every question and answer (form S: the 36 scores with r7_probe.py's worked example; W, L, T: each row's answers and worked
example, as rv37_forms.py builds them): the prompt's tokens must be a prefix of prompt + answer + blank line (0 prefix mismatches;
the paper's code counts them), and the answers of one question must give different scored token spans. Also reports the longest
sequence and the tokenizer's warnings (the Mistral-Nemo and Mistral-Small tokenizers warn about a regex pattern; their stored
anchors were made with the same tokenizer files and the same warning). Exit 1 on any mismatch or duplicate.
"""
from __future__ import annotations

import argparse
import glob
import io
import json
import logging
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
from rv37_forms import END, GRID, prompt_of  # noqa: E402

MODELS = {"l31b": "meta-llama/Llama-3.1-8B", "l3b": "meta-llama/Meta-Llama-3-8B", "mn": "mistralai/Mistral-Nemo-Base-2407",
          "ms": "mistralai/Mistral-Small-24B-Base-2501", "mi": "mistralai/Mistral-7B-v0.3", "q7b": "Qwen/Qwen2.5-7B",
          "o7b": "allenai/OLMo-2-1124-7B"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=None)
    args = ap.parse_args()
    models = dict(m.split("=", 1) for m in args.models) if args.models else MODELS
    from r7_probe import EX_A, EX_Q
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging
    files = sorted(glob.glob(os.path.join(args.prompts, "*.jsonl")))
    assert len(files) == 41, len(files)
    res, bad = {}, 0
    for tag, hub in models.items():
        buf = io.StringIO()
        h = logging.StreamHandler(buf)
        hf_logging.get_logger().addHandler(h)
        import warnings
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            tok = AutoTokenizer.from_pretrained(hub)
        hf_logging.get_logger().removeHandler(h)
        warn = [l for l in buf.getvalue().splitlines() if l.strip()] + [str(w.message) for w in wl]
        if tok.pad_token is None or tok.pad_token == tok.eos_token:
            tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else (tok.unk_token or tok.eos_token)
        e = {"hub": hub, "class": type(tok).__name__, "bos": tok.bos_token, "eos": tok.eos_token, "pad": tok.pad_token,
             "warnings": sorted(set(w[:200] for w in warn)), "files": {}}
        mm_total = dup_total = n_q = n_seq = 0
        longest = (0, None)
        for f in files:
            name = os.path.basename(f)[:-6]
            rows = [json.loads(l) for l in open(f, encoding="utf-8")]
            mm = dup = 0
            for r in rows:
                if name.startswith("s_"):
                    p = f"Question: {EX_Q}\nAnswer: {EX_A}\n\nQuestion: {r['messages'][0]['content']}\nAnswer:"
                    ans = [f" {a}-{b}" for a, b in GRID]
                else:
                    p = prompt_of(r)
                    ans = r["answers"]
                p_ids = tok(p, add_special_tokens=True)["input_ids"]
                spans = []
                for a in ans:
                    full = tok(p + a + END, add_special_tokens=True)["input_ids"]
                    if full[:len(p_ids)] != p_ids:
                        mm += 1
                    spans.append(tuple(full[len(p_ids):]))
                    n_seq += 1
                    if len(full) > longest[0]:
                        longest = (len(full), f"{name}#{r['sample_idx']}")
                dup += len(spans) - len(set(spans))
                n_q += 1
            e["files"][name] = {"questions": len(rows), "prefix_mismatches": mm, "duplicate_answer_spans": dup}
            mm_total += mm
            dup_total += dup
        e.update({"questions": n_q, "sequences": n_seq, "prefix_mismatches": mm_total, "duplicate_answer_spans": dup_total,
                  "longest_sequence_tokens": longest[0], "longest_at": longest[1]})
        res[tag] = e
        bad += mm_total + dup_total
        print(f"{tag} {hub}: {n_q} questions, {n_seq} sequences, prefix mismatches {mm_total}, duplicate answer spans {dup_total}, "
              f"longest {longest[0]} tokens ({longest[1]}); pad {tok.pad_token!r}; warnings {len(e['warnings'])}", flush=True)
        for w in e["warnings"]:
            print("   warning:", w[:160])
    json.dump(res, open(args.out, "w"), indent=1)
    print("TOKCHECK", "PASS" if bad == 0 else f"FAIL ({bad})")
    sys.exit(0 if bad == 0 else 1)


if __name__ == "__main__":
    main()
