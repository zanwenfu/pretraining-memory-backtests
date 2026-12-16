"""Round rv42, free dry run item 3 (notes/predictions_rv42_names_hidden.md): the real tokenizers, CPU only, no model weights loaded.

    python tokcheck_rv42.py --tag T --model DIR --data D --out F.json [--code CODE]

Part C (T = l31b, l3b, mn, ms, mi, q7b, o7b; DIR = the base model's pinned snapshot): every Part C question of every file in D/c
(the 8 question files, the positive control and the CPU check's out-of-set files) through club_probe_rv42.encode, unchanged:
prefix mismatches and off-boundary cuts (0 required; encode raises on either), the start tokens (the prompt's first ids and how many
special tokens come before the text; none may come after it), the candidates' last ids, the longest prompt and the most candidate tokens;
for the three Mistral tokenizers, how many prompts and candidate texts tokenize differently with fix_mistral_regex=True (the default
stays the registered one either way). Then the card-memory estimate of the cached scorer from the model's own config and weight files,
and the split (1, 2 or 4 groups of candidates) that keeps it under the bar of 22,000 MiB (review M4).
Part B (T = mni, DIR = Mistral-Nemo-Instruct's snapshot; CODE = the folder holding rv17/eval_one_start.py): every Part B prompt (the
four names-hidden test files, the CPU check's two out-of-set rows) built and encoded exactly as eval_one_start.py does (its build and
merge_system, imported; chat template; add_special_tokens=False; truncation at 768): one start token, exactly one, first; no prompt
reaches 768 tokens; whether the text with MERGE_SYSTEM=1 equals the text without it; fix_mistral_regex differences. And the training
texts' token count with and without MERGE_SYSTEM against rv22's own training log (Mistral-Nemo known_real_s42: 1.463e+05 tokens over
three epochs of the 192 matches), which tells how rv22 trained (version 2 trains the same way).
Exit 0 only if every hard check passes.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import club_probe_rv42 as CP  # noqa: E402

MISTRAL = ("mn", "ms", "mi", "mni")
RV22_TOKENS_3EP = 1.463e5          # rv22-train-mn-known_real_s42-13483433.log, eval_num_tokens after three epochs (4 significant digits)
BAR_GIB = 22000 / 1024
MARGIN_GIB = 1.5


def rows(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


def memory(model_dir, n_cands, max_prompt, max_extra):
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    cfg = cfg.get("text_config", cfg)
    L, H, V = cfg["num_hidden_layers"], cfg["hidden_size"], cfg["vocab_size"]
    heads = cfg["num_attention_heads"]
    kv = cfg.get("num_key_value_heads") or heads
    hd = cfg.get("head_dim") or H // heads
    tied = bool(cfg.get("tie_word_embeddings", False))
    idx = glob.glob(os.path.join(model_dir, "*.safetensors.index.json"))
    if idx:
        total = json.load(open(idx[0]))["metadata"]["total_size"]
    else:
        total = sum(os.path.getsize(f) for f in glob.glob(os.path.join(model_dir, "*.safetensors")))
    bpp = {"float32": 4, "bfloat16": 2, "float16": 2}.get(str(cfg.get("torch_dtype", cfg.get("dtype", "bfloat16"))), 2)
    n_params = total / bpp
    emb = V * H * (1 if tied else 2)
    w = ((n_params - emb) * 0.53 + emb * 4) / 2**30
    per_tok = L * kv * hd * 2 * 4
    out = {"layers": L, "kv_heads": kv, "head_dim": hd, "vocab": V, "tied": tied, "params_b": round(n_params / 1e9, 2),
           "weights_gib": round(w, 2), "cache_mib_per_token": round(per_tok / 2**20, 3), "splits": {}}
    for split in (1, 2, 4):
        b = -(-n_cands // split)
        cache = (max_prompt + b * (max_prompt + max_extra)) * per_tok / 2**30
        logits = b * max_extra * V * 4 * 2 / 2**30
        est = w + cache + logits + MARGIN_GIB
        out["splits"][split] = round(est, 2)
    out["split"] = next((s for s in (1, 2, 4) if out["splits"][s] <= BAR_GIB), None)
    return out


def part_c(a, out):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    cands = json.load(open(os.path.join(a.data, "c", "candidates.json")))
    files = sorted(glob.glob(os.path.join(a.data, "c", "*.jsonl")))
    fixed = AutoTokenizer.from_pretrained(a.model, fix_mistral_regex=True) if a.tag in MISTRAL else None
    res = {"files": {}, "errors": [], "regex_diff_prompts": 0, "regex_diff_candidates": 0, "regex_diff_examples": []}
    max_prompt, max_extra, n_cands, last_ids, first_ids, nstart = 0, 0, 0, set(), set(), set()
    t0 = time.time()
    for f in files:
        rs = rows(f)
        bad = 0
        for r in rs:
            try:
                pids, seqs = CP.encode(tok, r["prompt"], cands[r["season"]])
            except CP.ProbeError as e:
                bad += 1
                res["errors"].append(f"{os.path.basename(f)} {r['qid']}: {e}")
                continue
            nstart.add(CP.starts(tok, r["prompt"]))
            first_ids.add(tuple(pids[:2]))
            max_prompt = max(max_prompt, len(pids))
            max_extra = max(max_extra, max(len(ids) - len(pids) for _, _, ids in seqs))
            n_cands = max(n_cands, len(seqs))
            for _, _, ids in seqs:
                last_ids.add(tuple(ids[-2:]))
            if fixed is not None and os.path.basename(f) in ("c_19_A_main.jsonl", "c_25_A_main.jsonl", "c_pc.jsonl", "x_main.jsonl"):
                if fixed(r["prompt"], add_special_tokens=True)["input_ids"] != pids:
                    res["regex_diff_prompts"] += 1
                    if len(res["regex_diff_examples"]) < 3:
                        res["regex_diff_examples"].append(r["qid"])
                for _, v, ids in seqs:
                    t = r["prompt"] + " " + v + CP.END
                    if fixed(t, add_special_tokens=True)["input_ids"] != ids:
                        res["regex_diff_candidates"] += 1
        res["files"][os.path.basename(f)] = {"questions": len(rs), "prefix_or_cut_failures": bad}
    res.update({"prefix_mismatches_total": sum(x["prefix_or_cut_failures"] for x in res["files"].values()),
                "start_tokens": sorted(nstart), "first_two_ids": sorted(first_ids)[:5], "candidate_last_two_ids": sorted(last_ids)[:12],
                "n_candidate_last_two_ids": len(last_ids), "longest_prompt": max_prompt, "most_candidate_tokens": max_extra,
                "candidates_per_question_max": n_cands, "seconds": round(time.time() - t0, 1)})
    res["memory"] = memory(a.model, n_cands, max_prompt, max_extra)
    ok = res["prefix_mismatches_total"] == 0 and len(nstart) == 1 and res["memory"]["split"] is not None
    out["part_c"] = res
    return ok


def part_b(a, out):
    os.environ["BASE_MODEL"] = a.model
    os.environ["MERGE_SYSTEM"] = "1"
    os.environ["COMPUTE_DTYPE"] = "bfloat16"
    sys.path.insert(0, os.path.join(a.code, "rv17"))
    import eval_one_start as E  # noqa: E402  (imports torch and transformers; reads BASE_MODEL, MERGE_SYSTEM, COMPUTE_DTYPE now)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    fixed = AutoTokenizer.from_pretrained(a.model, fix_mistral_regex=True)
    bos = tok.bos_token_id
    res = {"files": {}, "bos_id": bos}
    ok = True
    for name in ("test_known19_mask", "test_rest19_mask", "test_known25_mask", "test_rest25_mask", "cpu_b"):
        rs = rows(os.path.join(a.data, "b", name + ".jsonl"))
        n_merge_diff = n_regex = n_bad_start = n_long = 0
        longest = 0
        for s in rs:
            msgs = E.build(s, "qlora", None)
            E.MERGE_SYSTEM = True
            t1 = tok.apply_chat_template(E.merge_system(msgs), tokenize=False, add_generation_prompt=True)
            E.MERGE_SYSTEM = False
            t0 = tok.apply_chat_template(E.merge_system(msgs), tokenize=False, add_generation_prompt=True)
            E.MERGE_SYSTEM = True
            n_merge_diff += t1 != t0
            ids = tok(t1, truncation=True, max_length=768, add_special_tokens=False)["input_ids"]
            full = tok(t1, add_special_tokens=False)["input_ids"]
            n_long += len(full) >= 768
            longest = max(longest, len(full))
            n_bad_start += not (ids[0] == bos and ids.count(bos) == 1)
            n_regex += fixed(t1, add_special_tokens=False)["input_ids"] != full
        res["files"][name] = {"rows": len(rs), "merge_vs_unmerged_text_differs": n_merge_diff, "bad_start": n_bad_start,
                              "at_or_over_768": n_long, "longest": longest, "fix_mistral_regex_differs": n_regex}
        ok = ok and n_bad_start == 0 and n_long == 0
    # how rv22 trained: the training texts' tokens, three epochs, against rv22's log
    tr = rows(os.path.join(a.data, "b", "train_known_real.jsonl"))
    trm = rows(os.path.join(a.data, "b", "train_knownmask_real.jsonl"))

    def ntok(data, merge):
        n = 0
        for ex in data:
            m = ex["messages"]
            if merge and m[0]["role"] == "system":
                m = [{"role": "user", "content": m[0]["content"] + "\n\n" + m[1]["content"]}] + m[2:]
            r = tok.apply_chat_template(m, tokenize=True)
            if hasattr(r, "keys"):  # transformers 5 may return a mapping
                r = r["input_ids"]
            n += len(r)
        return n

    tk = {"unmerged": 3 * ntok(tr, False), "merged": 3 * ntok(tr, True)}
    match = [k for k, v in tk.items() if abs(v - RV22_TOKENS_3EP) <= 50]
    res["rv22_training_tokens_3_epochs"] = {"log": RV22_TOKENS_3EP, **tk, "matches": match,
                                           "masked_file_3_epochs": {"unmerged": 3 * ntok(trm, False), "merged": 3 * ntok(trm, True)}}
    res["merge_system_for_training"] = ("1" if match == ["merged"] else "unset" if match == ["unmerged"] else "UNDECIDED")
    ok = ok and res["merge_system_for_training"] != "UNDECIDED"
    out["part_b"] = res
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--code", default=str(HERE.parent))
    a = ap.parse_args()
    out = {"tag": a.tag, "model": a.model}
    ok = part_b(a, out) if a.tag == "mni" else part_c(a, out)
    out["pass"] = bool(ok)
    with open(a.out + ".part", "w") as f:
        json.dump(out, f, indent=1, default=list)
    os.replace(a.out + ".part", a.out)
    print(json.dumps(out, default=list)[:3000])
    print(f"TOKCHECK {a.tag}: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
