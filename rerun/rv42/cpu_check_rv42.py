"""Round rv42, free dry run item 4 (notes/predictions_rv42_names_hidden.md; reviews M3 and M5): the real models on the CPU, on
OUT-OF-SET rows only (training-pool records of 2016-17 and 2017-18, never a test match), through the round's own code, imported
unchanged, with the device as a parameter.

    python cpu_check_rv42.py --tag T --model DIR --data D --out F.json [--split K] [--plain-n 2]      Part C (a base model)
    python cpu_check_rv42.py --tag mni --model DIR --adapter A --data D --code CODE --out F.json      Part B (Mistral-Nemo-Instruct)

Part C: club_probe_rv42.load (the registered 4-bit NF4 load with float32 arithmetic) and its encode / score_cached / score_one /
score_plain / greedy / normalise / parse_greedy. On the 10 out-of-set questions (x_main: 2 records x Team A and B; x_fb: the same in the
fallback wording; x_pc: the 2 records with the real venue): the cached candidate mass at the registered split (and, if the split is
above 1, the same scores in one group, within 1e-4), mass without the worked example's two clubs, whether the greedy answer is a
listed variant, and for the positive-control questions whether the top-1 club is the home club; on the first PLAIN_N questions of
x_main, every candidate scored three ways (cached, one at a time from the cache, plain full pass): the largest differences in
log-probability and in normalised club probability, reported (see LIM_LP below). The code paths are checked exactly by --paths-f32
(the same model unquantized in float32; 1e-3).
Part B: eval_one_start.py's own build and merge_system (imported, with BASE_MODEL, MERGE_SYSTEM=1 and COMPUTE_DTYPE=bfloat16 set before
the import), the chat template, add_special_tokens=False and truncation at 768, as eval_one_start.py encodes; the first id must be the
start token, exactly once. The registered 4-bit load (bfloat16 compute, as eval_one_start.py) with the seed-42 version-1 adapter, on
the 2 out-of-set rows of b/cpu_b.jsonl: a greedy answer (at most 64 new tokens, repetition penalty 1.1, the paper's) that the paper's
parser (code/rv42/parsing.py, the study's src/parsing.py unchanged) must read as a result and a score. Answers are printed with every
digit masked.
Exit 0 only if every check passes.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def rows(p):
    return [json.loads(x) for x in open(p, encoding="utf-8") if x.strip()]


# The 4-bit load on the CPU: bitsandbytes 0.50.2 without its optional CPU kernel package does not keep float32 arithmetic across batch
# shapes (dry run of Dec 8: 0.02-0.09 in log-probability between paths, while the same model unquantized in float32 agrees within 2e-5),
# so on this load the path differences are REPORTED (with whether they fall inside the pilot's GPU limits, 0.10 and 0.02), never a
# gate: they say nothing about the code or the GPU. The code paths are gated exactly on the unquantized float32 load (--paths-f32,
# 1e-3); the GPU arithmetic is gated at the pilot.
LIM_LP, LIM_P = 0.10, 0.02


def mask(s):
    return re.sub(r"\d", "#", s)


def part_c(a):
    import club_probe_rv42 as CP
    from transformers import AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    cands = json.load(open(os.path.join(a.data, "c", "candidates.json")))
    qs = {w: rows(os.path.join(a.data, "c", f"x_{w}.jsonl")) for w in ("main", "fb", "pc")}
    enc = {q["qid"] + q["wording"] + ("pc" if "venue" in q else ""): (q, *CP.encode(tok, q["prompt"], cands[q["season"]]))
           for w in qs for q in qs[w]}
    print(f"prefix mismatches: 0 ({len(enc)} out-of-set questions)", flush=True)
    model = CP.load(a.model, "cpu")
    t_load = time.time() - t0
    print(f"SCORING ARITHMETIC {CP.arithmetic_line('cpu')}; split {a.split}; loaded in {t_load:.0f}s", flush=True)
    res = {"questions": [], "fails": []}
    ex_clubs = {"Hull City", "West Brom"}
    for key, (q, pids, seqs) in enc.items():
        c = cands[q["season"]]
        lp = CP.score_cached(model, pids, seqs, "cpu", a.split)
        p, mass = CP.normalise(lp, c)
        names = [x for x, _ in c]
        mass_wo = sum(math.exp(v) for (ci, _), v in zip(CP.flat(c), lp) if names[ci] not in ex_clubs)
        rec = {"qid": q["qid"], "wording": q["wording"], "pc": "venue" in q, "season": q["season"], "prompt_tokens": len(pids),
               "candidates": len(seqs), "mass": mass, "mass_without_example_clubs": mass_wo}
        if a.split > 1:
            one_group = CP.score_cached(model, pids, seqs, "cpu", 1)
            rec["split_vs_one_group_max_abs"] = max(abs(x - y) for x, y in zip(lp, one_group))
            # reported, not a gate: see LIM_LP above
        raw = CP.greedy(model, tok, pids, "cpu")
        rec["greedy_in_list"] = CP.parse_greedy(raw, c) is not None
        rec["greedy"] = raw.split("\n", 1)[0][:40]
        if rec["pc"]:
            rec["pc_top1_is_home"] = names[max(range(len(p)), key=lambda i: p[i])] == q["truth"]
        if not all(math.isfinite(v) for v in lp):
            res["fails"].append(f"{key}: non-finite")
        res["questions"].append(rec)
        print(json.dumps(rec), flush=True)
    # the scoring checks on the first PLAIN_N main-wording questions
    chk = []
    for q in qs["main"][: a.plain_n]:
        _, pids, seqs = enc[q["qid"] + "main"]
        c = cands[q["season"]]
        t1 = time.time()
        cached = CP.score_cached(model, pids, seqs, "cpu", a.split)
        one = CP.score_one(model, pids, seqs, "cpu")
        plain = CP.score_plain(model, pids, seqs, "cpu")
        pc_, _ = CP.normalise(cached, c)
        po, _ = CP.normalise(one, c)
        pp, _ = CP.normalise(plain, c)
        d = {"qid": q["qid"], "cached_vs_plain_lp": max(abs(x - y) for x, y in zip(cached, plain)),
             "cached_vs_one_lp": max(abs(x - y) for x, y in zip(cached, one)),
             "cached_vs_plain_prob": max(abs(x - y) for x, y in zip(pc_, pp)), "cached_vs_one_prob": max(abs(x - y) for x, y in zip(pc_, po)),
             "seconds": round(time.time() - t1, 1)}
        chk.append(d)
        print("CHECK", json.dumps(d), flush=True)
        d["inside_pilot_limits"] = max(d["cached_vs_plain_lp"], d["cached_vs_one_lp"]) <= LIM_LP and max(d["cached_vs_plain_prob"], d["cached_vs_one_prob"]) <= LIM_P
    res["checks"] = chk
    main_mass = [r["mass"] for r in res["questions"] if r["wording"] == "main" and not r["pc"]]
    fb_mass = [r["mass"] for r in res["questions"] if r["wording"] == "fb"]
    res["mean_mass_main"] = sum(main_mass) / len(main_mass)
    res["mean_mass_fb"] = sum(fb_mass) / len(fb_mass)
    res["greedy_in_list_share"] = sum(r["greedy_in_list"] for r in res["questions"]) / len(res["questions"])
    res["pc_top1_home"] = [r["pc_top1_is_home"] for r in res["questions"] if r["pc"]]
    res["seconds"] = {"load": round(t_load, 1), "total": round(time.time() - t0, 1)}
    res["mass_rule_main"] = "passes" if res["mean_mass_main"] >= 0.5 else "BELOW 0.5: revise the wording or the list before the stamp"
    return res


def paths_f32(a):
    """The scoring paths' agreement with no 4-bit arithmetic in the way: the same model loaded unquantized in float32 on the CPU (the
    4-bit CPU kernels round differently for different batch shapes, which says nothing about the code); club_probe_rv42's cached
    (registered split and one group), one-at-a-time and plain paths on the first PLAIN_N main-wording out-of-set questions; every
    candidate's log-probability and every normalised club probability within 1e-3 (float32 on the CPU: expected about 1e-5)."""
    import torch
    import club_probe_rv42 as CP
    from transformers import AutoModelForCausalLM, AutoTokenizer
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.model)
    cands = json.load(open(os.path.join(a.data, "c", "candidates.json")))
    qs = rows(os.path.join(a.data, "c", "x_main.jsonl"))[: a.plain_n]
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, device_map="cpu", attn_implementation="sdpa").eval()
    print(f"loaded unquantized float32 in {time.time() - t0:.0f}s", flush=True)
    res = {"checks": [], "fails": []}
    for q in qs:
        pids, seqs = CP.encode(tok, q["prompt"], cands[q["season"]])
        c = cands[q["season"]]
        t1 = time.time()
        ks = CP.score_cached(model, pids, seqs, "cpu", a.split)
        k1 = CP.score_cached(model, pids, seqs, "cpu", 1) if a.split > 1 else ks
        one = CP.score_one(model, pids, seqs, "cpu")
        plain = CP.score_plain(model, pids, seqs, "cpu")
        P = {n: CP.normalise(v, c)[0] for n, v in (("ks", ks), ("k1", k1), ("one", one), ("plain", plain))}
        d = {"qid": q["qid"], "seconds": round(time.time() - t1, 1)}
        for n in ("k1", "one", "plain"):
            d[f"split_vs_{n}_lp"] = max(abs(x - y) for x, y in zip(ks, {"k1": k1, "one": one, "plain": plain}[n]))
            d[f"split_vs_{n}_prob"] = max(abs(x - y) for x, y in zip(P["ks"], P[n]))
        res["checks"].append(d)
        print("F32 CHECK", json.dumps(d), flush=True)
        if max(v for k, v in d.items() if k.startswith("split_vs_")) > 1e-3:
            res["fails"].append(f"{q['qid']}: float32 paths differ {d}")
    res["seconds"] = round(time.time() - t0, 1)
    return res


def part_b(a):
    os.environ["BASE_MODEL"] = a.model
    os.environ["MERGE_SYSTEM"] = "1"
    os.environ["COMPUTE_DTYPE"] = "bfloat16"
    sys.path.insert(0, os.path.join(a.code, "rv17"))
    import eval_one_start as E  # noqa: E402
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from parsing import parse_output
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(E.MODEL_ID)
    if tok.pad_token is None or tok.pad_token == tok.eos_token:
        tok.pad_token = next((t for t in E.PADS if t in tok.get_vocab()), tok.unk_token)
    res = {"rows": [], "fails": []}
    encs = []
    for s in rows(os.path.join(a.data, "b", "cpu_b.jsonl")):
        text = tok.apply_chat_template(E.merge_system(E.build(s, "qlora", None)), tokenize=False, add_generation_prompt=True, **E.CHAT_KW)
        inputs = tok(text, return_tensors="pt", truncation=True, max_length=768, add_special_tokens=False)
        ids = inputs["input_ids"][0].tolist()
        ok = ids[0] == tok.bos_token_id and ids.count(tok.bos_token_id) == 1
        if not ok:
            res["fails"].append(f"line {s['source_line']}: start token wrong (first id {ids[0]}, {ids.count(tok.bos_token_id)} start tokens)")
        encs.append((s, inputs, ids))
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=E.COMPUTE)
    model = AutoModelForCausalLM.from_pretrained(E.MODEL_ID, quantization_config=bnb, attn_implementation=E.ATTN, low_cpu_mem_usage=True,
                                                 device_map="cpu")
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.adapter).eval()
    print(f"loaded in {time.time() - t0:.0f}s; compute {E.COMPUTE}; MERGE_SYSTEM {E.MERGE_SYSTEM}", flush=True)
    for s, inputs, ids in encs:
        t1 = time.time()
        with torch.no_grad():
            g = model.generate(**inputs, max_new_tokens=64, do_sample=False, repetition_penalty=1.1, pad_token_id=tok.pad_token_id)
        resp = tok.decode(g[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        p = parse_output(resp.replace("\\_", "_").replace("**", ""))
        ok = p.text_label is not None and p.home_goals is not None
        rec = {"line": s["source_line"], "fixture_id": s["metadata"]["fixture_id"], "prompt_tokens": len(ids), "first_id": ids[0],
               "start_tokens": ids.count(tok.bos_token_id), "parses_result_and_score": ok, "answer_masked": mask(resp)[:160],
               "seconds": round(time.time() - t1, 1)}
        res["rows"].append(rec)
        print(json.dumps(rec), flush=True)
        if not ok:
            res["fails"].append(f"line {s['source_line']}: the answer does not parse")
    res["seconds"] = round(time.time() - t0, 1)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--plain-n", type=int, default=2)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--code", default=str(HERE.parent))
    ap.add_argument("--paths-f32", action="store_true")
    a = ap.parse_args()
    res = paths_f32(a) if a.paths_f32 else part_b(a) if a.tag == "mni" else part_c(a)
    res.update({"tag": a.tag, "model": a.model, "pass": not res["fails"]})
    with open(a.out + ".part", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".part", a.out)
    print(f"CPU CHECK {a.tag}: {'PASS' if res['pass'] else 'FAIL'} {res['fails'][:5]}", flush=True)
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
