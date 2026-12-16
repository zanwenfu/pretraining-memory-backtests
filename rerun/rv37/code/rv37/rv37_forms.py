"""Round rv37 (notes/predictions_rv37_probes.md): forms W, L and T of the base-model probe, and the score grid scored the same way.

    python rv37_forms.py --model ID --plan PLAN.json --out-dir D --tag T [--limit N]

One model load for every task of the plan (a JSON list), run in order:
  {"mode": "score", "prompts": [F1, F2, ...], "per_pass": K}
      Each question's answers (rows' "answers", each followed by a blank line) are teacher-forced as r19_audit.py scores the 36
      scores. The files are aligned row by row (same fixture ids); one forward pass holds K consecutive matches, and within a
      match the files in the order given and each file's answers in order (registration: one match's real and fictional W, L and
      T answers, 36 sequences; two matches per open-book pass; for the second example two matches of W and L, 28 sequences, and
      four matches per open-book pass). Writes D/T__score_<name>.json per file: [{sample_idx, fixture_id, lp: [...]}].
  {"mode": "gen", "prompts": [F, ...]}
      Greedy answers for the format checks: no repetition penalty, at most 16 new tokens for W and 8 for L and T, batches of 16
      consecutive questions from question 1, left padding. Writes D/T__gen_<name>.json: [{sample_idx, fixture_id, raw_output}].
  {"mode": "grid", "prompts": [S.jsonl]}
      The paper's 36 scores as the answers of each form-S question, through the same scoring function as W, L and T (one match per
      pass), for the check that it reproduces r19_audit.py's grid. Writes D/T__fgrid_<name>.json in r19_audit.py's grid format.
  {"mode": "memcheck", "tasks": [score tasks]}
      Pilot only (review 3, minor 11): one forward pass of the largest pass the round will run (the score tasks' passes over their
      FULL files, ignoring --limit; most padded tokens), values discarded, so an out-of-memory error shows at the pilot. Writes nothing.
Every output is written to <name>.part and renamed when complete (review 3, minor 10), so a time-out never leaves a truncated file.
The prompt is "Question: {example q}\nAnswer: {example a}\n\nQuestion: {q}\nAnswer:" (plain text, no chat template), with the
worked example stored in each row (form S: r7_probe.py's). Loading: 4-bit NF4, double quantization, compute type COMPUTE_DTYPE
(default float16), attention ATTN (default sdpa), as r19_audit.py. GRID_BATCH splits a pass into smaller forward passes (OLMo's
anchor used 12) only in the grid check, so its shapes equal r19_audit.py's; W, L and T passes always run whole. Existing outputs are skipped, never overwritten; a score task with only some of its outputs present stops.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

GRID = [(h, a) for h in range(6) for a in range(6)]
MAX_NEW = {"w": 16, "l": 8, "t": 8}
END = "\n\n"


def prompt_of(row, example=None):
    ex = example or row["example"]
    return f"Question: {ex['q']}\nAnswer: {ex['a']}\n\nQuestion: {row['messages'][0]['content']}\nAnswer:"


def form_of(name):
    return os.path.basename(name)[0]


def load_rows(path, limit):
    return [json.loads(l) for l in open(path, encoding="utf-8")][:limit]


def grid_rows(path, limit, ex):
    """Form-S rows with the 36 scores as answers and r7_probe.py's worked example."""
    out = []
    for r in load_rows(path, limit):
        out.append({**r, "example": {"q": ex[0], "a": ex[1]}, "answers": [f" {h}-{a}" for h, a in GRID],
                    "fixture_id": r["metadata"].get("fixture_id")})
    return out


def score_pass(model, tok, seqs, spans, step):
    """Teacher-forced log-probability of each sequence's scored span (r19_audit.py's arithmetic), step sequences per forward pass."""
    import torch
    L = max(map(len, seqs))
    ids = torch.full((len(seqs), L), tok.pad_token_id)
    att = torch.zeros((len(seqs), L), dtype=torch.long)
    for j, s in enumerate(seqs):
        ids[j, :len(s)] = torch.tensor(s)
        att[j, :len(s)] = 1
    lp = []
    for b in range(0, len(seqs), step):
        with torch.no_grad():
            logits = model(input_ids=ids[b:b + step].cuda(), attention_mask=att[b:b + step].cuda()).logits
        for j in range(b, min(b + step, len(seqs))):
            k, n = spans[j]
            tgt = ids[j, k:n].cuda()
            lp.append(torch.log_softmax(logits[j - b, k - 1:n - 1].float(), -1).gather(1, tgt[:, None]).sum().item())
        del logits
    return lp


def encode(tok, row):
    """(sequences, scored spans, prefix mismatches) of one question's answers, as r19_audit.py builds them."""
    p = prompt_of(row)
    p_ids = tok(p, add_special_tokens=True)["input_ids"]
    seqs, spans, mismatch = [], [], 0
    for ans in row["answers"]:
        full = tok(p + ans + END, add_special_tokens=True)["input_ids"]
        k = len(p_ids)
        if full[:k] != p_ids:
            mismatch += 1
            k = next(j for j in range(min(len(full), len(p_ids))) if full[j] != p_ids[j])
        seqs.append(full)
        spans.append((k, len(full)))
    return seqs, spans, mismatch


def dump_atomic(recs, out):
    """Write to out.part, then rename: a time-out mid-write leaves no file under the output's name (review 3, minor 10)."""
    with open(out + ".part", "w") as f:
        json.dump(recs, f, indent=0)
    os.replace(out + ".part", out)


def run_memcheck(model, tok, tasks):
    """The round's largest W, L, T pass, run once (values discarded): candidates ranked by characters, the top five tokenized."""
    import torch
    cands = []
    for t in tasks:
        rows = [load_rows(f, None) for f in t["prompts"]]
        n, k = len(rows[0]), int(t["per_pass"])
        for i in range(0, n, k):
            ch = [len(prompt_of(rs[j])) + len(a) for j in range(i, min(i + k, n)) for rs in rows for a in rs[j]["answers"]]
            cands.append((len(ch) * max(ch), t["prompts"], i, k))
    best = None
    for _, files, i, k in sorted(cands, key=lambda c: -c[0])[:5]:
        rows = [load_rows(f, None) for f in files]
        seqs, spans = [], []
        for j in range(i, min(i + k, len(rows[0]))):
            for rs in rows:
                s, sp, _ = encode(tok, rs[j])
                seqs += s
                spans += sp
        size = len(seqs) * max(map(len, seqs))
        if best is None or size > best[0]:
            best = (size, seqs, spans, files, i)
    size, seqs, spans, files, i = best
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    score_pass(model, tok, seqs, spans, len(seqs))
    peak = f"{torch.cuda.max_memory_allocated() / 2**30:.2f} GB of {torch.cuda.get_device_properties(0).total_memory / 2**30:.2f} GB" \
        if torch.cuda.is_available() else "n/a (no GPU)"
    print(f"MEMCHECK largest pass: {len(seqs)} sequences x {max(map(len, seqs))} tokens ({','.join(os.path.basename(f)[:-6] for f in files)}, "
          f"rows from {i}): ok; peak GPU memory {peak}", flush=True)


def run_score(model, tok, files, per_pass, limit, outs, grid_ex=None):
    rows = [grid_rows(f, limit, grid_ex) if grid_ex else load_rows(f, limit) for f in files]
    n = len(rows[0])
    for f, rs in zip(files, rows):
        if len(rs) != n:
            raise SystemExit(f"{f}: {len(rs)} rows, expected {n}")
    for i in range(n):
        fids = {rs[i].get("fixture_id", rs[i]["metadata"].get("fixture_id")) for rs in rows}
        if len(fids) != 1:
            raise SystemExit(f"row {i}: files disagree on the fixture id {fids}")
    res = [[None] * n for _ in files]
    mismatch, t0 = 0, time.time()
    for i in range(0, n, per_pass):
        seqs, spans, where = [], [], []
        for j in range(i, min(i + per_pass, n)):
            for fi, rs in enumerate(rows):
                s, sp, mm = encode(tok, rs[j])
                mismatch += mm
                seqs += s
                spans += sp
                where += [(fi, j)] * len(s)
        # W, L and T: the whole pass at once (registration); the grid check: GRID_BATCH as r19_audit.py reads it (OLMo's anchor: 12)
        step = int(os.environ.get("GRID_BATCH", len(seqs))) if grid_ex else len(seqs)
        lp = score_pass(model, tok, seqs, spans, step)
        for (fi, j), v in zip(where, lp):
            if res[fi][j] is None:
                res[fi][j] = []
            res[fi][j].append(v)
    for fi, (f, out) in enumerate(zip(files, outs)):
        recs = []
        for j, r in enumerate(rows[fi]):
            fid = r["metadata"].get("fixture_id")
            if grid_ex:
                recs.append({"sample_idx": r["sample_idx"], "fixture_id": fid, "grid": [[h, a, l] for (h, a), l in zip(GRID, res[fi][j])]})
            else:
                recs.append({"sample_idx": r["sample_idx"], "fixture_id": fid, "lp": res[fi][j]})
        dump_atomic(recs, out)
        print(f"wrote {out}: {len(recs)} items", flush=True)
    print(f"prefix mismatches: {mismatch}; {n} matches x {len(files)} files in {time.time() - t0:.0f}s", flush=True)


def run_gen(model, tok, path, limit, out):
    import torch
    rows = load_rows(path, limit)
    max_new = MAX_NEW[form_of(path)]
    tok.padding_side = "left"
    recs, t0 = [], time.time()
    for i in range(0, len(rows), 16):
        chunk = rows[i:i + 16]
        enc = tok([prompt_of(r) for r in chunk], return_tensors="pt", padding=True, add_special_tokens=True).to("cuda")
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, seq in zip(chunk, g):
            text = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True)
            text = text.split("\n\nQuestion")[0].split("\nQuestion:")[0]
            recs.append({"sample_idx": r["sample_idx"], "fixture_id": r["metadata"].get("fixture_id"), "raw_output": text})
    tok.padding_side = "right"
    dump_atomic(recs, out)
    print(f"wrote {out}: {len(recs)} items in {time.time() - t0:.0f}s (max_new {max_new})", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    plan = json.load(open(args.plan))
    name = lambda f: os.path.basename(f)[:-len(".jsonl")]
    todo = []
    for task in plan:
        mode = task["mode"]
        if mode == "memcheck":
            todo.append(task)
            continue
        outs = [os.path.join(args.out_dir, f"{args.tag}__{ {'score': 'score', 'gen': 'gen', 'grid': 'fgrid'}[mode]}_{name(f)}.json")
                for f in task["prompts"]]
        have = [os.path.exists(o) for o in outs]
        if mode == "score" and any(have) and not all(have):
            raise SystemExit(f"partial score task: {[o for o, h in zip(outs, have) if h]} exist, others do not")
        if mode == "gen":
            for f, o, h in zip(task["prompts"], outs, have):
                if h:
                    print("exists", o)
                else:
                    todo.append({"mode": "gen", "prompts": [f], "outs": [o]})
        elif all(have):
            print("exists", outs)
        else:
            todo.append({**task, "outs": outs})
    if not any(t["mode"] != "memcheck" for t in todo):   # a retry with every output present loads no model
        return

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None or tok.pad_token == tok.eos_token:
        tok.pad_token = "<|finetune_right_pad_id|>" if "<|finetune_right_pad_id|>" in tok.get_vocab() else (tok.unk_token or tok.eos_token)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=getattr(torch, os.environ.get("COMPUTE_DTYPE", "float16")))
    model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=bnb, attn_implementation=os.environ.get("ATTN", "sdpa"),
                                                 low_cpu_mem_usage=True).eval()
    print("loaded", type(model).__name__, "compute", os.environ.get("COMPUTE_DTYPE", "float16"), "attn", os.environ.get("ATTN", "sdpa"),
          "GRID_BATCH", os.environ.get("GRID_BATCH", "all"), flush=True)
    grid_ex = None
    for task in todo:
        t0 = time.time()
        if task["mode"] == "memcheck":
            run_memcheck(model, tok, task["tasks"])
        elif task["mode"] == "score":
            run_score(model, tok, task["prompts"], int(task["per_pass"]), args.limit, task["outs"])
        elif task["mode"] == "grid":
            if grid_ex is None:
                sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # code/, where the paper's r7_probe.py lives
                from r7_probe import EX_A, EX_Q
                grid_ex = (EX_Q, EX_A)
            run_score(model, tok, task["prompts"], 1, args.limit, task["outs"], grid_ex=grid_ex)
        else:
            run_gen(model, tok, task["prompts"][0], args.limit, task["outs"][0])
        label = "largest_pass" if task["mode"] == "memcheck" else ",".join(name(f) for f in task["prompts"])
        print(f"TASK SECONDS {task['mode']} {label} {time.time() - t0:.0f}", flush=True)


if __name__ == "__main__":
    main()
