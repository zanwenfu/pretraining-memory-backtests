"""Round rv42, Part C's scorer (notes/predictions_rv42_names_hidden.md, "Part C"): which club is Team A (or Team B)? Every listed name
variant of the season's 20 clubs is teacher-forced after the plain-text question; the model is a base model, no chat template.

    python club_probe_rv42.py --model DIR --tag T --cands candidates.json --plan PLAN.json --out-dir D
                              [--device cuda|cpu] [--split K] [--path cached|plain]

PLAN is a JSON list of tasks, run in order with one model load:
  {"mode": "score", "files": [F, ...], "limit": N|null}   every question's candidate log-probabilities -> D/T__score_<name>.json,
        rows [{qid, fixture_id, k, lp}] (lp in the order of candidates.json, club by club, variant by variant).
  {"mode": "check", "files": [F, ...], "limit": N}        the pilot's two scoring checks on the first N questions of each file ->
        D/T__check_<name>.json, rows [{qid, cached, one, plain}]: the cached batch as scored (split K), each candidate alone from a copy
        of the prompt's cache ("one": batched against one at a time), and a plain forward pass of each full sequence, one sequence at a
        time ("plain": the same-scoring check).
  {"mode": "gen", "files": [F, ...], "limit": N}          greedy answers (format only): no repetition penalty, at most 12 new tokens,
        one question at a time -> D/T__gen_<name>.json, rows [{qid, fixture_id, raw}].
  {"mode": "memcheck", "files": [F, ...]}                 one cached scoring of the question with the most candidate tokens (values
        discarded); prints the peak card memory against the bar of 22,000 MiB (the smaller A5000, less a margin).
Every output is written to <name>.part and renamed when complete; an existing output is skipped, never overwritten.

Tokens (registration, "Scoring and decoding"; review M2): the prompt and every candidate are encoded with the model's start token
(add_special_tokens=True, as rv37_forms.py); a tokenizer that adds any special token AFTER the text is refused. A candidate is
" {variant}" followed by a blank line; the blank line is tokenized as the model reads it inside the prompt, where the next record's
first word ("Premier") follows it: the candidate's ids must be an exact prefix of the ids with that word appended (the cut falls on a
token boundary), and the prompt's ids an exact prefix of the candidate's. All questions of a task are encoded and checked before the
model loads; "prefix mismatches: 0" is printed per file only after that.

Arithmetic (the rv38 lesson; registration "Float32 scoring"): every module that is not 4-bit in float32, the 4-bit NF4 weights (double
quantization) multiplied in float32, TF32 products on (GPU), sdpa attention. load() refuses any other state; the log prints
"SCORING ARITHMETIC float32 with TF32 products" (GPU) or "SCORING ARITHMETIC float32 (CPU)".

Paths: "cached" (registered): the prompt runs once; its cache is copied for the candidates, which run right-padded with an attention
mask, in K equal groups (K = the registered split of the model: 1, 2 or 4); only the candidates' own tokens are scored. "plain" (the
registered fallback, only after the same-scoring gate fails with no code fault): each full sequence alone, no cache.
Every check raises explicitly (never assert).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

END = "\n\n"
NEXT = "Premier"          # the first word of every record, which follows the example's blank line inside the prompt
MEM_BAR_MIB = 22000
MAX_NEW = 12


class ProbeError(Exception):
    pass


def need(ok, msg):
    if not ok:
        raise ProbeError(msg)


def enc(tok, s):
    return tok(s, add_special_tokens=True)["input_ids"]


def starts(tok, s):
    """Number of special tokens the tokenizer puts before s; refuses any special token after it (an end token)."""
    a, b = enc(tok, s), tok(s, add_special_tokens=False)["input_ids"]
    need(len(a) >= len(b) and a[len(a) - len(b):] == b, "the tokenizer adds a special token after the text (an end token)")
    return len(a) - len(b)


def flat(cands):
    """[(club index, variant)] in candidates.json order."""
    return [(i, v) for i, (_, vs) in enumerate(cands) for v in vs]


def encode(tok, prompt, cands):
    """(prompt ids, [(club index, variant, ids)]); raises on a cut off a token boundary, a prompt that is not a prefix, or two
    candidates with the same tokens."""
    pids = enc(tok, prompt)
    starts(tok, prompt)
    out = []
    for ci, v in flat(cands):
        t = prompt + " " + v + END
        ids, ext = enc(tok, t), enc(tok, t + NEXT)
        need(ext[: len(ids)] == ids, f"{v!r}: the blank line's cut does not fall on a token boundary")
        need(ids[: len(pids)] == pids, f"{v!r}: the prompt's tokens are not a prefix of the candidate's")
        need(len(ids) > len(pids), f"{v!r}: no answer tokens")
        out.append((ci, v, ids))
    need(len({tuple(x[2]) for x in out}) == len(out), "two candidates tokenize the same")
    return pids, out


def normalise(lps, cands):
    """(club probabilities normalised over the 20 clubs, candidate mass): a club's probability is the sum over its variants."""
    f = flat(cands)
    p = [0.0] * len(cands)
    for (ci, _), lp in zip(f, lps):
        p[ci] += math.exp(lp)
    mass = sum(p)
    return ([x / mass for x in p] if mass > 0 else p), mass


def parse_greedy(raw, cands):
    """The club a greedy answer names: the text before the first newline, spaces stripped, one final full stop removed, compared
    case included with each listed variant; None is "outside the list"."""
    t = raw.split("\n", 1)[0].strip()
    if t.endswith("."):
        t = t[:-1].strip()
    for ci, v in flat(cands):
        if t == v:
            return ci
    return None


# ---------------------------------------------------------------------------------------------------------------------------------
# loading and scoring (the GPU job and the CPU check import these unchanged)
# ---------------------------------------------------------------------------------------------------------------------------------
def load(model_dir, device="cuda"):
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float32)
    kw = dict(quantization_config=bnb, attn_implementation="sdpa", low_cpu_mem_usage=True, dtype=torch.float32)
    if device == "cpu":
        kw["device_map"] = "cpu"
    model = AutoModelForCausalLM.from_pretrained(model_dir, **kw)
    model.eval()
    check_float32(model, device)
    return model


def check_float32(model, device):
    import torch
    need(model.get_input_embeddings().weight.dtype == torch.float32, "the embeddings are not float32")
    need(model.get_output_embeddings().weight.dtype == torch.float32, "the output head is not float32")
    n4 = 0
    for m in model.modules():
        if type(m).__name__ == "Linear4bit":
            n4 += 1
            need(getattr(m, "compute_dtype", None) == torch.float32, f"a 4-bit layer multiplies in {getattr(m, 'compute_dtype', None)}")
    need(n4 > 0, "no 4-bit layer found")
    if device == "cuda":
        need(torch.backends.cuda.matmul.allow_tf32, "TF32 products are not switched on")
    return n4


def arithmetic_line(device):
    return "float32 with TF32 products" if device == "cuda" else "float32 (CPU)"


def _head(model, pids, device):
    import torch
    with torch.no_grad():
        h = model(input_ids=torch.tensor([pids], device=device), use_cache=True)
    return h.past_key_values, torch.log_softmax(h.logits[0, -1].float(), -1)


def expand_cache(past, n):
    """A copy of a one-row cache repeated to n rows (rv38's form_probs_a1.expand_cache)."""
    c = copy.deepcopy(past)
    if hasattr(c, "batch_repeat_interleave"):
        c.batch_repeat_interleave(n)
    else:
        for layer in c.layers:
            layer.keys = layer.keys.repeat_interleave(n, dim=0)
            layer.values = layer.values.repeat_interleave(n, dim=0)
    return c


def groups(n, split):
    need(split in (1, 2, 4, 8), f"split {split} is not 1, 2, 4 or 8")
    size = math.ceil(n / split)
    return [(b, min(b + size, n)) for b in range(0, n, size)]


def score_cached(model, pids, seqs, device, split=1):
    """Log-probability of each candidate's own tokens after the prompt's cache, in `split` right-padded groups."""
    import torch
    k = len(pids)
    past0, first = _head(model, pids, device)
    out = [None] * len(seqs)
    for b0, b1 in groups(len(seqs), split):
        grp = seqs[b0:b1]
        B = len(grp)
        L = max(len(ids) - k for _, _, ids in grp)
        if L < 2:
            for i, (_, _, ids) in enumerate(grp):
                out[b0 + i] = float(first[ids[k]].item())
            continue
        x = torch.zeros((B, L), dtype=torch.long, device=device)
        m = torch.zeros((B, k + L - 1), dtype=torch.long, device=device)
        m[:, :k] = 1
        for i, (_, _, ids) in enumerate(grp):
            c = ids[k:]
            x[i, :len(c)] = torch.tensor(c, device=device)
            m[i, k:k + len(c) - 1] = 1
        past = expand_cache(past0, B)
        with torch.no_grad():
            logits = model(input_ids=x[:, :-1], attention_mask=m, past_key_values=past, use_cache=True).logits.float()
        lp = torch.log_softmax(logits, -1).gather(2, x[:, 1:, None])[:, :, 0]
        for i, (_, _, ids) in enumerate(grp):
            n = len(ids) - k
            out[b0 + i] = float(first[ids[k]].item()) + float(sum(lp[i, :n - 1].tolist()))
        del past, logits, lp
    return out


def score_one(model, pids, seqs, device):
    """Each candidate alone, from a copy of the prompt's cache (the batching check's reference)."""
    import torch
    k = len(pids)
    past0, first = _head(model, pids, device)
    out = []
    for _, _, ids in seqs:
        c = ids[k:]
        v = float(first[c[0]].item())
        if len(c) > 1:
            x = torch.tensor([c], device=device)
            m = torch.ones((1, k + len(c) - 1), dtype=torch.long, device=device)
            past = copy.deepcopy(past0)
            with torch.no_grad():
                logits = model(input_ids=x[:, :-1], attention_mask=m, past_key_values=past, use_cache=True).logits.float()
            v += float(sum(torch.log_softmax(logits, -1).gather(2, x[:, 1:, None])[0, :, 0].tolist()))
            del past, logits
        out.append(v)
    return out


def score_plain(model, pids, seqs, device):
    """A plain forward pass of each full sequence, one at a time, no cache; only the candidate positions' logits are kept."""
    import torch
    k = len(pids)
    out = []
    for _, _, ids in seqs:
        keep = len(ids) - k + 1
        x = torch.tensor([ids], device=device)
        with torch.no_grad():
            try:
                logits = model(input_ids=x, use_cache=False, logits_to_keep=keep).logits[0, :-1].float()
            except TypeError:
                logits = model(input_ids=x, use_cache=False).logits[0, k - 1:-1].float()
        need(logits.shape[0] == len(ids) - k, "plain pass: wrong number of positions")
        out.append(float(sum(torch.log_softmax(logits, -1).gather(1, torch.tensor(ids[k:], device=device)[:, None])[:, 0].tolist())))
        del logits
    return out


def greedy(model, tok, pids, device):
    import torch
    x = torch.tensor([pids], device=device)
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    with torch.no_grad():
        g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=MAX_NEW, do_sample=False,
                           repetition_penalty=1.0, pad_token_id=pad)
    return tok.decode(g[0][len(pids):], skip_special_tokens=True)


def score(model, pids, seqs, device, split, path):
    return score_cached(model, pids, seqs, device, split) if path == "cached" else score_plain(model, pids, seqs, device)


# ---------------------------------------------------------------------------------------------------------------------------------
def rows_of(path, limit=None):
    rows = [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]
    return rows[:limit] if limit else rows


def dump(recs, out):
    with open(out + ".part", "w") as f:
        json.dump(recs, f)
    os.replace(out + ".part", out)


def name_of(f):
    return os.path.basename(f)[: -len(".jsonl")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--cands", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--split", type=int, default=1)
    ap.add_argument("--path", default="cached", choices=["cached", "plain"])
    a = ap.parse_args()
    cands = json.load(open(a.cands))
    plan = json.load(open(a.plan))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    todo, enc_cache = [], {}
    for t in plan:
        need(t["mode"] in ("score", "check", "gen", "memcheck"), f"unknown mode {t['mode']}")
        for f in t["files"]:
            out = os.path.join(a.out_dir, f"{a.tag}__{t['mode']}_{name_of(f)}.json")
            if t["mode"] != "memcheck" and os.path.exists(out):
                print("exists", out, flush=True)
                continue
            rows = rows_of(f, t.get("limit"))
            if t["mode"] == "memcheck":  # the five questions with the longest prompts stand for the file (the largest batch)
                rows = sorted(rows, key=lambda r: -len(r["prompt"]))[:5]
            for r in rows:  # every question is encoded and checked before the model loads
                if r["qid"] not in enc_cache:
                    enc_cache[r["qid"]] = encode(tok, r["prompt"], cands[r["season"]])
            print(f"prefix mismatches: 0 ({name_of(f)}, {len(rows)} questions)", flush=True)
            todo.append((t["mode"], f, out, rows))
    if not todo:
        return
    import torch
    model = load(a.model, a.device)
    print(f"SCORING ARITHMETIC {arithmetic_line(a.device)}; SCORING PATH {a.path}{' split ' + str(a.split) if a.path == 'cached' else ''}; "
          f"TF32 {torch.backends.cuda.matmul.allow_tf32}", flush=True)
    for mode, f, out, rows in todo:
        t0 = time.time()
        if mode == "memcheck":
            best = max(rows, key=lambda r: sum(len(ids) for _, _, ids in enc_cache[r["qid"]][1]))
            pids, seqs = enc_cache[best["qid"]]
            if a.device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            score(model, pids, seqs, a.device, a.split, a.path)
            if a.device == "cuda":
                peak = torch.cuda.max_memory_allocated() / 2**20
                total = torch.cuda.get_device_properties(0).total_memory / 2**20
                print(f"MEMCHECK {best['qid']}: {len(seqs)} candidates, prompt {len(pids)} tokens, split {a.split}: peak {peak:.0f} MiB "
                      f"of {total:.0f} MiB; bar {MEM_BAR_MIB} MiB: {'OVER THE BAR (flag: apply the registered split)' if peak > MEM_BAR_MIB else 'under the bar'}",
                      flush=True)
            else:
                print(f"MEMCHECK {best['qid']}: ok on the CPU (no card)", flush=True)
            continue
        recs = []
        for i, r in enumerate(rows):
            pids, seqs = enc_cache[r["qid"]]
            if mode == "score":
                recs.append({"qid": r["qid"], "fixture_id": r["fixture_id"], "k": len(pids),
                             "lp": score(model, pids, seqs, a.device, a.split, a.path)})
            elif mode == "check":
                recs.append({"qid": r["qid"], "fixture_id": r["fixture_id"],
                             "cached": score_cached(model, pids, seqs, a.device, a.split),
                             "one": score_one(model, pids, seqs, a.device), "plain": score_plain(model, pids, seqs, a.device)})
            else:
                recs.append({"qid": r["qid"], "fixture_id": r["fixture_id"], "raw": greedy(model, tok, pids, a.device)})
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(rows)} {name_of(f)} {time.time() - t0:.0f}s", flush=True)
        for x in recs:
            for key in ("lp", "cached", "one", "plain"):
                if key in x:
                    need(all(math.isfinite(v) for v in x[key]), f"{x['qid']}: a non-finite value in {key}")
        dump(recs, out)
        print(f"wrote {out}: {len(recs)} rows; TASK SECONDS {mode} {name_of(f)} {time.time() - t0:.1f}", flush=True)
    if a.device == "cuda":
        print(f"PEAK CARD MEMORY {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB (bar {MEM_BAR_MIB} MiB)", flush=True)


if __name__ == "__main__":
    main()
