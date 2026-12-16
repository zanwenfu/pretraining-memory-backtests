"""Round rv38's scorer, version a1 (notes/predictions_rv38_answerform.md, "Candidates and how they are scored"; the code fix of Dec 8,
2026 in notes/run_rv38_scoring_fix.md): the teacher-forced log-probability of every candidate line of a form, after the model's own
chat-formatted prompt.

Version a1 changes one thing against form_probs.py (md5 41e449d528eff87352e858afeaf93a75): on the GPU, forms T and SR are scored in
float32 arithmetic on the same 4-bit weights. The pilot's batched-scoring checks failed because 16-bit arithmetic gives two ways of
computing the same line different values (notes/run_rv38_pilot.md). For T and SR the model is loaded with every module that is not
4-bit (the embeddings, the norms and the output head) in float32, so the stream between layers, the attention and the logits are
float32, and the 4-bit NF4 weights are multiplied in float32 (bnb_4bit_compute_dtype=float32) with TF32 tensor-core products allowed
(torch.backends.cuda.matmul.allow_tf32: float32 inputs rounded to a 10-bit mantissa, float32 sums and results; the same rounding for
every path, every model and both seasons). Pure float32 products were tested and are exact but about 2.8 times as slow on form SR,
which the round's budget cannot carry (notes/run_rv38_scoring_fix.md). The weights, adapters, candidates, cuts, paths, batch shapes and
checks are those of form_probs.py. Forms L and W (scored one at a time, as rv32's reused runs were) and form MD (dry run only) load
exactly as before, with TF32 off. load() refuses if a float32 load does not give float32 embeddings, head and 4-bit products.

    python form_probs_a1.py --form F --prompts P.jsonl [P2 ...] --out-dir D --name N [--adapter RUN] [--limit K]
                         [--device cuda|cpu] [--load nf4|float32|bfloat16] [--path auto|one|batched]

F is L, W, T, SR (the four forms) or MD (the main design's "Prediction, then Score" lines; dry run only). Writes D/N__<prompts
name>.json, one row per prompt: {"sample_idx", "fixture_id", "lead", "lp": rows in rv38_forms' order}; existing outputs are skipped,
never overwritten. Prints "prefix mismatches: 0" per file (any mismatch or cut fault refuses before scoring) and the peak card memory.

The tokens of a candidate are those it has inside the full training answer: the prompt (the chat template's generation prompt), the
lead the template puts before an assistant turn (result_probs.lead_of), the line, "\\n", and the next line's first word are tokenized
together; the ids up to the newline are kept only if they are an exact prefix of that longer tokenization (the cut falls on a token
boundary), and the prompt's ids must be an exact prefix of every candidate's. Two-line candidates (SR, MD) are cut at both newlines.

Paths: "one" scores each candidate from a copy of the prompt's cache, one at a time (result_probs.py's method); "batched" expands the
prompt's cache to a fixed batch and scores the rows right-padded with an attention mask (T: one batch of 11; SR and MD: three batches
of 36, one per result line); "auto" is "one" for L and W, "batched" for T, SR and MD; "full" (checks only) scores 3 candidates (the
first, middle and last; "pick" in each output row) by full_lps(), a plain forward pass of the whole sequence with no cache. Loading on the GPU as eval_adapter.py (4-bit NF4, double quantisation, COMPUTE_DTYPE, ATTN); BASE_MODEL,
COMPUTE_DTYPE, MERGE_SYSTEM and ATTN are read as r9g_grid.py reads them. Every check raises explicitly.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
for cand in (HERE.parent, HERE.parent.parent / "code"):  # the cluster: code/rv38 -> code; the repo has no copy of result_probs.py
    if (cand / "result_probs.py").exists():
        sys.path.insert(0, str(cand))
        break
from rv38_forms import FormError, candidates, need, next_words  # noqa: E402

BATCH = {"T": 11, "SR": 36, "MD": 36}
FLOAT32_FORMS = ("T", "SR")  # version a1: float32 arithmetic (TF32 products) on an nf4 load on the GPU


class CutError(FormError):
    pass


def _rp():
    import result_probs  # noqa: imported late: it imports torch through r9g_grid
    return result_probs


def prompt_text(tok, row):
    """(prefix, lead) exactly as result_probs.openings builds them (merged system text if MERGE_SYSTEM=1)."""
    rp = _rp()
    msgs = rp.merge_system(row["messages"][:2])
    prefix = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    lead = os.environ["GRID_LEAD"] if "GRID_LEAD" in os.environ else rp.lead_of(tok, msgs)
    return prefix, lead


def enc(tok, s):
    return tok(s, add_special_tokens=False)["input_ids"]


def build(tok, row, form, end_text=None):
    """(pids, [(value, ids, cuts)]) for one prompt. cuts: the token index after each line's newline. Raises CutError on a cut that does
    not fall on a token boundary or a prompt that is not a prefix. end_text replaces every line's "\\n" (broken-on-purpose checks)."""
    prefix, lead = prompt_text(tok, row)
    pids = enc(tok, prefix)
    out = []
    for value, lines in candidates(form, row):
        nxt = next_words(lines)
        text, cuts, ids = prefix + lead, [], None
        for ln, w in zip(lines, nxt):
            text += ln + (end_text if end_text is not None else "\n")
            ids = enc(tok, text)
            ext = enc(tok, text + w)
            if ext[: len(ids)] != ids:
                raise CutError(f"{form} {value}: the cut after {ln!r} does not fall on a token boundary")
            if cuts and ids[: cuts[-1]] != prev:
                raise CutError(f"{form} {value}: the first line's ids change when the second is added")
            prev = ids
            cuts.append(len(ids))
        if ids[: len(pids)] != pids:
            raise CutError(f"{form} {value}: the prompt's ids are not a prefix of the candidate's")
        if cuts[0] <= len(pids):
            raise CutError(f"{form} {value}: no answer tokens")
        out.append((value, ids, cuts))
    if len({tuple(x[1]) for x in out}) != len(out):
        raise CutError(f"{form}: two candidates tokenize the same")
    return pids, out


def part_sums(tok_lps, k, cuts):
    """Sum of the per-token log-probabilities of each line; tok_lps[j] is the lp of token k + j."""
    bounds = [k] + list(cuts)
    return [float(sum(tok_lps[b0 - k:b1 - k])) for b0, b1 in zip(bounds[:-1], bounds[1:])]


def load(model_id, adapter=None, device="cuda", mode="nf4", float32=False):
    """float32 (version a1, nf4 only): every module that is not 4-bit in float32, the 4-bit products in float32 with TF32 allowed.
    Otherwise the registered load, with TF32 off."""
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    rp = _rp()
    if float32 and mode != "nf4":
        raise FormError(f"float32 arithmetic is a setting of the nf4 load, not of --load {mode}")
    torch.backends.cuda.matmul.allow_tf32 = bool(float32)
    if mode == "nf4":
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4",
                                 bnb_4bit_compute_dtype=torch.float32 if float32 else rp.COMPUTE)
        kw = dict(quantization_config=bnb, attn_implementation=rp.ATTN, low_cpu_mem_usage=True)
        if float32:
            kw["dtype"] = torch.float32
        if device == "cpu":
            kw["device_map"] = "cpu"
        model = AutoModelForCausalLM.from_pretrained(model_id, **kw)
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype=getattr(torch, mode), attn_implementation=rp.ATTN,
                                                     low_cpu_mem_usage=True)
        model.to(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    if float32:
        check_float32(model)
    return model


def check_float32(model):
    """Raises unless the embeddings and the output head are float32, every 4-bit layer multiplies in float32, and TF32 products are
    on (version a1's arithmetic for T and SR)."""
    import torch
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    if base.get_input_embeddings().weight.dtype != torch.float32 or base.get_output_embeddings().weight.dtype != torch.float32:
        raise FormError("float32 load: the embeddings or the output head are not float32")
    n4 = 0
    for m in base.modules():
        if type(m).__name__ == "Linear4bit" and hasattr(m, "compute_dtype"):
            n4 += 1
            if m.compute_dtype != torch.float32:
                raise FormError(f"float32 load: a 4-bit layer multiplies in {m.compute_dtype}")
    if n4 == 0:
        raise FormError("float32 load: no 4-bit layer found")
    if not torch.backends.cuda.matmul.allow_tf32:
        raise FormError("float32 load: TF32 products are not switched on")


def load_for(form, model_id, adapter=None, device="cuda", mode="nf4"):
    """The load a form is scored with (version a1): float32 arithmetic for T and SR on an nf4 load, else the registered load."""
    return load(model_id, adapter, device, mode, float32=(form in FLOAT32_FORMS and mode == "nf4"))


def _head(model, pids, device):
    import torch
    with torch.no_grad():
        h = model(input_ids=torch.tensor([pids], device=device), use_cache=True)
    return h.past_key_values, torch.log_softmax(h.logits[0, -1].float(), -1)


def expand_cache(past, n):
    """A copy of a one-row cache repeated to n rows."""
    c = copy.deepcopy(past)
    if hasattr(c, "batch_repeat_interleave"):
        c.batch_repeat_interleave(n)
    else:  # older cache layouts: one (key, value) pair per layer
        for layer in c.layers:
            layer.keys = layer.keys.repeat_interleave(n, dim=0)
            layer.values = layer.values.repeat_interleave(n, dim=0)
    return c


def score_one(model, pids, seqs, device):
    """[[lp per line] per candidate], each candidate from a copy of the prompt's cache (result_probs.py's method)."""
    import torch
    k = len(pids)
    past0, first = _head(model, pids, device)
    out = []
    for _, ids, cuts in seqs:
        x = torch.tensor([ids[k:]], device=device)
        past = copy.deepcopy(past0)
        m = torch.ones((1, k + x.shape[1] - 1), dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids=x[:, :-1], attention_mask=m, past_key_values=past, use_cache=True).logits.float()
        lp = torch.log_softmax(logits, -1).gather(2, x[:, 1:, None])[0, :, 0].tolist()
        out.append(part_sums([first[ids[k]].item()] + lp, k, cuts))
        del past, logits
    return out


def score_batched(model, pids, seqs, device, batch):
    """The same values, scoring `batch` candidates at once from the prompt's cache, right-padded with an attention mask."""
    import torch
    k = len(pids)
    past0, first = _head(model, pids, device)
    out = []
    for b0 in range(0, len(seqs), batch):
        grp = seqs[b0:b0 + batch]
        need(len(grp) == batch, f"a batch of {len(grp)} rows, not the fixed {batch}")
        L = max(len(ids) - k for _, ids, _ in grp)
        x = torch.zeros((batch, L), dtype=torch.long, device=device)
        m = torch.zeros((batch, k + L - 1), dtype=torch.long, device=device)
        m[:, :k] = 1
        for i, (_, ids, _) in enumerate(grp):
            c = ids[k:]
            x[i, :len(c)] = torch.tensor(c, device=device)
            m[i, k:k + len(c) - 1] = 1
        past = expand_cache(past0, batch)
        with torch.no_grad():
            logits = model(input_ids=x[:, :-1], attention_mask=m, past_key_values=past, use_cache=True).logits.float()
        lp = torch.log_softmax(logits, -1).gather(2, x[:, 1:, None])[:, :, 0]
        for i, (_, ids, cuts) in enumerate(grp):
            n = len(ids) - k
            out.append(part_sums([first[ids[k]].item()] + lp[i, :n - 1].tolist(), k, cuts))
        del past, logits, lp
    return out


def full_lps(model, pids, seqs, device):
    """A plain forward pass of each whole sequence, no cache: the check's reference."""
    import torch
    k = len(pids)
    out = []
    for _, ids, cuts in seqs:
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([ids], device=device)).logits.float()
        lp = torch.log_softmax(logits[0, k - 1:-1], -1).gather(1, torch.tensor(ids[k:], device=device)[:, None])[:, 0].tolist()
        out.append(part_sums(lp, k, cuts))
    return out


def rows_of(form, seqs, vals):
    """Probability-file rows in rv38_forms' layout."""
    rows = []
    for (value, _, _), v in zip(seqs, vals):
        if form in ("L", "W", "T"):
            rows.append([value, v[0]])
        elif form == "SR":
            h, a, r = value
            rows.append([h, a, r, v[0], v[1]])
        else:  # MD
            r, h, a = value
            rows.append([r, h, a, v[0], v[1]])
    return rows


def picks(n):
    """The 3 candidates (first, middle, last) that the full-pass check scores."""
    return [0, n // 2, n - 1]


def score_rows(model, tok, row, form, device, path="auto"):
    """Rows in rv38_forms' order. path "full" (the checks only): a plain forward pass of 3 candidates (picks()), their rows only."""
    pids, seqs = build(tok, row, form)
    use = ("one" if form in ("L", "W") else "batched") if path == "auto" else path
    if use == "full":
        sel = [seqs[i] for i in picks(len(seqs))]
        return rows_of(form, sel, full_lps(model, pids, sel, device)), pids, sel
    vals = score_one(model, pids, seqs, device) if use == "one" else score_batched(model, pids, seqs, device, BATCH[form])
    return rows_of(form, seqs, vals), pids, seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--form", required=True, choices=["L", "W", "T", "SR", "MD"])
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--load", default="nf4", choices=["nf4", "float32", "bfloat16"])
    ap.add_argument("--path", default="auto", choices=["auto", "one", "batched", "full"])
    a = ap.parse_args()
    from transformers import AutoTokenizer
    rp = _rp()
    tok = AutoTokenizer.from_pretrained(rp.MODEL_ID)
    todo = []
    for p in a.prompts:
        dest = os.path.join(a.out_dir, f"{a.name}__{os.path.basename(p)[:-len('.jsonl')]}.json")
        if os.path.exists(dest):
            print("exists", dest)
            continue
        rows = [json.loads(line) for line in open(p, encoding="utf-8")][: a.limit]
        for r in rows:  # every prompt's candidates are built and checked before the model is loaded
            build(tok, r, a.form)
        todo.append((p, dest, rows))
    if not todo:
        return
    import torch
    model = load_for(a.form, rp.MODEL_ID, a.adapter, a.device, a.load)
    f32 = a.form in FLOAT32_FORMS and a.load == "nf4"
    print(f"SCORING ARITHMETIC {'float32 with TF32 products (version a1: forms T and SR)' if f32 else 'as registered'}; load {a.load}; "
          f"COMPUTE_DTYPE {rp.COMPUTE}; TF32 {torch.backends.cuda.matmul.allow_tf32}", flush=True)
    for p, dest, rows in todo:
        out, t0 = [], time.time()
        for i, r in enumerate(rows):
            lp, _, _ = score_rows(model, tok, r, a.form, a.device, a.path)
            prefix, lead = prompt_text(tok, r)
            rec = {"sample_idx": r.get("sample_idx", i), "fixture_id": r["metadata"].get("fixture_id"), "lead": lead, "lp": lp}
            if a.path == "full":
                rec["pick"] = picks(len(candidates(a.form, r)))
            out.append(rec)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(rows)} done, {time.time() - t0:.0f}s", flush=True)
        print("prefix mismatches: 0")  # build() refuses before scoring on any mismatch or cut fault
        tmp = dest + ".part"
        json.dump(out, open(tmp, "w"))
        os.replace(tmp, dest)
        print(f"wrote {dest}: {len(out)} prompts in {time.time() - t0:.0f}s", flush=True)
    if a.device == "cuda":
        print(f"PEAK CARD MEMORY {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)


if __name__ == "__main__":
    main()
