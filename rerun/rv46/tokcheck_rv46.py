"""Round rv46, free dry run step 2 (notes/predictions_rv46_skill_forecaster.md, Free dry run): the tokens, with one model's real
tokenizer and chat template. CPU only; no model weights beyond the tokenizer, except a tiny random stand-in model that lets
train_adapter.py build its trainer. A copy of rerun/rv38/tokcheck_rv38.py (md5 aed8bbc3d19e31ed3c266469a35fd794), form SR only, on rv46's
files. Changed: the files (data/prompts_rv46: train_SR_dc, eval_SR_dc, the four tests, the head40, long and pilot files); the scorer
module (form_probs_a1.py: the same build() as form_probs.py); result_probs.py's check (form L) dropped; added: the Dixon-Coles line's
token count, each test file's longest prompt against rv38's same prompt without the line, and whether the long_* file of each test
holds that tokenizer's longest prompt (review M4); "Re-run the token check on the new strings (percent signs, decimals)" (review).

    BASE_MODEL=<hub id> [MERGE_SYSTEM=1] [COMPUTE_DTYPE=bfloat16] python tokcheck_rv46.py --tag TAG --pd46 DIR --pd32 DIR --out F.json
        [--code DIR]
Exit 1 if any check fails.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from rv38_forms import answer_lines, candidates, true_value  # noqa: E402
import form_probs_a1 as FP  # noqa: E402

TESTS = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")
LINE_START = "\n\nStatistical forecast (Dixon-Coles, earlier results only): "


def true_ids(tok, r, end_text=None):
    old = FP.candidates
    FP.candidates = lambda f, row: [(true_value(f, row["metadata"]), answer_lines(f, row))]
    try:
        _, seqs = FP.build(tok, r, "SR", end_text=end_text)
    finally:
        FP.candidates = old
    return seqs[0][1]


def rows_of(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


class _Stop(Exception):
    pass


def trl_ids(code_dir: Path, train: Path, ev: Path, tok_len: int):
    """TRL's prepared input_ids for the training and evaluation files, through train_adapter.py itself (rv38's function, unchanged)."""
    sys.path.insert(0, str(code_dir))
    import train_adapter as TA
    from transformers import LlamaConfig, LlamaForCausalLM

    class Tiny:
        @staticmethod
        def from_pretrained(*a, **k):
            cfg = LlamaConfig(vocab_size=tok_len, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                              num_key_value_heads=1, head_dim=8, max_position_embeddings=4096)
            return LlamaForCausalLM(cfg)
    got = {}

    def capture(self, *a, **k):
        got["train"] = [list(x["input_ids"]) for x in self.train_dataset]
        got["eval"] = [list(x["input_ids"]) for x in self.eval_dataset]
        got["columns"] = list(self.train_dataset.column_names)
        raise _Stop
    old = (TA.AutoModelForCausalLM, TA.SFTTrainer.train, sys.argv)
    TA.AutoModelForCausalLM = Tiny
    TA.SFTTrainer.train = capture
    with tempfile.TemporaryDirectory() as td:
        sys.argv = ["train_adapter.py", "--train", str(train), "--eval", str(ev), "--out", td, "--seed", "42"]
        try:
            TA.main()
            raise RuntimeError("train_adapter.main() returned without reaching train()")
        except _Stop:
            pass
        finally:
            TA.AutoModelForCausalLM, TA.SFTTrainer.train, sys.argv = old
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pd46", type=Path, required=True)
    ap.add_argument("--pd32", type=Path, required=True)
    ap.add_argument("--code", type=Path, default=HERE.parent)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    hfid = os.environ["BASE_MODEL"]
    tok = AutoTokenizer.from_pretrained(hfid)
    fails, rep = [], {"tag": a.tag, "model": hfid, "merge_system": os.environ.get("MERGE_SYSTEM") == "1"}
    tr, ev = a.pd46 / "train_SR_dc.jsonl", a.pd46 / "eval_SR_dc.jsonl"
    # 1-2. TRL's own text against the true candidate
    got = trl_ids(a.code, tr, ev, len(tok))
    ok, longest, starts = 0, 0, Counter()
    for split, path in (("train", tr), ("eval", ev)):
        rows = rows_of(path)
        if len(rows) != len(got[split]):
            fails.append(f"{split}: {len(got[split])} prepared rows for {len(rows)}")
            continue
        for r, ids_trl in zip(rows, got[split]):
            ids = true_ids(tok, r)
            longest = max(longest, len(ids_trl))
            if ids_trl[: len(ids)] == ids and len(ids_trl) < 768:
                ok += 1
            elif len(fails) < 40:
                fails.append(f"{split} {r['metadata']['fixture_id']}: TRL ids differ from the candidate's or the text is >= 768 (len {len(ids_trl)})")
            starts[(tuple(ids_trl[:1]), tuple(ids_trl[-2:]))] += 1
    rep["trl"] = {"rows_equal": ok, "rows": len(got["train"]) + len(got["eval"]), "longest_prepared": longest, "columns": got["columns"]}
    rep["training_text_first_and_last_ids"] = {f"{k[0]} ... {k[1]}": v for k, v in starts.items()}
    if ok != 224:
        fails.append(f"TRL text equals the candidate in {ok} of 224 rows")
    # 3. every prompt of every rv46 file: the cut on a token boundary, the prompt a prefix, candidates distinct (build raises otherwise)
    rep["files"], lens = {}, Counter()
    line_tokens = Counter()
    for p in sorted(a.pd46.glob("*.jsonl")):
        if p.name.startswith(("train_", "eval_")):
            continue
        rows = rows_of(p)
        n_ok, lp = 0, []
        for r in rows:
            try:
                pids, seqs = FP.build(tok, r, "SR")
            except FP.CutError as e:
                if len(fails) < 60:
                    fails.append(f"{p.name} {r['metadata']['fixture_id']}: {e}")
                continue
            n_ok += 1
            lp.append((len(pids), r["metadata"]["fixture_id"]))
            for _, ids, _ in seqs:
                lens[len(ids) - len(pids)] += 1
            u = r["messages"][1]["content"]
            i = u.index(LINE_START)
            line_tokens[len(FP.enc(tok, u[i:].split("\n\nPredict result")[0]))] += 1
        rep["files"][p.name] = {"rows": len(rows), "built": n_ok, "longest_prompt": max(lp)[0] if lp else None,
                                "longest_fixture": max(lp)[1] if lp else None}
        if n_ok != len(rows):
            fails.append(f"{p.name}: built {n_ok} of {len(rows)}")
    rep["sr_candidate_token_lengths"] = dict(sorted(lens.items()))
    rep["line_token_counts"] = dict(sorted(line_tokens.items()))
    # the longest prompt of each test against rv38's same prompt without the line, and the long_* files (review M4)
    rep["longest"] = {}
    for t in TESTS:
        f46 = rep["files"].get(f"{t}_dc.jsonl", {})
        lfix = {r["metadata"]["fixture_id"] for r in rows_of(a.pd46 / f"long_{t}_dc.jsonl")}
        old = max(len(FP.build(tok, r, "SR")[0]) for r in rows_of(a.pd32 / f"{t}.jsonl"))
        lmax = rep["files"].get(f"long_{t}_dc.jsonl", {}).get("longest_prompt") or 0
        rep["longest"][t] = {"rv46": f46.get("longest_prompt"), "rv38_same_file_without_line": old, "long_file_longest": lmax,
                             "longest_in_long_file": f46.get("longest_fixture") in lfix}
        if (f46.get("longest_prompt") or 0) - lmax > 5:
            fails.append(f"{t}: this tokenizer's longest prompt has {f46.get('longest_prompt')} tokens, the long file's only {lmax} (more than 5 "
                         "short: rebuild the long files by this tokenizer's lengths before the stamp)")
        if (f46.get("longest_prompt") or 0) >= 768 - 120:
            fails.append(f"{t}: a prompt of {f46.get('longest_prompt')} tokens is near the 768-token cut")
    # 4. Mistral-Nemo: default against fix_mistral_regex=True, on every new text and line
    if a.tag == "mn":
        tok2 = AutoTokenizer.from_pretrained(hfid, fix_mistral_regex=True)
        texts = [tok.apply_chat_template(FP._rp().merge_system(r["messages"]), tokenize=False) for path in (tr, ev) for r in rows_of(path)]
        n_train = len(texts)
        for t in TESTS:
            texts += [FP.prompt_text(tok, r)[0] for r in rows_of(a.pd46 / f"{t}_dc.jsonl")]
        lines = sorted({"\n".join(ls) + "\n" for r in rows_of(a.pd46 / "test_all19_dc.jsonl")[:1] for _, ls in candidates("SR", r)})
        rep["nemo_fix_mistral_regex"] = {"texts": len(texts), "training_texts": n_train,
                                         "texts_differ": sum(FP.enc(tok, x) != FP.enc(tok2, x) for x in texts),
                                         "candidate_lines": len(lines), "lines_differ": sum(FP.enc(tok, x) != FP.enc(tok2, x) for x in lines)}
    # 5. broken on purpose: a candidate ending in a blank line; a candidate without the chat template
    refused = notmpl = total = 0
    for r, ids_trl in list(zip(rows_of(tr), got["train"]))[:8]:
        total += 1
        try:
            ids = true_ids(tok, r, end_text="\n\n")
            refused += ids_trl[: len(ids)] != ids
        except FP.CutError:
            refused += 1
        plain = FP.enc(tok, r["messages"][0]["content"] + "\n" + r["messages"][1]["content"] + "\n" + "\n".join(answer_lines("SR", r)) + "\n")
        notmpl += ids_trl[: len(plain)] != plain
    rep["broken_on_purpose"] = {"blank_line_refused": refused, "no_template_refused": notmpl, "of": total}
    if refused != total or notmpl != total:
        fails.append(f"broken on purpose: blank line refused {refused} of {total}, no template {notmpl} of {total}")
    rep["failures"] = fails
    a.out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "failures"}, default=str)[:4000])
    print("TOKCHECK", a.tag, "PASSES" if not fails else f"FAILS ({len(fails)}): {fails[:8]}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
