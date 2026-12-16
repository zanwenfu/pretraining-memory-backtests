"""Round rv38, free dry run step 2 (notes/predictions_rv38_answerform.md): the tokens, with one model's real tokenizer and chat template.
CPU only; no model weights beyond the tokenizer, except a tiny random stand-in model that lets train_adapter.py build its trainer.

    BASE_MODEL=<hub id> [MERGE_SYSTEM=1] [COMPUTE_DTYPE=bfloat16] python tokcheck_rv38.py --tag TAG --pd32 DIR --pd38 DIR --out F.json
        [--code DIR]

Checks (each raises or is counted as a failure; exit 1 if any fails):
  1. TRL's own text: code/train_adapter.py itself runs (unchanged) for every form's training and evaluation file, with the real
     tokenizer and settings, a tiny stand-in model and its train() replaced by a capture of TRL's prepared datasets; for every row the
     true candidate's ids (form_probs.build) must equal the first ids of the prepared text, and every prepared text must be < 768.
  2. Start ids of prompts and training texts (recorded; the scorer's prompt ids must be the prepared text's first ids, checked by 1).
  3. Every test prompt (four files) in every form: the cut on a token boundary, the prompt a prefix, candidates distinct (build raises
     otherwise); the longest prompt; the token lengths of T's 11 and SR's 108 rows.
  4. Llama-3-8B and Qwen2.5-7B: result_probs.py's three sequences equal form L's built ids on every test prompt.
  5. Mistral-Nemo: the number of texts and lines whose ids differ with fix_mistral_regex=True.
  6. Broken on purpose: a candidate ending in "\\n\\n" is refused (a cut fault, or ids that differ from TRL's text) on the first 8 rows
     of every form; a candidate tokenized without the chat template differs from TRL's text.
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
from rv38_forms import FORMS, answer_lines, candidates, true_value  # noqa: E402
import form_probs as FP  # noqa: E402


def true_ids(tok, r, form, end_text=None):
    """The ids of a training answer's own first line(s), built by form_probs.build itself (its candidate list replaced, for this call
    only, by the one true candidate: a training score outside the 36-score grid is not among SR's 108 rows)."""
    old = FP.candidates
    FP.candidates = lambda f, row: [(true_value(f, row["metadata"]), answer_lines(f, row))]
    try:
        _, seqs = FP.build(tok, r, form, end_text=end_text)
    finally:
        FP.candidates = old
    return seqs[0][1]

TESTS = ("test_all19", "test_all19_mask", "test_all25", "test_all25_mask")


def rows_of(p):
    return [json.loads(line) for line in open(p, encoding="utf-8")]


class _Stop(Exception):
    pass


def trl_ids(code_dir: Path, train: Path, ev: Path, tok_len: int):
    """TRL's prepared input_ids for the training and evaluation files, through train_adapter.py itself."""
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
    ap.add_argument("--pd32", type=Path, required=True)
    ap.add_argument("--pd38", type=Path, required=True)
    ap.add_argument("--code", type=Path, default=HERE.parent)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    hfid = os.environ["BASE_MODEL"]
    tok = AutoTokenizer.from_pretrained(hfid)
    fails, rep = [], {"tag": a.tag, "model": hfid, "merge_system": os.environ.get("MERGE_SYSTEM") == "1"}
    files = {"L": (a.pd32 / "train_known_real.jsonl", a.pd32 / "eval_small.jsonl")}
    for f in ("W", "T", "SR"):
        files[f] = (a.pd38 / f"train_{f}.jsonl", a.pd38 / f"eval_{f}.jsonl")
    # 1-2. TRL's own text against the true candidate
    rep["trl"], starts = {}, Counter()
    for form in FORMS:
        tr, ev = files[form]
        got = trl_ids(a.code, tr, ev, len(tok))
        ok, longest = 0, 0
        for split, path in (("train", tr), ("eval", ev)):
            rows = rows_of(path)
            if len(rows) != len(got[split]):
                fails.append(f"{form} {split}: {len(got[split])} prepared rows for {len(rows)}")
                continue
            for r, ids_trl in zip(rows, got[split]):
                ids = true_ids(tok, r, form)
                longest = max(longest, len(ids_trl))
                if ids_trl[: len(ids)] == ids and len(ids_trl) < 768:
                    ok += 1
                elif len(fails) < 40:
                    fails.append(f"{form} {split} {r['metadata']['fixture_id']}: TRL ids differ from the candidate's "
                                 f"(first difference at {next((i for i, (x, y) in enumerate(zip(ids_trl, ids)) if x != y), min(len(ids), len(ids_trl)))}, "
                                 f"len {len(ids_trl)})")
                starts[(tuple(ids_trl[:1]), tuple(ids_trl[-2:]))] += 1
        rep["trl"][form] = {"rows_equal": ok, "rows": len(got["train"]) + len(got["eval"]), "longest_prepared": longest,
                            "columns": got["columns"]}
    rep["training_text_first_and_last_ids"] = {f"{k[0]} ... {k[1]}": v for k, v in starts.items()}
    # 3. every test prompt in every form
    rep["tests"], lens = {}, {"T": Counter(), "SR": Counter()}
    longest_prompt, bos = 0, Counter()
    for t in TESTS:
        rows = rows_of(a.pd32 / f"{t}.jsonl")
        n_ok = Counter()
        for r in rows:
            for form in FORMS:
                try:
                    pids, seqs = FP.build(tok, r, form)
                except FP.CutError as e:
                    if len(fails) < 60:
                        fails.append(f"{t} {r['metadata']['fixture_id']} {form}: {e}")
                    continue
                n_ok[form] += 1
                if form in lens:
                    for _, ids, _ in seqs:
                        lens[form][len(ids) - len(pids)] += 1
            longest_prompt = max(longest_prompt, len(pids))
            bos[tuple(pids[:1])] += 1
        rep["tests"][t] = dict(n_ok)
    rep["longest_prompt"] = longest_prompt
    rep["prompt_first_ids"] = {str(k): v for k, v in bos.items()}
    rep["candidate_token_lengths"] = {f: dict(sorted(c.items())) for f, c in lens.items()}
    if longest_prompt >= 768 - 40:
        fails.append(f"a test prompt of {longest_prompt} tokens is near the 768-token cut")
    # 4. result_probs.py's sequences equal form L's
    if a.tag in ("l3i", "q7i"):
        rp = FP._rp()
        bad = 0
        for t in TESTS:
            for r in rows_of(a.pd32 / f"{t}.jsonl"):
                pids_r, seqs_r, _ = rp.openings(tok, r)
                pids, seqs = FP.build(tok, r, "L")
                bad += pids_r != pids or [s for s in seqs_r] != [ids for _, ids, _ in seqs]
        rep["result_probs_equal_form_L"] = {"differ": bad, "prompts": 4 * 380}
        if bad:
            fails.append(f"result_probs.py's sequences differ from form L's in {bad} prompts")
    # 5. Mistral-Nemo: default against fix_mistral_regex=True
    if a.tag == "mn":
        tok2 = AutoTokenizer.from_pretrained(hfid, fix_mistral_regex=True)
        texts = []
        for form in FORMS:
            for path in files[form]:
                for r in rows_of(path):
                    texts.append(tok.apply_chat_template(FP._rp().merge_system(r["messages"]), tokenize=False))
        n_train = len(texts)
        lines = set()
        for t in TESTS:
            for r in rows_of(a.pd32 / f"{t}.jsonl"):
                texts.append(FP.prompt_text(tok, r)[0])
                for form in FORMS:
                    for _, ls in candidates(form, r):
                        lines.add("\n".join(ls) + "\n")
        lines = sorted(lines)
        d_text = sum(FP.enc(tok, x) != FP.enc(tok2, x) for x in texts)
        d_line = sum(FP.enc(tok, x) != FP.enc(tok2, x) for x in lines)
        rep["nemo_fix_mistral_regex"] = {"texts": len(texts), "training_texts": n_train, "texts_differ": d_text,
                                         "candidate_lines": len(lines), "lines_differ": d_line}
    # 6. broken on purpose
    refused, total, notmpl = 0, 0, 0
    for form in FORMS:
        tr, _ = files[form]
        got = trl_ids(a.code, tr, files[form][1], len(tok))
        for r, ids_trl in list(zip(rows_of(tr), got["train"]))[:8]:
            total += 1
            try:
                ids = true_ids(tok, r, form, end_text="\n\n")
                refused += ids_trl[: len(ids)] != ids
            except FP.CutError:
                refused += 1
            plain = FP.enc(tok, r["messages"][0]["content"] + "\n" + r["messages"][1]["content"] + "\n"
                           + "\n".join(answer_lines(form, r)) + "\n")
            notmpl += ids_trl[: len(plain)] != plain
    rep["broken_on_purpose"] = {"blank_line_refused": refused, "no_template_refused": notmpl, "of": total}
    if refused != total or notmpl != total:
        fails.append(f"broken on purpose: blank line refused {refused} of {total}, no template {notmpl} of {total}")
    for form in FORMS:
        if rep["trl"][form]["rows_equal"] != rep["trl"][form]["rows"]:
            fails.append(f"{form}: TRL text equals the candidate in {rep['trl'][form]['rows_equal']} of {rep['trl'][form]['rows']} rows")
    for t, d in rep["tests"].items():
        if any(d.get(f, 0) != 380 for f in FORMS):
            fails.append(f"{t}: forms built {d}")
    rep["failures"] = fails
    a.out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "failures"}, default=str)[:4000])
    print("TOKCHECK", a.tag, "PASSES" if not fails else f"FAILS ({len(fails)}): {fails[:8]}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
