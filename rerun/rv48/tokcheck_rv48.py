"""Round rv48's one CPU check of what changed (notes/predictions_rv48_skill_2000.md, Free dry run): the new training file and the swap
files through the real tokenizer and chat template of one model, and TRL's own training text through train_adapter.py. New file; it
imports rv46's token check (tokcheck_rv46.py, byte copy, md5 1296cd69b48273c25563306d8f4ad652) for its two functions trl_ids() and
true_ids(), unchanged, and runs rv46's checks 1-2 and 5 on rv48's files (rv46's test files did not change and passed rv46's check):
  1-2. TRL's prepared ids of every row of train_SR2000_dc.jsonl (2,000) and rv46's eval_SR_dc.jsonl (32) begin with the true
       candidate's ids and are shorter than 768 tokens (2,032 of 2,032), the longest recorded;
  3.   every row of the two swap files builds with the scorer's own build() (the prompt cut on a token boundary, candidates distinct);
  5.   broken on purpose (rv46's): a candidate ending in a blank line and one without the chat template must both differ from TRL's ids.
    BASE_MODEL=<hub id> [MERGE_SYSTEM=1] [COMPUTE_DTYPE=bfloat16] python tokcheck_rv48.py --tag TAG --pd48 DIR --pd46 DIR --code DIR --out F
Exit 1 if any check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
if hashlib.md5((HERE / "tokcheck_rv46.py").read_bytes()).hexdigest() != "1296cd69b48273c25563306d8f4ad652":
    raise SystemExit("tokcheck_rv46.py is not rv46's")
import tokcheck_rv46 as TK  # noqa: E402
from rv38_forms import answer_lines  # noqa: E402

N_ROWS = 2032


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--pd48", type=Path, required=True)
    ap.add_argument("--pd46", type=Path, required=True)
    ap.add_argument("--code", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(os.environ["BASE_MODEL"])
    fails, rep = [], {"tag": a.tag, "model": os.environ["BASE_MODEL"]}
    tr, ev = a.pd48 / "train_SR2000_dc.jsonl", a.pd46 / "eval_SR_dc.jsonl"
    got = TK.trl_ids(a.code, tr, ev, len(tok))
    ok, longest = 0, 0
    for split, path in (("train", tr), ("eval", ev)):
        rows = TK.rows_of(path)
        if len(rows) != len(got[split]):
            fails.append(f"{split}: {len(got[split])} prepared rows for {len(rows)}")
            continue
        for r, ids_trl in zip(rows, got[split]):
            ids = TK.true_ids(tok, r)
            longest = max(longest, len(ids_trl))
            if ids_trl[: len(ids)] == ids and len(ids_trl) < 768:
                ok += 1
            elif len(fails) < 40:
                fails.append(f"{split} {r['metadata']['fixture_id']}: TRL ids differ from the candidate's or the text is >= 768 (len {len(ids_trl)})")
    rep["trl"] = {"rows_equal": ok, "rows": len(got["train"]) + len(got["eval"]), "longest_prepared": longest}
    if ok != N_ROWS:
        fails.append(f"TRL text equals the candidate in {ok} of {N_ROWS} rows")
    rep["swap_files"] = {}
    for p in sorted(a.pd48.glob("swap_*.jsonl")):
        rows, n_ok, lp = TK.rows_of(p), 0, 0
        for r in rows:
            try:
                pids, _ = TK.FP.build(tok, r, "SR")
                n_ok += 1
                lp = max(lp, len(pids))
            except TK.FP.CutError as e:
                fails.append(f"{p.name} {r['metadata']['fixture_id']}: {e}")
        rep["swap_files"][p.name] = {"rows": len(rows), "built": n_ok, "longest_prompt": lp}
        if n_ok != len(rows) or len(rows) != 40:
            fails.append(f"{p.name}: built {n_ok} of {len(rows)}")
    refused = notmpl = total = 0
    for r, ids_trl in list(zip(TK.rows_of(tr), got["train"]))[:8]:
        total += 1
        try:
            ids = TK.true_ids(tok, r, end_text="\n\n")
            refused += ids_trl[: len(ids)] != ids
        except TK.FP.CutError:
            refused += 1
        plain = TK.FP.enc(tok, r["messages"][0]["content"] + "\n" + r["messages"][1]["content"] + "\n" + "\n".join(answer_lines("SR", r)) + "\n")
        notmpl += ids_trl[: len(plain)] != plain
    rep["broken_on_purpose"] = {"blank_line_refused": refused, "no_template_refused": notmpl, "of": total}
    if refused != total or notmpl != total:
        fails.append(f"broken on purpose: blank line refused {refused} of {total}, no template {notmpl} of {total}")
    rep["failures"] = fails
    a.out.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps({k: v for k, v in rep.items() if k != "failures"}, default=str)[:3000])
    print("TOKCHECK rv48", a.tag, "PASSES" if not fails else f"FAILS ({len(fails)}): {fails[:8]}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
