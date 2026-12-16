"""Round rv39, amendment 1: tokenizer-only check of the grid rows (no model). For the first N questions of a prompts file, with the end
switch off and on: the prompt's ids are a prefix of all 36 rows, the 36 continuations have one length, and the rows' last tokens.
    python tok_check_rv39_a1.py PROBE_A1 TOKENIZER_DIR PROMPTS [N]"""
import importlib.util, json, sys
from transformers import AutoTokenizer

probe, tdir, prompts = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 4
tok = AutoTokenizer.from_pretrained(tdir, trust_remote_code=True)
rows = [json.loads(l) for l in open(prompts, encoding="utf-8")][:n]
bad = 0
for intext in (False, True):
    spec = importlib.util.spec_from_file_location("p", probe)
    P = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(P)
    P.INTEXT = intext
    for r in rows:
        q = r["messages"][0]["content"]
        p = "Question: " + P.EX_Q + "\nAnswer: " + P.EX_A + "\n\nQuestion: " + q + "\nAnswer:"
        pids = tok(p)["input_ids"]
        tails, lens = set(), set()
        for h, a in P.GRID:
            ids = P.row_ids(tok, p + " " + f"{h}-{a}" + "\n\n", False, True)
            if ids[:len(pids)] != pids:
                bad += 1
            tails.add(tuple(ids[-2:]))
            lens.add(len(ids) - len(pids))
        last = {t[-1] for t in tails}
        print(f"END_IN_TEXT {int(intext)}: prompt {len(pids)} tokens; continuation lengths {sorted(lens)}; last token of the 36 rows {sorted(last)}")
ex = tok("Answer: 0-2\n\nQuestion:")["input_ids"]
print("worked example 'Answer: 0-2\\n\\nQuestion:' ends", ex[-5:])
print("PREFIX MISMATCHES", bad)
sys.exit(1 if bad else 0)
