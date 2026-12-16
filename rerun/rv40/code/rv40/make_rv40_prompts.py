"""Round rv40 (notes/predictions_rv40_finance_probe.md): the question files the jobs read (no truth in them).

    python3 -I make_rv40_prompts.py ITEMS_JSONL OUT_DIR

From the builder's item table (items_rv40.jsonl, in each set's fixed "rv40-order"), writes OUT_DIR/{b,m,a,d}_{real,fict,shuf}.jsonl:
one row per item, in the same order in all three files of a set, each with the item id, the set, the version, the question, the window
(candidates as strings, "5.35" format) and the two worked examples. real = the firm's own question; fict = the same question and date
with the item's fictional name; shuf = the real question of the item's shuffle partner j = pi(i) (same set), scored on item i's window.
Also OUT_DIR/MD5SUMS (md5 of every file; the jobs pin the md5 of this list) and OUT_DIR/examples.json.
The examples' names are the registered ones; the build's manifest records what the name rule makes of their covers (registration:
"if not, the rule's output is used and logged"), and this script refuses to run if the two differ, so the difference is decided first.
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import build_rv40_data as B  # noqa: E402


def main(items_path, out, manifest_path=None):
    items = [json.loads(l) for l in open(items_path, encoding="utf-8")]
    if manifest_path:
        man = json.load(open(manifest_path))
        for e in man["example_names"]:
            if e["rule"] != e["registered"]:
                raise SystemExit(f"REFUSED: the name rule gives {e['rule']!r} for the example {e['registered']!r} (cover {e['cover']!r}); "
                                 "decide and log before writing questions")
    ex = [{"q": B.question(nm, end), "a": val} for nm, cik, end, val, acc in B.EXAMPLES]
    os.makedirs(out, exist_ok=True)
    by = {}
    for it in items:
        by.setdefault(it["set"], []).append(it)
    files = []
    for s, its in by.items():
        q_of = {it["cik"]: it["question"] for it in its}
        assert all(it["question"] for it in its), f"{s}: an item has no question"
        for ver in ("real", "fict", "shuf"):
            fn = f"{s.lower()}_{ver}.jsonl"
            with open(os.path.join(out, fn), "w", encoding="utf-8") as fh:
                for it in its:
                    q = {"real": it["question"], "fict": it["fict_question"], "shuf": q_of[it["partner"]]}[ver]
                    assert ver != "shuf" or it["partner"] != it["cik"]
                    fh.write(json.dumps({"item": it["id"], "set": s, "ver": ver, "question": q, "cands": [B.cstr(c) for c in it["cands"]],
                                         "examples": ex}, ensure_ascii=False) + "\n")
            files.append(fn)
    json.dump(ex, open(os.path.join(out, "examples.json"), "w"), indent=1)
    files.append("examples.json")
    with open(os.path.join(out, "MD5SUMS"), "w") as fh:
        for fn in sorted(files):
            fh.write(f"{hashlib.md5(open(os.path.join(out, fn), 'rb').read()).hexdigest()}  {fn}\n")
    print("wrote", len(files), "files;", {s: len(v) for s, v in by.items()}, "MD5SUMS",
          hashlib.md5(open(os.path.join(out, "MD5SUMS"), "rb").read()).hexdigest())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
