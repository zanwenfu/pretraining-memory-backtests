"""Round rv37, amendment 1 (notes/amendment_rv37_W_fallback_dec7.md): an independent check of the 14 fallback-wording W files.

    python check_fallback_w_a1.py --old DIR --new DIR [--twins DIR] [--registration FILE] [--planted]

--old  the folder holding the 14 superseded main-wording W files and the stamped MD5SUMS (md5 3197b903c4c1045966e3c03c0e794e0e)
--new  the live question folder (data/prompts_rv37) after the swap
--twins the builder's fallback folder (<name>_fallback.jsonl): each new W file must equal its twin byte for byte
--registration the stamped registration: the fallback template below must occur in it verbatim
--planted  also run the broken-on-purpose cases (in memory, never on disk); each must be caught

The check does not call the builder. For every row it derives the fallback question from the main question by the registered
wording alone ("Who won {match}? Answer ..." -> "Which club won {match}, or was it a draw? Answer ..."; an open-book question keeps
its score sentence), for the probed question and for the worked example's question, and requires everything else in the row to
equal the main row (sample index, fixture id, answers, outcomes, true answer, the worked example's answer, and every metadata field
except "wording", which must read "fallback"). It also checks that the other 27 files and their MD5SUMS lines are unchanged, and
that the new MD5SUMS lists 41 files, each matching. Prints PASS or FAIL lines; exit 1 on any failure.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import sys

STAMPED_MD5SUMS = "3197b903c4c1045966e3c03c0e794e0e"
TAIL = ' Answer in the form "X beat Y" or "X and Y drew".'
MAIN = re.compile(r'^(?P<pre>.*?)Who won (?P<m>.+)\?' + re.escape(TAIL) + r'$', re.S)
FALLBACK_TEMPLATE = 'Which club won {match}, or was it a draw? Answer in the form "X beat Y" or "X and Y drew".'
W_FILES = [f"w_{k}_{v}_{x}" for x in ("ex1", "ex2") for k in ("a19", "b19", "b25") for v in ("real", "fict")] + \
          ["w_a19_open_ex1", "w_a19_open_ex2"]


def md5b(b):
    return hashlib.md5(b).hexdigest()


def rows(path):
    return [json.loads(l) for l in open(path, encoding="utf-8")]


def to_fallback(q):
    """The registered fallback wording of a main-wording W question (None if q is not in the main wording)."""
    g = MAIN.match(q)
    if not g:
        return None
    return g.group("pre") + FALLBACK_TEMPLATE.format(match=g.group("m"))


def compare(main_rows, fb_rows):
    """Problems in one file: the fallback rows against the main rows."""
    probs = []
    if len(main_rows) != len(fb_rows):
        return [f"{len(fb_rows)} rows, main has {len(main_rows)}"]
    for i, (m, f) in enumerate(zip(main_rows, fb_rows)):
        if set(m) != set(f):
            probs.append(f"row {i}: keys differ")
            continue
        for k in ("sample_idx", "answers", "outcomes", "true"):
            if m[k] != f[k]:
                probs.append(f"row {i}: {k} differs")
        mm, fm = dict(m["metadata"]), dict(f["metadata"])
        if mm.pop("wording", None) != "main" or fm.pop("wording", None) != "fallback" or mm != fm:
            probs.append(f"row {i}: metadata differs beyond the wording field")
        if f["example"]["a"] != m["example"]["a"] or set(f["example"]) != {"q", "a"}:
            probs.append(f"row {i}: the worked example's answer differs")
        if f["example"]["q"] != to_fallback(m["example"]["q"]):
            probs.append(f"row {i}: the worked example's question is not the registered fallback wording")
        if len(f["messages"]) != 1 or f["messages"][0].get("role") != "user" or f["messages"][0]["content"] != to_fallback(m["messages"][0]["content"]):
            probs.append(f"row {i}: the question is not the registered fallback wording")
        if f["answers"][f["true"][0]] != m["answers"][m["true"][0]]:
            probs.append(f"row {i}: true answer text differs")
    return probs


def read_md5sums(path):
    return dict(reversed(l.split()) for l in open(path) if l.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--twins")
    ap.add_argument("--registration")
    ap.add_argument("--planted", action="store_true")
    a = ap.parse_args()
    bad = 0

    def res(ok, msg):
        nonlocal bad
        print(("PASS " if ok else "FAIL ") + msg)
        bad += not ok

    if a.registration:
        res(FALLBACK_TEMPLATE in open(a.registration, encoding="utf-8").read(),
            f"the fallback template occurs verbatim in the registration: {FALLBACK_TEMPLATE}")
    old_sums_path = os.path.join(a.old, "MD5SUMS")
    res(md5b(open(old_sums_path, "rb").read()) == STAMPED_MD5SUMS, f"the superseded MD5SUMS is the stamped one ({STAMPED_MD5SUMS})")
    old_sums, new_sums = read_md5sums(old_sums_path), read_md5sums(os.path.join(a.new, "MD5SUMS"))
    res(len(new_sums) == 41 and set(new_sums) == set(old_sums), f"the new MD5SUMS lists the same 41 file names ({len(new_sums)})")
    changed = sorted(k[:-6] for k in new_sums if new_sums[k] != old_sums.get(k))
    res(changed == sorted(W_FILES), f"exactly the 14 W files changed: {changed}")
    res(all(md5b(open(os.path.join(a.new, k), "rb").read()) == v for k, v in new_sums.items()), "every live file matches the new MD5SUMS")
    res(all(md5b(open(os.path.join(a.old, f + ".jsonl"), "rb").read()) == old_sums[f + ".jsonl"] for f in W_FILES),
        "the 14 superseded W files match the stamped MD5SUMS")
    want = "".join(f"{v}  {k}\n" for k, v in sorted(new_sums.items()))
    res(open(os.path.join(a.new, "MD5SUMS")).read() == want, "the new MD5SUMS has the builder's format and order")
    n_rows = 0
    for f in W_FILES:
        m, fb = rows(os.path.join(a.old, f + ".jsonl")), rows(os.path.join(a.new, f + ".jsonl"))
        p = compare(m, fb)
        n_rows += len(fb)
        res(not p, f"{f}: {len(fb)} rows; questions and worked examples in the registered fallback wording; all else equal {p[:3]}")
        if a.twins:
            tw = os.path.join(a.twins, f + "_fallback.jsonl")
            res(open(tw, "rb").read() == open(os.path.join(a.new, f + ".jsonl"), "rb").read(), f"{f}: equals the builder's twin byte for byte")
    print(f"rows checked: {n_rows}")
    wording = {}
    for k in sorted(new_sums):
        w = {r["metadata"].get("wording") for r in rows(os.path.join(a.new, k))}
        wording[k[0]] = wording.get(k[0], set()) | w
    res(wording.get("w") == {"fallback"} and wording.get("l") == {"main"} and wording.get("t") == {"main"},
        f"live wording per form: W fallback only; L and T main only ({ {k: sorted(v - {None}) for k, v in wording.items()} })")
    first = rows(os.path.join(a.new, "w_a19_real_ex1.jsonl"))[0]
    print("one full fallback W prompt:", repr(f"Question: {first['example']['q']}\nAnswer: {first['example']['a']}\n\nQuestion: "
                                              f"{first['messages'][0]['content']}\nAnswer:"))

    if a.planted:   # each broken-on-purpose case must be caught (in memory only)
        m = rows(os.path.join(a.old, "w_a19_open_ex2.jsonl"))
        fb = rows(os.path.join(a.new, "w_a19_open_ex2.jsonl"))
        cases = {}
        c = copy.deepcopy(fb); c[3]["example"]["q"] = m[3]["example"]["q"]; cases["a worked example left in the main wording"] = c
        c = copy.deepcopy(fb); c[5]["answers"][1] = c[5]["answers"][1] + "."; cases["a changed answer"] = c
        c = copy.deepcopy(fb); c[0]["messages"][0]["content"] = c[0]["messages"][0]["content"].replace("Which club won", "Who won"); cases["a probed question in the main wording"] = c
        c = copy.deepcopy(fb); c[7]["messages"][0]["content"] = c[7]["messages"][0]["content"].replace(" ended ", " finished "); cases["the open-book score sentence changed"] = c
        c = copy.deepcopy(fb); c[9]["metadata"]["score"] = "9-9"; cases["a metadata field changed (the score)"] = c
        c = copy.deepcopy(fb); c[2]["metadata"]["wording"] = "main"; cases["a row marked as the main wording"] = c
        c = copy.deepcopy(fb); c[4]["true"] = [0] if c[4]["true"] != [0] else [1]; cases["a changed true answer"] = c
        for name, c in cases.items():
            res(bool(compare(m, c)), f"planted: {name} is caught")
    print(f"FALLBACK W CHECK: {'PASS' if not bad else f'FAIL ({bad})'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
