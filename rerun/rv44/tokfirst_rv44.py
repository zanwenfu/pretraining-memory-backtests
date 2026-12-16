"""Round rv44, free dry run item 3b (notes/predictions_rv44_reidentify.md): with the real tokenizer (no weights), the first answer
token of every worked-example answer ("Swansea", "Stoke City", "Huddersfield") must differ from the first answer token of every
scored candidate variant of both test seasons, in place after "Answer:" (rv42's club_probe_rv42.encode, unchanged), so a partial copy
of an example answer cannot raise one candidate (the rv42 lesson: "West Brom" copied as "West" lifted "West Ham").
    python tokfirst_rv44.py --model DIR --data D --out F.json        exit 0 only if no first token is shared
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for cand in (HERE.parent / "rv42", HERE.parent.parent / "code" / "rv42"):
    if (cand / "club_probe_rv42.py").exists():
        sys.path.insert(0, str(cand))
        break
import club_probe_rv42 as CP  # noqa: E402

EXAMPLE_ANSWERS = ("Swansea", "Stoke City", "Huddersfield")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    cands = json.load(open(os.path.join(a.data, "c", "candidates.json")))
    res = {"seasons": {}, "shared": []}
    for sy, season in (("19", "2019-20"), ("25", "2025-26")):
        for w in ("main", "fb"):
            q = json.loads(open(os.path.join(a.data, "c", f"c_{sy}_A_{w}.jsonl"), encoding="utf-8").readline())
            pids, seqs = CP.encode(tok, q["prompt"], cands[season])
            _, ex = CP.encode(tok, q["prompt"], [[x, [x]] for x in EXAMPLE_ANSWERS])
            cf = {}
            for _, v, ids in seqs:
                cf.setdefault(ids[len(pids)], []).append(v)
            ef = {v: (ids[len(pids)], tok.decode([ids[len(pids)]])) for _, v, ids in ex}
            for v, (i, s) in ef.items():
                if i in cf:
                    res["shared"].append(f"{season} {w}: {v!r} starts with {s!r}, as {cf[i]}")
            res["seasons"][f"{season} {w}"] = {"example_first_tokens": {v: s for v, (i, s) in ef.items()},
                                               "candidate_first_tokens": len(cf)}
    res["pass"] = not res["shared"]
    with open(a.out + ".part", "w") as f:
        json.dump(res, f, indent=1)
    os.replace(a.out + ".part", a.out)
    print(f"TOKFIRST {'PASS' if res['pass'] else 'FAIL'}: {res['shared'] or 'no example answer shares a first token with a candidate'}; "
          f"{json.dumps(res['seasons']['2019-20 main']['example_first_tokens'])}")
    sys.exit(0 if res["pass"] else 1)


if __name__ == "__main__":
    main()
