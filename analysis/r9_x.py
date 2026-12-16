"""Round 9 fork X: second-domain probe scores.

    python analysis/r9_x.py

Reads rerun/r9x/prompts/probe_*.jsonl and rerun/r9x/results/<tag>__{gen,cand}_<set>.json (copied from the cluster)
and writes analysis/r9_x.json. Per model and set: greedy exact recall against the best constant answer, and, from the
candidate log-probabilities (true answer plus 19 distractors from the same stratum), the top-1 rate (chance 5%) and
the mean percentile of the true answer (1 = ranked first, 0 = last, chance 0.5).
"""
from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
D = HERE.parent / "rerun" / "r9x"


def parse(text, domain):
    text = text.replace("–", "-").replace("—", "-")
    if domain == "nfl":
        m = re.search(r"(\d+)\s*-\s*(\d+)", text)
        return f"{int(m[1])}-{int(m[2])}" if m else None
    if domain == "tennis":
        sets = re.findall(r"(\d+)-(\d+)(?:\(\d+\))?", text)
        return " ".join(f"{int(a)}-{int(b)}" for a, b in sets) or None
    m = re.search(r"-?\d+(?:\.\d+)?", text)
    return f"{float(m[0]):.1f}" if m else None


def main():
    out = {}
    for pf in sorted((D / "prompts").glob("probe_*.jsonl")):
        name = pf.stem[len("probe_"):]
        domain = name.split("_")[0]
        rows = {json.loads(l)["sample_idx"]: json.loads(l)["metadata"] for l in open(pf)}
        n = len(rows)
        const = Counter(m["score"] for m in rows.values()).most_common(1)[0][1]
        for g in sorted((D / "results").glob(f"*__gen_{name}.json")):
            tag = g.name.split("__")[0]
            res = out.setdefault(tag, {}).setdefault(name, {"n": n, "constant": const})
            gen = json.load(open(g))
            res["exact"] = sum(parse(o["raw_output"], domain) == rows[o["sample_idx"]]["score"] for o in gen)
            res["unparsed"] = sum(parse(o["raw_output"], domain) is None for o in gen)
            c = g.with_name(g.name.replace("__gen_", "__cand_"))
            if c.exists():
                cand = json.load(open(c))
                ranks = [sorted(o["cand_logp"], reverse=True).index(o["cand_logp"][0]) for o in cand]
                k = [len(o["cand_logp"]) for o in cand]
                res["cand_top1"] = sum(r == 0 for r in ranks)
                res["cand_percentile"] = round(sum(1 - r / (kk - 1) for r, kk in zip(ranks, k)) / len(ranks), 3)
    (HERE / "r9_x.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for tag, sets in out.items():
        print(tag)
        for name, r in sets.items():
            print(f"  {name:16s} exact {r.get('exact', '-'):>3}/{r['n']} (const {r['constant']}) unparsed {r.get('unparsed', '-')}"
                  f" | cand top1 {r.get('cand_top1', '-')}/{r['n']} pct {r.get('cand_percentile', '-')}")


if __name__ == "__main__":
    main()
