"""Round 19, item 7: first read of a same-platform placebo on saved outputs, no GPU.

    python analysis/r19_placebo_first_read.py

The published placebo is the interaction (known_real - known_fake) - (unknown_real - unknown_fake) on after-cutoff questions
where the plain probe of round 10 was confident (top third of the margin's distance from its median) and right. Autocast comes
from Metaculus, Good Judgment Open and CSET-Foretell, now INFER, so the same-platform subset is Metaculus and INFER. Here: the
published subset, the same subset cut to those platforms, and all same-platform test questions, each as plain and balanced
accuracy. Writes analysis/r19_placebo_first_read.json.
"""
from __future__ import annotations

import json

import numpy as np

from r11q import CELLS, HERE, R11, SEEDS, SIGN, load, placebo_ids

B = 10_000
PLATFORMS = ("metaculus", "infer")


def form(runs, ids, y, rng):
    yv = np.array([y[i] for i in ids])
    m = {c: np.array([[runs[f"{c}_s{s}"][i] > 0 for i in ids] for s in SEEDS]) for c in CELLS}
    right = {c: (v == yv).mean(0) for c, v in m.items()}
    d = sum(w * right[c] for c, w in zip(CELLS, SIGN))
    pos, neg = np.where(yv)[0], np.where(~yv)[0]
    plain = 100 * float(d.mean())
    bal = 50 * float(d[pos].mean() + d[neg].mean()) if len(pos) and len(neg) else None
    bp, bb = np.empty(B), np.empty(B)
    for b in range(B):
        i = rng.integers(0, len(d), len(d))
        bp[b] = 100 * d[i].mean()
        if len(pos) and len(neg):
            bb[b] = 50 * (d[rng.choice(pos, len(pos))].mean() + d[rng.choice(neg, len(neg))].mean())
    return {"n": len(ids), "n_yes": int(yv.sum()), "plain": plain, "plain_ci95": [float(x) for x in np.percentile(bp, [2.5, 97.5])],
            "balanced": bal, "balanced_ci95": [float(x) for x in np.percentile(bb, [2.5, 97.5])] if bal is not None else None}


def main():
    meta = [json.loads(l)["metadata"] for l in open(R11 / "prompts" / "test_after.jsonl")]
    y = {x["id"]: x["answer"] == "yes" for x in meta}
    src = {x["id"]: x["source"] for x in meta}
    known = json.load(open(HERE / "r11q.json"))
    out = {}
    for tag in ("q7i", "g2i", "mi", "l70i", "l31i"):
        ids = [x["id"] for x in meta]
        runs = load(R11 / "results" / tag, "test_after", ids)
        rng = np.random.default_rng(0)
        pl = placebo_ids(tag, meta)
        same = [i for i in ids if src[i] in PLATFORMS]
        e = out[tag] = {"known_interaction": known[tag]["test_known"]["all"]["interaction"]["pts"],
                        "published_placebo": form(runs, pl, y, rng), "same_platform_all": form(runs, same, y, rng)}
        sub = [i for i in pl if src[i] in PLATFORMS]
        e["same_platform_filtered"] = form(runs, sub, y, rng) if sub else None
    (HERE / "r19_placebo_first_read.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for t, e in out.items():
        print(t, "known", round(e["known_interaction"], 1))
        for k in ("published_placebo", "same_platform_filtered", "same_platform_all"):
            x = e[k]
            if x:
                print("  ", k, x["n"], x["n_yes"], "plain", round(x["plain"], 1), [round(v, 1) for v in x["plain_ci95"]], "bal", x["balanced"] and round(x["balanced"], 1), x["balanced_ci95"] and [round(v, 1) for v in x["balanced_ci95"]])


if __name__ == "__main__":
    main()
