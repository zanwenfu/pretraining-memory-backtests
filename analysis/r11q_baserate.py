"""Round 11, fork Q: post-hoc base-rate check of the second yes/no 2x2 (asked for on Oct 27, after the first
results; not part of the rule fixed in notes/predictions_r11_Q.md, whose metric is plain accuracy at margin 0).

    python analysis/r11q_baserate.py

Concern: if fake training shifted a model's overall lean to yes or no, the real-fake gap would show on any test whose
yes rate is skewed, with no knowledge involved. Per model, for the held-out known test and the after-cutoff placebo
subset: the yes rate of training targets (real and fake), of the test and of each cell's answers; and the interaction
(known_real - known_fake) - (unknown_real - unknown_fake) in three forms that ignore the base rate:
  balanced accuracy  mean of the accuracy on yes questions and on no questions, per run, seeds averaged;
  AUC                of the seed-averaged margin (the ranking only; any lean cancels);
  recentred accuracy each run answers yes on the share of questions equal to the test's yes rate (its highest margins).
Bootstrap 95% intervals resample yes and no questions separately (2,000 draws); known minus placebo resamples the
two tests independently. Writes analysis/r11q_baserate.json.
"""
from __future__ import annotations

import json

import numpy as np

from r10_q import auc
from r11q import CELLS, HERE, R11, SEEDS, SIGN, load, placebo_ids, rows_of

B = 2000


def runs_for(tag, test, meta):
    return load(R11 / "results" / tag, f"test_{test}", meta)


def stats(runs, ids, y, w=None):
    """Interaction in the three forms for item weights w (bootstrap counts); also per-cell levels."""
    w = np.ones(len(ids)) if w is None else w
    yv = np.array([y[i] for i in ids])
    out = {}
    for form in ("bal_acc", "auc", "recentred"):
        cell = {}
        for c in CELLS:
            names = [f"{c}_s{s}" for s in SEEDS]
            m = np.array([[runs[n][i] for i in ids] for n in names])  # runs x items
            if form == "auc":
                cell[c] = 100 * auc(m.mean(0), yv, w)
                continue
            if form == "bal_acc":
                pred = m > 0
            else:
                k = yv.mean()  # recentre: the top share k of each run's margins answers yes
                pred = m > np.quantile(m, 1 - k, axis=1, keepdims=True)
            right = (pred == yv).mean(0)
            cell[c] = 100 * 0.5 * ((right * w * yv).sum() / (w * yv).sum() + (right * w * ~yv).sum() / (w * ~yv).sum())
        out[form] = {"cells": cell, "interaction": sum(s * cell[c] for c, s in zip(CELLS, SIGN))}
    return out


def boot(runs, ids, y, rng):
    yv = np.array([y[i] for i in ids])
    pos, neg = np.where(yv)[0], np.where(~yv)[0]
    draws = []
    for _ in range(B):
        w = np.zeros(len(ids))
        np.add.at(w, rng.choice(pos, len(pos)), 1)
        np.add.at(w, rng.choice(neg, len(neg)), 1)
        draws.append({f: v["interaction"] for f, v in stats(runs, ids, y, w).items()})
    return draws


def main():
    rng = np.random.default_rng(0)
    out = {}
    for tdir in sorted((R11 / "prompts" / "sft").iterdir()):
        tag = tdir.name
        tr = {f"{p}_{t}": [json.loads(l)["metadata"]["target"] for l in open(tdir / f"train_{p}_{t}.jsonl")]
              for p in ("known", "unknown") for t in ("real", "fake")}
        res = {"train_yes_rate": {k: sum(v == "yes" for v in vs) / len(vs) for k, vs in tr.items()}}
        after = [json.loads(l)["metadata"] for l in open(R11 / "prompts" / "test_after.jsonl")]
        known = [json.loads(l)["metadata"] for l in open(tdir / "test_known.jsonl")]
        # Rows are keyed by position, as in r11q.py: a few questions repeat with the same id.
        sets = {"known": (known, list(range(len(known)))),
                "placebo": (after, rows_of(after, placebo_ids(tag, after) or []))}
        draws = {}
        for name, (meta, ids) in sets.items():
            y = {i: x["answer"] == "yes" for i, x in enumerate(meta)}
            runs = runs_for(tag, "known" if name == "known" else "after", meta)
            if not ids or not all(f"{c}_s{s}" in runs for c in CELLS for s in SEEDS):
                break
            st = stats(runs, ids, y)
            r = res[name] = {"n": len(ids), "test_yes_rate": float(np.mean([y[i] for i in ids])),
                             "answers_yes_rate": {c: float(np.mean([[runs[f"{c}_s{s}"][i] > 0 for i in ids]
                                                                    for s in SEEDS])) for c in CELLS},
                             **st}
            draws[name] = boot(runs, ids, y, rng)
            for f in st:
                v = np.sort([d[f] for d in draws[name]])
                r[f]["ci95"] = [float(v[int(0.025 * B)]), float(v[int(0.975 * B) - 1])]
        if len(draws) == 2:
            res["known_minus_placebo"] = {}
            for f in ("bal_acc", "auc", "recentred"):
                v = np.sort([a[f] - b[f] for a, b in zip(draws["known"], draws["placebo"])])
                res["known_minus_placebo"][f] = {"pts": res["known"][f]["interaction"] - res["placebo"][f]["interaction"],
                                                 "ci95": [float(v[int(0.025 * B)]), float(v[int(0.975 * B) - 1])]}
        out[tag] = res
        print(f"== {tag}: training yes rate {res['train_yes_rate']}")
        for name in ("known", "placebo"):
            if name in res:
                r = res[name]
                print(f"  {name:8s} n={r['n']} test yes {r['test_yes_rate']:.2f}; answers yes "
                      + " ".join(f"{c} {v:.2f}" for c, v in r["answers_yes_rate"].items()))
                for f in ("bal_acc", "auc", "recentred"):
                    v = r[f]
                    print(f"    {f:9s} interaction {v['interaction']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]  "
                          + " ".join(f"{c} {x:.1f}" for c, x in v["cells"].items()))
        for f, v in res.get("known_minus_placebo", {}).items():
            print(f"  known minus placebo, {f}: {v['pts']:+.1f} [{v['ci95'][0]:+.1f}, {v['ci95'][1]:+.1f}]")
    (HERE / "r11q_baserate.json").write_text(json.dumps(out, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
