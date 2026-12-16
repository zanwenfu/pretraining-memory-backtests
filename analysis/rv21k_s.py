"""Round rv21 (post hoc; rule fixed before computing, notes/predictions_rv21_within_model.md): knowledge or family, inside one model.
CPU only, saved answers.

    python analysis/rv21k_s.py --repo <football-llm-scaling checkout>

Names-shown Premier League 2019-20, the four arms, seeds 42-46, exact score. Each test match is grouped by its base model's direct-question
P(true) (r8_h1.knowledge): known (>= 0.5) and the rest (< 0.5). On each group, and on the difference known minus rest:
  gap   known real - known fake (the real-fake gap on the known pool)
  pc    (known real - known fake) - (unknown real - unknown fake) (the pool contrast)
Every interval is the paper's club-aware one (r18_s.t_based: dyadic club term, per-adapter seed term), with each match's contribution
centred within its group and group sizes fixed (t_groups). Holm over the four smaller knowing models, per measure.
Robustness: known against P < 0.1 only; and known against the rest inside the matches whose true score is one of the four most common
true scores among the 200. Writes analysis/rv21k_s.json.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

import r10_s
import r18_s
from r13_s import arm
from r14_s import keys_of
from r8_h1 import knowledge
from rerun_numbers import RR
from rv19o_s import ARMS, LAB, SIGN

HERE = Path(__file__).resolve().parent
T = "test_known19"
ALL5 = (42, 43, 44, 45, 46)
KNOWING = ("l31i", "l3i", "g2i", "g3i")
ALSO = ("mi",)  # reported, not tested: 14 known matches
NAME = {"l31i": "Llama-3.1-8B", "l3i": "Llama-3-8B", "g2i": "Gemma-2-9B", "g3i": "Gemma-3-12B", "mi": "Mistral-7B"}
MEASURES = {"gap": (("known_real", 1), ("known_fake", -1)), "pc": tuple((c, SIGN[c]) for c in ARMS)}


def t_groups(S, info, groups):
    """r18_s.t_based for sum over groups of sign * (the contrast's mean over the group), group sizes fixed. The club term is the dyadic
    variance of contributions centred within each group (a left-out match contributes nothing); the seed term is each adapter's spread
    of the same sum; Satterthwaite. With one group of every match it is r18_s.t_based."""
    (n, h, a, nc), = info.values()
    x = sum(c * m.mean(0) for c, _, _, m in S)
    e, point = np.zeros(n), 0.0
    for sign, g in groups:
        th = float(x[g].mean())
        point += sign * th
        e[g] += sign * n / g.sum() * (x[g] - th)
    shared = (h[:, None] == h[None, :]) | (h[:, None] == a[None, :]) | (a[:, None] == h[None, :]) | (a[:, None] == a[None, :])
    vd, iid = nc / (nc - 1) * float(e @ shared @ e) / n ** 2, float(e @ e) / (n * (n - 1))
    parts = [(max(vd, iid), nc - 1)]
    per = defaultdict(lambda: 0.0)
    for c, lab, _, m in S:
        per[lab] = per[lab] + c * sum(sign * m[:, g].mean(1) for sign, g in groups)
    seed_sd = {}
    for lab, v in per.items():
        if np.size(v) > 1:
            parts.append((float(np.var(v, ddof=1)) / np.size(v), np.size(v) - 1))
            seed_sd[lab] = 100 * float(np.std(v, ddof=1))
    var = sum(v for v, _ in parts)
    df = var ** 2 / sum(v ** 2 / d for v, d in parts)
    se = math.sqrt(var)
    t95 = stats.t.ppf(0.975, df)
    return {"point": 100 * point, "ci95": [100 * (point - t95 * se), 100 * (point + t95 * se)], "p": float(2 * stats.t.sf(abs(point) / se, df)),
            "df": df, "se": 100 * se, "se_club": 100 * math.sqrt(parts[0][0]), "seed_sd": seed_sd}


def split(runs, a, b):
    """Each measure on group a, on group b, and a minus b. a, b: boolean arrays over the season's matches in key order."""
    out = {}
    for name, cs in MEASURES.items():
        S, info = r18_s.spec([(s, LAB[c], T, runs[c]) for c, s in cs], "exact")
        assert info[T][0] == len(a)
        out[name] = {"known": t_groups(S, info, [(1, a)]), "rest": t_groups(S, info, [(1, b)]), "diff": t_groups(S, info, [(1, a), (-1, b)])}
    out["n"] = {"known": int(a.sum()), "rest": int(b.sum())}
    keys = keys_of(*runs.values())
    out["levels"] = {c: {g: 100 * float(r18_s.matrix(runs[c], keys, "exact")[:, w].mean()) for g, w in (("known", a), ("rest", b))} for c in ARMS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    a_ = ap.parse_args()
    sys.path.insert(0, str(a_.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    fam = json.load(open(HERE / "r18_s.json"))["clubs"]["family_27"]["tests"]
    meta = [json.loads(x)["metadata"] for x in open(RR / "r7f2" / "prompts" / f"{T}.jsonl")]
    true = {m["fixture_id"]: m["score"] for m in meta}
    common = [s for s, _ in Counter(true.values()).most_common(4)]
    out = {"status": "rv21, post hoc; rule fixed before computing, Nov 8, 2026", "definitions": __doc__, "seeds": list(ALL5),
           "common_scores": common, "models": {}}
    for tag in KNOWING + ALSO:
        runs = {c: arm(tag, c, T, ALL5) for c in ARMS}
        assert all(rs and len(rs) == len(ALL5) for rs in runs.values()), tag
        keys = keys_of(*runs.values())
        assert len(keys) == 200, (tag, len(keys))
        kn = knowledge(tag, T)["p"]
        p = np.array([kn[k] for k in keys])
        known, rest, low = p >= 0.5, p < 0.5, p < 0.1
        com = np.array([true[k] in common for k in keys])
        S, info = r18_s.spec([(SIGN[c], LAB[c], T, runs[c]) for c in ARMS], "exact")
        one, ref = t_groups(S, info, [(1, np.ones(len(keys), bool))]), r18_s.t_based(S, info, sum(c * m.mean() for c, _, _, m in S))
        assert abs(one["ci95"][0] - ref["ci95"][0]) < 1e-9 and abs(one["p"] - ref["p"]) < 1e-12, tag  # one group of all matches: the paper's interval
        if tag in KNOWING:  # known answer: the paper's pool contrast
            assert abs(one["point"] - fam[f"F1 interaction {NAME[tag]}"]["point"]) < 1e-9, tag
        e = out["models"][tag] = {"main": split(runs, known, rest)}
        if low.sum() >= 20:
            e["known_vs_low"] = split(runs, known, low)
        if (known & com).sum() >= 10 and (rest & com).sum() >= 10:
            e["common_scores"] = split(runs, known & com, rest & com)
    for m in ("gap", "pc"):
        h = r18_s.holm({t: out["models"][t]["main"][m]["diff"]["p"] for t in KNOWING})
        for t in KNOWING:
            d = out["models"][t]["main"][m]["diff"]
            d["p_holm"] = h[t]["p_holm"]
            d["holds"] = bool(h[t]["reject"] and d["ci95"][0] > 0)
    for t in KNOWING:
        M = out["models"][t]["main"]
        out["models"][t]["predictions"] = {"P-k1": M["gap"]["diff"]["holds"], "P-k2": M["pc"]["diff"]["holds"],
                                           "P-k3": bool(M["gap"]["rest"]["point"] < M["gap"]["known"]["point"] / 2)}
    json.dump(out, open(HERE / "rv21k_s.json", "w"), indent=1)
    f = lambda u: f"{u['point']:+.2f} [{u['ci95'][0]:+.2f}, {u['ci95'][1]:+.2f}]" + (f" Holm p {u['p_holm']:.4f}" if "p_holm" in u else f" p {u['p']:.4f}")
    print("common scores", common)
    for t, e in out["models"].items():
        for part in ("main", "known_vs_low", "common_scores"):
            if part not in e:
                continue
            x = e[part]
            print(f"{NAME[t]:13s} {part:13s} n {x['n']}")
            for m in ("gap", "pc"):
                print(f"   {m:4s} known {f(x[m]['known'])} | rest {f(x[m]['rest'])} | diff {f(x[m]['diff'])}")
            print("   levels", {c: (round(v['known'], 1), round(v['rest'], 1)) for c, v in x["levels"].items()})
        if "predictions" in e:
            print("   ", e["predictions"])


if __name__ == "__main__":
    main()
