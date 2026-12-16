"""Blind review 14, item 13: the split and the free controls for the planted-memory check (notes/predictions_rv14_planted.md,
a draft, not approved). Saved outputs only, CPU. Added after blind review 14 (post hoc); nothing here enters the paper.

    python analysis/rv14p_s.py --repo <football-llm-scaling checkout>

  split     The planted half: the 200 fixture ids of the 2019-20 test, sorted, permuted by numpy default_rng(20261103); the
            first 100 are planted, the other 100 are not. Fixed before any run.
  halves    For each model's existing real Premier League arm (never planted), seeds 42-44: the unlock (Eq. 1) with the
            2019-20 terms on one half only and the 2025-26 terms on all 200 matches, for each half; and the planted-minus-
            unplanted contrast (2019-20 shown minus hidden, planted half minus unplanted half; the 2025-26 terms cancel),
            club-aware as everywhere else (rv12_s.club_v, per-match weights +2 and -2). For Qwen2.5-7B-Instruct this is the
            never-planted control the design compares with; for the knowing models it shows how wide a half's interval is
            when the recall is real.
  planted  (after the arms ran; owner's yes 4:52 pm ET, Nov 3) the same halves for the planted model's real Premier League
            arm (rerun/rv14/results/q7p, seeds 42-44), the success rule of notes/predictions_rv14_planted.md (S1: the planted
            half's unlock at least +10 with its interval above 0; S2: the unplanted half's interval includes 0), and the
            planted arm against the never-planted arm on each half (paired by seed, club-aware).
Writes analysis/rv14p_s.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

import r10_s
import r18_s
from rerun_numbers import RR, load_rows
from rv11_s import club_t, pl_runs
from rv12_s import club_v, slim, sub, vals

HERE = Path(__file__).resolve().parent
T19, M19 = "test_known19", "test_known19_mask"
MODELS = ("q7i", "l31i", "l3i", "mi", "g2i", "g3i", "l70i")


def split():
    ids = sorted(json.loads(line)["metadata"]["fixture_id"] for line in open(RR / "r7f2" / "prompts" / f"{T19}.jsonl"))
    p = [int(x) for x in np.random.default_rng(20261103).permutation(ids)]
    return sorted(p[:100]), sorted(p[100:])


def halves(planted, unplanted):
    out = {}
    w = {**{k: 2.0 for k in planted}, **{k: -2.0 for k in unplanted}}
    hit = lambda r: float(r10_s.hit(r, "exact"))
    for tag in MODELS:
        r, seeds = pl_runs(tag)
        ix = [i for i, s in enumerate(seeds) if s in (42, 43, 44)]
        r = {t: [rs[i] for i in ix] for t, rs in r.items()}
        e = out[tag] = {"seeds": [seeds[i] for i in ix]}
        for name, keys in (("planted", set(planted)), ("unplanted", set(unplanted))):
            h = dict(r, **{T19: sub(r[T19], keys), M19: sub(r[M19], keys)})
            e[name] = slim(club_t(r18_s.unlock_terms("u", h)))
        e["contrast"] = slim(club_v([(1.0, "kr", T19, vals(r[T19], hit, w=w)), (-1.0, "kr", M19, vals(r[M19], hit, w=w))]))
        e["whole"] = slim(club_t(r18_s.unlock_terms("u", r)))
    return out


def direct(planted, unplanted):
    """The direct question to the base model before and after planting (rerun/rv14/results/q7i/{before,after_d10}), chat and
    plain forms: matches with P(true) >= 0.5 (rv14_check.known, the gate's measure) and greedy exact hits, by half."""
    sys.path.insert(0, str(RR / "rv14"))
    from rv14_check import known
    truth = {}
    for t in (T19, "test_known25"):
        for line in open(RR / "r7f2" / "prompts" / f"{t}.jsonl"):
            md = json.loads(line)["metadata"]
            truth[md["fixture_id"]] = md["score"]
    D = RR / "rv14" / "results" / "q7i"
    halves_ = {"planted": set(planted), "unplanted": set(unplanted)}
    out = {}
    for form in ("chat", "plain"):
        for when, sub_ in (("before", "before"), ("after", "after_d10")):
            for t in (T19, "test_known25"):
                g = D / sub_ / f"{when}_{form}__grid_probe_{t}.json"
                if not g.exists():
                    continue
                k, pt = known(g, truth)
                gen = {r["fixture_id"]: re.match(r"\s*(\d+)\s*-\s*(\d+)", r["raw_output"]) for r in json.load(open(D / sub_ / f"{when}_{form}__gen_probe_{t}.json"))}
                right = {f: bool(m) and f"{m.group(1)}-{m.group(2)}" == truth[f] for f, m in gen.items()}
                e = out.setdefault(f"{form} {when} {t}", {})
                e["known_all"], e["n"] = sum(k.values()), len(k)
                if t == T19:
                    for h, ks in halves_.items():
                        e[f"known_{h}"] = sum(k[f] for f in ks)
                        e[f"greedy_right_{h}"] = sum(right[f] for f in ks)
                        e[f"mean_p_true_{h}"] = float(np.mean([pt[f] for f in ks]))
                else:
                    e["greedy_right_all"] = sum(right.values())
    return out


def planted_arm(planted, unplanted):
    new = {t: [{r["match"]: r for r in load_rows(RR / "rv14" / "results" / "q7p" / f"known_real_s{s}__{t}.json",
                                                   f"{r10_s.P7}/{t}.jsonl", r10_s.PARSE)} for s in (42, 43, 44)]
           for t in ("test_known19", "test_known19_mask", "test_known25", "test_known25_mask")}
    old, _ = pl_runs("q7i")
    out = {}
    for name, keys in (("planted", set(planted)), ("unplanted", set(unplanted))):
        h = lambda r: dict(r, **{T19: sub(r[T19], keys), M19: sub(r[M19], keys)})
        out[name] = slim(club_t(r18_s.unlock_terms("u", h(new))))
        out[f"{name}_minus_never_planted"] = slim(club_t(r18_s.unlock_terms("n", h(new)) + r18_s.unlock_terms("o", h(old), -1)))
    w = {**{k: 2.0 for k in planted}, **{k: -2.0 for k in unplanted}}
    hit = lambda r: float(r10_s.hit(r, "exact"))
    out["contrast"] = slim(club_v([(1.0, "kr", T19, vals(new[T19], hit, w=w)), (-1.0, "kr", M19, vals(new[M19], hit, w=w))]))
    out["whole"] = slim(club_t(r18_s.unlock_terms("u", new)))
    s1 = out["planted"]["point"] >= 10 and out["planted"]["ci95"][0] > 0
    s2 = out["unplanted"]["ci95"][0] <= 0 <= out["unplanted"]["ci95"][1]
    out["rule"] = {"S1_planted_unlock_at_least_10_and_above_0": bool(s1), "S2_unplanted_includes_0": bool(s2), "success": bool(s1 and s2)}
    acc = lambda rs, keys=None: 100 * float(np.mean([hit(run[k]) for run in rs for k in run if keys is None or k in keys]))
    out["accuracy"] = {f"{arm} {t} {name}": acc(rs[t], keys) for arm, rs in (("planted arm", new), ("never-planted arm", old))
                       for t in (T19, M19) for name, keys in (("planted", set(planted)), ("unplanted", set(unplanted)))}
    out["accuracy"].update({f"{arm} test_known25": acc(rs["test_known25"]) for arm, rs in (("planted arm", new), ("never-planted arm", old))})
    # cost to general ability: 2025-26 names-shown accuracy, planted arm minus never-planted arm (exact score, club-aware)
    out["cost_2025_26"] = slim(club_v([(1.0, "p", "test_known25", vals(new["test_known25"], hit)),
                                       (-1.0, "o", "test_known25", vals(old["test_known25"], hit))]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    planted, unplanted = split()
    out = {"status": "post hoc: added after blind review 14 on Nov 3, 2026; a draft design's controls, not in the paper",
           "definitions": __doc__, "split": {"planted": planted, "unplanted": unplanted}, "halves": halves(planted, unplanted),
           "planted": planted_arm(planted, unplanted), "direct": direct(planted, unplanted)}
    print("planted arm", json.dumps(out["planted"], default=float)[:1500], flush=True)
    for t, e in out["halves"].items():
        print(t, {k: (round(v["point"], 1), [round(x, 1) for x in v["ci95"]]) for k, v in e.items() if k != "seeds"}, flush=True)
    (HERE / "rv14p_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
