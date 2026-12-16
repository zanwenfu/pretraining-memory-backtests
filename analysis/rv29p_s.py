"""Round rv29: a fair planted-memory control (owner's yes 3:58 am ET, Nov 15, 2026; hypotheses, gates and this code registered in
notes/predictions_rv29_planted_formats.md before any job). CPU only, from saved answers.

    python analysis/rv29p_s.py --repo <football-llm-scaling checkout>                  the registered analysis (writes rv29p_s.json)
    python analysis/rv29p_s.py --repo <checkout> --known-answer                        the same code on rv14's planted arm (writes nothing)

Answers: rerun/rv29/results/q7p/known_real_s<seed>__<test>.json (seeds 42-44; the four 200-match tests); gates:
rerun/rv29/results/q7i/{before,after_d<dose>}/*__gen_probe_*.json. The measures are rv14p_s.planted_arm's, unchanged: the names gain
(Eq. 1) with the 2019-20 terms on one half only and the 2025-26 terms on all 200 matches, club-aware (rv11_s.club_t on
r18_s.unlock_terms); the contrast between the halves; each half against the never-planted arm (paired by seed); accuracy; the
2025-26 cost to general ability.
  S1  the planted half's names gain is at least +10 points with its club-aware 95% interval above 0
  S2  the unplanted half's names gain has a club-aware 95% interval that includes 0
  Success: S1 and S2.  Reported whatever happens: the contrast, each half against the never-planted arm, the planted half against
  rv14's planted arm (the effect of format alone, paired by seed), the size prediction (0.42-1.19 times G1's planted share), the cost.
--known-answer runs planted_arm() on rv14's planted arm (rerun/rv14/results/q7p) and requires every value to equal rv14p_s.json's
"planted" record.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import r18_s
import rv14p_s
from rerun_numbers import RR, load_rows
from rv11_s import club_t, pl_runs
from rv12_s import club_v, slim, sub, vals

HERE = Path(r10_s.__file__).resolve().parent
T19, M19, T25, M25 = "test_known19", "test_known19_mask", "test_known25", "test_known25_mask"
SEEDS = (42, 43, 44)


def load_arm(d):
    return {t: [{r["match"]: r for r in load_rows(d / f"known_real_s{s}__{t}.json", f"{r10_s.P7}/{t}.jsonl", r10_s.PARSE)} for s in SEEDS]
            for t in (T19, M19, T25, M25)}


def planted_arm(new, planted, unplanted):
    """rv14p_s.planted_arm with the arm's answers passed in (the same code, line for line, otherwise)."""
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
    out["cost_2025_26"] = slim(club_v([(1.0, "p", "test_known25", vals(new["test_known25"], hit)),
                                       (-1.0, "o", "test_known25", vals(old["test_known25"], hit))]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--dose", type=int, default=10)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    planted, unplanted = rv14p_s.split()
    if args.known_answer:
        got = planted_arm(load_arm(RR / "rv14" / "results" / "q7p"), planted, unplanted)
        ref = json.load(open(HERE / "rv14p_s.json"))["planted"]
        bad = []

        def walk(a, b, path):
            if isinstance(b, dict):
                for k in b:
                    walk(a.get(k) if isinstance(a, dict) else None, b[k], f"{path}.{k}")
            elif isinstance(b, list):
                if not isinstance(a, list) or len(a) != len(b) or any(abs(x - y) > 1e-9 for x, y in zip(a, b)):
                    bad.append((path, a, b))
            elif isinstance(b, bool) or isinstance(b, str):
                if a != b:
                    bad.append((path, a, b))
            elif isinstance(b, (int, float)):
                if a is None or abs(a - b) > 1e-9:
                    bad.append((path, a, b))
        walk(json.loads(json.dumps(got, default=float)), ref, "planted")
        print("planted half", round(got["planted"]["point"], 1), [round(x, 1) for x in got["planted"]["ci95"]])
        print("KNOWN ANSWER", "PASSES: every value equals rv14p_s.json's planted record" if not bad else f"FAILS: {bad[:5]}")
        sys.exit(1 if bad else 0)
    new = load_arm(RR / "rv29" / "results" / "q7p")
    rv14_arm = load_arm(RR / "rv14" / "results" / "q7p")
    out = {"status": "registered: notes/predictions_rv29_planted_formats.md, before any job", "definitions": __doc__,
           "split": {"planted": planted, "unplanted": unplanted}, "planted": planted_arm(new, planted, unplanted)}
    # The effect of format alone: the planted half's names gain, this arm minus rv14's planted arm, paired by seed.
    keys = set(planted)
    h = lambda r: dict(r, **{T19: sub(r[T19], keys), M19: sub(r[M19], keys)})
    out["format_effect_planted_half"] = slim(club_t(r18_s.unlock_terms("n", h(new)) + r18_s.unlock_terms("o", h(rv14_arm), -1)))
    gate = json.load(open(RR / "rv29" / "results" / "q7i" / f"gate_d{args.dose}.json"))
    share = gate["after_planted_half"]  # matches of 100 = percent
    out["size_prediction"] = {"G1_planted_share_pct": share, "range": [0.42 * share, 1.19 * share],
                              "inside": bool(0.42 * share <= out["planted"]["planted"]["point"] <= 1.19 * share)}
    out["gate"] = gate
    print(json.dumps({k: out["planted"][k] for k in ("planted", "unplanted", "rule")}, default=float)[:800])
    (HERE / "rv29p_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
