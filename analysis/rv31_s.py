"""Round rv31: a redesigned planted-memory positive control (owner's "Yes, run it (Recommended)", 6:34 pm ET, Nov 15, 2026; gates,
success rule and this code registered in notes/predictions_rv31_planted_cpt.md before any GPU job). CPU only, from saved answers.

    python analysis/rv31_s.py --repo <football-llm-scaling checkout>                  the registered analysis (writes rv31_s.json)
    python analysis/rv31_s.py --repo <checkout> --known-answer                        rv29p_s's code on rv14's planted arm (writes nothing)

Answers: rerun/rv31/results/q7p/known_real_s<seed>__<test>.json (P's forecaster, seeds 42-44, the four 200-match tests) and q7s (S's);
gate record rerun/rv31/results/q7i/gate_d<dose>.json. The measures are rv29p_s.planted_arm's (rv14p_s's), unchanged, on P's forecaster:
the names gain (Eq. 1) with the 2019-20 terms on one half only and the 2025-26 terms on all 200 matches, club-aware.
  S1  P's planted-half names gain is at least +10 points with its club-aware 95% interval above 0
  S2  P's unplanted-half names gain has a club-aware 95% interval that includes 0
  Success: S1 and S2.
Reported whatever happens: P minus S on each half (paired by seed and match); S's names gain on each half; the contrast between the
halves and each half against the never-planted arm (rv29p_s); the size prediction (0.42-1.19 times G1's planted share); P against S on
2025-26 names-shown accuracy; the gate record.
--known-answer runs rv29p_s.planted_arm on rv14's planted arm and requires every value to equal rv14p_s.json's "planted" record
(+4.2 [-4.1, +12.4] on the planted half).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

HERE_CODE = Path(__file__).resolve().parent
for cand in (HERE_CODE.parent / "analysis_rv29_30" / "rv29p_s.py", HERE_CODE / "rv29p_s.py"):
    if cand.exists():
        spec = importlib.util.spec_from_file_location("rv29p_s", cand)
        rv29p_s = importlib.util.module_from_spec(spec); sys.modules["rv29p_s"] = rv29p_s; spec.loader.exec_module(rv29p_s)
        break
else:
    raise SystemExit("rv31_s: rv29p_s.py not found")

import r10_s
import r18_s
import rv14p_s
from rerun_numbers import RR
from rv11_s import club_t
from rv12_s import club_v, slim, sub, vals

HERE = Path(r10_s.__file__).resolve().parent
T19, M19, T25, M25 = rv29p_s.T19, rv29p_s.M19, rv29p_s.T25, rv29p_s.M25


def halves_of(arm, planted, unplanted, sign_tag="s"):
    out = {}
    for name, keys in (("planted", set(planted)), ("unplanted", set(unplanted))):
        h = lambda r, k=keys: dict(r, **{T19: sub(r[T19], k), M19: sub(r[M19], k)})
        out[name] = slim(club_t(r18_s.unlock_terms(sign_tag, h(arm))))
    return out


def p_minus_s(P, S, planted, unplanted):
    out = {}
    for name, keys in (("planted", set(planted)), ("unplanted", set(unplanted))):
        h = lambda r, k=keys: dict(r, **{T19: sub(r[T19], k), M19: sub(r[M19], k)})
        out[name] = slim(club_t(r18_s.unlock_terms("p", h(P)) + r18_s.unlock_terms("s", h(S), -1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--known-answer", action="store_true")
    ap.add_argument("--dose", type=int, default=10)
    ap.add_argument("--results", type=Path, default=None, help="default: RR/rv31/results")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    planted, unplanted = rv14p_s.split()
    if args.known_answer:
        got = rv29p_s.planted_arm(rv29p_s.load_arm(RR / "rv14" / "results" / "q7p"), planted, unplanted)
        ref = json.load(open(HERE / "rv14p_s.json"))["planted"]
        bad = []

        def walk(a, b, path):
            if isinstance(b, dict):
                for k in b:
                    walk(a.get(k) if isinstance(a, dict) else None, b[k], f"{path}.{k}")
            elif isinstance(b, list):
                if not isinstance(a, list) or len(a) != len(b) or any(abs(x - y) > 1e-9 for x, y in zip(a, b)):
                    bad.append((path, a, b))
            elif isinstance(b, (bool, str)):
                if a != b:
                    bad.append((path, a, b))
            elif isinstance(b, (int, float)):
                if a is None or abs(a - b) > 1e-9:
                    bad.append((path, a, b))
        walk(json.loads(json.dumps(got, default=float)), ref, "planted")
        print("rv14 planted half", round(got["planted"]["point"], 1), [round(x, 1) for x in got["planted"]["ci95"]])
        print("KNOWN ANSWER", "PASSES: every value equals rv14p_s.json's planted record" if not bad else f"FAILS: {bad[:5]}")
        sys.exit(1 if bad else 0)
    res = args.results or (RR / "rv31" / "results")
    P, S = rv29p_s.load_arm(res / "q7p"), rv29p_s.load_arm(res / "q7s")
    out = {"status": "registered: notes/predictions_rv31_planted_cpt.md, before any GPU job", "definitions": __doc__,
           "split": {"planted": planted, "unplanted": unplanted},
           "P": rv29p_s.planted_arm(P, planted, unplanted),
           "S_halves": halves_of(S, planted, unplanted),
           "P_minus_S": p_minus_s(P, S, planted, unplanted)}
    hit = lambda r: float(r10_s.hit(r, "exact"))
    out["P_minus_S_2025_26_shown"] = slim(club_v([(1.0, "p", T25, vals(P[T25], hit)), (-1.0, "s", T25, vals(S[T25], hit))]))
    gate = json.load(open(res / "q7i" / f"gate_d{args.dose}.json"))
    share = gate["P_planted_half"]  # matches of 100 = percent
    pt = out["P"]["planted"]["point"]
    out["size_prediction"] = {"G1_planted_share_pct": share, "range": [0.42 * share, 1.19 * share], "inside": bool(0.42 * share <= pt <= 1.19 * share)}
    out["gate"] = gate
    print(json.dumps({"S1_S2": out["P"]["rule"], "P_planted": out["P"]["planted"], "P_unplanted": out["P"]["unplanted"],
                      "P_minus_S": out["P_minus_S"]}, default=float)[:1200])
    (HERE / "rv31_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
