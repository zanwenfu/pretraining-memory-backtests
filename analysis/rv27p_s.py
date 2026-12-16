"""Round rv27: the placebo unlock between two seasons after every model's cutoff (owner's yes Nov 12, 2026, after blind review 19;
predictions, reading rules and this code registered in notes/predictions_rv27_placebo2425.md before any job on the test).
CPU only, from saved answers.

    python analysis/rv27p_s.py --repo <football-llm-scaling checkout>                 the registered analysis (writes rv27p_s.json)
    python analysis/rv27p_s.py --repo <checkout> --known-answer                       the same code on the 2019-20 files (writes nothing)

The unlock (Eq. 1) assumes that, without memory, hiding names costs the same in the two seasons it compares. Its placebo compares
two seasons that neither the model nor anything else lets it recall: (shown - hidden on Premier League 2024-25) - (shown - hidden
on 2025-26), for the real Premier League arm (trained on 2016-18), exact-score accuracy, in the five models whose documented cutoff
or release precedes 2024-25 (Llama-3-8B, Llama-3.1-8B, Llama-3.1-70B, Mistral-7B, Gemma-2-9B). Seeds and 2025-26 files are those of
rv11_s.pl_runs (Table 2's unlock). Answers: rerun/rv27/results/<tag>/known_real_s<seed>__test_known24[_mask].json; prompts:
rerun/rv27/prompts/test_known24[_mask].jsonl. Every interval is the paper's club-aware t interval (r18_s.spec and r18_s.t_based).
  per model   the placebo, its 95% and 90% intervals, and Holm's correction over the five (r13_s.holm).
  pooled      the mean of the five placebos (coefficients 1/5; each model's seeds under its own label, so each keeps its seed term).
  margins     each model's half_at from rv15_s.json (the extra pre-cutoff cost of hiding names that would halve its share), read here,
              not retyped.
--known-answer runs every measure with the 2019-20 files in place of the 2024-25 ones; each model's value must equal its unlock in
rv11_s.json (plu10), as in rv26h_s.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import r10_s
import r11_s
import r18_s
import rv11_s
from r13_s import arm, holm
from rerun_numbers import RR

HERE = Path(__file__).resolve().parent
FIVE = ("l3i", "l31i", "l70i", "mi", "g2i")
_teams = r18_s.teams


def teams(test):
    if r18_s.base(test) == "test_known24":
        out = {}
        for line in open(RR / "rv27" / "prompts" / "test_known24.jsonl"):
            m = json.loads(line)["metadata"]
            out[m["fixture_id"]] = (m["home_team"], m["away_team"])
        return out
    return _teams(test)


r18_s.teams = teams  # spec() looks teams up in r18_s at call time


def club(terms, metric="exact"):
    S, info = r18_s.spec(terms, metric)
    point = sum(c * m.mean() for c, _, _, m in S)
    t = r18_s.t_based(S, info, point)
    return {"point": 100 * float(point), "ci95": t["ci95"], "ci90": t["ci90"], "p": t["p"], "df": t["df"],
            "n": {b: x[0] for b, x in info.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--known-answer", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    KA = args.known_answer
    T, M = ("test_known19", "test_known19_mask") if KA else ("test_known24", "test_known24_mask")

    def held(tag, test, seeds):
        if KA:
            return arm(tag, "known_real", test, seeds)
        return r11_s.load_dir(RR / "rv27" / "results" / tag, "known_real", seeds, test, "rv27/prompts")

    sens = json.load(open(HERE / "rv15_s.json"))["sensitivity"]
    out = {"status": ("known-answer check (2019-20 in place of 2024-25)" if KA else
                      "registered: notes/predictions_rv27_placebo2425.md, before any job on the test"), "definitions": __doc__}
    per, pooled_terms = {}, []
    for tag in FIVE:
        r, seeds = rv11_s.pl_runs(tag)
        s, h = held(tag, T, seeds), held(tag, M, seeds)
        assert s and h, tag
        terms = [(1, "u", T, s), (-1, "u", M, h), (-1, "u", "test_known25", r["test_known25"]), (1, "u", "test_known25_mask", r["test_known25_mask"])]
        e = club(terms)
        e["seeds"] = list(seeds)
        e["half_at"] = -float(sens[tag]["half_at"])
        e["includes_zero_95"] = bool(e["ci95"][0] <= 0 <= e["ci95"][1])
        e["within_half_at_90"] = bool(-e["half_at"] < e["ci90"][0] and e["ci90"][1] < e["half_at"])
        per[tag] = e
        pooled_terms += [(c / len(FIVE), f"u_{tag}", t, rs) for c, _, t, rs in terms]
    h = holm({t: e["p"] for t, e in per.items()})
    for t, e in per.items():
        e["p_holm"], e["significant"] = h[t]["p_holm"], bool(h[t]["reject"])
    pooled = club(pooled_terms)
    out["models"] = per
    out["pooled"] = pooled
    out["q1"] = {"holds": not any(e["significant"] for e in per.values())}
    out["q2"] = {"margin": 5.0, "holds": bool(-5.0 < pooled["ci90"][0] and pooled["ci90"][1] < 5.0)}
    for t, e in per.items():
        print(f"{t:5s} placebo {e['point']:+6.1f} 95% [{e['ci95'][0]:+6.1f}, {e['ci95'][1]:+6.1f}] 90% [{e['ci90'][0]:+6.1f}, {e['ci90'][1]:+6.1f}]"
              f"  Holm p {e['p_holm']:.2g}  half_at {e['half_at']:.1f}  within it: {e['within_half_at_90']}")
    print(f"pooled {pooled['point']:+.1f} 90% [{pooled['ci90'][0]:+.1f}, {pooled['ci90'][1]:+.1f}]; Q1 {'HOLDS' if out['q1']['holds'] else 'FAILS'}; "
          f"Q2 {'HOLDS' if out['q2']['holds'] else 'FAILS'}")

    if KA:
        rv11 = json.load(open(HERE / "rv11_s.json"))
        bad = []
        for tag, e in per.items():
            ref = rv11["plu10"]["models"][tag]
            if abs(ref["unlock"] - e["point"]) > 1e-6 or max(abs(a - b) for a, b in zip(ref["ci95"], e["ci95"])) > 1e-6:
                bad.append((tag, ref["unlock"], e["point"], ref["ci95"], e["ci95"]))
        print("KNOWN ANSWER", "PASSES: every value equals the paper's" if not bad else f"FAILS: {bad}")
        sys.exit(1 if bad else 0)
    (HERE / "rv27p_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
