"""Round rv28: the unlock in three models outside the main design (owner's yes Nov 12, 2026, after blind reviews 20 and 21;
predictions, reading rules and this code registered in notes/predictions_rv28_family_unlock.md before any job on the test).
CPU only, from saved answers.

    python analysis/rv28u_s.py --repo <football-llm-scaling checkout>                 the registered analysis (writes rv28u_s.json)
    python analysis/rv28u_s.py --repo <checkout> --known-answer                       the same code on four models of Table 2 (writes nothing)

The unlock (Eq. 1) of the real Premier League arm, exact-score accuracy:
    (shown - hidden on Premier League 2019-20) - (shown - hidden on 2025-26),
in the three models of round rv22 (Appendix family): Mistral-Nemo-12B and Mistral-Small-24B, whose base models know 40.1% and
20.3% of the Premier League pool, and Llama-2-7B, whose base model knows none of it. Their adapters (runs_rv22/<tag>/known_real_s42-44)
and names-shown answers (rerun/rv22/results/<tag>/one_start/known_real_s<seed>__test_known{19,25}.json) exist; round rv28 adds the
names-hidden answers of the same adapters on the paper's names-hidden tests (rerun/rv28/results/<tag>/known_real_s<seed>__
test_known{19,25}_mask.json, prompts rerun/r7f2/prompts/test_known{19,25}_mask.jsonl), with the same answer code, card type (A5000)
and settings as their names-shown answers. Every interval is the paper's club-aware t interval (r18_s.spec and r18_s.t_based).
  per model   the unlock, its 95% and 90% intervals, Holm's correction over the three (r13_s.holm), and its share of 2019-20 accuracy.
--known-answer runs the same term construction and interval on the files of Table 2 for Llama-3.1-8B, Mistral-7B, Qwen2.5-7B and
OLMo-2-7B (rv11_s.pl_runs); each value and interval must equal rv11_s.json's plu10.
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
from r13_s import holm
from rerun_numbers import RR

HERE = Path(__file__).resolve().parent
THREE = ("mn", "ms", "l2")
NAMES = {"mn": "Mistral-Nemo-12B", "ms": "Mistral-Small-24B", "l2": "Llama-2-7B"}
SEEDS = (42, 43, 44)
KNOWN_ANSWER = ("l31i", "mi", "q7i", "o7i")


def club(terms, metric="exact"):
    S, info = r18_s.spec(terms, metric)
    point = sum(c * m.mean() for c, _, _, m in S)
    t = r18_s.t_based(S, info, point)
    return {"point": 100 * float(point), "ci95": t["ci95"], "ci90": t["ci90"], "p": t["p"], "df": t["df"],
            "n": {b: x[0] for b, x in info.items()}}


def unlock_terms(s19, h19, s25, h25):
    return [(1, "u", "test_known19", s19), (-1, "u", "test_known19_mask", h19),
            (-1, "u", "test_known25", s25), (1, "u", "test_known25_mask", h25)]


def accuracy(rows):
    """Exact-score accuracy in percent, pooled over seeds (each seed a {match: row} dict)."""
    S, info = r18_s.spec([(1, "u", "test_known19", rows)], "exact")
    return 100 * float(sum(c * m.mean() for c, _, _, m in S))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--known-answer", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))

    if args.known_answer:
        rv11 = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"]
        bad = []
        for tag in KNOWN_ANSWER:
            r, seeds = rv11_s.pl_runs(tag)
            e = club(unlock_terms(r["test_known19"], r["test_known19_mask"], r["test_known25"], r["test_known25_mask"]))
            ref = rv11[tag]
            ok = abs(ref["unlock"] - e["point"]) < 1e-6 and max(abs(a - b) for a, b in zip(ref["ci95"], e["ci95"])) < 1e-6
            print(f"{tag:5s} {e['point']:+7.2f} [{e['ci95'][0]:+.2f}, {e['ci95'][1]:+.2f}]  paper {ref['unlock']:+7.2f}  {'ok' if ok else 'DIFFERS'}")
            bad += [] if ok else [tag]
        print("KNOWN ANSWER", "PASSES: every value equals the paper's" if not bad else f"FAILS: {bad}")
        sys.exit(1 if bad else 0)

    shown = RR / "rv22" / "results"
    hidden = RR / "rv28" / "results"
    out = {"status": "registered: notes/predictions_rv28_family_unlock.md, before any job on the test", "definitions": __doc__,
           "seeds": list(SEEDS)}
    per = {}
    for tag in THREE:
        s19 = r11_s.load_dir(shown / tag / "one_start", "known_real", SEEDS, "test_known19", "r7f2/prompts")
        s25 = r11_s.load_dir(shown / tag / "one_start", "known_real", SEEDS, "test_known25", "r7f2/prompts")
        h19 = r11_s.load_dir(hidden / tag, "known_real", SEEDS, "test_known19_mask", "r7f2/prompts")
        h25 = r11_s.load_dir(hidden / tag, "known_real", SEEDS, "test_known25_mask", "r7f2/prompts")
        assert s19 and s25 and h19 and h25, tag
        e = club(unlock_terms(s19, h19, s25, h25))
        e["name"] = NAMES[tag]
        e["accuracy19"] = accuracy(s19)
        e["share_of_accuracy"] = 100 * e["point"] / e["accuracy19"]
        e["includes_zero_95"] = bool(e["ci95"][0] <= 0 <= e["ci95"][1])
        e["within_5_90"] = bool(-5 < e["ci90"][0] and e["ci90"][1] < 5)
        per[tag] = e
    h = holm({t: e["p"] for t, e in per.items()})
    for t, e in per.items():
        e["p_holm"], e["significant"] = h[t]["p_holm"], bool(h[t]["reject"])
    out["models"] = per
    # P1: the two knowing Mistrals each have a significant, positive unlock. P2: Llama-2-7B's unlock is not significant.
    out["p1"] = {"holds": all(per[t]["significant"] and per[t]["point"] > 0 for t in ("mn", "ms"))}
    out["p2"] = {"holds": not per["l2"]["significant"]}
    for t, e in per.items():
        print(f"{NAMES[t]:18s} unlock {e['point']:+6.1f} 95% [{e['ci95'][0]:+6.1f}, {e['ci95'][1]:+6.1f}] 90% [{e['ci90'][0]:+6.1f}, "
              f"{e['ci90'][1]:+6.1f}]  Holm p {e['p_holm']:.2g}  share {e['share_of_accuracy']:.0f}% of {e['accuracy19']:.1f}")
    print(f"P1 {'HOLDS' if out['p1']['holds'] else 'FAILS'}; P2 {'HOLDS' if out['p2']['holds'] else 'FAILS'}")
    (HERE / "rv28u_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))


if __name__ == "__main__":
    main()
