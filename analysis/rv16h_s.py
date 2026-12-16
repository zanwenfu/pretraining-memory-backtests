"""Round rv16: the unlock on a season not used to choose it (notes/predictions_rv16_heldout.md; rule committed before this was
computed; suggested by the blind review of Nov 6, 2026). No new runs. CPU only, saved outputs.

    python analysis/rv16h_s.py --repo <football-llm-scaling checkout>

  unlock_21   the real Premier League arm: (s21 - h21) - (s25 - h25), exact-score accuracy, five seeds, club-aware (rv11_s.club_t),
              Holm over the six models with 2021-22 files. P-h1: above zero after Holm in the five knowing models. P-h2: positive
              in Mistral-7B. The 2025-26 terms are the main unlock's own files, so only the 2021-22 half is held out
  unlock_19   the main unlock, as a known answer (must equal rv11_s.json) and to set beside it
  levels      the four accuracies of unlock_21
  fake_21     post hoc: the same unlock of the fake Premier League arm, in no Holm family; the Qwen models and OLMo-2 have no
              2021-22 runs, so this is the only control on this season
Writes analysis/rv16h_s.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import r10_s
import r18_s
from r13_s import NEW, OLD, arm
from rv11_s import SIX, club_t, pl_runs
from rv12_s import slim

HERE = Path(__file__).resolve().parent
S5 = OLD + NEW
T21, M21, T25, M25 = "test_known21", "test_known21_mask", "test_known25", "test_known25_mask"
KNOWING = ("l31i", "l3i", "g2i", "g3i", "l70i")


def terms(a):
    return [(1, "u", T21, a[T21]), (-1, "u", M21, a[M21]), (-1, "u", T25, a[T25]), (1, "u", M25, a[M25])]


def level(rs):
    return 100 * float(np.mean([r10_s.hit(x, "exact") for r in rs for x in r.values()]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.repo / "src"))
    from parsing import parse_output
    r10_s.PARSE = lambda s: parse_output(s.replace("**", ""))
    assert set(SIX) == set(KNOWING) | {"mi"}
    done = json.load(open(HERE / "rv11_s.json"))["plu10"]["models"]
    out = {"status": "rv16, rule committed before computing, Nov 6, 2026; no new runs", "definitions": __doc__, "models": {}}
    for tag in SIX:
        r, seeds = pl_runs(tag)
        assert tuple(seeds) == S5, tag
        a = {T21: arm(tag, "known_real", T21, S5), M21: arm(tag, "known_real", M21, S5), T25: r[T25], M25: r[M25]}
        main19 = slim(club_t(r18_s.unlock_terms("u", r)))
        assert abs(main19["point"] - done[tag]["unlock"]) < 1e-6, tag
        f = {T21: arm(tag, "known_fake", T21, S5), M21: arm(tag, "known_fake", M21, S5),
             T25: arm(tag, "known_fake", T25, S5), M25: arm(tag, "known_fake", M25, S5)}
        out["models"][tag] = {"unlock_21": slim(club_t(terms(a))), "unlock_19": main19,
                              "levels": {t: level(a[t]) for t in a}, "matches_21": sorted({len(x) for x in a[T21] + a[M21]}),
                              "share_of_s21": None, "fake_21": slim(club_t(terms(f)))}
        e = out["models"][tag]
        e["share_of_s21"] = 100 * e["unlock_21"]["point"] / e["levels"][T21]
    h = r18_s.holm({t: e["unlock_21"]["p"] for t, e in out["models"].items()})
    for t, e in out["models"].items():
        e["unlock_21"] |= {"p_holm_six": h[t]["p_holm"], "reject": bool(h[t]["reject"])}
    m = out["models"]
    out["predictions"] = {"P-h1": {t: bool(m[t]["unlock_21"]["reject"] and m[t]["unlock_21"]["ci95"][0] > 0 and m[t]["unlock_21"]["point"] > 0) for t in KNOWING},
                          "P-h2": bool(m["mi"]["unlock_21"]["point"] > 0)}
    (HERE / "rv16h_s.json").write_text(json.dumps(out, indent=1, sort_keys=True, default=float))
    for t, e in m.items():
        print(t, {k: round(v, 1) for k, v in e["levels"].items()}, "unlock_21", round(e["unlock_21"]["point"], 1), [round(x, 1) for x in e["unlock_21"]["ci95"]],
              "holm", round(e["unlock_21"]["p_holm_six"], 4), "| unlock_19", round(e["unlock_19"]["point"], 1), "| fake_21", round(e["fake_21"]["point"], 1), [round(x, 1) for x in e["fake_21"]["ci95"]])
    print(out["predictions"])


if __name__ == "__main__":
    main()
