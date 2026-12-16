"""Price of the skilled-forecaster experiment that blind review 15 asks for (notes/predictions_rv15_odds.md, DRAFT, not
approved). Nothing is run on a GPU here.

    python analysis/rv15_price.py

The design: closing odds in the prompt; Llama-3.1-8B and Gemma-2-9B (knowing) and Qwen2.5-7B (not knowing); the real
Premier League arm (192 matches, three epochs), seeds 42-44; the four 200-match tests (2019-20 and 2025-26, names shown and
hidden). One job per adapter on one A5000 (24 GB), the card most of the paper's runs used. Stage times:
  train, answer  analysis/rv10_price.json "measured" (round-10 S logs, checked against the accounting) for Llama-3.1-8B and
                 Gemma-2-9B; Qwen2.5-7B from its round-8 H1 known_real jobs (13138932, 13138964, 13138996: train_runtime
                 256.6-260.4 s, six answers 568-708 s, jobs 4,087-4,376 s in the accounting)
  grid           r9g_grid.py, the score-grid read-out that gives the result's RPS: Llama-3.1-8B 1,570 and 1,573 s per 200-prompt
                 test on an A5000 (rv14 job 13257904), 1,537-1,546 s in the round-10 grid jobs; the other two models scaled
                 by their answer time against Llama-3.1-8B's (rv10_price.py's rule for answer-probability stages)
  odds           the odds line adds about 30 tokens to prompts of several hundred: a 10% margin on answers and grids
Answers share the GPU at rv10_price's PAR (ceil(4 / PAR) answer times per job). Variants:
  grid_sequential  result line and score as in the main design, the four grids one after another (the job script as it is)
  grid_shared      the same with the four grids sharing the GPU at the answers' PAR (a small change to the job script, timed
                   in the pilot)
  prob_target      a result-probability target read from the text (no grid); its targets need a design decision first
The forecaster line in the prompt (input A, closing odds; input B, our own Dixon-Coles probabilities, analysis/rv15f_s.py)
has the same length either way, so the prices hold for both inputs.
Check: the formula against the accounting of rv14 job 13257904 (Llama-3.1-8B, train, four answers without the reasoning
line at PAR 3, two grids): 3,947 s. Writes analysis/rv15_price.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = json.load(open(HERE / "rv10_price.json"))["measured"]
PAR = {**json.load(open(HERE / "rv10_price.json"))["par"], "q7i": 3}
STAGE = {t: {"train_s": M[t]["train_s"], "test200_s": M[t]["test200_s"]} for t in ("l31i", "g2i")}
STAGE["q7i"] = {"train_s": 260.4, "test200_s": (665 + 638 + 708 + 611 + 674 + 568) / 6}
GRID_L31I = (1570 + 1573 + 1542 + 1546 + 1537 + 1542) / 6
MODELS, SEEDS, TESTS, MARGIN, LOAD = ("l31i", "g2i", "q7i"), 3, 4, 1.10, 60.0


def grid_s(t):
    return GRID_L31I * STAGE[t]["test200_s"] / STAGE["l31i"]["test200_s"]


def job_s(t, variant):
    s = STAGE[t]
    ans = math.ceil(TESTS / PAR[t]) * s["test200_s"] * MARGIN
    if variant == "prob_target":
        return LOAD + s["train_s"] + ans
    rounds = TESTS if variant == "grid_sequential" else math.ceil(TESTS / PAR[t])
    return LOAD + s["train_s"] + ans + rounds * grid_s(t) * MARGIN


def pilot_s(t):
    """PILOT=1: one epoch, 8 prompts per test, 4 grid prompts per test, as rv14's pilots."""
    s = STAGE[t]
    return 2 * LOAD + s["train_s"] / 3 + TESTS * (s["test200_s"] * 8 / 200 + 60) + TESTS * grid_s(t) * 4 / 200 + 120


def main():
    out = {"status": "price only, Nov 3, 2026; DRAFT design, not approved; nothing run",
           "definitions": __doc__, "stage_s": STAGE, "par": {t: PAR[t] for t in MODELS},
           "grid_s": {t: grid_s(t) for t in MODELS}, "variants": {}}
    for v in ("grid_sequential", "grid_shared", "prob_target"):
        per = {t: job_s(t, v) / 3600 for t in MODELS}
        out["variants"][v] = {"per_adapter_gpu_h": per, "per_seed_gpu_h": sum(per.values()),
                              "full_gpu_h": SEEDS * sum(per.values()), "wall_h_if_9_gpus": max(per.values()),
                              "first_seed_gpu_h": sum(per.values()), "other_seeds_gpu_h": (SEEDS - 1) * sum(per.values())}
    out["pilot_gpu_h"] = sum(pilot_s(t) for t in MODELS) / 3600
    s = STAGE["l31i"]
    check = LOAD + 327 + math.ceil(4 / 3) * 320 + 2 * (1570 + 1573) / 2
    out["check_rv14_13257904"] = {"formula_s": check, "accounting_s": 3947, "ratio": check / 3947}
    (HERE / "rv15_price.json").write_text(json.dumps(out, indent=1, sort_keys=True))
    for v, e in out["variants"].items():
        print(v, {t: round(x, 2) for t, x in e["per_adapter_gpu_h"].items()}, "per seed", round(e["per_seed_gpu_h"], 2),
              "full", round(e["full_gpu_h"], 1), "wall", round(e["wall_h_if_9_gpus"], 1))
    print("pilot", round(out["pilot_gpu_h"], 2), "check", {k: round(x, 2) for k, x in out["check_rv14_13257904"].items()},
          "grid_s", {t: round(x) for t, x in out["grid_s"].items()})


if __name__ == "__main__":
    main()
