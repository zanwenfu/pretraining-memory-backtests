"""Round rv48's price (notes/predictions_rv48_skill_2000.md, Price). Arithmetic only, from measured times:
  - training scales with rows: rv38's measured 192-row training (batch-2 logs: Mistral-Nemo 378 s, Qwen2.5-7B 338 s) x 2,000/192 x 1.10
    (rv46's factor for the line); not yet measured at 2,000 rows on the A5000, so the ceiling takes training at 1.3 times;
  - the gate: rv46's measured Mistral-Nemo pilot task (job 14234533, 1,729 s, which trained 192 rows with the line: 378 x 1.10 s
    taken out) with the 2,000-row training put in, plus the swap check's 80 prompts at rv38's Mistral-Nemo scorer rate x 1.10;
  - batches: rv38's measured SR jobs x 1.10 (rv46's rule): Mistral-Nemo scoring only 4,125 s (batch 1), its training and scoring 4,568 s
    (batch 2), Qwen2.5-7B's training and scoring 3,354 s (batch 2), each with its 192-row training replaced by the 2,000-row one;
  - the ceiling: training x 1.3, everything else x 1.23 (rv38's worst-to-measured ratio); limits 1.3 x estimate + 0:10:00, rounded up.
    python price_rv48.py [--out F.json]
"""
from __future__ import annotations

import json
import math
import sys

LINE, R = 1.10, 2000 / 192
TRAIN192 = {"mn": 378, "q7i": 338}
RATE_MN = 1.9980263157894738          # s per prompt, rv38 batch 1 (rerun/rv46/dry/price_rv46.json)
GATE_RV46_MN = 1729                   # rv46 pilot job 14234533, sacct
B1_MN, B2_MN, B2_Q = 4125, 4568, 3354  # rv38 jobs 14160735, 14171299, 14171297 (sacct)
WORST, TRAIN_CEIL = 1.23, 1.3
CAP, USED_FOOTBALL = 18.3, 48.707


def lim(sec):
    m = math.ceil(max(1200, 1.3 * sec + 600) / 60)
    return f"{m // 60}:{m % 60:02d}:00", m / 60


def main():
    tr = {k: v * R * LINE for k, v in TRAIN192.items()}
    swap = 80 * RATE_MN * LINE
    tasks = {  # (seconds, of which training)
        "gate mn": (GATE_RV46_MN - TRAIN192["mn"] * LINE + tr["mn"] + swap, tr["mn"]),
        "b1 mn": (B1_MN * LINE, 0.0), "b1 q7i": ((B2_Q - TRAIN192["q7i"]) * LINE + tr["q7i"], tr["q7i"]),
        "b2 mn": ((B2_MN - TRAIN192["mn"]) * LINE + tr["mn"], tr["mn"]), "b2 q7i": ((B2_Q - TRAIN192["q7i"]) * LINE + tr["q7i"], tr["q7i"]),
    }
    tasks["b3 mn"], tasks["b3 q7i"] = tasks["b2 mn"], tasks["b2 q7i"]
    out = {"training_2000_s": tr, "tasks": {}}
    best = ceil = 0.0
    for k, (s, t) in tasks.items():
        c = TRAIN_CEIL * t + WORST * (s - t)
        l, lh = lim(s)
        out["tasks"][k] = {"best_h": s / 3600, "ceiling_h": c / 3600, "limit": l, "limit_h": lh}
        best += s / 3600
        ceil += c / 3600
    g = out["tasks"]["gate mn"]
    b3_held = max(out["tasks"]["b3 mn"]["limit_h"] + out["tasks"]["b3 q7i"]["limit_h"],
                  1.3 * (out["tasks"]["b3 mn"]["best_h"] + out["tasks"]["b3 q7i"]["best_h"]) + 2 / 6)
    rel = g["best_h"] + sum(out["tasks"][f"b1 {t}"]["best_h"] + out["tasks"][f"b2 {t}"]["best_h"] for t in ("mn", "q7i")) + b3_held
    out["round"] = {"best_h": best, "ceiling_h": ceil, "cap": CAP, "football_at_ceiling": USED_FOOTBALL + ceil,
                    "release_before_b1_h": rel, "gate_stop_costs_h": g["best_h"], "gate_stop_ceiling_h": g["ceiling_h"], "held_at_gate_h": g["limit_h"]}
    js = json.dumps(out, indent=1)
    if "--out" in sys.argv:
        open(sys.argv[sys.argv.index("--out") + 1], "w").write(js)
    print(js)
    if not (ceil <= CAP and rel <= CAP):
        print("PRICE: OVER THE CAP")
        return 1
    print(f"PRICE: best {best:.2f}, ceiling {ceil:.2f} GPU-hours of {CAP}; release before batch 1 {rel:.2f}; a stop at the gate costs {g['best_h']:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
